# SNN S10：QKV 融合尾部编译期专化优化与实测报告

> 历史说明：本文记录的是第一阶段、仅包含 QKV tail 的 S10。当前正式 S10 已扩展为
> 全部 fused ST-BIF 路径的向量化评估与按收益收敛，最新实现和结果见
> `docs/SNN_S10_ALL_FUSED_STBIF_VECTORIZATION_ZH.md`。本文中的旧端到端与 50k artifact
> 不能替代新版 S10 的结果。

## 1. 结论

S10 已经实现并验证。它以 S7.5.3 为唯一基线，只优化
`W4A2 QKV linear + Q/K/V ST-BIF` 融合 kernel 的尾部，不改变 W4A2
Tensor Core 主循环、attention 算法、模型参数或 timestep 调度。

本轮可以确认的结论是：

- S10 实际只编译两个 `emit_aux=false` 专化 kernel：
  `QKV_S10_STATE_MODE=1` 对应 init，`QKV_S10_STATE_MODE=2` 对应 steady；
- `emit_aux=true` 没有 S10 专化版本，会明确回退到
  `QKV_S10_STATE_MODE=0` 的 legacy 通用 kernel；
- 正反 capture 顺序下，init QKV kernel 稳定节省 `0.114864--0.123904 us`，即
  `2.58%--2.86%`；steady 为 `+0.001072/-0.001328 us`，符号翻转且应视为零收益；
- SASS 中每个 S10 专化 kernel 的 reciprocal 指令由 6 条降为 0，状态
  voltage 改为 64-bit vector IO，并删除不需要的 aux 路径；
- 寄存器由 125 增至 128 个/thread，但没有 spill，20 KiB dynamic shared
  memory 不变，register 限制下仍可驻留 2 CTA/SM；
- ImageNet 1000 张、T1--T8 的 logits 与 S7.5.3 逐值完全一致，Top-1 曲线完全一致；
- 完整 ImageNet 50,000 张已经通过，T1--T8 accuracy rows 与既有 S7.5.2
  50k 结果逐项相等；
- 端到端的微小差值会随 graph capture 顺序翻转，因此当前数据只能说明“孤立
  QKV init kernel 稳定变快”，不能宣称 S10 获得稳定端到端加速。

## 2. S7.5.3 基线

### 2.1 QKV 形状与 CTA 数量

ViT-B QKV linear 的形状为：

$$
[197,768]\times[768,2304]\rightarrow[197,2304].
$$

输出通道由三个 route、十二个 head、每个 head 六十四个 channel 构成：

$$
2304=3\times12\times64.
$$

kernel 使用 M32 x N64 CTA，因此：

$$
N_{M\text{-CTA}}=\left\lceil\frac{197}{32}\right\rceil=7,
$$

$$
N_{N\text{-CTA}}=\frac{2304}{64}=36,
$$

$$
N_{CTA}=7\times36=252.
$$

S7.5.3 的 launch grid 是 `(36, 7, 1)`；S10 改成 `(12, 7, 3)`。
两者都发射 252 个 CTA，区别只是 block 坐标如何表达 head 与 Q/K/V route。

### 2.2 融合 kernel 数据流

S7.5.3 已经把 QKV linear 和 ST-BIF neuron 融合为同一个 kernel：

```text
Packed A2 activation + Packed W4 weight
  -> W4A2 K768 Tensor Core mainloop
  -> INT32 accumulator
  -> FP16 scale/bias epilogue
  -> CTA-local row-major FP16 shared tile
  -> CTA barrier
  -> Q/K/V ST-BIF recurrence
  -> FP16 voltage + INT8 cumulative state
```

S10 不改变 mainloop、BMMA 次数、FP16 epilogue 的计算顺序或 shared tile；只缩短
最后一段 ST-BIF 状态更新的指令链。

### 2.3 必须保持的递推

linear FP16 epilogue 保持：

$$
s_n=\operatorname{FP16}(s_A\times s_{W,n}),
$$

$$
y_{t,m,n}=\operatorname{FP16}
\left(
\operatorname{FP16}(c_{t,m,n})\times s_n+b_{t,n}
\right).
$$

Q/K/V ST-BIF 保持：

$$
u_t=\operatorname{FP16}
\left(
v_t+\operatorname{FP16}
\left(y_t\times\operatorname{FP16}(1/\theta)\right)
\right),
$$

$$
z_t=
\begin{cases}
+1,&u_t\ge1\ \land\ q_t<q_{\max},\\
-1,&u_t<0\ \land\ q_t>q_{\min},\\
0,&\text{otherwise},
\end{cases}
$$

$$
v_{t+1}=\operatorname{FP16}(u_t-z_t),
$$

$$
q_{t+1}=q_t+z_t.
$$

其中 voltage 是 FP16，cumulative state 是 INT8。S10 保留相同的 FP16 舍入点，
因此不是近似优化。

### 2.4 为什么选择这四项优化

这些量在生产 CUDA Graph capture 时已经固定，但 legacy kernel 仍把它们作为运行时
变量处理。S10 的核心 motivation 是把 **launch 级不变量显式暴露给编译器**，缩短
每个输出 vec4 都要执行的尾部，而不是修改神经元数学：

| 优化 | legacy 代价 | S10 可利用的不变量 | 预期作用 |
|---|---|---|---|
| 64-bit voltage IO | 四个连续 FP16 由两条 32-bit load/store 搬运，并重复生成地址 | 每个 thread 恰好处理连续四个 FP16，基址与步长都满足 8-byte 对齐 | 合并为一条 64-bit load/store，logical bytes 不变 |
| init/steady 专化 | 同一 kernel 保留 init/steady 分支以及两套状态路径 | timestep 0 与后续 timestep 在 capture 时已知 | 编译掉另一条不可达路径和 runtime 判定 |
| `emit_aux=false` 专化 | 即使生产端不需要 tracer/code，通用 kernel 仍保留 code 构造和条件 store 路径 | production IMMA 路径固定不输出 aux | 删除 code live range、aux 地址和分支；调试调用回退 legacy |
| reciprocal 与 route 预计算 | threshold reciprocal 和 route/head 恢复留在 device 尾部 | 三个 threshold、3 route x 12 head 的 launch 拓扑固定 | host 预计算 FP16 reciprocal；3D grid 直接携带 route/head |

这里尤其需要区分“减少指令”与“减少数据”：64-bit IO 没有删除语义上必要的 state
payload；init 专化也不会声称删除 legacy init 动态执行的旧 state read，因为 legacy 的
init 分支本来就不会执行该读取。它删除的是不可达静态指令、runtime 控制流和额外的
request 形态。

## 3. 实际实现

### 3.1 三个编译期 state mode

kernel 模板增加了 `QKV_S10_STATE_MODE`，其真实含义如下：

| mode | 使用场景 | `initialize_state` | `emit_aux` | 路径 |
|---:|---|---:|---:|---|
| 0 | legacy 通用路径 | runtime | runtime | 保留原有分支与 aux 支持 |
| 1 | S10 init | true | false | 编译期 init 专化 |
| 2 | S10 steady | false | false | 编译期 steady 专化 |

这里不存在 init/steady 与 aux on/off 的四种 S10 组合。host dispatch 的规则是：

```text
if fp16_s75 and s10_qkv_tail and not emit_aux:
    initialize_state ? mode 1 : mode 2
else:
    mode 0 legacy
```

因此 `emit_aux=true` 会明确回退 legacy；这保证调试或需要 tracer/code 输出的调用
仍使用完整语义，同时让生产端 `emit_aux=false` 路径得到真正的 dead-code elimination。

相关实现位于：

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:548`：模板 mode；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:645`：mode 与 FP16 QKV 约束；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3286`：init/steady/legacy 状态读；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3341`：legacy-only aux code 构造；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3367`：legacy-only aux store；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:4565`：host dispatch。

### 3.2 FP16 voltage 的 64-bit vector IO

每个 thread 处理连续四个 FP16 voltage，恰好是 8 字节。S10 使用显式 PTX
`ld.global.u64`/`st.global.u64` 搬运一个 `uint64_t`，再通过
`__ushort_as_half`/`__half_as_ushort` 做无数值转换的 bit pack/unpack：

```text
4 x FP16 bit pattern <=> 1 x uint64_t
```

steady mode 用一次对齐的 64-bit load 取代 legacy 的两次 32-bit voltage load；
init mode 不读取旧 voltage，直接使用初值；两个 S10 mode 都用一次 64-bit store
写回四个 voltage。

显式 PTX 也避免了使用 inactive union member 或通过 `uint2*` 访问 `__half` 对象的
C++ strict-aliasing/lifetime 风险。这项修改减少的是 load/store 指令和地址生成指令
数量，不改变 logical payload。
alignment 只在 `s10_qkv_tail && fp16_s75 && !emit_aux` 时强制检查；不满足条件的
调用不会悄悄进入 vector IO，而是保持 legacy 行为。

相关实现位于：

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:488`：显式 64-bit PTX helper；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3291`：steady 64-bit load 与解包；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3349`：S10 打包与 64-bit store；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:6836`：host alignment 检查。

### 3.3 host 端预计算 FP16 reciprocal

legacy kernel 会在 device code 中按 route 选择 FP32 threshold，再执行除法与
FP16 转换。S10 在 launch 前计算三份 FP16 inverse threshold：

$$
r_Q=\operatorname{FP16}(1/\theta_Q),
$$

$$
r_K=\operatorname{FP16}(1/\theta_K),
$$

$$
r_V=\operatorname{FP16}(1/\theta_V).
$$

kernel 只按 route 选择已经舍入的 FP16 值。这样删除 device reciprocal 和 conversion，
同时保持后续 half 运算所使用的数值一致。

相关实现位于：

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:472`：params 中三个 FP16 reciprocal；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3234`：S10/legacy 两条 threshold 路径；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:4509`：host 端预计算。

### 3.4 三维 grid 直接编码 head 与 route

legacy grid 为：

```text
grid = (36, 7, 1)
n_block = blockIdx.x
route = n_block / 12
head = n_block % 12
```

S10 grid 为：

```text
grid = (12, 7, 3)
head = blockIdx.x
route = blockIdx.z
n_block = blockIdx.z * gridDim.x + blockIdx.x
```

这样 route/head 直接来自 block 坐标，避免在尾部恢复这两个维度。线性 `n_block`
仍按 route-major 顺序重建，所以 weight、bias、scale 和输出通道顺序均不变。

相关实现位于：

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:782`：S10 `n_block` 重建；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:3223`：route/head 映射；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu:4502`：S10 grid。

### 3.5 runtime 与 CUDA Graph 合约

`DeployRuntime` 在构造时读取并校验 `BGEMM_S10_QKV_TAIL`，随后把结果保存为
`self.s10_qkv_tail`。每次 QKV native 调用显式传入这个 snapshot，而不是让 captured
graph 在 replay 时读取可变环境变量。

这对同一进程中的 A/B capture 很重要：baseline graph 与 S10 graph 各自在 capture
时固定 native kernel 地址，之后修改环境变量不会污染已经 capture 的 graph。

当前启用约束为：

- runtime variant 必须为 S7.5 family；
- 必须启用所有 timestep 的 fused QKV ST-BIF；
- 必须走 native W4 QKV；
- S10 专化还要求 FP16 S7.5 QKV、M32 x N64、`emit_aux=false` 与满足 vector IO
  对齐要求。

相关实现位于：

- `bgemm_bench/deploy_runtime.py:510`：读取、校验并 snapshot flag；
- `bgemm_bench/deploy_runtime.py:696`：runtime 组合约束；
- `bgemm_bench/deploy_runtime.py:3472`：显式传给 native API；
- `bgemm_bench/torch_extension/native_qkv_stbif.py:242`：Python native API；
- `bgemm_bench/torch_extension/w5a1_bgemm.cpp:224`：C++ binding 参数。

需要特别说明：S10 改变了 Python/C++/CUDA binding 的函数签名，因为新增了
`s10_qkv_tail` 参数；但 runtime 使用显式参数传递，CUDA Graph replay 本身不依赖
环境变量。

## 4. 静态数据量审计

### 4.1 有效元素与 vec4 数量

有效 QKV 输出元素为：

$$
E=197\times2304=453888.
$$

每个 thread 处理四个元素，因此：

$$
N_{\mathrm{vec4}}=\frac{453888}{4}=113472.
$$

### 4.2 steady state logical payload

每个 vec4 读取 8 字节 voltage 和 4 字节 cumulative：

$$
B_{\mathrm{read/vec4}}=8+4=12\ \mathrm{B}.
$$

全层 steady read 为：

$$
B_{\mathrm{steady\ read}}=113472\times12=1361664\ \mathrm{B}.
$$

写回同样的四个 FP16 voltage 与四个 INT8 cumulative：

$$
B_{\mathrm{steady\ write}}=1361664\ \mathrm{B}.
$$

### 4.3 init state logical payload

init 不读取旧 state。它写回有效 voltage：

$$
B_{\mathrm{init\ voltage\ write}}=453888\times2=907776\ \mathrm{B}.
$$

cumulative 使用 padded M 维，写回字节数为：

$$
B_{\mathrm{init\ cumulative\ write}}=3\times12\times208\times64
=479232\ \mathrm{B}.
$$

因此 init state 总写回为：

$$
B_{\mathrm{init\ write}}=907776+479232=1387008\ \mathrm{B}.
$$

### 4.4 shared tile

linear epilogue 到 ST-BIF 尾部之间的 FP16 shared tile logical 数据量为：

$$
B_{\mathrm{shared\ tile}}=453888\times2=907776\ \mathrm{B}.
$$

S10 没有减少上述语义上必要的 state/shared payload，也没有减少 activation 或
weight 的主循环 payload。收益来自更少的状态 IO 指令、reciprocal、runtime branch
和地址/route 计算。

## 5. SASS 与资源实测

### 5.1 关键静态指令

下表是编译后 SASS 中关键指令的静态出现次数，不是运行时动态执行次数：

| kernel | RCP | LDG64 | STG64 |
|---|---:|---:|---:|
| S7.5.3 legacy | 6 | 0 | 0 |
| S10 init mode 1 | 0 | 0 | 1 |
| S10 steady mode 2 | 0 | 1 | 1 |

解释：

- init 不需要读取旧 voltage，因此没有 LDG64；
- steady 使用一次 LDG64 读取四个 FP16 voltage；
- init 与 steady 都使用一次 STG64 写四个 FP16 voltage；
- 两个 S10 kernel 都没有 RCP；
- legacy 的 LDG64/STG64 为 0，不代表没有状态 IO，而是它使用较窄的 IO 指令。

### 5.2 kernel 资源

| 项目 | S7.5.3 | S10 init/steady | 影响 |
|---|---:|---:|---|
| registers/thread | 125 | 128 | 增加 3 个 |
| dynamic shared memory/CTA | 20 KiB | 20 KiB | 不变 |
| register-limited CTA/SM | 2 | 2 | 不变 |
| register spill | 无 | 无 | 不变 |

因此 S10 没有通过提高 occupancy 加速。相反，寄存器数略增，NCU 的 active warps
比例也略降；实际收益来自尾部指令与控制流缩短。128 registers/thread 没有跨过新的
CTA 驻留边界，所以这次寄存器增加可接受。

## 6. 孤立 QKV kernel 正式微基准

### 6.1 协议

- GPU：NVIDIA GeForce RTX 4090，`cuda:0`；
- shape：`M=197, K=768, N=2304`；
- state shape：`[3, 12, 197, 64]`；
- timed path：`emit_aux=false`；
- 同一进程、同一 GPU；
- warmup 20；
- 300 rounds；
- 每个 CUDA Graph 内 100 次 operation；
- 每轮 replay 10 次；
- 每轮交替测量两个配置；
- 报告值为 CUDA event graph elapsed 除以 operation 数和 replay 数；
- forward 与 reverse 两次运行交换 graph capture 顺序。

### 6.2 forward capture order

capture 顺序为 S7.5.3 后 S10：

| phase | S7.5.3 median | S10 median | 节省 | speedup |
|---|---:|---:|---:|---:|
| init | 4.453376 us | 4.329472 us | 0.123904 us | 1.028619x |
| steady | 4.564992 us | 4.563920 us | 0.001072 us | 1.000235x |

### 6.3 reverse capture order

capture 顺序为 S10 后 S7.5.3：

| phase | S7.5.3 median | S10 median | 节省 | speedup |
|---|---:|---:|---:|---:|
| init | 4.452352 us | 4.337488 us | 0.114864 us | 1.026482x |
| steady | 4.563664 us | 4.564992 us | -0.001328 us | 0.999709x |

### 6.4 微基准结论

交换 capture 顺序后，只有 init 保持稳定正收益：

$$
\Delta t_{\mathrm{init}}=0.114864\text{--}0.123904\ \mu s,
$$

$$
\Delta t_{\mathrm{steady}}=-0.001328\text{--}+0.001072\ \mu s.
$$

因此 init 的可信加速为约 `2.58%--2.86%`，steady 则与零不可区分。init 专化会从
编译后的 kernel 中删除不可达的 steady-state load 指令与 runtime 判定，但 legacy init
的动态分支本来就不会执行旧 state load；不能把静态 dead-code elimination 误写成
额外删除了一份运行时 logical read。steady 仍必须读取并更新完整 persistent state，
而未改变的 W4A2 mainloop 占主导，所以压缩尾部后只剩噪声量级收益。

## 7. Nsight Compute 诊断

### 7.1 warm-kernel 结果

| phase | variant | Duration | L1 load requested bytes | L1 store requested bytes | active warps |
|---|---|---:|---:|---:|---:|
| init | S7.5.3 | 6.048 us | 7,999,488 B | 2,294,784 B | 30.7960% |
| init | S10 | 5.856 us | 7,999,488 B | 1,387,008 B | 30.2785% |
| steady | S7.5.3 | 6.368 us | 10,268,928 B | 2,269,440 B | 30.7946% |
| steady | S10 | 6.208 us | 9,361,152 B | 1,361,664 B | 30.1659% |

NCU 的 `Duration` 是 profiler 下的诊断时间，不替代第 6 节的正式 CUDA Graph
微基准。特别是 NCU 中 steady duration 下降，而正式 ABBA 微基准的 steady 差值会
符号翻转；因此 NCU 只用于解释请求与资源，不能作为 steady latency 结论。

### 7.2 requested bytes 的解释

init 的 L1 requested store 减少：

$$
2294784-1387008=907776\ \mathrm{B}.
$$

steady 的 L1 requested load 减少：

$$
10268928-9361152=907776\ \mathrm{B}.
$$

steady 的 L1 requested store 减少：

$$
2269440-1361664=907776\ \mathrm{B}.
$$

三个差值都等于完整 FP16 voltage tensor 的 logical 大小。S10 的最终 requested
store 数也分别恰好等于第 4 节计算的 init/steady 必要 state payload。

但这里必须谨慎表述：这些是 NCU 的 L1 requested load/store 记账，反映指令请求和
transaction 形态；它们不是 DRAM 实际传输字节，也不表示 S10 删除了一份语义上必要的
state。真实 logical state 仍必须写回，steady 仍必须读回。S10 删除的是 legacy 窄指令
和通用路径造成的额外请求。

### 7.3 bottleneck 含义

NCU 结果不支持“occupancy 提升”解释：active warps 从约 30.8% 略降到约 30.2%，
register 数也略增。它支持以下解释：

1. mainloop 的 activation/weight 读取和 BMMA 没变；
2. S10 压缩了 tail 的 global state request；
3. reciprocal 与通用分支被编译掉；
4. 更短的依赖链足以稳定加速 init；steady 的绝对变化太小，不能从 NCU 单次诊断
   duration 推导正式 speedup。

## 8. 数值一致性

### 8.1 kernel 级 exactness

微基准对 T1--T8 验证了两种调用：

- `emit_aux=false`：使用 S10 mode 1/2；
- `emit_aux=true`：S10 flag 打开，但显式回退 mode 0 legacy。

两种调用在所有 timestep 都满足：

- voltage bit-exact；
- cumulative bit-exact；
- tracer/code exact 或在不输出时保持不变；
- padding 为零；
- state pointer identity 保持。

`emit_aux=true` 的结果证明 fallback 与原语义兼容，不代表实现了 aux-on S10 专化。

### 8.2 端到端 ImageNet 1000 张

S7.5.3 与 S10 的 Top-1 曲线为：

| timestep | S7.5.3 Top-1 | S10 Top-1 | 变化 | prediction agreement | max logit error |
|---:|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 0.0 pp | 100% | 0 |
| T2 | 75.0% | 75.0% | 0.0 pp | 100% | 0 |
| T3 | 76.2% | 76.2% | 0.0 pp | 100% | 0 |
| T4 | 77.9% | 77.9% | 0.0 pp | 100% | 0 |
| T5 | 77.6% | 77.6% | 0.0 pp | 100% | 0 |
| T6 | 78.0% | 78.0% | 0.0 pp | 100% | 0 |
| T7 | 78.6% | 78.6% | 0.0 pp | 100% | 0 |
| T8 | 78.0% | 78.0% | 0.0 pp | 100% | 0 |

所有 timestep 的 mean absolute logit error 也为 0。就这 1000 张样本而言，S10
是逐 logits 完全等价，不只是 Top-1 相同。

使用的量化 checkpoint：

`/home/kang_you/binary_neuron/bgemm_bench/results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt`

使用的 SNN checkpoint：

`/home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth`

### 8.3 完整 ImageNet 50,000 张

使用 8 个互不重叠 shard，每个 shard 6,250 张，最终结果为：

| timestep | correct1 | Top-1 | correct5 | Top-5 |
|---:|---:|---:|---:|---:|
| T1 | 34,451 | 68.902% | 44,345 | 88.690% |
| T2 | 36,682 | 73.364% | 45,675 | 91.350% |
| T3 | 37,923 | 75.846% | 46,349 | 92.698% |
| T4 | 38,498 | 76.996% | 46,619 | 93.238% |
| T5 | 38,629 | 77.258% | 46,709 | 93.418% |
| T6 | 38,652 | 77.304% | 46,720 | 93.440% |
| T7 | 38,661 | 77.322% | 46,711 | 93.422% |
| T8 | 38,608 | 77.216% | 46,709 | 93.418% |

聚合器验证了：8 个 shard 构成完整不重叠索引覆盖、总样本恰好 50,000、所有 replay
invariant 均通过。上述 accuracy rows 与已有的 S7.5.2 50k artifact 完全相等。这里
报告的是 full-set accuracy 一致，不把它夸大为“保存了 50k paired logits 并逐值对比
S7.5.3”，因为本次没有保存这种 paired artifact。

### 8.4 实际 dispatch 与回归测试

S10 不是只作用于某一层或某个 timestep。最终 N1000 和每个 50k shard 的 graph
capture counter delta 都是：

| counter | 数量 | 对应含义 |
|---|---:|---|
| init specialization | 12 | 12 个 Transformer block x T1 |
| steady specialization | 84 | 12 个 block x T2--T8 |
| legacy aux fallback | 0 | production `emit_aux=false` 没有回退 |

此外，CUDA/Python 相关回归集共 `60 passed`。专门的 S10 测试覆盖 T1--T8 bit-exact、
`emit_aux=true` compatibility fallback，以及未满足 8-byte alignment 时拒绝进入专化路径。

## 9. Device-Tail 端到端 latency

### 9.1 协议

- runner：`DeviceTailEarlyExitCUDAGraph`；
- NVIDIA GeForce RTX 4090，`cuda:0`；
- 同一进程、同一 GPU，两个 variant 交替测量；
- T1--T8 每个 fixed horizon 各 300 samples；
- input 为 FP16；
- 外部 input conversion/staging 不计时；
- captured ingress D2D 计时；
- `perf_counter_ns` 包围 `replay_until` 与最终同步；
- forward 先 capture S7.5.3，再 capture S10；
- reverse 先 capture S10，再 capture S7.5.3。

为了避免“两个独立 median 相减”掩盖交替测量关系，下表使用每一对样本的
`S7.5.3 - S10` 差值再取 median。正数表示 S10 更快，负数表示 S10 更慢。

### 9.2 paired median delta

| horizon | forward 节省 | reverse 节省 | 符号一致 |
|---:|---:|---:|---|
| T1 | -0.882 us | -0.896 us | 是，均为轻微负值 |
| T2 | +1.277 us | -1.232 us | 否 |
| T3 | +4.362 us | -2.218 us | 否 |
| T4 | +3.976 us | +0.201 us | 是，但 reverse 近似为零 |
| T5 | +7.116 us | -0.951 us | 否 |
| T6 | +11.116 us | -1.958 us | 否 |
| T7 | +12.439 us | -1.062 us | 否 |
| T8 | +13.051 us | -1.172 us | 否 |

### 9.3 为什么不能宣称端到端加速

forward 中 T2--T8 看似随 timestep 累积出正收益，但 reverse capture 后除近零的 T4
外均变成负值。这个量级只占完整 graph 的很小比例，而且符号受 capture/address
placement 影响，说明差值尚未超过 CUDA Graph code placement、地址布局和系统噪声。

因此当前严格结论是：

- 孤立 QKV kernel：init 正反顺序都稳定变快；steady 为中性；
- 整网端到端：差值小于 capture/address-placement noise，尚无稳定 speedup；
- 不能用 forward 单次结果报告 S10 的端到端加速比；
- 也不能把 reverse 的轻微负值解释为 S10 稳定退化。

这并不矛盾。一次完整 inference 包含大量非 QKV kernel、Device-Tail launch 与 graph
节点；steady QKV 的正式差值只有约正负 0.0013 us，落到整网后会被 graph 布局噪声
完全覆盖。

## 10. 实现中遇到的问题与边界

### 10.1 aux 路径没有专化

生产路径采用 `emit_aux=false`，所以 S10 只为这条路径编译 mode 1/2。需要 aux 的
调试路径回退 legacy。优点是避免额外模板实例和资源组合；代价是 aux-on 调用没有
S10 性能收益。

### 10.2 64-bit IO 需要真实对齐

显式 `ld.global.u64`/`st.global.u64` 要求真实的 8-byte alignment。wrapper 对 S10
FP16 aux-off 路径检查地址和布局；不满足时直接报错，不能依赖 GPU 对未对齐访问的
容忍行为。显式 PTX 与 bit pack 同时规避了 C++ aliasing 风险。

### 10.3 寄存器增加但没有跨 occupancy cliff

64-bit bit pack、编译期专化后的 live values 使寄存器从 125 增到 128。当前仍是
2 CTA/SM 且无 spill，因此总体为正；未来继续向同一 kernel 融合更多操作时，必须重新
检查 register allocation，不能假设仍然安全。

### 10.4 NCU bytes 不能写成 DRAM bytes

本报告只把 `L1 requested bytes` 用作请求形态诊断。没有证据表明 DRAM payload 按
相同数值下降；主循环 weight/activation 流量没有被 S10 删除。

### 10.5 端到端信号太小

端到端正反 capture 符号翻转是本轮最重要的负面结果。后续若要主张整网收益，应采用
固定地址池、更多进程级重复和随机化 capture order，而不是只增加同一 graph 的 replay
次数。

## 11. 尚未完成的实验

以下项目仍未运行，不能用估计值替代：

- 将 64-bit voltage IO、state-mode 专化、host reciprocal、3D grid 四项分别关闭的
  单项 ablation；
- 多进程、随机 capture order 的端到端置信区间；
- 针对 DRAM 实际 bytes 的独立 NCU/NSYS 证明。

## 12. 结果与复现文件

### 12.1 实现文件

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu`
- `bgemm_bench/torch_extension/w5a1_bgemm.cpp`
- `bgemm_bench/torch_extension/native_qkv_stbif.py`
- `bgemm_bench/deploy_runtime.py`

### 12.2 benchmark 脚本

- `bgemm_bench/scripts/benchmark_snn_s10_qkv.py`
- `bgemm_bench/scripts/benchmark_snn_s10.py`
- `bgemm_bench/scripts/evaluate_s7_imagenet.py`

### 12.3 kernel 微基准 JSON

- `bgemm_bench/results/profiles/snn_s753_s10_qkv_forward_gpu0.json`
- `bgemm_bench/results/profiles/snn_s753_s10_qkv_reverse_gpu0.json`

### 12.4 Nsight Compute 报告

- `bgemm_bench/results/profiles/snn_s753_qkv_init_metrics_gpu0.ncu-rep`
- `bgemm_bench/results/profiles/snn_s753_qkv_steady_metrics_gpu0.ncu-rep`
- `bgemm_bench/results/profiles/snn_s10_qkv_init_metrics_gpu0.ncu-rep`
- `bgemm_bench/results/profiles/snn_s10_qkv_steady_metrics_gpu0.ncu-rep`

### 12.5 端到端 JSON

- `bgemm_bench/results/snn_s7_5_3_s10_forward_gpu0_20260812.json`
- `bgemm_bench/results/snn_s7_5_3_s10_reverse_gpu0_20260812.json`

### 12.6 完整 ImageNet 与 provenance

- `bgemm_bench/results/snn_s10_imagenet50k.json`
- `bgemm_bench/results/snn_s10_imagenet50k.csv`
- `bgemm_bench/results/snn_s10_imagenet50k_8gpu/shard-0.json` 至 `shard-7.json`

所有最终正式 JSON 都记录源码与 extension binary SHA-256。当前统一版本为：

| 对象 | SHA-256 |
|---|---|
| `w5a1_bgemm_kernel.cu` | `385f218cc3d5531cb13da780285e73eb162b941ffa65e2c6695b50c58060a6f2` |
| `w5a1_bgemm.cpp` | `f52ca7c90ec49730fd44e79870fea98835839f87b2535da089de0fa201101699` |
| `native_qkv_stbif.py` | `6b739add9839d4ea6be5145c41124db7584423172722fc945f0fba7c0e1c9b89` |
| `deploy_runtime.py` | `463c08f790a5c469d5ec3621cdb6499813d16cf943e0ccd3b768308852888132` |
| compiled extension `.so` | `461167615e19e4f6ff32570716d4832ceb6db22fb6fafc6ff7d6c631e00065c0` |

## 13. 最终判断

S10 是一个通过完整 50k accuracy 验证、资源边界安全的 QKV tail 工程优化。编译期
state mode、显式 64-bit voltage IO、host reciprocal 与 3D grid 使 init kernel 在正反
capture 顺序下都稳定提升约 `2.58%--2.86%`；steady kernel 则与零收益不可区分，因为
不可删除的 persistent-state 更新和未变化的 W4A2 mainloop 仍占主导。

因此可以把 S10 表述为“init QKV 融合尾部的稳定 kernel 优化”，但不能表述为已经
获得稳定整网 speedup。完整 ImageNet 精度已经闭环；剩余不确定性是性能信号，而不是
功能正确性。
