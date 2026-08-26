# SNN S7.5.2：QKV W4A2 Linear + ST-BIF 融合优化

## 1. 结论

S7.5.2 从 **S7.5** 出发，保留 S7.5 的 fused FC1、全部普通 linear
优化和 Device-Tail 图执行，只把每个 attention block 中原本分离的
`QKV W4A2 linear` 与 `Q/K/V ST-BIF` 合成一个 CUDA kernel。

正式实现满足以下约束：

- 12 个 Transformer block 全部启用；
- T1 到 T8 全部启用，不按 block 或 timestep 选择性调度；
- QKV 的 BMMA 数量、W4 weight 读取和 A2 读取不变；
- 不产生 `[197,2304]` 的 dense FP16 QKV 中间张量；
- FP16 voltage 和 INT8 cumulative state 与 S7.5 逐 bit 一致；
- FC1 继续使用 S7.5 fused FC1，不采用解除 FC1 fusion 的 S7.5.1。

RTX 4090 上的正式 ABBA 结果为：

| 指标 | S7.5 | S7.5.2 | 收益 |
|---|---:|---:|---:|
| 单 block QKV+ST-BIF init | 6.103040 us | 4.459520 us | 1.368542x |
| 单 block QKV+ST-BIF steady | 5.906416 us | 4.604280 us | 1.282810x |
| 端到端 T1 | 0.458475 ms | 0.441145 ms | 17.331 us / 3.780% |
| 端到端 T2 | 1.025090 ms | 0.987310 ms | 37.780 us / 3.685% |
| 端到端 T8 | 4.458996 ms | 4.305922 ms | 153.074 us / 3.433% |

因此，QKV fusion 是明确的正优化。它的来源不是减少 Tensor Core 计算，而是删除
dense QKV 的 global-address 写回/重读、删除独立 ST-BIF kernel launch，并让刚生成的
FP16 QKV tile 在 shared memory 中直接进入状态更新。

## 2. S7.5 与 S7.5.2 的数据流

ViT-B 的每个 QKV linear 为：

$$
[197,768]\times[768,2304]\rightarrow[197,2304].
$$

其中输出通道可以自然拆成 3 个 route、12 个 head、每个 head 64 个通道：

$$
2304=3\times12\times64.
$$

### 2.1 S7.5

```text
packed A2 input
    -> S7.5 W4A2 QKV kernel
    -> dense FP16 QKV 写到 global address
    -> standalone vector ST-BIF 再读 dense QKV
    -> FP16 voltage + INT8 cumulative state
```

### 2.2 S7.5.2

```text
packed A2 input
    -> S7.5 W4A2 QKV mainloop
    -> FP16 tile 暂存在当前 CTA 的 shared transpose buffer
    -> 同一个 kernel 内执行 vector ST-BIF
    -> FP16 voltage + INT8 cumulative state
```

S7.5.2 没有把 ST-BIF 提前到整数 accumulator 上执行。它先按 S7.5 完全相同的
FP16 scale/bias 顺序生成 QKV 值，再消费 shared FP16 tile，因此没有改变数值边界。

## 3. 保留的 S7.5 QKV 主循环

S7.5.2 没有复用早期的 FP32 fused-QKV prototype，而是在成熟的 S7.5 普通 QKV
模板上增加 fused epilogue。保留的优化包括：

- CTA tile 为 M32 x N64；
- 每个 CTA 8 个 warp，grid 为 `ceil(197/32) x (2304/64) = 7 x 36`，
  共 252 个 CTA；
- K768 编译期专化为三个 K256 pipeline tile；
- positive/negative 双 accumulator；
- W4 的 4 个 two's-complement weight plane 完全展开；
- 同一个 A+/A- fragment 跨 4 个 weight plane 复用；
- global-to-shared 双缓冲；
- shared transpose buffer 与 mainloop stage 生命周期覆盖。

一个 stage 的逻辑内容为：

$$
\underbrace{32\times256\times2/8}_{A^+,A^-}=2048\ \mathrm{B},
$$

$$
\underbrace{64\times256\times4/8}_{W4}=8192\ \mathrm{B}.
$$

所以每 stage 为 10 KiB，双 stage 共 20 KiB。FP16 transpose tile 使用带 8 列
padding 的布局：

$$
32\times(64+8)\times2=4608\ \mathrm{B},
$$

它在 mainloop 完成后复用相同的 dynamic shared memory，而不是额外叠加 4.5 KiB。

## 4. 融合 epilogue 如何工作

每个 N64 CTA 恰好对应一个 `(route, head)`：

```text
route = n_block / 12       # Q、K 或 V
head  = n_block % 12
```

### 4.1 保持 FP16 linear 运算顺序

对每个输出元素，先使用与普通 S7.5 QKV 相同的 FP16 epilogue：

$$
s_n=\mathrm{FP16}\left(s_A\times s_{W,n}\right),
$$

$$
y_{m,n}=\mathrm{FP16}\left(
\mathrm{FP16}(c_{m,n})\times s_n+b_{t,n}
\right).
$$

这里 $c_{m,n}$ 是 4 个 W4 plane 与 A+/A- BMMA 合并后的 INT32 accumulator，
$b_{t,n}$ 仍由原来的 `bias_for_timestep(t)` 提供，所以逐 timestep bias 语义不变。

### 4.2 直接更新 ST-BIF state

随后使用 route 对应的 threshold、上下界和初始 voltage：

$$
u_t=\mathrm{FP16}\left(
v_t+\mathrm{FP16}\left(y_t\times\mathrm{FP16}(1/\theta)\right)
\right),
$$

$$
z_t=
\begin{cases}
+1,&u_t\ge 1\ \land\ q_t<q_{\max},\\
-1,&u_t<0\ \land\ q_t>q_{\min},\\
0,&\text{otherwise},
\end{cases}
$$

$$
v_{t+1}=\mathrm{FP16}(u_t-z_t),\qquad
q_{t+1}=q_t+z_t.
$$

正式 IMMA attention 路径只需要 padded INT8 cumulative state，因此
`emit_aux=False` 时继续省略未被消费的 unpadded tracer 和 per-step code 写回；
这是 S7.5 已有策略，两版都启用，不把它重复计为 S7.5.2 收益。

### 4.3 vector epilogue

最终实现让每个 thread 处理连续 4 个 channel：

- 两个 `half2` load 读取 4 个 FP16 QKV 值；
- 两个 `half2` load/store 更新 4 个 FP16 voltage；
- 一个 `char4` load/store 更新 4 个 INT8 cumulative trace；
- M32 x N64 tile 共 512 个四元素 vector，256 threads 各处理 2 个 vector。

这种布局与 standalone vector ST-BIF 一致，同时保持 QKV tile 的连续访问。

## 5. 删除了多少工作

每个 block、每个 timestep 的 dense QKV 元素数为：

$$
197\times2304=453888.
$$

删除一次 FP16 store 和一次 FP16 reload：

$$
2\times453888\times2=1815552\ \mathrm{B}
=1.731445\ \mathrm{MiB}.
$$

12 个 block 每 timestep 共删除：

$$
12\times1815552=21786624\ \mathrm{B}
=20.777344\ \mathrm{MiB}.
$$

到 T8 累计为：

$$
8\times20.777344=166.218750\ \mathrm{MiB}.
$$

这些数字是被删除的 **global-address/L2 handoff**，不能直接写成 DRAM traffic；
原路径中的 dense QKV 很可能有相当部分命中 L2。

计算侧保持不变：

| 范围 | S7.5 | S7.5.2 |
|---|---:|---:|
| BMMA / block / timestep | 96,768 | 96,768 |
| QKV CTA | 252 | 252 |
| QKV+state kernel node / block / timestep | 2 | 1 |
| QKV+state CTA / block / timestep | 252 + 468 | 252 |

也就是说，S7.5.2 把状态更新分摊进本来就存在的 252 个 QKV CTA，并删除独立
ST-BIF 的 468 个 CTA；没有减少 QKV 的 weight、activation 或 BMMA 工作。

## 6. 资源审计

`cuobjdump --dump-resource-usage` 对最终 FP16 fused specialization 的结果为：

| 指标 | S7.5 ordinary QKV | S7.5.2 fused QKV |
|---|---:|---:|
| registers / thread | 125 | 125 |
| stack | 0 B | 0 B |
| local memory | 0 B | 0 B |
| dynamic shared | 20 KiB | 20 KiB |
| block threads | 256 | 256 |
| register 上限 | 2 CTA/SM | 2 CTA/SM |

RTX 4090 每个 SM 有 65,536 个 32-bit register，因此：

$$
\left\lfloor\frac{65536}{125\times256}\right\rfloor=2\ \mathrm{CTA/SM}.
$$

融合没有造成 register spill，也没有把 ordinary QKV 的 2-CTA residency 降成
1 CTA。这一点很重要：收益来自真正删除 handoff/launch，而不是以 occupancy 退化
交换得到。

## 7. 单算子 ABBA benchmark

协议：RTX 4090 GPU 1，warmup 20，300 rounds，100 operations/graph，
每 round 10 次 replay；分别用正向和反向 capture order，表中为两个顺序 median
的算术平均。

| phase | ordinary QKV | standalone ST-BIF | measured S7.5 pair | S7.5.2 fused | 节省 | speedup | reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| init | 3.983872 us | 2.158592 us | 6.103040 us | 4.459520 us | 1.643520 us | 1.368542x | 26.9295% |
| steady | 3.993088 us | 1.959936 us | 5.906416 us | 4.604280 us | 1.302136 us | 1.282810x | 22.0461% |

`ordinary + standalone` 与真正的 pair graph 相差不足 0.8%，正式节省始终使用
`measured pair - fused`，没有用两个独立测量值相加来夸大收益。

## 8. 端到端 ABBA benchmark

协议：同一 quantized checkpoint 与 bias-allocation checkpoint，ImageNet validation
stratified N=1000、seed=1701，fixed-horizon Device-Tail T1--T8，warmup 20、
每个 capture order 每个 horizon 300 次正式计时。

| T | S7.5 (ms) | S7.5.2 (ms) | 累计节省 (us) | speedup | 本 timestep 节省 (us) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.458475 | 0.441145 | 17.331 | 1.039286x | 17.331 |
| 2 | 1.025090 | 0.987310 | 37.780 | 1.038265x | 20.449 |
| 3 | 1.597180 | 1.539983 | 57.196 | 1.037141x | 19.417 |
| 4 | 2.169162 | 2.091983 | 77.179 | 1.036893x | 19.983 |
| 5 | 2.740120 | 2.642979 | 97.142 | 1.036755x | 19.963 |
| 6 | 3.311917 | 3.196793 | 115.124 | 1.036012x | 17.982 |
| 7 | 3.886546 | 3.752566 | 133.980 | 1.035704x | 18.856 |
| 8 | 4.458996 | 4.305922 | 153.074 | 1.035550x | 19.094 |

T2--T8 的 steady timestep 平均节省 19.392 us，即约 1.616 us/block；它与
单 block microbenchmark 的 1.302 us 方向和数量级一致，差值来自完整图中的 cache、
并发和 launch scheduling 交互。

### 8.1 CUDA Graph 结构

| timestep graph | S7.5 kernel nodes | S7.5.2 kernel nodes | 差值 |
|---:|---:|---:|---:|
| T1 graph | 105 | 93 | -12 |
| T2 graph | 101 | 89 | -12 |
| T3--T8 graph | 99 | 87 | 每张图 -12 |

这严格对应每个 timestep 的 12 个 block 各删除一个 standalone ST-BIF node，证明
实现不是只优化某个 block 或某个 timestep。

## 9. 精度与状态正确性

N=1000 的两版 Top-1 完全相同：

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Top-1 (%) | 70.5 | 75.0 | 76.2 | 77.9 | 77.6 | 78.0 | 78.6 | 78.0 |

对每个 timestep：

- maximum/mean absolute logit error 均为 0；
- prediction agreement 为 100%；
- micro test 的 FP16 voltage 与 padded INT8 cumulative 逐 bit 相同；
- T1 从 poisoned voltage/cumulative state 启动仍完全重置；
- token 197--207 的 cumulative padding 保持为 0；
- 网络计算张量中 FP32 元素数为 0，仅 Device-Tail 控制区有 16 个 FP32 scalar。

### 9.1 完整 ImageNet-50k

最终还使用 8 张 RTX 4090 对完整 ImageNet validation set 做了互斥分片验证；每个
shard 为 6250 张，总计 50,000 张，索引集合是完整且不重叠的覆盖。

| T | Top-1 (%) | Top-5 (%) | Top-1 correct / 50000 |
|---:|---:|---:|---:|
| 1 | 68.902 | 88.690 | 34,451 |
| 2 | 73.364 | 91.350 | 36,682 |
| 3 | 75.846 | 92.698 | 37,923 |
| 4 | 76.996 | 93.238 | 38,498 |
| 5 | 77.258 | 93.418 | 38,629 |
| 6 | 77.304 | 93.440 | 38,652 |
| 7 | 77.322 | 93.422 | 38,661 |
| 8 | 77.216 | 93.418 | 38,608 |

这 8 个 Top-1/Top-5 correct count 与同 checkpoint、同数据索引的既有 S7.2
full-set artifact 完全相同；而前述 N=1000 paired run 又证明 S7.5 与 S7.5.2 的
logits 逐元素完全相同。8 个 shard 的 state identity、cache sealing、request/step
计数等 replay invariants 全部通过，且每个 shard 都记录
`BGEMM_S7_5_2_FUSED_QKV_STBIF=1`。

## 10. 优化过程中出现的负优化

早期 fused-QKV prototype 不能直接作为 S7.5.2：它使用 FP32 scale/bias/voltage、
旧 mainloop、额外 padding CTA，而且只接入 T1。第一版 S7.5 FP16 融合虽然保留了
新 mainloop，但 fused epilogue 让每个 thread 串行处理 8 个 scalar：

- 重复执行 64-bit index 运算；
- 使用 scalar FP16 load/arithmetic/store；
- 状态更新形成更长的单 thread dependency chain。

该版本没有 register spill，但真实端到端表现为 T1 节省 18.963 us，随后收益持续
下降，到 T8 **反而增加 61.834 us**。这说明“减少一个 kernel node”本身不足以保证
fusion 有收益，融合后的 epilogue 也必须匹配原 standalone kernel 的向量化布局。

将 epilogue 改为 4-channel `half2 + char4` 后，T1--T8 全部恢复正收益，形成当前
正式 S7.5.2。

## 11. 代码位置

- fused template 与 FP16 ST-BIF epilogue：
  `torch_extension/w5a1_bgemm_kernel.cu:485`、
  `torch_extension/w5a1_bgemm_kernel.cu:2954`；
- S7.5 M32xN64 dispatch：
  `torch_extension/w5a1_bgemm_kernel.cu:4135`；
- Python operator contract：
  `torch_extension/native_qkv_stbif.py:233`；
- deploy runtime 的 packed producer/state cache 接线：
  `deploy_runtime.py:3167`；
- attention 对全部 timestep 的调用：
  `scripts/eval_snn_timesteps.py:1745`；
- poisoned-state T1--T8 回归测试：
  `tests/test_w4_qkv_stbif_fused.py:218`。

## 12. 复现命令与 artifacts

单算子正反顺序与汇总脚本：

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_snn_s7_5_2_kernels.py \
  --rounds 300 --output results/profiles/snn_s7_5_s7_5_2_qkv_fusion_forward_gpu1.json
CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_snn_s7_5_2_kernels.py \
  --rounds 300 --reverse-config-order \
  --output results/profiles/snn_s7_5_s7_5_2_qkv_fusion_reverse_gpu1.json
python scripts/summarize_snn_s7_5_2_kernel_abba.py \
  --forward results/profiles/snn_s7_5_s7_5_2_qkv_fusion_forward_gpu1.json \
  --reverse results/profiles/snn_s7_5_s7_5_2_qkv_fusion_reverse_gpu1.json \
  --output results/profiles/snn_s7_5_s7_5_2_qkv_fusion_abba_gpu1.json
```

正式机器可读结果：

- `results/profiles/snn_s7_5_s7_5_2_qkv_fusion_abba_gpu1.json`；
- `results/snn_s7_5_s7_5_2_qkv_fusion_abba_imagenet1k_timing300_gpu1.json`；
- 对应 forward/reverse 原始 JSON 保存在相同目录；
- full ImageNet-50k 结果见
  `results/snn_s7_5_2_imagenet50k.json` 及其 8 个 shard。

## 13. 最终判断

S7.5.2 是一个统一、可解释且精度等价的优化：所有 QKV 的 Tensor Core 工作保持
不变，收益明确来自将 QKV producer 与 ST-BIF consumer 放进同一个 M32xN64 CTA，
从而删除 12 个独立 kernel node/timestep 和 20.777 MiB/timestep 的逻辑 dense-QKV
handoff。与解除 FC1 fusion 的消融相反，正式版本同时保留 FC1 fusion 和新的 QKV
fusion。
