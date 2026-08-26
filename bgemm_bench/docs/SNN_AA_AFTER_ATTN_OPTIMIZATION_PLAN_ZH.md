# SNN AA / After-Attention 专项优化计划

## 1. 目标

本文给出当前 S4.3 SNN 中 `AA / after-attention` 路径的专项优化计划。
优化必须满足以下原则：

1. 对 T1--T8 的每个 timestep 通用，不依赖早退或减少模型工作量；
2. 固定使用同一个 ViT-B/16 checkpoint、输入、CUDA Graph 和精度协议；
3. 优先实施数学和位级等价优化；
4. 改变 FP16 递归舍入顺序的方案必须单独标记，不能和等价优化混合归因；
5. 单 kernel 变快但端到端变慢的方案直接回退；
6. 保持 CUDA Graph 固定地址、Device Tail Launch 和中间 timestep 早退兼容。

计划不再重复已经完成或已经证伪的优化：

- 当前 fused AA epilogue 已由全部 8 个 warp 协同执行；
- 当前 epilogue 已把 4 组独立 state load 改成两阶段 ILP 调度；
- `AA warps=4/8/16` 已经实测，8 warp 最优；
- `emit_auxiliary_outputs=False` 已经禁止 score、attention frame、AV delta
  和 scaled AV delta 的实际写回；
- W3A2、bit-serial 和单纯降低 attention 乘法位宽已经测得更慢，不作为
  当前主线。

主要代码：

- [imma_aa.py](../torch_extension/imma_aa.py)
- [imma_aa_kernel.cu](../torch_extension/imma_aa_kernel.cu)
- [deploy_runtime.py](../deploy_runtime.py)
- [test_imma_aa.py](../tests/test_imma_aa.py)
- [test_aa_output_pack_deploy_integration.py](../tests/test_aa_output_pack_deploy_integration.py)

相关基线文档：

- [SNN_S4_3_ALL_FP16_OPTIMIZATION_ZH.md](SNN_S4_3_ALL_FP16_OPTIMIZATION_ZH.md)
- [SNN_T1_QANN_BREAKDOWN_ZH.md](SNN_T1_QANN_BREAKDOWN_ZH.md)
- [T4_BEATS_QANN_PLAN.md](T4_BEATS_QANN_PLAN.md)

## 2. 当前算子与状态

### 2.1 单个 Transformer block 的计算

对每个 head，当前输入为：

```text
Q_state, K_state, V_state: INT8 [197, 64]
```

AA kernel 在一个 launch 中完成：

```text
Q_state @ K_state^T
        |
        v
attention neuron / attention tracer
        |
        v
Attention_state @ V_state
        |
        v
AV_current - AV_previous
        |
        v
after-attention ST-BIF
        |
        v
positive/negative bit-plane pack
        |
        v
W4A2 projection
```

其中：

```text
score_t      = Q_state_t @ K_state_t^T
A_t          = attention_neuron(score_t, A_tracer_(t-1))
AV_current_t = A_t @ V_state_t
delta_t      = AV_current_t - AV_previous
```

after-attention 当前使用以下递归：

```text
scaled_t      = float(delta_t) * output_scale
normalized_t  = scaled_t / after_attn_threshold
accumulated_t = voltage_(t-1) + normalized_t

code_t = +1,  accumulated_t >= 1 and tracer_(t-1) < qmax
       = -1,  accumulated_t < 0  and tracer_(t-1) > qmin
       =  0,  otherwise

voltage_t = accumulated_t - code_t
tracer_t  = tracer_(t-1) + code_t
```

最终 `code_t in {-1, 0, +1}` 被打包为两个 bit-plane，直接交给 projection
的 W4A2 kernel。

### 2.2 当前持久状态

ViT-B/16 使用 12 个 block、12 个 head、197 个 token、每个 head 64 维。
after-attention 每层有效元素数为：

```text
12 * 197 * 64 = 151,296 elements
```

全网络 12 层为：

```text
1,815,552 elements
```

当前主要状态及每个稳态 timestep 的逻辑读写量如下：

| 状态 | dtype | 全网络容量 | 每步读+写 |
|---|---:|---:|---:|
| `previous_av` | INT32 | 7.26 MB | 14.52 MB |
| `after_attn_voltage` | FP16 | 3.63 MB | 7.26 MB |
| `after_attn_tracer` | FP16 | 3.63 MB | 7.26 MB |
| `attention_state`，按 208×208 padding | INT8 | 6.23 MB | 约 12.46 MB |

这里是逻辑字节数，不等同于实际 DRAM 流量。当前 kernel 的主要问题是
transaction latency、依赖链和小 grid，不应按字节比例直接估算 latency。

### 2.3 当前性能口径

S4.3 文档中的 device-time：

| Horizon | 12 层 AA/after-attention 合计 |
|---|---:|
| T1 | 67.417 us |
| T4 | 507.698 us |

由此近似得到一个新增稳态 timestep：

```text
(507.698 - 67.417) / 3 = 146.760 us / step
```

约等于：

```text
12.23 us / block / steady step
```

T1 初始化时不读取旧 `previous_av/voltage/tracer`，所以明显比后续 timestep
便宜。优化必须分别报告：

- `t0` 初始化 kernel；
- `t1--t7` 稳态 kernel；
- T1、T2、T4、T8 完整 CUDA Graph；
- early-exit 平均延迟。

注意：当前 working tree 已包含 S4.3 文档之后的 8-warp epilogue 和两阶段
load 调度。正式动手前必须重新生成一次 `AA0` 基线，不能直接把旧的
507.698 us 当成当前代码的绝对值。

## 3. 总体目标

### 3.1 性能目标

以重新测量的 `AA0` 为准，目标分三级：

| 级别 | 稳态 AA 目标 | 对完整 T4 的目标 | 说明 |
|---|---:|---:|---|
| 最低可接受 | 至少快 10% | 至少节省 40 us | 低风险等价优化 |
| 主目标 | 快 20%--25% | 节省 80--110 us | 加入 state/layout 优化 |
| 挑战目标 | 快 30% 以上 | 节省 120--150 us | 需要状态消除 |

按 S4.3 旧基线外推，若稳态 AA 从 146.8 us 降到 100--120 us：

| Horizon | 预计端到端节省 |
|---|---:|
| T1 | 约 3--10 us |
| T4 | 约 80--140 us |
| T8 | 约 190--330 us |

这些只是目标区间，不是实测结果；不同优化的收益重叠，不能直接相加。

### 3.2 正确性目标

优化分成两类。

#### E 类：严格等价

必须满足：

- `attention_state` 逐元素一致；
- `previous_av`、voltage、tracer 逐元素或逐 bit 一致；
- projection 输入 P/N plane 逐 bit 一致；
- T1--T8 每层输出一致；
- 最终 logits 和预测一致。

#### N 类：改变数值递归契约

例如删除 FP16 voltage 后用累计 AV 直接重建状态。此类优化不能声明
bit-exact，必须满足：

- 先用 1,000 张固定 ImageNet 子集筛选；
- 再进行完整 ImageNet validation；
- 分别报告 T1--T8 accuracy；
- 报告逐 timestep prediction agreement；
- 报告首次分叉的 block、tensor 和 timestep；
- 默认要求完整验证集 Top-1 相对当前基线不下降；若存在下降，不能默认启用。

## 4. 实验基础设施：AA0

正式优化前先补齐一个独立的 AA microbenchmark，建议新增：

```text
scripts/benchmark_imma_aa_after_attn.py
```

它必须支持：

1. 从真实模型抓取 12 层 T1--T8 的 Q/K/V state 和 recurrent state；
2. 单独回放一个 block，也能连续回放 12 个 block；
3. 分开测量初始化 step 与稳态 step；
4. 使用 CUDA Event，warmup 至少 100 次，测量至少 1,000 次；
5. 输出 median、p10、p90、标准差和每 block 时间；
6. 同进程执行 `A/B/A/B`，避免跨进程 GPU 频率漂移；
7. 支持 CUDA Graph 固定地址回放；
8. 输出状态字节数、workspace 字节数和 kernel launch 配置；
9. 保存 JSON，不只打印终端结果。

建议给后续候选增加独立环境开关：

```text
BGEMM_AA_EXACT_CUTOFF=0/1
BGEMM_AA_PRUNE_PADDING=0/1
BGEMM_AA_INT8_TRACER=0/1
BGEMM_AA_DIRECT_CUMULATIVE=0/1
BGEMM_AA_PACKED_ATTN_STATE=0/1
BGEMM_AA_PIPELINED_EPILOGUE=0/1
```

每次只打开一个开关做归因；最终再测试组合版本。

Nsight Compute 至少采集：

```text
sm__warps_active.avg.pct_of_peak_sustained_active
smsp__warp_issue_stalled_long_scoreboard_per_warp_active
smsp__warp_issue_stalled_barrier_per_warp_active
smsp__inst_executed_pipe_tensor
smsp__inst_executed_pipe_alu
smsp__inst_executed_pipe_fma
l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum
l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum
lts__t_bytes.sum
dram__bytes.sum
```

必须同时保留 kernel duration。AA 已经证明不是简单的 occupancy 问题，
不能只看 achieved occupancy 判断优化是否有效。

## 5. 优化 AA1：attention neuron 使用预计算整数 cutoff

优先级：**P0**

类型：**E，严格等价**

### 5.1 当前问题

当前每个 QK score 都执行：

```cpp
lhs = 2 * score_scale_num * score;
positive_boundary = score_scale_den * (2 * tracer + 1);
negative_boundary = score_scale_den * (2 * tracer - 1);
```

这些计算使用 INT64。实际 `attention_max=2`，tracer 只可能是 0、1、2，
所以同一层、同一个 tracer 对应的边界是常量，不需要对每个
`[head,row,col]` 元素重复计算。

### 5.2 等价变换

令：

```text
L = 2 * score_scale_num > 0
R_pos(t) = score_scale_den * (2*t + 1)
R_neg(t) = score_scale_den * (2*t - 1)
```

原正向判断：

```text
L * score >= R_pos(t)
```

对整数 score 严格等价于：

```text
score >= ceil(R_pos(t) / L)
```

原负向判断：

```text
L * score < R_neg(t)
```

严格等价于：

```text
score < ceil(R_neg(t) / L)
```

因此可以在 CPU/初始化阶段预计算：

```text
positive_cutoff[0..2]
negative_cutoff[0..2]
```

kernel 内只保留两个 INT32 compare，不再做逐元素 INT64 multiply。

### 5.3 实现步骤

1. 在 layer metadata 初始化时计算带符号的 `ceil_div`；
2. 将 3 个 positive 和 3 个 negative cutoff 放入 kernel 参数；
3. 保留旧公式作为环境开关回退路径；
4. 对 score 的完整可达范围做 CPU 穷举，证明两个判断一致；
5. 比较 12 层 T1--T8 的 `attention_state` 和 P/N plane。

### 5.4 验收

- 所有 cutoff 判断逐元素 exact；
- kernel SASS 中不再出现该路径的 64-bit multiply；
- 稳态 AA 至少快 2%；若低于 1%，保留代码只会增加维护成本，应回退。

预期收益：约 **2--8 us/steady step**，以实测为准。

## 6. 优化 AA2：删除部署路径未使用的 auxiliary workspace

优先级：**P0**

类型：**E，严格等价**

### 6.1 当前问题

部署路径已经设置：

```text
emit_auxiliary_outputs=False
```

所以 kernel 不写：

- `score`；
- `attention_frame`；
- `av_delta`；
- `scaled_av_delta`。

但 `ImmaAAState` 仍然实际分配这些 tensor。12 个 block 的大致容量为：

| workspace | 全网络容量 |
|---|---:|
| INT32 score | 24.92 MB |
| INT8 attention frame | 5.59 MB |
| INT32 AV delta | 7.26 MB |
| FP16 scaled AV delta | 3.63 MB |
| 合计 | **41.40 MB** |

它们虽然没有 kernel 写流量，但会占用显存地址空间，并可能影响 allocator、
L2 驻留和 CUDA Graph 的长期内存布局。

### 6.2 实现步骤

1. 给 `ImmaAAState` 增加 deploy-only 精简状态；
2. C++/CUDA API 在 `kEmitAuxiliaryOutputs=false` 时接受空 tensor 或 dummy
   pointer，不再要求完整容量；
3. `deploy_runtime.py` 不再通过 `state.scaled_av_delta.reshape(...)`
   推导输出形状，直接由 `batch/heads/tokens/head_dim` 推导；
4. debug/诊断路径继续保留完整 workspace；
5. 检查 CUDA Graph capture 后所有指针固定；
6. 报告 `torch.cuda.max_memory_allocated()` 和 graph pool 容量。

### 6.3 验收

- deploy-only 模式减少约 41 MB 网络 workspace；
- debug 模式行为不变；
- P/N plane、logits 和 accuracy exact；
- 如果端到端 latency 没有变化，仍可因显存收益保留，但不能记作加速。

预期直接 latency 收益：**0--3% AA**，主要收益是显存和 L2 容量。

## 7. 优化 AA3：删除确定无消费者的 padding 写

优先级：**P0**

类型：**E，严格等价，但必须先证明 consumer 不读取**

### 7.1 候选写回

当前 attention state 按 208×208 存储，而逻辑 token 是 197：

```text
208^2 - 197^2 = 4,455 padded elements / head
```

当前 kernel 对 padding attention state 仍写零。全网络每步大约有：

```text
4,455 * 12 heads * 12 blocks = 641,520 bytes
```

无效 global store。

此外，projection 输入按 768 channel 有效、1024 bit padding。列 padding 和
197→256 的 trailing rows 还会产生约 0.3 MB/step 的清零写。

### 7.2 不能直接删除的原因

CUDA Graph 会重复复用同一块 buffer。如果 projection consumer 仍以 coarse
tile 读取 1024 bit 或读取 padded row，停止清零会让旧 timestep 的脏数据进入
下游。因此必须先审计：

- projection W4A2 activation load 是否按逻辑 `K=768` predicate；
- projection 是否按逻辑 `M=197` predicate；
- sparse metadata 是否读取 padding；
- debug 和 dense fallback 是否读取 padding；
- T1 初始化是否依赖完整 buffer overwrite。

### 7.3 实现步骤

1. 用 poison test 把所有 padding 填为非零随机值；
2. 在不运行 padding clear 的情况下执行 projection；
3. 比较 projection accumulator、输出和下一层 state；
4. 仅对证明不会被读取的区域删除 global store；
5. shared-memory `a_tile` 的 padding 仍必须写零，因为 AV WMMA 的 K
   维度使用 208；
6. 保留环境开关用于 graph replay A/B。

### 7.4 验收

- poison padding 不影响有效输出；
- P/N 有效区域逐 bit exact；
- kernel store transaction 数下降；
- 若 AA 时间收益低于噪声，不继续做复杂布局改造。

预期收益：约 **1--4 us/steady step**。

## 8. 优化 AA4：after-attention tracer 改为 INT8 并重排 state

优先级：**P1**

类型：**E，数值等价；性能必须实测**

### 8.1 数值依据

after-attention tracer 只保存累计离散 code，范围为：

```text
[qmin, qmax] = [-2, 2]
```

FP16 中保存的 tracer 始终是整数，因此改为 INT8 不损失信息。

### 8.2 为什么不能只改 dtype

旧实验已经表明，单纯把 tracer 从 FP32/FP16 缩窄可能是负优化：

- memory transaction 数不一定减少；
- 增加类型转换；
- 两个独立数组仍需要两条 load/store 指令流；
- 小 grid 下 latency 无法被足够多 warp 隐藏。

因此必须同时比较以下布局：

```text
A. 当前 SoA:
   half voltage[]
   half tracer[]

B. 缩窄 SoA:
   half voltage[]
   int8 tracer[]

C. 32-bit AoS:
   struct {
       half voltage;
       int8 tracer;
       int8 padding;
   }
```

布局 C 的逻辑字节数与当前两个 FP16 数组相同，但每个元素只需要一条
32-bit state load/store 流，可能减少 transaction 和依赖指令。

### 8.3 实现步骤

1. 在 fused deploy path 增加专用 state 类型，不修改通用 STBIF 接口；
2. tracer 比较和更新直接使用整数；
3. 分别实现 B、C 两种 layout；
4. 保持每线程处理元素和 ballot 映射不变；
5. 使用 Nsight Compute 比较 load/store 指令和 long-scoreboard stall；
6. 只有 kernel 和端到端都变快才保留。

### 8.4 验收

- tracer 数值、voltage bit pattern 和 P/N plane exact；
- graph reset/poison test 通过；
- 至少节省 3% 稳态 AA，否则回退到当前 FP16 SoA。

预期收益：**0--8 us/steady step**。这是需要实测的布局实验，不应提前承诺。

## 9. 优化 AA5：用累计 AV 直接重建 ST-BIF，删除 previous_av 和 voltage

优先级：**P1，最高潜在收益**

类型：**N，会改变当前 FP16 递归舍入契约**

### 9.1 数学不变量

忽略有限精度舍入时：

```text
voltage_t + tracer_t
  = 0.5 + sum_{i=1..t}(delta_i * output_scale / threshold)
```

又因为：

```text
sum(delta_i) = AV_current_t
```

所以：

```text
charge_t = 0.5 + AV_current_t * output_scale / threshold
residual_t = charge_t - tracer_(t-1)
```

可以直接判断：

```text
code_t = +1, residual_t >= 1 and tracer_(t-1) < qmax
       = -1, residual_t < 0  and tracer_(t-1) > qmin
       =  0, otherwise

tracer_t = tracer_(t-1) + code_t
```

因此不再需要：

- `previous_av`；
- `after_attn_voltage`；
- `delta = current - previous`；
- 每步 voltage load/store。

如果 tracer 同时改为 INT8，全网络 steady-step state traffic 理论上从：

```text
previous_av INT32 r+w + voltage FP16 r+w + tracer FP16 r+w
= 29.05 MB/step
```

下降到：

```text
tracer INT8 r+w = 3.63 MB/step
```

逻辑上减少约 **25.42 MB/step**，同时删除一条长 state dependency chain。

### 9.2 数值风险

当前实现每个 timestep 都执行：

```text
INT32 -> FP32
FP32 multiply
FP32 division
FP32 add
FP16 voltage store
```

下一步再从 FP16 voltage 载入。累计 AV 直接重建会改变：

- 每个 timestep 的 FP16 voltage 舍入；
- multiply/divide 的执行顺序；
- 临界阈值附近的 code；
- 后续所有 timestep 的 tracer 轨迹。

因此该变换在实数数学上等价，但通常不可能对当前 FP16 递归做到无条件
bit-exact。

### 9.3 两个候选实现

#### AA5a：预计算 FP32 gain

```text
gain = output_scale / after_attn_threshold
charge = 0.5 + float(AV_current) * gain
```

优点是实现简单、删除 division；缺点是改变舍入顺序。

#### AA5b：整数有理数 charge

把每层 gain 表示为：

```text
gain = numerator / denominator
```

比较时不执行除法：

```text
2 * numerator * AV_current
```

与由 tracer 和 denominator 构造的整数边界比较。这样可以建立明确的
integer-only 数值契约，但它与当前 FP16 voltage 合同不同。

AA5b 更适合作为最终部署实现，因为行为确定、没有浮点 division，但需要先
确认所有 12 层常量的整数范围不会溢出 INT32/INT64。

### 9.4 实验顺序

1. 写一个纯 CPU/PyTorch oracle，输入真实 `AV_current` 轨迹；
2. 对比当前 FP16 递归、AA5a 和 AA5b 的逐 timestep code；
3. 统计每层首次分叉位置和阈值 margin；
4. 如果 1,000 张样本上几乎无分叉，再实现 CUDA；
5. CUDA 版本先保留旧 state 并 shadow-check，不立刻删除；
6. shadow-check 通过后才删除 `previous_av/voltage` 分配；
7. 完成 1,000 张筛选和完整 ImageNet validation。

### 9.5 验收

- kernel 稳态至少快 10%，否则状态契约变化不值得；
- T1--T8 accuracy 不低于当前基线；
- 完整验证集通过后才能默认启用；
- 文档中必须明确新的数值合同，不能再称 S4.3 bit-exact。

预期收益：**15--40 us/steady step**，是当前最有潜力的 AA 优化。

## 10. 优化 AA6：attention state 使用 2-bit 持久存储

优先级：**P2**

类型：**E，严格数值等价；布局风险较高**

### 10.1 数值依据

attention tracer 的范围固定为：

```text
0, 1, 2
```

因此只需要 2 bit。当前 INT8 padded state 全网络占 6.23 MB，每步逻辑
读写约 12.46 MB。2-bit 存储后约为：

```text
容量 1.56 MB
读写 3.12 MB/step
```

理论减少约 9.35 MB/step。

### 10.2 实现方式

该优化只适用于 fused AA。非融合 grid-stride kernel 中，不同线程可能
读改写同一个 packed byte，存在竞争。

fused kernel 中一个 CTA 独占一个 attention row tile，可以重新映射 QK
epilogue：

1. 一个 owner lane 负责连续 4 个 attention state；
2. 载入一个 packed byte；
3. 解包成 4 个 tracer；
4. 分别更新；
5. 把 INT8 tracer 写到 shared `a_tile`，供 AV WMMA 使用；
6. 重新打包成一个 byte 写回 global state。

### 10.3 风险

- lane mapping 改动可能破坏 coalescing；
- 位操作增加 ALU 指令；
- P/N ballot 与 attention pack 是两套不同布局，不能混用；
- 临界 row/column padding 必须单独处理；
- packed byte owner 必须唯一，禁止 atomic RMW。

### 10.4 验收

- INT8 reference 与 2-bit state 每个 timestep 完全一致；
- AV 输入 shared tile 逐元素一致；
- 全网络 P/N plane exact；
- 稳态 AA 至少快 5%，否则不值得增加复杂度。

预期收益：**5--15 us/steady step**。

## 11. 优化 AA7：让 AV producer 与 after-attention epilogue 重叠

优先级：**P2**

类型：**E，严格等价**

### 11.1 当前同步

当前 8 个 warp 中：

- 4 个 warp 计算 4 个 AV column tile；
- 另外 4 个 warp 在 AV MMA 阶段空闲；
- 4 个 AV warp 全部写完 shared `c_tiles`；
- CTA 执行一次 `__syncthreads()`；
- 8 个 warp 再共同执行 epilogue。

8-warp epilogue 已经实现，但 AV 与 epilogue 仍然是串行阶段。

### 11.2 候选流水

给每个 AV producer warp 配一个 consumer warp：

```text
producer warp w:
    compute AV tile w
    store c_tile[w]
    signal tile-ready
    process row-half 0

consumer warp w+4:
    wait tile-ready
    process row-half 1
```

使用 per-tile named barrier 或明确的 shared flag + block memory ordering，
不再等待所有 4 个 AV tile 完成后才启动 epilogue。最终 P/N 合并之前仍保留
一次 CTA barrier。

### 11.3 风险

- 错误的跨 warp 可见性会产生静默错误；
- producer warp 自己处理 epilogue 时可能延长关键路径；
- named barrier 增加控制指令；
- AV MMA 本身很短，理论重叠空间可能小于预期。

### 11.4 验收

- compute-sanitizer 无 race；
- 16 个 AA oracle、poison reset 和 CUDA Graph replay 全部 exact；
- barrier stall 与 kernel duration 同时下降；
- 若只降低 barrier 指标而 wall time不变，应回退。

预期收益：**2--10 us/steady step**。

## 12. 不建议继续投入的方向

| 方向 | 原因 |
|---|---|
| 再次扫描 AA warp=4/16 | 已实测 8 warp 最优，增加 CTA 不能解决问题 |
| 单纯增加 occupancy | 当前主要是 transaction latency、同步和状态依赖，不是 occupancy 单变量限制 |
| 把 4 个 AV WMMA 强行拆给 8 warp | 一个 16×16 tile 不能低成本拆成两个 warp，额外归并可能更慢 |
| QKV producer 与 AA 直接大融合 | 旧实验在后续 timestep 退化，除非先重新设计 layout |
| W3A2/bit-serial AA | RTX 4090 上已有负结果 |
| 仅把 tracer dtype 缩窄 | transaction 不变且增加转换，必须和 layout 一起改 |
| score INT32 改 INT16 | deploy 模式本来就不写 score，latency 收益为零 |
| 稀疏跳过 QK/AV tile | 当前早中期结构化空 tile 不足，builder 和分支成本高 |
| 取消所有 shared barrier | QK 生成的 A tile 必须在 AV 使用前完整可见 |

## 13. 推荐实施顺序

### 阶段 I：严格等价、低风险

```text
AA0 重新基线
  -> AA1 整数 cutoff
  -> AA2 删除 auxiliary allocation
  -> AA3 padding poison 审计与 dead-store 删除
```

每一步单独 A/B，不允许合并提交后再猜归因。

### 阶段 II：状态布局

```text
AA4 tracer INT8 / AoS layout
```

先比较 SoA-INT8 和 AoS，两者都不快则回到 FP16 SoA。

### 阶段 III：状态消除

```text
AA5a FP32 direct cumulative prototype
  -> AA5b integer-rational contract
  -> 1000 张筛选
  -> 完整 ImageNet validation
```

AA5 是收益主体，但必须和 E 类优化分开发布结果。

### 阶段 IV：进一步压缩与流水

```text
AA6 attention state 2-bit
AA7 AV/epilogue overlap
```

这两项代码复杂度高，应在 AA5 是否成立后再决定。若 AA5 已经把 epilogue
压得很小，AA7 的潜在收益也会相应下降。

## 14. 每个候选必须输出的数据

### 14.1 单 kernel

| 数据 | 要求 |
|---|---|
| t0 duration | 12 层总和与每 block |
| steady duration | t1--t7 分别报告 |
| median/p10/p90/std | 同进程 A/B/A/B |
| launch geometry | grid、block、register、shared memory |
| state bytes | persistent、read、write |
| stall | long scoreboard、barrier |
| memory | L1/TEX、L2、DRAM bytes/throughput |
| tensor | tensor instruction 与 active cycles |

### 14.2 端到端

| 项目 | 要求 |
|---|---|
| fixed latency | T1--T8 |
| accuracy | T1--T8 |
| early exit | 平均 timestep、Top-1、平均 latency |
| graph | direct replay 与 Device Tail |
| memory | allocated、reserved、graph pool |
| agreement | prediction、P/N plane、首次 state 分叉 |

### 14.3 结果判定

候选只有同时满足以下条件才进入默认路径：

1. microbenchmark 在至少三轮独立测量中方向一致；
2. 端到端 device time 和 wall time都不退化；
3. T1--T8 中不能只优化 T1 而让后续 timestep 退化；
4. E 类候选必须逐 bit exact；
5. N 类候选必须通过完整验证集；
6. 代码复杂度明显增加时，要求至少 3% AA 或 1% 端到端收益；
7. 保留显式回退开关直到所有精度和 graph 测试完成。

## 15. 测试矩阵

### 15.1 单元与 integration

```bash
pytest -q \
  bgemm_bench/tests/test_imma_aa.py \
  bgemm_bench/tests/test_aa_output_pack_deploy_integration.py \
  bgemm_bench/tests/test_cuda_graph_inference.py
```

重点覆盖：

- T1 初始化；
- T2--T8 recurrent update；
- state 预先填 poison 后 reset；
- auxiliary output on/off；
- FP16 state；
- CUDA Graph 重复 replay；
- fixed-address output pack；
- qmin/qmax 饱和边界；
- attention tracer 0/1/2 全部状态；
- token 197 和 padding 208 的边界。

### 15.2 性能

现有端到端工具：

```bash
python bgemm_bench/scripts/profile_snn_kernel_bound.py \
  --horizon 4 \
  --rounds 50 \
  --output bgemm_bench/results/snn_aa_candidate_bound.json
```

```bash
python bgemm_bench/scripts/benchmark_snn_s4_3.py \
  --device cuda:0 \
  --samples 1000 \
  --warmup 20 \
  --rounds 100 \
  --output bgemm_bench/results/snn_aa_candidate_e2e.json
```

正式报告不能只引用这两个命令，还应补充 AA0 中规划的独立 AA
microbenchmark。

## 16. 最终建议

最合理的近期路线是：

1. 先做 **AA1 整数 cutoff**，它是当前最干净的严格等价算术优化；
2. 同时完成 **AA2 auxiliary workspace 删除** 和 **AA3 padding poison
   审计**，降低显存占用并清理无效写；
3. 之后直接验证 **AA5 累计 AV 状态消除**，因为 `previous_av + voltage`
   是当前 after-attention 最大的结构性冗余；
4. AA5 精度不通过时，再以 **AA4 tracer layout** 作为保守替代；
5. 只有在 state traffic 仍然占主导时，才投入 **AA6 2-bit attention
   state** 和 **AA7 producer/consumer overlap**。

最终应把结果拆成两条清晰的 frontier：

```text
AA-E：完全保持 S4.3 数值和 bit-plane 的严格等价版本
AA-N：采用 integer cumulative state 新数值契约的最高性能版本
```

这样可以明确区分“实现优化带来的加速”和“改变状态数值合同带来的加速”，
避免在后续 QANN/SNN 公平比较中混淆结论。
