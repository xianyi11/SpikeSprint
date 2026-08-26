# SNN S10.7 Accumulator Ownership 优化与完整 Breakdown

## 1. 最终结论

S10.7 在 S10.6 上重构 fused linear 的 accumulator ownership：保持 W4A2 BMMA
mainloop、M32xN64 CTA、K256 pipeline 和 P/N INT32 accumulator 不变，只在最后一次
BMMA 之后用 warp shuffle 把原生 `M16xN8` lane layout 变成每 lane 连续 4 个 FP16
channel 的 half4 owner。新的 owner 直接执行 state/residual、ST-BIF 和 PackedA2 写回，
不再经过 FP16 shared transpose、CTA handoff barrier 和二次 shared read。

Production dispatch 只启用双顺序都有稳定收益的路径：

- FC1 steady：启用 register ownership；FC1 init 保留 S10.6 specialization；
- FC2 endpoint init/steady：启用 register ownership；
- projection endpoint：K768 太短，shuffle 固定成本无法摊薄，保留 S10.6；
- QKV：其 Q/K/V 三种 AA consumer layout 需要不同 ownership，保留 S10.6。

在 RTX 4090、100 张相同 ImageNet 图片、同 checkpoint、同进程双 CUDA Graph 协议下，
正反 capture 顺序平均结果为：

| T | S10.6 | S10.7 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| 1 | 0.400573 ms | 0.396224 ms | 4.349 us | 1.086% |
| 2 | 0.864917 ms | 0.843449 ms | 21.467 us | 2.482% |
| 3 | 1.304873 ms | 1.266413 ms | 38.460 us | 2.947% |
| 4 | 1.765546 ms | 1.708448 ms | 57.098 us | 3.234% |
| 5 | 2.224880 ms | 2.148335 ms | 76.545 us | 3.440% |
| 6 | 2.684083 ms | 2.586139 ms | 97.944 us | 3.649% |
| 7 | 3.143133 ms | 3.022370 ms | 120.763 us | 3.842% |
| 8 | 3.603095 ms | 3.456829 ms | 146.267 us | 4.059% |

注意 `samples=100` 只表示本次 accuracy/等价性抽样；latency 的每个 T 点仍是 warmup 20
后 100 rounds 的 CUDA Graph replay 中位数。T1-T8 的 maximum/mean absolute logit
error 均为 0，prediction agreement 为 100%，
100 图 Top-1 曲线逐 timestep 完全一致：`76, 78, 78, 81, 79, 80, 80, 80%`。

## 2. 实现方法

### 2.1 原来的 shared handoff

S10.6 的 fused linear tail 是：

```text
W4A2 BMMA native accumulator
  -> INT32 P/N 合并
  -> scale/bias + FP16
  -> shared FP16 transpose store
  -> CTA __syncthreads()
  -> neuron owner 从 shared 重新读取
  -> state/residual + ST-BIF
  -> ballot/shuffle + PackedA2 store
```

shared transpose 的目的不是缓存 weight 或 activation，而是把 BMMA 的 lane-fragment
layout 改成神经元需要的连续 channel layout。它产生 shared store、shared load 和 CTA
同步，并延长临时结果的生命周期。

### 2.2 S10.7 的 register-only ownership conversion

BMMA mainloop 不改。每个 lane 在两个相邻 N8 fragment 中持有两个 row 的 half2 值；
4-lane subgroup 在最后一次 BMMA 后执行固定 shuffle：

```text
lane 0 <- channel  0:3
lane 1 <- channel  4:7
lane 2 <- channel  8:11
lane 3 <- channel 12:15
```

每个 lane 因而直接拥有一个 row 的连续 half4。该转换在
`s107_reorder_row_half4()` 中实现，只发生在 epilogue，不改变 mainloop 的
cp.async、LDS、BMMA 或 INT32 accumulation 次数。

### 2.3 直接 state/neuron/PackedA2 路径

新的 half4 owner 直接执行：

```text
half4 linear output
  -> half4 residual read/add/write（FC2）
  -> half4 voltage/cumulative state
  -> 4 个 channel 的 ST-BIF decision
  -> 4-lane subgroup 合并 4x4 code
  -> uint16 写 PackedA2 uint32 的 low/high half
```

`s107_pack_code4()` 取代 shared code staging；`s107_store_packed_a2_half()` 直接写现有
PackedA2 contract，不改变下游 layout。FC2 steady 的两组 cumulative/tracer load 在
mainloop 前发射，并在最后 BMMA 后消费，用独立寄存器值隐藏 state latency。

### 2.4 编译期与 shape 专化

- `BGEMM_S10_7_REGISTER_OWNER=1`：只对 `K=3072` FC2 endpoint 生效；
- `BGEMM_S10_7_FC1_REGISTER_OWNER=1`：只对 `M=197,N=3072,K=768` 的 FC1 steady 生效；
- FC1 init 在编译期清除 register-owner flag，直接复用 S10.6 cubin；
- projection 在 dispatch 时清除 flag；所有 block、所有 steady timestep 使用同一路径，
  不存在按 block 或按 timestep 的动态调度。

## 3. 候选筛选与问题轨迹

### 3.1 接受的候选

逐算子协议为同一进程两张 CUDA Graph，每张图含 100 次 kernel，warmup 20，100 rounds，
每 round replay 5 次；表中是 forward/reverse 中位数均值。

| Kernel | S10.6 | S10.7 | Saved | Speedup | 决策 |
|---|---:|---:|---:|---:|---|
| FC1 steady | 8.295856 us | 6.681552 us | 1.614304 us | **1.2416x** | 接受 |
| FC2 endpoint init | 6.873088 us | 6.402048 us | 0.471040 us | **1.0736x** | 接受 |
| FC2 endpoint steady | 7.045920 us | 6.599600 us | 0.446320 us | **1.0676x** | 接受 |

### 3.2 拒绝或回退的候选

| Candidate | 观察 | 原因 | Production |
|---|---|---|---|
| Projection register owner | 两顺序曾回退约 1%-4% | K768 mainloop 短，shuffle/halfword pack 固定成本占比高 | 保留 S10.6 |
| FC1 init register owner | 约 0.98x | T1 没有历史 state load 可隐藏，ownership conversion 不能靠删除 state read 摊薄 | 保留 S10.6 init template |
| Endpoint half4 IO + 原 shared handoff | 收益小且混合 | 仍保留 shared transpose/barrier，只改变后段 IO | 关闭 |
| 早期 endpoint state prefetch + 原 handoff | 可能跨 128-register 边界 | 加长 live range，但没有删除 shared path | 关闭 |

### 3.3 调试中发现的 local spill

S10.6 FC2 steady 的状态临时数组由编译器放入 local memory，NCU 测得每次 kernel 有
`13104` 条 local load 和 `6720` 条 local store。S10.7 使用两个明确的
`uint64 + uint32` state item，并让最终 half4 owner 直接消费，local load/store 均变为 0。
这是 FC2 steady 在去除 shared transpose 之外的额外收益来源。

## 4. 资源、mainloop 与正确性验证

| Kernel | Variant | Registers/thread | Register CTA limit | Shared CTA limit | Achieved occupancy | Local LD/ST | BMMA/IMMA inst |
|---|---|---:|---:|---:|---:|---:|---:|
| FC1 steady | S10.6 | 103 | 2 | 3 | 27.90% | 0 / 0 | 147456 |
| FC1 steady | S10.7 | **60** | **4** | **4** | **43.70%** | 0 / 0 | 147456 |
| FC2 steady | S10.6 | 128 | 2 | 3 | 16.25% | 13104 / 6720 | 129024 |
| FC2 steady | S10.7 | 128 | 2 | 3 | 16.54% | **0 / 0** | 129024 |

因此：

- BMMA/IMMA instruction 数完全不变，S10.7 没有少算矩阵乘；
- FC2 仍保持 2 CTA/SM 的 register 上限，没有退化为 1 CTA；
- FC1 的 register live range 大幅缩短，理论 CTA 上限和 achieved occupancy 都提高；
- 两个接受路径均没有 local spill；
- 随机逐算子检查覆盖 state、residual、P/N PackedA2，并全部 exact；
- 端到端 100 图 T1-T8 logits bit-exact。

这里的 achieved occupancy 是 NCU 实测 active warps 比例，不等同于理论 CTA 上限。FC2
grid 只有 84 CTA，短 kernel 的 tail imbalance 会使 achieved occupancy 低于理论值；
关键安全条件是 register limit 仍允许 2 CTA 且没有 spill。

## 5. 完整 fused linear breakdown

### 5.1 测量口径

与 S10.6 报告完全相同：每个变化 case 采集 3 次 Nsight Compute `SourceCounters`，阶段
百分比是 pooled `Warp Stall Sampling (All Samples)` PC 驻留占比，单行闭合到 100%。

$$
t_{stage,proxy}=p_{PC,stage}\times t_{isolated\ CUDA\ Graph\ kernel}
$$

它不是可独立相加的 wall-clock phase timer。S10.7 没有 shared handoff，因此 FC1
steady/FC2 的 tail 边界定义为 FP16 accumulator conversion 后第一个直接 state/residual
指令；`FP16->shared` 与 `handoff` 为 0。QKV、projection 和 FC1 init dispatch 到与 S10.6
相同的 specialization，breakdown 明确继承 S10.6 三次 NCU 数据，并用新的 isolated
latency 重算等效时间，不伪称重新测量。

### 5.2 完整阶段占比（每行 100%）

| 算子 | phase | setup | G2S issue | G2S sync | S2R A | S2R W | BMMA | INT/control | FP16 epi | FP16->shared | handoff | direct/fused tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV + ST-BIF | init | 9.95% | 1.67% | 13.28% | 0.12% | 4.71% | 19.54% | 14.89% | 8.46% | 0.36% | 0.12% | **26.92%** |
| QKV + ST-BIF | steady | 8.31% | 1.27% | 14.84% | 0.06% | 5.77% | 17.49% | 12.24% | 8.89% | 0.40% | 0.06% | **30.66%** |
| Projection + endpoint | init | 17.22% | 0.44% | 4.75% | 0.11% | 1.21% | 12.91% | 16.23% | 8.72% | 0.33% | 0.55% | **37.53%** |
| Projection + endpoint | steady | 9.29% | 1.69% | 6.34% | 0.00% | 2.22% | 14.68% | 15.73% | 5.70% | 0.21% | 0.21% | **43.93%** |
| FC1 + ST-BIF | init | 2.12% | 0.67% | 20.69% | 5.58% | 1.41% | 8.93% | 8.00% | 5.02% | 0.19% | 0.00% | **47.38%** |
| FC1 + ST-BIF | steady | 6.50% | 0.58% | 21.20% | 0.34% | 0.41% | 10.04% | 13.21% | 1.60% | **0.00%** | **0.00%** | **46.12%** |
| FC2 + endpoint | init | 8.18% | 1.28% | 7.32% | 1.23% | 1.42% | 33.38% | 25.56% | 0.55% | **0.00%** | **0.00%** | **21.08%** |
| FC2 + endpoint | steady | 8.10% | 0.84% | 10.78% | 0.25% | 0.97% | 30.51% | 29.29% | 0.88% | **0.00%** | **0.00%** | **18.38%** |

表中因显示两位小数可能有约 0.01% 舍入差。FC1 steady 的 state prefetch 已不再使用
S10.6 的 shared-owner数组，而是在 direct tail 中 coalesced half4 load，因此没有单列旧
`FC1 state prefetch`。FC2 steady 的 state load 已发射在 mainloop 前，但 PC sampling 将
load 等待归因到 tail 内首个依赖消费者；这比按源码位置把它伪装成独立时间更可靠。

### 5.3 Tail 占比与等效时间

| 算子 | phase | Isolated latency | Tail | Tail 等效时间 proxy | 数据来源 |
|---|---:|---:|---:|---:|---|
| QKV + ST-BIF | init | 4.404 us | 26.92% | 1.186 us | 继承相同 S10.6 cubin |
| QKV + ST-BIF | steady | 4.566 us | 30.66% | 1.400 us | 继承相同 S10.6 cubin |
| Projection + endpoint | init | 3.323 us | 37.53% | 1.247 us | 继承相同 S10.6 cubin |
| Projection + endpoint | steady | 3.611 us | 43.93% | 1.587 us | 继承相同 S10.6 cubin |
| FC1 + ST-BIF | init | 6.593 us | 47.38% | 3.124 us | 继承相同 S10.6 cubin |
| FC1 + ST-BIF | steady | 6.682 us | 46.12% | 3.082 us | S10.7 三次 NCU |
| FC2 + endpoint | init | 6.402 us | 21.08% | 1.349 us | S10.7 三次 NCU |
| FC2 + endpoint | steady | 6.600 us | 18.38% | 1.213 us | S10.7 三次 NCU |

Tail 百分比不能直接与 S10.6 比大小来判断加速：删除 shared handoff 后，分母和阶段边界都
变化；应结合 isolated latency、shared 阶段归零、local spill 和 BMMA 数量一起解释。

## 6. Tail 内部 breakdown

下面只在各自 tail 内重新归一化到 100%；括号是该项占完整 fused kernel 的比例。

### 6.1 QKV + ST-BIF（未改，继承 S10.6）

| phase | setup/index | state read/decode | neuron | state write | Q/K/V INT4 pack | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|
| init | 22.79% (6.13%) | 0.00% | 17.92% (4.82%) | 11.28% (3.04%) | **31.19% (8.40%)** | 4.65% (1.25%) | 12.17% (3.28%) |
| steady | 19.59% (6.00%) | **33.52% (10.28%)** | 13.37% (4.10%) | 3.01% (0.92%) | 24.11% (7.39%) | 0.00% | 6.40% (1.96%) |

### 6.2 Projection endpoint（未改，继承 S10.6）

| phase | setup/index | residual | state read/decode | neuron | state write | PackedA2 | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 23.53% (8.83%) | 23.82% (8.94%) | 0.00% | 7.35% (2.76%) | 1.18% (0.44%) | 26.18% (9.82%) | 5.00% (1.88%) | 12.94% (4.86%) |
| steady | 30.05% (13.20%) | 19.47% (8.55%) | 21.63% (9.50%) | 5.77% (2.53%) | 0.48% (0.21%) | 15.14% (6.65%) | 1.68% (0.74%) | 5.77% (2.53%) |

### 6.3 FC1 + ST-BIF

| phase | setup/index | input/state read | neuron | state write | PackedA2 | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|
| init（S10.6 cubin） | 1.10% (0.52%) | 25.84% (12.24%) | 7.15% (3.39%) | 8.25% (3.91%) | **53.18% (25.20%)** | 0.00% | 4.48% (2.12%) |
| steady（S10.7） | 3.84% (1.77%) | 1.55% (0.71%) | 4.65% (2.14%) | **49.74% (22.94%)** | 11.44% (5.28%) | 9.89% (4.56%) | 18.89% (8.71%) |

S10.7 已删除 S10.6 steady 的 shared input read、shared transpose handoff 和 23.15%
语义 state prefetch 驻留；新的最大项变成必要的 voltage/tracer global state 写回。这里的
49.74% 是 tail 内比例，对完整 FC1 是 22.94%，并不表示纯 store issue 花了 1.53 us；PC
sample 还包含 store dependency 与相邻控制。

### 6.4 FC2 + next-norm1 endpoint

| phase | setup/index | residual | state read/decode | neuron | state write | PackedA2 | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 4.12% (0.87%) | 1.52% (0.32%) | 5.21% (1.10%) | 17.57% (3.70%) | 1.95% (0.41%) | **34.06% (7.18%)** | 11.28% (2.38%) | 24.30% (5.12%) |
| steady | 2.97% (0.55%) | 0.00% | 1.60% (0.29%) | **45.66% (8.39%)** | 0.46% (0.08%) | 19.41% (3.57%) | 0.46% (0.08%) | 29.45% (5.41%) |

FC2 steady 的 residual load 等待部分被 NCU 归因到后续 half2/neuron consumer，因此
`residual=0%` 不能解释成没有 residual；源码仍严格执行 residual read/add/write。S10.7
真正删除的是 shared 临时 traffic 与 local spill，并把 state load latency与 mainloop 重叠。

## 7. 端到端双顺序原始结果

### 7.1 Baseline-first capture

| T | S10.6 | S10.7 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| 1 | 0.399318 ms | 0.395984 ms | 3.334 us | 0.835% |
| 2 | 0.845517 ms | 0.825768 ms | 19.749 us | 2.336% |
| 3 | 1.303759 ms | 1.267724 ms | 36.034 us | 2.764% |
| 4 | 1.764780 ms | 1.710273 ms | 54.507 us | 3.089% |
| 5 | 2.224268 ms | 2.151249 ms | 73.019 us | 3.283% |
| 6 | 2.683676 ms | 2.588990 ms | 94.686 us | 3.528% |
| 7 | 3.142509 ms | 3.026641 ms | 115.868 us | 3.687% |
| 8 | 3.602864 ms | 3.460661 ms | 142.203 us | 3.947% |

### 7.2 Candidate-first capture

| T | S10.6 | S10.7 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| 1 | 0.401828 ms | 0.396464 ms | 5.363 us | 1.335% |
| 2 | 0.884316 ms | 0.861131 ms | 23.185 us | 2.622% |
| 3 | 1.305988 ms | 1.265102 ms | 40.886 us | 3.130% |
| 4 | 1.766313 ms | 1.706623 ms | 59.690 us | 3.380% |
| 5 | 2.225491 ms | 2.145421 ms | 80.070 us | 3.598% |
| 6 | 2.684489 ms | 2.583288 ms | 101.201 us | 3.770% |
| 7 | 3.143757 ms | 3.018099 ms | 125.658 us | 3.997% |
| 8 | 3.603326 ms | 3.452996 ms | 150.330 us | 4.172% |

## 8. 复现文件

代码与脚本：

```text
bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu
bgemm_bench/scripts/benchmark_snn_s10_7.py
bgemm_bench/scripts/benchmark_snn_s10_7_fused_kernels.py
bgemm_bench/scripts/profile_snn_s7_5_3_kernel.py
bgemm_bench/scripts/summarize_snn_s10_7_linear_breakdown.py
```

端到端与逐算子结果：

```text
bgemm_bench/results/snn_s10_6_s10_7_accumulator_owner_final_forward_gpu0.json
bgemm_bench/results/snn_s10_6_s10_7_accumulator_owner_final_reverse_gpu0.json
bgemm_bench/results/profiles/snn_s10_7_fused_kernel_production_forward_gpu0.json
bgemm_bench/results/profiles/snn_s10_7_fused_kernel_production_reverse_gpu0.json
bgemm_bench/results/profiles/snn_s10_7_accumulator_owner_linear_breakdown_gpu0.json
```

本报告是独立的 S10.7 文档，没有修改或覆盖
`SNN_S10_6_FUSION_TAIL_OPTIMIZATION_ZH.md`。
