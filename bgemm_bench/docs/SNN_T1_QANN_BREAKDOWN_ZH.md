# SNN S0/S1 T1、compiled QANN 与 native-INT4 P1/P2 的性能来源 breakdown

本文回答一个具体问题：

> SNN 第一个时间步和 QANN 执行相同数量的主要矩阵乘，为什么 SNN T1 仍然比 compiled-FP16 和 compiled-W4A4 更快？

结论不是“矩阵乘更少”，也不是“DRAM 读取更少”这么简单。当前实测表明，加速同时来自：

1. 48 个 W4A2 线性阶段的 GPU 时间更短；
2. SNN 手工融合减少了量化、神经元、状态更新和 dense 中间结果落地；
3. SNN 使用一个直接的固定 CUDA Graph replay，运行时提交路径比 Inductor CUDAGraph Trees 更短。

其中，**线性阶段更快是 GPU 内部的第一大来源**；直接 Graph replay 是端到端延迟的另一项重要来源。

## 0. 2026-08-06 更新：S0 与 S1

为了避免把不同版本都叫作“最终 SNN”，本文从本节开始使用两个固定名字：

- **S0**：优化前的 QKV ST-BIF flat-index scalar kernel；
- **S1**：优化后的 ViT-B 专用 QKV ST-BIF `float4/char4`
  producer-consumer kernel；
- S0 和 S1 位于同一个 CUDA extension 中，通过
  `BGEMM_SNN_STATE_VARIANT=S0|S1` 在 Graph capture 时选择；
- 除 QKV 状态 kernel 外，模型、权重、W4A2 linear、AA、DyHT、Graph
  边界和输出完全相同。

这里没有把实验性的 INT4/s4 或 W3A2 路径混入 S1。S1 仍保持原来的
FP32 voltage 和 INT8 cumulative 存储合同；本次实际收益来自地址计算和
向量化访存，而不是改变数值格式。

### 0.1 T=1 正式延迟

正式结果来自同一进程、同一张 RTX 4090、同一个 extension binary 中分别捕获
S0/S1 Graph，然后做 100 组交错 A/B；奇数组为 S0→S1，偶数组为 S1→S0。
CUDA Event 边界包含 captured D2D、reset、T1、logits 和 argmax。

| T=1 路径 | CUDA Event median | 相对 S0 | 节省 |
|---|---:|---:|---:|
| S0 | 0.669696 ms | 1.0000x | - |
| **S1** | **0.646144 ms** | **1.0365x** | **23.552 us / 3.52%** |

所有 timestep 的 cumulative logits 都逐 bit 相同，最大绝对误差为 0。因此
S1 与 S0 的准确率必然相同，不需要用一次新的抽样准确率来替代等价性证明。

### 0.2 T=1 完整类别 breakdown

以下来自同卡 Torch profiler。`kernel-time` 排除了 `aten::` annotation、
CUDA API annotation 和包围区间，避免重复计时。

| 类别 | S0 | S1 | S1 - S0 |
|---|---:|---:|---:|
| 48 个 W4A2 linear | 382.650 us | 382.543 us | -0.107 us |
| 12 个 fused AA | 65.868 us | 66.114 us | +0.246 us |
| QKV/DyHT/head 状态 | 128.156 us | **99.740 us** | **-28.416 us** |
| patch/head/copy/reduction/其他 | 87.152 us | 87.148 us | -0.004 us |
| **CUDA kernel-time 合计** | **663.826 us** | **635.545 us** | **-28.281 us** |
| CUDA Event median | 0.669696 ms | **0.646144 ms** | **-23.552 us** |

状态类别内部只有 QKV 发生结构变化：

| 状态 kernel | calls/request | S0 | S1 | S1 收益 |
|---|---:|---:|---:|---:|
| QKV ST-BIF state | 12 | 56.198 us | **27.027 us** | **29.171 us / 51.91%** |
| block DyHT-STBIF-pack | 24 | 68.218 us | 68.983 us | -0.765 us |
| head DyHT-STBIF | 1 | 3.740 us | 3.730 us | +0.010 us |
| **状态合计** | 37 | **128.156 us** | **99.740 us** | **28.416 us** |

下面列出 T1 profile 中的全部实际 CUDA kernel 组；同名调用已聚合：

| kernel 组 | calls/request | S0 | S1 |
|---|---:|---:|---:|
| W4A2 linear，普通 producer | 36 | 261.348 us | 261.265 us |
| W4A2 FC1-STBIF fused | 12 | 121.303 us | 121.278 us |
| block DyHT-STBIF-pack | 24 | 68.218 us | 68.983 us |
| fused AA | 12 | 65.868 us | 66.114 us |
| QKV ST-BIF state | 12 | 56.198 us | **27.027 us** |
| patch convolution | 1 | 42.207 us | 42.363 us |
| residual multiply | 12 | 13.590 us | 13.350 us |
| classifier GEMV | 1 | 6.441 us | 6.503 us |
| token mean reduction | 1 | 5.047 us | 5.023 us |
| cumulative-logit add/copy | 2 | 3.836 us | 3.870 us |
| token concat copy | 1 | 3.764 us | 3.764 us |
| head DyHT-STBIF | 1 | 3.740 us | 3.730 us |
| argmax | 1 | 2.909 us | 2.917 us |
| captured D2D memcpy | 2 | 2.743 us | 2.722 us |
| reset fill kernel | 2 | 2.278 us | 2.285 us |
| remaining elementwise add | 1 | 1.686 us | 1.692 us |
| classifier epilogue | 1 | 1.380 us | 1.375 us |
| split-K reduction | 1 | 1.271 us | 1.284 us |

小于 1 us 的差异属于 profile/DVFS 噪声。可复现的结构性变化只有
`QKV ST-BIF state: 56.198 → 27.027 us`。

### 0.3 S1 为什么更快：是地址计算/访存指令，不是少读一个矩阵

S0 每个 thread 处理一个 scalar，并从 flat index 反推出
`route / batch-head / token / channel`。其中包含多次 64-bit 除法、取模和
地址重建。S1 直接用 `grid.z=route`、`grid.y=head`，每个 thread 处理相邻
4 个 channel：

```text
float4: qkv input、voltage load/store
char4 : cumulative/tracer/code load/store
```

两者的语义状态元素数和逻辑读写字节不变。T1 单次 block 的 NCU 结果为：

| QKV state 指标 | S0 scalar | S1 vector | 变化 |
|---|---:|---:|---:|
| Grid / block | 1872 x 256 | 468 x 256 | CTA -75.0% |
| launched threads | 479,232 | 119,808 | -75.0% |
| executed instructions | 3.443 M | **0.571 M** | **-83.4%** |
| NCU duration | 6.34 us | **4.42 us** | **-30.3%** |
| DRAM throughput | 29.68% | 42.46% | 更短时间内搬完同类数据 |
| memory throughput | 289.35 GB/s | **412.70 GB/s** | +42.6% |
| L1/TEX hit rate | 7.24% | 57.00% | 向量访问更友好 |
| achieved occupancy | 77.78% | 37.32% | grid 变小，不是退化证据 |
| waves/SM | 2.44 | 0.61 | 工作量显著减少 |

S0 的 Compute(SM) throughput 反而是 51.04%，S1 只有 12.28%。这是因为 S0
消耗大量 integer/address-generation 指令，并不表示它做了更多有用的神经元计算。
最关键证据是 executed instructions 减少 83.4%，而数值状态和逻辑字节不变。

因此本次优化应归类为：

> **减少地址生成计算 + 4 元素向量化 transaction；不是减少 Q/K/V 矩阵，
> 也不是 INT4 容量压缩。**

### 0.4 所有 horizon 都有收益

同进程交错 A/B 的完整结果如下：

| horizon | S0 | S1 | 节省 | speedup | 每个可见 timestep bit-exact |
|---:|---:|---:|---:|---:|---:|
| T1 | 0.669696 ms | **0.646144 ms** | 23.552 us | 1.0365x | 是 |
| T2 | 1.449952 ms | **1.414000 ms** | 35.952 us | 1.0254x | 是 |
| T3 | 2.257920 ms | **2.207744 ms** | 50.176 us | 1.0227x | 是 |
| T4 | 3.051520 ms | **3.000320 ms** | 51.200 us | 1.0171x | 是 |
| T5 | 3.871664 ms | **3.784704 ms** | 86.960 us | 1.0230x | 是 |
| T6 | 4.651488 ms | **4.568000 ms** | 83.488 us | 1.0183x | 是 |
| T7 | 5.477120 ms | **5.366144 ms** | 110.976 us | 1.0207x | 是 |
| T8 | 6.286192 ms | **6.158336 ms** | 127.856 us | 1.0208x | 是 |

收益随 T 基本累计，证明它不是只优化 T0 初始化。T4 同卡 profile 中，QKV
状态合计从 `283.775` 降到 `200.614 us`；其中 S1 的 T1 初始化 kernel 为
25.060 us，后续三个 steady-step kernel 合计 175.555 us。

### 0.5 S1 与 P2 的更细比较

P2 的 timing boundary 是 resident input 到 logits，不含 ingress copy 和
argmax；S1 还包含 captured D2D 和 argmax。因此 `0.646144 vs 0.730992 ms`
是对 S1 偏保守的比较，并非给 S1 排除了更多工作。

| T1 类别 | S0 | S1 | P2 | P2 - S1 |
|---|---:|---:|---:|---:|
| 48 linear | 382.650 us | **382.543 us** | 571.3 us | **+188.8 us** |
| QK/AV 或 fused AA | 65.868 us | **66.114 us** | 80.8 us | +14.7 us |
| 状态/pointwise | 128.156 us | 99.740 us | **26.6 us** | -73.1 us |
| patch/head/copy/reduction/其他 | 87.152 us | 87.148 us | **45.4 us** | -41.7 us |
| kernel-time 合计 | **663.826 us** | **635.545 us** | 724.1 us | **+88.6 us** |
| wall/CUDA Event median | 0.669696 ms | **0.646144 ms** | 0.730992 ms | **+84.848 us** |

更公平地只看 attention producer-consumer：

```text
S0: QKV state 56.198 + AA 65.868 = 122.066 us
S1: QKV state 27.027 + AA 66.114 =  93.141 us
P2: QKV pack/requant + INT4 QK/AV     = 80.800 us
```

所以 S1 并没有让 SNN attention 整体快过 P2；它只是把原来的 41.2 us
劣势缩到约 12.3 us。S1 端到端仍快 84.848 us 的根本原因是：

```text
S1 W4A2 linear 比 P2 W4A4 linear 快约 188.8 us
- SNN 额外状态与其他成本约 100.2 us
= kernel-time 净优势约 88.6 us
```

P2 只有 93 个 request kernel，S1 仍有 123 个。S1 即使 kernel 更多仍更快，
再次证明当前主差距是 linear device-time，不是 launch 数。

这个 T1 比较只用于性能来源消融。SNN T1 和完整 QANN 的模型精度点不同，不能
把 `0.646 vs 0.731 ms` 单独解释为等精度 Pareto dominance；等精度结论仍需使用
相同 accuracy gate 的 horizon。

### 0.6 本节 artifacts

- SNN 专项优化记录：
  [SNN_S0_S1_OPTIMIZATION_ZH.md](SNN_S0_S1_OPTIMIZATION_ZH.md)
- 同进程 S0/S1 T1-T8 A/B：
  [snn_s0_s1_same_process_t1_t8.json](../results/snn_s0_s1_same_process_t1_t8.json)
- S0 T1 kernel profile：
  [snn_s0_t1_gpu0_20260806.json](../results/profiles/snn_s0_t1_gpu0_20260806.json)
- S1 T1 kernel profile：
  [snn_s1_t1_gpu0_20260806.json](../results/profiles/snn_s1_t1_gpu0_20260806.json)
- S0/S1 T4 kernel profile：
  [snn_s0_t4_gpu0_20260806.json](../results/profiles/snn_s0_t4_gpu0_20260806.json) /
  [snn_s1_t4_gpu0_20260806.json](../results/profiles/snn_s1_t4_gpu0_20260806.json)
- S0/S1 QKV-state NCU CSV：
  [ncu-snn-s0-qkv-state-t1-gpu0-20260806.csv](../results/profiles/ncu-snn-s0-qkv-state-t1-gpu0-20260806.csv) /
  [ncu-snn-s1-qkv-state-t1-gpu0-20260806.csv](../results/profiles/ncu-snn-s1-qkv-state-t1-gpu0-20260806.csv)

后续第 1～10 节保留此前 S0 与 compiled-QANN/P1/P2 的完整基线分析；其中旧的
“SNN T1 final”均应读作 S0。

## 1. 测量条件

- GPU：同一张 NVIDIA GeForce RTX 4090，`CUDA_VISIBLE_DEVICES=0`。
- PyTorch：2.4.0 + CUDA 12.1。
- batch size：1。
- 输入：`1 x 3 x 224 x 224`。
- checkpoint：同一个 W4 block-per-channel checkpoint。
- QANN：`torch.compile(mode="max-autotune")`。
- P1：W4A4 linear、native signed-INT4 Tensor Core attention、producer
  A4 pack 和一次直接 CUDA Graph replay。
- P2：在 P1 上把 12 个 QKV 和 12 个 FC1 换成 `M32 x N64`
  shared-staged W4A4 Tensor Core kernel，projection/FC2 保持 P1。
- SNN：最终 T1 配置，启用 DyHT-STBIF、AA-output-pack 和 W4-FC1-STBIF fusion。
- wall time：100 次 CUDA Event，表中使用中位数。
- kernel breakdown：Torch profiler，QANN 开启唯一 Triton kernel name。
- Graph 调度：Nsight Systems。
- kernel 内部吞吐：Nsight Compute，只用于代表性 kernel 的瓶颈判断。

SNN Graph 包含输入 D2D、状态处理、T1、logits 和 argmax；QANN 是 resident input 到 logits 的 compiled forward。因此计时边界并没有通过排除 SNN reset/argmax 来人为偏向 SNN。

## 2. 同卡端到端结果

| 路径 | wall time | 相对 SNN T1 |
|---|---:|---:|
| SNN T1 final CUDA Graph | **0.6707 ms** | 1.000x |
| QANN compiled FP16（P1 同时段复测） | 0.9257 ms | 1.380x |
| QANN compiled W4A4 | 1.0762 ms | 1.604x |
| QANN native-INT4 P1（P2 配对复测） | **0.7700 ms** | 1.148x |
| QANN native-INT4 P2 | **0.7310 ms** | **1.090x** |

这里使用同一张卡、同一时段的新 profile。它与此前的 `0.69 / 0.98 / 1.23 ms` 方向一致，但 fresh autotune 后 QANN 数字略有改善。

P2 使用 3 组独立进程与 P1 配对复测。P1/P2 的进程中位数分别为
`0.770048 / 0.730992 ms`；三组配对加速比的中位数为 **1.0535x**，
即 P2 再降低 **5.07%** 延迟，加速比 CV 为 0.073%。P2 相对
compiled-FP16 为 **1.266x**，但仍比 SNN T1 慢 60.27 us（1.090x）。

1000 张 ImageNet 固定抽样上，P2 为 **77.2% Top-1 / 94.2% Top-5**；
1000/1000 张输出均与 P1 bit-exact，预测一致率 100%。

## 3. 矩阵乘次数没有减少

SNN T1 capture counter 为：

| 操作 | 次数 |
|---|---:|
| W4A2 block linear | 48 |
| QK | 12 |
| AV | 12 |
| 主要矩阵乘合计 | 72 |

QANN 每个 block 同样执行 `qkv / proj / fc1 / fc2` 四个 linear，以及一个 QK 和一个 AV，因此也是：

```text
48 linear + 12 QK + 12 AV = 72
```

P1 仍然是同样的 72 次主要矩阵乘。QK/AV 使用普通 NVIDIA
`wmma::experimental::precision::s4` Tensor Core：

- Q、K、V 的可达整数范围来自 checkpoint 自带 quantizer；
- QK 的 INT32 accumulator 必须按 checkpoint 的 `attn_quan` 合同 requantize
  后才能作为 INT4 AV 输入；
- 这不是 A2/W3 bit-serial，也没有增加一个新的近似量化器；
- 若完全删除 QK 后的 requantize，INT32 QK 结果无法作为 INT4 Tensor Core 的
  AV operand，而且会改变模型语义。

所以 SNN T1 更快不能归因于少执行了 block linear、QK 或 AV。

T1 的 `native_aa_zero_terms_skipped=24` 是相对通用增量 SNN attention 跳过上一时刻为零的交叉项；它不会让 SNN 比普通 QANN 少掉 QK 或 AV，只能解释 T1 为什么比后续 SNN timestep 略便宜。

## 4. GPU kernel device-time breakdown

以下时间来自 Torch profiler。已排除 `Torch-Compiled Region`、`aten::` 和 CUDA API annotation，避免重复计算包围区间。

### 4.1 五条路径

| 类别 | SNN T1 | compiled FP16 | compiled W4A4 | P1 | P2 |
|---|---:|---:|---:|---:|---:|
| 48 个主要线性阶段 | **381.8 us** | 539.5 us | 627.8 us | 611.1 us | **571.3 us** |
| QK/AV 或 fused AA | **65.9 us** | 85.6 us | 85.4 us | 81.0 us | 80.8 us |
| 神经元/状态/pack 或 residual/quantizer pointwise | 128.4 us | 85.7 us | 135.8 us | 26.7 us | **26.6 us** |
| patch/head/copy/reduction/其他 | 87.5 us | 79.0 us | 55.7 us | **45.2 us** | 45.4 us |
| 可归类 kernel device-time 合计 | **663.6 us** | 789.8 us | 904.8 us | 764.0 us | **724.1 us** |

分类说明：

- SNN linear 包含 48 个 `wna2_fused_linear_kernel`。
- FP16 linear 包含主要 FP16 GEMM 和已经融合量化 epilogue 的 Triton template kernel。
- W4A4 linear 包含 35 个 pipeline linear、13 个普通 linear 和 13 个独立 A4 pack。
- P1 linear 包含 35 个 pipeline linear、13 个普通 linear，但只剩 1 个独立
  A4 pack。
- P2 用新 kernel 接管 12 个 QKV 和 12 个 FC1；其余 23 个 pipeline linear、
  1 个普通 linear 和 1 个独立 pack 沿用 P1。总 kernel 数仍为 93。
- SNN fused AA 同时包含 QK、attention neuron、AV、after-attention epilogue 和 P/N pack。
- P1 native-INT4 attention 包含 12 个 Q/K/V checkpoint requant + pack kernel 和 12 个标准
  signed-s4 QK/AV fused kernel。
- fused kernel 内部无法无损拆分成独立的 compute/memory/epilogue 时间，因此不伪造可相加的子阶段时间。

### 4.2 SNN 相对 compiled-FP16 的 GPU 时间差

正数表示 SNN 节省时间，负数表示 SNN 额外付出：

| 来源 | SNN 节省 |
|---|---:|
| 48 个 W4A2 linear 相对 FP16 linear | **+157.7 us** |
| fused AA 相对 FP16 QK/AV | **+19.7 us** |
| SNN 神经元、状态和 P/N pack 的额外成本 | **-42.7 us** |
| patch/head/其他额外成本 | **-8.5 us** |
| GPU kernel-time 净收益 | **+126.2 us** |

这给出了最直接的答案：

> 相比 compiled-FP16，SNN T1 的 GPU 内部加速主要来自 48 个 W4A2 线性阶段，总共节省约 158 us；它不是因为少做矩阵乘。神经元状态更新并不是免费的，反而抵消了约 43 us。

### 4.3 P1 相对 compiled-FP16 的 GPU 时间差

| 来源 | P1 节省 |
|---|---:|
| P1 W4A4 linear+pack 相对 FP16 linear | **-71.6 us** |
| native-INT4 attention 相对 FP16 QK/AV | +4.6 us |
| residual/quantizer pointwise | +58.9 us |
| patch/head/其他 | +33.8 us |
| GPU kernel-time 净收益 | **+25.8 us** |

P1 的 48 个 linear 合计仍比 compiled-FP16 慢约 71.6 us。P1 最终胜出，主要是
native-INT4 attention 将原来的 dense attention/quantizer 子图压缩到 24 个 kernel、
attention-output pack 消除 12 个独立 pack，以及直接 CUDA Graph 缩短 host/runtime
路径。不能把 P1 的 1.199x 端到端加速全部归因给 INT4 GEMM。

### 4.4 SNN 相对 compiled-W4A4 的 GPU 时间差

| 来源 | SNN 节省 |
|---|---:|
| W4A2 linear 相对 W4A4 linear+pack | **+246.0 us** |
| fused AA 相对两个 QANN BMM | **+19.5 us** |
| state/pack 相对 QANN pointwise | +7.4 us |
| patch/head/其他 | -31.8 us |
| GPU kernel-time 净收益 | **+241.2 us** |

因此 SNN T1 胜过 W4A4 的原因更集中：

> 几乎全部 GPU 优势都来自 W4A2 linear producer-consumer 路径；QANN W4A4 的 INT4 MMA 很快，但完整 linear pipeline 并不快。

### 4.5 SNN 相对 P1 的 GPU 时间差

| 来源 | SNN 相对 P1 |
|---|---:|
| W4A2 linear 相对 P1 W4A4 linear+pack | +229.3 us |
| fused AA 相对 P1 native-INT4 attention | +15.1 us |
| SNN 神经元/状态相对 P1 pointwise 的额外成本 | -101.6 us |
| patch/head/其他额外成本 | -42.3 us |
| GPU kernel-time 净收益 | **+100.4 us** |

P1 已把 QANN 的 pointwise 和 pack 成本压到很低，但 SNN T1 的 W4A2 linear
仍比 P1 的 W4A4 linear 快约 229 us。这一项足以覆盖 SNN 额外的状态与其他成本。

### 4.6 P2 相对 P1 的实测收益

P2 只改变 QKV/FC1 的 W4A4 linear kernel，attention、pointwise、patch 和
classifier 都保持相同合同。代表性同进程 profile 为：

| 来源 | P1 | P2 | P2 节省 |
|---|---:|---:|---:|
| 被替换的 12 QKV + 12 FC1 | 364.8 us | **325.0 us** | **39.8 us / 10.92%** |
| 全部 linear + pack | 611.1 us | **571.3 us** | **39.8 us / 6.52%** |
| attention | 81.0 us | 80.8 us | 0.2 us |
| pointwise/其他 | 26.7 us | 26.6 us | 0.1 us |
| device-time 合计 | 764.0 us | **724.1 us** | **39.9 us / 5.22%** |

因此 P2 端到端 5.07% 的收益几乎全部来自被替换的 24 个 linear kernel，
不是 attention 或 kernel 数变化造成的。P2 linear 仍比 SNN W4A2 linear
慢 `571.3 - 381.8 = 189.5 us`，但已把 P1 的 229.3 us 差距缩小约 39.8 us。

## 5. 为什么 W4A2 linear 比 W4A4 pipeline 更快

同样有 48 次 linear，不代表每次 linear 的指令、数据格式和中间写回相同。

QANN W4A4 的 48 个 linear 分为：

```text
35 x fused W4A4 pipeline linear
13 x W4A4 linear
13 x separate quantize_pack_s4
```

其合计为 627.8 us。

P1 将其中 12 个 attention-to-projection 独立 pack 融入 native-INT4 attention
epilogue：

```text
35 x fused W4A4 pipeline linear
13 x W4A4 linear
1 x separate quantize_pack_s4
```

P1 linear+pack 合计为 611.1 us，只比旧 compiled-W4A4 节省 16.7 us。P1 相对旧
compiled-W4A4 的主要 device-time 收益其实来自 pointwise
`135.8 -> 26.8 us`，不是 linear kernel 本体。

P2 将 P1 中 `K=768, N>=2304` 的两类热点替换为：

```text
12 x QKV M32xN64 shared-staged W4A4
12 x FC1 M32xN64 shared-staged W4A4 + producer pack
23 x 原 P1 pipeline linear
1 x 原 P1 普通 linear
1 x separate quantize_pack_s4
```

每个 P2 CTA 一次性把 `M32 x K768` activation 和 `N64 x K768` weight
装入 shared memory，8 个 warp 共同计算完整 `M32 x N64` 输出。它保持 P1 的
FP16 output boundary 和 checkpoint quantize/pack 语义，因此可以逐 bit 对照。
P2 linear+pack 合计降到 571.3 us。

SNN 使用：

```text
48 x W4A2 P/N bit-plane linear
```

其合计为 381.8 us。FC1 等位置还会直接产生下一消费者需要的 P/N packed activation。

### 5.1 先纠正旧表的比较口径

旧版表格把 SNN QKV、W4A4 projection 和 P1 FC1 三种 shape 放在同一张 NCU
表中。它们可以分别判断各自的瓶颈，但不能据此直接声称 W4A2 的 cache 压力一定
低于 W4A4。下面改用完全相同的 QKV shape：

```text
M=197, N=2304, K=768
```

P1/P2 QKV 都不带下一层 producer-pack，因此这里比较的是 W4A2、FP16 和
两版 W4A4 GEMM 本体。

| matched QKV 指标 | SNN W4A2 | FP16 cuBLAS | P1 W4A4 | P2 W4A4 |
|---|---:|---:|---:|---:|
| NCU Duration | **9.06 us** | 15.97 us | 16.10 us | **13.34 us** |
| Grid / threads | 36x7 / 256 | 18x4 / 128 | 72x25 / 128 | 36x7 / 256 |
| CTA output tile | M32 x N64 | cuBLAS internal | M8 x N32 | M32 x N64 |
| Compute throughput | 23.87% | 19.83% | 29.94% | 19.42% |
| Memory throughput | 38.70% | 29.31% | **67.68%** | 59.69% |
| DRAM throughput | 10.75% | 24.63% | 6.26% | 7.64% |
| L1/TEX throughput | 28.04% | 26.99% | **83.68%** | 68.97% |
| L2 throughput | 38.70% | 29.31% | **66.01%** | 17.35% |
| Achieved occupancy | 29.47% | 8.33% | **80.49%** | 29.75% |
| Executed instructions | 2.394 M | **0.841 M** | 4.140 M | 2.048 M |
| Warp cycles / instruction | 11.42 | **10.92** | 32.58 | 22.41 |
| 主要 stall | L1TEX scoreboard 4.1 cycles | math pipe 6.3 cycles | L1TEX scoreboard 25.7 cycles | MIO queue 8.8 cycles |
| Dynamic shared memory / CTA | 40.96 KB | 24.58 KB | 0 | 45.06 KB |

因此，在 matched QKV 上，“SNN cache 压力更低”是成立的。最直接的证据不是
DRAM 百分比，而是 P1 的 L1/TEX 83.68%、L2 66.01%，以及 25.7 cycles 的
L1TEX long-scoreboard stall；该 stall 占 P1 warp 发射间隔的 79.3%。SNN 对应
值只有 4.1 cycles 和 36.6%。

P2 验证了上一版分析：仅把 CTA 从 `M8 x N32` 改为 `M32 x N64` 并 staging
operand，QKV 就从 16.10 降到 13.34 us，快 **17.1%**。L2 throughput
从 66.01% 降到 17.35%，执行指令从 4.140 M 降到 2.048 M，说明 CTA 内复用
确实消除了大量重复 cache request。它仍比 SNN 的 9.06 us 慢 47.2%，新瓶颈
变为 45.06 KB shared memory 限制 occupancy，以及 shared-memory
`wmma::load_matrix_sync` 带来的 MIO queue stall。

### 5.2 根因一：W4A2 的 CTA tile 复用更大

SNN kernel 的一个 CTA 覆盖 `M32 x N64`，先用 `cp.async` 把当前 K tile 的
两张 A2 P/N plane 和四张 W4 weight plane 搬到 shared memory，再由 8 个 warp
共同复用。dense 路径使用双缓冲，将下一 K tile 的搬运与当前 BMMA 重叠。

P1 W4A4 kernel 的一个 CTA 只覆盖 `M8 x N32`。4 个 warp 各自负责一个
`M8 x N8` tile，并直接通过 `wmma::load_matrix_sync` 从 global/L1/L2 读取
activation 和 weight，没有 CTA 级 shared-memory staging：

- 同一份 activation 要按 N8 输出 tile 重读；
- 同一份 weight 要按 M8 输入行 tile 重读；
- 高 cache hit rate 只能说明重复读取大多命中 cache，不能消除 L1/L2 request 和
  scoreboard 等待。

按代码 tile 计算 QKV operand 的逻辑 global-to-CTA 请求量如下。它不等于实测
DRAM bytes，因为 cache 会合并或命中重复请求，但能解释片上 cache 压力：

| 逻辑 operand 请求量 | SNN W4A2 | P1 W4A4 | P1 / SNN |
|---|---:|---:|---:|
| activation | 1.37 MiB | 21.09 MiB | 15.4x |
| weight | 5.91 MiB | 21.09 MiB | 3.57x |
| 合计 | **7.28 MiB** | **42.19 MiB** | **5.80x** |

activation 差距由两项相乘：

```text
A4 / A2 = 2x bytes
x
每 N8 重读 / 每 N64 staging 一次 = 8x
```

考虑尾部 padding 后实算为 15.4x。weight 都是 W4，但 P1 每 M8 重读一次，
SNN 每 M32 staging 一次；再考虑 `M=197` 的 tile 数，实际为 3.57x。

### 5.3 根因二：P1 的高 occupancy 没有转化为有效发射

P1 achieved occupancy 高达 80.49%，但每 scheduler 平均有 9.64 个 active warp，
只有 0.54 个 eligible warp；70.28% 的周期没有可发射 warp。大量 warp 同时等待
`wmma::load_matrix_sync` 对应的 L1TEX 依赖，所以 occupancy 不能隐藏延迟。

SNN 受 40.96 KB shared memory 和同步限制，achieved occupancy 只有 29.47%，
但它把 global 数据先批量搬入 shared memory并在 CTA 内复用。其 warp
cycles/instruction 只有 11.42，而 P1 是 32.58。最终 SNN 虽然 occupancy 更低，
QKV kernel 仍是 `9.06 us vs 16.10 us`。

### 5.4 为什么 SNN 仍然没有吃满计算单元

SNN 更快不代表 kernel 已经最优。Compute throughput 仍只有 23.87%，原因包括：

- W4 x A2 要展开成 `4 weight planes x 2 activation planes` 的多次 binary BMMA；
- 40.96 KB shared memory 将理论 occupancy 限制到 33.33%；
- QKV grid 只有 252 个 CTA，约 0.98 waves/SM；
- K tile 之间存在 `cp.async` wait 和 `__syncthreads()`；
- FP32 scale/bias epilogue 和最终 dense output 写回不使用 Tensor Core。

所以更准确的结论是：

> SNN W4A2 不是靠“吃满 Tensor Core”取胜，而是用更大的 CTA tile、A2 更小的
> activation 和 shared-memory producer-consumer reuse，大幅减少了 global/L1/L2
> 请求。P1 当前的主要问题不是 DRAM，而是小 tile 导致的重复 cache load 和
> long-scoreboard。

P1 FC1 的独立 matched 对照也呈现相同方向：P1 FC1 的 IMMA active 只有 4.17%，
long-scoreboard 为 23.42；FP16 FC1 的 HMMA active 为 38.35%，long-scoreboard
只有 0.43。P2 的 FC1 实测如下：

| matched FC1 指标（M197,N3072,K768） | FP16 cuBLAS | P1 W4A4 | P2 W4A4 |
|---|---:|---:|---:|
| NCU Duration | **16.38 us** | 22.82 us | **20.70 us** |
| CTA output tile | cuBLAS internal | M8 x N32 | M32 x N64 |
| Compute throughput | 38.35% HMMA active | 4.17% IMMA active | 18.78% SM |
| Memory throughput | - | 64.51% | **51.91%** |
| L1/TEX throughput | - | 74.58% | **65.64%** |
| L2 throughput | - | 58.33% | **14.78%** |
| Achieved occupancy | - | 78.19% | 29.05% |
| Executed instructions | - | - | 3.559 M |
| Warp cycles / instruction | - | - | 18.18 |
| Dynamic shared memory / CTA | - | 0 | 45.06 KB |

FC1 的 P2 收益为 **9.3%**，但仍比 FP16 cuBLAS 慢 26.4%。所以更大 tile 和
staging 是正确方向，却还不是终点：下一版需要在不破坏 bit-exact FP16
boundary 的前提下，减少 shared staging/同步开销，或使用双缓冲覆盖搬运。

## 6. SNN 到底消除了哪些非矩阵算子

T1 capture counter 记录了以下融合：

| 被融合或消除的工作 | T1 数量 |
|---|---:|
| DyHT baseline launches subsumed | 120 |
| AA 后独立 STBIF/pack launch eliminated | 12 |
| 独立 QKV state-update launch eliminated | 12 |
| FC1 后独立 STBIF/pack launch eliminated | 12 |
| 合计记录的独立 launch equivalents | 156 |

同时记录到：

| 被避免的 dense 中间结果 | 元素数 |
|---|---:|
| generic STBIF dense writes elided | 12,708,864 |
| AA-output-pack dense writes elided | 3,631,104 |
| FC1-STBIF dense writes elided | 7,262,208 |

这些计数不能全部简单相加为唯一字节数，因为 specialized counter 可能描述 generic counter 的子路径；但它们明确证明融合减少的是：

- 独立 DyHT/quantizer/neuron kernel；
- dense activation 的全局写回和再次读取；
- dense activation 到 P/N 的第二次转换。

不过 `torch.compile` 也会融合很多 PyTorch pointwise，因此相对 compiled-FP16 的真实 kernel launch 数差距没有 156 那么大：

| 路径 | 实际 kernel launches/request |
|---|---:|
| SNN T1 | 123 |
| compiled FP16 | 141 |
| compiled W4A4 | 199 |
| native-INT4 P1 | **93** |
| native-INT4 P2 | **93** |

所以相对 compiled-FP16，**launch 数只减少了 18 个**。156 是相对 unfused SNN 实现被手工吸收的工作，不应错误地全部算成相对 Inductor 的收益。

P1 的 93 次 request kernel 包括 91 个 CUDA Graph node 和
`CUDAGraph.replay()` 前的 2 个 PyTorch helper kernel。相比旧 compiled-W4A4，
P1 每个请求减少 106 次 kernel。

## 7. CUDA Graph 和运行时提交开销

Nsight Systems 在一个 NVTX 标记请求中测得：

| 路径 | CPU/NVTX callable 区间 | 请求开始到 GPU Graph 启动 | GPU Graph duration |
|---|---:|---:|---:|
| SNN T1 direct Graph replay | **64.8 us** | **39.5 us** | **663.0 us** |
| compiled FP16 / Inductor CUDAGraph Trees | 313.0 us | 271.4 us | 835.5 us |
| compiled W4A4 / Inductor CUDAGraph Trees | 338.5 us | 293.0 us | 954.5 us |
| native-INT4 P1 direct Graph replay | 118.6 us | 53.4 us | 814.3 us |

Nsight tracing 会放大 CPU 侧时间，所以不能把这张表直接与无 tracing 的 0.6707/0.9369/1.0762 ms 相加比较。但方向非常明确：

- SNN 是一次直接 `CUDAGraph.replay()`。
- compiled QANN 虽然也使用 Inductor CUDAGraph Trees，但进入 graph 前仍有 compiled callable、参数管理和 CUDAGraph Tree runtime。
- SNN 的 GPU Graph 本身也更短，不是只靠 CPU launch 获胜。
- P1 也使用一次直接 `CUDAGraph.replay()`，host/runtime 明显短于 compiled QANN；
  但其 GPU Graph 仍比 SNN T1 长约 151 us。

P1 行使用 `--cuda-graph-trace=node`，Nsight tracing 将无 tracing 的
0.7720 ms 放大到 0.8143 ms；它只用于调度路径和 graph-node 数诊断。

因此端到端加速由两部分组成：

```text
GPU graph 更短
+ direct graph replay 的 host/runtime 路径更短
```

## 8. 目前最准确的归因

按重要性排序：

1. **W4A2 linear producer-consumer 路径更快。**
   - 相对 FP16 主要 linear 节省约 157.7 us。
   - 相对 W4A4 linear+pack 节省约 246.0 us。
2. **直接固定 CUDA Graph 的提交路径更轻。**
   - SNN 直接 replay；QANN 经过 Inductor CUDAGraph Trees runtime。
3. **attention 融合有约 20 us 的次要收益。**
   - QK、neuron、AV、epilogue 和 pack 在一个 kernel 内完成。
4. **融合减少 dense 中间写回。**
   - 主要收益发生在 cache/L1/L2 和 launch，而不是 DRAM 饱和带宽。
5. **神经元状态不是加速来源。**
   - 相对 compiled-FP16，它额外消耗约 42.7 us。
6. **不是稀疏跳过带来的收益。**
   - 当前默认 AW sparse policy 为 `never`；T1 的 48 个主要 linear 都执行。
7. **不是减少主要矩阵乘次数。**
   - 三条路径的 48 linear + 12 QK + 12 AV 相同。
8. **P1 已证明 native INT4 QANN 可以超过 compiled-FP16。**
   - P1 为 0.7700 ms，compiled-FP16 为 0.9257 ms。
   - 但 P1 linear 本身只在隔离加权结果中略快，整图收益依赖融合和直接 Graph。
9. **P2 证明 P1 的主要诊断成立，但也暴露了下一层瓶颈。**
   - M32xN64 staging 将 P1 再加速 1.0535x，且 kernel 数不变。
   - L2 压力显著下降后，shared-memory MIO/synchronization 成为限制。

## 9. 下一步优化优先级

### 第一优先级：SNN W4A2 linear

它占 SNN T1 kernel device-time 的 57.5%。Nsight Compute 显示其 Compute 23.6%、Memory 37.5%、DRAM 10.5%，优先考虑：

- 减少 scale、metadata 和 epilogue 的 L1/L2 访问；
- 检查权重 plane 和 P/N plane 的 tile reuse；
- 减少仍然存在的 FP32 linear delta 落地；
- 只在能保持 cache locality 时扩大 producer-consumer fusion；
- 不要优先做 DRAM-only 优化或继续增加 bit-serial MMA 数。

### 第二优先级：DyHT/STBIF/QKV state

它们合计 128.4 us，占 19.3%。应继续减少：

- voltage/tracer/cumulative state 的重复读写；
- 首步初始化与通用 timestep 分支；
- QKV state 和 AA kernel 之间的 state traffic。

### 第三优先级：QANN P2 W4A4 数据路径

P2 已实现 QKV/FC1 的 `M32 x N64` shared staging，并把 P1 的 linear 差距
缩小约 39.8 us。下一步若要继续缩小与 SNN T1 的差距，重点是：

- 为当前 P2 staging 加入 K-tile 双缓冲，覆盖 global-to-shared 搬运；
- 测试更小的 K-stage，以 2 CTA/SM 与同步次数之间做权衡；
- 为 FC1 单独测试更大的 N tile，但必须以全图收益为准；
- 直接从 epilogue 寄存器生成下一层 A4，避免写 FP16 后立即重读；
- 降低其余 35 个 pipeline linear 的 L1/L2 traffic；
- 减少 FP16 dense output 的物化；
- 让 INT4 epilogue 直接产生下一消费者需要的数据格式；
- native-INT4 QK/AV 已完成，不应再通过改变 checkpoint bit 范围换取速度；
- kernel 数已经保持在 93，后续以 device-time 为主优化。

### 暂不优先：SNN fused AA

T1 fused AA 只有 65.9 us，占 9.9%。其代表性 kernel 的 Compute 18.3%、Memory 33.7%、DRAM 6.3%，更像小 grid、同步和状态 epilogue 限制，而不是 DRAM 或 Tensor Core 饱和。除非 linear 和 state 已明显下降，否则 AA 不是当前第一热点。

## 10. 复现 artifacts

- SNN T1 kernel profile：[stepwise-t1-final-optimized-gpu0-20260805.json](../results/profiles/stepwise-t1-final-optimized-gpu0-20260805.json)
- compiled-FP16 unique-kernel profile：[qann-compiled-fp16-unique-kernels-gpu0-20260805.json](../results/profiles/qann-compiled-fp16-unique-kernels-gpu0-20260805.json)
- compiled-W4A4 unique-kernel profile：[qann-compiled-w4a4-unique-kernels-gpu0-20260805.json](../results/profiles/qann-compiled-w4a4-unique-kernels-gpu0-20260805.json)
- P1 release 汇总：[p1_summary.json](../results/qann_p1/gpu0_20260805_native_int4/p1_summary.json)
- P1 代表进程 breakdown：[release_a7_run2.json](../results/qann_p1/gpu0_20260805_native_int4/release_a7_run2.json)
- P1 native-INT4 NCU 目录：[qann_p1_native_int4_breakdown_gpu0_20260805](../results/profiles/qann_p1_native_int4_breakdown_gpu0_20260805)
- P2 release 汇总：[p2_summary.json](../results/qann_p2/gpu0_20260805_m32n64_v1/p2_summary.json)
- P2 代表进程 breakdown：[p2_pair_run1.json](../results/qann_p2/gpu0_20260805_m32n64_v1/p2_pair_run1.json)
- P2 1000 张准确率：[p2_accuracy1000.json](../results/qann_p2/gpu0_20260805_m32n64_v1/p2_accuracy1000.json)
- P2 matched-QKV/FC1 NCU 目录：[qann_p2_m32n64_gpu0_20260805](../results/profiles/qann_p2_m32n64_gpu0_20260805)
- P1 Nsight Systems report：[nsys-qann-p1-native-int4-node-gpu0-20260805.nsys-rep](../results/profiles/nsys-qann-p1-native-int4-node-gpu0-20260805.nsys-rep)
- matched-QKV SNN W4A2 完整 NCU report：[ncu-snn-t1-wna2-qkv-full-gpu0-20260805.ncu-rep](../results/profiles/ncu-snn-t1-wna2-qkv-full-gpu0-20260805.ncu-rep)
- matched-QKV SNN W4A2 NCU CSV：[ncu-snn-t1-wna2-qkv-full-gpu0-20260805-details.csv](../results/profiles/ncu-snn-t1-wna2-qkv-full-gpu0-20260805-details.csv)
- SNN W4A2 Nsight Compute CSV：[ncu-snn-t1-wna2-gpu0-20260805.csv](../results/profiles/ncu-snn-t1-wna2-gpu0-20260805.csv)
- SNN AA Nsight Compute CSV：[ncu-snn-t1-aa-gpu0-20260805.csv](../results/profiles/ncu-snn-t1-aa-gpu0-20260805.csv)
- QANN W4A4 Nsight Compute CSV：[ncu-qann-w4a4-linear-gpu0-20260805.csv](../results/profiles/ncu-qann-w4a4-linear-gpu0-20260805.csv)
- FP16 representative GEMM Nsight Compute CSV：[ncu-qann-fp16-representative-gemm-gpu0-20260805.csv](../results/profiles/ncu-qann-fp16-representative-gemm-gpu0-20260805.csv)
- SNN Nsight Systems report：[nsys-snn-t1-cudagraph-gpu0-20260805.nsys-rep](../results/profiles/nsys-snn-t1-cudagraph-gpu0-20260805.nsys-rep)
- compiled-FP16 Nsight Systems report：[nsys-qann-compiled-fp16-gpu0-20260805.nsys-rep](../results/profiles/nsys-qann-compiled-fp16-gpu0-20260805.nsys-rep)
- compiled-W4A4 Nsight Systems report：[nsys-qann-compiled-w4a4-gpu0-20260805.nsys-rep](../results/profiles/nsys-qann-compiled-w4a4-gpu0-20260805.nsys-rep)

复现脚本：

- [profile_stepwise_cuda_graph.py](../scripts/profile_stepwise_cuda_graph.py)
- [profile_qann_compiled.py](../scripts/profile_qann_compiled.py)
- [ncu_target_t1_qann.py](../scripts/ncu_target_t1_qann.py)
- [profile_qann_p1_single_operator.py](../scripts/profile_qann_p1_single_operator.py)
- [profile_qann_p1_request.py](../scripts/profile_qann_p1_request.py)
- [benchmark_qann_p1.py](../scripts/benchmark_qann_p1.py)

## 11. S2 小优化更新（2026-08-06）

S2 在 S1 上增加了两项 bitwise-exact 优化：

- fused FC1 复用预计算的 realized bias，T1 删除 12 个、T4 删除 24 个小 kernel；
- FC1 ST-BIF tracer 从 FP32 改为 INT8，persistent state 减少 20.78 MiB。

同进程交错 A/B：

| horizon | S1 | S2 | 节省 | logits |
|---|---:|---:|---:|---|
| T1 | 0.645120 ms | **0.624448 ms** | 20.672 us | bitwise exact |
| T4 | 2.991104 ms | **2.934784 ms** | 56.320 us | bitwise exact |
| T8 | 6.157312 ms | **6.066176 ms** | 91.136 us | bitwise exact |

T1 clean kernel breakdown 更新为：

| 类别 | S2 时间 | 占比 |
|---|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 259.802 us | 42.26% |
| fused FC1 W4A2+STBIF+pack | 116.613 us | 18.97% |
| block/QKV/head state | 97.869 us | 15.92% |
| fused AA | 66.509 us | 10.82% |
| patch convolution | 42.296 us | 6.88% |
| 其余 | 31.663 us | 5.15% |
| **合计** | **614.752 us** | **100%** |

与 P2 相比，S2 T1 端到端快 106.544 us；linear 快约 194.9 us，但
state/pointwise 仍慢约 71.3 us。下一步仍应优先优化占 61.23% 的 W4A2
linear，其次是 block DyHT/state。

W4A2 QKV+ST-BIF 融合也已实现并测试 M64、M32 和仅 T1 hybrid。M32 能使
T1 再快约 21 us，但全 timestep 版本在 T4/T8 分别退化约 106/273 us；
hybrid 在 300 对 A/B 中仍有 T6/T7 退化，因此默认关闭。

完整实现、T1/T4 breakdown、QKV 候选失败原因和复现命令见：
[SNN_S1_S2_SMALL_OPTIMIZATION_ZH.md](SNN_S1_S2_SMALL_OPTIMIZATION_ZH.md)。

## 12. fused FC1 内部阶段 A-F breakdown（2026-08-06）

这里分析的是 S2 的一个代表性
`W4A2 FC1 + ST-BIF + P/N pack` kernel，形状为
`M=197, N=3072, K=768`。生产环境下 12 层合计 116.613 us，即平均
**9.718 us/次**。

使用 Nsight Compute `SourceCounters` 对相同的 S2 INT8-tracer kernel 做了
3 次独立 PC sampling，共 4274 个 warp-residency samples。结果不是按
CUDA 指令数估算：这里使用所有 warp PC samples 作为阶段驻留时间的代理。

| 阶段 | 工作 | PC samples | kernel 占比 | 三次标准差 | 按 9.718 us 折算 |
|---|---|---:|---:|---:|---:|
| A | CTA/寄存器初始化、shared FP32 tile 清零 | 479 | **11.21%** | 0.60 pp | 1.089 us |
| B | packed A2/W4 `cp.async` 搬运、wait、barrier | 975 | **22.81%** | 1.98 pp | 2.217 us |
| C | shared fragment load、8 个 bit-plane 组合的 BMMA/累加 | 970 | **22.70%** | 0.94 pp | 2.206 us |
| D | activation/weight scale、bias、FP32 shared epilogue | 399 | **9.34%** | 0.32 pp | 0.907 us |
| E | ST-BIF input/state load、阈值判断、voltage/INT8 tracer 写回 | 844 | **19.75%** | 0.33 pp | 1.919 us |
| F | 正负 spike ballot、fragment offset、P/N packed store | 607 | **14.20%** | 0.47 pp | 1.380 us |
| **合计** |  | **4274** | **100.00%** |  | **9.718 us** |

最重要的结论：

- B+C 占 **45.51%**，其中数据 staging 与 BMMA 几乎各占一半；该 kernel
  不能简单归类成“纯计算瓶颈”。
- E+F 占 **33.95%**，说明 FC1 GEMM 之外的神经元状态和输出 pack
  已经接近三分之一；只优化 W4A2 BMMA 的理论上限有限。
- A+D 仍占 **20.54%**。特别是 A 的 shared tile 全量清零值得检查；
  最后一行完全 padding 的 CTA 以及只写有效元素可能有进一步空间。
- 指令占比不能替代时间占比：阶段 C 执行约 43.4% 的指令，但只占约
  22.7% 的 PC samples；阶段 B 的指令约 13.1%，却占约 22.8%，主要代价
  是 `cp.async` 完成等待和 CTA barrier。

口径限制：

- 这些比例是零侵入的 PC-sampling 估计，不是把 kernel 拆成 6 次 launch；
  因此保留了真实的 cache、barrier 和 producer-consumer 关系。
- 表中的微秒只是用生产 `torch.profiler` 的 9.718 us 乘阶段占比，不能当作
  6 个独立 CUDA event 的实测值。NCU 11-pass replay 自身测得
  11.90--12.06 us，不能与无 profiler 的生产时间直接混用。
- B 的三次波动最大（1.98 个百分点），符合异步搬运和 barrier sampling
  对运行时噪声更敏感；排序和总体结论在三次采样中不变。

复现：

```bash
BGEMM_NCU_LINEINFO=1 BGEMM_SNN_OPT_VARIANT=S2 \
ncu --target-processes all --nvtx --nvtx-include 'profile/' \
  --kernel-name 'regex:wna2_fused_linear_kernel' \
  --launch-skip 2 --launch-count 1 --replay-mode kernel \
  --section SourceCounters --section SpeedOfLight \
  --export results/profiles/fc1-stage-source --force-overwrite \
  python scripts/ncu_target_t1_qann.py \
  --path snn_t1 --device cuda:0 --warmup 5

python scripts/summarize_snn_fc1_stage_samples.py \
  results/profiles/fc1-stage-source.ncu-rep
```

本次三份原始 report 和汇总 JSON：

- [ncu-snn-s2-t1-fused-fc1-source-lineinfo-gpu0-20260806.ncu-rep](../results/profiles/ncu-snn-s2-t1-fused-fc1-source-lineinfo-gpu0-20260806.ncu-rep)
- [ncu-snn-s2-t1-fused-fc1-source-lineinfo-r2-gpu0-20260806.ncu-rep](../results/profiles/ncu-snn-s2-t1-fused-fc1-source-lineinfo-r2-gpu0-20260806.ncu-rep)
- [ncu-snn-s2-t1-fused-fc1-source-lineinfo-r3-gpu0-20260806.ncu-rep](../results/profiles/ncu-snn-s2-t1-fused-fc1-source-lineinfo-r3-gpu0-20260806.ncu-rep)
- [snn-s2-t1-fused-fc1-stage-breakdown-gpu0-20260806.json](../results/profiles/snn-s2-t1-fused-fc1-stage-breakdown-gpu0-20260806.json)

## 13. S3 FP16 shared-transpose FC1 更新

S3 已实现 fused FC1 的 FP16 scale/bias/voltage、host 预计算 reciprocal、
4 KiB FP16 shared transpose、连续 FP16 ST-BIF 和 P/N ballot pack。

1000 张 ImageNet 上，T8 Top-1 从 S2 的 78.10% 变为 S3 的 78.40%，没有
观察到精度下降；但预测一致率为 94.40%，所以它不是 lossless/bitwise
优化。最终100对同进程交错 benchmark 中，T1/T4/T8 分别节省
15.488/121.856/259.504 us。

第一版 direct accumulator epilogue 已撤销，因为跨行状态请求使 T4 fused
FC1 慢22.257 us。最终版本恢复线程布局重排，但 transpose buffer 从8 KiB
FP32降为4 KiB FP16；consumer warp 连续处理同一行32通道。当前二进制下，
T1 的12次 fused FC1 从116.314降到107.480 us（1.0822x），T4 的48次从
620.408降到559.711 us（1.1084x），因此现在可以确认 FC1 本体真正加速。

实现、精度、速度和 profiler 数据见：
[SNN_S3_FP16_DIRECT_OPTIMIZATION_ZH.md](SNN_S3_FP16_DIRECT_OPTIMIZATION_ZH.md)。

## 14. S4 普通 W4A2 与 FP16 state-stream 更新

S4 在 S3 上把普通、非融合的 QKV/projection/FC2 改为 FP16
scale/bias/output，并把 QKV state 和 block DyHT residual/state stream
改为 FP16。QKV linear 与 QKV ST-BIF 仍是两个 kernel，没有通过融合改变
消融合同。

同进程、同 RTX 4090、100 对交错 CUDA Event 中：

| horizon | S3 | S4 | 节省 | speedup |
|---|---:|---:|---:|---:|
| T1 | 0.609280 ms | **0.587776 ms** | 21.504 us | 1.0366x |
| T4 | 2.823616 ms | **2.596864 ms** | 226.752 us | 1.0873x |
| T8 | 5.806912 ms | **5.289984 ms** | 516.928 us | 1.0977x |

T1 同卡 kernel breakdown：

| 类别 | S3 | S4 | S4 节省 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 260.498 us | **222.540 us** | **37.958 us** |
| fused FC1 | 108.756 us | **105.266 us** | 3.491 us |
| fused AA | **66.360 us** | 66.683 us | -0.323 us |
| block DyHT-ST-BIF-pack | 66.373 us | **65.141 us** | 1.232 us |
| QKV ST-BIF state | **26.357 us** | 26.965 us | -0.608 us |
| patch/head/cast/reduction/其他 | **80.503 us** | 95.069 us | -14.566 us |
| **device-time 合计** | **608.847 us** | **581.664 us** | **27.183 us** |

因此 T1 加速来源不是少算 QK/AV，也不是删掉 linear，而是普通 W4A2
epilogue/output：单项节省 37.958 us。T4 时 FP16 block DyHT 与 QKV state
再合计节省 111.548 us，所以它对后续 timestep 也通用。

1000 张固定 ImageNet 样本上，S4 T8 为 78.6%，S3 为 78.4%；当前样本上
最终 accuracy 没有下降，但 T1 为 35.9% vs 37.4%，且 T8 预测一致率
94.5%，因此 S4 不是 bitwise/lossless 优化。

S4 与 QANN P2 的 T1 性能来源消融：

| 类别 | S4 | P2 |
|---|---:|---:|
| 48 个主要 linear | **327.8 us** | 571.3 us |
| attention producer-consumer | 93.6 us | **80.8 us** |
| block state/pointwise | 65.1 us | **26.6 us** |
| patch/head/cast/reduction/其他 | 95.1 us | **45.4 us** |
| device-time 合计 | **581.7 us** | 724.1 us |

S4 的 243.5 us linear 优势覆盖约 101 us 的 SNN state/attention/边界额外
成本。但 S4 T1 accuracy 为 35.9%，P2 为 77.2%，该表只能解释 kernel
来源，不能声称等精度 Pareto dominance。

完整实现、T1/T4 breakdown、1000 张精度、负优化筛选、复现命令和 CUDA
replay 中间早退分析见：
[SNN_S4_END_TO_END_FP16_OPTIMIZATION_ZH.md](SNN_S4_END_TO_END_FP16_OPTIMIZATION_ZH.md)。

## 15. S4.1 每 timestep 早退更新

S4.1 把固定 T8 graph 拆为一张 T1 reset/ingress graph 和七张延续
persistent state 的 continuation graph。每一步计算 cumulative-logit
`top1-top2` margin、同步到 host，并立即判断是否退出。

S4 与 S4.1 的 T1--T8 logits 全部 bitwise exact。100 对同进程、同 GPU
交错测试中，强制跑满 T8 时：

| 模式 | median | 相对 S4 |
|---|---:|---:|
| S4 固定 T8 | 5.270167 ms | 基线 |
| S4.1 每步检查、强制 T8 | 5.601829 ms | +331.662 us / +6.29% |

500 calibration + 500 validation 得到统一 margin threshold 3.3419075。
在 validation 上：

- T8 Top-1 76.8%，S4.1 early-exit Top-1 76.6%；
- 与 T8 prediction 一致率 99.8%；
- 平均退出 timestep 为 5.086；
- 真实动态 replay mean 从 5.281523 降到 3.529137 ms；
- mean speedup 为 1.4965x；
- 40.6% 样本仍跑满 T8，因此 P90 从 5.277969 增至 5.611635 ms。

完整设计、退出分布、准确率、最坏开销与复现命令见：
[SNN_S4_1_EARLY_EXIT_ZH.md](SNN_S4_1_EARLY_EXIT_ZH.md)。

补充的 fixed-horizon T1--T8 交错 benchmark 表明，S4.1 在 T1 的检查成本为
28.097 us；T2--T8 每新增一个检查点平均增加 42.413 us。累计开销从 T1 的
28.097 us 线性增长到 T8 的 324.987 us，相对退化稳定在约 4.72%--6.18%。

## 16. S4.2 Device Graph Tail Launch 更新

S4.2 保持 S4.1 的八张 graph 和 early-exit policy，但把每步
`D2H -> host sync -> CPU decision -> host launch` 替换成 GPU 内的 fused
top-2/margin/threshold kernel 和 `cudaStreamGraphTailLaunch`。

同进程、同 RTX 4090、100 轮三路交错 fixed-horizon benchmark：

| horizon | S4 fixed | S4.1 host | S4.2 device tail | S4.2 相对 S4 | S4.2 比 S4.1 节省 |
|---|---:|---:|---:|---:|---:|
| T1 | 0.596664 ms | 0.622593 ms | 0.611021 ms | +14.357 us | 11.572 us |
| T2 | 1.255847 ms | 1.325983 ms | 1.280003 ms | +24.156 us | 45.980 us |
| T3 | 1.927234 ms | 2.040625 ms | 1.956218 ms | +28.985 us | 84.407 us |
| T4 | 2.598241 ms | 2.753594 ms | 2.632562 ms | +34.321 us | 121.032 us |
| T5 | 3.268079 ms | 3.467870 ms | 3.307644 ms | +39.565 us | 160.226 us |
| T6 | 3.940047 ms | 4.179338 ms | 3.983914 ms | +43.867 us | 195.424 us |
| T7 | 4.612275 ms | 4.895091 ms | 4.663847 ms | +51.572 us | 231.244 us |
| T8 | 5.289170 ms | 5.616133 ms | 5.344153 ms | +54.983 us | 271.980 us |

由此可把控制开销进一步拆为：

- T1 fused confidence 和最终结果回传固定成本约 14.36 us；
- T2--T8 每个新增 check/tail-launch 边界平均约 5.80 us；
- S4.1 相同测试中每个新增 host-controlled 边界约 43.0 us；
- T8 时 S4.2 消除了 S4.1 约 83.2% 的控制开销。

500 张 validation 的实际动态结果：

| 模式 | mean | median | P90 |
|---|---:|---:|---:|
| S4 固定 T8 | 5.287058 ms | 5.278078 ms | 5.283713 ms |
| S4.1 host early exit | 3.550178 ms | 2.769358 ms | 5.629208 ms |
| S4.2 device-tail early exit | **3.375051 ms** | **2.641105 ms** | 5.350130 ms |

S4.1 和 S4.2 使用同一个 threshold 3.3419075，退出直方图完全一致，平均
退出 timestep 都是 5.086。两者 exit timestep、prediction 和 margin
trace 的一致率均为 100%，T1--T8 cumulative logits 与固定 S4 全部
bitwise exact。因此这 175.127 us 的 mean 收益完全来自调度，不是改变模型
计算。

详细实现、graph node 合同、限制与复现命令见：
[SNN_S4_2_DEVICE_TAIL_EARLY_EXIT_ZH.md](SNN_S4_2_DEVICE_TAIL_EARLY_EXIT_ZH.md)。

## 17. S4.3 全网络浮点张量 FP16 更新

S4.3 已把 patch/embedding、AA scaled workspace、after-attention state、
classifier/logits 等 S4.2 剩余网络 FP32 张量改为 FP16。可达网络 tensor
审计结果为 `network_fp32_elements = 0`；Device Tail 的 16 个 FP32
threshold 元素是调度控制数据，未混入网络统计。

固定 horizon 的实际 Device Tail wall time：

| horizon | S4.2 | S4.3 | 节省 |
|---|---:|---:|---:|
| T1 | 0.598962 ms | **0.550790 ms** | 48.172 us |
| T4 | 2.604334 ms | **2.499983 ms** | 104.351 us |
| T8 | 5.307494 ms | **5.127342 ms** | 180.152 us |

T1 的首要收益不是进一步加速 W4A2，而是把不合适的 FP16 cuDNN patch
convolution 改写为等价的 non-overlap FP16 Tensor Core GEMM：patch 主
计算由 224.279 us 降到 7.877 us，最终比 S4.2 FP32 patch 的
41.864 us 也更快。T4 时 FP16 AA state/workspace 另节省约 34.806 us。

1000 张固定样本的 T8 Top-1 从 78.6% 变为 78.4%（-0.2 pp），因此 S4.3
不是 bitwise-exact 优化。完整实现、T1/T4 breakdown、T1--T8 accuracy
以及真实 early-exit 结果见
[SNN_S4_3_ALL_FP16_OPTIMIZATION_ZH.md](SNN_S4_3_ALL_FP16_OPTIMIZATION_ZH.md)。

## 18. S6 W4A2 linear 更新（2026-08-07）

S6 以 S5 为唯一基线，对普通 QKV/projection/FC2 和 fused FC1 使用：

- P/N 两组独立 BMMA accumulator；
- 每个 K256 weight fragment 只读取一次；
- W4 四个 weight plane 完全展开；
- K768/K3072 编译期 fixed-K loop；
- fused FC1 T1 initialize-state 模板。

S5 的 AA mode 8、全 FP16 网络、Device Graph Tail Launch、early-exit
策略和矩阵乘次数均未改变。

正式同进程 Device-Tail benchmark：

| horizon | S5 | S6 | S6 节省 |
|---|---:|---:|---:|
| T1 | 0.545135 ms | **0.479211 ms** | **65.924 us，12.09%** |
| T4 | 2.470928 ms | **2.250644 ms** | **220.284 us，8.92%** |
| T8 | 5.066533 ms | **4.634740 ms** | **431.793 us，8.52%** |

fresh T1 kernel profile 可直接定位收益：

| 类别 | S5 T1 | S6 T1 | S6 节省 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 223.309 us | **174.761 us** | 48.548 us |
| fused FC1 W4A2+ST-BIF+pack | 106.620 us | **88.984 us** | 17.636 us |
| AA | 61.761 us | 62.088 us | -0.327 us |
| DyHT/pack | 69.332 us | 70.701 us | -1.369 us |
| QKV state | 26.603 us | 26.871 us | -0.268 us |
| 其他 | 30.911 us | 31.088 us | -0.177 us |
| kernel sum | 518.536 us | **454.494 us** | **64.042 us** |

所以 S6 T1 加速不是减少 QK/AV、linear 或神经元次数，而是 W4A2
linear 本身节省约 66.2 us；其他类别基本不变。

单算子最终值为：

| kernel | S5 | S6 | speedup |
|---|---:|---:|---:|
| QKV | 4.952 us | **4.101 us** | 1.2075x |
| projection | 3.710 us | **2.980 us** | 1.2450x |
| FC2 | 8.063 us | **5.931 us** | 1.3595x |
| fused FC1 initialize | 7.942 us | **6.498 us** | 1.2222x |
| fused FC1 steady | 8.306 us | **7.225 us** | 1.1496x |

两个候选没有进入默认 S6：

- FC1 steady-state 提前预取 voltage/tracer 使 kernel 从 8.306 增到
  11.063 us，寄存器 live range/调度压力超过访存 overlap 收益；
- FC2 M16×N64 使 fixed-K kernel 从 5.931 增到 6.478 us，因为
  weight tile 在两倍 CTA 间重复 staging；继续保留 M32×N64。

1,000 张固定样本上，S5/S6 的 T1--T8 logits 最大绝对误差均为 0，
Top-1 曲线完全一致；500 张 early-exit validation 的退出直方图也完全
一致，mean latency 从 3.227522 降到 2.944480 ms。

需要继续保持比较口径：S6 T1 Top-1 为 36.4%，QANN P2 为 77.2%，因此
S6/P2 只能用于性能来源消融，不能当作同精度 Pareto 点。

完整实现轨迹、单算子消融、T1/T4/T8 breakdown、错误与负优化记录见：
[SNN_S6_W4A2_LINEAR_OPTIMIZATION_ZH.md](SNN_S6_W4A2_LINEAR_OPTIMIZATION_ZH.md)。

## 19. S7 统一 DyHT endpoint 更新（2026-08-07）

S7 删除了 S6 norm 路径中的差分 DyHT 与独立 voltage，并将新
bias-allocation checkpoint 原来在 PyTorch 中物化的 allocated current
合入同一个 CUDA producer。

新旧 checkpoint 在 S7 中都使用：

```text
kernel: dyht_endpoint_stbif_pack_producer_kernel
state:  cumulative_input FP16 + tracer INT8
params: scale_over_threshold[C] + endpoint_bias[T,C]
```

25 个 norm 的 runtime layer audit 表明，两种 checkpoint 的 kernel symbol、
state、参数 shape 和 dispatch API 完全相同；差异仅是加载阶段生成
`endpoint_bias` 的 schedule 内容。

旧 compact checkpoint 的正式 Device-Tail 延迟：

| horizon | S6 | S7 | S7 节省 |
|---|---:|---:|---:|
| T1 | 0.487830 ms | **0.481736 ms** | 6.094 us |
| T4 | 2.248289 ms | **2.207572 ms** | 40.717 us |
| T8 | 4.635841 ms | **4.542072 ms** | 93.769 us |

旧 checkpoint 的 DyHT/pack kernel breakdown：

| horizon | S6 DyHT/pack | S7 endpoint/pack | 节省 |
|---|---:|---:|---:|
| T1 | 69.868 us | **62.127 us** | 7.741 us |
| T4 | 350.995 us | **318.500 us** | 32.495 us |

T1 的收益较小，因为首步原本就不读取 previous state；T2 后开始删除
voltage read/write 和 previous-DyHT 重算，所以累计收益随 timestep 增长。

新 bias-allocation checkpoint 的原 S6 路径还包含：

```text
FP16→FP32 cast/current copy
allocated-current multiply
allocated-current add
generic ST-BIF + pack
```

这四部分在 T4 合计 1,373.588 us。S7 统一 endpoint producer 仅为
320.771 us，因此：

| horizon | 新 checkpoint S6 | 新 checkpoint S7 | S7 节省 |
|---|---:|---:|---:|
| T1 | 0.828124 ms | **0.586520 ms** | 241.604 us |
| T4 | 3.676346 ms | **2.603438 ms** | 1,072.908 us |

完整 ImageNet 50k 精度：

| Checkpoint | 对比 timestep | S6 | S7 | 变化 |
|---|---:|---:|---:|---:|
| 旧 compact | T8 | 77.242% | 77.232% | -0.010 pp |
| 新 bias allocation | T4 | 73.014% | 73.056% | +0.042 pp |

S7 改变了 FP16 运算结合顺序，因此不是逐 bit 等价；完整 50k 结果表明
误差仅为阈值舍入级波动。

删除的 25 个 norm FP16 voltage 共：

$$
3,631,872\times2
=
7,263,744\ \text{bytes}
$$

recurrent state 从 5 bytes/element 降到 3 bytes/element，即容量和
steady-state state IO 理论减少 40%。

详细数学推导、clip-containment 条件、实现轨迹、初版负优化、测试与所有
artifacts 见：
[SNN_S7_UNIFIED_DYHT_ENDPOINT_OPTIMIZATION_ZH.md](SNN_S7_UNIFIED_DYHT_ENDPOINT_OPTIMIZATION_ZH.md)。

## 20. S7.2 精确整数 cutoff 与 K256 W4A2 更新（2026-08-07）

S7.2 完成两项优化：

1. 将 S7 attention bias 的 FP32 scale、除法和 bias 加法替换为 warmup
   阶段预计算的 INT16 cutoff，replay 中只执行 INT32 compare；
2. 将普通 QKV、projection 和 FC2 的 K512 双缓冲改成按形状选择的 K256
   双缓冲。

S7.2 的正确性基线是 S7，而不是使用近似 FP16 attention arithmetic 的
S7.1。1000 张逐 logits 验证和完整 ImageNet 50K 均确认 S7/S7.2 的
T1--T8 输出完全相同。

### 20.1 T1 更新

同一 T1 kernel-profile 协议：

| 类别 | S7.1 | S7.2 | 变化 |
|---|---:|---:|---:|
| fused FC1 | `87.744 us` | `88.038 us` | `+0.294 us` |
| AA fused | `79.764 us` | `74.008 us` | `-5.756 us` |
| FC2 | `76.913 us` | `75.900 us` | `-1.013 us` |
| DyHT endpoint / pack | `58.733 us` | `58.955 us` | `+0.222 us` |
| QKV | `57.888 us` | `56.762 us` | `-1.126 us` |
| projection | `39.681 us` | `36.797 us` | `-2.884 us` |
| QKV state | `27.008 us` | `27.040 us` | `+0.032 us` |
| 其他 | `36.877 us` | `36.889 us` | `+0.012 us` |
| **device time 合计** | **`464.608 us`** | **`454.388 us`** | **`-10.220 us`** |

因此 S7.2 T1 的主要来源可以直接写成：

$$
\Delta T_{\mathrm{AA}}=-5.756\ \mu s
$$

$$
\Delta T_{\mathrm{QKV+Proj+FC2}}=-5.023\ \mu s
$$

两项直接收益合计 `10.779 us`，其他 kernel 的小幅波动抵消
`0.559 us`。

### 20.2 普通 W4A2 单算子

| 算子 | S7.1/S6 fixed-K | S7.2 K256 | 降低 |
|---|---:|---:|---:|
| QKV | `4.106 us` | `4.062 us` | `1.07%` |
| projection | `2.981 us` | `2.797 us` | `6.18%` |
| FC2 | `5.954 us` | `5.646 us` | `5.16%` |

三个算子的输出最大绝对误差均为 `0`。K256 pipeline 把 QKV/FC2 的
显式 shared memory 从约 `40 KiB/CTA` 降到 `20 KiB/CTA`，projection
从约 `44 KiB/CTA` 降到 `24 KiB/CTA`。

没有对三个形状统一强制 3 CTA/SM：FC2 在 3 CTA launch-bounds 下从
`5.954 us` 退化到 `6.098 us`。最终只有 K768、无 transpose 的 QKV
请求 3 CTA/SM，projection 和 K3072 FC2 保持 2 CTA/SM。

### 20.3 Device-Tail 端到端

| horizon | S7 | S7.2 | S7.2 节省 |
|---:|---:|---:|---:|
| T1 | `0.478476 ms` | `0.457330 ms` | `21.147 us` |
| T2 | `1.081837 ms` | `1.045250 ms` | `36.587 us` |
| T3 | `1.680554 ms` | `1.632451 ms` | `48.102 us` |
| T4 | `2.277849 ms` | `2.219311 ms` | `58.538 us` |
| T5 | `2.875841 ms` | `2.807603 ms` | `68.238 us` |
| T6 | `3.474178 ms` | `3.394288 ms` | `79.890 us` |
| T7 | `4.072656 ms` | `3.983380 ms` | `89.275 us` |
| T8 | `4.671198 ms` | `4.570711 ms` | `100.487 us` |

T1 降低 `4.42%`，T8 降低 `2.15%`。完整实现、失败尝试、50K 精度和
复现命令见
[SNN_S7_2_INTEGER_CUTOFF_K256_PIPELINE_OPTIMIZATION_ZH.md](SNN_S7_2_INTEGER_CUTOFF_K256_PIPELINE_OPTIMIZATION_ZH.md)。

## 21. S8.3 M32 Four-Tile Union 实验更新（2026-08-10）

S8.3 将四个相邻 M8 FC2 activation tile 合并为一个 M32 union，并让
`M32xN64` CTA 对相同 K 只构造一次 W4 shared working set。实现是逐 bit
等价的，但最终为负优化，因此只保留为
`S8.3-M32Union experimental`，不替换 S7.2。

### 21.1 T1 结果

相同新 bias-allocation checkpoint 和计时协议；S7.2/S8.3、S8/S8.3
分别在各自的同一进程中交替 benchmark：

| 直接配对 | baseline T1 | S8.3 T1 | S8.3 增加 |
|---|---:|---:|---:|
| S7.2 vs S8.3（1K） | 0.481817 ms | 0.520096 ms | 38.279 us |
| S8 vs S8.3（latency-only） | 0.501543 ms | 0.521357 ms | 19.815 us |

S7.2 与 S8.3 的 T1--T8 prediction agreement 均为 100%，maximum absolute
logit error 均为 0。因此差异完全来自执行开销，不是精度或算子语义变化。

### 21.2 FC1/FC2 来源

同协议 T1 kernel profile：

| 类别 | S7.2 | S8.3 | 增加 |
|---|---:|---:|---:|
| fused FC1 + ST-BIF + pack | 89.262 us | 97.472 us | 8.210 us |
| FC2 | 75.669 us | 107.804 us | 32.135 us |
| T1 graph median | 0.460576 ms | 0.499712 ms | 39.136 us |

S8.3 FC2 的 `107.804 us` 进一步分解为：

| 阶段 | latency | 占 FC2 |
|---|---:|---:|
| union metadata | 12.915 us | 11.98% |
| W4 uint4 gather | 30.470 us | 28.26% |
| four-M8 activation fragment | 15.486 us | 14.36% |
| W4 fragment build | 13.805 us | 12.81% |
| INT4 MMA + sync | 25.916 us | 24.04% |
| FP16 epilogue | 9.213 us | 8.55% |

### 21.3 为什么减少 weight 仍然变慢

T1 的实际统计为：

$$
U=45,632,\qquad O=84,658,\qquad \frac{U}{O}=53.90\%
$$

所以逻辑 W4 gather 确实减少 46.10%。但 K256 padding 后：

$$
P=56,832
$$

单一 four-tile union 的 activation/MMA 相对工作成为：

$$
\frac{4P}{O}=2.685
$$

同时 M32N64 只有 84 CTA。NCU 测得 61 register/thread、22,528 B
shared/CTA、theoretical occupancy 66.67%，但 achieved occupancy 只有
16.49%，waves/SM 只有 0.16；long-scoreboard 和 barrier stall 分别为
32.28% 与 29.50%，DRAM throughput 仅 5.48%。因此它受小网格、同步和
不连续 gather latency 限制，不是 DRAM bandwidth-bound。

### 21.4 最终门禁

| horizon | S7.2 | S8.3 | 回退 |
|---:|---:|---:|---:|
| T1 | 0.481817 ms | 0.520096 ms | 7.94% |
| T2 | 1.034073 ms | 1.125181 ms | 8.81% |
| T8 | 4.492465 ms | 4.746676 ms | 5.66% |

`M32N32` 和真正的 4-warp M32N64 都没有改善 T2/T8；warp-shuffle mask
广播也使单算子从 26.624 us 退化到 27.440 us，均未进入默认路径。

完整编码、实现轨迹、T1--T8、1K accuracy、六阶段 profile、NCU 和复现
命令见：
[SNN_S8_3_M32N64_FOUR_TILE_UNION_OPTIMIZATION_ZH.md](SNN_S8_3_M32N64_FOUR_TILE_UNION_OPTIMIZATION_ZH.md)。
