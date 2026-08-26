# 非训练优化全量复盘

更新日期：2026-07-23  
主要硬件：NVIDIA GeForce RTX 4090 (`sm_89`)  
范围：checkpoint PTQ、QANN-to-SNN 转换、W4A2/W5A2 算子、稀疏性、producer 融合、
AA、端到端推理与 CUDA Graph。本文不包含训练、QAT 或任何重新训练结果。

本文新增 2026-07-23 的 **W4A2** 实现与正式结果；后续第 1-14 节保留
2026-07-22 的 W5A2 全量实验，作为历史基线和各项优化来源。两条路径的每
timestep 激活都严格是 A2 `{-1, 0, +1}`。历史 CLI 名 `native_w5a1` 仅作为
`native_w5a2` 的兼容别名保留，不代表 A1 模型或发布合同。

## 0. 2026-07-23 W4A2 实现与决策

### 0.1 PTQ 与完整 ImageNet reference

48 个 transformer block Linear 已实现 signed W4 per-output-channel PTQ，code
范围为 `[-8, 7]`；patch embedding 和 classifier head 继续保留 FP32。默认
max-abs compact checkpoint 位于
[`w4-block-pc-quantized-checkpoint`](../results/snn_eval/w4-block-pc-quantized-checkpoint/)，
完整 50K ImageNet validation 结果位于
[`w4-block-pc-t8-imagenet-full-7gpu/aggregate`](../results/snn_eval/w4-block-pc-t8-imagenet-full-7gpu/aggregate/)，
T1-T8 数据见
[`accuracy_per_timestep.csv`](../results/snn_eval/w4-block-pc-t8-imagenet-full-7gpu/aggregate/accuracy_per_timestep.csv)。

| W4 reference path | Top-1 | Top-5 |
|---|---:|---:|
| QANN | 76.902% | 93.150% |
| SNN T1 | 36.262% | 60.824% |
| SNN T8 | 77.112% | 93.324% |

这是 PyTorch correctness reference。deploy frontier 的 N=1000 accuracy 与独立
3 images x 5 rounds latency 仍严格分开，不能把 latency 写成 50K 或 N=1000
cohort 的计时。

### 0.2 正式 W4 eager frontier 与图表

机器可读结果和图表位于
[`w4-maxabs-native-imma-stbif-qkv-n1000-final`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/)：

- [`frontier.csv`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/frontier.csv)
- [`deploy_frontier.png`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/deploy_frontier.png)
- [`deploy_frontier_all.png`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/deploy_frontier_all.png)
- [`deploy_frontier_three.png`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/deploy_frontier_three.png)

| Variant | T1 Top-1 / wall | T8 Top-1 / wall |
|---|---:|---:|
| QANN dense W4 | 76.8% / 10.264 ms | - |
| SNN dense | 35.8% / 21.520 ms | 77.4% / 141.752 ms |
| SNN + sparsity | 36.0% / 92.017 ms | 77.1% / 542.089 ms |
| SNN + bit pack | 36.2% / 9.328 ms | 77.6% / 60.051 ms |
| SNN + sparsity + bit pack | 36.2% / 9.396 ms | 77.6% / 60.650 ms |

### 0.3 W4 Graph、A/B 与静态稀疏

正式 Graph artifact 是
[`w4-maxabs-native-qkv-imma-t1-t8-final-gpu1.json`](../results/cuda_graph_inference/w4-maxabs-native-qkv-imma-t1-t8-final-gpu1.json)：

| Backend | T1 graph replay | T8 graph replay |
|---|---:|---:|
| bitpack | 2.024768 ms | 16.434465 ms |
| sparsity + bitpack | 1.799214 ms | 15.542517 ms |

eager combined T8 比 bitpack 慢约 1.0%，但 fixed graph combined T8 快约 5.4%。
这再次限定了 sparsity 的适用边界：eager 不启用；固定 shape/horizon、metadata
由 producer 直接给出且 launch overhead 被 capture 后，combined 才条件保留。

native W4/W5 A/B 位于
[`native_w4a2_ab_gpu4_final.json`](../results/native_w4a2_ab_gpu4_final.json)。
W4 使用 4 个而不是 5 个 weight plane，相对 W5 减少 20% packed weight storage
和对应 BMMA 工作；FC2 prepacked consumer 实测 1.1744x，其余三个真实 Linear
shape 基本持平。这个数字是 prepacked consumer boundary，不代表完整请求加速。

静态画像位于
[`w4_weight_sparsity.json`](../results/w4_weight_sparsity.json)：全部 block Linear
weight code 的 zero 比例为 32.943%，FC2 为 48.884%，但没有可跳过的 empty
tile/plane、共同 empty K slab 或完整 2:4 matrix。更高的 element zero 比例没有
形成当前 Tensor Core dispatch 可利用的结构。

### 0.4 W4 决策表与 release gate

| 尝试 | 最强正式证据 | 决策 |
|---|---|---|
| W4 max-abs per-channel PTQ | 50K QANN 76.902%，SNN T8 77.112% | 作为默认 W4 checkpoint 保留 |
| native W4A2 | packed storage/BMMA plane 比 W5 少 20%；FC2 prepacked 1.1744x | 保留；其他 shape 按持平估计，不夸大收益 |
| 静态 W4 skip / 2:4 | 有 32.943% zeros，但 0 个可用 empty tile/plane 或完整 2:4 matrix | 淘汰 |
| eager sparsity-only | T8 542.089 ms vs dense 141.752 ms | 淘汰 |
| eager combined | T8 60.650 ms vs bitpack 60.051 ms | 默认禁用 sparsity |
| fixed-horizon graph combined | T8 15.542517 ms vs bitpack 16.434465 ms，约快 5.4% | 条件保留 |
| dense/bitpack semantic audit | transport、P/N、integer AW、epilogue、ST-BIF、QKV、AA 均未发现实现错误 | numerical contract 未统一，`release_eligible=false` |
| repository regression | `207 passed` | 代码级 gate 通过，不替代 release gate |

[`DENSE_BITPACK_SEMANTIC_AUDIT.md`](DENSE_BITPACK_SEMANTIC_AUDIT.md) 和
[`W4 diagnostic.json`](../results/dense_bitpack_semantic_audit/w4-b8-t8/diagnostic.json)
给出了逐边界检查。native integer dot 与 oracle 精确一致；同一输入下 native
ST-BIF 也精确一致。观察到的同 timestep accuracy 差异来自 dense dequantized
FP32 GEMM 与 integer dot 后置 scale/bias 的浮点舍入顺序，在严格 ST-BIF 阈值处
可从 T1 开始分叉，之后才随层和 timestep 传播。因此它不是 bitpack 实现错误，
也不能简单归因于多 timestep 累积误差。dense-FP32 与 integer-deploy 的规范
numerical contract 尚未统一，当前所有 native SNN 路径继续保持
`release_eligible=false`。

## 1. W5A2 历史结论（2026-07-22）

当前最可信的路线不是“把所有低密度激活都转成通用稀疏矩阵”，而是：

1. 全图保持 **A2 `{-1, 0, +1}`**。负 spike 是 ST-BIF 对历史正 spike 的纠偏，
   不能退化成 A1。
2. AW 侧由 ST-BIF producer 直接产出 P/N bit plane，避免每个 Linear 在线重新
   量化和打包。`qkv/proj/fc1` 使用预打包 dense W5A2 consumer；只有 `fc2`
   可以按 execution mode 条件使用 M16xK256 sign-aware consumer。
3. AA 侧默认采用 cumulative 两乘法公式。QKV ST-BIF int8 producer 已与 IMMA
   cumulative 和 fused restore 接通；T8 full request 从当前 cumulative 的
   224.629 ms 降到 138.348 ms，且 T1-T8 logits bit-exact。
4. 保留 T1 已知零项消除；不启用 CSR、全局 active-K、粗粒度 Tile Skip、固定
   channel permutation、静态 W5 tile/plane skip 或单行 zero-row skip。
5. 固定 horizon CUDA Graph 已覆盖最终 native QKV+IMMA 组合。bitpack/combined
   replay 的 T1/T8 分别为 2.146699/16.856506 ms 与
   1.876079/15.810600 ms；capture 的 107-193 ms 单列并排除在 replay wall time 外。

简化的决策表如下。`保留`表示实现或设计应进入下一版组合运行；`条件保留`
表示只有 producer 已经免费提供所需格式/元数据时才启用；`淘汰`表示当前形态
不应进入默认 dispatch。

| 尝试 | 最强已测结果 | 测量边界 | 决策 | 主要证据 |
|---|---:|---|---|---|
| W5A2 fused AW | legacy 12 launch 到 fused 2 launch 约 2x | 单 Linear，含在线 A2 处理 | 保留 | ``microbench_rtx4090.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| 粗粒度 CSR / Tile Skip | T8 sparse 529.859 ms vs dense 135.986 ms | fixed-horizon full request wall time | 淘汰 | ``final frontier``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| FC2 event / P-N word | P/N word 最好，但仍比 native dense 慢 1.8-2.0x | 单 FC2，含在线构码/元数据/epilogue | 淘汰 standalone | `FC2_SPARSE_PROTOTYPES.md`(已归档至 ~/binary_neuron_attic/docs/) |
| FC2 global active-K | T8 0.3711 ms vs native dense 0.0745 ms | 单 FC2 E2E | 淘汰 | 同上 |
| FC2 固定 permutation | held-out T8 0.0899 ms vs dense 0.0742 ms | native FC2 consumer + 在线 occupancy/compaction | 淘汰默认启用 | 同上 |
| FC2 sign-aware M16xK256 | T1-T8 consumer 比例 0.915 到 0.771 | 已打包 consumer-only | 条件保留 | ``analysis.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| 在线 fine metadata | 中位数为 direct dense 的 1.816x，768/768 帧无胜出 | pack + metadata + consumer | 淘汰 standalone | 同上 |
| 静态 W5 zero/plane/2:4 | 0 empty plane tile，0 compliant matrix | checkpoint 离线统计 | 淘汰 | ``w5_weight_sparsity.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| T1 AA 零项消除 | incremental T1 只做 2 个而非 4 个 logical product | 原生 AA 与 full request | 保留 | ``native_aa_vitb_gpu4.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| Python state storage 复用 | 42.064 ms vs 原始 41.999 ms | full-model T1 median | 淘汰，未保留 artifact | 受控探索，代码与测试已回滚 |
| native AA DP4A cumulative | operator 0.0696 ms；full T8 1.190x | operator；FP32 full request | 保留 | ``native_aa_end_to_end_t8.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| native AA IMMA cumulative | integer core 1.57x；组合 full T8 1.624x | AA 单层；同 checkpoint full request | 保留，已组合 | ``native_qkv_imma_end_to_end_t8.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| AW ST-BIF packed producer | dense T1/T8 1.4784x/1.4725x；sparse 1.3631x/1.3759x | 3 images x 5 rounds full request | 保留，已组合 | ``dense A/B``(W5-era artifact,已归档至 ~/binary_neuron_attic) / ``sparse A/B``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| QKV ST-BIF int8 producer | T1-T8 97.31x producer boundary；组合 logits bit-exact | 单 block producer；同 checkpoint full request | 保留，已组合 | ``native_qkv_imma_end_to_end_t8.json``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| fixed-horizon CUDA Graph | combined T1/T8 1.876079/15.810600 ms | 3 images x 5 rounds replay，capture 排除 | 保留 | ``final graph artifact``(W5-era artifact,已归档至 ~/binary_neuron_attic) |
| AW sparsity policy | eager T8 always/profiled 仅 1.0032x/1.0022x；graph combined wall 降约 6.2% | same-process interleaved；fixed graph replay | eager 发布建议 `never`（实验默认 `always`），graph combined | ``interleaved policy``(W5-era artifact,已归档至 ~/binary_neuron_attic) |

## 2. 证据边界

本文严格区分三种数字：

- **core/consumer-only**：输入已经是 int8 code 或 bit plane，通常不含 producer、
  在线 pack、状态 reset 或输出恢复。
- **operator full boundary**：包含该算子的真实输入转换、状态更新和输出恢复，
  但不是完整 ViT 请求。
- **fixed-horizon full request**：从已驻留 GPU 的输入开始，包含状态 reset、T 个
  timestep、累计 logits 和 readout；静态 checkpoint packing 和图 capture 排除。

准确率证据也分层：

- 只有 ``w5-block-pc-t8-imagenet-full-7gpu/aggregate``(W5-era artifact,已归档至 ~/binary_neuron_attic)
  是 50,000 张完整 ImageNet validation 结果。
- deploy frontier 的 N=1000 准确率与 3 images x 5 rounds latency 来自独立 cohort，
  不能把后者写成 N=1000 latency。
- 2、3、4、10 或 16 张图的实验只用于数值语义、预测一致性或性能诊断，不能
  外推为 ImageNet accuracy。
- W5 快照当时的 repository pytest 回归为 `153 passed`；加入 W4 后当前回归为
  `207 passed`。代码级回归门通过不替代 native-vs-dense release semantic gate。

## 3. 冻结的 QANN/W5/SNN 基线

源 checkpoint 是 `/data/QANN-dyht-6level-78.66.pth`，SHA256 为
`792e45df...164`。图为 ViT-B/16、12 blocks、DyHT、softmax-free
`(Q K^T) / N`。48 个 block Linear 使用 W5 per-output-channel PTQ；patch 和
classifier head 保留 FP32。可复用的 88 MiB compact checkpoint 在
``w5-block-pc-quantized-checkpoint``(W5-era artifact,已归档至 ~/binary_neuron_attic)，
其 SHA256 为 `d05d4480...a5e`。

完整 50K accuracy 如下；在 W5 快照中，这是唯一可作为准确率主结论的数据。

| 路径 | Top-1 | Top-5 |
|---|---:|---:|
| FP-weight QANN | 78.664 | 94.044 |
| W5 block/per-channel QANN | 78.344 | 93.794 |
| SNN T1 | 43.268 | 67.894 |
| SNN T2 | 64.272 | 86.688 |
| SNN T3 | 74.244 | 92.026 |
| SNN T4 | 77.524 | 93.620 |
| SNN T5 | 78.452 | 93.994 |
| SNN T6 | 78.614 | 94.016 |
| SNN T7 | 78.574 | 93.972 |
| SNN T8 | 78.578 | 93.998 |

PyTorch correctness reference的 batch-1 CUDA-event median 是 QANN 9.998 ms、
SNN T1 34.241 ms、SNN T8 cumulative 235.385 ms。该结果包含 dense PyTorch
Linear/attention 和 Python ST-BIF fallback，**不是** BGEMM 加速结果。完整协议见
[`QANN_TO_SNN_EVAL.md`](QANN_TO_SNN_EVAL.md)。

## 4. A2 是不可修改的语义合同

每个 timestep 的输入是累计量化 code 的差分：

```text
s_t = q_t - q_(t-1),  s_t in {-1, 0, +1}
```

即使某个累计量化器是 asymmetric `[0, 2]`，其历史 code 也可能下降，因此差分
仍可为 `-1`。负 spike 不是噪声，而是 ST-BIF 对更早正 spike 的撤销/纠偏。

- Q/K/V、proj、fc1 和 fc2 一律按 A2 P/N plane 处理。
- FC2 是 ReLU/量化器后的标准 `3072 -> 768` Linear，不是 element-wise gate。
- QKV producer 的真实验证覆盖 12 blocks x 3 routes x T1-T8，共
  43,573,248 个 code，包含 6,143,021 个负 spike，0 mismatch。
- 回归测试在
  [`test_snn_conversion.py`](../tests/test_snn_conversion.py) 和
  [`test_native_qkv_stbif.py`](../tests/test_native_qkv_stbif.py)。

因此 A1 只能用于人工单极输入 microbench，不能成为该模型的 deploy dispatch。

## 5. 真实稀疏度画像

``w5a2-stratified10-t8``(W5-era artifact,已归档至 ~/binary_neuron_attic)
记录了 10 张分层真实图片、B=1、全部 12 blocks 和 T1-T8。下表的 empty 比例是
P/N union；`1x32 empty`近似 P/N word/event 可见的细粒度机会。

| AW | T | element density | zero row | M128xK512 empty | M16xK256 empty | 1x32 empty |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 1 | 54.15% | 0.00% | 0.00% | 0.00% | 0.00% |
| qkv | 4 | 28.59% | 8.48% | 8.33% | 8.33% | 14.86% |
| qkv | 8 | 17.99% | 40.14% | 33.33% | 34.62% | 40.50% |
| proj | 1 | 13.77% | 3.00% | 0.00% | 3.23% | 58.94% |
| proj | 4 | 23.88% | 8.32% | 7.71% | 8.55% | 27.39% |
| proj | 8 | 13.87% | 31.87% | 26.04% | 29.57% | 49.59% |
| fc1 | 1 | 54.43% | 0.00% | 0.00% | 0.00% | 0.00% |
| fc1 | 4 | 29.60% | 7.55% | 0.42% | 5.47% | 10.30% |
| fc1 | 8 | 18.73% | 31.87% | 25.21% | 26.73% | 34.36% |
| fc2 | 1 | 2.24% | 0.00% | 0.00% | 0.21% | 57.63% |
| fc2 | 4 | 1.23% | 7.55% | 0.14% | 5.15% | 69.86% |
| fc2 | 8 | 0.56% | 32.01% | 25.28% | 28.62% | 85.04% |

AA delta 也呈现“早期 coarse tile 很满、后期才结构化”的模式：

| AA operand | T1 density / M16 empty | T4 density / M16 empty | T8 density / M16 empty |
|---|---:|---:|---:|
| q delta | 46.82% / 0.00% | 23.87% / 8.50% | 17.04% / 35.34% |
| k delta | 42.59% / 0.00% | 22.96% / 8.52% | 16.43% / 35.30% |
| v delta | 37.27% / 0.00% | 25.56% / 8.43% | 17.52% / 34.99% |
| attention delta | 5.91% / 32.50% | 6.41% / 29.43% | 4.18% / 50.88% |

结论不是“没有稀疏性”，而是 element/word 级机会远高于当前 Tensor Core coarse
tile 机会。任何在线扫描、压缩和 launch 开销都必须由 producer 消除，否则低
density 不会自动转化成低 wall time。

## 6. 已淘汰的稀疏方案

### 6.1 通用 CSR 与粗粒度 Tile Skip

最终 deploy frontier 使用真实 CSR Linear/QK/AV，并把动态稀疏构造计入 wall
time。独立 timing cohort 为 3 images x 5 rounds；下表中的 accuracy 来自另一个
N=1000 分层 cohort，二者不能混为一组样本。

| 变体 | T1 Top-1 / wall ms | T8 Top-1 / wall ms |
|---|---:|---:|
| QANN 点 | 77.1 / 10.097 | - |
| dense SNN | 43.7 / 20.859 | 77.5 / 135.986 |
| sparse CSR | 43.2 / 91.014 | 77.7 / 529.859 |
| native bitpack | 43.4 / 9.353 | 78.2 / 59.438 |
| sparse + bitpack | 43.4 / 9.312 | 78.2 / 60.276 |

机器可读数据和两张主图分别是 ``frontier.csv``(W5-era artifact,已归档至 ~/binary_neuron_attic)、
``deploy_frontier.png``(W5-era artifact,已归档至 ~/binary_neuron_attic)
和 ``deploy_frontier_three.png``(W5-era artifact,已归档至 ~/binary_neuron_attic)。
所有 native backend evidence gate 均通过；但 sparse、bitpack 和 combined 的
native-vs-dense semantic gate 仍失败，因此这些实验路径均为
`release_eligible=false`。这不改变性能排序，但阻止把它们标成发布可用。

第一张真实 probe 的 AW coarse tile 是 `288/288` active，因此当前
M128xK512 skip 没有省下一次 BMMA。AA operator microbench 同样显示 CSR 路径
`1.9449 ms`，比原 dense FP32 `0.4311 ms` 慢 4.51x；至少 materialize
28,969,568 bytes 的 CSR index/value，并执行四次 conversion。

**决策：** 默认禁用 CSR 和 coarse Tile Skip。只有未来 producer 能免费输出更
细粒度结构，且 consumer microbench 与 full request 都越过 dense，才重新打开。

### 6.2 FC2 event、P/N word、global active-K

FC2 独立实验使用 8 张 calibration 图和 4 张 disjoint held-out 图，覆盖 12 layers
x T1-T8。所有整数 core 都与 dense `torch._int_mm` 精确一致。

| T | density | native W5A2 dense | dense s8 | event E2E | P/N word E2E | active-K E2E |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.009% | 0.0808 ms | 0.1704 ms | 0.1758 ms | 0.1648 ms | 0.4248 ms |
| 8 | 0.564% | 0.0745 ms | 0.1533 ms | 0.1410 ms | 0.1328 ms | 0.3711 ms |

event core 自身 T1/T8 只需 0.0262/0.0198 ms，但 event builder 约 0.036 ms，
float-to-code 再需 0.050-0.055 ms。P/N word 是最好的 standalone 原型，但仍比
native dense 慢 1.8-2.0x。global active-K 从 41.6% 降到 17.9%，其 mask、
`nonzero`、gather 和 padding 却需约 0.19-0.21 ms。

**决策：** 淘汰 standalone event/word/active-K。P/N word ABI 作为 producer
直接输出格式保留；event 只有在 producer-owned compact buffer 下才值得重试。

### 6.3 固定 channel permutation

calibration 上 M128xK512 empty 从 7.91% 提升到 31.39%，但 held-out 只从
7.55% 提升到 16.73%。四张 held-out 图上，permuted native sparse 在 T1-T8
全部更慢；T1 为 0.0998 vs 0.0809 ms，T8 为 0.0899 vs 0.0742 ms。

**决策：** permutation 数学上保持函数不变，但不默认启用。若未来重试，必须
使用更大 calibration cohort、固定 producer layout 和更细粒度 persistent kernel。

### 6.4 静态 W5 稀疏

48 个 W5 block Linear 共 84,934,656 个 weight code，zero value 比例 19.59%。
但是 N8xK256 合同下：

- zero output row = 0；全输出共同 zero K slab = 0；
- 207,360 个 plane tile 中 empty = 0、full = 0；
- 相同或互补 plane pair = 0；
- 只有 19.61% 的连续 4-code group 至多 2 个非零，但 2:4 compliant output row
  和 matrix 都是 0。

**决策：** 不做静态 zero tile、plane skip 或 2:4 dispatch。W5 的 19.59%
element zeros 不具备当前硬件要求的结构。

## 7. FC2 fine/sign-aware：唯一保留的稀疏 consumer

fine sparse artifact 使用 2 张 held-out 真实图、48 layers、T1-T8，共 768 帧，
每个 method/frame 25 个 timing sample。integer output 和 bias/zero-row 语义均精确。

全 AW 汇总时，coarse/fine/sign-aware consumer 相对 packed dense 的中位比例为
1.0079/1.0019/0.9991，整体只到 break-even；原因是 K=768 的 qkv/proj/fc1 在
M16 dispatch 下损失了 dense kernel 的 weight reuse。FC2 则稳定获益：

| FC2 T | density | empty M16 | sign-aware BMMA fraction | consumer / packed dense |
|---:|---:|---:|---:|---:|
| 1 | 2.284% | 约 0% | 49.93% | 0.915x |
| 4 | 1.176% | 2.56% | 92.55% | 0.775x |
| 8 | 0.495% | 28.21% | 66.67% | 0.771x |

T1 的 24/24 FC2 帧负 plane 都为空；P/N 独立 predicate 因而把本应执行的 plane
工作减半。T8 zero row 已达 32.78%，但 Tensor Core MMA 的最小 M 是 16：只有
整个 M16 group 为空才能删掉 MMA。active M16 内单独 zero row 的 store skip
不减少 meaningful compute，还会破坏非零 bias 语义。

在线构造仍然是硬约束。全 768 帧 sign-aware online 的中位数是 direct dense 的
1.816x，0/768 胜出；FC2 也是 0/192 胜出。其 inferred pack+metadata 开销约
0.0351 ms，而 sign-aware consumer 自身约 0.0197 ms。

**决策：** 只在 FC2 且 ST-BIF producer 已直接给出 P/N、positive/negative fine
flag 和 valid-row metadata 时启用 sign-aware M16xK256。不要增加单行元数据，
也不要为 qkv/proj/fc1 打开 fine sparse。

## 8. AW 计算与 producer 融合

### 8.1 Fused W5A2 consumer

[`native_w5a2_fused`](../torch_extension/native_bgemm.py) 将旧的 12 launch
路径压缩为 fused 2 launch；预打包 consumer 是 1 launch。所有比较误差为 0。

| Linear | legacy E2E | fused E2E | prepacked dense consumer | standalone pack |
|---|---:|---:|---:|---:|
| qkv | 0.08705 ms | 0.04242 ms | 0.02259 ms | 0.03958 ms |
| proj | 0.08721 ms | 0.04269 ms | 0.02276 ms | 0.04001 ms |
| fc1 | 0.08720 ms | 0.04253 ms | 0.02282 ms | 0.03980 ms |
| fc2 | 0.05584 ms | 0.02772 ms | 0.02417 ms | 0.02490 ms |

`pack_a2 + one consumer` 需要 3 launch，四个 shape 都不如 direct fused E2E；
所谓“复用”只有在一个 producer 输出被多个 consumer 共享，或 producer 直接写
目标 ABI 时才成立。不能把 prepacked consumer-only 数字当作在线输入 E2E。

### 8.2 全 AW ST-BIF packed producer

producer 在一个 launch 中完成 ST-BIF state update，并直接输出完整 A2 P/N。
qkv/proj/fc1 不生成 coarse/fine metadata；FC2 只生成 sign-aware 所需 fine
metadata；dense spike tensor write 被消除。timed state/workspace allocation 为 0。

早期单 block micro artifact 的 case 名仍是 `fused_stbif_pack_2launch`：平均
qkv/proj/fc1/fc2 producer 为 34.29/34.73/33.85/33.08 us，而 Python ST-BIF
为 219.58/212.64/208.94/210.89 us。FC2 的 producer+dense/sign-aware consumer
为 89.32/79.01 us。该命名属于早期独立 micro；保留的 full-model A/B 合同已经是
**每 producer、每 timestep 一个 launch**。

刷新后的 full-model A/B 使用 3 张真实图、5 rounds、每个 mode/horizon 15
samples，native AA disabled。dense bitpack 路径为：

| Horizon | disabled wall mean | enabled wall mean | speedup |
|---|---:|---:|---:|
| T1 | 39.694 ms | 26.849 ms | 1.4784x |
| T8 | 270.207 ms | 183.506 ms | 1.4725x |

sparse + bitpack 路径为：

| Horizon | disabled wall mean | enabled wall mean | speedup |
|---|---:|---:|---:|
| T1 | 47.635 ms | 34.945 ms | 1.3631x |
| T8 | 389.575 ms | 283.144 ms | 1.3759x |

enabled/disabled 在 3 张图、T1/T8 的 logits 全部 bitwise exact；2/3 Top-1 只是
语义 cohort，不是 accuracy 结论。证据位于
``w5a2-real-block0-t1-t4-t8``(W5-era artifact,已归档至 ~/binary_neuron_attic)
、``dense A/B``(W5-era artifact,已归档至 ~/binary_neuron_attic)
和 ``sparse A/B``(W5-era artifact,已归档至 ~/binary_neuron_attic)。

**决策：** producer 融合是 AW 当前最强的实测优化，已成为组合 runtime 的
基础；不再把 standalone pack kernel 作为主优化方向。

## 9. AA 优化

### 9.1 T1 已知零项

incremental AA 的 T1 有 `Q_previous=K_previous=A_previous=V_previous=0`。因此
`Q_previous @ k_t.T` 与 `a_t @ V_previous` 两项恒为零，QK/AV 各只需一个 logical
product。steady timestep 才需要 2 QK + 2 AV。测试在
[`test_native_aa.py`](../tests/test_native_aa.py)，runtime counter 在每 block 的
T1 记录 2 个 skipped term。

这是一项精确、低风险的消除，保留。当前没有独立、只改变这两个 term 的正式
大 cohort speedup；不要把 incremental 与 cumulative 的整条路径差值都归因于它。

### 9.2 原生 DP4A cumulative / incremental

ViT-B 单 block 真实 shape 下：

| 路径 | CUDA median | 相对旧 dense FP32 incremental |
|---|---:|---:|
| old dense FP32 incremental | 0.43110 ms | 1.00x |
| old block-diagonal CSR | 1.94488 ms | 0.222x |
| native cumulative T1 / steady | 0.06963 / 0.06957 ms | 6.19x / 6.20x |
| native incremental T1 / steady | 0.07885 / 0.16174 ms | 5.47x / 2.67x |

full request validation 覆盖 12 blocks、16 张 accuracy 语义图和独立的 3 张图 x
3 rounds latency。T1-T8 cumulative logits 三条路径全部 bit-exact；16 张图的
T8 Top-1 都是 15/16，这不是 ImageNet accuracy。

| Attention path | T1 wall | T8 wall | T8 speedup vs dense |
|---|---:|---:|---:|
| dense | 41.371 ms | 262.887 ms | 1.000x |
| native cumulative | 35.891 ms | 220.845 ms | 1.190x |
| native incremental | 32.909 ms | 220.665 ms | 1.191x |

T8 cumulative/incremental 在 12 blocks 上分别执行 96/180 logical products。
两者 T8 wall 接近并不意味着工作量相同；AW/Python 等非 AA 成本仍占主导。

**决策：** cumulative 是默认候选，因为所有 timestep 固定为 1 QK + 1 AV；
incremental 保留作 T1/正确性对照，不作为 steady 默认。

### 9.3 IMMA cumulative

独立 IMMA path 使用 `N=208` padding 和 signed-int8 WMMA。SASS 中有 20 个静态
`IMMA.16816.S8.S8` site，所有 t1/steady attention frame、AV code 和 FP32 恢复
输出均与 int64 oracle bit-exact。

| Boundary | DP4A | IMMA | IMMA speedup |
|---|---:|---:|---:|
| integer QK + neuron + AV, T1 | 0.07155 ms | 0.04597 ms | 1.557x |
| integer QK + neuron + AV, steady | 0.07168 ms | 0.04557 ms | 1.573x |
| FP32 A2 input 到 FP32 restored output, T1 | 0.22509 ms | 0.20488 ms | 1.099x |
| FP32 A2 input 到 FP32 restored output, steady | 0.22528 ms | 0.20445 ms | 1.102x |

frame cast 和 scale restore 占 IMMA 完整边界约 77.5%。persistent state 从
3,387,612 增至 3,714,048 bytes（+9.64%）。

**决策：** 保留 IMMA 核。独立边界数字仍用于解释收益来源；full-request 结论
以 9.5 节已经接通 QKV producer 和 fused restore 的组合 A/B 为准。

### 9.4 QKV ST-BIF int8 producer

一个 CUDA kernel 直接把 contiguous QKV Linear FP32 output 映射成 Q/K/V，并
更新三套 voltage/tracer state，输出三个 contiguous int8 `[BH,N,D]` view。真实
验证覆盖 12 blocks、Q/K/V、T1-T8，43,573,248 codes、6,143,021 negative
spikes，0 mismatch。

| Horizon | Python quantizer + AA input conversion | fused producer | speedup |
|---|---:|---:|---:|
| reset + T1 | 1.54568 ms | 0.03376 ms | 45.78x |
| reset + T1-T8 | 11.07195 ms | 0.11378 ms | 97.31x |

这是单 block producer boundary；T8 相当于 0.01422 ms/layer/timestep（含摊销
reset）。profiler event 从 93/639 降到 2/9，timed allocation 为 0。

**决策：** 该 producer 已连接 cumulative IMMA；组合结果见下一节。

### 9.5 QKV producer + DP4A/IMMA 组合端到端

最终组合 artifact 是
``native_qkv_imma_end_to_end_t8.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)，
SHA256 为
`6a2e6de5baa0d031e34a1ebda0b0b3c34d293ce3b680bcd3a90b923d7d5252ec`。它在
RTX 4090 上使用同一 checkpoint；16 张图用于语义/预测检查，独立 3 张图 x 3
rounds 用于 latency，16 张图的准确率不能外推到 ImageNet。

| 路径 | T1 wall | T8 wall | T1/T8 speedup vs current cumulative |
|---|---:|---:|---:|
| current cumulative | 35.261 ms | 224.629 ms | 1.000x / 1.000x |
| QKV producer + DP4A | 21.714 ms | 161.223 ms | 1.624x / 1.393x |
| QKV producer + IMMA | 24.465 ms | 138.348 ms | 1.441x / 1.624x |

两条组合路径的 T1-T8 logits 都与 current cumulative bit-exact；全部 evidence gate
通过，timed native allocation/cache miss 为 0，QKV cast 为 0，IMMA 路径使用
fused restore。DP4A 在 T1 更快，IMMA 在 T8 更快，说明 horizon-aware dispatch
有实际依据，而不是只看单核峰值。

## 10. State reuse 两次不同实验

### 10.1 原 Python state storage 复用：负结果

主线程做过受控 full-model T1 A/B，只复用原 Python 实现的 state storage：原始
median 41.999 ms，复用后 42.064 ms，约慢 0.15%，无收益。由于该探索明确失败，
实现和测试均已完全回滚，**没有 retained artifact**。该数字只用于防止重复尝试，
不应进入性能主图。

### 10.2 CUDA Graph retained-state adapter：不同且为正结果

Graph adapter 不只是复用 storage；它重写了 inference-only state machine，用
captured `fill_/zero_` reset 和预创建 device scalar 避免 capture-unsafe allocation。
因此 retained-state eager 可比 canonical eager 快 1.33-1.52x。它和上一项不是
同一个实验，不能用上一项的负结果否定 Graph adapter。

## 11. CUDA Graph：W5A2 native QKV+IMMA 组合

最终 artifact 是
``final-native-qkv-imma-t1-t8-gpu5.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)，
SHA256 为
`6d9185cc161d7bfa99ba417bf7a5711a0d3174f1a9ded93969ed3559dc72358b`。
artifact 的 source snapshot 覆盖 73 个源文件，最终复核 73/73 与当前 source
hash 匹配。
它覆盖 3 张真实图 x 5 rounds；D2D staging、captured reset、固定 T、累计 logits
和 readout 均计入 replay，107-193 ms 的一次性 capture 单列排除。

| Backend | T1 graph replay | T8 graph replay |
|---|---:|---:|
| bitpack | 2.146699 ms | 16.856506 ms |
| sparse + bitpack | 1.876079 ms | 15.810600 ms |

每个 backend 都执行 A/B/A/C/B 同 backend 对照，T1/T8 logits bit-exact；poison
input 测试通过，timed native allocation/cache miss 为 0。3 张图只验证语义和
replay latency，不能作为 accuracy 结论。eager 主 frontier 中 combined T8 比
bitpack 慢约 1.4%，而固定 graph 中 combined wall time 降约 6.2%，说明该稀疏路径目前
只在 launch-free、固定 horizon 条件下显示出条件价值。

正式 same-process interleaved policy 位于
``final-imma-stbif-qkv-aw-policy-interleaved-3img-5round``(W5-era artifact,已归档至 ~/binary_neuron_attic)：
T8 `always/never/profiled_t7_t8` 分别为 71.771/71.999/71.842 ms，即相对
`never` 仅 1.0032x/1.0000x/1.0022x。等价 dispatch 的 T1-T6 drift control
最大 0.7668%、平均 0.4633%，所以该 eager 收益低于噪声，发布策略应为 `never`。
这里的 `never` 是发布/调用方应显式选择的推荐策略；当前实验 runtime/CLI 仍默认
`always`，目的是让 `snn_sparse_bitpack` 对照组确实覆盖 sparsity 路径。
三种 policy 的 QA/backend evidence gate 全部通过；在 3 张图、T1-T8 的 logits
均 bitwise exact，见
``policy_logit_exactness.csv``(W5-era artifact,已归档至 ~/binary_neuron_attic)。

## 12. 早期 kernel groundwork 与明确死路

这些实验建立了当前设计，但多数是 synthetic shape 或早期原型，不能与真实
ViT full request 数字直接比较。

- [`src/bmma.cuh`](../src/bmma.cuh) / [`src/main.cu`](../src/main.cu)：Ada b1 MMA
  发射率测得 5271 TOPS，约为 s8 的 8x；fused binary synthetic kernel 达到
  17.0x HGEMM、5.2x INT8。独立 pack pass 约为 fused BGEMM 成本的 70%，s32
  输出又受 C write 限制，因此“producer 融合 + fused epilogue”是结构性要求。
- synthetic random element sparsity 在 Tensor Core tile 粒度近乎平坦，colblock
  结构稀疏才有效；cuSPARSE 需要约 98-99% random sparsity 才追上 dense HGEMM。
  真实 profile 与 deploy frontier 已重复验证这一结论。
- [`src/snn_persist.cu`](../src/snn_persist.cu)：4096^3、T=3 synthetic 的
  persistent-V ternary window 为 0.240 ms，相对 GEMM+neuron 为 3.7x，但相对
  stateless GEMM x T 只有 1.07x。保留为未来 full fusion 架构思路，当前未进入
  real-checkpoint runtime。
- [`src/stbif_aw.cu`](../src/stbif_aw.cu)：W4 ST-BIF、compact state、plane
  laddering 证明负 spike 可吸收早期低 plane 过冲并最终精确；它是算法原型，
  当前真实 W5 dispatch 以 PyTorch extension 和 producer A/B 为准。
- [`src/aa_step.cu`](../src/aa_step.cu) / [`src/aa_snf.cu`](../src/aa_snf.cu)：
  早期 fused AA/state-elimination 原型数值精确，但 DP4A tensor pipe 利用率为 0；
  已被可调用的 native AA 和 IMMA extension supersede。
- base-3 packing、popc 内基数分离、三操作数 masked-XOR、非结构化 `delta A`
  时间差分均为早期 exploratory dead ends；没有 retained machine-readable artifact，
  不应重复投入，除非硬件/数据合同发生变化。

## 13. W5A2 历史推荐 dispatch

### 13.1 当前已验证组合

```text
All ST-BIF frames: A2 positive/negative planes

AW qkv/proj/fc1:
  fused ST-BIF packed producer
  -> prepacked dense W5A2 one-launch consumer

AW fc2:
  fused ST-BIF producer with sign-separated M16xK256 metadata
  -> eager release recommendation: packed dense W5A2 consumer (`never` policy)
  -> experimental default: sign-aware W5A2 consumer (`always`, to exercise sparsity)
  -> fixed graph: sign-aware W5A2 consumer when the captured policy selects it

AA:
  fused QKV ST-BIF int8 producer
  -> cumulative DP4A for short horizon or IMMA for longer horizon
  -> fused FP32 scale restore

T1:
  preserve conceptual zero-term elimination and exact reset contract

Serving:
  pre-capture separate fixed horizons; select graph outside replay
```

### 13.2 明确禁用

- A1-only activation；
- PyTorch CSR Linear/QK/AV；
- M128xK512 coarse AW Tile Skip；
- global active-K gather；
- standalone event/P-N metadata builder；
- default hidden-channel permutation；
- qkv/proj/fc1 fine sparse；
- per-row zero skip；
- static W5 zero/plane/2:4 skip；
- standalone `pack_a2 + one consumer`。

### 13.3 下一阶段发布工作

1. 冻结 native-vs-dense 的发布语义合同，定位当前 experimental backend semantic
   gate 失败的根因；在此之前保持 `release_eligible=false`。
2. 保留完整 50K PyTorch reference；语义 gate 通过后，按发布需要选择是否执行
   一次完整 50K native accuracy，而不是用 3/16 张小 cohort 代替。
3. 提供稳定 C ABI，显式承载 W5A2 packed weight、A2 producer state、workspace、
   stream 与 fixed-horizon graph 生命周期。
4. 建立 graph horizon cache：按设备、shape、backend、T 和 workspace 合同复用
   capture，并记录失效与重建原因。

## 14. W5A2 历史判断

非训练优化已经跨过“独立 kernel 可行性”阶段：QKV producer + IMMA 在 full
request T8 达到 1.624x，AW producer 在 dense 与 sparse A/B 都有稳定收益，最终
fixed-horizon combined graph 达到 T1/T8 1.876079/15.810600 ms。稀疏性的最佳落点仍
不是通用 CSR 或全层 coarse skip，而是 **producer-owned metadata + FC2-only
sign-aware consumer**；eager 与 graph 的相反排序也说明 dispatch 必须服从真实
执行边界：eager 发布建议显式选择 `never`（实验默认仍为 `always`），固定 graph
保留 combined。当前阻塞发布的不是组合性能，而是 native-vs-dense 语义合同尚未
通过。
