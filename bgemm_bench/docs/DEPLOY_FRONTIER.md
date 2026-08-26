# W4A2 QANN/SNN Deploy Frontier（含 W5A2 历史结果）

更新日期：2026-07-23  
硬件：NVIDIA GeForce RTX 4090 (`sm_89`)  
范围：只包含 inference/PTQ/runtime 优化，不包含训练或 QAT。

## Canonical Best

固定入口是
`results/deploy_frontier/newest/best`(由 `scripts/publish_best_deploy_frontier.py` 按需生成;当前正式最佳 = [`w4-maxabs-native-imma-stbif-qkv-n1000-final`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/))。
它不是手工软链接：`scripts/publish_best_deploy_frontier.py` 会从同
checkpoint、cohort、硬件和 protocol 的完整正式 run 中选择当前最佳，原子复制
artifact，并在 `BEST.json` 记录 source、排序向量、发布层级及每个文件的
SHA256。`--check` 会重新读取原始 accuracy/latency CSV，检测篡改、source
staleness 和新出现的更优候选。

“最佳”的固定排序以最终 combined 路径为主：先按
`snn_sparse_bitpack` 的 `(T4,T3,T2,T1)` wall time 做字典序最小化，再以
`snn_bitpack` 的同一向量作为次级排序，完全相同时才选择较新的正式 run。
因此 `newest/best` 不会因为单独 bitpack 变快、但 combined 路径回退而被提升。

Canonical run 必须是 A2、strict G=1：每 timestep 只读取当前输入、恰好推进
一次可观察状态，`temporal_merge=false`，不允许 future-step input。Accuracy
至少 N=1000；latency 至少 3 images x 5 rounds，且 backend evidence 必须全量
通过。`validated_experimental` 不等同于 release eligible，README/BEST 会显式
列出未通过的 dense-reference semantic keys 及其独立诊断。

## 2026-07-23 W4A2 当前结果

当前主 deploy 合同已经扩展为 **W4A2**：48 个 transformer block Linear 使用
W4 signed per-output-channel PTQ，权重 code 范围为 `[-8, 7]`；每 timestep
激活继续严格使用 A2 `{-1, 0, +1}`，没有退化为 A1。下面的 W4 结果是当前
决策依据；后续 W5 章节原样保留为 2026-07-22 的历史基线和优化证据。

### W4 PTQ 与完整 50K accuracy

- compact checkpoint：
  [`w4-block-pc-quantized-checkpoint`](../results/snn_eval/w4-block-pc-quantized-checkpoint/)
- 完整 ImageNet validation 聚合结果：
  [`w4-block-pc-t8-imagenet-full-7gpu/aggregate`](../results/snn_eval/w4-block-pc-t8-imagenet-full-7gpu/aggregate/)
- T1-T8 机器可读准确率：
  [`accuracy_per_timestep.csv`](../results/snn_eval/w4-block-pc-t8-imagenet-full-7gpu/aggregate/accuracy_per_timestep.csv)

| W4 reference path | Top-1 | Top-5 |
|---|---:|---:|
| QANN | 76.902% | 93.150% |
| SNN T1 | 36.262% | 60.824% |
| SNN T8 | 77.112% | 93.324% |

完整 T2-T7 数据见上述 CSV。该 50K 结果是 PyTorch correctness reference；native
deploy 的正式准确率/延迟 frontier 使用 N=1000 accuracy cohort 和独立的
3 images x 5 rounds latency cohort。

### W4 正式 N=1000 eager frontier

产物位于
[`w4-maxabs-native-imma-stbif-qkv-n1000-final`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/)：

- [`frontier.csv`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/frontier.csv)
- [`deploy_frontier.png`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/deploy_frontier.png)
- [`deploy_frontier_all.png`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/deploy_frontier_all.png)
- [`deploy_frontier_three.png`](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/deploy_frontier_three.png)

| Variant | T1 Top-1 | T1 avg wall | T8 Top-1 | T8 avg wall |
|---|---:|---:|---:|---:|
| QANN dense W4 | 76.8% | 10.264 ms | - | - |
| SNN dense | 35.8% | 21.520 ms | 77.4% | 141.752 ms |
| SNN + sparsity | 36.0% | 92.017 ms | 77.1% | 542.089 ms |
| SNN + bit pack | 36.2% | 9.328 ms | 77.6% | 60.051 ms |
| SNN + sparsity + bit pack | 36.2% | 9.396 ms | 77.6% | 60.650 ms |

### W4 fixed-horizon CUDA Graph

正式 artifact 是
[`w4-maxabs-native-qkv-imma-t1-t8-final-gpu1.json`](../results/cuda_graph_inference/w4-maxabs-native-qkv-imma-t1-t8-final-gpu1.json)。

| Backend | T1 graph replay | T8 graph replay |
|---|---:|---:|
| bitpack | 2.024768 ms | 16.434465 ms |
| sparsity + bitpack | 1.799214 ms | 15.542517 ms |

eager 中 combined 的 T8 为 60.650 ms，比 bitpack 的 60.051 ms 慢约 1.0%；
固定 graph 中 combined 则比 bitpack 快约 **5.4%**。因此当前 sparsity 仍不是
通用 eager 优化，只在固定 shape/horizon、producer-owned metadata 且 launch
开销被 graph 消除的边界下保留。

### W4 决策表

| 项目 | 2026-07-23 证据 | 决策 |
|---|---|---|
| W4 per-channel PTQ | 完整 50K QANN 76.902%，SNN T8 77.112% | 保留 max-abs W4 checkpoint 作为默认 PTQ |
| native W4A2 | 相对 W5 减少 20% packed weight plane/storage 和 BMMA 工作；FC2 prepacked A/B 为 1.1744x，其余 shape 基本持平 | 保留 W4 native backend；不把 consumer-only 数字外推为 full request |
| 静态 W4 sparsity | weight code zero 为 32.943%，FC2 为 48.884%，但没有 empty tile/plane、empty slab 或完整 2:4 matrix | 不增加静态 tile/plane skip 或 2:4 dispatch |
| eager sparsity | sparse T8 542.089 ms；combined 60.650 ms 仍慢于 bitpack 60.051 ms | eager 默认禁用 sparsity |
| graph sparsity | combined T8 15.542517 ms，比 bitpack 16.434465 ms 快约 5.4% | fixed-horizon graph 条件保留 combined |
| dense/bitpack accuracy audit | transport、P/N plane、native integer AW、scale/bias、ST-BIF、QKV 和 AA 检查均未发现实现错误；差异来自 dense FP32 GEMM 与 integer-dot/late-scale 的舍入顺序，并在严格阈值处分叉后传播 | numerical contract 尚未统一，所有 native SNN 仍为 `release_eligible=false` |
| repository regression | `207 passed` | 代码级 gate 通过；不替代 numerical release gate |

语义审计详见
[`DENSE_BITPACK_SEMANTIC_AUDIT.md`](DENSE_BITPACK_SEMANTIC_AUDIT.md) 和
[`W4 diagnostic.json`](../results/dense_bitpack_semantic_audit/w4-b8-t8/diagnostic.json)。
同 timestep 精度不同不是 bitpack 编码或 native integer 算子错误，也不只是多
timestep 累积误差：第一处分叉可在 T1 的 ST-BIF 阈值边界出现，之后才随网络和
timestep 传播。发布前仍需明确 dense-FP32 reference 与 integer deploy 中哪一个是
规范 numerical contract；在此之前保持 `release_eligible=false`。

## 1. W5A2 历史状态（2026-07-22）

真实 checkpoint 的 deploy 合同固定为 **W5A2**：48 个 transformer block
Linear 使用 W5 per-output-channel PTQ，每 timestep spike 使用 A2
`{-1, 0, +1}`。历史 CLI 名 `native_w5a1` 仅是 `native_w5a2` 的兼容别名，
不代表 A1 路径；新增脚本、图表和报告统一使用 `native_w5a2`。

FC2 是标准 `3072 -> 768` Linear，不是 element-wise gate。它和
QKV/proj/fc1 一样必须保持 A2 正负 spike；区别仅在于 FC2 可以条件使用
producer-owned sign-aware M16xK256 metadata。

当前已经完成：

- QANN W5 baseline；
- dense SNN deploy baseline；
- sparsity-only SNN；
- bitpack-only SNN；
- sparsity + bitpack SNN；
- native QKV ST-BIF producer + DP4A/IMMA AA；
- AW ST-BIF packed producer；
- fixed-horizon CUDA Graph 组合回放。

在该 W5 快照中，各 native component 已完成集成，发布资格仍待关闭。所有 native backend evidence gate 都通过，
但实验路径的 native-vs-dense semantic gate 失败，因此保持
`release_eligible=false`。当时 repository pytest 回归为 `153 passed`；加入 W4
实现和审计后的当前回归为 `207 passed`。

## 2. W5A2 历史 Frontier

最终合并结果位于
``results/deploy_frontier/final-optimized-merged-n1000``(W5-era artifact,已归档至 ~/binary_neuron_attic)。
核心产物：

- ``frontier.csv``(W5-era artifact,已归档至 ~/binary_neuron_attic)
- ``deploy_frontier.png``(W5-era artifact,已归档至 ~/binary_neuron_attic)
- ``deploy_frontier_three.png``(W5-era artifact,已归档至 ~/binary_neuron_attic)
- ``summary.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)

下面只列 QANN 点和 SNN 曲线的 T1/T8 端点；T2-T7 完整数据见 CSV。

| Variant | T1 Top-1 | T1 avg wall | T8 Top-1 | T8 avg wall |
|---|---:|---:|---:|---:|
| QANN dense W5 | 77.1% | 10.097 ms | - | - |
| SNN dense | 43.7% | 20.859 ms | 77.5% | 135.986 ms |
| SNN + sparsity | 43.2% | 91.014 ms | 77.7% | 529.859 ms |
| SNN + bit pack | 43.4% | 9.353 ms | 78.2% | 59.438 ms |
| SNN + sparsity + bit pack | 43.4% | 9.312 ms | 78.2% | 60.276 ms |

### 2.1 Cohort 边界

- Accuracy 使用固定的 N=1000 分层 ImageNet cohort。
- Latency 使用独立的 3 张图，每张 5 rounds，共 15 个 sample。
- 两组数据只在同一 variant/timestep 上汇合成 frontier 点，不能把 latency 写成
  “N=1000 latency”。
- 完整 50K accuracy 仍以 PyTorch reference 的
  ``w5-block-pc-t8-imagenet-full-7gpu/aggregate``(W5-era artifact,已归档至 ~/binary_neuron_attic)
  为准。

### 2.2 Release gate

`frontier.csv` 中只有 QANN 点是 `release_eligible=true`。dense SNN 是语义参考，
其 semantic/backend evidence 均通过，但不是当前发布候选；sparse、bitpack 和
combined 的 backend evidence 均通过，native-vs-dense semantic check 未通过，
因此全部是 `release_eligible=false`。

这一区分很重要：backend evidence 证明计时样本确实执行了目标 native 路径、
没有静默 fallback；semantic gate 则判断该路径是否满足 dense reference 合同。
性能数字可以用于工程决策，但不能绕过 semantic gate 直接发布。

## 3. QKV Producer + Native AA

组合证据位于
``native_qkv_imma_end_to_end_t8.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)，
SHA256：
`6a2e6de5baa0d031e34a1ebda0b0b3c34d293ce3b680bcd3a90b923d7d5252ec`。

协议是同一 RTX 4090、同一 checkpoint；16 张图用于 T1-T8 logits/预测检查，
独立 3 张 latency 图 x 3 rounds 用于 wall time。16 张图不是 accuracy 结论。

| Path | T1 wall | T8 wall | T1 speedup | T8 speedup |
|---|---:|---:|---:|---:|
| current cumulative | 35.261 ms | 224.629 ms | 1.000x | 1.000x |
| QKV + DP4A | 21.714 ms | 161.223 ms | 1.624x | 1.393x |
| QKV + IMMA | 24.465 ms | 138.348 ms | 1.441x | 1.624x |

两条组合路径在 T1-T8 都与 current cumulative logits bit-exact。全部 evidence
gate 通过；timed native allocation 和 cache miss 为 0，QKV cast 为 0，IMMA
路径启用 fused restore。DP4A 的 T1 更快，IMMA 的 T8 更快，因此 runtime 可以
按固定 horizon 选择 AA backend。

## 4. AW Producer A/B

ST-BIF producer 直接生成 A2 positive/negative plane，避免每个 Linear 在线重做
量化与 bit pack。刷新后的 A/B 均使用 3 张图 x 5 rounds。

### 4.1 Dense bitpack

Artifact：
``e2e-ab-snn-bitpack-stbif-disabled-enabled-t1-t8``(W5-era artifact,已归档至 ~/binary_neuron_attic)

| Horizon | Producer disabled | Producer enabled | Speedup |
|---|---:|---:|---:|
| T1 | 39.694 ms | 26.849 ms | 1.4784x |
| T8 | 270.207 ms | 183.506 ms | 1.4725x |

### 4.2 Sparse + bitpack

Artifact：
``e2e-ab-snn-sparse-bitpack-stbif-disabled-enabled-t1-t8``(W5-era artifact,已归档至 ~/binary_neuron_attic)

| Horizon | Producer disabled | Producer enabled | Speedup |
|---|---:|---:|---:|
| T1 | 47.635 ms | 34.945 ms | 1.3631x |
| T8 | 389.575 ms | 283.144 ms | 1.3759x |

producer 融合在 dense 和 sparse consumer 上都稳定降低 full-request wall time，
因此应保留。该结果不等于“通用稀疏有效”；它证明的是 producer-owned format
消除了在线 pack 成本。

## 5. W5A2 Fixed-Horizon CUDA Graph

最终组合 artifact：
``final-native-qkv-imma-t1-t8-gpu5.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)

SHA256：
`6d9185cc161d7bfa99ba417bf7a5711a0d3174f1a9ded93969ed3559dc72358b`

artifact 的 source snapshot 覆盖 73 个源文件，最终复核 73/73 与当前 source
hash 匹配。

协议使用 3 张图 x 5 rounds。D2D input staging、captured state reset、T 个
timestep、累计 logits 和 readout 均计入 replay；107-193 ms capture cost 单列，
不计入单次 wall time。

| Backend | T1 graph replay | T8 graph replay |
|---|---:|---:|
| bitpack | 2.146699 ms | 16.856506 ms |
| sparsity + bitpack | 1.876079 ms | 15.810600 ms |

每个 backend 都通过 A/B/A/C/B same-backend bit-exact 对照和 poison-input 测试；
timed native allocation/cache miss 为 0。3 张图只能支撑语义与 latency 结论，
不能支撑 accuracy 结论。

主 eager frontier 中 combined T8 为 60.276 ms，比 bitpack 的 59.438 ms 慢约
1.4%；固定 graph 中 combined 则从 16.856506 ms 降至 15.810600 ms，wall
time 降约 6.2%。
这表明当前 sparsity 的价值是条件性的：只有固定 shape/horizon、producer-owned
metadata 且 launch 开销被 graph 消除时，combined 才显示出净收益。

正式 same-process interleaved policy 结果在
``final-imma-stbif-qkv-aw-policy-interleaved-3img-5round``(W5-era artifact,已归档至 ~/binary_neuron_attic)：

| T8 policy | Avg wall | Speedup vs `never` |
|---|---:|---:|
| `always` | 71.771 ms | 1.0032x |
| `never` | 71.999 ms | 1.0000x |
| `profiled_t7_t8` | 71.842 ms | 1.0022x |

T1-T6 中 `profiled_t7_t8` 与 `never` 的 dispatch 相同，测得 drift control 最大
0.7668%、平均 0.4633%。T8 的 policy 收益低于该噪声，因此 eager 发布建议
显式选择 `never`；实验 runtime/CLI 仍默认 `always`，以保证 combined 对照组
实际覆盖 sparsity。三种 policy 的 QA/backend evidence gate 全部通过；在 3 张图、
T1-T8 logits 均 bitwise exact，见
``policy_logit_exactness.csv``(W5-era artifact,已归档至 ~/binary_neuron_attic)。
固定 graph 则保留 combined，按 execution mode 选择，而不是使用一个全局 policy。

## 6. 稀疏性结论

真实激活确实随 timestep 变稀疏，但“有零值”不等于“wall time 更短”。现有证据
支持以下 dispatch：

- 禁用 PyTorch CSR Linear/QK/AV；动态构造和多 launch 明显慢于 dense。
- 禁用 M128xK512 coarse Tile Skip；早期 timestep 常见全部 tile active。
- 禁用 standalone event、P/N word 和 global active-K 构造。
- 禁用默认 fixed channel permutation；held-out full boundary 没有越过 dense。
- 禁用静态 W5 zero-tile、empty-plane 和 2:4 路径；真实 checkpoint 没有可利用
  的结构。
- 不为 qkv/proj/fc1 启用 fine sparse；K=768 shape 会失去 packed dense reuse。
- FC2 仅在 producer 已免费生成 sign-separated M16xK256 metadata 时条件启用
  sign-aware consumer。FC2 仍是标准 Linear，不是 gate。

详细画像、consumer-only 与 online-metadata 边界见
[`NON_TRAINING_OPTIMIZATION_REPORT.md`](NON_TRAINING_OPTIMIZATION_REPORT.md)、
`FC2_SPARSE_PROTOTYPES.md`(已归档至 ~/binary_neuron_attic/docs/) 和
``w5_weight_sparsity.json``(W5-era artifact,已归档至 ~/binary_neuron_attic)。

## 7. W5A2 历史 Runtime 合同

```text
input/checkpoint:
  W5 per-output-channel packed weights
  A2 {-1, 0, +1} timestep semantics

AW qkv/proj/fc1:
  one-launch ST-BIF P/N producer
  -> packed dense W5A2 consumer

AW fc2:
  one-launch ST-BIF P/N + sign-aware metadata producer
  -> sign-aware W5A2 consumer when the fixed-horizon policy selects it
  -> packed dense fallback otherwise

AA:
  QKV ST-BIF int8 producer
  -> cumulative DP4A for short horizon or IMMA for longer horizon
  -> fused restore

serving:
  pre-captured fixed-horizon graph selected outside replay
```

静态 weight packing 和 graph capture 属于初始化成本。请求 wall time 必须包含
input staging、state reset、全部 timestep 和 readout；timed 区间不允许 allocation、
cache miss、在线 weight pack 或 silent fallback。

## 8. W5A2 快照记录的下一步

1. 冻结并修复 native-vs-dense release semantic contract；在 gate 通过前保留
   `release_eligible=false`。
2. 语义 gate 通过后，按发布需要选择是否运行一次完整 50K native accuracy。
3. 为 packed weight、producer state、workspace、stream 和 graph 生命周期提供稳定
   C ABI。
4. 实现按 device/shape/backend/T 缓存和失效的 graph horizon cache。

这些优化已经完成组合。剩余工作是发布语义、完整 accuracy 选择、部署 ABI 与
可复用 graph 生命周期。
