# 让 T1..T4 总延迟 < 一次公平 dense QANN：最终工程方案

日期 2026-07-23 · 硬件 RTX 4090 (sm_89, 128 SM, L2 = 75.5 MB, HBM 实测 955 GB/s, driver 535 / CUDA 12.2)
约束：**不训练、不 QAT、不蒸馏**；严格 G=1（每 timestep 只读当前输入、只推进一次状态、产出可观测 logits，**禁止合并/折叠 timestep**）。

本文由 124-agent 工作流（9 scout + 6 design lens + 3-lens 对抗验证，36 提案 / 16 存活 / 20 否决）
产出，并已合入本轮单机实测。所有数字标注来源；估计值标注不确定度。
全部图表由 [`scripts/plot_t4_plan_figures.py`](../scripts/plot_t4_plan_figures.py) 生成于
[`results/figures/`](../results/figures/)。

---

## 1. 现状诊断

### 1.1 目标数字：不是 10.264 ms，是 1.124 ms

**精度锚点(2026-07-24 重验,两级 baseline 不得混用)**:

| 级 | 权重 | 50K top-1/top-5 | N=1000 cohort | 用途 |
|---|---|---|---|---|
| **原始 QANN** | FP32(checkpoint 原样) | **78.66 / 94.04**(本日在现行 `scripts/eval_qann.py` 上精确复现,101s) | 79.20 / 94.70 | 对外精度锚点;checkpoint 名即此数 |
| **部署 QANN** | W4 per-ch PTQ(与 SNN 同权重) | 76.902 / 93.150 | 76.8(fp32 计算 76.60) | 与 W4-SNN 的**同权重公平对比** |

ckpt 结构已解剖核对(371 keys 与 QViT 复现一一对应;`args.level=6`、`mode=QANN_QAT`、
`NormType=dyht`、`remove_softmax=True`、mean/std=(0.5,)³、`weight_quantization_bit=32`;
norm1/norm2 的 `s_max≈0.218` 真实生效——这是 78.66 语义链的关键件之一)。
**latency 公平线 1.1242 ms 与权重级无关**(FP 与 W4-dequant 的 GEMM 形状与 dtype 完全相同),
但引用精度时必须声明所在级:SNN(W4)对齐 76.902,不能拿 78.66 当自己的终点;
向 78.66 找齐属于权重侧工作(更好的 PTQ/用户侧另行处理的精度工作)。
另:/data 下还有一份**从未分析过的** `QANN-10level-dyht-asyncI-78.39.pth`(level=10,asyncI)。

![fair baseline ladder](../results/figures/fig1_fair_baseline_ladder.png)

`results/fair_qann_baseline.json`（本机、同 checkpoint `w4-block-pc-quantized-checkpoint`、batch=1、CUDA event 中位数、20 轮）：

| QANN rung | ms | stdev | 说明 |
|---|---:|---:|---|
| eager-fp32 | 10.192 | 0.030 | **frontier.csv 现发布口径（10.264）就是这一行** |
| eager-fp16 | 9.958 | 0.028 | dispatch-bound，换 dtype 无效 |
| graph-tf32 | 2.793 | 0.0012 | 只加 CUDA Graph |
| graph-fp16 | 2.258 | 0.0017 | |
| compile-fp16 (reduce-overhead) | 1.255 | 0.0050 | |
| **compile-fp16 (max-autotune)** | **1.1242** | **0.0053** | **当前公平目标** |

10.264 ms 是 eager-FP32-无图，等于 PyTorch 在这张卡上最慢的合法配置，**9.1× 稻草人**，必须从所有 headline 中永久移除。

`scripts/benchmark_fair_qann_baseline.py:145-148` 自己写明了机理："58.4% of the graph-fp16 QANN's device time is the unfused DyHT/quantizer elementwise chain, which our SNN kernels already fuse into their GEMM epilogue"。也就是说：**SNN 侧一直享受着 CUDA Graph + 融合 epilogue，而 baseline 没有。给 baseline 补上这两项，就是 10.19 → 1.124 ms 的全部来源。**

**由此的预算：4 个 timestep 需 ≤ 281 µs/step；3 个需 ≤ 375 µs/step。**

### 1.2 SNN 现状：不是 2.06 ms/step，是 1.35–1.64 ms/step

![current frontier](../results/figures/fig18_current_frontier.png)

> 上图为当前 build（bias 预计算 + per-timestep logits egress）的最新 frontier
> 快照（[`scripts/plot_current_frontier.py`](../scripts/plot_current_frontier.py)，
> graph 曲线 [`results/graph_replay_t1_t8_current.json`](../results/graph_replay_t1_t8_current.json)）：
> graph T1 = **0.823 ms** / T2 2.444 / T3 3.882 / **T4 5.409 ms**，比正式 artifact
> （0.919/2.562/4.180/5.533）快 ~100–300 µs。对 1.124 ms 的公平线：
> **只有 t1（36.2%）在线左侧；T1..T4 合计 5.41 ms，距目标 4.8×。**

![pareto status](../results/figures/fig10_pareto_status.png)

brief 里的 2.06 ms/timestep 已被后续优化超越。当前最好实测
（`results/cuda_graph_inference/w4-proj-residual-disabled-formal-t1-t4-gpu5.json`，
backend `snn_sparse_bitpack`，3 图 × 5 轮，A/B/A/C/B bitwise gate 通过，同一 run 内 `qann_dense` fp32-graph = 3.4005 ms）：

| horizon | 累计 wall (ms) | 边际 step (ms) | vs 1.1242 ms | top-1 (N=1000) |
|---:|---:|---:|---:|---:|
| T1 | 0.9186 | 0.919 | **1.22× 赢** | 36.2% |
| T2 | 2.5619 | 1.643 | 2.28× 输 | 60.5% |
| T3 | 4.1797 | 1.618 | 3.72× 输 | 73.0% |
| T4 | 5.5328 | 1.353 | **4.92× 输** | 76.0% |

**关键读数：对公平 baseline 的 crossover 已经在 T2 就失守，不是 T3。** 而 T1 那 1.22× 是在 36.2% vs 76.8% 的精度差下取得的——在 latency-accuracy 平面上，1.124 ms/76.8% 这**一个点 Pareto-支配 T2/T3/T4 全部**，T1 只是"更快但不可用"。这是当前 claim 最脆弱的地方，远比 baseline 数字本身更要命。

### 1.3 时间花在哪（结构，不是绝对值）

![kernel breakdown](../results/figures/fig2_kernel_breakdown.png)

`results/profiles/stepwise-t4-dyht-m4-fc1-fused-gpu3.json`（20 replay，device self-time 合计 6145.0 µs = 1536 µs/step，746 launch/replay = **186.5 launch/timestep**）：

| bucket | µs/step | 占比 | 实测达成带宽 | CTA 数 (128 SM) |
|---|---:|---:|---:|---:|
| dense AW GEMM (qkv/proj/fc2) | 352.6 | 23.0% | 194–579 GB/s | proj 48, fc2 48 |
| DyHT+ST-BIF producer ×24 | 334.8 | 21.8% | 330 GB/s | 256（仅 ~150 做实功） |
| `aa_row_fused_vitb_kernel` | 331.5 | 21.6% | **191 GB/s = 19% peak** | **156（1.22 wave）** |
| FC1 fused (GEMM+ST-BIF+pack) | 194.2 | 12.6% | **686 GB/s = 68% peak** | 192 |
| after-attn ST-BIF producer | 126.0 | 8.2% | 294 GB/s | **64（半个 GPU 闲置）** |
| qkv_stbif producer | 83.4 | 5.4% | **1045 GB/s（DRAM 顶）** | 1872 |
| PyTorch elementwise 残留 | 113.8 | 7.4% | — | ~75 launch/step |

三条硬读数：

1. **没有一个大 kernel 接近 roofline**，最差的 AA 偏离 ~230×。瓶颈是实现结构，不是指令选择也不是算法。
2. **达成带宽与 CTA 数几乎线性相关**（48→163-194、64→294、156→191、192→686、1872→1045 GB/s）。这是 **memory-level-parallelism 饥饿**的签名，不是 DRAM 饱和。**这条结论决定了：单纯砍字节不等于砍时间。**
3. **串行下界**：186.5 launch × 该 GPU 上最小 kernel 时长 0.82–1.12 µs = **153–209 µs/timestep**，纯调度开销，与算什么无关。目标是 281 µs/step —— 光 launch 就吃掉 55–74%。

> 计量纪律：`stepwise-t4-best-current-gpu0.json` 每 kernel 比 gpu3/gpu4/gpu6 同配置慢 20–45%（`aa_row_fused` 41.2 vs 27.6 µs）。**所有跨 GPU 数字只能作比例用。** profile 的 device-sum 也系统性高于 wall 5–28%。本文一律以 wall 为准，profile 只用于分桶。

### 1.4 契约漏洞（必须先修）

`cuda_graph_inference.py::_fixed_horizon_static_forward_` 实现为：

```
accumulated.copy_(forward_step(..., 0))
for t in 1..T-1: accumulated.add_(forward_step(..., t))
torch.argmax(accumulated, out=prediction)      # 只有一次
```

**中间 ℓ_1..ℓ_{T-1} 从未被物化。** 已发布的 0.9186/2.5619/4.1797/5.5328 是四次独立的 fixed-horizon capture，**不满足用户自己写的 "emits observable logits" 规则**。审稿人十分钟就能发现。必须在计时区内写出 `[T,1000]` logits。

诚实边界：即使写出来，fixed-horizon graph 不可中断，host 在整个 replay 结束前读不到 ℓ_1。**device 可见 ≠ 可用于 early-exit。** 真正可 act 的 anytime 需要 T 次独立 replay，会额外付 launch/sync 代价。这一点必须在论文里说清楚，不能让 "emits observable logits" 一词兼任两种含义。

---

## 2. 理论杠杆：两篇 LoCC 论文到底授权了什么

把 arXiv:2603.15987（Yan/You/He/Zhang）与 VISTREAM (CVPR'25) 压成可执行规则。**注意：两篇是同一课题组同一套理论，不是两个独立证据。**

**规则 1（可用，per-neuron 代数恒等式）**
ST-BIF 无条件满足 `V_t + K_t = V_0 + K_0 + Σ_{τ≤t} Δx_τ/θ`。已在 `spike_quan_layer.py:537-551` 与三个 CUDA producer（`stbif_pack_kernel.cu:103-104`、`dyht_stbif_pack_kernel.cu:105-107`、`native_qkv_stbif_kernel.cu:101`）逐行核对：`V_t = H_t − v_th·spike` 与 `K_t = K_{t-1} + spike` 无条件执行，**V 从不被 clip**。

**规则 2（唯一的非对称杠杆）**
终态只依赖累计 charge，与投递时刻无关（Thm 4.4/4.5 + Sec 4.3 明列 "temporary spike-suppression mechanisms such as refractory or inhibition windows"）。因此可以任意重排/拆分/延后 charge 投递，**终态**逐位不变。dense ANN 没有"下一个 timestep"，同样的变换对它是**有损剪枝**。

**规则 3（饱和 caveat — 精确表述，此前被误述）**
K 被 clip 在 [0,2]/[−2,2] 时，spike 被抑制但 **charge 并未丢失，它留在 V 里**。所以：
- 用于 **membrane 消除**（V = V_0 + Σx/θ − K）时，饱和**无害**，恒等式在饱和穿越处仍成立。这是 WS-2 的合法性基础。
- 用于 **charge 延后终态不变**时，饱和**有害**：被 clip 的神经元其*输出*不再守恒其输入 charge，延后可能改变它是否饱和。任何延后方案必须单独论证这一点。
- 实测佐证：`results/snn_state_precision.json` 显示 `V/θ` 实测范围 **[−1074.5, +876.8]**，远超天真推导的 [−1,2)，正是因为饱和后 charge 持续到达而 V 无界漂移。

**规则 4（论文覆盖不到的地方 — 必须自证）**
两篇的网络定理只覆盖"线性 W + componentwise activation"。全文 0 次出现 attention / transformer / normalization。DyHT 的 `clamp(αU+β,−1,1)·γ`、QK^T、A·V 全部**不在定理覆盖内**，只能靠仓库自己的逐算子 telescoping 证书（`locc.py:236-298`, `tests/test_locc.py:239-334`）。论文里必须写明这是 repo-original 工作，不能挂在两篇论文名下。

**规则 5（致命边界：T≤4 不在终态附近）**
`results/locc_validation/w4-source33896/`：全网静默在 **wave 21**（analog）/19（rate）；T8 时仍有 115/194 个 quantizer row 非静默、93,707 个 tracer 元素未到终点。**因此任何"由 charge conservation 保证"的论证在 T≤4 窗口内没有任何效力。** 实测反证：analog 与 rate 是同一总 charge 的两种 schedule，终态 logit 差 2.38e-06、预测一致，但 T8 时 max|logit−QANN| 分别是 1.8087 与 1.2930。

**规则 6（FP32 前提未满足 → 整数化是前置条件）**
两篇论文全文 0 次出现 precision / floating / rounding，全部在实数上证明。仓库已实测反例：`blocks.7.norm2.1[0,27,277]` QANN arg 1.000000238 → code 1 vs SNN 0.999999702 → code 0（差 −1.79e-06）；`blocks.1.norm2.1[3,91,577]` dense vs native 差 −1.34e-07 翻转 code，T1 在 B=8 下预测一致率仅 87.5%。**所以"charge 重排终态精确"在当前 FP32 executor 上不成立**，必须先落地整数 canonical 合同。这也正是 `docs/DENSE_BITPACK_SEMANTIC_AUDIT.md` 唯一失败的 gate（`dense_and_native_share_identical_numerical_trajectory`），是 frontier.csv 里所有 SNN 行 `release_eligible=false` 的根因。**一件事同时解三个问题，故为 P0。**

---

## 3. 优化方案（5 个 workstream）

### WS-0 — 契约与计量修复【P0，非可选】✅ **核心项已完成**

**per-timestep logits 物化 — 已实装并验证**
（[`cuda_graph_inference.py::_fixed_horizon_static_forward_`](../cuda_graph_inference.py)，
验证脚本 [`scripts/validate_per_timestep_logit_egress.py`](../scripts/validate_per_timestep_logit_egress.py)，
产物 [`results/per_timestep_logit_egress.json`](../results/per_timestep_logit_egress.json)）：

改为写入 `[horizon, batch, classes]` 的 `logit_series`，第 t 行就是第 t 个 timestep 后可观测的
累计 logits；`logits` 保留为末行的 view，所有既有调用方不变。kernel 数量不变（同样是 1 次 copy
+ (T−1) 次 add，只是写到不同地址）。新增 `runner.logits_at(t)` 访问器。

| 检查 | 结果 |
|---|---|
| 4 行是否逐位等于各自 horizon 的独立 capture | **全部 bitwise_exact=True，max\|diff\| = 0.000e+00** |
| 契约成本（配对交错，n=40） | **+1.2 ± 5.5 µs / T4** —— 与 0 不可区分，远低于 20 µs 的 go/no-go |
| repository 回归 | **320 passed**（顺带修掉 `test_publish_best_deploy_frontier.py` 里一个从未真正运行过的参数化用例：它给 `_make_run` 传了不存在的 `latency_hash`）|

> 仍必须在论文里写明的边界：**device 可见 ≠ 可 act**。fixed-horizon graph 不可中断，
> host 在整个 replay 退休前读不到 ℓ₁。真正可用于 early-exit 的 anytime 需要每个 horizon
> 各一次 replay，要另付 launch/sync 成本。`logits_at()` 的 docstring 里已经写死这句话。

余下项（单卡锁频、`fairness_contract` 块、退役 10.264 ms 口径）仍待做。


| 项 | 机理 | 代价 | 精确性 |
|---|---|---:|---|
| per-timestep logits 物化 | `_fixed_horizon_static_forward_` 改为 `torch.add(series[t-1], Δ, out=series[t])`（同一个 kernel，不同地址），静态 `[T,1000]` fp32 + 单次终端 argmax | ~0 µs（不要按 t 各做一次 argmax，那要 2.955 µs × T） | 位精确 |
| 计量纪律 | 单卡 pin + `nvidia-smi -lgc` 锁频 + A/B/A 交错；断言同一 device UUID | 0 | — |
| `fairness_contract` 块 | 每个 result JSON 写入 {axis, snn, qann, evidence, reason}；**双向**校验（也要拒绝"baseline 数值保真度低于 SNN"的 rung） | 0 | — |
| 退役 10.264 ms | 所有 doc/README/frontier headline 改为 1.1242 ms 口径 | 0 | — |

**go/no-go**：加上 logits egress 后重测 T1..T4，若增量 > 20 µs 则说明契约本身有成本，必须计入所有后续数字。

---

### WS-1 — 位精确废料清除【P0，最高 ROI，~3–4 天】

全部在源码中逐行核对过，全部位精确，全部不需要任何精度重测。

**(a) `bias / realization_steps` 活算** — ✅ **已实装并验证（本轮）**

![WS-1(a) bias precompute](../results/figures/fig15_bias_precompute.png)

`DeltaLinear`/`DeltaConv2d` 在 t<R=2 时每次调用都发一个 CUDA kernel 做常量除法。
实测 `BUnaryFunctor` = 99 calls/replay = 110.7 µs/T4。改为 `__init__` 里预算
`_realized_bias` buffer（t≥R 仍传 `None`，保持 runtime 的 `has_bias` 模板分支不变）。

| 度量 | before | after |
|---|---:|---:|
| launches/replay | 698 | **623（−75）** |
| device time/replay | 5648 µs | **5459 µs（−189）** |
| BUnary-mul calls/replay | 99 | **24** |
| **配对 wall-time A/B（n=60）** | 5.4615 ms | **5.3821 ms** |

**净收益 = +80.1 ± 2.0 µs / T4 = 1.47% 的请求，逐位精确**（3 图 × 4 步 max\|diff\|=0），
`200 passed` on 所有 SNN/graph/deploy 测试。wall 收益（80 µs）大于 device 收益（47 µs），
差额正是那 75 次 launch 之间的调度空隙——印证 §1.3 的 launch 串行下界。

**(b) qkv producer 的重复写 + 死写**【前景经 (c) 负结果修正:仍值得做——它删的是
**整条 store 指令**(tracer 重复写 + codes 死写),不是收窄访问;且 qkv producer 是
唯一跑到 1045 GB/s(DRAM 顶)的 kernel,是真 throughput-bound,字节在这里按 DRAM 价换时间。
预期 ~10 µs/step,维持原计划。】
`native_qkv_stbif_kernel.cu:102-104` 相邻三行分别写 `tracer[index]`、`codes[index]`、`cumulative[cumulative_index]`；前后两个是**同一个 int8 值的两种排布**。而 `codes` 在部署路径下永不被读——`imma_aa_kernel.cu:753/:963` 的 frame 消费者被 `if (!states_preupdated)` 门控，部署走 `preupdated_qkv`，两份 profile 里都不含 `update_padded_states_kernel`。删掉 `tracer` 数组改读 padded 的 `cumulative`，并把 `codes` 做成 `kEmitCodes` 模板（验证脚本仍传 true）。**10.9 MB/step**，落在唯一一个已经跑到 1045 GB/s 的 kernel 上，字节直接换时间：**~10 µs/step**。
⚠️ `kEmitCodes` 必须由 `preupdated_qkv` 同一个 flag 驱动，并加 `TORCH_CHECK`，否则非 imma AA 模式下会读到陈旧数据（静默错误，不 crash）。

**(c) fp32 tracer → int8** — ❌ **已实施、已实测、已回退：负结果（本轮）**

![int8 tracer negative result](../results/figures/fig17_int8_tracer_negative.png)

按原计划把三处 fp32 tracer（`update_stbif_a2` / `stbif_pack_producer` / `after_attn`）
全部改成 int8（值等价，全部 320 个 kernel oracle 测试通过），然后做 **build-flip
A/B/A/B**（6 次交替构建，GPU5，每次 60 reps，per-setting sd 7–11 µs）：

| build | T4 wall 中位数 |
|---|---:|
| fp32 ×2 | 5.3740 / 5.3791 ms |
| int8 ×4 | 5.4917–5.4967 ms |

**int8 反而慢 +117 µs/T4（+29 µs/step），漂移受控，结论确凿。已回退到 fp32。**

**机理（对 WS-2 全局重要）**：这些 epilogue 是 latency/transaction-bound（fig14 已证
CTA-insensitive）。4B→1B 不改变每 warp-access 的 transaction 数（还是 1 条），却在依赖链上
加了 cvt 指令。**"字节"不是这些 kernel 的计价货币,"transaction + 依赖指令"才是。**
与 §WS-1(e) 的 2.6 µs/MB 校准并不矛盾——那次删掉的是**整段指令+字节**
（constexpr 门控的完整代码路径），这次只删字节。修正后的规则：

> **dtype 收窄只有在把工作集压过 L2 驻留悬崖时才有收益**（改变命中率是残留机制）；
> 单纯把访问变窄，在 latency-bound kernel 上是零收益到负收益。
> tracer 单独收窄（161→~140 MB）没有跨过 75.5 MB 悬崖，所以只剩负担。

这直接波及 §WS-2(d) 的 V 收窄:6-bit V 的预期收益**全部来自 72 MB 进 L2 的驻留效应**，
而不是访问变窄本身；实现时必须把 V+K 一起收窄到全套进 L2，半程收窄不但无收益还倒贴。
（after_attn 是 [−2,2]=5 态=3 bit 的事实仍然成立，留给未来的全套状态压缩。）

**(d) `fc_norm` 走回 native producer**【前景经 (c) 负结果修正:仍值得做——它删的是
**~18 次 launch/step 的 Python eager 链**,收益来自 launch 消除(§1.3 串行下界),
与 dtype 无关。预期 ~70 µs/T4,维持原计划。】
`deploy_runtime.py:1252-1263` 的 `native_dyht_stbif_should_fuse` 要求名字以 `.norm1.1`/`.norm2.1` 结尾，所以 **97 个 quantizer 里唯一还在跑纯 Python eager ST-BIF 的就是 `fc_norm.1`**（768 个元素，`_STBIFSingleStepReference` 的 h_t/两组比较/三个 `*_like` fill/两个 where/neg + DyHT 链 ≈ 18–20 个 ~1 µs 的 kernel）。放宽该 gate、复用现有 `dyht_stbif_pack_producer_kernel` 的 `emit_dense` 路径：**~18 kernel → 1，约 70 µs/T4-request**，无新 kernel、无数值变化（该 kernel 本就用 `__fmul_rn/__fadd_rn` 且禁 FMA contraction 以逐位等价于 eager 链）。

**(e) AA aux 输出消除的端到端测量**
`kEmitAuxiliaryOutputs=false` 已实现（`deploy_runtime.py:2342` 已传 False），消掉 score int32 (2.08 MB/block) + attention_frame int8 (0.47 MB/block) = **30.5 MB/step**，但**所有留存 profile 都是 aux=true 的版本，从未端到端测过**。同时把 `imma_aa.py:122` 里那块 24.9 MB 的 `score` 张量**不再分配**。
👉 **这一项同时是 WS-2/WS-3 的标定实验** —— ✅ **已完成，且推翻了本文自己的假设**。

![bytes to time](../results/figures/fig13_bytes_to_time.png)

[`scripts/benchmark_aa_aux_bytes_calibration.py`](../scripts/benchmark_aa_aux_bytes_calibration.py)，
产物 [`results/aa_aux_bytes_calibration.json`](../results/aa_aux_bytes_calibration.json)。

第一次用「aux-off / aux-on / aux-off」三段顺序测，**失败**：两个 aux-off 段相差 222 µs，
比被测效应（210 µs）还大，三个中位数单调下降 = 时钟漂移。改为**配对交错**设计
（两个 graph 都先 capture 好，成对交替 replay 并对每对求差，且每隔一对交换先后顺序）后：

| 量 | 值 |
|---|---:|
| 配对 delta（aux-on − aux-off），n=60 | **+60.9 ± 1.4 µs / T4**（43 SEM，显著）|
| 移除的写流量 | 5.59 MB/step → 22.35 MB over T4（分配量两臂相同，差的是**写**）|
| **实测斜率** | **2.725 µs per MB** |
| DRAM-rate 斜率（955 GB/s） | 1.047 µs per MB |
| 实现率 | **260%** |

**结论与本文 §WS-2 末尾的假设相反**：AA kernel 只跑到 191 GB/s，正因为它**饥饿**，
从它身上拿掉一个字节值 2.6× DRAM-rate 记账价，而不是"几乎不换"。
正确的换算规则是**按 kernel 的达成带宽反比折算**，不是统一按 DRAM peak：

| kernel | 达成带宽 | 折算率（相对 DRAM-rate） |
|---|---:|---:|
| AA fused（156 CTA） | 191 GB/s | **2.6×**（实测）|
| after_attn（64 CTA） | 294 GB/s | ~1.7×（外推，未测）|
| DyHT producer（256 CTA） | 330 GB/s | ~1.5×（外推，未测）|
| FC1 fused（192 CTA） | 686 GB/s | ~1.0×（外推，未测）|
| qkv producer（1872 CTA） | 1045 GB/s | ~1.0×（已在 DRAM 顶）|

⚠️ 两条诚实边界：(i) aux 路径除了写字节还多执行了一段 epilogue 指令，
2.725 µs/MB 因此是**字节代价的上界**；(ii) 除 AA 外的折算率是外推，未实测。
⚠️ 该实验**不是新增收益** —— 部署路径本来就是 aux=False；它的产出是那条斜率。

**WS-1 合计**：**~250–350 µs / T4-request**（约 5–6%），全部位精确。这个量级本身不改变战局，但它 (i) 修掉的是废料，不修就等于发布的数字里混着死写；(ii) 提供后续所有 byte-model 的标定。

---

### WS-2 — 状态布局与整数 canonical 合同【P0，WS-3 的天花板】

![memory floor and the L2 cliff](../results/figures/fig4_memory_floor_l2_cliff.png)

> 上图是 [`src/timestep_floor.cu`](../src/timestep_floor.cu) 的 microbenchmark 下界。
> **第三列（≈72–78 MB / ~60–64 µs）是可达的**：修正 double-normalization bug 后，
> V 只要 6-bit（±16, quantum 0.5θ）= 72 MB 进 L2，T4 −1.2 点（详见本节末 (d)）。
> 早前"16 bit 不可达"和"10 bit 84 MB"两个说法都基于该 bug，已作废。
> 另按 §1.3 的 MLP 饥饿结论，字节不按比例换时间，实际收益见本节末的分 kernel 记账。

**(a) DyHT membrane + previous_output 消除**
`dyht_stbif_pack_kernel.cu:47-107` 每元素持有四个持久数组：`cumulative_input`(fp32) / `previous_output`(fp32) / `voltage`(fp32) / `tracer`(int8)，实测 30.33 B/element × 3,631,104 元素 = 4.604 MB/call（与 profile 的 4.60 MB 吻合）。
- **previous_output 是位精确可删的**：kernel 在 :82 把 `cumulative_input[index]`（= U_{t-1}）读进寄存器，:83 才覆写。用同一条 `__fmul_rn/__fadd_rn/fminf/fmaxf/__fmul_rn` 链从 U_{t-1} 重算 y_{t-1}，逐位相同。**−29.0 MB/step，位精确。**
  ⚠️ 必须 `if (!initialize_state)` 保护：t=0 时存的 previous_output 是 0（y_{-1}:=0），而 f(0)=clamp(β,−1,1)·γ ≠ 0。
- **voltage 需要合同变更**：由 V_t = 0.5 + y_t/θ − K_t 得判据 `2y_t ≥ θ(2K+1)` / `2y_t < θ(2K−1)`（**必须保留 K<qmax / K>qmin 的界门控**，照抄 `imma_aa_kernel.cu:175-181`）。**再 −29.0 MB/step**，但乘穿 θ 改变了 fp32 判据，非位精确。
  实现细节：阈值用 `fmaf(2θ, (float)K, ±θ)` 在寄存器里合成，与预算表 `θ(2K±1)` **逐位相同**且无 `__constant__` 发散查表的 5-way serialize。

**(b) after_attn membrane 消除（最干净的一处）**
`after_attn_quan` 的 V 与已存在的 int32 `previous_av`（`imma_aa_kernel.cu:474-477`）完全冗余，且其 scale 是**单一全局有理数** θ_a·θ_v/θ_o（不是 per-channel），可以照搬 attn_quan 已 shipped 且已对 int64 oracle 验过的精确有理比较。**8 B → 2 B/element，−25.4 MB/step。**

**(c) 整数 canonical charge 合同**
对 60/97 个 AW quantizer（quan_q/k/v、after_attn、mlp.act.1），把 fp32 membrane 换成 GEMM 已在寄存器里的精确 int32 dot 的累计 D_t，判据用预算阈值梯。
- **字节收益本身为 0**（int32 D 与 fp32 V 同宽）。**唯一真正的字节杠杆是 D 可以更窄**：D_t = dot(W, K_in,t)，与 T 无关，|D| ≤ 8×2×768 = **12,288**（qkv/fc1）、≤ 788（AV），**int16 足够**，再 −4 B/element × 14.5M = **−58 MB/step**。
- 必须修正的两处：bias 是 `b_c·min(t+1,R)/R` 的**累计**形式（不是每步加一次 b_c）；`weight_scale[c]` 折进有理数后 `2·num·D` 最坏 ~68 bit，需 gcd 约简或 `__int128`，**不能假设 int64 够**。
- 前置断言：θ>0、`prefire == 0`（注意 `eval_snn_timesteps.py:1126` 目前对 qkv 路径传 `allow_prefire=True`）。

**(d) V 位宽——三次修正后的最终结论（用户提问触发，改正了一个 bug）**

![V precision corrected](../results/figures/fig16_v_range_resolution.png)

**根因是一个 double-normalization bug。** `spike_quan_layer.py:717` 先把输入除以
`q_threshold`，kernel 用 `v_th=1.0`，所以 **`v_state` 已经是 V/θ**。我在
`eval_snn_state_precision.py` 和第一版 `eval_snn_v_range_vs_resolution.py` 里**又除了一次 θ**，
测的是 **V/θ²**，把范围从真实的 ±65 夸大成 ±1074（最差量化器 θ≈0.004，50/0.004≈12000）。
[`scripts/measure_qann_quantizer_input_range.py`](../scripts/measure_qann_quantizer_input_range.py)
在真实 QANN 上直接量到量化器输入 `x/s` **最大只有 45.2、99.96% < 8**，与修正后的
`v_state` 范围 ±65（96.9% < 16）自洽，坐实了 bug。

修正后（[`scripts/eval_snn_v_range_vs_resolution.py`](../scripts/eval_snn_v_range_vs_resolution.py)，
直接在 `v_state` 上 clamp/round，不再除 θ）：**quantum 0.5θ 是分辨率地板**
（QANN 是 `floor(x/s+0.5)`，判据在半整数，0.5θ 正好保住整数 code）。N=1000 复核
（[`results/snn_v_range_confirm_fixed_n1000.json`](../results/snn_v_range_confirm_fixed_n1000.json)，
参考 fp32 T4=77.40）：

| 布局 | quantum | 工作集 | L2? | T3 | T4 | ΔT4 |
|---|---:|---:|:--:|---:|---:|---:|
| fp32 V（参考） | — | 149 MB | — | 73.60 | 77.40 | — |
| R=64 8-bit | 0.5θ | 78.1 MB | 否 | 72.50 | 76.00 | −1.40 |
| R=32 7-bit | 0.5θ | 75.1 MB | ✅ | 72.50 | 75.90 | −1.50 |
| **R=16 6-bit** | 0.5θ | **72.2 MB** | ✅ | 72.70 | 76.20 | **−1.20** |

**最终结论:V 只要 6-bit（±16 范围，quantum 0.5θ）= 72.2 MB = 进得了 L2，T4 掉 1.2 点。**
6-level 量化器约束的是 K（3 bit），V 也是**6-bit 级别**（用户的直觉对了）。
内存下界 ~60 µs/step（72 MB 进 L2，比 `timestep_floor.cu` 的 78.1 MB / 63.6 µs 还小）
→ **T1..T4 ≈ 240 µs ≈ 4.7× 余量**。

⚠️ 诚实边界：quantum 0.5θ 是 **top-1 中性(−1.2)但不是逐位精确**（logit 漂移 ~1.3，
T1 为 0、T2+ 累积）。逐位精确的 release gate 仍需 fp32 V 或精确 integer-charge（WS-2c）。
⚠️ **作废声明**：`results/snn_state_precision.json`、`results/snn_v_range_confirm_n1000.json`、
fig9、以及旧版 fig16 都基于 double-normalization bug，结论（"V 需 16 bit / 10 bit"）**作废**，
以本节为准。

**WS-2 合计（诚实口径）**：DRAM 流量 ~460–506 → ~286 MB/step。但由于 §1.3 的 MLP 饥饿，**字节不按比例换时间**。分 kernel 记账：FC1(686 GB/s) 按比例换；DyHT producer(330 GB/s, 256 CTA 中仅 ~150 做实功) 换 60–70%；after_attn(294 GB/s, 64 CTA) 换 20–40%；AA(191 GB/s) 几乎不换。**净估 −150 到 −250 µs/step，不确定度 ±40%。**

---

### WS-3 — kernel 结构重写【P0，绝对收益主体，风险最高】

这是把 1383 → 280 µs/step 的**唯一**来源。四个子项按 ROI 排序：

**(a) AA kernel 重构（26.5% 占比，偏离 roofline ~230×）**
`aa_row_fused_vitb_kernel`：grid = (1, 208/16=13, 12) = **156 CTA on 128 SM**（1.22 wave，第二 wave 只有 28 CTA）；phase-1 用 8 warp 处理 13 个 column tile（利用率 13/16 = 81%）；**phase-2 `if (warp < kVitAvWarps)` 中 `kVitAvWarps = 64/16 = 4`，整个 AV 阶段 8 个 warp 里 4 个全闲**；而 phase-2 的 epilogue（av_state r+w 1.21 MB + after_attn V/K r+w 2.42 MB + packed 0.07 MB = 该 kernel 72% 的流量）**也只跑在那 4 个 warp 上**。
修法（不是把 AV 的 mma 摊开——AV 的 mma 全模型只有 1.2 µs）：把 **epilogue** 在 `wmma::store_matrix_sync` 到 `c_tiles` 之后加 `__syncthreads()`，让全部 8 个 warp 协同消费。零额外 shared memory。
⚠️ P/N ballot 的打包假设 `warp == column-tile index`、`lane>>4 == row parity`，重映射后 16-bit half 会落到不同 word，**必须显式重做并用 packed plane 的逐位 diff 作 gate**。
⚠️ ~~`fused_aa_warps()==4` 可把 156 → 312 CTA，一个环境变量的实验，应先做。~~
**已做，结果推翻了这个预期（本轮）**：

![AA kernel boundedness](../results/figures/fig14_aa_boundedness.png)

[`scripts/profile_snn_kernel_bound.py`](../scripts/profile_snn_kernel_bound.py)
（因为 reboot 后 `RmProfilingAdminOnly=1`、ncu 需 root 重载，用这个 env-var 扫描做代理）：

| warps | CTA | T4 wall |
|---:|---:|---:|
| 4 | 312 | 5.684 ms |
| **8（默认）** | **156** | **5.450 ms** |
| 16 | 78 | 5.508 ms |

**warps=4（312 CTA）不是更快，而是更慢**；warps=16（78 CTA）与默认在噪声内。
**加 CTA 不改善 wall time ⇒ AA kernel 是 bandwidth/latency-bound，不是 occupancy-starved。**
结合 §WS-1(e) 的 2.725 µs/MB 字节斜率，这条 kernel 的杠杆是**减字节（WS-2）**而不是 warp 旋钮。
（诚实边界：跨进程时钟漂移使单进程 spread 达 234 µs，但三档信号是平的，结论对漂移稳健；
epilogue 的全 8-warp 化仍可能有独立收益，只是 CTA 数不是原因。）

**(b) 197-aware 几何 + wave quantization**
- M 197→256 padding = **1.2995×** 税，压在所有 AW MMA 与 producer 的 packed 写上。
- packed column 768→1024 = **1.78×** 税，压在三个 768 宽的 P/N 写上。
- DyHT producer 256 CTA 中只有 ~150 做实功（50/64 行块 × 3/4 列块）。
- proj 与 fc2 只有 **48 CTA on 128 SM**（62.5% SM 闲置），`Wna2FusedGeometry` 的 `static_assert(CTA_ROWS == 64 || CTA_ROWS == BM)` 只允许 {64,128}；放宽到 32/16 可到 84/156 CTA，M padding 从 1.30× 降到 1.06×。仓库已实测 M128→M64 单靠 CTA 数就给 proj 1.548×，**再往下从未试过**。
- ❗ **纠正一个流传的错误**：K 768→1024 的 padding **已经被谓词消掉了**。`w5a1_bgemm_kernel.cu:287` 的 `k256_tiles = (K+255)/256` 用逻辑 K，:327 的 `valid_k256 = min(2, k256_tiles − 2*kt)` 同时门控 activation cp.async(:356)、weight cp.async(:383) 和 MMA(:412,:427)。**"去掉 K padding 省 9.44 MB/step 和 22% 张量核工作"= 0。** 只有 producer 侧的 packed 写还带这个 padding。

**(c) cp.async 双缓冲**
`w5a1_bgemm_kernel.cu:392-393` 是 `__pipeline_commit(); __pipeline_wait_prior(0); __syncthreads();` **在 K 循环内**——单缓冲，每个 K512 tile 的访存延迟全暴露。拟合两个同 CTA 数、同 N 的实测点（proj KT=2 → 4.902 µs，fc2 KT=6 → 12.189 µs）得 `t = 1.259 + 1.822·KT` µs，即 **每 tile 1.82 µs 中约 1.0 µs 是暴露的延迟**。`src/bmma.cuh` 已有 STAGES=2/3 实现，从未移植到 torch_extension。smem 24 → 48 KB，仍在 sm_89 的 100 KB 内。**位精确（只改发射时机，不改累加顺序），估 ~80 µs/step，且对四个 shape 全部有效。这是 WS-3 里性价比最高的一项。**

**(d) block megakernel**
把每 timestep 186.5 launch 压到 <15。串行下界 186.5 × 0.82–1.12 µs = **153–209 µs/step**，不做这一步，281 µs/step 的目标里 55–74% 被 launch 吃掉。
⚠️ **本仓库有两次同类失败记录**：`w4_proj_residual` 隔离测 1.15–1.46× 而全图 T1–T4 **回归 +2.1/+6.4/+7.1/+7.9%**；QKV+ST-BIF 融合 eager 1.559× 而单步图 0.9996×。原因是把 256-CTA 的 producer 并进 48-CTA 的 GEMM grid，牺牲并行度换局部性。**megakernel 必须先解决 (a)(b) 的 CTA 数问题，再融合；且只接受全图交错 A/B，不接受算子 microbenchmark。**

---

### WS-4 — 指令切换 b1 → s4【P1，**降级**，最后做】

![instruction ladder](../results/figures/fig3_instruction_ladder.png)

`src/mma_sp_rate.cu` 实测：s8 dense 656.69 / s8 sparse 1311.36 / **s4 dense 1314.05** / s4 sparse 2623.00 / b1 5258.29 TOPS。W4×A2 走 8 个 b1 plane-pair = 5258/8 = **657 TOPS = 恰好 dense s8**；一条 `mma.m16n8k64.s4` 是 1314 TOPS，**2×，且逐位等价**（W4∈[−8,7]、A2∈{−1,0,+1} 都在 s4 满量程内，|acc| ≤ 24,576 远在 s32 内）。

**但必须降级，三个理由：**

1. **batch=1 下算术不是瓶颈。** 四个 AW linear 的 b1 数学 roofline 是 50.8 µs（padded 66.0），而该 bucket 实测 352.6+194.2 µs；qkv/fc1 的 requested 带宽已达 935–1027 GB/s。dense s4 最多省 **25.4 µs/step ≈ 1.8%**。
2. **它是对称的，而且对 baseline 更有利。** QANN 的激活也是 quantizer 输出（sym {−2..2} / asym {0,1,2}），权重同为 W4 code，**同样可以走 s4**。按 b1 记账：QANN = 4 权重面 × 激活面（fc2/AV 是 asym 只需 2 面）= **1.667 s8-eq**；SNN 每 step = 1.0 s8-eq。4 步比值 = 4.0/1.667 = **2.4×**。都换成 s4 后：QANN = 0.5，SNN 4 步 = 2.0，比值 = **4.0×**。**做 s4 把算术劣势从 2.4× 扩大到 4.0×。**
3. **它会毁掉现有的 sign-aware / FC2 exact-sparse 路径**（把 P/N 分离的两个 plane 合成一个有符号 nibble 后，按符号跳 tile 结构性不可能）。实测 t1 时 FC2 负平面在 24/24 帧全空，`sign_aware_bmma_fraction = 0.4993`，即 **b1 路径在 t1 已经等价于 dense s4**。

**结论**：只有在 (i) WS-1/2/3 全部落地、(ii) QANN 侧 s4 已经建好并公布之后，才考虑；且 FC2 应保留 b1 sign-aware 路径。

---

### WS-5 — charge-deferred N:4【P1，论文机制贡献，**不是** T1–T4 加速】

**已实测完毕**（`scripts/eval_snn_charge_deferred_24.py` / `_48`，32 图，真实 W4 checkpoint）：

![charge-deferred anytime](../results/figures/fig7_charge_deferred_anytime.png)

| t | baseline | 2:4 延后 | 4:8 延后 |
|---:|---:|---:|---:|
| 1 | 28.12 | 0.00 | 0.00 |
| 2 | 53.12 | 15.62 | 15.62 |
| 3 | 71.88 | 28.12 | 37.50 |
| 4 | 75.00 | 50.00 | 59.38 |
| 6 | 78.12 | **78.12** | 78.12 |
| 8 | 78.12 | **81.25** | 78.12 |

backlog 在 t=2 达峰（97.8M）后单调排空，**不发散**。但延后全网 16–20% 的 charge ≈ 把收敛推后 2 个 timestep。**因此 W5 对字面目标（让前 4 步更快）是净负的：省下的 2× 被推后的收敛吃光，T1–T4 掉 25–44 点。**

**它真正的价值是非对称性，且非对称性很大且已实测：**
![QANN 2:4 pruning cost](../results/figures/fig6_qann_24_pruning_cost.png)

`results/qann_24_pruning.json`（2000 图）：dense QANN 为拿同一个 2× 稀疏张量核，激活 2:4 剪枝要付 **−8.65 点**（75.40 → 66.75），1:4 付 −73.65 点。而 SNN 的延后**终态逐位不变**。这是全套方案里**唯一**一条"我们能做、baseline 学不会"的机制。

**正确表述**：W5 不让 4 个 timestep 变快，而是在**等 wall-time 预算**下跑完更多 timestep 并拿更高精度（2 单位 → +6.3 点，3 单位 → +6.2 点，4 单位 → +6.3 点）。必须画成 accuracy-vs-budget frontier，**绝不能声称 T1–T8 逐 timestep 不变**。

**未决项（三条，做之前必须清）**：
1. N≥1000 复核（32 图 cohort 噪声 ±8%）。
2. 延后队列自身的内存流量（约 4% 激活元素）尚未计入——我们是内存瓶颈，必须确认它不吃掉 2×。
3. `mma.sp` 对 `.s4` 的 metadata 粒度。位预算论证：`m16n8k128.s4` 的 A 有 2048 个逻辑元素但只有 32 lane × 32 bit = 1024 metadata bit = 0.5 bit/元素，**只能是 pair-wise 4:8，不是逐元素 2:4**。而目前的 4:8 实验用的是对 8 个任意位置做 `topk(4)`，**比真实的"4 个相邻 pair 中选 2"宽松**，所以实测 −15.6 点是乐观下界。必须按真实 pair 约束重跑。另注：**没有 `mma.sp` 的 b1 变体**，走这条路等于必须先放弃 b1。

---

## 4. 基线公平化清单

| # | 项 | 状态 | baseline 之后 | 说明 |
|---|---|---|---:|---|
| 1 | CUDA Graph | ✅ 已做 | 2.793 (tf32) / 2.258 (fp16) | |
| 2 | torch.compile max-autotune 融合 | ✅ 已做 | **1.1242 ms** | 同时已经 constant-fold 了 97 个冻结 quantizer 标量（`eval_qann.py:27` 的 292 个 <16 元素 kernel），该项义务**已清** |
| 3 | **fp16 rung 的精度门** | ✅ **已做（本轮）** | **1.1242 ms —— 分支 A 成立** | 见下方 §4.1。四个 rung 在同一 N=1000 分层 cohort 上打分，fp16 **不掉点**，故最快 rung 是合法 baseline。 |
| 4 | 计时边界对齐 | ❌ 未做 | +5–10 µs | compile rung 只计 `compiled(images)`，SNN graph 含 D2D ingress + device argmax |
| 5 | 手写融合 integer W4A4 QANN（自我攻击） | ❌ 未做 | **0.25–0.6 ms** | roofline 45 µs（26.6 µs s4 数学 + 42.5 MB/955 GB/s = 44.5 µs），但 48 次 launch × 6–10 µs 固定成本 = 290–480 µs 地板，所以不是 0.15 ms。**必须自己建并公布，否则审稿人建。** |
| 6 | anytime 对照：MSB-first weight-plane ladder QANN | ❌ 未做，**零成本预检** | — | 训练无关、合法、复用现有 MSB-first packing。**先做 CPU 预检**：把 W4 code 截断到高 j 个 magnitude bit 再跑现有 eval。预测 rung-1（只保 \|w\|≥4）仅剩 **5.21%** 的权重非零 → 近乎随机；rung-2（\|w\|≥2）剩 **31.3%**。若确认，这是 anytime claim 的强防御，成本几小时。 |
| 7 | 训练无关 token merging (ToMe) | ❌ 未做 | 1.5–2× 的旋钮 | 要么测，要么书面 scope out。可用的 scope-out 理由：merge 两个 token 要 merge 它们的 ST-BIF **整数 tracer**（K∈[−2,2]），平均值不在状态空间内，对 SNN **未定义**（不是"有损"）。 |
| 8 | W4-packed 权重 | 视情况 | — | 只有在我们声称权重带宽优势时才必须给（int8 code 已作为 `_deploy_qweight` buffer 存在，成本极低） |

### 4.1 精度门结果（本轮实测，分支已裁定为 A）

![baseline accuracy gate](../results/figures/fig12_baseline_accuracy_gate.png)

[`scripts/eval_fair_qann_baseline_accuracy.py`](../scripts/eval_fair_qann_baseline_accuracy.py)，
产物 [`results/fair_qann_baseline_accuracy.json`](../results/fair_qann_baseline_accuracy.json)。
N=1000 分层 cohort（seed 1701），同 checkpoint：

| rung | top-1 | top-5 | Δtop-1 | 判定 |
|---|---:|---:|---:|---|
| fp32（参考） | 76.60 | 93.80 | — | — |
| tf32 | 77.50 | 93.70 | +0.90 | neutral |
| **fp16 blanket（计时用的就是这个）** | **78.10** | 94.30 | **+1.50** | **neutral** |
| fp16-GEMM + fp32 quantizer epilogue | 78.70 | 93.50 | +2.10 | neutral |

N=1000 的二项标准误是 **1.34 点**，四个 Δ 全部落在 ±2 SE 内 ⇒ **是噪声，不是 fp16 让模型变好**。
关键是方向：**fp16 没有掉点**，所以把 `floor(x/s+0.5)` 放进 fp16 不构成精度作弊，
最快的 rung 是合法 baseline。

> 判定：**分支 A 成立，目标线锁定 1.1242 ms** → 4 步预算 **281 µs/step**，3 步 **375 µs/step**。
> 分支 B（若 fp16 掉点则目标线放宽到 1.3–1.6 ms）**不适用**，不得再引用。

**采用口径**：以最快 accuracy-neutral rung = `compile-fp16 max-autotune` = **1.1242 ms** 为 baseline。

---

## 5. 收支表

### 5.1 per-timestep 预算分解（稳态步，µs）

![budget waterfall](../results/figures/fig11_budget_waterfall.png)

| 项 | 今天 | +WS-1 | +WS-2 | +WS-3 | +WS-4 |
|---|---:|---:|---:|---:|---:|
| 张量核算术（12 blocks，b1 W4A2） | 66.0（padded） | 66.0 | 66.0 | 50.8（197-aware） | **25.4**（s4） |
| DRAM/L2 内存下界 | **360–400** | 340–380 | **~60**(V 6-bit 进 L2, §WS-2d) | ~60 | ~60 |
| launch 串行下界（186.5 × 0.82–1.12 µs） | **153–209** | 145–200 | 145–200 | **<20**（<15 launch） | <20 |
| 剩余实现开销（暴露延迟 / CTA 饥饿 / 波量化） | ~790 | ~730 | ~530 | **~30–60**（目标） | ~30–60 |
| **合计 / step** | **1383** | **~1300** | **~1050–1150** | **280–380** | **255–355** |
| **T1..T4** | **5533** | **5250** | **4200–4600** | **1120–1520** | **1020–1420** |
| **T1..T3** | **4180** | **3960** | **3170–3470** | **840–1140** | **765–1065** |

内存下界的推导（今天，per timestep，12 blocks）：weights 42.5 MB（L2 内，实测 3929 GB/s → 10.8 µs）+ ST-BIF V/K r+w 237.4 MB（实测 905 GB/s → 262.3 µs）+ DyHT cumulative/previous r+w 58.1 MB + AA state r+w 33.5 MB + 中间张量 ~79 MB（多为 L2 命中，实测 residual add 达 1418 GB/s > DRAM peak）→ **~360–400 µs**。WS-1+WS-2 后 ~286 MB，其中 DRAM 部分 ~207 MB → **230–300 µs**（区间上界对应 L2 不如预期）。

### 5.2 对目标的结论 —— 诚实版

| 口径 | baseline | T1..T3 | T1..T4 | 判定 |
|---|---:|---:|---:|---|
| eager-fp32（现发布，**不可辩护**） | 10.192 ms | 0.84–1.14 | 1.02–1.52 | 赢 6.7–10× |
| graph-fp16 | 2.258 ms | 0.84–1.14 | 1.02–1.52 | 赢 1.5–2.2× |
| **compile-fp16（分支 A）** | **1.1242 ms** | **0.84–1.14 ms → 赢 0.99–1.34×** | **1.02–1.52 ms → 赢/输皆可能** | **T3 稳赢，T4 骑墙** |
| ~~compile-tf32 / fp32-quantizer（分支 B）~~ | ~~1.3–1.6 ms~~ | — | — | **不适用：精度门已裁定分支 A（§4.1）** |
| 手写融合 integer QANN | 0.25–0.6 ms | 输 1.4–4.6× | 输 1.7–6.1× | **结构性输** |

**明确说出来（精度门裁定后已更新）**：分支 B 被排除，目标线锁死在 **1.1242 ms**，
所以字面目标（T1..T4 < 1.1242 ms）现在**只剩一个自由度**——WS-3 是否落到区间乐观端。
原估的 30–45% 概率里，有一半来自"分支 B 放宽目标线"这条已经关闭的退路，
因此 **T1..T4 的成功概率下修到约 20–35%**；而 **T1..T3 < 1.1242 ms 仍是 65–80%**。
这强化了 §5.3 把 **C1 定在 T3 而非 T4** 的判断。

**结构性事实（无法用工程消除）**：一个 SNN timestep 与一次 QANN forward 的 GEMM 形状**完全相同**。任何双方同等适用的实现优化都不改变 N:1 的比值。SNN 唯一的结构优势是 (i) 每步激活位宽更低（2 bit vs 3–4 bit，b1 下值 1.667×，s4 下值 0）、(ii) 激活稀疏可转成硬件形式（W5，最多 2×，但代价见 §3.5）、(iii) 后期 timestep 静默——而 (iii) 实测在 T1–T4 窗口内是 0.01%–7.9%，**恰好不在我们的窗口**。而 SNN 每步都要付一遍状态 r+w，QANN 一次都不付：不过修正后 V=6-bit 使状态进 L2，
4 步的状态流量下界降到 **~240 µs**（约 1.124 ms 预算的 21%），比先前估的 570–800 µs 宽松得多——
这个结构劣势仍在，但不再是主导项。

### 5.3 建议的最终 claim（按可辩护度排序）

> **C1（稳，建议作主 claim）**：在与 dense QANN **同等工程强度**（双方均 CUDA Graph 捕获 + 算子融合，baseline = torch.compile max-autotune fp16 = 1.1242 ms）的对比下，**严格 G=1 的前 3 个 timestep 总延迟低于一次 QANN 前向**，且每个 timestep 都产出可观测 logits；T3 top-1 73.0% vs QANN 76.8%（−3.8 点），作为 **accuracy-latency 权衡**明确标注。终态与 QANN 的等价性由 charge conservation 保证（并由 canonical 整数合同兑现）。

> **C2（anytime frontier，机制贡献）**：优化后 SNN 在 (latency, top-1) 平面给出 4 个点 —— (0.28 ms, 36.2%)、(0.56, 60.5%)、(0.84–1.14, 73.0%)、(1.02–1.52, 76.0%) —— 对单点 baseline (1.124 ms, 76.8%) 构成一条**非支配的 anytime 曲线**，且**无需任何训练**（早退头需要训练，对 baseline 同样禁止）。防御：训练无关的 MSB-first weight-plane ladder QANN 的前两个 rung 分别只保留 5.21% / 31.3% 的权重 code，预计远低于 SNN 的 T1/T2。

> **C3（唯一的非对称机制，已实测）**：charge-deferred N:4 让 SNN 以**终态逐位不变**的代价拿到 2× 稀疏张量核；dense QANN 拿同样的加速要付 **−8.65 点**（2000 图实测）。在等 wall-time 预算下 SNN 净赢 +3～6 点。**明确声明该机制不改善 T1–T4，而是改善等预算下的终点精度。**

> **C4（强 claim 的正确归宿）**：streaming/视频场景（VISTREAM 的设定）——冷启动摊薄到多帧、每帧只注入 delta。那里才有数量级优势，且正是两篇论文本身支持的场景。注意 VISTREAM 自己明确声明其方法"has no advantage in terms of inference latency"，引用时不要越界。

**绝不要声称**：T1..T4 打赢手写 integer QANN；charge 重排在 T≤4 逐 timestep 不变；SNN 独占 anytime 性质；s4 是 SNN 的优势。

---

## 6. 被否决的方案

![spike structure](../results/figures/fig5_spike_structure.png)

上图解释了本表第一行：T1–T4 窗口内整行静默只有 0.01%–7.9%，要到 t≥6 才涨到 25%–31% —— 恰好不在我们要的窗口里。

| 方案 | 一句话否决理由 |
|---|---|
| token/行级静默跳过、CSR、coarse tile skip | T1–T4 静默率 0.01–7.9%，1×32 空块比与 iid 预测比值 1.00–1.11（激活在 K 上就是随机的）；折叠终态 128×512 空 tile 率 0.0000% |
| 固定 channel permutation | calibration 31.39% → held-out 16.73%，held-out 全 8 步都更慢（数据泛化失败，CUDA Graph 不翻案） |
| 合并/折叠 timestep、equilibrium jump、G>1 wave blocking | 用户合同明令禁止；且摧毁 anytime 可观测性 |
| **block-major / layer-outer 循环交换（"temporal window"）** | W=1 收益恰好为 0；W>1 时 ℓ_0 要等所有 block 跑完全部 W 步才产生（时间到首答案 ≈ 整窗），本质是 G=W wave blocking，被合同禁止 |
| 跨 timestep 层间 skew pipeline | T=4/L=12 单图流水永远填不满；且 12 blocks × 4 步之间要流过 ~169 MB，权重窗口照样被逐出 L2 |
| **去掉 K 768→1024 padding 省 22% 张量核工作** | 事实错误：`valid_k256` 谓词已经把该 tile 从 cp.async 和 MMA 里全部消掉，收益 = 0 |
| **W4 分类头（head 打包成 W4）** | head 从来不是 W4（`--weight-scope block` 明写"leaves patch/head FP32"），这是对可观测量做一次**全新的 4-bit PTQ**，不是 1e-7 relabel；且只值 14 µs/request |
| **AA 的 frozen-tile margin certificate**（用 tracer box 界证明 argmax 已定） | 代数上 K_t 项**恒等抵消**，判据退化为与图像/时刻无关的静态常量；在真实 head 权重上最优 margin = **−46.72**，1000 类中 0 类可证 —— 恒不触发 |
| AA 的 `score` 改 int16 | 部署路径 `emit_auxiliary_outputs=False`，`score` 根本不写；收益 0（应改为**不分配**那 24.9 MB） |
| cuSPARSELt 2:4 | 无 INT4；8-bit 要求 rows/cols/ld 为 32 的倍数（M=197 违反）；实测 4096³ 下比自家 b1 慢 6.1×；压缩布局 plan-specific，producer 无法直接写 |
| `mma.sp` **s8** | 1311 TOPS 与 dense s4 相同但有损，**被 dense s4 严格支配**，永久排除 |
| `.xor.popc` b1 变体 | 对三值激活代数上退化为同样的两次 and.popc，无收益 |
| 逐元素 index / event / P-N word / active-K 稀疏 builder | 实测全线更慢（FC2 t1: dense 0.0808 vs event 0.1758 / active-K 0.4248 ms） |
| 静态权重稀疏（zero/plane/2:4 skip） | W4 有 32.943% 零 code，但 0 个零输出行、0/165,888 空 plane tile、0/48 满足 2:4 的矩阵 |
| 2 B/neuron 状态（int12 V） | 实测 T4 75.00 → 46.88，T8 → 0.00 |
| after_attn tracer 打包成 2-bit | range 是 [−2,2] = 5 态 = 3 bit，2-bit 会静默截断一个状态 |
| 非融合 AA 路径的 attention_state 2-bit | `attention_neuron_kernel` 是 grid-stride，不同 CTA 会读改写同一个 packed byte（竞争） |

---

## 7. 执行顺序与 go/no-go

| # | 任务 | 度量 | go/no-go | 工期 |
|---|---|---|---|---|
| ~~**0**~~ | ~~精度门~~ | ~~各 rung top-1~~ | ✅ **已完成：fp16 不掉点（Δ 全在 ±2 SE 内），分支 A，目标线 = 1.1242 ms** | — |
| ~~**1**~~ | ~~契约修复：per-timestep logits~~ | ~~增量 µs~~ | ✅ **已完成：4 行逐位精确，成本 +1.2 ± 5.5 µs，320 tests pass**（锁频 / fairness_contract 仍待做）| — |
| ~~**2**~~ | ~~WS-1(e) bytes→time 标定~~ | ~~µs/MB~~ | ✅ **已完成：2.725 µs/MB = DRAM-rate 的 260%。WS-2 的字节论证应按 kernel 达成带宽反比折算，饥饿 kernel 要上修而不是下修** | — |
| **3** | WS-1(a)(b)(c)(d) 位精确废料清除 | launch 数；T4 wall | 🟡 **(a) 已完成**（−75 launch、+80 µs、逐位精确）。**(c) 已测并回退：int8 tracer 慢 +29 µs/step（负结果，fig17）**。(b)(d) 待做 | 3 天 |
| **4** | ncu 首次采集 | 分流点 | 🟡 **ncu 被 root 权限阻塞**（reboot 后 `RmProfilingAdminOnly=1`）。用 env-var 代理测得 AA kernel CTA-insensitive = bandwidth/latency-bound → **该 kernel WS-2 优先**。完整 ncu 仍需 root 跑 `scripts/reload_nvidia_profiling.sh` | 1 天 |
| **5** | WS-3(a) AA epilogue 全 8-warp 化 | `aa_row_fused` µs/call | 🟡 **warps=4 已测且被否**（更慢，见 §WS-3a）。epilogue syncthreads 重写仍待做，但 CTA 数不是瓶颈，预期收益下修 | 4 天 |
| **6** | **WS-3(c)** cp.async 双缓冲（移植 `src/bmma.cuh` 的 STAGES=2） | 四个 AW shape 的 µs/call | 位精确；预期 −80 µs/step | 3 天 |
| **7** | **WS-3(b)** 197-aware 几何：CTA_ROWS ∈ {16,32} 扫；producer grid 去掉全 padding CTA | proj/fc2 CTA 数 48 → ≥84；DyHT 有效 CTA 比 | 位精确 | 3 天 |
| **8** | **WS-2(a)** DyHT `previous_output` 消除 + `after_attn` membrane 消除 | −54 MB/step；logits 逐位相同 | 位精确 gate 必须通过。**注意 (c) 的教训:这两项删的是整条 load/store（数组整个消失），不是收窄访问，机制上仍成立;但预期收益按 transaction 记账下修,并必须 build-flip A/B 验证** | 3 天 |
| **9** | **中期复测 T1..T4** | 同协议 | **若 T1..T3 < 目标线即达成 C1**；若 T1..T4 也 < 目标线，主 claim 升级 | 0.5 天 |
| **10** | **WS-2(c)** 整数 canonical 合同 + int16 D | release gate 转绿；`diagnose_dense_bitpack_semantics` 0 flip；N=1000 T1–T4 top-1 | top-1 掉幅 < 0.5 点即 go；**必须在写 kernel 前先用 CPU/torch 仿真判据做一次精度预检** | 6 天 |
| ~~**11**~~ | ~~WS-2(d) V 位宽~~ | ~~N≥1000~~ | ✅ **已完成（修正 bug 后）：V 6-bit（±16,0.5θ）进 L2，T4 −1.2。逐位精确仍需 fp32 V 或 WS-2c** | — |
| **12** | **WS-3(d)** block megakernel | launch 175 → **< 15**/step | **只接受全图交错 A/B**；仓库已有两次隔离胜/全图败的记录 | 8 天 |
| **13** | **最终复测 + 基线自我攻击**：手写融合 integer QANN、MSB-ladder QANN 的 CPU 预检 | ms + top-1 | 拿到真实最坏情况对比数，写进论文 §诚实边界 | 5 天 |
| 14 | WS-4 s4（含 QANN 侧），仅当 1–13 完成 | AW GEMM µs | **对称实施后比值从 2.4× 扩到 4.0×**，只在 batch≥8 或 token 更多时才做 | — |
| 15 | WS-5 三个未决项：N≥1000 复核、队列内存开销、`mma.sp .s4` 真实粒度（pair-wise 4:8 vs 2:4） | 队列开销 < 收益的 1/3 | 论文机制章节所需，与延迟目标解耦 | — |

**关键分流点**：~~第 0 步~~（已裁定：281 µs/step）与~~第 4 步~~（已由 env-var 代理裁定）。
完整 ncu 仍建议在 root 可用时补齐三大 kernel 的 dram/occupancy/stall。

**本轮（07-24）后的排序修正**：int8-tracer 负结果（fig17）确立了「transaction+指令才是
计价货币,字节本身不是」。由此:
- **WS-2 的状态收窄类项目全部降级**——除非一次把 V+K 整套压过 75.5 MB L2 悬崖
  （驻留机制），零散收窄是负收益;
- **launch/指令消除类项目升级**：WS-1(d) fc_norm eager 链（~18 launch/step）、
  WS-1(b) qkv 死写（整条 store 指令）、WS-3(c) 双缓冲（隐藏暴露延迟）、
  WS-3(d) megakernel（launch 串行下界 153–209 µs/step）——这些删的是指令/launch,
  机制经 §WS-1(a)(e) 双重验证有效;
- **所有 kernel 级改动一律 build-flip A/B 验收**,profile 的 device-sum 与跨进程
  wall 不作数（本轮两次被其误导）。

**若第 9 步（中期复测）落在 T1..T3 > 目标线**：说明 WS-3 的实现开销压缩不达预期，此时应停止追字面目标，把交付收窄为 C2（anytime frontier）+ C3（非对称机制）+ C4（streaming），并把 §5.2 的表原样发表 —— 一个有测量支撑的负结果，比一个建立在 10.264 ms 稻草人上的正结果值钱得多。

---

## 7.5 持续推进战报(2026-07-24,每项均 bit-exact + build-flip/配对 A/B + 320 tests)

| 优化 | 配对收益 /T4 | 验证 |
|---|---:|---|
| #3a 残差 add 融进 DyHT producer(SNNBlock 传未求和对,−23 launch/step) | **+19.4 ± 1.5 µs** | 全模型逐位精确(3img×4步) |
| #3c qkv producer 死写(codes/tracer 由 cumulative 单源,kEmitAux 模板) | **+43.4 ± 1.2 µs** | emit_aux on/off 逐位一致 |
| #3b fc_norm 走 native producer(dense 模式;**最后一个 Python ST-BIF 消失**) | **+69.0 ± 1.6 µs** | 逐位精确;顺带修 reset gate bug(dense 槽位跨图未复位) |
| #2 AA epilogue 全 8-warp(w 与 w+4 分摊 column-tile 的 row_pair) | **+299 µs(build-flip ×4)** | 16 AA oracle 逐位 + 全模型门 |

| **WS-2(a) previous_output 消除**(由旧 cumulative 用同链重算 y_{t-1},数组整个删除) | **+800 µs(build-flip ×4:4.916/4.925 → 4.119/4.121)** | 全模型逐位精确;字节账只预测 60–90 µs,实际按 **transaction** 记账:该 kernel 每线程 ~8 次全局访问删 2 次,落在最大 starved 桶上 → 10× 于字节预测。transactions-currency 规则第三次强验证 |

| **P0-B dyht 两相 ILP 分组**(4 行一组:先批量独立 load 再逐行算,元素内 op 序不变) | **+80 µs(build-flip:4.126/4.130 → 4.048/4.048)** | 13 oracle 逐位;long_sb 处方直接命中 |
| ~~P0-A cp.async 双缓冲~~(**负结果,已回退**) | **−240~420 µs 更慢** | smem 40→64KB 把 FUSE 版驻留 CTA 2→1/SM;**2 个共驻 CTA 本来就是硬件层的跨 CTA 双缓冲**,intra-CTA 版本用驻留权换重叠 = 净亏。WS-3(c) 按原设计否决 |

| **P0-B 推广:FC1 + AA epilogue 两相分组**(AA 每 warp 4 row-pair 的 prev_av/V/K 批量 load) | **+605 µs(build-flip:4.049/4.049 → 3.440/3.444)** | 77 oracle 逐位;归因:**AA −137 µs/step(23.4→12.0 µs/call)**、FC1 −16、DyHT −24;device 1074→891 µs/step |

| **P1 几何:CTA_ROWS=32 设为 dense W4 默认**(warp 网格 4×2→2×4;proj 48→84、qkv 144→252 CTA;ceil-grid 免掉全空行块) | **+120 µs(env-flip:3.490/3.488 → 3.366/3.371)** | 5 shape 逐位 EXACT;M64/M128 保留为显式回退 |
| **稀疏审计→FC2 策略翻转:`native_aw_sparse_policy` 默认 always→never**(FC2 走 dense M32 kernel,FC1 producer 停发 fine 元数据) | **+80 µs/T4、+120 µs/T8(env-flip A/B/A/B:T4 min 3.364/3.367 vs 3.279/3.289;T8 含 profiled_t7_t8 三档全测,never 全胜)** | 44 tests(native_aw 等值 0.0 容差 + graph 契约);device 882.5→862.3 µs/step,与 wall 对账 ±1 µs。**机理**:reset 契约下 FC2 输入 2.14% 元素密度但零均匀散布,(M16,K256) fragment 占用 98.6%,fine kernel 的跳过从不触发,却放弃了 dense kernel 8 路 M16 权重复用;频率通道置换(98.5%)与 oracle 行聚类(97.9%)均救不回——**元素稀疏 ≠ 可跳结构**。sign_aware 保留 env 开关:DiffEncode 流式静态内容下 fragment 占用 47.2%,fine kernel 实测 8.5 vs 11.2 µs 反超 dense(传递函数微基准,设备自时间) |
| **P1 几何推广:FC1 FUSE 也切 CTA_ROWS=32**(epilogue 迭代数参数化 `CTA_ROWS/4`,平面写本就按全局行号+128 行块索引;smem 40→28KB,grid 192→336 CTA;padding 行保持覆盖——packed 平面是 FC2 的输入,零字每步必写) | **+100 µs(env-flip A/B/A/B:3.298/3.297 → 3.198/3.206 median)** | 316 tests 全绿(env=32);FC1 池 185.7→163.3 µs/step,device 862.3→838.9,与 wall 对账 ±6 µs;`BGEMM_W4A2_FC1_M_TILE=64` 为显式回退 |
| **WS-3(c) 复活(范围校正版):dense K 循环 cp.async 双缓冲**(两 stage 交替:发下一 K-tile 的 global→smem 拷贝、同时算当前 tile 的 BMMA;`wna2_stage_count` 把范围钉死在 **dense 非 FUSE**——全开版本的归因显示 dense 池 −43 µs/step 但 FC1-FUSE 池 +23 回退(96KB 双 CTA 无余量),FUSE 一律单缓冲后两头全拿) | **~−150 µs/T4(build-flip min:3.196/3.195 → 3.102/3.101;范围校正后 wall 3.047,sd 0.014)** | 316 tests ×2 build;dense 池 300.8→**255.9**、FC1 161.8 保持;device 838.9→**790.4 µs/step**。BMMA 顺序不变=构造性位精确。**当年 P0-A 负结果的正确解读不是"双缓冲无效",而是"驻留优先"——在不掏驻留的地方,intra-CTA 流水照样赚** |
| **DiffEncode 原生流式管线**(`SNNQViT.forward_stream_step` + 流式 graph:跨 replay 持久状态、累积 logits、每帧注入 conv(diff);`benchmark_nfs_streaming_native.py`) | **流式每帧 3.54–3.63 ms vs reset 模式 3.27 ms(RMW 代价:流式每步读改状态,reset 的 t0 是纯覆写);sign_aware 在稳态流式同样落败(+60~70 µs/帧)** | graph ≡ own-backend eager **位精确(max err 0.0,4 配置 ×3 帧)**;316 tests。**核心发现(负结果 #6):DiffEncode 的 fragment 稀疏是瞬态资产**——fc2 fragment 占用在所有 clip 上 11%→75%→100%(~20 帧),误差反馈死区(ε=1LSB)完全无效 → 机理是 attention 全局混合把欠阈电荷洒到全部 token 的下游神经元,积到阈值后到处放电(240fps 下半衰期 ~66ms),与输入噪声无关。稳态占用回到 reset 契约的均匀散射。**结论:等步数流式的 wall 论据为负;DiffEncode 的真实资产是免费精度(全 6 clip ≥ reset)与步数削减(本轮范围外)** |

**T1..T8 轨迹(graph 回放,GPU5,40 reps/横程,含 FC2 策略翻转 + FC1 CTA32 + dense 双缓冲)**:
T1 0.823→**0.677**,T2→**1.517**,T3 3.882→**2.229**,T4 5.409→**3.022**(**−44.1%**),
T8 11.447→**6.209 ms**。对 1.124 ms 公平线:T4 差距 **2.69×**;
**T2(60.5%)在 1.52 ms,距公平线 0.39 ms;T3(73.0%)在 2.23 ms**。
fig18 已按每步优化后刷新。#2 的 −75 µs/step 精确验证了 fig14 的机理:
杠杆是 **CTA 内 warp 级并发 transaction**,不是 CTA 数,也不是字节。

## 8. 本轮新增产物

| 文件 | 内容 |
|---|---|
| [`src/mma_sp_rate.cu`](../src/mma_sp_rate.cu) | Ada 2:4 稀疏张量核发射率实测（s8/s4/f16 dense vs sparse + b1） |
| [`src/timestep_floor.cu`](../src/timestep_floor.cu) | per-timestep 内存下界与 L2 容量悬崖实测 |
| [`scripts/benchmark_fair_qann_baseline.py`](../scripts/benchmark_fair_qann_baseline.py) | 公平 QANN baseline 阶梯（eager→graph→compile + GEMM 阶梯） |
| [`scripts/eval_fair_qann_baseline_accuracy.py`](../scripts/eval_fair_qann_baseline_accuracy.py) | **baseline 精度门**（裁定目标线；单侧检验 + 二项标准误） |
| [`scripts/profile_spike_structure.py`](../scripts/profile_spike_structure.py) | 逐 timestep spike 结构（密度/行静默/N:M 占用/延后代价） |
| [`scripts/eval_qann_24_pruning.py`](../scripts/eval_qann_24_pruning.py) | dense QANN 在 N:4 激活剪枝下的精度代价（非对称性证据） |
| [`scripts/eval_snn_charge_deferred_24.py`](../scripts/eval_snn_charge_deferred_24.py) | charge-deferred N:M 端到端验证（backlog 收敛 + 逐 t accuracy） |
| `eval_snn_state_precision.py`(已随作废结论归档至 ~/binary_neuron_attic/scripts/) | ST-BIF 状态位宽消融（含 V/θ 实测范围 [−1074, +877]） |
| [`scripts/benchmark_aa_aux_bytes_calibration.py`](../scripts/benchmark_aa_aux_bytes_calibration.py) | **bytes→time 标定**（配对交错 A/B，2.725 µs/MB） |
| [`scripts/validate_per_timestep_logit_egress.py`](../scripts/validate_per_timestep_logit_egress.py) | **per-timestep logits 契约验证**（逐位精确 + 成本门） |
| [`scripts/profile_snn_kernel_bound.py`](../scripts/profile_snn_kernel_bound.py) | **AA kernel boundedness**（ncu 的 env-var 代理，AA warp 扫描） |
| [`scripts/eval_snn_v_range_vs_resolution.py`](../scripts/eval_snn_v_range_vs_resolution.py) | **V 范围/分辨率拆分**（含 N=1000 --confirm；已修 double-normalization bug） |
| [`scripts/measure_qann_quantizer_input_range.py`](../scripts/measure_qann_quantizer_input_range.py) | 真实 QANN 量化器输入 x/s 范围（坐实 V 范围 bug；max=45.2） |
| [`scripts/plot_t4_plan_figures.py`](../scripts/plot_t4_plan_figures.py) | 全部 17 张图（palette 经 dataviz validator 校验） |
| [`scripts/plot_current_frontier.py`](../scripts/plot_current_frontier.py) | 当前局势 frontier 图（house style + 战区 inset） |
| [`results/graph_replay_t1_t8_current.json`](../results/graph_replay_t1_t8_current.json) | 当前 build T1..T8 graph 回放 wall（GPU5, 40 reps/horizon） |
| [`scripts/benchmark_nfs_streaming.py`](../scripts/benchmark_nfs_streaming.py) | **NfS 240fps 三设置流式实验**（QANN / SNN-reset / SNN no-reset DiffEncode；per-frame wall + per-step 稀疏度 + QANN 裁判） |
| [`results/nfs_streaming.json`](../results/nfs_streaming.json) | 6 clip 结果：diff 稳态零率 84–94%，**no-reset 对每帧 QANN 一致率 ≥ reset 版全部 6 clip**（电荷守恒 = 免费精度）；静态镜头整 token 静默 51–57% 且 24 层存活 |
| [`results/profiles/stepwise-t4-densefc2.json`](../results/profiles/stepwise-t4-densefc2.json) | FC2 策略翻转后归因（device 862.3 µs/step；wna2_fine 从 profile 消失） |
| [`results/figures/`](../results/figures/) | fig1–fig18 PNG |
| scratchpad `tracer_ab/` | int8-tracer build-flip A/B 的两套源文件快照（fp32 为现行版本） |

## 9. 对上一版文档的纠正

−1. **"字节"不是 latency-bound kernel 的计价货币（int8 tracer 负结果，fig17）。**
   把三处 fp32 tracer 收窄到 int8（值等价、320 测试全过）后,build-flip A/B 实测
   **慢 +29 µs/step**。机理:transaction 数不变、依赖链多了 cvt。由此修正 WS-2 的
   记账规则:dtype 收窄只有跨过 L2 驻留悬崖才有收益;WS-2(d) 的 6-bit V 收益全部
   来自 72 MB 进 L2 的驻留效应,**必须整套状态一起收窄,半程收窄倒贴**。
   （§WS-1(e) 的 2.6 µs/MB 校准仍成立——那删的是整段指令+字节,不只是字节。）

0. **V 位宽是 ~6-bit，进得了 L2（用户两次追问触发，第二次揪出一个 bug）。**
   走了三步：(i) 上一版"V 至少 16 bit、余量 1.4×"——混测范围/分辨率 + 按 T8 判；
   (ii) 中间版"V 10-bit、84 MB、3.2×"——仍带一个 **double-normalization bug**
   （`v_state` 已是 V/θ，我又除了一次 θ，把范围夸大 24× 到 ±1074）；
   (iii) **修正版（本版）**：直接在 `v_state` 上量，真实范围 ±65（96.9%<16），
   **V 6-bit（±16, quantum 0.5θ）= 72 MB = 进 L2，T4 −1.2，余量 ~4.7×**。
   用 `measure_qann_quantizer_input_range.py` 在真实 QANN 上直接量到 x/s max=45.2 坐实。
   6-level 约束 K（3 bit），**V 也是 6-bit 级别——用户的直觉对了**。

1. **饱和不丢 charge。** 上一版写"多余 charge 被丢弃"是错的：`V` 从不被 clip，charge 留在 V 里
   （这正是 V/θ 漂移到 [−1074, +877] 的原因）。正确表述见 §2 规则 3：饱和对 **membrane 消除无害**，
   对 **charge 延后有害**。
2. **s4 指令切换不是优势，是劣势。** 上一版把 W3（b1→s4）列为 2× 收益。QANN 同样可以走 s4，
   对称实施后算术比值从 2.4× **扩大**到 4.0×（§WS-4）。已降级到最后做。
3. **加 CTA 不能加速 AA kernel（推翻 WS-3a 的 env-var 预期）。** 工作流预测
   `fused_aa_warps=4`（156→312 CTA）是免费的赢；实测它反而更慢，说明该 kernel
   bandwidth/latency-bound。这也和下一条一致：它饥饿是因为带宽，不是因为 CTA 不够。
4. **bytes→时间不是统一按 DRAM peak 折算。** 本文 §WS-2 末原判「AA(191 GB/s) 几乎不换」，
   实测相反：**饥饿 kernel 的字节值 2.6× DRAM-rate 价**（fig13）。折算率应按每个 kernel
   的达成带宽反比取，饥饿的要**上修**。
5. **T1..T4 现状是 5.533 ms 而非 7.443 ms。** 上一版引用的 `stepwise-t4-best-current-gpu0.json`
   比同配置的 gpu3/gpu5 慢 20–45%，是跨卡差异不是真实基准。且 crossover 实际在 **T2** 就失守，不是 T3。
