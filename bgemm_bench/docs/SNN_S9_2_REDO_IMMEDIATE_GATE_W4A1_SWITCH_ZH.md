# S9.2：Tag/Gate 后单次状态更新与 W4A1 Switching

## 1. 结论

用户指出的问题是正确的：`voltage/tracer update` 本来就是每个神经元步骤必须执行的
操作，不能把 S9.2 的 retained update 全部算成新增开销。真正应该比较的是：

```text
S9:
candidate firing -> 一次正常 state update -> minority rollback（额外 RMW）

正确的 S9.2:
candidate firing -> tag/gate -> 一次正常 gated state update
```

本次已经实现第二种语义。FC1 在共享内存中完成 candidate、tag 和 gate，然后只对
`voltage/tracer` 做一次连续全局写回；FC2 不再读取或修改神经元状态，也不存在
rollback、retained sparse commit 或 timestep 末尾补提交。

实现经过四个连续 timestep 的算子级对照，FC2 输出、最终 FP16 `voltage` 和 INT8
`tracer` 与严格 rollback 参考逐项一致。相关 S9/W4A1 测试结果为：

```text
14 passed, 37 deselected
```

但是，RTX 4090 上该实现仍是端到端负优化。原因已经从“第二次离散 state RMW”转移为
“为了在 update 前得到完整 M16xK256 tag，FC1 必须使用很宽的 N256 CTA”。正式结果：

| Horizon | S7.2 | S9 | 新 S9.2 | S9.2 相对 S7.2 |
|---:|---:|---:|---:|---:|
| T1 | 0.469473 ms | 0.473109 ms | 0.548979 ms | 慢 79.506 us / 16.94% |
| T2 | 1.032063 ms | 1.044367 ms | 1.193222 ms | 慢 161.159 us / 15.62% |
| T8 | 4.504931 ms | 4.539349 ms | 5.169244 ms | 慢 664.313 us / 14.75% |

因此，这一版本证明了“单次 update、无 rollback”语义可以正确实现，但当前 N256
producer 不应替换 S7.2/S9 的默认高性能路径。它由
`BGEMM_S9_FC1_GATED_COMMIT=1` 显式启用。

## 2. 状态语义

FC1 先计算尚未修改 recurrent state 的候选发放：

$$
V_{acc}=V_t+\Delta I_t,
$$

$$
s_{candidate}=f(V_{acc},T_t).
$$

M16xK256 内统计正负 candidate 数量后得到统一 tag：

$$
tag =
\begin{cases}
00, & n_{pos}+n_{neg}=0, \\
01, & 0<n_{pos}+n_{neg}<512 \land n_{pos}\ge n_{neg}, \\
10, & 0<n_{pos}+n_{neg}<512 \land n_{pos}<n_{neg}, \\
11, & n_{pos}+n_{neg}\ge512.
\end{cases}
$$

然后对 candidate 做 gate：

$$
s_{gated}=g(tag,s_{candidate}),
$$

最后只执行一次正常状态更新：

$$
V_{t+1}=V_{acc}-s_{gated},
$$

$$
T_{t+1}=T_t+s_{gated}.
$$

这里没有先写 `V_acc-s_candidate` 再恢复，也没有先写 `V_acc` 再由 FC2 提交 retained
spike。FC2 activation 与 recurrent state 使用完全相同的 `s_gated`。

## 3. FC1 Producer 实现

### 3.1 为什么 CTA 必须覆盖 N256

tag 的逻辑域是 M16xK256。原 S7.2 FC1 使用 M32xN64，一个 tag 需要四个独立 CTA
贡献计数。CUDA 普通 CTA 之间没有 grid barrier；如果 state update 必须发生在 tag
之后，单个 CTA 就必须持有完整 K256，或者增加第二个 kernel。

最终采用 M32xN256、16 warps：

- 一个 CTA 同时拥有两个独立 M16xK256 tag block；
- `warp_m` 选择两个 M16 行块之一；
- `warp_n` 选择 K256 内八个连续 K32 word 之一；
- 每个 warp 负责一个 M16xK32 区域；
- 两个 M16 复用同一份 W4 weight tile。

### 3.2 CTA 内执行阶段

1. W4A2 BMMA 计算 FC1，并把 fragment transpose 成 row-major FP16 `input_delta`。
2. 读取旧 FP16 voltage 和 INT8 tracer，计算 `V_acc` 与 candidate spike。
3. 在 shared memory 暂存 `V_acc`、旧 tracer 和 candidate P/N bit word。
4. 16 个 warp 分成两组，各自 reduce 一个 M16xK256 的 P/N popcount。
5. 生成两个 tag，在 CTA 内 gate candidate P/N。
6. 连续写回一次 `V_acc-s_gated` 和 `T+s_gated`。
7. 直接写出 gated P/N packed activation，供 FC2 使用。

动态 shared-memory 组成是：

| 内容 | 大小 |
|---|---:|
| W4A2 activation/weight stage | 68 KiB |
| row-major FP16 `V_acc` | 16 KiB |
| candidate P/N words | 2 KiB |
| old INT8 tracer | 8 KiB |
| 合计 | 94 KiB |

编译后 steady kernel 使用 124 registers/thread、无 local-memory spill。CTA 有 512
threads，shared memory 和寄存器都使其每个 SM 最多驻留一个 CTA。

## 4. FC2 Consumer

FC2 保留已优化的 M32xN64 K256 pipeline，但不再传入 `voltage/tracer`：

| tag | activation | Tensor Core 路径 | state 操作 |
|---|---|---|---|
| `00` | 不读取 P/N | skip | 无 |
| `01` | 只读取 P | W4A1 positive | 无 |
| `10` | 只读取 N | W4A1 negative | 无 |
| `11` | 读取 P/N | W4A2 fallback | 无 |

W4A1 只减少 activation plane 和相应 BMMA；W4 的四个 weight bit-plane 仍然必须读取。

## 5. 正确性

算子测试连续执行四个 timestep，并比较：

- 新 producer 的 tag 与严格 rollback tag 的低两位；
- state-free FC2 输出与严格 rollback FC2 输出；
- 最终 FP16 voltage；
- 最终 INT8 tracer。

这些结果均 bit-exact。ImageNet 固定 1000-image 子集的端到端精度为：

| Timestep | S7.2 | S9 | 新 S9.2 |
|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 70.5% |
| T2 | 75.0% | 74.2% | 74.2% |
| T3 | 76.2% | 75.9% | 75.5% |
| T4 | 77.9% | 76.8% | 75.9% |
| T5 | 77.6% | 77.7% | 76.8% |
| T6 | 78.0% | 77.8% | 78.0% |
| T7 | 78.6% | 78.3% | 77.9% |
| T8 | 78.0% | 78.4% | 77.9% |

S9 与 S9.2 的小差异来自 FP16 运算次序。严格 rollback 计算
`(V_acc-s_candidate)+s_suppressed`，新路径直接计算 `V_acc-s_gated`；数学等价，但
FP16 的中间舍入不保证 bit-exact。新路径内部 candidate、gate、state update 是自洽的。

## 6. Latency Breakdown

T2 profile 将两个 timestep 内 12 层 FC1 分为 T1 初始化专化和 steady 专化：

| 组 | S7.2 | 新 S9.2 | 增量 |
|---|---:|---:|---:|
| T1 FC1 producer | 89.211 us | 170.856 us | +81.645 us |
| steady FC1 producer | 128.501 us | 226.303 us | +97.802 us |
| FC2 consumer | 152.349 us | 146.366 us | -5.983 us |
| 三项合计 | 370.061 us | 543.525 us | +173.464 us |
| graph device total | 1054.922 us | 1227.560 us | +172.638 us |

这说明第二次 state RMW 确实被删除了，FC2 也真实变快；端到端负优化全部来自宽 FC1
producer。

## 7. 为什么宽 Producer 更慢

### 7.1 Grid 不能吃满 RTX 4090

ViT-B FC1 的 padded shape 是 M256xN3072。M32xN256 grid 为：

$$
\frac{256}{32}\times\frac{3072}{256}=8\times12=96\ \mathrm{CTA}.
$$

RTX 4090 有 128 个 SM，而该 kernel 每个 SM 只能驻留一个 CTA。因此单层 FC1 只有
75% 的 SM 得到工作，且没有第二波 CTA 用来隐藏长尾。

### 7.2 资源占用过高

每个 CTA 使用约 94 KiB dynamic shared memory、512 threads，以及 steady 路径 124
registers/thread。相比 S7.2 的 M32xN64，N256 把四份输出列合并到一个 CTA，换来了
CTA 内 tag barrier，却显著降低 occupancy、调度并行度和 latency hiding。

### 7.3 Tag 的同步域与最快 GEMM tile 不一致

最快 FC1 tile 是为 Tensor Core 吞吐、weight reuse 和多 CTA/SM 选择的 M32xN64；调度
算法要求的同步域却是 M16xK256。为了在 update 前得到 exact tag，必须在以下代价中
选择一个：

- 宽 N256 CTA：当前实现，FC1 变慢；
- 第二个 dense gate/update kernel：额外 launch，并再次扫描全部 FC1 state；
- CTA 间全局同步/last-CTA：需要 fence、原子计数和长尾，历史实测更慢；
- 改小 tag 域：性能可能更好，但改变论文算法和 accuracy，不属于等价优化。

因此，“state update 本身是必需操作”完全成立；当前负优化不是 update 重复，而是为
确保 update 发生在 exact tag 之后所付出的 producer 同步与 tile-geometry 代价。

## 8. 优化轨迹

| 版本 | 核心设计 | T1 penalty | T2 penalty | T8 penalty | 结论 |
|---|---|---:|---:|---:|---|
| 旧即时 S9.2 | M32xN64 FC1 + FC2 稀疏 retained RMW | 约 20 us | 约 38 us | 约 118 us | 语义正确，但 state 写两阶段 |
| 首版单写回 | M16xN256 FC1，8 warps | 163.396 us | 397.984 us | 1636.012 us | 丢失两个 M16 的 weight reuse |
| 最终单写回 | M32xN256 FC1，16 warps | 79.506 us | 161.159 us | 664.313 us | 快约 2 倍，仍受 occupancy 限制 |

最终保留 M32xN256 实现作为功能正确的 S9.2 gated-commit 实验路径，但不默认启用。

## 9. Artifact

主要代码：

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu`；
- `bgemm_bench/deploy_runtime.py`；
- `bgemm_bench/tests/test_native_w4.py`；
- `bgemm_bench/scripts/benchmark_snn_s7_2_s9_s9_2.py`；
- `bgemm_bench/scripts/profile_stepwise_cuda_graph.py`。

数据：

- 正式 200-image latency：`bgemm_bench/results/snn_s9_2_fc1_gated_commit_m32n256_formal_gpu0_200img_20260810.json`；
- 1000-image accuracy：`bgemm_bench/results/snn_s9_2_fc1_gated_commit_m32n256_accuracy1000_gpu0_20260810.json`；
- T2 kernel profile：`bgemm_bench/results/profiles/s9_2_fc1_gated_commit_m32n256_t2_profile_gpu0.json`；
- 被淘汰的 M16xN256 smoke：`bgemm_bench/results/snn_s9_2_fc1_gated_commit_smoke_gpu0.json`。
