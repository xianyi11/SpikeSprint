# S8.3 M32×N64 Four-Tile Union 优化实验计划与实现报告

本次优化正式命名为 **S8.3**。继续采用第一种“单一 union 数据流”方案，但默认分块改为与 fused FC1 完全一致的 `M32×N64`，如果效果不好你也可以尝试`M32×N32`和`M16×N64`的分块：一个 CTA 同时处理四个 M8 activation tile，并显式建立 CTA-local shared weight cache，使同一个 union K64 weight 工作集只从 global memory 构造一次，再由四个 M8 tile 共同消费。不会拆成 common/upper-only/lower-only 多条流，也不引入 timestep、layer 或 block 特殊调度。

> 最终结论（2026-08-10）：实现已经完成并通过逐 bit 正确性验证，但没有
> 通过延迟门禁，因此正式名称为 **S8.3-M32Union experimental**，不能替换
> S7.2。最终 T1 为 `0.520096 ms`，S7.2 为 `0.481817 ms`；S8.3 慢
> `38.279 us`。主要原因不是 DRAM 带宽，而是 four-tile union 将
> activation/MMA 工作放大、84 CTA 无法铺满 128 SM，以及三次 CTA 同步与
> irregular gather 的 scoreboard 等待。

## 1. 当前基线

所有结果必须用同一 checkpoint、输入、GPU、计时协议重新测量，禁止混用 FixedHorizon CUDA Event 与 Device-Tail wall time。

| 版本 | T1 latency | T8 latency | Producer | FC2 consumer |
|---|---:|---:|---:|---:|
| S7.2 | 0.478540 ms | 4.582975 ms | 87.860 μs | 76.577 μs |
| 当前 S8 Row-Slab | 0.501199 ms | 4.660131 ms | 99.005 μs | 83.919 μs |

当前 S8 FC2 的主要开销：

| 阶段 | T1 十二层合计 |
|---|---:|
| metadata/entry load | 9.723 μs |
| 动态 W4 gather | 35.596 μs |
| activation fragment | 6.848 μs |
| W4 fragment 构造 | 22.416 μs |
| MMA + tile sync | 2.261 μs |
| FP16 epilogue | 7.075 μs |

真正需要解决的是：

$$
T_{\text{gather}}+T_{\text{weight-fragment}}
=58.012\ \mu s
$$

而不是继续压缩仅占约 2.3 μs 的 Tensor Core 指令时间。

## 2. 优化目标

### 最低验收目标

- S8.3 的 T1 必须稳定快于当前 S8。
- T1 最终必须不慢于 S7.2 的 `0.478540 ms`。
- T2、T8 不允许相对 S7.2 出现超过 1% 的回退。
- 新旧 checkpoint 共用同一套 kernel，不允许 checkpoint-specific 分支。
- T1–T8 中间 INT32 accumulator 与 S7.2 数学等价。
- ImageNet 50k Top-1 与 S7.2 保持一致。

### 目标值

| 部件 | 当前 S8 | 目标 |
|---|---:|---:|
| Producer | 99.005 μs | ≤82 μs |
| FC2 consumer | 83.919 μs | ≤55 μs |
| Producer + FC2 | 182.924 μs | ≤137 μs |
| gather + weight fragment | 58.012 μs | ≤30 μs |
| T1 端到端 | 0.501199 ms | ≤0.455 ms |
| T8 端到端 | 4.660131 ms | ≤4.423 ms |

延伸目标为 T1 达到 `0.445 ms` 左右，但这不作为第一轮实现的硬性要求。

## 3. M32 Four-Tile Union 数据结构

一个 M32 CTA 包含四个 M8 activation tile。对第 $i$ 个 M8 tile 定义：

$$
S_i=\text{第 }i\text{ 个 M8 tile 的非零 K 集合},\qquad i\in\{0,1,2,3\}
$$

Producer 直接生成一个四路 union：

$$
U_{32}=S_0\cup S_1\cup S_2\cup S_3
$$

每个 union entry 必须保存一个原始 K 坐标，以及四个 M8 tile 的 P/N mask。S8.3 默认使用 SoA：

```text
k_index[entry] : uint16
    bits 0..11 : original K_index

mask_pack[entry] : uint64
    bits  0.. 7 : positive_mask_0
    bits  8..15 : negative_mask_0
    bits 16..23 : positive_mask_1
    bits 24..31 : negative_mask_1
    bits 32..39 : positive_mask_2
    bits 40..47 : negative_mask_2
    bits 48..55 : positive_mask_3
    bits 56..63 : negative_mask_3
```

其逻辑 metadata 为 10 B/entry。调试阶段可以保留 16-byte aligned AoS 作为正确性参考，但不能默认部署，因为 16 B/entry 会吞掉大部分 weight 复用收益。

不要求 K 排序。只要 `K_index`、四组 activation mask 和该 slot 的 weight cache 使用相同映射，整数累加结果就是正确的。每个 K64 page 额外保存四位 `has_tile[0..3]`，供 CTA-uniform 的整页单侧跳过使用。

## 4. 理论收益与风险

对每个原始 K，令 $c_k$ 表示四个 M8 tile 中有多少个 tile 在该 K 上非零：

$$
c_k\in\{1,2,3,4\}
$$

当前 S8 的逻辑 weight 工作量为：

$$
O=\sum_{k\in U_{32}}c_k
$$

S8.3 的逻辑 weight 工作量为：

$$
U=|U_{32}|
$$

因此理论 weight 节省比例为：

$$
1-\frac{U}{O}
$$

已有两个 T1 快照分别得到：

$$
\frac{47,313}{84,176}=56.21\%
$$

以及：

$$
\frac{45,632}{84,658}=53.90\%
$$

也就是说，在 K64 padding 之前，M32 four-tile union 可将逻辑 weight gather/fragment 工作量减少约 43.8%–46.1%。S8.3 必须重新在完全相同输入和计时协议下统计真实 padded ratio，不能直接把这两个历史快照当成最终结果。

如果每个 union K 都无条件计算四个 M8 tile，则 activation fragment 与 MMA 工作比例变成：

$$
r_A=\frac{4U}{O}\approx2.16\sim2.25
$$

即 activation/MMA 可能增加到当前 S8 的约 2.2 倍。另一方面，SoA metadata 相对当前 4-byte M8 entry 的逻辑字节比例为：

$$
r_{meta}=\frac{10U}{4O}=2.5\frac{U}{O}\approx1.35\sim1.41
$$

因此 metadata 预计增加约 35%–41%。使用 16-byte AoS 时该比例会达到约 2.16–2.25，不能作为最终格式。

按中心值 $U/O\approx0.54$ 粗略估算：

- gather + weight fragment：`58.012 μs → 约 31.3 μs`，节省约 26.7 μs；
- activation fragment + MMA：`9.109 μs → 约 19.7 μs`，增加约 10.6 μs；
- metadata：`9.723 μs → 约 13.1 μs`，增加约 3.4 μs；
- 在不考虑 pipeline 和 occupancy 变化时，FC2 约为 71 μs，理论净节省约 13 μs。

所以 M32×N64 的四 tile cache 复用比原 M16 Pair-Union 更有潜力，但仍不能只看逻辑 weight 减少量。最终是否成功取决于 K64 padding、84 个 CTA 的并行度、四组 accumulator 的寄存器压力，以及 shared weight cache 是否真正减少 global transaction 和手工 fragment 指令。

## 5. 优化部件

### A. 精确统计 M32 Four-Tile Union 特征

首先新增统计，不改计算：

- 每层、每 timestep 的 $|S_0|$、$|S_1|$、$|S_2|$、$|S_3|$ 和 $|U_{32}|$；
- K multiplicity 直方图：

$$
C_j=|\{k:c_k=j\}|,\qquad j\in\{1,2,3,4\}
$$

- 当前 S8 的独立 M8 K64 padding，以及 S8.3 M32-Union 的 K64 padding；
- 每个 K64 page 的四位 `has_tile[0..3]` 分布；
- 实际 weight 工作比例；
- Four-Tile Union metadata 字节数；
- 每个 union entry 被一个、两个、三个或四个 M8 tile 使用的比例；
- 理论 weight 字节、实际 global transaction、L1/L2/DRAM 读取字节之间的差异；
- 分别统计 T1、T2、T8 及全部 T1–T8。

必须使用 S8.3 实际 consumer 输入生成统计，不能用其他图片、其他计时协议或未 padding 的历史数字代替正式结果。

### B. 融合 M32-Union producer

FC1 与 S8.3 都使用 `M32×N64` 分块，因此一个 fused `FC1 + ST-BIF + pack` CTA 已经拥有四个相邻 M8 tile。Producer 直接完成：

1. 同时取得四个 M8 tile 的八个 P/N mask。
2. 计算：

$$
valid=(P_0|N_0|P_1|N_1|P_2|N_2|P_3|N_3)\ne 0
$$

3. 使用 warp ballot 和 prefix-popcount 压缩有效 K。
4. 每个 producer CTA 对一个 M32 row 只进行一次批量空间预留，不能每个 entry 做一次 atomic。
5. 分别连续写入 `uint16 k_index[]` 与 `uint64 mask_pack[]`。
6. 对每个 K64 page 生成四位 `has_tile`。
7. 直接写入 S8.3 M32-Union Row-Slab。
8. 对最后一个 M32 row 中超出 M=197 的 27 个 token 强制写零 mask。
9. 不增加独立 CSR builder、merge 或 sorting kernel。

需要特别测试 atomic contention，因为 row 数量从 25 个 M8 row 减少到 7 个 M32 row，单个 row 上可能聚集更多 producer CTA。FC1/S8.3 分块一致的收益必须体现在减少 pack、跨 CTA 合并和中间 metadata 写回上，而不能只停留在代码结构一致。

### C. `M32×N64` FC2 consumer

主要 CTA 映射：

- 一个 CTA 处理四个相邻 M8，即 M32；
- 一个 CTA 处理 N64；
- grid 为：

$$
\left\lceil\frac{197}{32}\right\rceil
\times
\left\lceil\frac{768}{64}\right\rceil
=7\times12=84\ \text{CTA}
$$

S8.3 默认采用 8 warp/CTA：

- N64 划分为四个 N16 warp group；
- 每个 N16 warp group 使用两个 warp；
- 第一个 warp 处理 M8 tile 0/1，第二个 warp 处理 M8 tile 2/3；
- 每个 warp 维护两组 accumulator；
- W4 K64 工作集只从 global memory gather 一次并写入 CTA-local shared cache；
- 同一 N16 的两个 warp 从相同 shared weight cache 取 fragment，从而让四个 M8 tile 复用同一份 global/shared weight 工作集。

同时实现一个 4 warp/CTA 消融版本：每个 warp 负责 N16 和全部四个 M8 tile，使同一个寄存器 weight fragment 复用四次。该版本 global/shared 复用最强，但每个线程需要四组 accumulator，串行 MMA 更多，寄存器 spill 和低 warp 并行度风险更高，因此不是默认路径。

每个 K64 page 的默认执行顺序为：

1. cooperative load union metadata；
2. 根据原始 K 坐标将 N64 W4 工作集 gather 一次到 shared weight cache；
3. 将 shared weight 数据转换为 `mma.sync.m16n8k64` 可消费的 fragment；
4. 每个 warp 构造自己负责的两个 M8 activation fragment；
5. 对两个 M8 tile 分别执行 MMA；
6. 在双缓冲版本中，同时预取下一 K64 page。

这里所说的“四 tile 共用 cache”必须由 shared-memory transaction 和 global-load 计数证明，不能仅依据 L1 hit rate 推断。8 warp 默认版本会在两个 warp 中各自持有一份寄存器 weight fragment，但 global gather 和 CTA shared cache 只构造一次。

### D. Weight gather 与 fragment 路径

依次做消融，不能一次性叠加：

1. **当前 S8 weight layout + M32-Union**

   只测量 four-tile union 与 shared weight cache 本身的收益。

2. **FC2 专用 K-major/N64 W4 预排布**

   让同一原始 K 对应的 N64 W4 数据尽可能连续读取。部署时只保留最快的 weight layout，避免永久保存两份权重。

3. **MMA-friendly shared layout**

   `cp.async` 写入时直接落到 Tensor Core 消费需要的 crosswise/shared 布局，减少单独 shared transpose 和手工 weight fragment 拼装。

4. **向量化装载**

   尽可能将当前多个 4-byte transaction 合并为 8-byte 或 16-byte transaction。只有对齐、安全且 Nsight Compute 显示指令数下降时保留。

5. **K64 双缓冲**

   使用两个 shared buffer：

```text
计算 page i
    同时加载 page i+1
wait_group
交换 buffer
```

必须检查增加的 shared memory 和 register 是否造成 occupancy 或 active CTA 数下降。

### E. Page-level tile 跳过

Producer 为每个 union K64 page 生成四位 CTA-uniform metadata：

```text
has_tile_0
has_tile_1
has_tile_2
has_tile_3
```

若整个 page 的某个 M8 tile mask 都为零，则跳过该 tile 的 activation fragment 与 MMA。

这是统一主循环中的 CTA-uniform page 级跳过，不是多流调度。只有在 T1、T2、T8 都有稳定正收益时才保留；如果大多数 page 的四个 tile 都有效，则删除该判断。

### F. Epilogue 与资源控制

- 四个 M8 tile 在同一 CTA 内完成向量化 FP16 epilogue，不能拆成四个额外 kernel。
- 保持 FP16 scale、bias 和输出。
- 禁止 accumulator spill 到 local memory。
- 记录 `ptxas` register/shared-memory 使用量。
- 默认 8 warp 版本每个线程只维护两组 accumulator；4 warp 消融版本维护四组 accumulator。
- 资源上应至少允许 2 个 CTA/SM 驻留，且不能出现 local-memory spill。
- `M32×N64` 每层只有 84 个 CTA，低于 RTX 4090 的 128 个 SM，因此第一 wave 最多覆盖 65.6% 的 SM。必须单独报告 active-SM 比例和 grid underfill，不能用 achieved occupancy 掩盖网格并行度不足。
- 增加 `M32×N32`、168 CTA 的诊断实验，用于量化 grid underfill 的代价；它不是 S8.3 默认配置，也不能未经报告直接替换 `M32×N64`。
- `launch_bounds` 只能在实测寄存器和 occupancy 后确定，不能预先强制限制导致 spill。

## 6. 实验与消融顺序

| 编号 | 实验内容 | 目的 |
|---|---|---|
| S8.3-A0 | S7.2 | 冻结 dense sparse-format 前基线 |
| S8.3-A1 | 当前最终 S8 Row-Slab | 冻结现有稀疏基线 |
| S8.3-A2 | 离线 M32-Union + M32N64 consumer | 隔离 four-tile consumer 收益 |
| S8.3-A3 | 融合 M32-Union producer | 测量 producer 代价 |
| S8.3-A4 | 8 warp 与 4 warp CTA | 比较 cache 复用、寄存器和并行度 |
| S8.3-A5 | 10-byte SoA 与 16-byte AoS | 选择 metadata 布局 |
| S8.3-A6 | K-major/prepacked weight layout | 降低动态 gather transaction |
| S8.3-A7 | shared crosswise/direct fragment | 删除手工 fragment 构造 |
| S8.3-A8 | K64 双缓冲 | 隐藏 gather 延迟 |
| S8.3-A9 | page-level tile skip | 减少无效 activation/MMA |
| S8.3-A10 | M32N32 诊断 | 量化 84 CTA grid underfill，不作为默认版本 |
| S8.3-AF | 最佳正收益组合 | 完整正确性和端到端测试 |

每个实验只保留满足以下条件的修改：

- kernel 稳定减少至少 1 μs，或端到端稳定减少至少 0.5%；
- 多次运行的置信区间不与基线完全重叠；
- T1、T2、T8 至少两个点为正收益，另一个不能明显回退；
- 无正确性、寄存器 spill 或 occupancy 回归；
- 实际 padded weight slot 比例和 global transaction 必须下降；只减少逻辑 entry、但没有降低实际 transaction 的版本不计为有效 cache 优化。

## 7. Profiling 要求

每个版本都必须提供：

- producer 与 FC2 CUDA Event latency；
- metadata、weight gather、activation fragment、weight fragment、MMA、epilogue 分阶段 latency；
- register/thread、shared memory/CTA、active CTA/SM；
- 84 CTA 的实际 SM 覆盖率、waves/SM 和 kernel tail；
- achieved occupancy；
- warp long-scoreboard、barrier、not-selected stall；
- L1/L2/DRAM 实际读取字节；
- global/shared load transaction 数量；
- 每个 union K64 page 的 global weight 构造次数，以及被四个 M8 tile 消费的次数；
- Tensor Core 指令数量；
- K64 page 数量和 padding 比例。

运行方式：

- 同一进程中交替运行 S7.2、旧 S8、S8.3，减少温度和频率漂移；
- 至少 200 次 warm-up；
- 至少 7 组独立测量，报告 median、P10、P90；
- 固定 GPU clocks 时记录频率；无法固定时记录实际 clocks、温度和功耗；
- microbenchmark 和 Device-Tail 端到端结果分别报告，不能直接相加或混用。

## 8. 正确性测试

依次执行：

1. 人工输入：全零、仅一个 M8 tile 非零、任意两个 tile 重合、四个 tile 完全重合、四个 tile 完全不重合。
2. 随机 mask 与随机 W4，比较 CPU reference。
3. 比较每层 FC2 INT32 accumulator。
4. 比较每层 FP16 输出与状态。
5. ImageNet 1000 张快速验证 T1–T8。
6. ImageNet 50,000 张最终验证 T1–T8。
7. 新旧两个 checkpoint 都执行，且使用完全相同的 kernel 路径。

INT32 累加范围远小于溢出范围，因此 K entry 顺序改变不应改变结果；如果结果不同，应首先检查四组 mask/K 对齐、warp-to-M8 映射和最后一个 M32 row 的 M197 尾部处理，而不是放宽精度容差。

## 9. 潜在问题

- 10-byte SoA metadata 仍预计比当前 4-byte M8 entry 增加约 35%–41%；16-byte AoS 的增长更大。
- 一个 union K 无条件服务四个 tile 时，activation fragment 与 MMA 可能增长到当前的约 2.2 倍。
- K64 padding 可能吞掉部分 four-way union 收益，必须按 padded slot 而不是原始 entry 估算。
- 默认 8 warp CTA 需要两个 warp 读取同一个 N16 shared weight fragment；global gather 只做一次，但 shared/fragment load 并非完全免费。
- 4 warp 版本可以在寄存器中将 weight fragment 复用四次，但四组 accumulator 可能导致 spill、低 occupancy 和串行依赖链。
- `M32×N64` 只有 84 CTA，RTX 4090 第一 wave 有 44 个 SM 没有 CTA，这是相对 M16N64 最大的新风险。
- 动态 K gather 即使减少约 45% 逻辑 weight，也可能因为不连续访问而没有等比例减少 global transaction。
- producer row 数从 25 降到 7，单 row 的 atomic contention 可能增加。
- page-level tile skip 在高密度或中间 timestep 可能几乎没有命中。
- K-major 预排布改善 coalescing，但 shared transpose 或 fragment 重排可能重新增加指令。
- FC1 与 FC2 使用相同 `M32×N64` 只说明 producer/consumer 分块契约一致，不自动保证更快；必须分别证明 pack、global transaction 和 consumer latency 确实下降。

## 10. 最终文档要求

新建主报告：

[SNN_S8_3_M32N64_FOUR_TILE_UNION_OPTIMIZATION_ZH.md](/home/kang_you/binary_neuron/bgemm_bench/docs/SNN_S8_3_M32N64_FOUR_TILE_UNION_OPTIMIZATION_ZH.md)

并更新：

[SNN_T1_QANN_BREAKDOWN_ZH.md](/home/kang_you/binary_neuron/bgemm_bench/docs/SNN_T1_QANN_BREAKDOWN_ZH.md)

报告必须包含：

- S8.3 M32 Four-Tile Union 编码格式和 CTA/warp 映射图；
- 四个 M8 tile 如何共享 global/shared weight cache，以及 8 warp/4 warp 两种寄存器消费方式；
- 理论公式、真实 $C_1$–$C_4$/union/padding 统计；
- S7.2、旧 S8、每个 S8.3-A0–A10 消融和最终版本；
- 每次失败或负优化的具体配置、latency 和原因；
- producer 与 FC2 的完整阶段 breakdown；
- T1–T8 latency 表，重点标出 T1、T2、T8；
- 新旧 checkpoint 的正确性和性能；
- ImageNet 50k accuracy；
- Nsight Compute 关键指标；
- 原始 JSON、profile 文件和复现命令；
- checkpoint hash、代码 commit、编译参数、GPU/驱动/频率；
- 明确区分“理论估算”“microbenchmark”“正式 Device-Tail 结果”；
- 不覆盖旧 S8 数据，所有结果保留独立文件并注明协议。

最终只有在 S8.3 稳定击败 S7.2 后，才将它称为正式 S8.3；否则应保留为 `S8.3-M32Union experimental`，如实记录为什么 four-tile cache 复用的理论访存收益没有转化为端到端收益。

## 11. 实际实现

### 11.1 Producer 与 metadata

`wna2_fused_linear_kernel` 的 fused `FC1 + ST-BIF + pack` 路径现在可直接
输出 S8.3 SoA，不存在独立 CSR builder、merge 或 sorting kernel：

1. 一个 `M32xN64` FC1 CTA 同时取得四个 M8 的 P/N mask；
2. 以四路 OR 判定该 K 是否进入 union；
3. CTA 对对应 M32 row 做一次批量 `atomicAdd` 预留；
4. 连续写入 `int16 K_index` 和 `int64 mask_pack`；
5. 最后一个 M32 group 对 M=197 之外的 token 保持零 mask。

每层 workspace 为：

```text
row_headers  : int32 [ceil(M/32)]
k_indices    : int16 [ceil(M/32), K]
mask_pack    : int64 [ceil(M/32), K]
```

`row_headers` 的低 16 bit 是 producer 写入的 live count；consumer 完成后将
count 归档到高 16 bit，低 16 bit 清零，下一 timestep 可直接复用固定地址。

### 11.2 默认 M32xN64 consumer

默认 kernel 为：

```text
w4a2_sparse_fc2_s83_kernel<Profile=false, SplitK=false,
                            OutputTile=64, FourM8PerWarp=false>
```

映射如下：

```text
grid = 7 M32 groups x 12 N64 groups = 84 CTAs
block = 256 threads = 8 warps

warp 0..3 : N16=0..3, M8 subgroup 0/1
warp 4..7 : N16=0..3, M8 subgroup 2/3
```

每个 K256 batch 执行：

1. cooperative load 256 个 `uint64 mask_pack`；
2. 用对齐 `uint4` 从静态 K-major W4 中 gather N64；
3. N64 W4 只写入一次 CTA shared cache；
4. 四个 warp 分别构造四个 M8 activation fragment；
5. 四个 warp 分别构造四个 N16 weight fragment；
6. 两个 M16 warp pair 复用相同 shared weight fragment；
7. 发射 `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`；
8. 在同一 kernel 内执行 FP16 scale、bias 和 store。

最终还保留一个正收益很小但严格安全的 tail specialization：对最后一个
M32 group，只执行 M=197 实际存在的一个 M8 subgroup，跳过其余三个无效
subgroup 的 activation fragment、MMA 和 shared-fragment read。

诊断开关 `BGEMM_S83_CONSUMER_WARPS=4` 使用 128 threads：一个 warp 负责
一个 N16，持有四组 M8 accumulator，同一个寄存器 weight fragment 连续
消费四次。它减少重复 weight-fragment register load，但增加 accumulator
寄存器、单 warp 串行依赖和 activation 构造临界路径。另一个
`BGEMM_S83_CTA_N=32` 开关将 grid 增至 168 CTA。两者均只用于消融，默认
仍为文档约定的 8-warp M32N64。

### 11.3 运行时接线

- `BGEMM_SNN_OPT_VARIANT=S8.3` 为 12 个 `blocks.*.mlp.fc2.0` 统一启用
  S8.3 consumer；
- QKV、projection 和其他 linear 完整继承 S7.2 K256 pipeline；
- 新旧 checkpoint 不存在 kernel 分支，差异只改变输入 mask 数值；
- 网络 model、runtime state 和 graph network tensor 保持 FP16，正式 1K
  artifact 中 `network_fp32_elements=0`；
- 仅 Device-Tail 控制面保留 16 个 FP32 element，不属于网络计算。

主要代码位置：

- `torch_extension/w5a1_bgemm_kernel.cu`：fused M32-union producer；
- `torch_extension/w4a2_sparse_fc2_kernel.cu`：encoder、consumer、profile 和
  消融 kernel；
- `torch_extension/native_w4_bgemm.py`：workspace 与 Python API；
- `deploy_runtime.py`：12 层 FC2 的生产路径；
- `scripts/benchmark_snn_s8_3.py`：S7.2/S8.3 端到端实验；
- `scripts/benchmark_snn_s8_3_fc2.py`：隔离 FC2 与资源消融。

## 12. 正确性

新增测试 `test_s83_m32_union_metadata_and_consumers_are_bit_exact`，覆盖：

- 从 SoA union 完整重建原始 P/N activation；
- 默认 M32N64 consumer 与 dense W4A2 输出逐 bit 相同；
- split-K=2 消融与 dense W4A2 输出逐 bit 相同；
- M=37 tail group 的越界 token 不参与计算。

定向测试结果：

```text
1 passed, 51 deselected
```

最终完整 `test_native_w4.py` 回归为：

```text
52 passed
```

新 bias-allocation checkpoint 的 ImageNet 1K 结果为：

| timestep | S7.2 Top-1 | S8.3 Top-1 | prediction agreement | max logit error |
|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 100% | 0 |
| T2 | 75.0% | 75.0% | 100% | 0 |
| T3 | 76.2% | 76.2% | 100% | 0 |
| T4 | 77.9% | 77.9% | 100% | 0 |
| T5 | 77.6% | 77.6% | 100% | 0 |
| T6 | 78.0% | 78.0% | 100% | 0 |
| T7 | 78.6% | 78.6% | 100% | 0 |
| T8 | 78.0% | 78.0% | 100% | 0 |

这说明 S8.3 没有近似误差；它只是改变稀疏执行格式。由于延迟门禁已经
失败，按照本计划“先通过性能门禁，再做最终 50K”的顺序，没有重复运行
ImageNet 50K。旧 checkpoint 也没有重复执行完整 accuracy；共享 kernel
本身不读取 checkpoint 类型，已有单算子逐 bit 测试覆盖格式正确性。这里不
把“代码路径共享”错误表述为“已完成两个 checkpoint 的 50K 验证”。

## 13. 真实 union、复用和 padding

记 S8 独立 M8 entry 总数为 $O$，S8.3 union entry 数为 $U$，K256 padding
后的 slot 数为 $P$。12 个 FC2 的真实统计如下：

| step | $U$ | $O$ | $U/O$ | $P/U$ | $C_1$ | $C_2$ | $C_3$ | $C_4$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 45,632 | 84,658 | 53.90% | 124.54% | 22,515 | 11,630 | 7,065 | 4,422 |
| T2 | 53,576 | 105,068 | 50.99% | 121.37% | 23,922 | 14,026 | 9,418 | 6,210 |
| T3 | 46,957 | 82,782 | 56.72% | 125.94% | 24,249 | 12,847 | 6,605 | 3,256 |
| T4 | 46,759 | 81,791 | 57.17% | 123.73% | 24,549 | 12,533 | 6,532 | 3,145 |
| T5 | 37,584 | 62,949 | 59.71% | 128.05% | 21,423 | 9,315 | 4,488 | 2,358 |
| T6 | 33,963 | 56,751 | 59.85% | 133.42% | 19,506 | 8,233 | 4,117 | 2,107 |
| T7 | 30,215 | 50,699 | 59.60% | 139.80% | 17,300 | 7,283 | 3,695 | 1,937 |
| T8 | 26,194 | 43,810 | 59.79% | 138.78% | 15,182 | 6,136 | 3,148 | 1,728 |

T1 的逻辑 W4 gather 从 S8 的约 `32.51 MB` 降到 S8.3 的
`17.52 MB`，理论减少：

$$
1-\frac{U}{O}=46.10\%
$$

但只有 `9.69%` 的 union entry 同时服务四个 M8；`49.34%` 只属于一个
M8。单一 union 仍对每个 padded slot 发射四路 activation/MMA，因此 T1
未 padding 和 padding 后的相对工作分别为：

$$
r_{A,\mathrm{raw}}=\frac{4U}{O}=2.156
$$

$$
r_{A,\mathrm{padded}}=\frac{4P}{O}=2.685
$$

metadata 也从 S8 的 `4O=338,632 B` 增到 S8.3 的
`10U=456,320 B`，增加 `34.75%`。因此“W4 读取减少 46.1%”不能等同于
“FC2 总工作减少 46.1%”。

## 14. T1 kernel breakdown

### 14.1 S7.2 与最终 S8.3

相同 checkpoint、输入、profiler 和 CUDA Graph 协议下：

| 类别 | S7.2 | S8.3 final | 变化 |
|---|---:|---:|---:|
| fused FC1 + ST-BIF + pack | 89.262 us | 97.472 us | +8.210 us |
| FC2 | 75.669 us | 107.804 us | +32.135 us |
| QKV | 56.848 us | 57.478 us | +0.630 us |
| projection | 36.779 us | 36.199 us | -0.580 us |
| T1 graph median | 0.460576 ms | 0.499712 ms | +39.136 us |

初版 S8.3 曾遗漏 S7.2 K256 ordinary-linear specialization，使 QKV 与
projection 额外增加约 `23.7 us`；该接线错误已经修复。最终版本中，除
FC1 metadata pack 与 FC2 consumer 外，其余主 kernel 已回到 S7.2 水平。

### 14.2 S8.3 FC2 六阶段

12 层 consumer 合计 `107.804 us`。插桩版本记录 warp `clock64`，再按
未插桩 consumer 的准确总时间换算 wall-equivalent：

| 阶段 | wall-equivalent | 占比 |
|---|---:|---:|
| union metadata load | 12.915 us | 11.98% |
| shared W4 uint4 gather | 30.470 us | 28.26% |
| four-M8 activation fragment | 15.486 us | 14.36% |
| shared W4 fragment build | 13.805 us | 12.81% |
| INT4 Tensor Core MMA + sync | 25.916 us | 24.04% |
| FP16 scale/bias/store | 9.213 us | 8.55% |
| **合计** | **107.804 us** | **100%** |

S8.3 确实降低了 W4 gather/fragment 前端，但新增的四路 activation/MMA、
同步和小网格 tail 超过了节省。最终 FC2 仍比 S7.2 dense-coordinate K256
consumer 慢 `32.135 us/T1`。

## 15. Nsight Compute 证据

隔离 M=197、K=3072、N=768、3% element density 的默认 M32N64 kernel：

| 指标 | 数值 |
|---|---:|
| grid / block | 84 CTA / 256 threads |
| registers/thread | 61 |
| static shared memory/CTA | 22,528 B |
| theoretical occupancy | 66.67% |
| achieved occupancy | 16.49% |
| waves/SM | 0.16 |
| Compute throughput | 12.92% |
| Memory throughput | 24.34% |
| DRAM throughput | 5.48% |
| L1 hit rate | 8.14% |
| L2 hit rate | 80.97% |
| long scoreboard stall | 32.28% |
| barrier stall | 29.50% |
| short scoreboard stall | 10.09% |
| not-selected stall | 0.40% |
| logical global-load request bytes | 6,139,008 B |
| DRAM read bytes | 1,322,624 B |
| executed IMMA instructions | 37,632 |

资源上可驻留多个 CTA，但 grid 只有 84 个 CTA，少于 RTX 4090 的 128 SM；
所以理论 occupancy 不能转化为实际 occupancy。L2 命中率较高、DRAM
throughput 只有 5.48%，进一步证明它不是 DRAM bandwidth-bound。主要等待
来自 irregular W4 gather 的 long scoreboard 和每个 K256 batch 的 CTA
barrier。

NCU 的 `24.608 us` 是单次 replay/instrumentation 环境下的 kernel duration，
不能与 CUDA Event 或完整 graph latency直接相加。

## 16. 消融与失败轨迹

### 16.1 单算子

随机 3% density、M197/K3072/N768，最终一次 500-round microbenchmark：

| 版本 | FC2 median | 正确性 | 决策 |
|---|---:|---:|---|
| dense W4A2 | 17.328 us | bit-exact reference | 参考 |
| M32N64 / 8 warp | 26.624 us | bit-exact | 默认 S8.3 |
| M32N64 / 4 warp | 26.304 us | bit-exact | 仅 micro 小幅收益 |
| M32N32 / 4 warp | 25.600 us | bit-exact | 仅诊断 |
| M32N64 split-K=2 | 25.600 us | bit-exact | 需额外 partial/epilogue，不部署 |

开发中的主要轨迹：

| 修改 | 结果 | 结论 |
|---|---:|---|
| 初版每 warp 重复构造 A/W fragment | 44.032 us | 删除重复构造 |
| CTA 级 fragment 去重 | 29.696 us | 正收益 |
| K256 staging + 对齐 uint4 gather | 26.624 us | 正收益，保留 |
| warp-shuffle 广播 mask | 27.440 us | activation cycles 增加，撤销 |
| M197 tail subgroup skip | 108.552 -> 107.804 us/T1 network | 小幅正收益，保留 |

4-warp 初版曾因 128-thread CTA 只填充 128/256 个 gather slot 而产生
149,327 个错误元素；修复为四轮 vector gather 后恢复 bit-exact。它虽然在
合成 microbenchmark 快 `0.320 us`，但真实 T2/T8 更慢，因此不作为默认。

### 16.2 端到端资源消融

| 版本 | T1 | T2 | T8 | 结论 |
|---|---:|---:|---:|---|
| M32N64 / 8 warp final | 0.520096 ms | 1.125181 ms | 4.746676 ms | 默认实验实现 |
| M32N32 | 0.520725 ms | 1.126054 ms | 4.781864 ms | 后段退化，拒绝 |
| M32N64 / 4 warp | 0.518257 ms | 1.134977 ms | 4.798885 ms | T1 边缘收益，T2/T8 退化，拒绝 |

这说明单算子 1 us 量级差异不能直接外推到 12 层 CUDA Graph；寄存器依赖、
cache 状态和每 timestep union 分布会改变排序。

## 17. 正式 T1--T8 结果

同一进程交替执行、20 次 warmup 后测量 100 对，并运行 ImageNet 1K
accuracy：

| horizon | S7.2 | S8.3 final | S8.3 增加 | 回退比例 |
|---:|---:|---:|---:|---:|
| T1 | 0.481817 ms | 0.520096 ms | 38.279 us | 7.94% |
| T2 | 1.034073 ms | 1.125181 ms | 91.108 us | 8.81% |
| T3 | 1.611926 ms | 1.745294 ms | 133.368 us | 8.27% |
| T4 | 2.189915 ms | 2.363078 ms | 173.163 us | 7.91% |
| T5 | 2.765254 ms | 2.966891 ms | 201.637 us | 7.29% |
| T6 | 3.342276 ms | 3.565922 ms | 223.646 us | 6.69% |
| T7 | 3.916440 ms | 4.159799 ms | 243.359 us | 6.21% |
| T8 | 4.492465 ms | 4.746676 ms | 254.211 us | 5.66% |

与当前 S8 Row-Slab 的同进程 latency-only 对照也没有获胜：

| horizon | S8 | S8.3 | S8.3 增加 |
|---:|---:|---:|---:|
| T1 | 0.501543 ms | 0.521357 ms | 19.815 us |
| T2 | 1.081689 ms | 1.126888 ms | 45.199 us |
| T8 | 4.561789 ms | 4.785013 ms | 223.224 us |

因此 S8.3 同时未通过“快于 S8”和“不得慢于 S7.2”两个门禁。

## 18. 为什么理论 weight 复用没有转化为加速

结论可以归纳为四点：

1. 相同 K、不同 M8 的确复用同一个 $W[K,N64]$，所以 weight gather
   减少是真实的；但输出 token 不同，activation fragment 和 MMA 不能复用。
2. T1 有 49.34% union entry 只服务一个 M8，却仍占据 four-tile MMA 的
   K slot；K256 padding 后 activation/MMA 工作约为 S8 逻辑工作的 2.685 倍。
3. M32N64 只有 84 CTA，第一 wave 最多覆盖 65.6% 的 SM；实测 achieved
   occupancy 只有 16.49%。
4. gather 主要命中 L2，DRAM throughput 仅 5.48%；继续只压 DRAM 字节没有
   足够上限。barrier 与 scoreboard 才是当前主限制。

这也说明在“单一 union、无 common/unique 多流、无 layer/timestep 调度”的
约束下，继续微调 S8.3 很难追平 S7.2。要获得根本变化，需要改变数据流，
例如把高复用 entry 与单 tile entry 分开；但这正是本实验有意避免的复杂
调度，因此本轮在此停止，不把复杂度继续堆到负收益路径上。

## 19. 复现与 artifacts

环境：RTX 4090（SM89）、driver `535.309.01`、CUDA arch `8.9`，GPU clocks
未固定。仓库基准 HEAD 为 `76c6e010128eb258baccb982db8727c281138249`，
S8.3 位于 dirty worktree，不能把 HEAD hash 当作完整实现版本。

checkpoint SHA256：

```text
QANN quant checkpoint:
3a8d6be9b86eadf73f28da33d2d92127bb33f2812e454169c882fb0c33eb1185

AsyncT bias-allocation checkpoint:
48f2882e4f347e7b622322175a1434eedd1cc626ae8d588a0aa27ff46477e8d8
```

核心命令：

```bash
TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
-m bgemm_bench.scripts.benchmark_snn_s8_3 \
--device cuda:0 --data /data/ImageNet/val --samples 1000 \
--warmup 20 --rounds 100 --skip-early-exit \
--snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/\
biasallocation_noschedule_t1_refine_i4000_blr2e-5/\
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_\
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/\
checkpoint-best.pth
```

主要 artifacts：

- `results/snn_s7_2_s8_3_tail_skip_final_gpu0_20260810.json`：最终 1K accuracy
  与 T1--T8；
- `results/snn_s8_s8_3_tail_skip_same_process_gpu0_20260810.json`：S8/S8.3
  同进程 latency；
- `results/profiles/snn_s8_3_final_tail_skip_t1_kernel_breakdown_gpu0_20260810.json`：
  最终 T1 kernel 与六阶段 breakdown；
- `results/profiles/snn_s7_2_t1_kernel_breakdown_s83_protocol_gpu0_20260810.json`：
  同协议 S7.2 profile；
- `results/profiles/s8_3_fc2_microbenchmark_four_warp_fixed_gpu0_20260810.json`：
  8-warp、4-warp、N32、split-K 单算子消融；
- `results/profiles/s8_3_m32n64_fc2_ncu_gpu0_20260810.csv`：NCU full set；
- `results/profiles/s8_3_m32n64_fc2_ncu_metrics_gpu0_20260810.csv`：访存、
  stall 和 IMMA 指标；
- `results/snn_s7_2_s8_3_gpu0_20260810.json`：未继承 S7.2 K256 pipeline
  的失败版本，保留用于追踪接线回归。
