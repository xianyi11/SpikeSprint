# SNN S10.7 Custom Accumulator Owner 优化分析与实验计划

## 1. 文档目的与结论

本文分析 S10.7 中删除 FP16 shared transpose 的 register-owner 路径，重点回答：

1. 为什么现有 monotonic half4 owner 在 FC1 steady 和 FC2 上有效，但在 FC1 init、
   projection 上出现负优化；
2. 原来的负优化是否只否定了当前实现，而不是否定 register-only ownership 本身；
3. 能否通过自定义 owner 映射、直接生成 P/N mask，以及针对 Q/K/V 消费布局分别设计
   owner，进一步删除 shared-memory handoff；
4. 应该怎样逐项验证，避免把局部算子负优化带入端到端正式版本。

当前结论是：**仍有优化空间，而且最优先的方向不是重新启用原来的 monotonic owner，
而是使用 non-monotonic、consumer-aware 的 custom owner。**

最值得先验证的候选是固定的 2-bit permutation owner：允许 lane 顺序与 channel 顺序
不同，将每行 ownership conversion 从 4 次 source-lane shuffle 降为 2 次
`shfl_xor`，同时保持 4 个 8-byte state IO 覆盖同一个连续 32-byte 地址区间。

需要明确区分：

- S10.7 报告中的 FC1 steady、FC2 init/steady 数据是已有实测；
- 本文提出的 permuted owner、direct-mask pack、Q/K/V owner 都是待实现候选；
- 文中的收益范围只用于安排实验优先级，不是已经得到的 benchmark 结果。

## 2. 当前 S10.7 的基线

S10.7 保持以下 mainloop 不变：

```text
M32xN64 CTA
  -> K256 双缓冲 pipeline
  -> W4 四个 weight plane
  -> A2 positive/negative plane
  -> BMMA INT32 P/N accumulator
```

只在最后一次 BMMA 后改变 accumulator ownership：

```text
BMMA native M16xN8 lane fragment
  -> scale/bias + FP16
  -> warp shuffle
  -> 每 lane 连续 half4
  -> state/residual/neuron
  -> PackedA2
```

现有 production dispatch 为：

| 路径 | S10.7 register owner | 已有结论 |
|---|---:|---|
| FC1 steady | 开启 | 实测 `8.295856 us -> 6.681552 us`，`1.2416x` |
| FC2 endpoint init | 开启 | 实测 `6.873088 us -> 6.402048 us`，`1.0736x` |
| FC2 endpoint steady | 开启 | 实测 `7.045920 us -> 6.599600 us`，`1.0676x` |
| FC1 init | 关闭 | 原 owner 候选约 `0.98x`，保留 S10.6 init specialization |
| Projection endpoint | 关闭 | 原 owner 候选正反顺序均曾回退约 `1%-4%` |
| QKV + ST-BIF | 关闭 | Q/K/V 需要不同的 AA consumer layout，不能直接套用 PackedA2 owner |

现有实现位于：

```text
bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu
  s107_reorder_row_half4()
  s107_pack_code4()
  s107_store_packed_a2_half()
```

## 3. 当前 monotonic owner 的额外成本

设一个 4-lane group 内：

$$
t=lane\bmod 4
$$

两个相邻 N8 fragment 在同一输出行上的原始寄存器为：

```text
lane 0: low=[0,1]   high=[8,9]
lane 1: low=[2,3]   high=[10,11]
lane 2: low=[4,5]   high=[12,13]
lane 3: low=[6,7]   high=[14,15]
```

当前 owner 强制 lane 顺序与 channel 顺序一致：

```text
lane 0 -> channel  0:3
lane 1 -> channel  4:7
lane 2 -> channel  8:11
lane 3 -> channel 12:15
```

为了让每个 lane 在同一条 SIMT 指令中都能从 low 或 high fragment 选择任意两个源
lane，当前 `s107_reorder_row_half4()` 对每行执行：

```text
shuffle n8_low  from source0
shuffle n8_low  from source1
shuffle n8_high from source0
shuffle n8_high from source1
```

即每行 4 次 shuffle。随后 `s107_pack_code4()` 又分别对 positive 和 negative 执行
两级 OR reduction：

```text
positive: shfl_down(delta=2) + shfl_down(delta=1)
negative: shfl_down(delta=2) + shfl_down(delta=1)
```

即每行再增加 4 次 shuffle。一个 4-lane group 要依次处理 `row=g` 和 `row=g+8`，
源码层面的 shuffle 数量为：

$$
2\ \text{rows}\times(4\ \text{reorder}+4\ \text{pack})
=16
$$

这解释了为什么“删除 shared memory”并不自动意味着更快：shared store/load/barrier 被删掉，
但 warp crossbar、依赖链、INT/control 和半字写回成为新的固定成本。

## 4. 候选一：permuted half4 owner

### 4.1 核心思想

global-memory coalescing 关心一个 warp 指令访问了哪些地址区间，而不要求 lane 0、1、2、3
严格按照地址递增顺序访问。因此，可以允许 lane/channel ownership 做固定 permutation：

```text
lane 0 -> channel  0:3
lane 1 -> channel  8:11
lane 2 -> channel  4:7
lane 3 -> channel 12:15
```

对应的 half4 slot 为：

$$
slot(t)=[0,2,1,3]
$$

它等价于对 `t` 的两个二进制位做 bit reverse：

$$
slot(t)=((t\mathbin{\&}1)\ll1)\ | ((t\mathbin{\&}2)\gg1)
$$

### 4.2 两次 shuffle 完成 ownership conversion

先让每个 lane 与 `lane xor 1` 交换 low/high half2：

```cpp
uint32_t peer_low =
    __shfl_xor_sync(0xffffffffu, n8_low, 1, 4);
uint32_t peer_high =
    __shfl_xor_sync(0xffffffffu, n8_high, 1, 4);
```

然后根据 lane 奇偶构造 half4：

```text
lane 0: own low  [0,1]   + peer low [2,3]
lane 1: peer high[8,9]   + own high [10,11]
lane 2: own low  [4,5]   + peer low [6,7]
lane 3: peer high[12,13] + own high [14,15]
```

伪代码为：

```cpp
if ((lane_in_group & 1) == 0) {
  first = n8_low;
  second = peer_low;
} else {
  first = peer_high;
  second = n8_high;
}
half4 = concat(first, second);
```

这样每行只需要 2 次 shuffle，而不是当前的 4 次。

### 4.3 为什么 state IO 仍然合并

4 个 lane 的 channel 起点从：

```text
[0, 4, 8, 12]
```

变成：

```text
[0, 8, 4, 12]
```

对应的 8-byte half4 地址区间为：

```text
[ 0,  8)
[16, 24)
[ 8, 16)
[24, 32)
```

地址顺序虽然发生变化，但地址集合仍完整覆盖同一个对齐的 32-byte 区间。因此：

- voltage/cumulative/residual 的 half4 load/store 仍然是完整 sector；
- 不需要恢复 shared transpose；
- 只需要在索引和 bit pack 时使用 `slot(t)`，而不是直接使用 `t`。

CUDA warp shuffle 可以在线程束内部直接交换寄存器值，不需要经过 shared memory；这里的
`xor 1` 也不会越过 4-lane group。

### 4.4 预期的直接收益

只计算源码级 collective 数量：

| 阶段 | 当前 monotonic owner | Permuted owner |
|---|---:|---:|
| 每行 ownership shuffle | 4 | 2 |
| 两行 ownership shuffle | 8 | 4 |

这只是 warp shuffle 指令数的理论变化，不能直接等价为 kernel latency 减半；最终必须检查
SASS，确认编译器没有把两种源码重新生成相同的指令序列。

## 5. 候选二：P/N mask 直接生成与联合 reduction

### 5.1 当前重复工作

神经元更新阶段已经判断了每个 channel 的 spike：

$$
S\in\{-1,0,+1\}
$$

但当前 `s107_pack_code4()` 又逐 byte 判断：

```cpp
code > 0
code < 0
```

也就是神经元已经知道 spike sign，pack 阶段又重新 decode 一次 INT8 code。

### 5.2 推荐做法

让 vectorized ST-BIF helper 在生成 `codes` 的同时直接返回：

```text
positive4: 4-bit nibble
negative4: 4-bit nibble
```

这样 pack 路径不再逐 byte 比较。如果暂时不修改 neuron helper，也可以利用 code 只可能是
`-1/0/+1` 的约束，用 byte sign/LSB 和 `dp4a` 压缩为 nibble；但优先方案仍然是复用神经元
已经产生的 predicate，避免重复计算。

### 5.3 Positive/negative 合并为一次 32-bit reduction

当前 positive 和 negative 分开做两级 reduction，共 4 次 `shfl_down`。可以先将它们装入
同一个 `uint32`：

```cpp
uint32_t pn =
    (positive4 << (4 * slot)) |
    (negative4 << (16 + 4 * slot));

pn |= __shfl_down_sync(0xffffffffu, pn, 2, 4);
pn |= __shfl_down_sync(0xffffffffu, pn, 1, 4);
```

lane 0 最终得到：

```text
pn[15:0]  = 16-channel positive mask
pn[31:16] = 16-channel negative mask
```

因此每行 pack reduction 从 4 次 shuffle 降为 2 次。

### 5.4 与 permuted owner 合并后的 shuffle 数量

| 阶段 | 当前实现/两行 | 新实现/两行 |
|---|---:|---:|
| Ownership conversion | 8 | 4 |
| P/N reduction | 8 | 4 |
| 合计 | 16 | 8 |

理论上可将 register-owner tail 的 shuffle collective 数量降低约：

$$
\frac{16-8}{16}=50\%
$$

再次强调，这个 50% 只针对列出的 shuffle，不代表 tail 或端到端 latency 降低 50%。

## 6. 逐路径的 custom-owner 方案

### 6.1 FC1 steady：先验证公共 helper

FC1 steady 是当前 register owner 收益最大的路径，也是验证新 owner 最可靠的入口：

- 用 permuted owner 替换 `s107_reorder_row_half4()`；
- state 地址改为 `channel_base + 4 * slot(t)`；
- ST-BIF 直接返回 P/N nibble；
- 使用联合 32-bit P/N reduction；
- 保持现有 64-bit voltage、32-bit tracer IO；
- 保持 BMMA、K256 pipeline、weight/activation fragment 完全不变。

只有 FC1 steady 同时满足以下条件，才继续扩展到退回路径：

1. voltage、tracer、P/N PackedA2 bit-exact；
2. register/thread 不增加；
3. local load/store 保持为 0；
4. 正反 capture 顺序均不回退。

### 6.2 FC1 init：两种候选并行消融

FC1 init 没有历史 state read：

$$
V_0=0.5,
\qquad tracer_0=0
$$

因此原 monotonic owner 没有 steady 路径中的 state-load 合并收益，却仍支付完整 shuffle 和
pack 成本。建议比较两个 init-only 候选。

#### 候选 A：permuted half4 init owner

- 使用本文的 2-shuffle owner；
- 编译期删除所有 state read、prefetch 和 runtime init 分支；
- 每 lane 直接生成 4 个初始神经元结果；
- 使用一次 64-bit voltage store 和一次 32-bit tracer store；
- 直接生成 P/N nibble 并联合 reduction。

这是首选方案，因为仍保持 state write 的完整 32-byte sector。

#### 候选 B：native 2x8 init owner

完全不做 accumulator reorder，让一个 lane 保留：

```text
row g   的 half2
row g+8 的 half2
```

优点是 ownership shuffle 为 0；缺点是同一条 state store 指令每行只覆盖 16 byte，通常会
增加 sector 数，而且一个 lane 的两个 state 地址相差一个完整 row stride。

该候选适合作为诊断：如果 native owner 比 permuted owner 更快，说明当前 init 路径主要受
shuffle/INT 指令限制；如果更慢，则说明连续 state store 的 sector 利用率更重要。

FC1 init 的正式验收要求不是“追回原来约 2% 的损失”而已，而是至少相对 S10.6 init
稳定快 `1%`，否则继续保留 S10.6 更合理。

### 6.3 Projection：permuted owner + late prefetch

Projection 的 shape 为：

$$
[197,768]\times[768,768]
$$

K256 stage 只有：

$$
768/256=3
$$

CTA 数为：

$$
\lceil197/32\rceil\times(768/64)=84
$$

它少于 RTX 4090 的 128 个 SM，因此单纯改善 CTA occupancy 不一定能转化为收益。建议：

1. 使用 2-shuffle permuted owner，先降低固定 owner 成本；
2. init 路径只预取 residual，不读取不存在的历史 cumulative/tracer；
3. steady 路径不要在 mainloop 入口预取全部 state，以免把 live range 拉长到跨越三个
   K256 stage；
4. 在第一个或第二个 K256 stage 后发射 residual/cumulative/tracer late prefetch，只覆盖
   剩余 mainloop；
5. 让 residual、cumulative、endpoint neuron 共用同一个 `slot(t)` 和 base pointer；
6. 保持 endpoint 中要求 bit-exact 的 FP32 scalar compare 语义，不把 ownership 实验与
   数值语义修改混在一起。

Projection 原 owner 已出现 `1%-4%` 回退，因此新的正式启用门槛应为 init、steady 两条
路径在正反顺序都至少快 `0.5%`。收益低于该值容易被 GPU 波动吞没，不值得增加代码分支。

### 6.4 FC2：在已有正收益路径上继续减 shuffle

FC2 init/steady 已经启用 register owner，因此不需要重新设计 consumer contract，只需要：

- 将 monotonic owner 换成 permuted owner；
- 按 `slot(t)` 修改现有两组 cumulative/tracer prefetch 地址；
- 合并 P/N reduction；
- 检查 FC2 steady 是否仍为 `128 registers/thread`，且 local load/store 保持为 0。

FC2 已处在 register CTA limit 临界位置，任何新增 live temporary 都可能让收益反转。
新的 helper 应当减少中间寄存器，而不是同时保留 `low0/low1/high0/high1` 四组临时值。

### 6.5 QKV：不要强制三条 route 共用 PackedA2 owner

QKV linear 为：

$$
[197,768]\times[768,2304]
$$

虽然 neuron state 是 row-major，但 ST-BIF 后的 Q、K、V 要直接生成三种不同的 AA
consumer layout。

#### Q route

Q 的消费布局接近 token-major 连续 channel：

```text
[head, token, channel/2]
```

可以直接使用 permuted half4 owner，按 `slot(t)` 生成连续 INT4 nibble，不需要 FP16
shared transpose。

#### K route

K 要写成 QK BMMA 使用的 fragment-major 布局：

```text
[head, token_N8, channel_half, fragment_lane]
```

推荐先使用 row-major half4 owner完成 state/neuron，再只对已经压缩成 4-bit 的 code 做
lane permutation。不要为了 K consumer layout 转置 FP16 linear output，因为压缩后的 code
通信量远小于 FP16。

#### V route

V 要写成 AV consumer 的转置布局：

```text
[head, channel, padded_token]
```

它涉及 token/channel 交换，可能跨 warp，不能简单用 4-lane owner 完成。建议分两步：

1. 删除 FP16 shared transpose，但保留一个只服务 V 的 compact INT4/INT8 shared scratch；
2. 若第一步已有收益，再实现 warp 内 `M16xN16` code tile 的 register transpose，尝试删除
   V barrier 和 compact shared scratch。

逻辑 `M32xN64` tile 的存储量对比为：

$$
32\times64\times16\ \text{bit}/8=4096\ \text{B}
$$

若只保存 P/N 两个 bit：

$$
32\times64\times2\ \text{bit}/8=512\ \text{B}
$$

若保存 INT4 code：

$$
32\times64\times4\ \text{bit}/8=1024\ \text{B}
$$

因此，即使 V 暂时仍需要 barrier，将 shared staging 从 FP16 linear value 推迟到压缩 code
之后，也能显著减少 shared payload。

第一版 QKV 实验应继续保持单个 3-D grid，使用 CTA-uniform 的 `route=blockIdx.z` 分支；
不要一开始拆成 Q/K/V 三次 kernel launch，否则增加两个 CUDA Graph node/launch，可能抵消
tail 收益。只有确认单 kernel 的 route union 导致明显 register inflation 后，才比较三个
编译期 route specialization。

## 7. 为什么不优先使用更大的 owner

### 7.1 Half8 owner

让一个 lane 拥有连续 8 个 channel，可以减少参与 neuron 的 lane 数，并有机会一次生成
8-bit mask，但需要从 4 个源 lane 收集数据：

- shuffle 数和单 lane live register 增加；
- neuron 并行度减半；
- FC2 的 register pressure 更容易超过阈值。

因此不作为第一候选。

### 7.2 Warp M16xN32 owner

若一个 warp 计算 N32，就可以由同一个 warp 生成完整 PackedA2 `uint32`，避免当前两个
N16 owner 分别写 low/high `uint16`。但它会增加每 lane accumulator 数量，并可能减少
CTA warp 数或降低 occupancy。这个方向应在 permuted half4 证明 owner 成本仍由 halfword
store 主导后再测试。

### 7.3 完全保留 native BMMA owner

native owner 的 shuffle 最少，但 state/residual IO 分布为两个 row 的 half2，通常降低
32-byte sector 利用率。它只适合 FC1 init 这种没有 state read、pointwise 链较短的路径做
消融，不适合直接推广到 projection/FC2 steady。

## 8. 主要风险

### 8.1 Bit ordering 错误

permuted owner 中 lane 顺序不再等于 channel 顺序，所有以下位置必须统一使用 `slot(t)`：

- state/residual/cumulative 地址；
- P/N nibble shift；
- PackedA2 low/high half；
- padding clear；
- FC2 state prefetch；
- Q/K/V consumer fragment offset。

任意一处仍使用 `4*t` 都会产生静默的 channel permutation，可能保持数值分布却破坏模型
精度，因此不能只检查 kernel latency。

### 8.2 Warp collective 的 active mask

shuffle 必须在 `row < M` 等发散判断之外执行，所有参与 mask 的 lane 都要到达同一个
collective。越界 row 可以在 neuron 和 store 阶段置零，但不能让部分 lane 跳过
`shfl_xor` 或 `shfl_down`。

### 8.3 Register live range

特别是 projection late prefetch 和 QKV route-specific pack，需要检查：

- registers/thread；
- register CTA limit；
- achieved occupancy；
- local load/store；
- spill 对应的源码位置。

源码指令减少但寄存器跨过 occupancy 阈值时，仍然可能成为负优化。

### 8.4 半字 PackedA2 store

当前 N16 owner 分别写 PackedA2 `uint32` 的 low/high `uint16`。permuted owner 不会自动
消除这两个 store。若 profile 表明 global store 指令或 sector 是新瓶颈，再测试 N32 warp
owner；不要为了合并半字 store 重新引入跨 warp shared handoff。

## 9. 实验顺序与验收标准

### 9.1 Phase A：只替换公共 owner helper

1. 增加编译期 `OwnerMode`，保留 S10.7 monotonic owner 作为 reference；
2. 实现 permuted half4 owner；
3. 实现 P/N direct mask 和联合 reduction；
4. 首先只测试 FC1 steady、FC2 init、FC2 steady；
5. 对每条路径做 forward/reverse ABBA CUDA Graph benchmark。

检查指标：

```text
SASS shuffle instruction count
INT/control instruction count
registers/thread
local load/store
achieved occupancy
shared load/store wavefront
kernel median latency
```

### 9.2 Phase B：重新测试退回路径

按独立 gate 测试：

```text
FC1 init permuted owner
FC1 init native 2x8 owner
Projection init permuted owner
Projection steady permuted owner
Projection init/steady late prefetch
```

不能把多个候选一次性打开后只看端到端结果，否则无法判断负优化来自 owner、prefetch、
pack 还是 register threshold。

### 9.3 Phase C：QKV consumer-aware owner

顺序为：

```text
Q direct owner
  -> K compressed-code permutation
  -> V compact shared code scratch
  -> V register-only transpose（可选）
```

QKV 的实现复杂度明显高于 projection/FC1，因此只有单 kernel 至少稳定快 `3%` 时才应进入
production；否则新增代码和维护成本不值得。

### 9.4 Correctness contract

逐算子必须 bit-exact 检查：

- FC1：voltage、tracer、positive/negative PackedA2；
- Projection：residual output、cumulative、tracer、PackedA2；
- FC2：residual output、cumulative、tracer、PackedA2；
- QKV：Q/K/V voltage、trace，以及 `cumulative_qk_s4`、
  `cumulative_v_s4_t` 的完整 buffer；
- padding 区域必须保持为零。

端到端必须继续使用同 checkpoint、同 100 图 correctness cohort，并检查：

```text
T1-T8 maximum logit error = 0
T1-T8 mean logit error = 0
prediction agreement = 100%
```

latency 使用与 S10.7 相同协议：warmup 20、100 rounds、同进程双 CUDA Graph、正反
capture 顺序平均。

## 10. 收益预期与优先级

以下数字是 go/no-go 目标，不是已有结果：

| 优先级 | 候选 | 建议最低收益 | 原因 |
|---:|---|---:|---|
| 1 | 公共 permuted owner + 联合 P/N pack | FC1 steady `>=1%`、FC2 `>=0.5%` | 改动小，可复用已有正收益路径验证 |
| 2 | FC1 init custom owner | 相对 S10.6 init `>=1%` | 只影响 T1，低于 1% 端到端价值有限 |
| 3 | Projection custom owner | init/steady 均 `>=0.5%` | grid 只有 84 CTA，收益上限较小 |
| 4 | Q/K direct + V compact shared | QKV kernel `>=3%` | 影响所有 timestep，但实现和验证成本较高 |
| 5 | V register transpose | 在 Phase C 基础上继续正收益 | 风险最高，最后进行 |

ViT-B 有 12 个 block。即便 FC1 init、projection、QKV 分别达到上述最低门槛，T1 的新增
收益也大致是数微秒量级，而不是几十微秒。因此更合理的目标是：

- 先通过公共 owner helper 继续压缩已经占大头的 FC1 steady；
- 再用低成本 custom owner 追回 FC1 init/projection；
- 最后才为 QKV 的三种 consumer layout 设计专用路径。

## 11. 最终建议

之前的负优化只证明“monotonic lane order + 4-source gather + 分离 P/N reduction”不适合
所有路径，并没有证明删除 FP16 shared transpose 的方向错误。

推荐的下一次实现以以下组合为核心：

```text
bit-reversed permuted half4 owner
  + 2 x shfl_xor ownership conversion
  + neuron direct P/N nibble
  + combined 32-bit P/N reduction
  + consumer-specific address/pack mapping
```

它保留现有 half4 state IO 和无 shared handoff 的主要优点，同时把源码级 owner/pack
shuffle 从每两行 16 次降为 8 次。若这个公共 helper 在 FC1 steady 和 FC2 上得到稳定正
收益，再依次扩展到 FC1 init、projection 和 QKV，是当前风险最低、信息增益最高的路线。
