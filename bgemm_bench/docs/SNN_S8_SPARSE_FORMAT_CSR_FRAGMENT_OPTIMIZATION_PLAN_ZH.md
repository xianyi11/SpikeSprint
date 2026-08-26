# SNN S8：Sparse Format、CSR Builder 与 INT4 Fragment 优化计划

> 实施状态（2026-08-08）：F0、F1、B1 已完成；F2 的 shuffle
> fragment-ready 候选经实测为负优化并回滚。最终实现、breakdown、T1--T8
> 和精度见 `SNN_S8_ROW_SLAB_CP_ASYNC_IMPLEMENTATION_ZH.md`。

## 1. 结论

S8 仍有明确的优化上限。现在 FC2 真正昂贵的不是 INT4 Tensor Core 计算，
而是为了让不规则 8x1 activation 稀疏性进入 Tensor Core 而增加的数据整理：

```text
FC1 + ST-BIF producer
    -> K32 sparse segment
    -> CSR builder
    -> compact selected-K list
    -> 动态 W4 gather 到 shared memory
    -> shared W4 重排成 mma.m16n8k64 的 A fragment
    -> INT4 MMA
```

固定 T1 输入、12 层 FC2 的当前实测如下：

| 阶段 | 时间 | 占完整 FC2 |
|---|---:|---:|
| CSR builder | `35.024 us` | `27.85%` |
| CSR metadata、entry load 和同步 | `12.963 us` | `10.31%` |
| dynamic selected-K W4 gather 和 shared store | `41.510 us` | `33.01%` |
| P/N 到 signed-S4 activation fragment | `6.548 us` | `5.21%` |
| swizzled shared W4 到 weight fragment | `20.661 us` | `16.43%` |
| INT4 MMA 和 tile sync | `2.156 us` | `1.71%` |
| FP16 epilogue | `6.879 us` | `5.47%` |
| **FC2 合计** | **`125.742 us`** | **`100%`** |

本文把“sparse-format 开销”分成两个部分：

1. 狭义 sparse-format：动态 W4 gather，即 `41.510 us`；
2. 广义 sparse-format：CSR metadata 和动态 W4 gather，即
   `12.963 + 41.510 = 54.473 us`。

用户指出的三个主要成本若按狭义口径计算，合计为：

$$
35.024+41.510+20.661=97.195\ \mathrm{us}
$$

它们占完整 FC2：

$$
\frac{97.195}{125.742}=77.30\%
$$

因此优化上限确实存在。INT4 MMA 目前只有 `2.156 us`，继续优化 MMA
本身即使达到无限快，也几乎不能改变端到端结果；下一步应改变 sparse
format、builder 和 fragment load 三者之间的接口。

## 2. 当前理论上限与现实目标

当前 T1 CUDA event 为 `514.048 us`。如果不现实地假设三个目标阶段可以被
完全删除，则得到一个仅用于判断上限的下界：

$$
T_{\mathrm{FC2,ideal}}=125.742-97.195=28.547\ \mathrm{us}
$$

$$
T_{\mathrm{T1,ideal}}=514.048-97.195=416.853\ \mathrm{us}
$$

这个数字不是承诺，因为删除 builder 往往会把少量工作移动到 producer，
fragment-ready layout 也可能增加 gather 的 store 指令。更合理的阶段目标是：

| 目标 | gather | builder | W4 fragment | 预计节省 | 粗略 T1 |
|---|---:|---:|---:|---:|---:|
| 保守 | `30 us` | `12 us` | `10 us` | `45.195 us` | `468.853 us` |
| 正式目标 | `25 us` | `5 us` | `6 us` | `61.195 us` | `452.853 us` |
| 激进 | `18 us` | `3 us` | `4 us` | `72.195 us` | `441.853 us` |

相同协议下 S7.2 的 T1 event 为 `458.752 us`。也就是说，只要三个阶段达到
“正式目标”，S8 就有机会在保留 8x1 稀疏性的同时超过 S7.2；不要求任何
一个阶段单独达到零开销。

这些估计不能直接相加后当成最终结果。每完成一个阶段，都必须重新 profile
下一阶段，因为瓶颈、occupancy、L2 hit rate 和同步占比会随实现变化。

## 3. 优化一：把 sparse format 改成 compute-native format

### 3.1 当前格式为什么适合存储、不完全适合计算

当前一个 32-bit CSR entry 是：

```text
bits  0..11 : K_index
bits 12..19 : positive_mask
bits 20..27 : negative_mask
bits 28..31 : reserved
```

它已经接近最小存储量，但 consumer 每次仍需执行：

1. 从 compact entry 取出动态 `K_index`；
2. 用该 index 从静态 K-major W4 中读取一个离散 weight row；
3. 把 64 个离散 row 重排成 Tensor Core fragment；
4. 从 P/N mask 再生成 signed-S4 activation fragment。

所以这里的主要矛盾不是“metadata 太大”，而是最省空间的 entry 顺序和 MMA
需要的寄存器顺序不一致。单纯把 `K_index` 从 12 bit 压成 8 bit 不可行；
用 delta-K 压缩最多只减少少量 metadata，却会增加串行 decode，优先级很低。

### 3.2 A0：先加入真实稀疏结构统计

在改变格式前，先为每层、每个 timestep 输出以下统计，并且只在 diagnostic
模式启用：

- 每个 M8 row 的 `nnz` 和 K64 padding；
- 每 4 个相邻 M8 row 的 K 集合交集和并集；
- selected K 的连续 run-length 分布；
- 每个原始 K64 block 的 active K 数量；
- 同一个 K 在 4 个相邻 M8 row 中出现 1、2、3、4 次的比例；
- gather 的 L2 hit rate、DRAM sectors 和 long-scoreboard stall。

当前 T1 的全网络 active entry 比例约为：

$$
p=\frac{84176}{12\times25\times3072}=9.13\%
$$

但平均 density 不能回答“相邻 M8 是否共享同一 K”，因此不能直接决定 M32
合并是否值得。

建议增加独立输出：

```text
results/profiles/snn_s8_sparse_structure_t1_t8_*.json
```

该文件只保存计数，不把 diagnostic kernel 放进 production CUDA Graph。

### 3.3 A1：M8 与 M32-union 双格式，而不是强制全网统一

当前 M8 CSR 对每 8 个 token 独立选 K，稀疏性最细，但相邻 4 个 M8 row
即使使用相同 K，也会重复 gather 同一份 W4。候选 M32-union 格式把 4 个
M8 row 合并成一个计算组：

```text
M32UnionEntry
    k_index          : uint16
    positive_mask[4] : 4 x uint8
    negative_mask[4] : 4 x uint8
    padding/flags    : uint16
```

一个 entry 为 12 bytes。consumer 对 selected K 只 gather 一次 W4，然后为
4 个 M8 activation fragment 复用同一份 weight fragment。

若四组相互独立、单组 K active 概率为 p，则 union 概率为：

$$
p_{\mathrm{union}}=1-(1-p)^4
$$

在 `p=9.13%` 时：

$$
p_{\mathrm{union}}\approx31.8\%
$$

与四个独立 M8 row 相比，只看 weight gather 次数的比例为：

$$
R_{\mathrm{gather}}=
\frac{1-(1-p)^4}{4p}\approx0.871
$$

即独立随机假设下约少 `12.9%` 的 weight gather；如果相邻 token 的 K
高度相关，实际收益会更高。代价是：

- activation metadata 增加；
- 某个 K 只要在一组 M8 中有效，MMA 就要覆盖完整 M32；
- activation fragment 和 accumulator 寄存器增加；
- occupancy 可能下降。

因此不能把所有层强制切到 M32。应在模型 warmup 后按层固定 dispatch：

```text
低 union-overlap / 极稀疏层 -> M8 compact CSR
高 union-overlap / gather-bound 层 -> M32-union sparse tile
```

门限由 profile 决定，不在 runtime 每张图片上动态分支。候选门禁是：

$$
\frac{\mathrm{union\_nnz}}{\sum_{i=0}^{3}\mathrm{nnz}_{M8,i}}<0.70
$$

只有 weight 复用足够大时才启用 M32。`0.70` 是待 sweep 的起始值，不是
预先认定的最终阈值。

### 3.4 A2：K64 page descriptor 与 tail specialization

当前每个 row 都按：

$$
\left\lceil\frac{\mathrm{nnz}}{64}\right\rceil
$$

构造 page。T1 当前 active entry 为 `84176`，K64 padding 后处理 `94208`
个 slot，padding 约为：

$$
\frac{94208-84176}{94208}=10.65\%
$$

建议把 compact CSR 的输出改为 page-native descriptor：

```text
row_page_ptr [G + 1]
page_count    [num_pages]        // 1..64
page_k        [num_pages][64]    // uint16 或 packed uint32
page_pn       [num_pages][64]    // uint16: P8 | N8
```

对应三个专化 consumer：

```text
full64  : count == 64，无 tail predicate
half32  : count <= 32，使用 K32 专化或一次 K64 zero-fill
tail    : 33..63，predicated cp.async zero-fill
```

优先先做 `full64 + tail` 两个版本，避免代码膨胀；只有 profile 证明
`count <= 32` 的 page 足够多时再增加 K32 kernel。目标是删除循环内反复计算
`active_index < active_count`，并把尾部清零交给异步 copy，而不是各阶段分别
处理 padding。

### 3.5 A3：fragment-ready activation sidecar

P/N 到 signed-S4 fragment 当前为 `6.548 us`。这个转换与输出 N tile 无关，
但现在 6 个 N-direction CTA 会重复执行。可以在 builder 或 producer-to-page
阶段只做一次，并保存每个 K8 bundle 的 token-major B fragment：

```text
K8Bundle
    k_index[8] : 8 x uint16
    b_frag[8]  : 8 x uint32  // 每个 token 的 8 个 signed INT4
```

consumer 直接 vector load `b_frag`，不再逐 entry 解 P/N。该 sidecar 比当前
entry 增加约 50% metadata，因此必须满足：

$$
\Delta T_{\mathrm{builder}}+\Delta T_{\mathrm{metadata}}
<6.548\ \mathrm{us}
$$

更稳妥的实现是保留 4-byte CSR 作为默认格式，只对 N tile 数量较大、P/N
转换重复次数较多的 shape 启用 sidecar。ViT-B FC2 的 N=768 有 6 个 N128
CTA，正好是值得测试的场景。

### 3.6 A4：动态 gather 使用 `cp.async`，但不使用 TMA

当前每个 thread 执行 `uint4` global load，再执行 4 次 32-bit shared store。
可改为每个 selected-K/N32 chunk 一条 16-byte `cp.async`：

```text
计算 dynamic K 地址
    -> cp.async.cg.shared.global 16B
    -> commit_group
    -> 处理上一 K64 page
    -> wait_group
```

这会删除 `uint4` 中间寄存器和 4 条显式 shared store，并允许下一页 gather
与当前页 fragment/MMA 重叠。使用两个 shared buffer：

```text
buffer[0] : 当前 K64 page
buffer[1] : 下一 K64 page
```

每个 buffer 的 weight 大约为：

$$
64\times128\times4/8=4096\ \mathrm{bytes}
$$

双缓冲约为 8 KiB，加上 entries 后仍应允许多个 CTA/SM，但必须用 ptxas 和
Nsight Compute 验证实际 register、shared-memory occupancy。RTX 4090 是
SM89，没有 Hopper TMA，因此这里使用 `cp.async`，不规划不可用的 TMA。

由于当前 fragment 加 MMA 合计仅约 `22.817 us`，双缓冲在当前实现中的
绝对 overlap 上限也不会超过这部分；完成 fragment 优化后这个上限还会
下降。因此先做 single-buffer `cp.async`，确认指令数和 stall 改善，再启用
double buffer。

## 4. 优化二：删除独立 CSR builder

### 4.1 当前 builder 在做什么

producer 当前写：

```text
segment_counts  [25][96]
segment_entries [25][96][32]
```

25-CTA builder 随后执行：

1. 读取前序 row 的 count，计算绝对 `row_ptr`；
2. 对本 row 的 96 个 segment 做 prefix scan；
3. 把每个 segment 的有效 entry 再复制到 compact CSR；
4. consumer 再从 compact CSR 读取一次。

它已从早期 `16.815 us/layer` 的串行初版优化到单层 micro
`2.486 us`，但端到端 12 层仍为 `35.024 us`。继续微调 scan 指令的收益
有限，应该删除“临时 segment -> compact CSR”的第二次 materialization。

### 4.2 B1：producer 直接写 row-slab CSR

最高优先级方案是 padded-row CSR，也可称 row-slab CSR：

```text
row_count   [25]       int32
row_entries [25][3072] uint32
```

每个 producer warp 已经得到一个 K32 segment 的 `active_lanes` 和
`segment_count`。它直接执行一次 warp-aggregated reservation：

```cpp
int base = 0;
if (lane == 0 && segment_count != 0) {
    base = atomicAdd(&row_count[group], segment_count);
}
base = __shfl_sync(0xffffffffu, base, 0);
if (active) {
    row_entries[group * K + base + rank] = packed_entry;
}
```

consumer 使用：

```text
row_begin = group * K
active_count = row_count[group]
```

这样直接删除：

- 12 次 CSR builder launch；
- 对前序 row count 的重复求和；
- 96-segment prefix scan；
- segment entry 到 compact CSR 的整次复制；
- 全局 compact `row_ptr` 的依赖。

`row_entries` 的最坏容量仍是 `25 x 3072`，与当前预分配 CSR capacity 相同，
所以不会增加 workspace 上限。entry 写入顺序可能随 CTA 调度变化，但所有
值在 INT32 accumulator 中相加，且最坏累加远低于 INT32 溢出，因此顺序不
改变结果。仍需用 adversarial unit test 验证 bit-exact。

### 4.3 B2：安全地清零 row_count

不能在 FC1 producer 的某个 CTA 中直接清零 `row_count`，因为其他 CTA
可能已经开始 `atomicAdd`，这会形成跨 CTA race。正确方案是：

1. 把 12 层 `row_count[25]` 放入一个连续 S8 workspace arena；
2. 在每次 request 开始时，用一个 128-thread kernel 清零全部 300 个 count；
3. 把该 kernel 作为一个固定节点捕获到 CUDA Graph；
4. 不为每层分别发 12 个 memset/kernel。

清零量只有：

$$
12\times25\times4=1200\ \mathrm{bytes}
$$

预期成本主要是一次 kernel launch/device-tail 节点，而不是带宽。如果现有
request reset kernel 有稳定 ABI，也可以把 300 个 count 的清零并入该 kernel，
但必须确认它在所有 FC1 producer 之前完成，不能依赖未定义的跨 stream 顺序。

另一候选是 epoch-tagged 64-bit counter，但它需要 CAS、epoch 更新和首次写者
竞争，只有单次 reset kernel 实测仍过慢时才考虑。

### 4.4 B3：atomic 的收益门禁

每层最多只有：

$$
25\times96=2400
$$

次非空 segment reservation，实际次数更少；每次 reservation 只由一个 lane
执行，所以不是每个 entry 一个 atomic。实验必须分别计时：

```text
producer 原时间
producer + row-slab append
一次全网 row_count reset
被删除的 12 层 builder
```

接受门禁为：

$$
\Delta T_{\mathrm{producer}}+T_{\mathrm{reset}}<10\ \mathrm{us}
$$

这样相对 `35.024 us` builder 至少净省约 `25 us`。如果 atomic contention
导致 producer 增量超过门限，则回退到 B4，而不是保留负优化。

### 4.5 B4：无 atomic 的两级 descriptor 回退方案

如果 row-slab atomic 竞争明显，保留固定 segment，但 builder 只生成小型
descriptor，不复制 entry：

```text
segment_prefix [25][97] uint16/int32
row_count      [25]     int32
segment_entries 保持原地
```

consumer 的 K64 page 通过 prefix 找到覆盖它的少数 segment，并直接从
`segment_entries` 取值。为了避免 6 个 N CTA 各自二分查找，可以额外生成：

```text
page_descriptor
    first_segment
    first_offset
    page_count
```

这个方案保留一次小 scan，但删除大规模 entry copy。它比 B1 风险低、收益
也更小，目标是把 builder 从 `35.024 us` 降到 `10--15 us`。

以下方案不作为主线：

- 单 CTA 扫描全网 row：已有方案实测并不快；
- cooperative grid barrier：限制 residency，CUDA Graph 合同也更复杂；
- consumer 内重复 compaction：同一 row 被 6 个 N CTA 重做；
- CTA 自旋等待：存在调度死锁风险；
- 每个 entry 保存 M_index 的 COO：增加冗余 metadata 和带宽。

## 5. 优化三：让 swizzled shared W4 直接匹配 MMA fragment

### 5.1 当前手工 fragment 构造为什么贵

当前 `w4a2_sparse_fc2_s4_kernel` 先把每个 selected K 的 N128 W4 写到：

```text
[component][K_slot][swizzled_output_warp]
```

随后每个 output warp 对两个 M16、两个 K32 half 和八个 K item 执行：

- shared word address 计算；
- 两次 shared load；
- shift 和 mask 取 nibble；
- OR 拼成 `a[m16][4]`；
- 再调用 `mma.sync.m16n8k64.s4.s4`。

swizzle 已降低 bank conflict，但逻辑上仍是“先按 K row 存，再由每个 lane
手工转置成 fragment”。所以 `20.661 us` 主要是 shared load、地址计算和
nibble transpose，而不是 shared memory 的裸延迟。

### 5.2 C1：TensorOp-crosswise shared layout + `ldmatrix`

第一主线是让 gather 的目的地址直接成为 INT4 TensorOp operand A 的 shared
layout，而不是通用 K-major scratch：

```text
dynamic K-major global W4 row
    -> cooperative gather
    -> TensorOp crosswise shared layout
    -> ldmatrix.sync.aligned ...
    -> mma.sync.m16n8k64.s4.s4
```

实现时参考 CUTLASS/CuTe 的 4-bit TensorOp crosswise layout 思路，为
`mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` 单独推导 lane-to-address
映射。不能直接假设普通 8x8 FP16 `ldmatrix` 映射可复用；必须用最小验证
kernel 确认 PTX operand register 的每一个 nibble。

建议实现三个独立文件内 helper：

```text
s8_tensorop_shared_offset(k_slot, n)
s8_store_selected_w4_row(...)
s8_ldmatrix_w4_fragment(...)
```

验证 kernel 对 `K64 x N32` 使用唯一递增的 4-bit pattern，比较：

1. CPU reference matmul；
2. 当前手工 fragment path；
3. 新 `ldmatrix` path。

覆盖全部 W4 code `-8..7`、全部 lane、两个 M16 和 K64 tail。只有三者
bit-exact 才接入端到端。

目标是把每个 warp 的多层 `item` 循环替换为少量 shared matrix load，令
W4 fragment 阶段从 `20.661 us` 降至 `5--8 us`。

### 5.3 C2：如果 `ldmatrix` 映射代价过高，使用预转置 shared store

备选路线不是回到原始 layout，而是把 transpose 从所有 consumer lane 的
load 阶段前移到 cooperative gather 阶段，并且每份 weight 只做一次：

1. 8 个 lane 共同读取 8 个 selected K 的 N32 权重；
2. 使用 `prmt.b32`、`lop3.b32` 和必要的 subgroup `shfl.sync` 转置 8x8
   nibble block；
3. 直接写成每个 MMA lane 连续读取的 fragment-ready shared layout；
4. consumer 使用 `ld.shared.v4.u32` 或等价 vector load。

判断标准不是源码看起来是否更短，而是 SASS 中必须满足：

- 删除 fragment 内层 8-item shared load 循环；
- 每个 M16 fragment 使用少量 vector shared load；
- shared bank conflict 不高于当前 swizzle；
- 没有 local-memory spill。

这会把一部分时间从 `weight fragment` 移到 `gather`，所以必须比较两项之和：

$$
T_{\mathrm{gather}}+T_{\mathrm{weight\ fragment}}
$$

不能只报告 fragment 单项变快。

### 5.4 C3：和 `cp.async` 组成双缓冲 pipeline

fragment-ready layout 通过正确性门禁后，再加入双缓冲：

```text
page 0: cp.async gather
page 0: wait -> fragment load -> MMA
page 1: 同时 cp.async gather
交换 buffer
```

当前每层平均只有约 `1.722 us` weight-fragment 和 `0.180 us` MMA，kernel
很短。双缓冲可能因为额外 barrier、地址寄存器和 shared memory 反而变慢，
所以需要同时提供 single-buffer 和 double-buffer 编译期专化：

```text
K64 page_count <= 1 -> single buffer
K64 page_count >= 2 -> benchmark 后决定是否 double buffer
```

不在每个 tile 内做 runtime 分支，可由 row/page descriptor 选择 kernel variant。

### 5.5 C4：寄存器和 occupancy 门禁

当前 kernel 使用 `__launch_bounds__(128, 4)`。新 fragment path 必须记录：

- ptxas registers/thread；
- static/dynamic shared memory；
- achieved occupancy；
- local load/store 是否为零；
- shared bank conflict；
- long scoreboard 和 barrier stall。

硬门禁：

```text
local-memory spill == 0
fragment 阶段至少下降 30%
gather + fragment 合计必须下降
端到端 T1 不允许只靠测量波动判定成功
```

如果 `ldmatrix` 导致 register 上升并把 4 CTA/SM 降成 3 CTA/SM，必须用完整
FC2 和端到端结果决定，不能仅用 microkernel 的 fragment 时间接受该方案。

## 6. 推荐实施顺序

三个方向互相影响，建议按“接口改动小 -> 数据 ABI 改动大”的顺序执行：

| 阶段 | 改动 | 预期净收益 | 风险 |
|---|---|---:|---|
| F0 | 加 sparse overlap、run、padding、stall 统计 | 不进入 production | 低 |
| F1 | single-buffer `cp.async` gather | `5--10 us` | 低到中 |
| F2 | crosswise shared + `ldmatrix`/vector fragment load | `10--15 us` | 中 |
| B1 | producer row-slab append + 一次全网 reset | `20--30 us` | 中 |
| A1 | 按层 M8/M32-union hybrid | `5--20 us` | 高 |
| A2 | page descriptor、tail specialization | `2--6 us` | 中 |
| F3 | 在 F1/F2 上评估 double buffer | `0--8 us` | 中 |

先做 fragment/gather 的原因是它不改变 producer-to-consumer ABI，便于准确
确认收益；随后 B1 删除 builder；最后才根据真实 overlap 数据决定是否引入
M32-union。不要一次同时改三项，否则无法区分收益来自哪里，也难以定位
bit-exact 错误。

建议保留编译期或环境开关用于严格 A/B：

```text
BGEMM_S8_GATHER_MODE=uint4|cp_async
BGEMM_S8_FRAGMENT_MODE=manual|crosswise
BGEMM_S8_FORMAT=csr_m8|rowslab_m8|union_m32
BGEMM_S8_PIPELINE=single|double
```

production 不允许静默 fallback；不支持的 shape 应明确走现有 S7.2/S8
路径并记录 dispatch 原因。

## 7. 每一步的验证方法

### 7.1 正确性

单算子必须覆盖：

- `nnz = 0, 1, 31, 32, 33, 63, 64, 65, 3072`；
- 第一个和最后一个 K；
- P-only、N-only、P/N 混合和全零 mask；
- 全部 signed INT4 weight code `-8..7`；
- M 尾部不足 8 个 token；
- 随机 CTA 调度下 row-slab atomic 顺序变化；
- 新旧 checkpoint；
- T1--T8 logits 与当前 S8 bit-exact。

端到端继续执行 1000 张快速门禁和 50000 张 ImageNet 最终验证。所有计算
保持 FP16/INT4/INT32 路径，不引入 FP32 fallback。

### 7.2 性能

每个候选至少记录：

1. 单层 FC2 CUDA-event microbenchmark；
2. 固定同一图像的 T1 kernel phase profile；
3. S7.2/S8-new 交替的 T1--T8 Device-Tail benchmark；
4. 每个配置至少 3 轮，报告 median、min、max；
5. Nsight Compute 的 L2/DRAM、shared bank、occupancy、stall 和 spill。

重点同时报告四组数字：

```text
producer 增量
builder/reset
gather + fragment
完整 FC2 与端到端
```

避免把工作从 builder 移进 producer 后只宣称 builder 被删除，也避免把
fragment 工作移入 gather 后只报告 fragment 变快。

## 8. 接受标准与停止条件

各方案的接受标准如下：

| 方案 | 接受标准 |
|---|---|
| `cp.async` gather | gather 至少下降 `15%`，且无 occupancy 回退 |
| crosswise fragment | fragment 至少下降 `30%`，且 gather+fragment 合计下降 |
| row-slab CSR | producer 增量加 reset 小于 `10 us`，builder 净节省大于 `25 us` |
| M32-union | 完整 FC2 至少再下降 `5%`，不能只看 weight load 次数 |
| page/tail | 完整 FC2 有稳定收益，不能只看 synthetic tail case |
| 集成版本 | T1--T8 bit-exact，且 T1 多轮 median 明确优于当前 `514.048 us` |

若完成 F2 和 B1 后达到正式目标：

```text
gather <= 25 us
builder/reset <= 5 us
weight fragment <= 6 us
```

则预测 T1 可到约 `453 us`，已经进入超过 S7.2 的区间。若仍达不到，优先
查看实际 L2 miss 和 M8 row 间 K-overlap，再决定是否启用 M32-union；不应
继续优化只有 `2.156 us` 的 MMA。

## 9. 对应代码与基线数据

主要代码位置：

- producer segment pack：`torch_extension/w5a1_bgemm_kernel.cu`
- CSR builder：`torch_extension/w4a2_sparse_fc2_kernel.cu`
- S4 consumer、shared swizzle 和 fragment：
  `torch_extension/w4a2_sparse_fc2_kernel.cu`
- runtime dispatch：`deploy_runtime.py`

基线数据：

- `results/profiles/snn_s8_gather_optimized_final_t1_gpu0_20260808.json`
- `results/snn_s8_gather_optimized_final_imagenet1k_gpu0_20260808.json`
- `docs/SNN_S8_TRANSPOSED_8X1_SPARSE_FC2_OPTIMIZATION_ZH.md`

本文的预测值不冒充 benchmark。已完成阶段的实测数据、失败版本、负优化原因
和最终保留路径记录在 `SNN_S8_ROW_SLAB_CP_ASYNC_IMPLEMENTATION_ZH.md`。
