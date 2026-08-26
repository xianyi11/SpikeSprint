# SNN S8：Metadata、Gather 与 BMMA Fragment 构造详解

> 本文是 S8 CSR 重写前的 BMMA 路径历史分析。当前 S8 已改为
> `int32 row_ptr + int32 entry` 的标准 CSR，并使用原生 S4 Tensor Core；
> 当前实现、数据和结论以
> `docs/SNN_S8_TRANSPOSED_8X1_SPARSE_FC2_OPTIMIZATION_ZH.md` 为准。

## 1. 结论先行

当前 S8 FC2 的核心目标是利用 FC1 神经元输出的 8x1 结构化稀疏：每 8 个
token 为一组，只保留这 8 个 token 中至少出现一次正或负 spike 的 K 坐标。

但是，`mma.sync.aligned.m16n8k256...b1.b1` 不能直接消费任意长度的
selected-K 列表。S8 必须在 FC2 consumer 中把稀疏列表重新组织成完整的
K256 P/N activation fragment，同时为每个动态 K 坐标 gather W4 bit-plane，
再执行 32x32 bit transpose 生成 weight fragment。

T1 实测的 12 层 FC2 breakdown 为：

| 阶段 | 时间 | FC2 占比 |
|---|---:|---:|
| K32 segment prefix scan | `8.110 us` | `5.11%` |
| selected-slot compaction 与同步 | `12.074 us` | `7.61%` |
| P/N activation fragment 构造 | `20.994 us` | `13.23%` |
| W4 gather、32x32 transpose、weight fragment 构造 | `106.614 us` | `67.20%` |
| P/N BMMA 与 INT32 累加 | `4.419 us` | `2.79%` |
| FP16 epilogue 与 store | `6.436 us` | `4.06%` |
| 合计 | `158.646 us` | `100%` |

metadata 处理、activation fragment 和 weight fragment 三者合计：

$$
8.110+12.074+20.994+106.614
=147.792\ \mu s
$$

占整个 S8 FC2 的：

$$
\frac{147.792}{158.646}=93.16\%
$$

因此当前问题不是 Tensor Core 计算太慢，而是为了给 Tensor Core 构造动态
fragment 所做的索引、共享内存重排、随机权重读取和 warp shuffle 太多。

## 2. 本报告对应的实际运行合同

本报告只解释原始 S8，不把 S8.1 的固定坐标 zero-K256 skip 混进来。

```text
模型拓扑          : ViT-B/16 SNN
FC2 shape         : M=197, K=3072, N=768
activation        : ternary A2，表示为 P/N bit fragment
weight            : signed W4，四个 two's-complement bit-plane
output            : FP16
consumer          : 8-token sparse group + BMMA m16n8k256
checkpoint        : refined bias-allocation checkpoint
latency           : batch=1，Device-Tail CUDA Graph，T1
correctness       : S8 与 S7.2 logits bit-exact
fallback          : 无 dense fallback
```

checkpoint 路径：

```text
/home/kang_you/AsyncT/outputs/accuracy_first/
biasallocation_noschedule_t1_refine_i4000_blr2e-5/
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/
checkpoint-best.pth
```

## 3. 总体数据流

```text
FC1 W4A2 accumulator
        |
        v
fused FP16 ST-BIF
        |
        +-----------------------> 原始 P fragment
        +-----------------------> 原始 N fragment
        |
        v
8-token x K32 segment encoder
        |
        +--> segment_counts  [25, 96]
        +--> segment_entries [25, 96, 32]
                  |
                  v
FC2 CTA: prefix scan 96 个 segment
                  |
                  v
selected-K compaction -> shared_entries[256]
                  |
          +-------+-------+
          |               |
          v               v
 P/N activation       dynamic W4 gather
 fragment 构造         + 32x32 transpose
          |               |
          +-------+-------+
                  v
      P/N x 4 W4 planes BMMA
                  |
                  v
          INT32 accumulate
                  |
                  v
       FP16 scale + bias + store
```

这里有两个容易混淆的概念：

1. `metadata gather/compaction`：把 96 个 K32 segment 中的有效 entry 收集
   到 `shared_entries[256]`；
2. `weight gather`：根据每个 entry 中的动态 K 坐标，从 W4 cache 读取对应
   权重 bit mask。

前者处理索引，后者读取真正的权重，两者不是同一件事。

部署热路径调用的是 `w4a2_linear_packed_s8_segments_out()`，没有单独启动
`segment -> flat entries` kernel。这里的“没有独立 flatten kernel”并不
表示没有 compaction：flatten 被移进 FC2 kernel，并由每个 output CTA
在 shared memory 中重复完成。

## 4. 数学表示

### 4.1 Ternary activation

ST-BIF 当前 timestep 的输出为：

$$
A=P-N
$$

其中 `P` 和 `N` 都是二值矩阵，并且同一位置不会同时为 1。

对于一个 8-token group 和一个 K 坐标，S8 保存两个 8-bit mask：

$$
P_k=\sum_{t=0}^{7}P_{t,k}2^t
$$

$$
N_k=\sum_{t=0}^{7}N_{t,k}2^t
$$

只有：

$$
P_k\lor N_k\ne0
$$

时，这个 K 坐标才成为一个 active slot。

### 4.2 Signed W4

W4 使用 four-plane two's-complement 表示：

$$
W=B_0+2B_1+4B_2-8B_3
$$

因此 FC2 可以写成：

$$
Y
=
\sum_{b=0}^{3}c_b
\left[
\operatorname{popc}(B_b\land P)
-
\operatorname{popc}(B_b\land N)
\right]
$$

其中：

$$
(c_0,c_1,c_2,c_3)=(1,2,4,-8)
$$

这也是为什么当前 S8 同时需要：

- 两个 activation fragment：P 和 N；
- 四个 weight fragment：W4 的四个 bit-plane；
- 每个 plane 分别做 P/N BMMA，再执行减法。

## 5. FC1 producer 如何生成 metadata

### 5.1 FC1 已经拥有 P/N ballot word

FC1 kernel 完成 W4A2、FP16 scale/bias 和 ST-BIF 后，每个 lane 得到一个
ternary `code`：

```text
code = +1 : positive spike
code = -1 : negative spike
code =  0 : silent
```

一个 warp 通过两次 ballot 得到 32 个输出通道的 P/N word：

```cpp
positive_word = ballot(code > 0)
negative_word = ballot(code < 0)
```

这两个 word 一方面写入原来的 BMMA P/N fragment，另一方面暂存到
`shared_sparse_words`，供 S8 metadata encoder 使用。

重要的是：当前 S8 **没有删除原始 P/N fragment 写回**。它在保留原始
P/N 的同时额外生成 segment metadata。因此 S8 producer 是增量工作，
不是用 metadata 替换原有 P/N 输出。

对应代码：

- `torch_extension/w5a1_bgemm_kernel.cu:1134`
- `torch_extension/w5a1_bgemm_kernel.cu:1150`
- `torch_extension/w5a1_bgemm_kernel.cu:1160`

### 5.2 为什么 metadata 按 K32 segment 存储

FC1 的一个 CTA 当前负责一个 M32xK64 输出块。这个 K64 被两个 warp
分别拆成两个 K32 segment：

```text
local_group   = warp / 2    -> CTA 内四个 8-token group
local_segment = warp % 2    -> K64 内两个 K32 segment
```

因此一个 warp 正好拥有：

```text
8 tokens x 32 K coordinates
```

对于每个 lane 对应的 K 坐标，warp 从 `shared_sparse_words` 收集 8 个
token 的 P/N bit，形成 `positive_mask` 和 `negative_mask`。

```text
lane 0  -> segment 内 K+0
lane 1  -> segment 内 K+1
...
lane 31 -> segment 内 K+31
```

由于不同 FC1 CTA 分别产生不同 K64，任何一个 CTA 都不拥有完整 K=3072
的 active list。为了避免跨 CTA atomic、全局同步和非确定写入顺序，producer
只写自己固定地址的 K32 segment。

### 5.3 segment 内的 compaction

warp 首先计算：

```cpp
active = (positive_mask | negative_mask) != 0
active_lanes = ballot(active)
rank = popc(active_lanes & lanes_before_me)
```

所以：

- `popc(active_lanes)` 是当前 K32 segment 的 active count；
- `rank` 是该 active lane 在 segment 内的紧凑位置；
- entry 按 lane/K 递增顺序写入，结果确定且有序；
- 不需要 global atomic。

### 5.4 一个 entry 的 32-bit 格式

每个 active K 坐标写成一个 `uint32`：

```text
31                    28 27             20 19             12 11          0
+-----------------------+-----------------+-----------------+-------------+
|       reserved        | negative mask   | positive mask   | K coordinate|
+-----------------------+-----------------+-----------------+-------------+
        4 bits                8 bits            8 bits          12 bits
```

也就是：

$$
\text{entry}
=k
\;|\;
(P_k\ll12)
\;|\;
(N_k\ll20)
$$

12-bit K 坐标允许 `K<=4095`，当前 `K=3072`。

例如 `k=37`，8 个 token 的 code 为：

```text
token : 0  1  2  3  4  5  6  7
code  : 0 +1 -1  0 +1  0 -1 +1
```

则：

```text
positive_mask = 10010010b = 0x92
negative_mask = 01000100b = 0x44
k             = 0x025
entry         = 0x04492025
```

consumer 只看这个 entry，就能知道原始 K 坐标和八个 token 的正负 spike，
不需要读取 dense ternary activation。

### 5.5 全局 metadata 布局

对于 `M=197,K=3072`：

$$
G=\left\lceil\frac{197}{8}\right\rceil=25
$$

$$
S=\frac{3072}{32}=96
$$

workspace 为：

```text
segment_counts  [25, 96]      int32
segment_entries [25, 96, 32]  int32/uint32 payload
```

地址为：

$$
\text{segment\_index}=g\times96+s
$$

每个 segment 最多存 32 个 entry。即使实际只有少量非零，workspace 仍按
最大容量分配。

| tensor | 大小/层 |
|---|---:|
| `segment_counts` | `25 x 96 x 4 = 9,600 B` |
| `segment_entries` | `25 x 96 x 32 x 4 = 307,200 B` |
| metadata 合计 | `316,800 B = 309.375 KiB` |
| 12 层合计 | `3,801,600 B = 3.625 MiB` |

因此这是一种“固定容量、稀疏有效 payload”的格式，不是显存容量意义上的
真正压缩。它的目的主要是让 consumer 少执行无效 K，而不是减少 workspace
分配。

对应代码：

- `torch_extension/w5a1_bgemm_kernel.cu:1192`
- `torch_extension/w5a1_bgemm_kernel.cu:1209`
- `torch_extension/w5a1_bgemm_kernel.cu:1222`
- `torch_extension/native_w4_bgemm.py:166`
- `torch_extension/native_w4_bgemm.py:185`

### 5.6 Producer 的实测代价

12 层 fused FC1 的变化是：

```text
S7.2 fused FC1 + ST-BIF + P/N : 83.178 us
S8    fused FC1 + ST-BIF + P/N + metadata : 88.499 us
新增                                   :  5.321 us
```

平均每层只增加：

$$
\frac{5.321}{12}=0.443\ \mu s
$$

所以 producer metadata 编码不是主要瓶颈。主要成本发生在 consumer 为
每个 output tile 重新消费这些 metadata 的过程。

## 6. FC2 consumer 的 CTA 映射

当前常量为：

```text
token group            = 8
selected-K tile        = 256
threads/CTA            = 128
warps/CTA              = 4
output channels/warp   = 32
output channels/CTA    = 128
```

对于 `M=197,N=768`：

$$
\text{grid.y}=\left\lceil\frac{197}{8}\right\rceil=25
$$

$$
\text{grid.x}=\left\lceil\frac{768}{128}\right\rceil=6
$$

所以每层启动：

$$
25\times6=150\ \text{CTAs}
$$

一个 CTA 负责：

```text
一个 8-token group x 128 output channels
```

CTA 内四个 warp 分别负责连续的 N32 输出通道。

这里有一个重要重复：同一个 8-token group 的 selected-K metadata 对六个
output-channel CTA 完全相同，但六个 CTA 无法共享 shared memory，因此
会分别执行六次 prefix scan、compaction 和 activation fragment 构造。

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:354`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:368`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:372`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:1248`

## 7. Metadata 阶段 A：96-segment prefix scan

### 7.1 为什么需要 prefix

producer 只给出了每个 K32 segment 的局部列表：

```text
segment 0: count c0, entries [...]
segment 1: count c1, entries [...]
...
segment 95: count c95, entries [...]
```

FC2 需要把它们视为一个全局 selected-K 列表。第 `s` 个 segment 的全局
起点为：

$$
\operatorname{prefix}[s]
=\sum_{i=0}^{s-1}c_i
$$

总 active slot 数为：

$$
C=\operatorname{prefix}[96]
$$

### 7.2 CUDA 实现

128 个线程处理 96 个 count：

1. 前三个 warp 分别扫描 32 个 segment；第四个 warp 输入为零；
2. 每个 warp 用 5 次 `shfl_up` 做 inclusive scan；
3. lane 31 把四个 warp total 写入 `shared_warp_offsets[4]`；
4. warp 0 再扫描四个 warp total；
5. 每个线程把 warp offset 加回自己的局部 prefix；
6. 写入 `shared_prefix[129]`。

共享内存：

```text
shared_prefix[129]      = 516 B
shared_warp_offsets[4]  =  16 B
```

这一阶段包含 3 次 CTA `__syncthreads()`，并且每个 token group 会因为
`grid.x=6` 被重复六次。

仅 count 的逻辑读取量为：

$$
25\times6\times96\times4
=57,600\ \text{B/layer}
$$

原始 count tensor 每层只有 9,600 B，重复因子正好是 6。

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:107`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:117`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:123`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:145`

实测代价：

$$
8.110\ \mu s/12\ layers
=0.676\ \mu s/layer
$$

## 8. Metadata 阶段 B：selected-slot compaction

### 8.1 为什么还要再次 compaction

prefix 只告诉 consumer 每个 segment 在全局 selected list 中的位置，但
entry 仍分散在：

```text
[group, segment, local_rank]
```

BMMA 每次需要一个连续的 K256 工作集，因此 consumer 创建：

```text
shared_entries[256]  uint32  = 1024 B
```

并计算：

$$
T_K=\left\lceil\frac{C}{256}\right\rceil
$$

例如前三个 segment 的 count 为 `[2,0,3]`，prefix 为 `[0,2,2,5]`。
compaction 后的前五个 entry 顺序为：

```text
segment0.entry0
segment0.entry1
segment2.entry0
segment2.entry1
segment2.entry2
```

空 segment 不占 compact slot，但扫描 count 和计算 prefix 的工作仍存在。

### 8.2 每个 K256 tile 的操作

对于第 `t` 个 tile：

1. 128 个线程各清零两个 `shared_entries`；
2. CTA 同步；
3. 前 96 个线程各负责一个 K32 segment；
4. 根据 `shared_prefix[s:s+2]` 计算该 segment 与当前 K256 tile 的交集；
5. 把有效 `segment_entries` 拷贝到对应的连续 shared offset；
6. CTA 再次同步。

compaction 后，`shared_entries` 按原始 K 坐标递增，因为：

- segment 按 K32 顺序排列；
- segment 内 entry 按 lane/K 顺序排列。

### 8.3 K256 padding 放大

最后一个不完整 tile 的剩余位置已经被清零。零 entry 表示：

```text
k = 0
positive_mask = 0
negative_mask = 0
```

activation 不会产生贡献，但后面的 weight gather 仍会为这些 padding slot
读取 `k=0` 权重并构造 fragment。

T1 的 12 层统计为：

```text
真实 active slots   =  84,176
K256 后执行 slots   = 127,488
padding 增加         =  43,312
```

放大为：

$$
\frac{127488}{84176}=1.515\times
$$

原始 8x1 active density 是：

$$
\frac{84176}{921600}=9.13\%
$$

但实际 K256 执行密度是：

$$
\frac{127488}{921600}=13.83\%
$$

T1 共形成：

$$
\frac{127488}{256}=498
$$

个 token-group K256 tiles。它们又会被六个 output-channel CTA 重复消费，
所以真正的 CTA K256 loop 次数是：

$$
498\times6=2988
$$

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:405`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:407`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:410`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:418`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:450`

实测代价：

$$
12.074\ \mu s/12\ layers
=1.006\ \mu s/layer
$$

## 9. Activation P/N fragment 如何构造

### 9.1 BMMA 实际计算的矩阵方向

网络公式通常写为：

$$
Y_{8\times N}=A_{8\times K}W^T_{K\times N}
$$

kernel 为了适配 BMMA，实际计算：

$$
Y^T_{N\times8}=W_{N\times K}A^T_{K\times8}
$$

因此 `m16n8k256` 中：

- `m16` 对应 16 个输出通道；
- `n8` 对应 8 个 token；
- `k256` 对应 256 个 compact selected-K slot。

activation 是 BMMA 的 B operand，目标布局是 K256xN8 col-major bit
fragment。

### 9.2 从 entry mask 恢复 P/N

`shared_entries` 按如下方式解释：

```text
shared_entries[word * 32 + lane]
```

其中：

- `word=0..7` 对应 compact K256 内的八个 K32 word；
- `lane=0..31` 对应一个 word 中的 32 个 selected slot。

前两个 warp 负责 activation fragment：

```text
warp 0 -> token 0..3
warp 1 -> token 4..7
```

对每个 token 和 K32 word：

1. 每个 lane 读取自己的 entry；
2. 从 bit `12+token` 取 positive；
3. 从 bit `20+token` 取 negative；
4. `ballot` 把 32 个 lane 的布尔值重新压成一个 uint32；
5. lane 0 按 BMMA B-fragment offset 写入 shared memory。

共享内存布局：

```text
shared_activation[0][64] -> positive K256 x 8
shared_activation[1][64] -> negative K256 x 8
```

大小为：

$$
2\times64\times4=512\ \text{B/CTA}
$$

每个 K256 tile 执行：

$$
8\ \text{tokens}
\times8\ \text{K32 words}
\times2\ \text{signs}
=128
$$

个 warp ballot。完成后需要一次 CTA 同步，确保四个 output warp 都能读取
完整的 P/N fragment。

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:456`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:464`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:470`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:483`

实测代价：

$$
20.994\ \mu s/12\ layers
=1.750\ \mu s/layer
$$

## 10. S8 W4 权重布局

### 10.1 为什么需要专用权重 cache

普通 S7.2 W4 是为连续 K256 BMMA 预排布的。当 K 坐标变成动态
selected-K 后，原 fragment 中对应 bit 很难直接索引。因此 S8 在 warmup
阶段额外生成 K-major 权重 cache。

BMMA 版本的布局为：

```text
packed_weight[N/64, K, 4 planes, 2 N32 halves]  uint32
```

当前 shape：

```text
packed_weight[12, 3072, 4, 2]
```

一个 uint32 表示：

```text
固定 n64、固定 k、固定 W4 plane、固定 N32 half
对应的 32 个输出通道 bit mask
```

总大小：

$$
12\times3072\times4\times2\times4
=1,179,648\ \text{B}
=1.125\ \text{MiB/layer}
$$

这与理论 W4 payload 大小相同，但它是 S8 专用副本。当前 `pack_w4()` 在
S8 模式下同时保留：

- 普通 S7.2 W4 layout；
- S8 BMMA K-major layout；
- S8 S4/INT4 候选 layout。

后两份不会同时参与当前 BMMA 热路径，但都会占用缓存显存。

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:148`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:163`
- `torch_extension/native_w4_bgemm.py:283`
- `torch_extension/native_w4_bgemm.py:287`

## 11. Dynamic W4 gather 如何进行

### 11.1 Warp 与输出通道映射

一个 CTA 有四个 output warp：

```text
output_n32 = blockIdx.x * 4 + warp
n64        = output_n32 / 2
weight_half= output_n32 % 2
```

每个 warp 负责 32 个输出通道。对于一个 W4 plane 和一个 compact K32
word，32 个 lane 分别处理 32 个 selected-K 坐标。

### 11.2 动态地址

每个 lane 从 `shared_entries` 取出：

$$
k=\text{entry}\ \&\ 0x0fff
$$

再读取：

```text
packed_weight[n64, k, plane, weight_half]
```

问题在于 `k` 来自运行时稀疏列表。相邻 lane 的 K 坐标通常不连续，即使
有序，也可能存在很大间隔。

权重 layout 中相邻 K 的同 plane/half word 相隔 8 个 uint32，即 32 B。
随机 selected-K 会让一个 warp 的 32 个 4-byte load 落到大量不同 cache
sector。逻辑 payload 很小，但 transaction 合并率和 cache line 利用率低。

### 11.3 每个 K256 tile 的权重 payload

一个 output warp、一个 W4 plane、一个 K256 tile 需要：

$$
8\ \text{K32 words}\times32\ \text{lanes}\times4\ \text{B}
=1024\ \text{B}
$$

四个 W4 planes：

$$
4\times1024=4096\ \text{B/warp}
$$

四个 output warp：

$$
4\times4096=16\ \text{KiB/CTA-K256}
$$

它恰好等于 `K256 x N128 x W4` 的理论 bit payload，并没有在逻辑字节数
上重复权重。但由于地址动态且分散，实际 cache sector/DRAM transaction
可能明显高于连续读取。

T1 的 2988 次 CTA-K256 loop 对应理论权重 payload：

$$
2988\times16\ \text{KiB}
=46.69\ \text{MiB}
$$

这个数不包含 cache-line over-fetch，因此不能直接当作实测 DRAM bytes。

## 12. 为什么还需要 32x32 transpose

### 12.1 Gather 后的矩阵方向不符合 BMMA

gather 后，每个 lane 持有：

```text
一个 selected-K 坐标
x 32 个输出通道的 bit mask
```

也就是 warp 内逻辑布局：

```text
lane dimension -> K position
register bits   -> output channel
```

而 BMMA A fragment 需要：

```text
lane/register ownership -> output channel row
register bits            -> K position
```

两者正好是一个 32x32 bit matrix transpose。

### 12.2 Butterfly transpose

`transpose_warp_32x32()` 使用五级 butterfly：

```text
distance = 16, 8, 4, 2, 1
```

每一级执行：

1. `shfl_xor` 与 partner lane 交换 register；
2. 用 mask 选择当前阶段需要交换的 bit；
3. XOR 合并得到下一阶段布局。

完成 transpose 后，还要执行：

- 一次 reversed-lane shuffle；
- 四次 row broadcast shuffle；
- 将结果写入两个 N16 fragment：`a[0][4]`、`a[1][4]`。

反转 lane 的原因是 butterfly 输出的 row 顺序与当前 BMMA fragment row
ownership 相反。

### 12.3 Shuffle 指令规模

对于一个 output warp：

```text
每个 K32 word:
  5 x shfl_xor transpose
  1 x reversed-lane shuffle
  4 x row broadcast shuffle
  = 10 warp shuffle
```

一个 K256 有 8 个 word，W4 有 4 个 plane：

$$
10\times8\times4
=320\ \text{warp-shuffle instructions}
$$

一个 CTA 有四个 output warp，因此每个 CTA-K256 tile 总计约：

$$
4\times320=1280
$$

个 warp-level shuffle 指令实例。它们还位于动态 weight load 的依赖链上：

```text
load selected k
  -> load weight word
    -> five-stage transpose
      -> reverse/broadcast
        -> BMMA
```

这条串行依赖链很难与后续 BMMA overlap。

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:86`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:488`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:500`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:507`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:510`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:518`

W4 gather、transpose 和 weight fragment 构造实测为：

$$
106.614\ \mu s/12\ layers
=8.884\ \mu s/layer
$$

单这一阶段已经大于 S7.2 整个 FC2：

$$
T_{\text{S7.2 FC2/layer}}
=\frac{72.700}{12}
=6.058\ \mu s
$$

所以即使把 metadata、activation fragment、BMMA 和 epilogue 全部变成
零成本，只保留当前 weight gather/transpose，S8 仍然不能击败 S7.2。

## 13. BMMA 如何消费这些 fragment

### 13.1 Fragment 位置

构造完成后：

```text
weight A fragment:
  a[0][4] -> 前 16 个输出通道 x K256
  a[1][4] -> 后 16 个输出通道 x K256

activation B fragment:
  positive_b[2] -> K256 x 8 positive tokens
  negative_b[2] -> K256 x 8 negative tokens
```

weight fragment 位于寄存器，activation fragment 先在 shared memory 中
构造，然后每个 output warp 读取到两个 register。

### 13.2 BMMA 数量

每个 output warp、每个 K256 tile：

```text
4 weight planes
x 2 N16 output halves
x 2 signs (P/N)
= 16 BMMA instructions
```

一个 CTA 四个 output warp，共 64 个 BMMA warp instructions。

每次 P/N BMMA 分别得到 popcount accumulator，然后执行：

$$
\text{total}
\mathrel{+}=
c_b(\text{positive accumulator}-\text{negative accumulator})
$$

`total[2][4]` 是 INT32 register accumulator。所有 K256 tile 完成后才进入
FP16 scale/bias epilogue。

对应代码：

- `torch_extension/w4a2_sparse_fc2_kernel.cu:62`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:530`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:540`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:546`
- `torch_extension/w4a2_sparse_fc2_kernel.cu:555`

实测真正 BMMA 加同步只有：

$$
4.419\ \mu s/12\ layers
=0.368\ \mu s/layer
$$

这说明减少 BMMA 数量已经成功，但节省的计算不足以偿还 fragment 构造。

## 14. 同步点汇总

### 14.1 Producer

FC1 写完 `shared_sparse_words` 后执行一次 CTA 同步，随后各 warp 生成自己
的 K32 segment metadata。

### 14.2 Consumer prefix

每个 CTA 的 prefix scan 包含 3 次 CTA 同步：

1. 等待各 warp 写入 warp total；
2. 等待 warp 0 写入 warp offset；
3. 等待完整 `shared_prefix`。

### 14.3 每个 K256 tile

每个 tile 至少有 4 次 CTA 同步：

1. `shared_entries` 清零后；
2. segment compaction 后；
3. P/N activation fragment 写完后；
4. 所有 warp 完成本 tile BMMA 后。

因此一个有 `T_K` 个 K256 tile 的 CTA，大约执行：

$$
3+4T_K
$$

次 CTA barrier。稀疏度越低，tile 越多，同步次数也线性增加。

## 15. T1 的完整数量级

### 15.1 Metadata 有效 payload

T1 12 层共有 `84,176` 个 active entry，真实有效 entry payload 为：

$$
84176\times4
=336,704\ \text{B}
$$

但相同 entry 会被六个 output CTAs 读取：

$$
336704\times6
=2,020,224\ \text{B}
\approx1.927\ \text{MiB}
$$

这还不包括 prefix count、shared-memory 写回和同步。

### 15.2 T1--T8 active 与执行密度

| timestep | active density | K256 执行密度 | padding 放大 |
|---:|---:|---:|---:|
| T1 | 9.13% | 13.83% | 1.515x |
| T2 | 11.80% | 15.92% | 1.349x |
| T3 | 9.69% | 13.97% | 1.443x |
| T4 | 9.55% | 13.72% | 1.438x |
| T5 | 7.21% | 11.97% | 1.661x |
| T6 | 6.60% | 10.86% | 1.647x |
| T7 | 6.05% | 10.53% | 1.740x |
| T8 | 5.43% | 9.56% | 1.759x |

越稀疏时，每个 group 最后一个 K256 tile 的相对 padding 越大，所以 raw
sparsity 的提升不会等比例转化为执行量下降。

## 16. 为什么 FlashSpike 可以加速而 S8 不行

两者在约 10% 8x1 block density 时，sparse consumer 的绝对时间接近：

```text
FlashSpike FP16 sparse consumer : 13.544 us/layer
S8 W4A2 sparse consumer         : 13.220 us/layer
```

这两个数来自各自已有的 CUDA Event/profile 协议，只用于说明 kernel
数量级接近，不应作为严格的跨框架同进程测速。

区别首先是 baseline：

```text
FlashSpike dense FP16 路径 : 约 19.785 us/layer，且另有独立 ST-BIF/cast
S7.2 W4A2 FC2 baseline     : 约  6.058 us/layer
```

其次是 Tensor Core fragment 合同：

| 项目 | FlashSpike | 当前 S8 |
|---|---|---|
| MMA | FP16 `m16n8k8` | B1 BMMA `m16n8k256` |
| selected-K 粒度 | 8 | 256 |
| activation | 直接解码 FP16 ternary | 分开重建 P/N bit fragment |
| weight | `[K,N]` FP16，沿 N 向量读取 | W4 bit mask，动态 K gather |
| weight fragment | 少量 shuffle | 32x32 bit transpose + broadcast |
| reduction | FP16，允许不同顺序 | INT32 bit-serial，要求 bit-exact |
| dense spike | baseline 中存在 | S7.2 已经消除 |

FlashSpike 的 selected-K 每 8 个就天然构成一个 K8 MMA；S8 的任意
selected-K 必须先凑满 K256，再把动态 W4 bit matrix 转置成 BMMA fragment。

因此 FlashSpike 的优势不能简单归因于“使用了 8x1 稀疏”，而来自：

1. 较弱的 dense FP16 + 独立 ST-BIF baseline；
2. K8 FP16 MMA 与 selected-K 粒度天然匹配；
3. FP16 `[K,N]` 权重能按 N 方向进行向量读取；
4. 不要求 logits bit-exact，可改变 reduction 顺序；
5. 端到端使用 batch=16，而当前 S8 目标是 batch=1 latency。

## 17. 哪些优化最值得做

### 17.1 第一优先级：删除 weight fragment 动态 transpose

当前 weight gather/transpose 为 `8.884 us/layer`，已经大于 S7.2 整个 FC2
的 `6.058 us/layer`。这是唯一必须首先解决的部分。

可行方向只能是结构变化，例如：

- producer 直接生成最终 consumer 所需的固定坐标 fragment；
- 改变训练约束，让非零落在固定 K64/K256 group；
- 使用与 selected-K 粒度匹配的更小 K Tensor Core 指令和权重布局；
- 让同一 selected-K 的线程沿 N 方向合并读取 INT4 权重，而不是每个 lane
  随机读取一个 K row 后再做 bit transpose。

仅仅调整 CTA 大小或 cache hint 无法删除五级 transpose 依赖链。

### 17.2 第二优先级：避免 prefix/compaction 对 N tiles 重复

当前同一 token group 的 prefix 和 compact list 被六个 output CTAs 重建。
可能方向包括：

- producer 直接生成全局有序 flat slots；
- 单独生成 prefix 后供所有 output CTAs 只读复用；
- persistent/cooperative consumer 让一个 CTA/cluster 复用 selected list；
- producer-consumer 使用能跨 output tile 复用的固定 shared/global layout。

但要注意：额外独立 prefix kernel 会增加 launch 和 global round-trip，必须
用端到端 benchmark 判断，不能只看 prefix kernel 自身。

### 17.3 第三优先级：降低 K256 padding

T1 padding 放大 `1.515x`，T8 放大 `1.759x`。如果继续使用动态 compaction，
需要更小的 selected-K compute tile；但 B1 BMMA 的硬件 K 固定为 256，
不能只修改一个常量就得到 K64 BMMA。

### 17.4 低优先级：进一步压缩 metadata

`segment_counts` 理论上可用 uint8，entry 的 K 也可以压缩。但 metadata
prefix+compaction 总共只占 `12.72%`，而更窄格式还会增加 unpack 指令。
在 weight fragment 问题解决前，这不是主线。

### 17.5 低优先级：P/N 分开 skip

当前 metadata entry 同时保存 P/N mask，consumer 不分别跳过 P 和 N。
即使完全删除一半 BMMA，能够影响的主要是当前 `2.79%` 的 BMMA 阶段；
只要 P 或 N 任一非零，动态 weight gather 和 transpose 仍然必须执行。

因此 P/N 独立 skip 可以作为后续微优化，但不能解决当前 S8 回退。

## 18. 性能门禁

当前每层 S8 FC2 约为：

$$
\frac{158.646}{12}=13.220\ \mu s
$$

要击败 S7.2，必须满足：

$$
T_{\text{metadata}}
+T_{\text{activation fragment}}
+T_{\text{weight fragment}}
+T_{\text{BMMA}}
+T_{\text{epilogue}}
<6.058\ \mu s/layer
$$

当前各阶段每层约为：

| 阶段 | 每层时间 |
|---|---:|
| prefix | `0.676 us` |
| compaction | `1.006 us` |
| activation fragment | `1.750 us` |
| weight gather/fragment | `8.884 us` |
| BMMA | `0.368 us` |
| epilogue | `0.536 us` |

即使完全删除 prefix、compaction、activation fragment、BMMA 和 epilogue，
当前 weight fragment 单项仍不达标。因此新的 S8 候选首先必须证明：

```text
weight gather + weight fragment << 6 us/layer
```

然后才值得重新进入端到端 benchmark。

## 19. 代码索引

| 功能 | 文件与位置 |
|---|---|
| FC1 ST-BIF 与 P/N ballot | `torch_extension/w5a1_bgemm_kernel.cu:1134` |
| fused K32 metadata producer | `torch_extension/w5a1_bgemm_kernel.cu:1192` |
| S8 workspace shape | `torch_extension/native_w4_bgemm.py:125` |
| S8 权重 cache 生成 | `torch_extension/native_w4_bgemm.py:283` |
| runtime producer/consumer handoff | `deploy_runtime.py:4268` |
| runtime S8 FC2 dispatch | `deploy_runtime.py:4354` |
| segment prefix scan | `torch_extension/w4a2_sparse_fc2_kernel.cu:107` |
| K256 compaction | `torch_extension/w4a2_sparse_fc2_kernel.cu:407` |
| activation fragment | `torch_extension/w4a2_sparse_fc2_kernel.cu:456` |
| W4 gather/transpose | `torch_extension/w4a2_sparse_fc2_kernel.cu:488` |
| P/N BMMA | `torch_extension/w4a2_sparse_fc2_kernel.cu:530` |
| FP16 epilogue | `torch_extension/w4a2_sparse_fc2_kernel.cu:573` |
| CUDA launcher 与 shape checks | `torch_extension/w4a2_sparse_fc2_kernel.cu:1183` |
| phase-cycle profiler | `torch_extension/w4a2_sparse_fc2_kernel.cu:1270` |

## 20. 数据与复现来源

端到端与 phase breakdown：

```text
results/snn_s8_t1_latency_breakdown_gpu0_20260808.json
results/profiles/snn_s8_breakdown_s7_2_t1_gpu0_20260808.json
results/profiles/snn_s8_breakdown_s8_t1_gpu0_20260808.json
```

T1--T8 slot 与 K256 padding：

```text
results/snn_s8_slot_snapshot_t1_t8.json
```

完整 S8 优化轨迹与 benchmark 协议：

```text
docs/SNN_S8_TRANSPOSED_8X1_SPARSE_FC2_OPTIMIZATION_ZH.md
```

phase breakdown 使用只用于诊断的 `ProfilePhases=true` 编译期实例，通过
`clock64()` 记录六个阶段的 warp cycle。正常部署使用
`ProfilePhases=false`，不会执行计时代码。诊断 kernel 对全部 12 层 FC2
均已验证与未插桩输出逐元素一致。
