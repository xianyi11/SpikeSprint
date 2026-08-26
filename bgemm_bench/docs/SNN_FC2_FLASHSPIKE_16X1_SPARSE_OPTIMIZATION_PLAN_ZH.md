# SNN FC2：FlashSpike 风格 16×1 结构化稀疏优化计划

> **方案状态：已被转置 8×1 主方案取代。**
> 本文保留为“不转置 GEMM、activation 放在 BMMA A operand”时的备选分析。
> 当前推荐方案请见
> `docs/SNN_FC2_FLASHSPIKE_TRANSPOSED_8X1_SPARSE_OPTIMIZATION_PLAN_ZH.md`。

> 状态：设计阶段，尚未修改 kernel  
> 基线：S7.2 W4A2 SNN  
> 目标算子：`FC1 + ST-BIF + pack -> FC2 W4A2`  
> 目标硬件：RTX 4090 / Ada  
> 正确性要求：新旧 checkpoint 共用一套代码；保持 P/N、W4 和 INT32
> accumulator 语义；不引入 FP32 热路径；最终 logits 与现有 S7.2
> 逐元素一致

## 1. 结论

这条路线值得实验，但不能直接复制 FlashSpike 当前的 kernel。

FlashSpike 仓库当前实现的是：

- `8×1` ternary block；
- 每个 block 使用 16 bit 保存 8 个 2-bit ternary code；
- consumer 使用 FP16 `mma.sync.m16n8k8`；
- 权重是 FP16 dense RHS。

当前 S7.2 则是：

- activation 使用正、负两个 1-bit plane；
- weight 使用四个 W4 bit-plane；
- consumer 使用 `m16n8k256` BMMA；
- accumulator 为 INT32；
- FC1 已经融合 ST-BIF 和 P/N pack。

因此可以复用的是 FlashSpike 的以下思想：

1. 稀疏编码由 FC1 producer 直接生成；
2. 不写 dense spike tensor；
3. 用固定容量、CUDA Graph 安全的 slot buffer 保存非零 block；
4. consumer 只处理非零 block。

不能直接复用的是：

1. FlashSpike 的 `8×1` ABI；
2. FP16 MMA consumer；
3. FP32 ST-BIF 状态路径；
4. 针对 FP16 RHS 的权重 gather 方法。

本项目需要重新设计成：

```text
16×1 P/N 稀疏编码
    +
W4 gather/repack
    +
m16n8k256 BMMA
```

最大的性能风险不是 activation 编码，而是把任意原始 K 对应的 W4
权重 gather 并重排成 BMMA 所需的 B fragment。

## 2. 当前基线

FC1 后的 ternary activation 形状为：

$$
A\in\{-1,0,+1\}^{197\times3072}
$$

FC2 权重为：

$$
W\in\mathbb{Z}_{4}^{3072\times768}
$$

FC2 输出为：

$$
Y=AW
$$

S7.2 当前数据流为：

```text
fused FC1 W4A2
    |
    +-- FP16 scale/bias
    +-- ST-BIF voltage/tracer 更新
    +-- 生成完整 P/N fragment-major bit-plane
    |
    v
FC2 W4A2
    |
    +-- 顺序加载 12 个连续 K256 tile
    +-- P/N × 四个 W4 plane
    +-- INT32 accumulator
    +-- FP16 scale/bias epilogue
```

当前性能为：

| 项目 | S7.2 |
|---|---:|
| 单层 FC2 microbenchmark | `5.646 us` |
| T1 中 12 层 FC2 合计 | `75.900 us` |
| T1 中 12 层 fused FC1 合计 | `88.038 us` |
| T1 device time | `454.388 us` |

数据来源：

- `docs/SNN_S7_2_INTEGER_CUTOFF_K256_PIPELINE_OPTIMIZATION_ZH.md`
- `results/profiles/s7_2_final_refined_biasalloc_t1_gpu0_20260807.json`

## 3. 为什么原来的 K256 跳过无效，但 16×1 压缩仍可能有效

此前的稀疏审计已经发现：

- FC2 activation 元素密度大约为 `2.14%`；
- 但原始连续 `M16×K256` fragment 的占用率约为 `98.6%`。

这意味着几乎每个连续 K256 tile 中都至少存在一个 spike，因此不能直接跳过
整个 K256 tile。

但是，一个非空 K256 tile 内可能只有很少的 K channel 真正活跃。例如：

```text
原始连续 K256 tile 0：20 个 active K
原始连续 K256 tile 1：15 个 active K
原始连续 K256 tile 2：18 个 active K
...
```

原路径仍然执行 12 个完整 K256 BMMA tile。16×1 路径则把所有 active K 从
不同连续 tile 中取出，重新组合成少量紧凑 K256 tile。

因此需要统计的不是原始 K256 tile 是否为空，而是：

$$
R_{\mathrm{TC}}
=
\frac{
\sum_{br}
\left\lceil
\mathrm{nnzb}_{16\times1}(br)/256
\right\rceil
}{
13\times12
}
$$

其中：

- `br` 是一个 M16 row block；
- `nnzb` 是这个 M16 block 中非零的 16×1 K column 数量；
- 分母 `13×12` 是当前 13 个 M16 block 各自执行 12 个连续 K256 tile。

## 4. 16×1 稀疏块定义

`16×1` 的含义是：

- 沿 M 方向取 16 个 token；
- 沿 K 方向只取一个 FC1 output channel；
- 这个 K channel 对应 FC2 权重的一行。

对于第 `br` 个 M16 block 和第 `k` 个 FC1 output channel，定义：

$$
P_{br,k}
=
\sum_{r=0}^{15}
[A_{16br+r,k}=+1]2^r
$$

$$
N_{br,k}
=
\sum_{r=0}^{15}
[A_{16br+r,k}=-1]2^r
$$

其中 `P` 和 `N` 都是 16-bit mask。

当：

$$
P_{br,k}\lor N_{br,k}\neq0
$$

这个 16×1 block 才需要写入稀疏 buffer。

每个非零 block 的最小信息为：

| 字段 | 大小 | 含义 |
|---|---:|---|
| `positive_mask` | 16 bit | 16 行中的正 spike |
| `negative_mask` | 16 bit | 16 行中的负 spike |
| `local_k` | 8 bit | 当前 K64 segment 中的位置 |
| 合计 | 5 bytes | 实际实现可按 8 bytes 对齐 |

P/N 必须继续分开，原因包括：

1. 保持当前 ternary 语义；
2. 保持 P/N 与四个 W4 bit-plane 的精确 INT32 计算；
3. T1 负 plane 经常为空，可以单独跳过 N plane BMMA；
4. 避免把 activation 改成会改变现有计算路径的普通 INT4 tensor。

## 5. Producer-owned segmented encoding

### 5.1 为什么不使用全局 CSR

FC1 当前一个 CTA 负责：

```text
M32 × N64
```

这里 FC1 的 N3072 正好是 FC2 的 K3072。因此一个 FC1 CTA 天然覆盖：

- 两个 M16 row block；
- 一个 K64 segment。

总共有：

$$
\left\lceil\frac{197}{16}\right\rceil=13
$$

个 M16 block，以及：

$$
\frac{3072}{64}=48
$$

个 K64 segment。

推荐使用固定 segmented layout：

```text
count[13][48]
local_k[13][48][64]
positive_mask[13][48][64]
negative_mask[13][48][64]
```

每个 FC1 CTA 只写自己负责的 segment，因此：

- 不需要不同 CTA 竞争同一个 `atomicAdd`；
- 不需要 prefix sum；
- 不需要单独启动 metadata builder；
- 不需要动态分配；
- 不需要清空全部 payload；
- 只需要每次覆盖 `count`；
- segment 顺序和 local K 顺序完全确定；
- 可以安全放在 CUDA Graph replay 中。

### 5.2 建议的物理布局

为了兼顾存储量和读取效率，推荐 SoA：

```text
uint8_t  segment_count[13][48]
uint8_t  segment_local_k[13][48][64]
uint32_t segment_pn_mask[13][48][64]
```

其中：

```text
segment_pn_mask =
    positive_mask |
    (negative_mask << 16)
```

每个 active block 的逻辑 payload 为 5 bytes。

最大固定容量为：

$$
13\times48\times64=39936
$$

个 slot。

固定容量只影响预分配空间，实际 global store 和 consumer 读取量仍然随
active block 数量变化。

## 6. 在 fused FC1 中生成编码

### 6.1 复用现有 ST-BIF 结果

现有 fused FC1 已经执行：

1. FC1 W4A2 BMMA；
2. FP16 scale/bias；
3. FP16 voltage 更新；
4. INT8 tracer 更新；
5. ST-BIF fire；
6. `__ballot_sync` 生成逐行 P/N 32-bit word；
7. 写入 fragment-major P/N。

新增编码不能重新读取 FC1 output，也不能再次执行 ST-BIF。

推荐流程：

```text
ST-BIF 得到 code
    |
    +-- 现有 row-wise P/N ballot
    |
    +-- 暂存 16 行的 ballot word
    |
    +-- 16×32 bit transpose
    |
    +-- 得到 column-wise P_mask16/N_mask16
    |
    +-- active ballot + popc rank
    |
    +-- 写入当前 CTA 独占的 segment
```

### 6.2 16×32 转置

当前 ballot 是：

```text
一行 × 连续 32 个 K channel
```

稀疏编码需要：

```text
一个 K channel × 连续 16 行
```

因此需要把 16 个 row word 转成 32 个 column mask。

可以：

1. 将 16 行 P/N row word 暂存到 shared memory；
2. 一个 warp 的 lane 对应一个 K column；
3. 每个 lane 读取 16 行对应 bit；
4. 组装成一个 `uint16_t P_mask` 和 `uint16_t N_mask`。

一个 `M32×K64` CTA 需要处理：

- 两个 M16 half；
- 每个 half 两个 K32 half；
- 共四个 `16×32` 转置。

可以由四个 warp 分别完成。

### 6.3 Segment 内 compaction

每个 warp 得到 32 个 column mask 后：

```text
active = (P_mask | N_mask) != 0
active_ballot = __ballot_sync(..., active)
rank = popc(active_ballot & lane_mask_lt)
count = popc(active_ballot)
```

active lane 将数据写到对应的 compact slot。

两个 K32 half 使用一个很小的 shared prefix 合并为同一个 K64 segment：

1. 两个 warp 分别写出自己的 active count；
2. 第二个 K32 half 的 slot offset 加上第一个 half 的 count；
3. 一个线程写出最终 K64 `segment_count`。

这样物理布局与前述 `[13][48]` K64 segment 保持一致，consumer 不需要把
96 个 K32 subsegment 再合并成 48 个 K64 segment。

### 6.4 Shared memory 生命周期

现有 FC1 使用 `shared_half_values` 完成 BMMA accumulator 到 row-major FP16
的重排。ST-BIF 消费对应数据后，这块 shared memory 的部分生命周期可以复用。

第一版应先使用独立的小型 row-word buffer，确认正确性和性能；第二版再做
shared memory alias，避免过早引入生命周期错误。

## 7. 如何重新组成 16×256 BMMA tile

设某个 M16 block 的 active 原始 K index 为：

$$
S=\{k_0,k_1,\ldots,k_{L-1}\}
$$

每次取最多 256 个：

$$
S_q
=
\{k_{256q},\ldots,k_{256q+255}\}
$$

构造紧凑 activation：

$$
A'_q[:,j]=A[:,S_q[j]]
$$

并且必须构造相同 permutation 的权重：

$$
W'_q[j,:]=W[S_q[j],:]
$$

于是：

$$
AW
=
\sum_q A'_qW'_q
$$

最后一个 compact tile 不足 256 个 slot 时，其余位置补零。

### 7.1 不能只压缩 activation

如果只把 activation 的 active K 重新排列，而继续加载原来连续 K256 的
权重，计算会变成：

$$
A'W_{\mathrm{wrong}}
$$

这不再等价于原始 FC2。

因此 activation compaction 和 weight gather 必须共享同一组原始 K index。

## 8. W4 gather layout

当前 W4 权重采用 fragment-major 布局，目的是让连续 K256 tile 可以直接使用
16-byte `cp.async` 搬入 shared memory。

任意 K compaction 会破坏这个连续性，因此需要在模型加载阶段额外生成一个静态
gather layout。

推荐逻辑布局：

```text
W_gather[n64_block][k][weight_plane][64 output bits]
```

对于一个原始 K：

- 当前 N64 tile 有 64 个 W4 weight；
- 四个 weight bit-plane；
- 每个 plane 使用 64 bit；
- 合计 32 bytes。

一个 compact K256 tile 的 W4 payload 为：

$$
256\times32=8192\ \mathrm{bytes}
$$

即 8 KiB。

这个布局只在 checkpoint 加载或 runtime cache 构建阶段生成一次，不能放到
CUDA Graph capture 或 replay 热路径。

## 9. BMMA consumer 设计

### 9.1 CTA 几何

推荐：

```text
CTA tile: M16 × N64
grid.x: 768 / 64 = 12
grid.y: ceil(197 / 16) = 13
threads: 256
```

共 156 个 CTA/层。

每个 CTA：

1. 读取本 M16 block 的 segment count；
2. 顺序收集 active slot；
3. 每积累 256 个 slot，构建一个 compact tile；
4. 重建 P/N `16×256` A fragment；
5. gather 相同 K index 的 W4 权重；
6. 重建四个 `256×64` W4 B fragment；
7. 执行 P/N × W4 BMMA；
8. 在 INT32 accumulator 中跨 compact tile 累加；
9. 最后执行一次现有 FP16 scale/bias epilogue。

### 9.2 BMMA 数量

每个 compact tile、每个 N8 warp 最多执行：

$$
4\ \text{weight planes}
\times
2\ \text{activation planes}
=8
$$

次 BMMA。

如果某个 compact tile 的负 plane 为空，则只执行四次正 plane BMMA。

因此 metadata 中还应保留：

```text
positive_active
negative_active
```

或者在构建 compact tile 时对所有 P/N mask 做一次 OR reduction。

### 9.3 Shared memory

一个 compact stage 约需要：

| 内容 | 大小 |
|---|---:|
| P/N activation `16×256×2 bit` | 1 KiB |
| W4 weight `256×64×4 bit` | 8 KiB |
| 合计 | 9 KiB |
| 双缓冲 | 18 KiB |

S7.2 当前 FC2 K256 双缓冲约为 20 KiB，因此 shared memory 不一定比当前路径
更差。

不过 bit transpose 可能增加寄存器 live range，仍需要通过 ptxas 和 NCU 确认：

- registers/thread；
- CTA/SM；
- achieved occupancy；
- tensor pipe utilization；
- shared bank conflict；
- long scoreboard stall。

## 10. 最大风险：W4 bit transpose

BMMA 使用：

```text
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
```

其中 B operand 是 column-major bit fragment。

但 gather 权重最自然的读取方式是：

```text
一个原始 K -> N64 的四个 bit-plane mask
```

这相当于 K-major。进入 BMMA 前必须转置为：

```text
每个 N column -> 256 个 compact K bit
```

对每个 compact tile，需要完成：

- P/N：`16×256` bit transpose；
- W4：四次 `256×64` bit transpose。

可能的实现方式包括：

1. shared-memory tiled bit transpose；
2. warp ballot 生成每个 N column 的 K32 word；
3. SWAR `32×32` bit transpose；
4. register shuffle 加 shared staging。

第一版建议实现和比较两个 consumer：

| consumer | 优点 | 风险 |
|---|---|---|
| W4 bit transpose + `m16n8k256` BMMA | 复用现有 W4A2/INT32 语义 | B transpose 可能很贵 |
| INT4 `m16n8k32` MMA | gather 逻辑可能更直接 | MMA 数量更多，可能增加寄存器和指令 |

主路径仍应以 W4 bit-plane BMMA 为目标，INT4 MMA 只作为性能对照。

## 11. 正确性保证

当前 W4A2 计算为：

$$
Y
=
\sum_{b=0}^{3}c_b
\left[
\operatorname{popc}(P\land W_b)
-
\operatorname{popc}(N\land W_b)
\right]
$$

其中 W4 two's-complement plane coefficient 为：

$$
c_b=
\begin{cases}
1,&b=0\\
2,&b=1\\
4,&b=2\\
-8,&b=3
\end{cases}
$$

16×1 compaction 只改变 K reduction 项的排列顺序，不改变参与求和的整数项。

必须保持：

1. P/N mask 逐 bit 完全一致；
2. W4 bit-plane 和原始 K index 一一对应；
3. accumulator 继续使用 INT32；
4. scale/bias 仍然只在最终 epilogue 中应用一次；
5. FP16 voltage 和 INT8 tracer 更新保持原样；
6. `P & N == 0`；
7. M=197 尾部 5 行补零；
8. K256 尾部 slot 补零。

最大整数累加量远小于 INT32 范围：

$$
3072\times8=24576
$$

因此 compact tile 的 permutation 不会引入整数溢出，也不会产生浮点 reduction
顺序误差。

由于编码发生在 ST-BIF 已经生成最终 `-1/0/+1` code 之后，它不依赖 bias
allocation 的实现来源。因此新旧 checkpoint 应共享同一个 encoder 和 consumer。

## 12. CUDA Graph 和 early-exit 契约

所有稀疏 buffer 必须在 capture 前预分配并缓存：

```text
segment_count
segment_local_k
segment_pn_mask
W_gather
consumer workspace
```

replay 中禁止：

- tensor allocation；
- weight repack；
- host 读取 `nnzb`；
- host density dispatch；
- CSR prefix sum；
- cache rebuild；
- fallback 到 PyTorch eager。

如果需要 dense/sparse hybrid，选择必须发生在 device 内，或者由 capture 前确定的
layer/timestep allowlist 决定。

Device-Tail early-exit 不需要改变，因为每个 timestep 内的 FC1 和 FC2 graph
节点数量仍然固定。

## 13. Dense fallback

第一阶段应让 FC1 同时输出：

1. 当前完整 fragment-major P/N；
2. 新的 16×1 segmented encoding。

这样 sparse consumer 可以根据本 M16 block 的 `nnzb` 做 CTA-uniform 选择：

```text
低密度 -> compact gather-BMMA
高密度 -> 当前 dense K256 pipeline
```

不能让同一个 warp 内不同 thread 选择不同路径。

第一版保留双输出是为了：

- 精确对照；
- 支持 worst-case fallback；
- 找到正确 density threshold；
- 防止某些 layer/timestep 稀疏率不足。

但是双输出会增加 FC1 store。最终版本应根据统计结果选择：

### 方案 A：静态 allowlist

只对长期满足收益条件的 layer/timestep 使用 sparse-only 输出，其余层保持 dense。

优点：

- 没有 per-image host dispatch；
- sparse 层可以停止写完整 P/N；
- CUDA Graph 简单。

### 方案 B：同 kernel hybrid

FC1 同时写两种格式，FC2 CTA 根据 `nnzb` 自行选择。

优点：

- 可以适应输入相关稀疏率。

缺点：

- FC1 永久承担双输出开销；
- 稀疏层仍写完整 P/N；
- 可能抵消 FC2 收益。

建议先用方案 B 完成实验，最终产品路径优先考虑方案 A。

## 14. 存储和访存模型

当前完整 P/N 的理论有效数据量约为：

$$
197\times3072\times2\ \mathrm{bit}
\approx147.8\ \mathrm{KiB}
$$

实际 fragment-major buffer 还包含 M/K padding。

16×1 sparse payload 在 block density 为 `d` 时约为：

$$
13\times3072\times d\times5\ \mathrm{bytes}
$$

例如：

| 16×1 block density | active block 数 | 约 payload |
|---:|---:|---:|
| 5% | 1997 | 9.8 KiB |
| 10% | 3994 | 19.5 KiB |
| 25% | 9984 | 48.8 KiB |
| 50% | 19968 | 97.5 KiB |

固定 buffer 的最大容量约为 200 KiB，但实际写入和读取只遍历 active prefix。

对于每个 `M16×N64` CTA：

- 当前 dense FC2 读取 12 个连续 W4 K256 tile；
- 每个 K256 W4 tile 约 8 KiB；
- 总 weight payload 约 96 KiB。

如果 compact 后只剩：

| compact tile | W4 payload |
|---:|---:|
| 1 | 8 KiB |
| 2 | 16 KiB |
| 3 | 24 KiB |
| 4 | 32 KiB |

但这些是 gather load，不能只按字节数与连续 `cp.async` 比较。

## 15. 性能模型和目标

当前每个 M16 block 原则上执行 12 个 K256 tile。若某个 block 的 active
16×1 数量为 `L`，稀疏 tensor-core work ratio 为：

$$
r(L)=
\frac{\lceil L/256\rceil}{12}
$$

| active 16×1 数量 | compact K256 tile | tensor-core work ratio |
|---:|---:|---:|
| `1–256` | 1 | 8.3% |
| `257–512` | 2 | 16.7% |
| `513–768` | 3 | 25.0% |
| `769–1024` | 4 | 33.3% |
| `1025–1536` | 5–6 | 41.7%–50.0% |
| `>1536` | 7–12 | 收益风险高 |

FC2 latency 不会按 BMMA 数量线性下降，因为仍然存在：

- metadata 扫描；
- A bit transpose；
- W4 gather；
- B bit transpose；
- compact tile padding；
- epilogue；
- kernel launch 和 CTA 调度固定开销。

建议把以下结果作为初始目标，而不是承诺：

| 实际 `R_TC` | 可能的单层 FC2 | 可能的 T1 净收益 |
|---:|---:|---:|
| `≤0.20` | `2.5–3.5 us` | `20–35 us` |
| `0.30–0.50` | `3.5–5.0 us` | `8–20 us` |
| `>0.60` | 接近或慢于 dense | 应 fallback |

如果 T1 净减少 20 us：

$$
\frac{454.388}{454.388-20}
\approx1.046
$$

即约 `4.6%` 加速。

如果 T1 净减少 35 us：

$$
\frac{454.388}{454.388-35}
\approx1.083
$$

即约 `8.3%` 加速。

### 15.1 为什么不能直接套用 FlashSpike 的加速比

FlashSpike 在 5% block density 下报告：

| 项目 | latency |
|---|---:|
| dense FP16 MM | `0.01979 ms` |
| packed FP16 MM | `0.00873 ms` |

但当前 S7.2 W4 FC2 单层已经只有：

```text
0.005646 ms
```

即当前 dense W4 kernel 已经比 FlashSpike 的 packed FP16 consumer 更快。

此外，FlashSpike 的较大端到端收益还包含：

- 避免独立 FP32 ST-BIF；
- 避免 dense spike tensor；
- producer 和 pack 融合。

而当前 fused FC1 已经完成这些主要融合。因此本项目真正可新增的收益主要来自：

1. 减少 FC2 BMMA；
2. 减少 FC2 权重读取；
3. 减少完整 P/N 写入和读取，前提是最终能够采用 sparse-only 路径。

## 16. 实验阶段

### 16.1 E0：真实 16×1 稀疏率审计

先不修改计算语义，针对新旧 checkpoint、T1–T8、至少 1000 张真实图片统计：

- scalar sparsity；
- 8×1 block sparsity；
- 16×1 block sparsity；
- 每层、每 timestep、每 M16 block 的 `nnzb`；
- `ceil(nnzb/256)`；
- P plane `nnzb`；
- N plane `nnzb`；
- P/N union `nnzb`；
- p50、p95、p99、最大值；
- `R_TC`；
- 最后一个 M16 tail 的分布。

必须按层报告，不能只报告全模型平均值。稀疏率很差的层应直接从候选列表移除。

### E0 门禁

至少满足：

1. 多数候选层的 p95 `R_TC <= 0.5`；
2. 稀疏率在真实图片间没有巨大波动；
3. 新旧 checkpoint 的候选层集合基本一致；
4. T1–T8 中不能只在单个 timestep 有效。

### 16.2 E1：encoder-only 双输出

在 fused FC1 中增加 segmented encoding，但 FC2 仍使用当前 dense 路径。

验证：

1. 从 sparse encoding 重建 P/N；
2. 与原始 P/N fragment 逐 bit 比较；
3. 检查 `P & N == 0`；
4. 检查 segment 内 K 升序；
5. 检查 segment count；
6. 对 buffer 做 poison test，证明只读取有效 prefix。

性能报告：

- FC1 原始 latency；
- FC1 加 encoder 后 latency；
- bit transpose 时间；
- compaction/store 时间；
- register/thread；
- shared memory/CTA；
- CTA/SM。

### E1 门禁

建议：

$$
T_{\mathrm{encoder\ overhead}}
<
0.2
\times
T_{\mathrm{projected\ FC2\ saving}}
$$

如果 encoder 本身已经消耗大部分预计收益，应停止进入端到端集成。

### 16.3 E2：consumer-only microbenchmark

使用真实 FC1 输出录制的 slot buffer，分别测试：

1. 当前 S7.2 dense FC2；
2. W4 gather + BMMA consumer；
3. 可选 INT4 MMA consumer；
4. 不同 `nnzb` density；
5. P-only；
6. P/N 同时活跃；
7. M=197 tail；
8. 全零 block；
9. 接近 dense 的 worst case。

要求输出逐元素精确相同：

```text
max_abs = 0
mean_abs = 0
```

同时测量：

- metadata load；
- activation transpose；
- weight gather；
- weight transpose；
- BMMA；
- epilogue；
- 总 kernel time。

### E2 门禁

1. 候选真实 density 下 sparse consumer 至少快于 dense `1.2×`；
2. 找到明确的 dense/sparse crossover；
3. worst case 可以安全 fallback；
4. 不允许通过 FP16/FP32 accumulation 换取表面加速。

### 16.4 E3：双输出 hybrid 端到端

FC1 同时输出 dense P/N 和 sparse encoding。FC2 根据 CTA 的 `nnzb` 选择路径。

测试协议：

- 同进程；
- 同 GPU；
- 同图片；
- 同 checkpoint；
- A/B/A/B；
- CUDA Graph 同协议；
- Device-Tail T1–T8；
- kernel breakdown；
- 300 轮或更高稳定测量；
- 报告 median、p10、p90 和标准差。

### E3 门禁

1. 新旧 checkpoint T1–T8 logits 均与 S7.2 完全一致；
2. T1 device time 至少下降 1%；
3. 所有 timestep 均不得显著回退；
4. capture 后 timed allocation 为 0；
5. runtime cache miss 为 0；
6. 新旧 checkpoint latency 差距继续控制在 1% 内。

### 16.5 E4：sparse-only allowlist

对稳定高稀疏的 layer/timestep：

- FC1 不再写完整 P/N；
- 只写 16×1 sparse encoding；
- FC2 只走 sparse consumer。

对稀疏率不足的层：

- 保持当前 dense FC1 P/N；
- 保持当前 S7.2 FC2。

重新测量 sparse-only 后的 FC1 store、FC2 read 和端到端 latency。

### 16.6 E5：ImageNet 50K

最终需要：

1. 新 checkpoint 完整 ImageNet 50K；
2. 旧 checkpoint 完整 ImageNet 50K；
3. T1–T8 accuracy；
4. 与 S7.2 逐样本预测一致；
5. latency 使用同一 measurement contract；
6. 记录 sparse layer allowlist 和 density threshold；
7. 保存原始 JSON、kernel profile 和重现命令。

## 17. 停止条件

出现以下任一情况时，不应继续扩大实现：

1. 真实 p95 `R_TC > 0.6`；
2. W4 gather/transpose 使 sparse FC2 无法快于 `5.646 us`；
3. encoder 增量大于 FC2 节省；
4. dual-output 是唯一能保证性能稳定的方式，但其 store 开销抵消收益；
5. register 增长使 FC2 降到 1 CTA/SM 且总延迟回退；
6. 新旧 checkpoint 需要两套不同 hot-path kernel；
7. 需要 FP32 consumer 才能保持精度；
8. 需要 host density dispatch，破坏 CUDA Graph/Device-Tail 路径。

## 18. 推荐实施顺序

推荐严格按以下顺序推进：

1. 先完成真实 16×1 稀疏审计；
2. 再实现 producer-owned segmented encoder；
3. 证明 encoder 可以精确重建现有 P/N；
4. 单独实现 W4 gather-BMMA consumer；
5. 对 W4 BMMA 和 INT4 MMA 做 microbenchmark；
6. 找到真实 crossover threshold；
7. 集成双输出 hybrid；
8. 最后才移除允许层的完整 P/N 输出；
9. 完成新旧 checkpoint T1–T8 和 ImageNet 50K 验证。

不建议第一步就替换整个 FC2，因为当前 `5.646 us` 的 W4 dense kernel 已经是一个
很强的基线。必须分别证明：

$$
T_{\mathrm{encoder}}
+
T_{\mathrm{sparse\ FC2}}
<
T_{\mathrm{current\ pack}}
+
T_{\mathrm{dense\ FC2}}
$$

然后才能认定 16×1 稀疏是端到端正优化。

## 19. 相关代码和数据

当前 S7.2 FC1/FC2：

- `torch_extension/w5a1_bgemm_kernel.cu`
- `src/pack.cuh`
- `docs/SNN_S7_2_INTEGER_CUTOFF_K256_PIPELINE_OPTIMIZATION_ZH.md`
- `results/profiles/s7_2_final_refined_biasalloc_t1_gpu0_20260807.json`

当前已归档的 FC2 稀疏实验结论：

- `docs/NON_TRAINING_OPTIMIZATION_REPORT.md`
- `docs/T4_BEATS_QANN_PLAN.md`
- `torch_extension/fc2_exact_sparse_kernel.cu`

FlashSpike 参考：

- `/home/kang_you/GPU_acceleration/kernel/FlashSpike/include/ternary_pack.cuh`
- `/home/kang_you/GPU_acceleration/kernel/FlashSpike/flashspike_packed_spmm.cu`
- `/home/kang_you/GPU_acceleration/kernel/FlashSpike/EXPERIMENT_STATUS.md`

FlashSpike 中最值得复用的是 producer-owned encoding 和避免 standalone
metadata builder 的原则；其 FP16 MMA consumer 和 `8×1` 数据格式不能作为
当前 W4A2 SNN 的直接实现。
