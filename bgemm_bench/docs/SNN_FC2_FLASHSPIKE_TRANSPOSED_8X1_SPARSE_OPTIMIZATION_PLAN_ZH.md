# SNN FC2：转置 GEMM + 8×1 结构化稀疏优化计划

> 状态：设计阶段，尚未修改 kernel
> 基线：S7.2 W4A2 SNN
> 优化范围：`fused FC1 + ST-BIF + sparse pack -> FC2 W4A2`
> 目标硬件：RTX 4090 / Ada
> 核心指令：
> `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`
> 正确性要求：P/N、W4 two's-complement plane 和 INT32 accumulator
> 语义不变；不引入 FP32 热路径；新旧 checkpoint 共用同一套加速代码

## 1. 结论

转置 GEMM 后使用 8×1 稀疏块是可行的，而且比原来的直接 16×1 方案更符合
`m16n8k256.row.col` 的 operand 结构。

关键不是把 8 行 activation 填进 BMMA 的 16 行并浪费一半 M 维，而是将 FC2：

$$
Y=AW
$$

改写为：

$$
Y^T=W^TA^T
$$

然后映射为：

| BMMA 维度 | 转置 FC2 中的含义 |
|---|---|
| M16 | 16 个 FC2 output channel |
| N8 | 8 个 token |
| K256 | 256 个压缩后的 active FC1 channel |
| A operand | W4 weight plane 的 `W^T` |
| B operand | P/N activation plane 的 `A^T` |
| D output | `Y^T` 的 `16 channels × 8 tokens` |

这样：

- 8×1 稀疏块正好对应 8 个 token 上的一个 K channel；
- `M16` 和 `N8` 都被完整利用；
- 不需要单独启动全局 transpose kernel；
- BMMA output 可在 epilogue 中直接写回原始 `[token, channel]` 布局；
- P/N 和 W4 仍使用 `and.popc + INT32` 精确计算。

相对于 16×1 方案，8×1 block 的 active 概率更低。在低密度近似下，compact
BMMA 数量可能下降到 16×1 方案的大约一半。

但最终能否快于当前 `5.646 us/层` 的 S7.2 FC2，仍取决于三个新增成本：

1. FC1 内 8×1 sparse encoding；
2. 任意 K index 的 W4 weight gather；
3. gather 后的 W4 bit transpose 和转置输出写回。

因此该方案应作为严格分阶段、可停止的实验，而不是预设一定加速。

## 2. 为什么直接 8×1 填 A operand 不合适

如果保持原始计算方向：

$$
Y_{M\times N}=A_{M\times K}W_{K\times N}
$$

则 BMMA A operand 的 M16 对应 16 个 token。

直接使用一个 8×1 block 时有两种做法：

### 2.1 只使用 M16 的一半

将 8 个 token 放入 M16 的上半部分，剩余 8 行补零。

缺点：

- tensor core M 维只有 50% 有效；
- 需要两次 BMMA 才能覆盖原来的 16 个 token；
- 8×1 block 更稀疏，但 instruction 数量和空算抵消收益。

### 2.2 将两个 M8 block 合并进同一个 M16

如果上下两个 M8 block 有不同的 active K list，则 BMMA 的 B operand 无法同时
为两组 row 使用不同 K permutation，因为同一次 BMMA 的 K256 和 B operand
由全部 16 行共享。

把两组 active K 取 union 后再计算，本质上又变回了 16×1 active criterion。

因此，8×1 的优势只有在转置 GEMM 后才能完整发挥：8 个 token 放到 BMMA 的
N8，16 个 output channel 放到 M16。

## 3. 转置 FC2 的精确映射

当前 FC2：

$$
A\in\{-1,0,+1\}^{197\times3072}
$$

$$
W\in\mathbb{Z}_{4}^{3072\times768}
$$

$$
Y\in\mathbb{R}^{197\times768}
$$

转置后：

$$
W^T\in\mathbb{Z}_{4}^{768\times3072}
$$

$$
A^T\in\{-1,0,+1\}^{3072\times197}
$$

$$
Y^T=W^TA^T\in\mathbb{R}^{768\times197}
$$

对于 BMMA 的一个逻辑 tile：

$$
D_{16\times8}
=
A_{\mathrm{BMMA},16\times256}
B_{\mathrm{BMMA},256\times8}
+
C_{16\times8}
$$

映射为：

$$
A_{\mathrm{BMMA}}
=
W^T[n:n+16,\ S_q]
$$

$$
B_{\mathrm{BMMA}}
=
A^T[S_q,\ m:m+8]
$$

其中 `S_q` 是当前 8 个 token 共同 active K list 中最多 256 个 K index。

BMMA 得到：

$$
D
=
Y^T[n:n+16,\ m:m+8]
$$

最后直接写回：

$$
Y[m+i,\ n+j]=D[j,i]
$$

这个转置只发生在寄存器/shared-memory epilogue 中，不产生额外 global-memory
中间 tensor。

## 4. 8×1 P/N 稀疏编码

对于第 `g` 个 token-8 group 和第 `k` 个 FC1 output channel，定义：

$$
P_{g,k}
=
\sum_{r=0}^{7}
[A_{8g+r,k}=+1]2^r
$$

$$
N_{g,k}
=
\sum_{r=0}^{7}
[A_{8g+r,k}=-1]2^r
$$

其中：

$$
P_{g,k},N_{g,k}\in[0,255]
$$

当：

$$
P_{g,k}\lor N_{g,k}\neq0
$$

这个 8×1 block 才写入 sparse slot。

M=197 需要：

$$
G_8
=
\left\lceil\frac{197}{8}\right\rceil
=25
$$

个 token group。最后一个 group 只有 5 个有效 token，其余 3 bit 必须为零。

### 4.1 推荐 ABI：一个 warp 对应一个 K32 segment

FC1 的一个 warp 有 32 个 lane。最自然的 producer ABI 不是 K64，而是让一个
warp 独占一个 `M8×K32` segment：

```text
uint8_t  segment_count[25][96]
uint32_t segment_entry[25][96][32]
```

因为：

$$
\frac{3072}{32}=96
$$

每个 segment 最多有 32 个 active K，因此 `segment_count` 使用 `uint8_t`
即可。

一个 8×1 block 完整打包进一个 `uint32_t`：

| bit | 字段 | 说明 |
|---|---|---|
| `0–7` | `positive_mask` | 8 个 token 中的正 spike |
| `8–15` | `negative_mask` | 8 个 token 中的负 spike |
| `16–20` | `local_k` | K32 segment 内的 lane，范围 `0–31` |
| `21–31` | 保留 | debug poison、版本或未来 flag |

编码公式为：

$$
\mathrm{entry}
=
P_8
\lor
(N_8\ll8)
\lor
(\mathrm{local\_k}\ll16)
$$

解码公式为：

$$
P_8
=
\mathrm{entry}\land255
$$

$$
N_8
=
(\mathrm{entry}\gg8)\land255
$$

$$
k
=
32\times\mathrm{segment\_id}
+
\left[
(\mathrm{entry}\gg16)\land31
\right]
$$

固定 slot 数仍然是：

$$
25\times96\times32=76800
$$

最大预分配 payload 为：

$$
76800\times4
=307200\ \mathrm{bytes}
\approx300\ \mathrm{KiB}
$$

count buffer 只有：

$$
25\times96
=2400\ \mathrm{bytes}
$$

因此 K32 相比 K64 不增加 entry 容量，只增加约 1.2 KiB count metadata。

线性地址为：

$$
\mathrm{count\_offset}
=
g\times96+s_{32}
$$

$$
\mathrm{entry\_offset}
=
\left(g\times96+s_{32}\right)\times32
+
\mathrm{rank}
$$

其中每个 `(g, s32)` 只由一个 warp 写，因此不需要 atomic。一个 lane 只对应
一个 K，所以同一 segment 中也不可能产生重复 K。

### 4.2 为什么 K32 比 K64 更适合 FC1 producer

如果使用 K64，一个 segment 需要两个 warp 合并：

1. 两个 warp 分别计算 K32 active count；
2. 第二个 warp 需要读取第一个 warp 的 count；
3. 两个 warp 需要 shared prefix；
4. 需要额外 CTA barrier；
5. 第二个 K32 的 compact rank 需要加第一个 count。

K32 则完全 warp-local：

1. 一个 warp 处理 32 个 K；
2. `__ballot_sync` 直接得到 active mask；
3. `__popc` 直接得到 count 和 lane rank；
4. active lane 连续写入自己的 segment；
5. lane 0 写 segment count；
6. 不需要跨 warp prefix 或 encoder 专用 CTA barrier。

consumer 需要扫描 96 个 count 而不是 48 个，但每个 count 只有 1 byte，而且
同一个 token group 的 active list 会被 CTA 中多个 warp 复用。与 FC1
多一个 barrier 相比，K32 通常是更合理的起点。

K64 仍应保留为 microbenchmark 对照，但不作为第一实现。

### 4.3 Segment 内的排序

对于同一个 K32 segment：

```text
lane 0 -> local_k 0
lane 1 -> local_k 1
...
lane 31 -> local_k 31
```

active lane 的 compact rank 为：

$$
\mathrm{rank}
=
\operatorname{popc}
\left(
\mathrm{active\_mask}
\land
\mathrm{lanemask\_lt}
\right)
$$

因此 segment 内 entry 按 `local_k` 严格升序。

consumer 按 `segment_id = 0...95` 扫描时，全局 K 也严格升序。这样不需要保存
16-bit global K index，并且相邻 selected K 更可能落在相同 weight cache line。

### 4.4 编码示例

假设：

```text
token group g = 3
K32 segment = 17
local_k = 5
```

8 个 token 的 spike 为：

```text
token 0: -1
token 1:  0
token 2: +1
token 3:  0
token 4:  0
token 5: +1
token 6:  0
token 7: -1
```

则：

```text
P8 = 0b00100100 = 0x24
N8 = 0b10000001 = 0x81
```

entry 为：

```text
entry = 0x00058124
```

对应的原始 FC1 channel 为：

$$
k
=
17\times32+5
=549
$$

consumer 解码后得到的非零项为：

```text
A[24, 549] = -1
A[26, 549] = +1
A[29, 549] = +1
A[31, 549] = -1
```

因为第 3 个 token group 从全局 row `3×8=24` 开始。

### 4.5 实际写入量

最大 300 KiB 只是固定容量，不代表每次都会写满。设真实 8×1 block density
为 `q8`，则 entry 写入量约为：

$$
B_{\mathrm{entry}}
=
25\times3072\times q_8\times4
$$

例如：

| 8×1 block density | active entry | entry payload |
|---:|---:|---:|
| `5%` | 3840 | 15.0 KiB |
| `6.54%` | 5023 | 19.6 KiB |
| `10%` | 7680 | 30.0 KiB |
| `15.9%` | 12211 | 47.7 KiB |
| `25%` | 19200 | 75.0 KiB |

此外每次固定覆盖 2400-byte count buffer。payload 的无效尾部不需要清零，因为
consumer 只能读取 `segment_count` 指定的 prefix。

## 5. 在 fused FC1 中生成 8×1 编码

当前 fused FC1 一个 CTA 负责：

```text
M32 × N64
```

FC1 的 N3072 正好是 FC2 的 K3072。因此一个 CTA 覆盖：

- 4 个 token-8 group；
- 2 个 K32 segment；
- 一共 8 个 `M8×K32` warp task。

当前代码先把 BMMA accumulator 重排为 row-major FP16，然后执行 ST-BIF：

- 每个 lane 对应一个 FC1 output channel；
- `accumulated = voltage + input_delta / threshold`；
- `accumulated >= 1` 且 tracer 未达到上限时发射 `+1`；
- `accumulated < 0` 且 tracer 允许时发射 `-1`；
- 更新 FP16 voltage；
- 更新 INT8 tracer；
- 对一行 K32 使用 ballot 生成 P/N word。

稀疏 encoder 必须直接使用这个最终 `code ∈ {-1,0,+1}`，不能重新量化
`input_delta`，也不能重新执行 threshold。

### 5.1 推荐高性能路径：warp 固定负责 M8×K32

推荐重新安排 ST-BIF epilogue 的 warp 遍历方式：

```text
warp 0: local M rows  0–7,  K columns  0–31
warp 1: local M rows  0–7,  K columns 32–63
warp 2: local M rows  8–15, K columns  0–31
warp 3: local M rows  8–15, K columns 32–63
warp 4: local M rows 16–23, K columns  0–31
warp 5: local M rows 16–23, K columns 32–63
warp 6: local M rows 24–31, K columns  0–31
warp 7: local M rows 24–31, K columns 32–63
```

对应关系为：

$$
\mathrm{local\_m8}
=
\mathrm{warp\_id}\gg1
$$

$$
\mathrm{k32\_half}
=
\mathrm{warp\_id}\land1
$$

$$
g
=
4\times\mathrm{cta\_m32}
+
\mathrm{local\_m8}
$$

$$
s_{32}
=
2\times\mathrm{cta\_k64}
+
\mathrm{k32\_half}
$$

$$
k
=
64\times\mathrm{cta\_k64}
+
32\times\mathrm{k32\_half}
+
\mathrm{lane}
$$

每个 lane 固定拥有一个 K channel，依次处理 8 个 row。lane 内只需要两个
8-bit register：

```text
positive_mask8
negative_mask8
```

每处理一个 row：

```text
if code > 0:
    positive_mask8 |= 1 << row_in_group
if code < 0:
    negative_mask8 |= 1 << row_in_group
```

8 行结束后，每个 lane 已经直接拥有一个 8×1 block，不需要再做 bit transpose。

### 5.2 推荐路径的伪代码

下面是逻辑伪代码，不是最终 CUDA 实现：

```text
local_m8  = warp_id >> 1
k32_half  = warp_id & 1
group     = cta_m32 * 4 + local_m8
segment   = cta_k64 * 2 + k32_half
local_k   = lane

P8 = 0
N8 = 0

for row8 in 0..7:
    local_row = local_m8 * 8 + row8
    global_row = cta_m32 * 32 + local_row
    global_k = cta_k64 * 64 + k32_half * 32 + lane

    if global_row < 197:
        input_delta = shared_half_values[local_row][k32_half * 32 + lane]
        voltage = load_fp16_voltage(global_row, global_k)
        tracer = load_int8_tracer(global_row, global_k)

        accumulated = voltage + input_delta * inverse_threshold

        code = 0
        if accumulated >= 1 and tracer < positive_limit:
            code = +1
        else if accumulated < 0 and tracer > negative_limit:
            code = -1

        store_fp16_voltage(accumulated - code)
        store_int8_tracer(tracer + code)
    else:
        code = 0

    P8 |= (code > 0) << row8
    N8 |= (code < 0) << row8

    if dual_output_validation:
        row_P_word = ballot(code > 0)
        row_N_word = ballot(code < 0)
        lane0 writes current fragment-major P/N

active = (P8 | N8) != 0
active_mask = ballot(active)
rank = popc(active_mask & lanemask_lt)
count = popc(active_mask)

if active:
    entry = P8 | (N8 << 8) | (local_k << 16)
    segment_entry[group][segment][rank] = entry

if lane == 0:
    segment_count[group][segment] = count
```

### 5.3 为什么推荐路径不需要 shared transpose

逐行 dense P/N 是：

```text
一个 row -> 32 个 K bit
```

8×1 sparse P/N 是：

```text
一个 K -> 8 个 row bit
```

如果同一个 lane 在 8 次循环中始终负责同一个 K，它可以直接把 8 个 code
累积成 P8/N8。这等价于在寄存器中“边生成边转置”，不需要：

- 先把 8 个 row word 写 shared；
- CTA barrier；
- 再由另一个 warp 读取；
- 显式 `8×32` transpose。

最终只需要一次 active ballot：

$$
\mathrm{active\_mask}
=
\operatorname{ballot}(P_8\lor N_8\neq0)
$$

以及：

$$
\mathrm{count}
=
\operatorname{popc}(\mathrm{active\_mask})
$$

### 5.4 对 ST-BIF 访存的影响

warp 固定 M8×K32 后，每次处理一个 row 时：

- 32 个 lane 读取连续 32 个 `shared_half_values`；
- 32 个 lane 读取连续 32 个 FP16 voltage；
- 32 个 lane 读取连续 32 个 INT8 tracer；
- 写回同样连续的 voltage/tracer。

因此单行内 global state IO 仍然合并。改变的是 warp 处理 row 的顺序，不是每行
内的访存连续性。

需要控制寄存器生命周期，不能一次把 8 行的：

- input；
- voltage；
- tracer；
- index；

全部预取到寄存器。推荐仍按 2 行或 4 行一组预取，保持 S3/S6 已验证的 partial
state prefetch 思路。

### 5.5 低风险路径：保留当前 ST-BIF 遍历并做 shared transpose

当前代码使用：

```text
item = warp + iteration * 8
local_row = item >> 1
local_word = item & 1
```

它会在不同 warp/iteration 之间交错产生 32 行、两个 K32 half 的 row word。

为了最小化调度修改，可以保留当前遍历：

1. lane 0 将每个 row 的 P/N word 写入 shared；
2. 完成所有 32 行后执行一次 CTA barrier；
3. 重新令一个 warp 对应一个 `M8×K32`；
4. 每个 lane 从 8 个 row word 取出自己的 bit；
5. 组成 P8/N8；
6. warp-local compact 到 K32 segment。

shared row-word buffer 为：

$$
32\ \text{rows}
\times
2\ \text{K32 halves}
\times
2\ \text{P/N planes}
\times
4\ \text{bytes}
=512\ \text{bytes}
$$

这一版本的优点是几乎不改变现有 ST-BIF/state prefetch 代码；缺点是增加：

- 512 B shared memory；
- 64 个 row-word shared store；
- 显式 bit transpose；
- 至少一次 CTA barrier。

### 5.6 两种 producer 的实验顺序

| 版本 | ST-BIF 遍历 | shared transpose | 新增 barrier | 用途 |
|---|---|---|---:|---|
| Encoder-A | 保持当前映射 | 需要，512 B | 至少 1 | 低风险正确性原型 |
| Encoder-B | warp 固定 M8×K32 | 不需要 | 0 个 encoder 专用 barrier | 最终性能候选 |

建议：

1. 先用 Encoder-A 证明 slot ABI、consumer 和 logits 正确；
2. 再实现 Encoder-B；
3. Encoder-B 必须与 Encoder-A 的 slots 逐 entry 相同；
4. 最终只保留性能更好的版本。

### 5.7 Global store 合并

active lane 的 rank 是连续的：

```text
active lane:  1, 4, 5, 11
compact rank: 0, 1, 2, 3
```

因此 entry store 为连续 `uint32_t`：

```text
segment_entry[..., 0]
segment_entry[..., 1]
segment_entry[..., 2]
segment_entry[..., 3]
```

即使原始 active K 很分散，写出的 sparse payload 仍然合并。

每个 warp 的 lane 0 固定写一个 1-byte count。count store 很小；如果实际 profile
显示 byte store transaction 浪费，可把四个相邻 count 打包成 `uint32_t`，但不能
为此引入跨 warp barrier。第一版使用独立 `uint8_t`。

### 5.8 Buffer 覆盖、清零和 kernel 顺序

不需要每个 timestep 对 300 KiB entry buffer 做 `memset`。

每个有效 `(token_group, K32_segment)` 恰好由一个 FC1 warp 负责，并且每个
timestep 都会覆盖其 `segment_count`，包括 count 为零的情况。

consumer 只能读取：

```text
entry[0 : segment_count]
```

旧 timestep 遗留在有效 prefix 之外的 entry 不可见。

FC1 producer 和 FC2 consumer 是同一 CUDA stream 中的相邻 kernel。consumer
启动时 producer kernel 已经完成，因此不需要额外 global fence。不能在两个不同
stream 上无 event 地消费同一个 slot buffer。

### 5.9 Tail 处理

M=197 时：

```text
token group 0–23: 每组 8 个有效 row
token group 24:   只有 row 192–196 有效
```

最后一个 group 的 `row8 = 5,6,7` 必须强制：

```text
code = 0
```

因此 P8/N8 的 bit 5–7 为零。

最后一个 M32 CTA 逻辑上还会产生 local M8 group 25–27，但它们超出
`ceil(197/8)=25`：

- 不写 entry；
- 不写越界 count；
- 不读取 voltage/tracer；
- 不产生 dense P/N。

K=3072 恰好能被 K32 和 K64 整除，因此当前 FC2 没有 K tail。ABI 仍应在模板
中保留 K 越界置零，避免未来 shape 复用时出错。

### 5.10 P/N 不重叠

同一个 ST-BIF code 只可能是 `-1、0、+1` 之一，因此必须保持：

$$
P_8\land N_8=0
$$

encoder debug 模式应统计：

```text
overlap_count += popc(P8 & N8)
reserved_bits_nonzero
count_overflow
out_of_order_k
```

任意一项非零都应直接使验证失败，不能静默回退。

### 5.11 从 slot 精确重建 P/N

验证 kernel 按以下方式重建：

1. 将测试用 plain P/N buffer 清零；
2. 遍历 25×96 个 segment；
3. 只读取 count 指定的 entry；
4. 解码全局 K；
5. 对 P8/N8 中的 8 个 bit 写回对应 row；
6. 将 plain P/N repack 为当前 fragment-major ABI；
7. 与现有 FC1 输出逐 word 比较。

必须报告：

```text
positive_word_diff
negative_word_diff
missing_event
duplicate_event
invalid_tail_bit
P_and_N_overlap
```

全部必须为零。

还需要 poison test：

1. 将 entry buffer 预填随机非零 poison；
2. producer 只更新 count 和有效 prefix；
3. consumer 运行；
4. 输出必须与无 poison 情况完全一致。

它证明 consumer 没有读取旧 timestep 的无效 tail。

### 5.12 新旧 checkpoint 为什么可以共用编码

encoder 的输入是 ST-BIF 已经决定的最终 `code`，而不是：

- checkpoint 的 bias allocation 参数；
- 未量化的 FC1 activation；
- DyHT 中间值；
- 重新计算的 threshold。

因此只要新旧 checkpoint 通过同一个 ST-BIF 语义得到相同格式的
`code ∈ {-1,0,+1}`，slot ABI 完全相同。checkpoint 差异只能影响哪些 entry
active，不能改变 encoder kernel 或数据格式。

### 5.13 Producer 需要单独统计的性能项

需要单独测量：

- ST-BIF 原有算术和 state IO；
- P8/N8 register accumulation；
- active ballot/popcount；
- entry global store；
- count global store；
- Encoder-A 的 shared transpose；
- Encoder-A 新增 barrier；
- Encoder-B 调度变化；
- registers/thread；
- shared memory/CTA；
- CTA/SM；
- fused FC1 总 latency 增量。

Encoder-B 的目标是：除了 active entry/count store 外，编码主要停留在寄存器和
warp primitive 中。

### 5.14 禁止 standalone builder

不能采用：

```text
FC1 写完整 P/N
    ->
单独 kernel 扫描 P/N
    ->
构造 8×1 slots
```

FlashSpike 已经证明独立 pack/CSR builder 会吞掉 sparse consumer 收益。当前项目
此前的 FC2 event/active-K 实验也得到了相同结论。

## 6. Compact K256 的构造

设一个 token-8 group 的 active K 为：

$$
S_g
=
\{k_0,k_1,\ldots,k_{L_g-1}\}
$$

consumer 不需要先生成一份全局 CSR row pointer。它按以下顺序直接流式读取：

```text
for segment_id in 0..95:
    count = segment_count[g][segment_id]
    for slot in 0..count-1:
        entry = segment_entry[g][segment_id][slot]
        local_k = (entry >> 16) & 31
        global_k = segment_id * 32 + local_k
        append(global_k, P8, N8)
```

由于 segment 和 segment 内 entry 都按 K 升序，得到的 `S_g` 天然有序。

consumer 只需要一个 256-entry ring/staging buffer。填满 256 个 entry 后立刻：

1. 构造一个 BMMA B operand；
2. gather 相同 256 个 K 的 W4；
3. 执行 BMMA；
4. 清空逻辑 staging count；
5. 继续扫描剩余 segment。

不需要把整个 `S_g` 写回 global memory。

每次取最多 256 个：

$$
S_{g,q}
=
\{k_{256q},\ldots,k_{256q+255}\}
$$

对最后不足 256 个的位置补零。

activation B operand 为：

$$
B_P[j,r]
=
[A_{8g+r,S_{g,q}[j]}=+1]
$$

$$
B_N[j,r]
=
[A_{8g+r,S_{g,q}[j]}=-1]
$$

其中：

$$
B_P,B_N\in\{0,1\}^{256\times8}
$$

weight A operand 的第 `b` 个 W4 plane 为：

$$
A_b[c,j]
=
\operatorname{bit}_b
\left(
W[S_{g,q}[j],n+c]
\right)
$$

其中：

$$
A_b\in\{0,1\}^{16\times256}
$$

对每个 W4 plane：

$$
C_b^P
=
\operatorname{popc}(A_b\land B_P)
$$

$$
C_b^N
=
\operatorname{popc}(A_b\land B_N)
$$

最终：

$$
C
=
\sum_{b=0}^{3}
c_b(C_b^P-C_b^N)
$$

其中：

$$
c_b=
\begin{cases}
1,&b=0\\
2,&b=1\\
4,&b=2\\
-8,&b=3
\end{cases}
$$

## 7. W4 gather layout

当前 packed weight 是为原始方向的连续 K256 B operand 优化的 fragment-major
布局。它不适合根据任意 K index 构造转置 GEMM 的 A operand。

建议在 checkpoint 加载阶段额外生成：

```text
W_kmajor[n64_block][k][weight_plane]
```

其中每个 `weight_plane` 是一个 `uint64_t`，保存当前 K 对应的连续 64 个
FC2 output channel bit。

对于一个原始 K：

$$
4\ \text{planes}
\times
64\ \text{bits}
=32\ \mathrm{bytes}
$$

对于一个 compact K256 tile 和一个 N64 CTA：

$$
256\times32
=8192\ \mathrm{bytes}
$$

即 8 KiB W4 payload。

这个布局的总大小与原始 W4 信息量相同：

$$
3072\times768\times4\ \mathrm{bits}
\approx1.125\ \mathrm{MiB/layer}
$$

12 层约为：

$$
13.5\ \mathrm{MiB}
$$

它是静态 weight cache，只能在 capture 前创建。

### 7.1 两种 weight gather 候选

需要 microbenchmark：

| 布局 | 方式 | 优点 | 风险 |
|---|---|---|---|
| `W_kmajor[k][N64 W4]` | selected K 加载连续 32 bytes | global load 合并好 | 需要 `K-major -> M16 row-major` bit transpose |
| `W_T_plane[N][K/32]` | 每个 output row gather selected K bit | A operand 天然按 row 组织 | selected K load 分散、cache request 多 |

主候选是第一种，因为每个 selected K 可以由一个 warp 完成连续读取。

## 8. 转置 sparse FC2 kernel

### 8.1 M64×N8 主几何

这里的 M/N 是转置输出 `Y^T` 的维度。

推荐第一版 CTA：

```text
CTA output: 64 output channels × 8 tokens
warps: 4
每个 warp: 16 channels × 8 tokens
grid.x: 768 / 64 = 12
grid.y: ceil(197 / 8) = 25
CTA count: 12 × 25 = 300
```

四个 warp：

- 共享同一个 token-8 active K list；
- 共享同一个 P/N B fragment；
- 分别负责不同的 16 个 output channel；
- 分别构造自己的四个 W4 A fragment。

### 8.2 M128×N8 候选

第二个候选：

```text
CTA output: 128 channels × 8 tokens
warps: 8
grid.x: 768 / 128 = 6
grid.y: 25
CTA count: 150
```

优点：

- metadata 和 activation B fragment 在 8 个 warp 间复用；
- CTA 数量减半；
- 同一个 token group 的 active list 重读次数减少。

风险：

- weight stage 增大；
- register 和 shared memory 可能限制 CTA/SM；
- 8 warp 同步尾延迟可能增大；
- 不同 compact tile 的 gather latency 更难隐藏。

第一版应先实现 M64，再比较 M128。

## 9. Shared memory 和双缓冲

### 9.1 M64×N8

一个 compact stage：

| 内容 | 大小 |
|---|---:|
| P/N B operand `256×8×2 bit` | 512 bytes |
| W4 A operand `64×256×4 bit` | 8 KiB |
| selected K/index 辅助区 | 约 512 bytes |
| 合计 | 约 9 KiB |
| 双缓冲 | 约 18 KiB |

### 9.2 M128×N8

一个 compact stage：

| 内容 | 大小 |
|---|---:|
| P/N B operand | 512 bytes |
| W4 A operand | 16 KiB |
| selected K/index 辅助区 | 约 512 bytes |
| 合计 | 约 17 KiB |
| 双缓冲 | 约 34 KiB |

M64 与当前 S7.2 FC2 的约 20 KiB shared-memory footprint 接近。M128 仍可能支持
多 CTA/SM，但需要结合寄存器而不是只看 shared memory。

## 10. 两类 bit transpose

### 10.1 Activation：8×256

slot 中的 `P8/N8` 是：

```text
一个 selected K -> 8 个 token bit
```

BMMA B operand 需要：

```text
一个 token column -> 256 个 selected K bit
```

因此每个 compact tile需要两次 `8×256` transpose。

由于只有 8 行，可以使用：

- 每 32 个 selected K 一次 warp ballot；
- 8 个 token column；
- 8 个 K32 group；
- P/N 两个 plane。

逻辑 ballot 数约为：

$$
8\times8\times2=128
$$

这一部分相对可控。

### 10.2 Weight：64×256

`W_kmajor` 提供：

```text
一个 selected K -> 64 个 output-channel W4 bit
```

BMMA A operand 需要：

```text
一个 output channel row -> 256 个 selected-K bit
```

对四个 W4 plane，需要完成 `64×256` bit transpose。

这是 consumer 的主要风险。候选实现：

1. 每个 warp 负责 16 output rows；
2. 每 32 个 selected K 为一组；
3. 使用 ballot 生成 A row 的 32-bit word；
4. 或使用 SWAR `32×32` transpose 降低 ballot 数；
5. 将结果写入与 `a[4]` fragment load 对齐的 shared layout。

必须单独 profile：

- global weight load transaction；
- transpose integer instruction；
- shared bank conflict；
- BMMA tensor pipe；
- gather 与 BMMA 是否能够双缓冲重叠。

## 11. 转置输出 epilogue

BMMA accumulator 对应：

```text
16 output channels × 8 tokens
```

模型需要：

```text
8 tokens × 16 output channels
```

不能先写 `Y^T` 到 global memory 再启动 transpose kernel。

两种 epilogue 候选：

### 11.1 Register shuffle 直接写

根据 BMMA accumulator lane mapping，通过 `__shfl_xor_sync` 将每个 token 的
相邻 channel 聚合成 half2/float2，然后直接写：

```text
output[token][channel]
```

优点：

- 不增加 shared memory；
- 不增加 CTA barrier。

风险：

- lane mapping 复杂；
- store coalescing 需要逐项验证。

### 11.2 1 KiB shared output transpose

M64×N8 CTA 暂存：

$$
8\times64\times2\ \mathrm{bytes}
=1\ \mathrm{KiB}
$$

流程：

1. warp 将 accumulator 转 FP16 并写 shared；
2. CTA 同步；
3. 线程按 token-major 连续 half2/float4 写 global。

优点：

- 容易保证 coalesced store；
- 正确性更容易验证。

风险：

- 增加一次 barrier；
- 增加 shared load/store。

第一版建议使用 shared output transpose 保证正确性，再用 register-only epilogue
优化。

scale 和 bias 按 FC2 output channel 定义。在转置 GEMM 中它们对应 BMMA 的
M row，因此每个 warp 可以复用同一 channel 的 FP16 scale/bias 处理 8 个 token。

## 12. 8×1 与 16×1 的计算量比较

### 12.1 Dense BMMA 基准

原始方向 dense BMMA tile 数，忽略 P/N 和 W4 plane 系数：

$$
I_{\mathrm{dense,orig}}
=
\left\lceil\frac{197}{16}\right\rceil
\times
\frac{768}{8}
\times
\frac{3072}{256}
$$

$$
=13\times96\times12
=14976
$$

转置方向：

$$
I_{\mathrm{dense,T}}
=
\frac{768}{16}
\times
\left\lceil\frac{197}{8}\right\rceil
\times
\frac{3072}{256}
$$

$$
=48\times25\times12
=14400
$$

两者基本相同；转置方向因 M/N tail 不同还少约 `3.8%` logical output tile。

### 12.2 Sparse 8×1

设第 `g` 个 token-8 group 的 active K 数量为 `L_g^(8)`：

$$
I_{\mathrm{sparse,8}}
=
48
\sum_{g=0}^{24}
\left\lceil
\frac{L_g^{(8)}}{256}
\right\rceil
$$

### 12.3 Sparse 16×1

设第 `h` 个 token-16 group 的 active K 数量为 `L_h^(16)`：

$$
I_{\mathrm{sparse,16}}
=
96
\sum_{h=0}^{12}
\left\lceil
\frac{L_h^{(16)}}{256}
\right\rceil
$$

### 12.4 代表性估算

FlashSpike 的旧模型统计中，FFN activation 的 8×1 block sparsity 为
`93.46%`，即 block density：

$$
q_8=6.54\%
$$

对应每个 M8 group 平均 active K：

$$
3072\times0.0654
\approx201
$$

通常只需要一个 compact K256 tile。

如果上下两个 M8 group 近似独立，则：

$$
q_{16}
=
1-(1-q_8)^2
\approx12.65\%
$$

对应：

$$
3072\times0.1265
\approx389
$$

通常需要两个 compact K256 tile。

此时：

$$
I_{\mathrm{sparse,8}}
\approx48\times25\times1
=1200
$$

$$
I_{\mathrm{sparse,16}}
\approx96\times13\times2
=2496
$$

因此：

$$
\frac{I_{\mathrm{sparse,8}}}
{I_{\mathrm{sparse,16}}}
\approx0.48
$$

也就是 8×1 转置路径的 logical compact BMMA 数约为 16×1 路径的一半。

这只是代表性估算。当前新旧 checkpoint 必须重新测量真实 8×1/16×1 分布，
不能直接使用 FlashSpike 的旧模型数据作为最终结论。

## 13. 为什么“block 更稀疏”不等于端到端一定更快

8×1 路径减少的是：

- compact K256 tile 数；
- P/N × W4 BMMA 数；
- 理想情况下的 W4 payload；
- activation sparse payload。

但增加了：

- token group 数从 13 增加到 25；
- segment count 和 metadata；
- 转置 GEMM 权重布局；
- W4 gather；
- W4 `64×256` bit transpose；
- 输出 `16×8 -> 8×16` epilogue；
- 可能更多 CTA 调度。

因此最终判断条件仍然是：

$$
T_{\mathrm{FC1\ encoder}}
+
T_{\mathrm{FC2\ sparse\ transpose}}
<
T_{\mathrm{current\ FC1\ pack}}
+
T_{\mathrm{current\ FC2}}
$$

不能只比较 BMMA instruction 数。

## 14. P/N sign-aware 优化

每个 compact tile 构建时分别对全部 P8 和 N8 做 OR reduction：

```text
positive_active = OR(all P8) != 0
negative_active = OR(all N8) != 0
```

如果负 plane 为空，跳过：

$$
4
$$

个 negative activation × W4-plane BMMA。

T1 中负 plane 历史上经常为空，因此必须保留这个优化。8×1 metadata 不应把
P/N 合并成普通 2-bit 数值后丢失 plane-level skip。

## 15. 正确性

对于原始 output：

$$
Y_{m,n}
=
\sum_{k=0}^{3071}
A_{m,k}W_{k,n}
$$

转置计算：

$$
Y^T_{n,m}
=
\sum_{k=0}^{3071}
W^T_{n,k}A^T_{k,m}
$$

因为：

$$
W^T_{n,k}=W_{k,n}
$$

$$
A^T_{k,m}=A_{m,k}
$$

两者逐元素完全相同。

W4A2 bit-plane 计算保持：

$$
Y_{m,n}
=
\sum_{b=0}^{3}
c_b
\left[
\operatorname{popc}(P_m\land W_{b,n})
-
\operatorname{popc}(N_m\land W_{b,n})
\right]
$$

所有 compact tile 在 INT32 中累加。最大绝对累加量不超过：

$$
3072\times8=24576
$$

远小于 INT32 范围，因此 K permutation 不会产生溢出，也没有浮点 reduction
顺序误差。

必须满足：

1. sparse slot 可重建出逐 bit 相同的 P/N；
2. selected K 同时作用于 weight 和 activation；
3. W4 signed-plane coefficient 不变；
4. INT32 accumulator 不变；
5. FP16 scale/bias 只在最终 epilogue 中执行一次；
6. FP16 voltage 和 INT8 tracer 更新不变；
7. `P & N == 0`；
8. token tail、K256 tail、channel tail 全部补零；
9. 输出直接写回 `[token, channel]`；
10. 新旧 checkpoint 使用同一个 encoder/consumer。

## 16. Dense fallback 和 dispatch

转置 sparse kernel 的 CTA 几何与当前 dense FC2 不同，因此不建议在一个 CTA
内部临时切换到当前 dense kernel。

### 16.1 实验阶段

FC1 同时输出：

1. 当前 fragment-major P/N；
2. 新的 8×1 segmented slots。

分别 capture：

- 当前 dense FC2 variant；
- 转置 sparse FC2 variant。

这样可以完成严格 A/B，不影响现有 fallback。

### 16.2 最终阶段

优先使用静态 layer/timestep allowlist：

- p99 稀疏率稳定且 sparse consumer 获益的层使用 8×1；
- 其余层继续使用当前 dense FC2；
- allowlist 在 capture 前确定；
- replay 中不读取 host density；
- 不动态分配；
- 不 rebuild weight cache。

如果所有 12 层、T1–T8 都稳定获益，可以将全部 FC2 切到 sparse path。

不建议第一版依赖 device conditional graph，因为当前环境的主要目标是先证明
kernel 本体收益。

## 17. CUDA Graph 和 Device-Tail 契约

capture 前预分配并填充：

```text
segment_count
segment_entry
W_kmajor
selected-K workspace
sparse FC2 shared/global workspace
```

replay 中禁止：

- tensor allocation；
- weight repack；
- standalone compaction；
- host 读取 segment count；
- host density dispatch；
- eager/PyTorch fallback；
- cache miss 后临时构建。

Device-Tail early-exit 不受矩阵转置影响，因为每个 timestep 的 graph 节点数量
仍然固定。只要新的 FC1 producer 和 FC2 consumer 完全在已有 timestep graph
内部，T1–T8 tail launch 契约可以保持不变。

## 18. 性能目标

当前基线：

| 项目 | S7.2 |
|---|---:|
| 单层 FC2 microbenchmark | `5.646 us` |
| T1 中 12 层 FC2 | `75.900 us` |
| T1 中 12 层 fused FC1 | `88.038 us` |
| T1 device time | `454.388 us` |

设：

$$
T_{\mathrm{new}}
=
T_{\mathrm{FC1}}
+
\Delta T_{\mathrm{encode}}
+
T_{\mathrm{sparse\ FC2}}
$$

需要满足：

$$
\Delta T_{\mathrm{encode}}
+
T_{\mathrm{sparse\ FC2}}
<
T_{\mathrm{dense\ FC2}}
$$

代表性目标：

| sparse FC2/层 | encoder 增量/层 | 12 层 T1 净节省 | T1 预估 |
|---:|---:|---:|---:|
| `3.0 us` | `0.4 us` | 约 `35 us` | 约 `7.7%` |
| `3.8 us` | `0.5 us` | 约 `24 us` | 约 `5.3%` |
| `4.8 us` | `0.5 us` | 约 `12 us` | 约 `2.6%` |
| `>=5.2 us` | `>=0.5 us` | 很小或为负 | 应停止 |

这些数字是设计目标，不是已有 benchmark。

## 19. 实验计划

### E0：真实 8×1/16×1 稀疏审计

针对新旧 checkpoint、T1–T8、至少 1000 张图片，逐层统计：

- scalar density；
- 8×1 P/N/union block density；
- 16×1 P/N/union block density；
- 每个 token group 的 active K；
- `ceil(active_K/256)`；
- p50、p95、p99、最大值；
- 8×1 和 16×1 的 logical BMMA count；
- sign-aware BMMA count；
- token tail 的 active K。

核心输出不是单一 sparsity，而是：

$$
I_{\mathrm{sparse,8}}
$$

与：

$$
I_{\mathrm{sparse,16}}
$$

### E0 门禁

1. 8×1 logical BMMA count 明显低于 16×1；
2. 多数候选层 p95 compact tile 数不高于 4；
3. 新旧 checkpoint 的候选层集合基本一致；
4. T1–T8 均存在稳定机会；
5. 不只依赖单张图片或全局平均值。

### E1：转置 dense W4 BMMA 原型

先不做稀疏，使用全部 12 个连续 K256 tile，实现：

$$
Y^T=W^TA^T
$$

目的：

- 单独验证 A/B operand 交换；
- 验证 W4 plane coefficient；
- 验证 P/N；
- 验证 BMMA accumulator lane mapping；
- 验证转置输出 epilogue；
- 测量转置方向本身的固定成本。

要求：

```text
max_abs = 0
mean_abs = 0
```

如果 dense-transposed 路径无法逐元素等价，不能继续进入 sparse 实现。

### E2：FC1 8×1 encoder-only

FC1 同时输出当前 P/N 和新 slots。

依次实现：

1. Encoder-A：保持当前 ST-BIF 遍历，使用 512 B shared transpose；
2. Encoder-B：warp 固定 M8×K32，寄存器直接生成 P8/N8。

验证：

- 从 slots 重建 P/N；
- `P & N == 0`；
- K index 单调；
- segment count 正确；
- Encoder-A/B slots 完全相同；
- tail 正确；
- poison test；
- 新旧 checkpoint 共用路径。

测量：

- P8/N8 register accumulation；
- Encoder-A 的 8×32 shared transpose；
- Encoder-A 的新增 CTA barrier；
- Encoder-B 的 ST-BIF 遍历变化；
- compact rank；
- global slot store；
- count store；
- registers/thread；
- shared memory；
- fused FC1 latency 增量。

### E2 门禁

建议：

$$
\Delta T_{\mathrm{encode}}
<
0.2
\times
T_{\mathrm{projected\ FC2\ saving}}
$$

### E3：W4 gather/transpose microbenchmark

单独比较：

1. `W_kmajor`；
2. `W_T_plane`；
3. ballot transpose；
4. SWAR `32×32` transpose；
5. M64 CTA；
6. M128 CTA；
7. 单缓冲；
8. 双缓冲；
9. register output transpose；
10. shared output transpose。

报告：

- weight load bytes；
- logical/global cache request；
- L1/L2 hit；
- integer instruction；
- shared conflict；
- BMMA 数；
- tensor pipe utilization；
- registers/thread；
- CTA/SM；
- kernel latency。

### E4：真实 sparse FC2 consumer

使用真实录制 slots，测试：

- 全零；
- 1 个 compact tile；
- 2 个 compact tile；
- 3–4 个 compact tile；
- 接近 dense；
- P-only；
- P/N 同时 active；
- token tail；
- layer 0–11；
- T1–T8。

要求输出逐元素精确一致。

### E4 门禁

1. 真实 p95 density 下 FC2 至少快于当前 `1.2×`；
2. sparse FC2 中位数明显低于 `5.646 us`；
3. 最慢候选层没有显著回退；
4. M64/M128 选择由 benchmark 决定；
5. 不能靠 FP16/FP32 accumulator 获得加速。

### E5：端到端双输出集成

协议：

- 同一进程；
- 同一 GPU；
- 同一图片；
- A/B/A/B；
- 同一 CUDA Graph measurement contract；
- T1–T8 Device-Tail；
- 至少 300 轮；
- 报告 median、p10、p90；
- kernel breakdown。

门禁：

1. T1–T8 logits 与 S7.2 完全一致；
2. T1 device time 至少下降 1%；
3. 每个 timestep 不得显著回退；
4. capture 后 allocation 为 0；
5. cache miss/rebuild 为 0；
6. 新旧 checkpoint latency 差距继续不超过 1%。

### E6：sparse-only allowlist

对稳定获益的 layer/timestep：

- FC1 停止写完整 P/N；
- 只写 8×1 slots；
- FC2 使用转置 sparse consumer。

对其余层保留当前 S7.2 路径。

重新测量移除双输出后的真实净收益。

### E7：ImageNet 50K

最终验证：

1. 新 checkpoint T1–T8 accuracy；
2. 旧 checkpoint T1–T8 accuracy；
3. 与 S7.2 逐样本预测一致；
4. 新旧 checkpoint 使用同一 kernel；
5. 保存完整 JSON、命令、profile 和 allowlist；
6. latency 使用完全相同的 Device-Tail 协议。

## 20. 停止条件

出现以下任一情况时停止扩大实现：

1. 真实 8×1 compact tile 数与 16×1 没有明显差异；
2. dense-transposed 原型无法逐元素等价；
3. W4 gather/transpose 使 sparse FC2 无法低于 `5.646 us`；
4. encoder 增量抵消 FC2 收益；
5. M64 和 M128 都因 register/shared 降到不合理 occupancy；
6. output transpose store 成为主要瓶颈；
7. 只有某一 timestep 或少量图片获益；
8. 新旧 checkpoint 需要不同 hot-path kernel；
9. 需要 FP32 consumer 才能保持精度；
10. 需要 host 动态 dispatch 才能避免回退。

## 21. 推荐实施顺序

推荐顺序为：

1. 真实 8×1/16×1 稀疏审计；
2. 转置 dense W4 BMMA 正确性原型；
3. FC1 producer-owned 8×1 encoder；
4. W4 gather layout microbenchmark；
5. M64 sparse consumer；
6. M128 对照；
7. 输出 epilogue 优化；
8. 双输出端到端；
9. sparse-only allowlist；
10. 新旧 checkpoint ImageNet 50K。

其中 E0 和 E1 是低成本硬门禁。只有它们通过后，才值得投入 W4
gather/transpose kernel。

## 22. 相关代码和文档

当前 BMMA helper：

- `src/bmma.cuh`

当前 W4A2 FC1/FC2：

- `torch_extension/w5a1_bgemm_kernel.cu`
- `src/pack.cuh`
- `docs/SNN_S7_2_INTEGER_CUTOFF_K256_PIPELINE_OPTIMIZATION_ZH.md`
- `results/profiles/s7_2_final_refined_biasalloc_t1_gpu0_20260807.json`

历史 FC2 稀疏实验：

- `docs/NON_TRAINING_OPTIMIZATION_REPORT.md`
- `docs/T4_BEATS_QANN_PLAN.md`
- `torch_extension/fc2_exact_sparse_kernel.cu`

FlashSpike 参考：

- `/home/kang_you/GPU_acceleration/kernel/FlashSpike/include/ternary_pack.cuh`
- `/home/kang_you/GPU_acceleration/kernel/FlashSpike/flashspike_packed_spmm.cu`
- `/home/kang_you/GPU_acceleration/kernel/FlashSpike/EXPERIMENT_STATUS.md`

旧 16×1 备选设计：

- `docs/SNN_FC2_FLASHSPIKE_16X1_SPARSE_OPTIMIZATION_PLAN_ZH.md`

新的主方案只复用 FlashSpike 的 producer-owned 8×1 encoding 思想。FC2
consumer 仍必须是本项目专用的 W4/P-N/INT32 BMMA 实现。
