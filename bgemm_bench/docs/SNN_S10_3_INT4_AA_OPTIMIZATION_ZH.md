# S10.3：AA 原生 INT4 Tensor Core 优化报告

> 后续的 INT16 AV state、2-bit attention tracer 和 T1 cutoff 专化已经在
> S10.4 完成，详见
> `bgemm_bench/docs/SNN_S10_4_COMPACT_AA_STATE_OPTIMIZATION_ZH.md`。

## 1. 结论

S10.3 已经在 S10 的全部 block、全部 timestep 上启用，不是只选择某一层或某一个 timestep 的特殊调度。

核心改动是：

- fused QKV + ST-BIF producer 直接生成 AA 所需的 signed-INT4 Q/K/V；
- AA 的 QK 和 AV 从 `IMMA.16816.S8.S8` 切换到原生
  `IMMA.16864.S4.S4`；
- K/V 按 Tensor Core lane 顺序存储，避免 consumer 内临时 transpose；
- attention tracer 改成容量不变的 lane-major `uint32` 持久布局；
- K/V 使用寄存器 ping-pong 双缓冲，不使用没有复用价值的 shared-memory
  `cp.async` staging；
- Q、attention tile、cutoff 和 accumulator 分别使用适合其复用方式的
  shared-memory 布局。

RTX 4090 上的最终结果如下。

| 范围 | S10 | S10.3 | 结果 |
|---|---:|---:|---:|
| AA T1 单算子 | 5.393 us | 3.901 us | 1.382x，减少 27.65% |
| AA steady 单算子平均 | 7.828 us | 6.603 us | 1.185x，减少 15.65% |
| 端到端 T1 | 0.431030 ms | 0.413281 ms | 1.043x，减少 4.12% |
| 端到端 T2 | 0.899375 ms | 0.880104 ms | 1.022x，减少 2.14% |
| 端到端 T8 | 3.791337 ms | 3.747034 ms | 1.012x，减少 1.17% |

这里的单算子和端到端数字都是正、反捕获顺序两次正式实验的 median
平均值。端到端 1000 张 ImageNet 子集上，T1--T8 的 logits 均逐元素完全
相同，prediction agreement 为 100%，Top-1 变化为 0 pp。

因此 S10.3 是已通过正确性和端到端性能门禁的正优化。

## 2. S10 与 S10.3 的计算合同

S10 的 AA 完成两个矩阵乘：

$$
S_t = Q_t K_t^T
$$

以及：

$$
O_t = A_t V_t
$$

其中 ViT-B/16 的实际尺寸是：

| 矩阵乘 | 实际尺寸 | padding 后尺寸 |
|---|---|---|
| QK | $197\times64$ 乘 $64\times197$ | $208\times64$ 乘 $64\times208$ |
| AV | $197\times197$ 乘 $197\times64$ | M=208，K 的存储有效范围为 224，指令范围为 256 |

S10 使用 INT8 Tensor Core，单条指令为：

```text
mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32
```

S10.3 使用 signed INT4 Tensor Core，单条指令为：

```text
mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
```

这不是近似量化。Q/K/V 的累计离散状态本来就是整数，部署 checkpoint 的
范围是 $[-2,2]$，S10.3 的通用输入合同检查为 $[-8,7]$。因此它们可以无损
写成 4-bit two's-complement nibble，乘法仍然累加到 INT32：

$$
\operatorname{INT32Acc}(Q_{s4}K_{s4}^T)
=
\operatorname{INT32Acc}(Q_{s8}K_{s8}^T)
$$

$$
\operatorname{INT32Acc}(A_{s4}V_{s4})
=
\operatorname{INT32Acc}(A_{s8}V_{s8})
$$

所以 S10.3 改变的是物理存储和 Tensor Core 指令，不改变神经元语义、cutoff、
累加顺序或输出值。

## 3. Producer：不增加独立 pack kernel

如果先生成 INT8 Q/K/V，再启动独立 kernel 做 INT4 pack，那么 launch、读取
INT8 和写回 INT4 很容易抵消 AA 的收益。因此 S10.3 把 pack 融合进已有的
QKV linear + ST-BIF producer。

producer 在算出 4 个相邻神经元的下一时刻 tracer 后，同时完成：

```text
W4A2 QKV linear
  -> FP16 voltage update
  -> INT8 cumulative/tracer update
  -> signed-INT4 nibble pack
  -> 直接写入 AA consumer-native layout
```

当前仍保留 INT8 cumulative state 作为 producer 下一 timestep 的神经元状态；
INT4 是供 AA 读取的 consumer view。它不是一次额外 kernel，也没有 INT8 到
INT4 的独立 DRAM round-trip。

### 3.1 Q 布局

Q 保持 row-major：

```text
uint8 Q_s4[BH][208][32]
```

每个 byte 保存两个 signed INT4 数：

```text
bits 0..3 : value[2i]
bits 4..7 : value[2i+1]
```

producer 使用对齐的 `uint16` 写出连续 4 个 Q 值。

### 3.2 K 布局

K 的逻辑 shape 仍可扁平表示为：

```text
uint8 K_s4[BH][208][32]
```

但物理顺序不是 row-major，而是：

```text
[BH][N8][half][lane][uint32]
```

相邻线程先用 `__shfl_down_sync` 合并 8 个 signed INT4，然后直接以一个
`uint32` 写到 `m16n8k64` 的 B fragment 顺序。consumer 每个 half 的 32 个
lane 恰好形成连续 128-byte warp transaction。

### 3.3 V 布局

V 的扁平 shape 为：

```text
uint8 V_s4[BH][64][128]
```

物理顺序是：

```text
[BH][output_N8][K64_stage][half][lane][uint32]
```

producer 复用 QKV epilogue 中已经存在的 shared transpose 生命周期：先把
V tracer 放入已经失效的 transpose slot，再由 CTA 内线程把相邻 8 个 token
打成 `uint32`，直接写出 consumer-native fragment。K=224--255 的固定尾部在
最后一个真实 CTA 内清零，不增加新 launch。

### 3.4 Producer 实测成本

| 阶段 | S10 | S10.3 | S10.3 额外成本 |
|---|---:|---:|---:|
| init | 4.218 us | 4.253 us | 0.036 us，+0.85% |
| steady | 4.364 us | 4.470 us | 0.106 us，+2.42% |

这是一个完整 fused QKV producer 的成本，不是单次 nibble 指令成本。其额外
成本已包含在后面的端到端结果中。

## 4. AA 的 CTA 与 tiling

最终配置为：

```text
grid  = (1, 13 row tiles, 12 heads) = 156 CTA
block = 256 threads = 8 warps
CTA output row tile = M16
```

每个 CTA 负责一个 head 的 16 个 query row，并依次完成 QK、attention
ST-BIF、AV、after-attention ST-BIF 和 projection P/N pack。

### 4.1 QK

197 个真实 key token 需要：

$$
\left\lceil\frac{197}{8}\right\rceil=25
$$

个 N8 tile。每个 N8 tile 的 K=64 正好由一条 `m16n8k64` 完成，所以每 CTA：

$$
N_{\mathrm{QK\ MMA}}=25
$$

原来的第 26 个 N8 tile 完全属于 padding，S10.3 连同 K 读取、MMA、cutoff
查询和 state 更新一起跳过，而不是执行一次乘零。

### 4.2 AV

输出 head dimension 为 64，因此有 8 个 N8 输出 tile；K 轴按 4 个 K64
stage 处理：

$$
N_{\mathrm{AV\ MMA}}=8\times4=32
$$

最后一个 K64 stage 中，A 的 K=224--255 是零；对应的 A fragment 直接置零，
不读取越界 shared 数据。

每 CTA 的总 Tensor Core 指令为：

$$
25+32=57
$$

SASS/NCU 的动态计数是：

$$
\frac{8892}{156}=57
$$

而 S10 INT8 路径为：

$$
\frac{32448}{156}=208
$$

因此 Tensor Core 指令数减少：

$$
1-\frac{57}{208}=72.60\%
$$

### 4.3 为什么保留 8 warps/CTA

8 个 warp 可以在 AV 阶段一一对应 8 个 N8 输出 tile；在 QK 阶段则分 4
个 wave 覆盖 25 个 N8 tile。实验过 `16 warps/CTA`，但 M16 的 AV 只有 8
个有用 output warp，多出的线程不能增加 AV 并行度，反而降低同一 SM 可驻留
的 CTA 数并增加同步成本，因此最终保留 8 warps。

RTX 4090 有 128 个 SM，而整个 kernel 只有 156 个 CTA。最终 achieved
occupancy 约 20%，主要由小 grid 的一波半执行决定，不是 register 或 shared
memory 容量不足。因此本次没有为了提高理论 occupancy 而牺牲每 CTA 效率。

## 5. Global memory、shared memory 与 pipeline

### 5.1 Q：shared staging

steady 路径把当前 M16 Q tile 合作载入 shared memory，并采用 48-byte row
pitch：

```text
Q shared = 16 x 48 bytes = 768 bytes
```

逻辑数据每行只有 32 byte；额外 padding 使 lane 映射均匀分布到 32 个 shared
bank。Q fragment 随后驻留寄存器并在多个 N8 tile 间复用。

T1 是编译期独立 specialization，没有历史状态读取；实测 Q 直接 global 到
register 更快，因此 T1 编译器消除了这 768-byte shared staging。代价是 8 个
warp 分别读取同一份 512 B Q tile，即源码级 payload 为 4096 B；cache 命中后
仍比 shared staging 更适合很短的 init 路径。

### 5.2 K/V：register ping-pong 双缓冲

K/V fragment 不在 warp 间共享：

- 一个 K N8 fragment 只由负责该 N8 的 warp 使用；
- 一个 V output-N8 fragment 只由负责该输出 tile 的 warp 使用。

因此最终没有把 K/V 强制搬到 shared memory。每个 warp 使用两个 register
fragment buffer：

```text
load fragment i+1 into register buffer[(i+1)&1]
  ||
mma fragment i from register buffer[i&1]
  ||
attention/neuron update for fragment i
```

这仍然是双缓冲和软件流水，只是缓冲位置是 register，而不是 shared memory。
它避免了每个 K64 stage 的 CTA barrier、shared write、shared read 和 bank
冲突。

### 5.3 Attention tile：shared 生命周期复用

QK 的 INT32 accumulator 经过 cutoff/ST-BIF 后，直接生成 packed signed-INT4
attention tile，保存在 shared memory，随后被 AV 消费。它不写回 global：

```text
A shared = 16 x 112 bytes = 1792 bytes
```

实际 197 个 token 需要 99 byte/row；物理 K 范围取 224，所以 row pitch 为
112 byte，也就是 28 个 `uint32`。因为：

$$
28\bmod32=-4
$$

相邻 row group 的 bank 起点持续轮转，最终 shared-load bank conflict 为 0。

### 5.4 Cutoff、accumulator 与 pack buffer

每个 CTA 还使用：

| shared 区域 | 大小 | 用途 |
|---|---:|---|
| attention cutoff | 2496 B | $208\times3$ 个 INT32 cutoff，合作载入一次 |
| AV `c_tiles` | 4096 B | 4 个 $16\times16$ INT32 tile，转换 accumulator layout |
| P/N pack halves | 512 B | 4 个 output column group 的正负 mask |
| Q staging，steady only | 768 B | Q shared pitch 48 |
| packed A | 1792 B | QK→AV 的片上 handoff |

所以最终静态 shared memory 为：

$$
\text{T1}=8896\ \text{B},\qquad
\text{steady}=9664\ \text{B}
$$

T1 与 steady 的 768 B 差值正好是 T1 被编译器删除的 Q shared staging。

### 5.5 为什么保留 accumulator shared round-trip

曾尝试直接从 `m16n8k64` 的 native accumulator lane layout 执行
after-attention neuron，以删除 `c_tiles` 和一次 barrier。该方案使 persistent
AV state、voltage 和 tracer 的地址变得离散，global transaction 合并显著变差，
整体反而更慢。

因此最终保留：

```text
Tensor Core accumulator registers
  -> 4 KiB c_tiles
  -> CTA barrier
  -> 8 warps coalesced state/neuron epilogue
```

这是一次有意保留的 shared transpose：付出片上 round-trip，换取连续的 global
state load/store。

### 5.6 Operand 读取量

只计算 Q/K/V Tensor Core operand，不包含 cutoff、recurrent state 和
epilogue，S10 每 CTA 的逻辑 global load 为：

$$
\begin{aligned}
B_{\mathrm{S10}}
&=26\times(16\times64)_{Q,s8}\\
&\quad+26\times(8\times64)_{K,s8}\\
&\quad+8\times(208\times8)_{V,s8}\\
&=53248\ \text{B}.
\end{aligned}
$$

S10.3 steady 中 Q 只合作载入一次、K 跳过全 padding N8、V 使用 K256
INT4：

$$
\begin{aligned}
B_{\mathrm{S10.3}}
&=\frac{16\times64}{2}_{Q,s4}\\
&\quad+25\times\frac{8\times64}{2}_{K,s4}\\
&\quad+8\times\frac{256\times8}{2}_{V,s4}\\
&=15104\ \text{B}.
\end{aligned}
$$

steady 的理论 operand 请求字节减少：

$$
1-\frac{15104}{53248}=71.63\%.
$$

T1 的 Q 被 8 个 warp 分别直接读取，因此为：

$$
B_{\mathrm{S10.3,T1}}=4096+6400+8192=18688\ \text{B/CTA},
$$

相对 S10 仍减少 64.90%。这些是源码级 load payload；跨 13 个 row CTA 的
相同 K/V 数据可以命中 cache，不能把它们直接称为实际 DRAM bytes。

全 head 的 AA 输入 view 从 S10 的 479232 B INT8 Q/K/V 变为 S10.3 的
258048 B INT4 Q/K/V，减少 46.16%；没有达到恰好 50% 是因为 V 为
`m16n8k64` 补齐到 K256。实际 NCU 的 global-load sector 减少约 79%，高于
逻辑字节降幅，额外收益来自 fragment-major 布局提高 transaction 合并度。

需要强调：当前 producer 为下一 timestep 的 neuron recurrence 仍保留 INT8
cumulative state，所以 258048 B 是 AA consumer view 的读取量，不是整个
runtime 的净 state 容量降幅。

## 6. Attention tracer 的 lane-major 持久布局

早期 INT4 版本即使 Tensor Core 指令减少 72%，仍然比 INT8 慢。最重要的原因
是每个 lane 拥有的 4 个 MMA output 在 row-major tracer 中地址离散，导致 4 次
byte load/store 和大量 global sector。

最终 S10.3 保持 state 总容量不变，但把物理布局改为：

```text
[BH][row_tile=13][N8=26][lane=32][item=4 bytes]
```

一个 lane 的 4 个 tracer 合并为一个 `uint32`：

$$
13\times26\times32\times4
=208\times208\ \text{byte/head}
$$

因此没有增加 state 容量，却把四次离散 byte 访问变成一次连续的 warp
128-byte transaction。该布局是 AA 内部私有合同；测试和调试输出会解码回
row-major 后再与 S10 比较。

## 7. 优化轨迹与负优化

### 7.1 初始原生 INT4：明显负优化

第一版只替换 Tensor Core 指令，并让 fragment 直接从不适合 lane 的 global
布局读取：

| timestep | S10 INT8 | 初始 INT4 | 变化 |
|---|---:|---:|---:|
| T1 | 5.263 us | 7.680 us | 慢 45.91% |
| T2 | 7.613 us | 13.431 us | 慢 76.42% |
| T8 | 7.721 us | 13.043 us | 慢 68.92% |

这证明“INT4 Tensor Core 指令更少”本身不能保证 kernel 更快。初始版本的
fragment 构造、离散 state load/store 和 long-scoreboard stall 完全吞掉了
计算收益。

### 7.2 K/V shared `cp.async` 双缓冲：仍然负优化

第二版把 K/V 放进 shared 双缓冲，steady 已接近 S10，但同步成本使 T1 仍然
很差：

| timestep | S10 INT8 | shared `cp.async` INT4 | 变化 |
|---|---:|---:|---:|
| T1 | 5.161 us | 6.717 us | 慢 30.16% |
| T2 | 7.496 us | 7.741 us | 慢 3.28% |
| T8 | 7.619 us | 7.762 us | 慢 1.88% |

原因不是 `cp.async` 指令本身慢，而是 K/V fragment 没有跨 warp 复用。每一
份数据只是从 global 搬到 shared，再由唯一 consumer warp 读回，并为此增加
CTA-wide barrier。因此该方案被 register ping-pong 取代。

### 7.3 Full-resident K/V shared：拒绝

还测试过一次把一个 head 的 K 和 V 全部放进 shared。它减少重复 global
load，却增加 shared 容量、shared 流量和 phase barrier；在 156 CTA 的小 grid
下也没有足够并行工作隐藏 preload 延迟，结果为负优化，因此没有进入最终
S10.3。实测 T1 为 5.639 → 7.003 us，慢 24.19%；T2 为
8.006 → 12.429 us，慢 55.25%。

### 7.4 16-warps/M16：拒绝

把 block 从 8 warps 增加到 16 warps 并没有改变 M16 输出量。QK wave 数虽可
下降，但 AV 仍只需要 8 个 warp，epilogue 也没有新增独立工作；更大的 block
反而降低 CTA residency。诊断实验的 T1 为 5.837 → 8.340 us，T2 为
6.573 → 8.243 us，最终继续使用 8-warps/M16。

### 7.5 Direct accumulator epilogue：拒绝

删除 4 KiB `c_tiles` 可以减少 shared traffic 和一个 barrier，但 native MMA
lane layout 使 recurrent state 访问离散。实测整体变慢，因此最终保留 shared
layout conversion。诊断实验的 T1 为 5.734 → 7.852 us，T2 为
6.400 → 8.397 us。

### 7.6 最终转折点

最终正收益来自多个相互依赖的布局优化，而不是单一指令替换：

1. producer-native K/V fragment-major；
2. Q 采用 48-byte shared pitch；
3. attention tile 采用 112-byte shared pitch；
4. cutoff 与 Q 合作载入并复用既有 barrier；
5. K/V register ping-pong；
6. 跳过全 padding 的第 26 个 QK N8 tile；
7. attention tracer 使用 lane-major `uint32` 持久布局。

其中第 7 项消除了最大的离散 state transaction，才使 INT4 从负优化转为稳定
正优化。

两个关键完整 snapshot 为：

| snapshot | T1：S10 → S10.3 | T2：S10 → S10.3 |
|---|---:|---:|
| producer fragment-major 完成后 | 5.652 → 5.939 us，仍慢 5.07% | 7.782 → 8.620 us，仍慢 10.76% |
| 再加入 lane-major attention state | 5.628 → 4.076 us，快 27.59% | 8.008 → 6.861 us，快 14.32% |

这是两个“完整源码 snapshot”的对比，不是严格的单因素时间分解；它说明
fragment-major 是必要条件，但最终转正还依赖 lane-major recurrent state。

## 8. 最终 AA 单算子结果

协议：同进程、同 GPU、每个 timestep 独立 state replica、CUDA Graph、每个
实现每个 timestep 200 个样本、ABBA/BAAB 交替顺序；state restore 与 INT4
pack 不计入 AA consumer 时间。后者符合生产路径，因为 pack 已融合在 QKV
producer 中，其成本在第 3.4 节单独测量并在端到端中完整包含。

以下为正、反捕获两次 median 的平均值：

| timestep | S10 INT8 | S10.3 INT4 | 节省 | speedup |
|---|---:|---:|---:|---:|
| T1 | 5.393 us | 3.901 us | 1.491 us | 1.382x |
| T2 | 7.792 us | 6.646 us | 1.146 us | 1.172x |
| T3 | 7.913 us | 6.614 us | 1.298 us | 1.196x |
| T4 | 7.762 us | 6.615 us | 1.147 us | 1.173x |
| T5 | 7.871 us | 6.552 us | 1.319 us | 1.201x |
| T6 | 7.811 us | 6.614 us | 1.197 us | 1.181x |
| T7 | 7.834 us | 6.553 us | 1.281 us | 1.195x |
| T8 | 7.811 us | 6.625 us | 1.185 us | 1.179x |

## 9. 最终 NCU/SASS breakdown

| 指标 | T1：S10 → S10.3 | steady：S10 → S10.3 |
|---|---:|---:|
| NCU kernel latency | 7.584 → 5.728 us，-24.5% | 9.504 → 7.968 us，-16.2% |
| registers/thread | 48 → 40 | 48 → 40 |
| static shared/CTA | 12,032 → 8,896 B | 12,032 → 9,664 B |
| achieved occupancy | 20.06% → 19.88% | 20.11% → 20.09% |
| executed instructions | -23.2% | -15.5% |
| Tensor Core instructions | -72.6% | -72.6% |
| global-load instructions | -74.1% | -69.9% |
| global-store instructions | -38.5% | -39.3% |
| global-load sectors | -79.2% | -78.9% |
| DRAM read bytes | -44.8% | -10.5% |
| shared-load bank conflicts | 0 → 0 | 0 → 0 |
| shared-store conflicts/CTA | 136 → 32 | 136 → 36 |
| long-scoreboard stall | -1.7% | -17.3% |
| barrier stall | -36.2% | -50.8% |

SASS 同时确认：

- mode 14 的指令确实是 `IMMA.16864.S4.S4`；
- 没有 `LDL`、`STL` 或 local-memory spill；
- 最终接受路径没有 `LDGSTS`，说明 K/V 没有偷偷保留 rejected shared
  `cp.async` 路径；
- occupancy 几乎不变，收益来自更少的访存请求、bank conflict、barrier 和
  long-scoreboard stall。

L1 hit rate 在 INT4 路径中下降并不代表退化：global-load sector 已减少约
79%，剩余请求更少，绝对流量和等待时间都下降。此处应该看绝对 transaction
和 latency，不能单独看 hit-rate 百分比。

## 10. 端到端结果

协议：RTX 4090、batch=1、Device-Tail CUDA Graph、同 checkpoint、相同 1000
张 ImageNet 样本、warmup=20、rounds=100；输入 D2D 包含在计时中，CPU decode
与预处理不包含。分别做 S10-first 和 S10.3-first 捕获，再对两次 median 取平均。

| horizon | S10 | S10.3 | 节省 | reduction |
|---|---:|---:|---:|---:|
| T1 | 0.431030 ms | 0.413281 ms | 17.749 us | 4.12% |
| T2 | 0.899375 ms | 0.880104 ms | 19.271 us | 2.14% |
| T3 | 1.379759 ms | 1.356246 ms | 23.513 us | 1.70% |
| T4 | 1.861924 ms | 1.833850 ms | 28.074 us | 1.51% |
| T5 | 2.344719 ms | 2.310989 ms | 33.730 us | 1.44% |
| T6 | 2.825486 ms | 2.788906 ms | 36.580 us | 1.29% |
| T7 | 3.308688 ms | 3.267950 ms | 40.738 us | 1.23% |
| T8 | 3.791337 ms | 3.747034 ms | 44.303 us | 1.17% |

单算子节省不能简单乘 12 层预测端到端收益，因为真实图中的输入分布、cache
驻留、producer/consumer 邻接关系和 GPU frequency 与隔离的 50-replica
microbenchmark 不同。因此正式结论以本表的端到端实测为准。

## 11. 正确性与精度

验证覆盖：

- mode 13 与 mode 14 的 T1--T8 eager state 逐字段 bit-exact；
- mode 13 与 mode 14 的 T1--T8 CUDA Graph replay 逐字段 bit-exact；
- attention tracer 解码后、AV INT32 accumulator、FP16 voltage、INT8 tracer、
  projection P/N pack 全部完全相同；
- producer 的 Q/K/V INT4 输出逐 bit 等于独立 PyTorch pack oracle；
- consumer 额外覆盖完整 signed INT4 $[-8,7]$ 输入范围；
- 超出 $[-8,7]$ 的 checkpoint/state 合同会显式报错，不静默截断；
- 1000 张 ImageNet 上 T1--T8 maximum absolute logit error 全为 0，prediction
  agreement 全为 1.0。

两条 accuracy curve 完全相同：

| timestep | S10 Top-1 | S10.3 Top-1 |
|---|---:|---:|
| T1 | 70.5% | 70.5% |
| T2 | 75.0% | 75.0% |
| T3 | 76.2% | 76.2% |
| T4 | 77.9% | 77.9% |
| T5 | 77.6% | 77.6% |
| T6 | 78.0% | 78.0% |
| T7 | 78.6% | 78.6% |
| T8 | 78.0% | 78.0% |

这个 checkpoint 的正式训练 horizon 是 T1--T4；T5--T8 在这里用于部署代码
的外推一致性和性能回归测试。

## 12. 代码位置

- AA INT4 MMA、tiling、shared layout、register pipeline 和 lane-major state：
  `bgemm_bench/torch_extension/imma_aa_kernel.cu`
- mode 14 Python/C++ ABI 与输入合同：
  `bgemm_bench/torch_extension/imma_aa.py`
- fused QKV producer 的 Q/K/V fragment-major pack：
  `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu`
- QKV persistent state 分配与范围检查：
  `bgemm_bench/torch_extension/native_qkv_stbif.py`
- 全网络 S10.3 路由、计数与 metadata：
  `bgemm_bench/deploy_runtime.py`
- AA 单算子 ABBA：
  `bgemm_bench/scripts/benchmark_snn_s10_3_aa.py`
- producer 单算子 ABBA：
  `bgemm_bench/scripts/benchmark_snn_s10_3_qkv.py`
- 端到端 benchmark：
  `bgemm_bench/scripts/benchmark_snn_s10_3.py`

## 13. 实验产物

- AA 正序：
  `bgemm_bench/results/profiles/snn_s10_s10_3_aa_int4_final_forward_gpu1_20260813.json`
- AA 反序：
  `bgemm_bench/results/profiles/snn_s10_s10_3_aa_int4_final_reverse_gpu2_20260813.json`
- producer 正序：
  `bgemm_bench/results/profiles/snn_s10_s10_3_qkv_s4_producer_forward_gpu3_20260813.json`
- producer 反序：
  `bgemm_bench/results/profiles/snn_s10_s10_3_qkv_s4_producer_reverse_gpu4_20260813.json`
- 端到端正序：
  `bgemm_bench/results/snn_s10_s10_3_int4_aa_imagenet1k_final_forward_gpu5_20260813.json`
- 端到端反序：
  `bgemm_bench/results/snn_s10_s10_3_int4_aa_imagenet1k_final_reverse_gpu6_20260813.json`
- NCU 汇总：
  `bgemm_bench/results/profiles/snn_s10_3_final_ncu_summary_gpu6_20260813.csv`
- SASS/resource 审计：
  `bgemm_bench/results/profiles/snn_s10_3_final_sass_resource_gpu6_20260813.txt`

## 14. 当前限制与下一步

S10.3 当前限定为部署使用的固定 ViT-B geometry：batch=1、tokens=197、
head_dim=64，并要求 SM80 或更新 GPU。其他 shape 会显式拒绝 mode 14，不会
静默走错误 layout。

剩余优化优先级是：

1. 设计真正的 M32/8-warp CTA，使两个 M16 row tile 共享 K/V fragment；这与
   已证明无效的 M16/16-warp 不同，但需要重写 state/epilogue owner mapping；
2. 研究 producer 的 INT4 consumer view 能否兼作下一 timestep 的 canonical
   QKV state，从而删除并存的 INT8 cumulative state；K/V fragment-major 对
   producer 更新不友好，需要先证明不会把省下的写回变成更贵的 gather；
3. 继续降低 steady 路径略有上升的 short-scoreboard 和 MIO stall，但不能以
   重新引入 shared K/V staging 或离散 global epilogue 为代价。

这些候选都必须继续满足：所有 block、所有 timestep 统一启用，逐 bit 等价，
并同时通过 T1、T2、T8 和端到端门禁。
