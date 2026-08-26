# S7.4 QKV W4A2：从矩阵分块到 accumulator 写回的完整流程图

## 1. 文档范围

本文只描述当前正式 S7.4 中普通 QKV linear 的 CUDA 数据流：

$$
A_{2}^{[197,768]}
\left(W_{4}^{[2304,768]}\right)^{\mathsf{T}}
\rightarrow
Y_{\mathrm{FP16}}^{[197,2304]}.
$$

重点是从矩阵分块、fragment-major 访存、K256 双缓冲、BMMA、INT32 accumulator，一直到 shared-memory transpose 和 FP16 global writeback。这里的 `transpose` 是 **Tensor Core fragment 布局到 row-major 布局的线程重排**，不是把数学输出从 `M x N` 变成 `N x M`。

图中的颜色表示优化来源：

- 灰色：基础数据格式或未改变的数值语义；
- 蓝色：S6 的 M32xN64、双 P/N accumulator、W4 plane 展开和 fixed-K；
- 黄色：S7.2 的 K256 双缓冲；
- 绿色：S7.4 在 QKV 上新增的 shared alias、stride-72 transpose 和 cooperative writeback。

## 2. 一张图看完整路径

```mermaid
flowchart TD
    A0["P0: A2 activation<br/>逻辑形状 197 x 768<br/>元素属于 -1, 0, +1"]
    A1["P1: activation bit-plane pack<br/>P 表示 +1, N 表示 -1<br/>fragment-major DRAM layout"]
    W0["P2: W4 weight<br/>逻辑形状 2304 x 768<br/>two's-complement INT4"]
    W1["P3: 4 个 weight bit-plane<br/>系数 1, 2, 4, -8<br/>fragment-major DRAM layout"]

    G0["P4: 输出矩阵分块<br/>CTA tile = M32 x N64"]
    G1["Grid = 36 x 7 = 252 CTA<br/>N: 2304 / 64 = 36<br/>M: ceil(197 / 32) = 7"]
    G2["P5: 每 CTA 256 threads = 8 warps<br/>warp grid = 2 x 4"]
    G3["每 warp 负责 M16 x N16<br/>等于两个 M16 x N8 BMMA 输出 tile"]

    K0["P6: K=768 拆为 3 个 K256 tile<br/>k0, k1, k2"]
    K1["P7: cp.async issue_k256<br/>A: P/N 共 2 KiB<br/>W: 4 planes 共 8 KiB"]
    K2["P8: 双缓冲 stage 0 / stage 1<br/>每 stage 10 KiB<br/>总 shared stage = 20 KiB"]
    K3["pipeline commit + wait_prior<br/>CTA 同步后消费当前 stage"]

    R0["P9: shared fragment -> registers<br/>A+ 4 x uint32, A- 4 x uint32<br/>每个 N8 的 W fragment 2 x uint32"]
    R1["P10: 4 个 W4 plane 完全展开<br/>同一 W fragment 同时供 P/N 使用"]
    R2["P11: 两条 BMMA dependency chain<br/>mma m16n8k256 for P<br/>mma m16n8k256 for N"]
    R3["P12: INT32 plane 合并<br/>coefficient x popc(P and Wp)<br/>- coefficient x popc(N and Wp)"]
    R4["每线程 8 个持续 total accumulator<br/>整个 CTA 合计覆盖 M32 x N64"]
    LOOP{"还有下一个<br/>K256 tile?"}

    E0["P13: FP16 epilogue<br/>INT32 -> FP16<br/>乘 activation_scale 和 weight_scale<br/>再加 FP16 bias"]
    E1["P14a: mainloop 最后一次同步<br/>stage 生命周期结束<br/>transpose 可覆盖 shared 起始地址"]
    E2["P14b: fragment-owner 写 shared<br/>逻辑 M32 x N64<br/>物理 M32 x N72"]
    E3["CTA __syncthreads<br/>保证所有 FP16 value 已写入 shared"]
    E4["P15: 重新分配写回线程<br/>half2_index = tid + iteration x 256<br/>每个 warp 连续读取一整行"]
    E5["P16: 合并的 half2 global store<br/>写回 row-major FP16 Y"]
    E6["边界谓词<br/>row < 197 且 col + 1 < 2304"]

    A0 --> A1
    W0 --> W1
    A1 --> K1
    W1 --> K1
    G0 --> G1 --> G2 --> G3 --> K0
    K0 --> K1 --> K2 --> K3 --> R0 --> R1 --> R2 --> R3 --> R4 --> LOOP
    LOOP -- "是" --> K1
    LOOP -- "否，k2 完成" --> E0
    E0 --> E1 --> E2 --> E3 --> E4 --> E5
    E6 -. "保护 shared scatter" .-> E2
    E6 -. "保护 global store" .-> E5

    classDef base fill:#f2f2f2,stroke:#666,color:#111;
    classDef s6 fill:#dbeafe,stroke:#2563eb,color:#111;
    classDef s72 fill:#fef3c7,stroke:#d97706,color:#111;
    classDef s74 fill:#dcfce7,stroke:#16a34a,color:#111;
    class A0,A1,W0,W1,E0,E6 base;
    class G0,G1,G2,G3,R0,R1,R2,R3,R4 s6;
    class K0,K1,K2,K3,LOOP s72;
    class E1,E2,E3,E4,E5 s74;
```

> **优化边界：** P0--P13 是 S7.4 QKV 所复用的既有计算路径；本轮新增内容集中在 P14a--P16。也就是说，S7.4 没有减少 BMMA 数量，也没有改变 W4A2 数学结果，而是优化 FP16 epilogue 之后的物理写回。

## 3. 分块层级

### 3.1 矩阵和 Grid 层级

QKV 不是三个独立的 `N=768` kernel，而是一个完整的 `N=2304` linear：

$$
M=197,\qquad K=768,\qquad N=2304.
$$

一个 CTA 负责一个 `M32xN64` 输出块，因此：

$$
N_{\mathrm{CTA},N}=2304/64=36,
$$

$$
N_{\mathrm{CTA},M}=\left\lceil197/32\right\rceil=7,
$$

$$
N_{\mathrm{CTA}}=36\times7=252.
$$

最后一行 CTA 的逻辑行范围为 `192...223`，只有 `192...196` 是有效输出。`warp_m=0` 仍计算完整的 M16（行 `192...207`），但 epilogue 只写行 `192...196`；`warp_m=1` 的起始行为 208，因此整组 BMMA 被跳过。

### 3.2 CTA 和 warp 层级

对 `CTA_ROWS=32, CTA_COLS=64`：

$$
WM=2,\qquad WN=4,\qquad MT=1,\qquad NT=2.
$$

因此 CTA 内有：

$$
2\times4=8\ \text{warps}=256\ \text{threads}.
$$

warp 的空间映射为：

| warp | `warp_m` | `warp_n` | 输出行 | 输出列 | warp 输出块 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0--15 | 0--15 | M16xN16 |
| 1 | 0 | 1 | 0--15 | 16--31 | M16xN16 |
| 2 | 0 | 2 | 0--15 | 32--47 | M16xN16 |
| 3 | 0 | 3 | 0--15 | 48--63 | M16xN16 |
| 4 | 1 | 0 | 16--31 | 0--15 | M16xN16 |
| 5 | 1 | 1 | 16--31 | 16--31 | M16xN16 |
| 6 | 1 | 2 | 16--31 | 32--47 | M16xN16 |
| 7 | 1 | 3 | 16--31 | 48--63 | M16xN16 |

每个 warp 的 `M16xN16` 又由两条 `m16n8k256` 指令覆盖：

```text
warp M16 x N16
+----------------+----------------+
| BMMA j=0       | BMMA j=1       |
| M16 x N8       | M16 x N8       |
+----------------+----------------+
```

对应几何定义在 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L405)。

## 4. DRAM 中的 P/N 和 W4 fragment

### 4.1 A2 activation

对于三值 activation：

$$
A=P-N,
$$

其中：

$$
P_{m,k}=\mathbb{1}[A_{m,k}=+1],
$$

$$
N_{m,k}=\mathbb{1}[A_{m,k}=-1].
$$

每个 `uint32` 保存连续 32 个 K 位置的一个 bit-plane。P/N 不是在 QKV kernel 内临时转置，而是已经按 BMMA fragment 消费顺序保存为 fragment-major layout。因此 global-to-shared 可以使用连续 16-byte `cp.async`，不需要运行时 gather 或 32x32 transpose。

### 4.2 W4 weight

INT4 two's-complement 权重拆为四个 bit-plane：

$$
W=W_0+2W_1+4W_2-8W_3.
$$

系数为：

$$
c_p\in\{1,2,4,-8\}.
$$

weight 同样预先写成 `[plane][N64 block][K512 storage tile][fragment]` 的消费顺序。基础 fragment-major 定义见 [pack.cuh](../src/pack.cuh#L102)，BMMA 指令封装见 [bmma.cuh](../src/bmma.cuh#L53)。

## 5. K256 双缓冲的具体过程

K=768 被拆成：

$$
k_0=[0,255],\qquad
k_1=[256,511],\qquad
k_2=[512,767].
$$

模板参数 `FIXED_K_TILES=2` 沿用旧的 K512 storage-tile 命名；在 K256 pipeline 内部它会编译成 **3 个 K256 compute tile**，不能把这里的 `2` 误解成只算两个 K256 tile。

### 5.1 一个 K256 stage 的大小

activation：

$$
32\times256\times2\ \mathrm{bit}
=2048\ \mathrm{byte}
=2\ \mathrm{KiB}.
$$

weight：

$$
64\times256\times4\ \mathrm{bit}
=8192\ \mathrm{byte}
=8\ \mathrm{KiB}.
$$

所以：

$$
S_{\mathrm{stage}}=2+8=10\ \mathrm{KiB},
$$

$$
S_{\mathrm{double\ buffer}}=2\times10=20\ \mathrm{KiB}.
$$

### 5.2 时间线

```mermaid
sequenceDiagram
    participant DRAM as DRAM fragment-major
    participant S0 as shared stage 0
    participant S1 as shared stage 1
    participant REG as fragment registers
    participant TC as Binary Tensor Core
    participant ACC as INT32 total accumulators
    participant TR as aliased transpose shared
    participant OUT as FP16 global output

    DRAM->>S0: cp.async A(P/N) + W4, K256 tile k0
    DRAM->>S1: cp.async A(P/N) + W4, K256 tile k1
    Note over S0,S1: commit / wait_prior / CTA sync
    S0->>REG: load k0 A/W fragment
    REG->>TC: 4 W planes x P/N x 2 N8 BMMA
    TC->>ACC: 累加 k0
    DRAM-->>S0: stage 0 释放后异步预取 k2
    S1->>REG: load k1 A/W fragment
    REG->>TC: 计算 k1，同时 k2 copy 可在途
    TC->>ACC: 累加 k1
    Note over S0,S1: wait_prior(0) + CTA sync
    S0->>REG: load k2 A/W fragment
    REG->>TC: 计算 k2
    TC->>ACC: 得到完整 K768 结果
    Note over S0,ACC: 最后一次 sync 后 mainloop stage 生命周期结束
    ACC->>TR: FP16 scale/bias 后覆盖 stage 起始地址
    TR->>OUT: cooperative row-major half2 store
```

正式 2-CTA QKV specialization 对这 3 次循环使用编译期完全展开；`issue_k256` 位于 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1181)，pipeline 调度位于 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1713)。

## 6. P/N 双 accumulator 和 W4 plane 合并

### 6.1 单个 weight plane

对一个 weight plane `W_p`，同一个 weight fragment 只从 shared 读取一次，然后分别发射：

$$
C_p^{+}=\operatorname{popc}(P\land W_p),
$$

$$
C_p^{-}=\operatorname{popc}(N\land W_p).
$$

两条 BMMA 使用独立的 `partial_positive` 和 `partial_negative`，因此调度器可以交错执行两条依赖链；旧的单 accumulator 路径必须等待前一条链更新后才能继续。

### 6.2 四个 plane 合并

每个 plane 完成后立即合并进持续 accumulator：

$$
C\mathrel{+}=c_p\left(C_p^{+}-C_p^{-}\right),
$$

最终：

$$
C=\sum_{p=0}^{3}c_p
\left[
\operatorname{popc}(P\land W_p)-
\operatorname{popc}(N\land W_p)
\right].
$$

四个 plane 在编译期完全展开，系数 `{1,2,4,-8}`、shared 地址和循环分支全部常量化。每次只保留当前 plane 的 P/N 临时 accumulator，而不是同时保留四个 plane 的所有临时结果。

### 6.3 BMMA 指令数量

每个 warp、每个 K256 tile 的 BMMA 数量为：

$$
4\ \text{weight planes}
\times2\ \text{activation signs}
\times2\ \text{N8 tiles}
=16.
$$

三个 K256 tile：

$$
16\times3=48\ \text{BMMA/warp}.
$$

一个 CTA 有 8 个 warp：

$$
48\times8=384\ \text{BMMA/CTA}.
$$

指令是：

```text
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
```

对应实现位于 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1002) 和 [bmma.cuh](../src/bmma.cuh#L54)。

## 7. 为什么每线程有 8 个持续 INT32 accumulator

对 M32xN64 几何：

$$
MT=1,\qquad NT=2.
$$

每个 `m16n8k256` fragment 给每线程 4 个 INT32 结果。因此：

$$
1\times2\times4=8\ \text{INT32/thread}.
$$

整个 CTA：

$$
256\ \text{threads}\times8
=2048\ \text{INT32 values},
$$

刚好等于：

$$
32\times64=2048\ \text{output elements}.
$$

注意，这 8 个是跨所有 K tile 和 W4 plane 持续存在的 `total` accumulator。当前 plane 的 `partial_positive` 和 `partial_negative` 是额外的临时寄存器，不能把它们与这 8 个持续 accumulator 混为一谈。

## 8. accumulator 的 lane 布局

BMMA fragment 不是 row-major 分给线程。当前 epilogue 使用：

```text
group           = lane / 4
thread_in_group = lane % 4

row0 = warp_row_base + group
row1 = row0 + 8
col0 = warp_col_base + j * 8 + 2 * thread_in_group
```

对一个 `j`，32 个 lane 的所有权为：

| lane | row0 | row1 | columns |
|---:|---:|---:|---:|
| 0--3 | 0 | 8 | 0--7，按 `half2` 分配 |
| 4--7 | 1 | 9 | 0--7，按 `half2` 分配 |
| 8--11 | 2 | 10 | 0--7，按 `half2` 分配 |
| 12--15 | 3 | 11 | 0--7，按 `half2` 分配 |
| 16--19 | 4 | 12 | 0--7，按 `half2` 分配 |
| 20--23 | 5 | 13 | 0--7，按 `half2` 分配 |
| 24--27 | 6 | 14 | 0--7，按 `half2` 分配 |
| 28--31 | 7 | 15 | 0--7，按 `half2` 分配 |

每个 BMMA fragment 的四个寄存器具体映射为：

```text
total[i][j][0] -> (row0, col0)
total[i][j][1] -> (row0, col0 + 1)
total[i][j][2] -> (row1, col0)
total[i][j][3] -> (row1, col0 + 1)
```

因此一条 direct global-store 指令中，一个 warp 同时触碰 8 个不同的 row segment；这正是 direct 路径 global-store sectors 偏多的根源。

## 9. FP16 epilogue

INT32 accumulator 完成后，每两个相邻 channel 一起处理为 `half2`：

$$
s_{c:c+1}
=
\operatorname{FP16}(s_A)
\times
s_{W,c:c+1},
$$

$$
y_{m,c:c+1}
=
\operatorname{FP16}(C_{m,c:c+1})
\times
s_{c:c+1}
+
b_{c:c+1}.
$$

实现使用独立的 `__hmul2` 和 `__hadd2`，不是重新收缩成 FMA。这一步在 direct 和 transpose 路径中完全相同。S7.4 只改变已经生成的 FP16 `value` 如何移动到 global memory，不改变量化、乘法、bias 或每一步的舍入位置。代码见 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L2661)。

## 10. direct writeback 与 shared transpose 对比

```mermaid
flowchart LR
    subgraph OLD["旧 direct-store"]
        O0["8 个 INT32 total/thread"] --> O1["FP16 scale + bias"]
        O1 --> O2["fragment-owner lane 直接写 global"]
        O2 --> O3["一个 warp 同时触碰 8 行"]
        O3 --> O4["56,736 global-store sectors"]
    end

    subgraph NEW["S7.4 shared-transpose"]
        N0["8 个 INT32 total/thread"] --> N1["FP16 scale + bias"]
        N1 --> N2["fragment-owner 写 shared M32xN72"]
        N2 --> N3["CTA sync"]
        N3 --> N4["按线性 half2_index 重新分配"]
        N4 --> N5["每个 warp 连续写一整行"]
        N5 --> N6["28,368 global-store sectors"]
    end

    classDef old fill:#fee2e2,stroke:#dc2626,color:#111;
    classDef new fill:#dcfce7,stroke:#16a34a,color:#111;
    class O0,O1,O2,O3,O4 old;
    class N0,N1,N2,N3,N4,N5,N6 new;
```

### 10.1 第一次写：fragment owner 写 shared

逻辑 shared tile 为 `M32xN64`，物理 stride 为 72 个 FP16：

$$
S_{\mathrm{transpose}}
=32\times72\times2
=4608\ \mathrm{byte}.
$$

fragment owner 使用原来的 row/column 映射把 `half2 value` 写到：

$$
S[\mathrm{local\_row}][\mathrm{local\_col}].
$$

物理 tile 比逻辑 tile 多出的空间为：

$$
32\times(72-64)\times2
=512\ \mathrm{byte}.
$$

### 10.2 为什么 stride 是 72

shared bank 宽度是 4 byte。stride-64 时：

$$
\frac{64\times2}{4}\bmod32=0,
$$

每个新行重新从相同 bank 起点开始。stride-72 时：

$$
\frac{72\times2}{4}\bmod32=4,
$$

相邻行的 bank 起点移动 4。对当前 owner-store，可以把 bank 映射写成：

$$
\mathrm{bank}
=
\left(
4\times\mathrm{group}
+\mathrm{thread\_in\_group}
+\mathrm{constant}
\right)
\bmod32.
$$

32 个 lane 因而覆盖 32 个 bank，消除了 stride-64 带来的主要周期性冲突。它并非让所有 shared 指令都成为零冲突：当前 NCU 结果仍记录到 234 个 shared-store conflict。额外 8 个 FP16 只是 padding，不写到 global output。

### 10.3 第二次写：按 row-major 重新分配线程

同步后：

```text
half2_index = threadIdx.x + iteration * 256
local_element = half2_index * 2
local_row = local_element / 64
local_col = local_element % 64
```

一个 warp 的 32 个 lane 对应：

```text
lane  0 -> col  0, 1
lane  1 -> col  2, 3
...
lane 31 -> col 62,63
```

所以一个 warp 恰好产生一整行 128-byte 连续 FP16 store。每线程循环 4 次，整个 CTA 写完：

$$
256\times4\times2=2048\ \text{FP16 elements}.
$$

实现位于 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L2715) 和 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L2752)。

## 11. transpose buffer 如何复用 mainloop shared

```mermaid
flowchart TB
    subgraph LIVE1["Mainloop 存活期"]
        S0["shared 0...10 KiB<br/>K256 stage 0"]
        S1["shared 10...20 KiB<br/>K256 stage 1"]
    end
    B0["最后一个 consume_k256 完成"]
    B1["__syncthreads<br/>所有 warp 不再读取 stage"]
    subgraph LIVE2["Epilogue 存活期"]
        T0["复用 shared 起始 4.5 KiB<br/>M32 x N72 FP16 transpose"]
        F0["其余 15.5 KiB 不再使用"]
    end
    S0 --> B0
    S1 --> B0
    B0 --> B1 --> T0
    B1 --> F0

    classDef stage fill:#fef3c7,stroke:#d97706,color:#111;
    classDef alias fill:#dcfce7,stroke:#16a34a,color:#111;
    class S0,S1,B0,B1 stage;
    class T0,F0 alias;
```

因此 dynamic shared 不是：

$$
20+4.5=24.5\ \text{KiB},
$$

而是：

$$
\max(20,4.5)=20\ \text{KiB}.
$$

alias 指针选择和 shared 大小计算分别见 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L729) 与 [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L3031)。最后一个 mainloop `__syncthreads()` 不能删除，否则先到达 epilogue 的 warp 会覆盖仍被其他 warp 读取的 stage。

## 12. 每一步对应的优化位置

| 步骤 | 输入 -> 输出 | 主要资源 | 当前优化 | 来源 |
|---|---|---|---|---|
| P0--P3 | A2/W4 -> P/N 与 W0--W3 | DRAM packed tensor | fragment-major 预排布，使 cp.async 连续 | 基础路径 |
| P4 | 全输出 -> 252 个 M32xN64 CTA | grid scheduler | 保持 N64 weight reuse 和足够 CTA 数 | S6 |
| P5 | CTA -> 2x4 warp grid | 256 threads | 每 warp M16xN16，适配两条 N8 BMMA | S6 |
| P6 | K768 -> 3 个 K256 | compile-time loop | 固定形状，删除动态 K loop 控制 | S6/S7.2 |
| P7 | DRAM -> shared stage | copy engine | 16-byte fragment-major `cp.async` | S7.2 |
| P8 | 单缓冲访问 -> stage 0/1 | 20 KiB shared | K256 双缓冲，将 shared 从旧 K512 路径减半 | S7.2 |
| P9 | shared -> A/B registers | registers | `uint4` A、`uint2` B 向量读取 | 基础/S6 |
| P10 | runtime W plane loop -> 编译期展开 | instruction window | 系数、地址、branch 常量化 | S6 |
| P11 | 串行 P/N -> 双 dependency chain | temporary INT32 registers | 同一个 W fragment 服务 P 和 N | S6 |
| P12 | plane partial -> total | 8 persistent INT32/thread | 当前 plane 立即折叠，避免保存四套 plane 结果 | S6 |
| P13 | INT32 -> FP16 value | half2 ALU | FP16 scale、bias 和向量化 channel 处理 | 既有 FP16 路径 |
| P14a | mainloop shared -> epilogue shared | CTA barrier | 确认最后一个 K256 stage 已死亡，允许安全 alias | S7.4 |
| P14b | fragment registers -> M32xN72 shared | 4.5 KiB alias | stride-72 消除主要周期性 bank conflict；覆盖已死亡 stage | S7.4 |
| P15 | fragment-owner -> linear half2 owner | CTA sync + shared load | 重新分配写回线程 | S7.4 |
| P16 | shared -> row-major global | global store | sectors `56,736 -> 28,368` | S7.4 |

## 13. 性能上的净交换

QKV 输出的逻辑数据量为：

$$
197\times2304\times2
=907{,}776\ \mathrm{byte}.
$$

一个 global-memory sector 为 32 byte，因此 direct 路径的 sector footprint 为：

$$
56{,}736\times32
=1{,}815{,}552\ \mathrm{byte},
$$

而 S7.4 transpose 路径为：

$$
28{,}368\times32
=907{,}776\ \mathrm{byte}.
$$

后者恰好等于逻辑输出字节数。这说明优化的是 store 合并度，而不是输出元素数量。

| 指标 | direct | S7.4 2-CTA transpose | 解释 |
|---|---:|---:|---|
| QKV median | 4.0432 us | 3.9566 us | `1.0219x` |
| global-store requests | 7,200 | 7,092 | 请求数变化很小 |
| global-store sectors | 56,736 | 28,368 | sector footprint 减少 50% |
| sectors/request | 7.88 | 4.00 | store 合并度明显提高 |
| shared-store wavefronts | 0 | 7,434 | transpose 主动增加的成本 |
| shared-load wavefronts | 276,480 | 283,572 | cooperative readback 成本 |
| barrier stall | 21.25% | 24.34% | 新增 CTA 协作同步 |
| long scoreboard | 13.66% | 11.44% | global-store/内存等待有所下降 |
| registers/thread | 80 | 128 | 保留 K768 完全展开 |
| dynamic shared/CTA | 20 KiB | 20 KiB | alias 后没有增加 |
| local load/store sectors | 0/0 | 0/0 | 没有 register spill |

transpose 不是“免费”的：它增加 shared store、shared load 和 barrier。收益成立的原因是，当前 fragment-owner direct-store 的 sector 浪费足够大，省下的 sectors 超过了 shared 重排成本。这里的 sector 数是 cache 层级观测到的写回 footprint，不能直接等同于最终 DRAM 字节数。

## 14. 为什么选择 2-CTA 而不是 3-CTA

QKV grid 只有 252 CTA，而 RTX 4090 有 128 个 SM：

$$
\frac{252}{128}
=1.97\ \text{CTA/SM}.
$$

即使 3-CTA specialization 把寄存器从 128 压到 80，当前 grid 也没有足够 CTA 填充第三个槽位。压寄存器还迫使 K768 pipeline 使用 `unroll 1`，最终结果为：

| 路径 | latency | registers/thread | register block limit |
|---|---:|---:|---:|
| transpose 2CTA | 3.9566 us | 128 | 2 |
| transpose 3CTA | 4.0578 us | 80 | 3 |

因此正式路径保留 2-CTA 的完整编译期展开，而不是追求没有被 grid 使用的理论第三驻留槽。

## 15. 数值正确性边界

shared transpose 发生在以下数值操作之后：

1. 所有 3 个 K256 tile 已经累加完成；
2. 四个 W4 plane 已经按 `{1,2,4,-8}` 合并；
3. P/N 已经以 `positive - negative` 合并；
4. INT32 已经转换成 FP16；
5. FP16 scale 和 bias 已经完成。

所以变化仅为：

```text
旧：FP16 value -> global
新：FP16 value -> shared -> global
```

没有改变 BMMA 次数、计算顺序、量化 scale、bias、FP16 舍入位置或输出布局。QKV direct/2-CTA/3-CTA 单算子均 `torch.equal`，端到端 T1--T8 logits 最大绝对误差为 `0`。

当前 FP16 epilogue 的参数 `half2` load 在前段只检查 `col0 < N`，因此通用形状还要求 N 为偶数。正式 QKV 的 `N=2304` 和 projection 的 `N=768` 都满足这一条件；本文不把该 specialization 描述为支持任意奇数 N。

## 16. 代码索引

- QKV shape dispatch： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L4768)
- M32xN64/warp geometry： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L405)
- fragment-major pack： [pack.cuh](../src/pack.cuh#L102)
- `m16n8k256` BMMA： [bmma.cuh](../src/bmma.cuh#L53)
- K256 `cp.async` issue： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1181)
- K256 consume/P-N/W4 合并： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1286)
- K256 双缓冲调度： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1713)
- FP16 epilogue 和 fragment-owner 映射： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L2661)
- M32xN72 shared 写入： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L2715)
- cooperative half2 global writeback： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L2752)
- shared alias 大小计算： [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L3031)
