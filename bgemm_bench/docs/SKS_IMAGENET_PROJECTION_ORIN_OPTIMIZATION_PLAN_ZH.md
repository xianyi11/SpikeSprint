# ImageNet ViT-B Projection 在 Orin 上的详细优化计划

> 文档状态：实施前设计与验收规范  
> 目标算子：ImageNet ViT-B Projection，shape 为 `197×768×768`  
> 目标硬件：Jetson Orin，SM87，8 SM，25W 模式  
> 日期：2026-08-25

## 1. 目标与范围

本计划只优化 Projection 的 GEMM 主路径，优先解决 Ours 在 `197×768×768` 上明显落后于 CUTLASS、且没有体现低比特 activation 优势的问题。优化顺序是：先修正计时合同与非必要 epilogue，再做 activation fragment 复用，最后搜索 Orin 专用 CTA/warp tile 和 pipeline。

本阶段的主目标是 binary W4A1。ternary W4A2 会保持正确性，并作为独立支线评估，不能把 W4A1 和 W4A2 的结果混为同一条性能曲线。

计算语义为：

$$
C_{m,n}=\sum_{k=0}^{767}A_{m,k}W_{k,n}
$$

binary activation 满足：

$$
A_{m,k}\in\{0,1\}
$$

ternary activation 满足：

$$
A_{m,k}\in\{-1,0,1\}
$$

signed W4 权重满足：

$$
W_{k,n}\in[-8,7]
$$

W4 的 bit-plane 重构为：

$$
W=W_0+2W_1+4W_2-8W_3
$$

## 2. 当前基线与异常

现有 SKS 五组矩阵中位数如下。这里的数值来自当前报告，后续会用统一输出合同的同进程 ABBA 测试重新建立正式基线。

| spike | CUTLASS W4A4 | Ours | 相对 CUTLASS | Ours 慢多少 |
|---|---:|---:|---:|---:|
| binary | 27.782 us | 77.500 us | 0.358x | 2.789x |
| ternary | 22.656 us | 80.938 us | 0.280x | 3.573x |

Projection 的异常不仅是“比 CUTLASS 慢”。Ours binary 在 Projection 上的延迟与输出列数三倍的 QKV 接近：

| 算子 | shape | Ours binary |
|---|---|---:|
| Projection | `197×768×768` | 77.500 us |
| QKV | `197×768×2304` | 75.485 us |

这说明 Projection 当前主要受 launch 拓扑、资源占用、同步和 epilogue 固定开销限制，而不是纯粹受 GEMM 运算量限制。

## 3. 已确认的根因

### 3.1 当前 Projection 误入 shared-memory transpose epilogue

当前 `K=768` 且 `N=768` 的分支显式使用 `transpose=true`。这个路径先把 FP16 结果写入 shared memory，执行 CTA 级同步，再从 shared memory 搬到全局内存。对独立 Projection GEMM 而言，输出本来就是目标布局，这次 transpose/copy 没有提供必要的功能。

Profiler 证据如下：

| 路径 | 寄存器/线程 | 动态 shared memory/CTA | 资源上限 CTA/SM |
|---|---:|---:|---:|
| Projection，transpose 开启 | 102 | 22 KiB | 2 |
| 相同族 kernel，transpose 关闭 | 66 | 18 KiB | 3 |

因此第一优先级不是修改 BMMA，而是为 standalone Projection 提供直接 global-store epilogue，并保留真正需要转置或融合的旧路径。

### 3.2 当前 CTA 太小，权重 tile 被重复请求

Ours 当前采用 `M32×N64×K256`、8 warp 的 CTA。Projection 的 grid 为：

$$
N_{\mathrm{CTA,ours}}=left\lceil\frac{197}{32}\right\rceil
\left\lceil\frac{768}{64}\right\rceil
=7\times12=84
$$

CUTLASS 使用 `M64×N128×K128` CTA，grid 为：

$$
N_{\mathrm{CTA,cutlass}}=left\lceil\frac{197}{64}\right\rceil
\left\lceil\frac{768}{128}\right\rceil
=4\times6=24
$$

当前 Ours 每个 CTA 使用 256 个线程，寄存器限制使它最多驻留 2 CTA/SM。8 个 SM 总共只能同时驻留 16 个 CTA，因此需要约 6 个 CTA wave：

$$
N_{\mathrm{wave,ours}}=left\lceil\frac{84}{8\times2}\right\rceil=6
$$

CUTLASS 每个 CTA 使用 128 个线程，资源允许 3 CTA/SM，24 个 CTA 恰好可以一波覆盖：

$$
N_{\mathrm{wave,cutlass}}=left\lceil\frac{24}{8\times3}\right\rceil=1
$$

这会使短小的 Projection 对 launch wave、同步和调度开销非常敏感。

### 3.3 activation 更小，但当前 CTA 拓扑使总 tile 流量反而更高

单个完整矩阵的压缩数据量为：

$$
B_{W4}=\frac{768\times768\times4}{8}=294912\ \mathrm{B}=288\ \mathrm{KiB}
$$

$$
B_{A4}=\frac{197\times768\times4}{8}=75648\ \mathrm{B}=73.875\ \mathrm{KiB}
$$

$$
B_{A1}=\frac{197\times768}{8}=18912\ \mathrm{B}=18.469\ \mathrm{KiB}
$$

Ours 的 activation 确实只有 CUTLASS 的四分之一。问题在于当前 CTA 在 M 方向把同一份权重分成 7 组请求，而 CUTLASS 只分成 4 组；在 N 方向，Ours 又要请求 12 份 activation tile，而 CUTLASS 只需 6 份。忽略边界 padding，理想的 global/L2 到 shared tile 请求量约为：

$$
B_{\mathrm{cutlass,tile}}
=4B_{W4}+6B_{A4}
=1595.25\ \mathrm{KiB}
$$

$$
B_{\mathrm{ours,current,tile}}
=7B_{W4}+12B_{A1}
=2237.625\ \mathrm{KiB}
$$

二者比例为：

$$
\frac{B_{\mathrm{ours,current,tile}}}{B_{\mathrm{cutlass,tile}}}
\approx1.403
$$

这不是“DRAM compulsory bytes 增加了 40.3%”。重复权重大概率命中 L2，但 L2 到 shared 的请求、地址计算和 `cp.async` 数量仍然存在。真正的问题是小 CTA 没有把 A1 的存储优势转化为更大的 B tile 重用。

如果 Ours 改成 `M64×N128` CTA，则对应估算为：

$$
B_{\mathrm{ours,target,tile}}
=4B_{W4}+6B_{A1}
=1262.8125\ \mathrm{KiB}
$$

相对 CUTLASS：

$$
\frac{B_{\mathrm{ours,target,tile}}}{B_{\mathrm{cutlass,tile}}}
\approx0.792
$$

这时低比特 activation 才能形成约 20.8% 的 tile 流量优势。

### 3.4 当前 W4A1 主循环重复读取 A fragment

通用 W4A1 循环把 `weight_plane` 放在外层，每处理一个 W bit-plane 都重新从 shared memory 读取 A fragment。W4A1 的四个 plane 使用完全相同的 A，因此四次读取中只有第一次是必要的。

目标顺序应改为：每个 K tile 只加载一次 A fragment，把它保留在寄存器中，然后依次处理四个 W plane。S12.1 的 FC2 已经实现过 positive-A reuse 思路，但当前 dispatch 只覆盖 `K=3072`，没有覆盖 Projection 的 `K=768`。

### 3.5 BMMA 本身不是 4 倍慢的原因

在当前 Orin SM87 上做过依赖链和饱和 issue 微基准：

| 指令 | 单 warp 依赖链完成延迟 | 饱和时 warp-instruction/SM |
|---|---:|---:|
| `mma.sync.m16n8k256.b1` | 约 28.005 cycles | 约 2.123 cycles |
| `mma.sync.m16n8k64.s4` | 约 28.005 cycles | 约 2.123 cycles |

对于一个 `M16×N8×K256` 输出块，CUTLASS 需要四条 INT4 MMA：

$$
N_{\mathrm{IMMA,W4A4}}=\frac{256}{64}=4
$$

Ours W4A1 需要四个权重 bit-plane，每个 plane 一条 BMMA：

$$
N_{\mathrm{BMMA,W4A1}}=4
$$

所以 binary W4A1 的 Tensor Core 指令数与 CUTLASS 理论持平；它的潜在优势来自更小的 activation 搬运，当前损失来自 tile、复用、资源和 epilogue，而不是 BMMA 指令本身。

ternary W4A2 需要正负两极：

$$
N_{\mathrm{BMMA,W4A2}}=2\times4=8
$$

因此 dense ternary 的 Tensor Core 指令数理论下限约为 CUTLASS 的两倍，必须单独分析，不能承诺和 W4A1 相同的目标。

## 4. 优化后的目标架构

### 4.1 主候选：Projection 专用 `M64×N128×K256`、4-warp CTA

不能简单把现有通用 geometry 的宏参数改大，因为现有 `M32×N64` 路径把 warp 数固定为 8。计划新增独立的 `ProjectionW4A1Geometry`，明确控制 CTA、warp tile、pipeline 和 epilogue。

主候选配置如下：

| 项目 | 目标值 |
|---|---:|
| CTA tile | `M64×N128×K256` |
| warp 数 | 4 |
| 线程数 | 128 |
| warp tile | `M32×N64` |
| K tile 数 | 3 |
| pipeline | 先从 2-stage 开始 |
| grid | `4×6=24 CTA` |
| epilogue | 直接 INT32 或 FP16 half2 global store |

每个 warp 的输出 fragment 数为：

$$
N_{\mathrm{frag/warp}}
=\frac{32}{16}\times\frac{64}{8}
=16
$$

每个 warp 在完整 K 维上的 W4A1 BMMA 数为：

$$
N_{\mathrm{BMMA/warp}}
=16\times3\times4
=192
$$

CUTLASS 同一 warp tile 的 INT4 MMA 数为：

$$
N_{\mathrm{IMMA/warp}}
=16\times\frac{768}{64}
=192
$$

这使新 geometry 在 Tensor Core 指令数上与 CUTLASS 对齐，同时把 CTA 数从 84 降到 24，并保留 A1 搬运优势。

### 4.2 shared memory 预算

每个 `K256` stage 的 activation 数据为：

$$
B_{A,stage}=\frac{64\times256}{8}=2048\ \mathrm{B}
$$

每个 stage 的 W4 数据为：

$$
B_{W,stage}=\frac{256\times128\times4}{8}=16384\ \mathrm{B}
$$

2-stage 总 shared memory 为：

$$
B_{\mathrm{smem,2stage}}
=2\times(2048+16384)
=36864\ \mathrm{B}=36\ \mathrm{KiB}
$$

3-stage 为：

$$
B_{\mathrm{smem,3stage}}=54\ \mathrm{KiB}
$$

Orin 每个 SM 约有 164 KiB shared memory。三个 3-stage CTA 会消耗约 162 KiB，几乎没有布局 padding 和其他动态空间余量。因此主实现先采用 2-stage；只有 profiler 证明 memory scoreboard stall 仍是主要瓶颈时才测试 3-stage。

### 4.3 寄存器预算与 plane 调度

为了让 128-thread CTA 达到 3 CTA/SM，理论寄存器上限为：

$$
R_{\max}
=\left\lfloor\frac{65536}{3\times128}\right\rfloor
=170\ \mathrm{registers/thread}
$$

考虑寄存器分配粒度，工程目标设置为不超过 160 registers/thread，硬门禁是不超过 168 且 CUDA occupancy API 实测仍为 3 CTA/SM。

`M32×N64` warp tile 会产生 16 个 accumulator fragment。实现时不能同时保留四套 plane accumulator，否则会直接造成寄存器爆炸。采用以下调度：

1. 每个 K tile 只加载一套 A fragment。
2. plane 0 的 BMMA 直接 seed running total，避免一次额外清零和加法。
3. plane 1、2、3 共用一套 temporary accumulator，完成 shift/add 后立即复用。
4. 如果寄存器超过目标，按 `N32` 子区间分两段完成一个 warp tile，减少临时 accumulator 的 live range。
5. 任何 local-memory spill 都判定该候选失败，不用更低 occupancy 掩盖 spill。

## 5. 分阶段实施计划

### PROJ-P0：建立公平、可重复的基线

先修改 benchmark 合同，不改变 kernel 算法：

- 给 Ours 增加预分配输出的 `*_out` API，排除 timed region 内的 `torch::empty`。
- 为 CUTLASS 和 Ours 建立相同的 core-only 合同：预打包输入、预分配 INT32 输出、只计 GEMM。
- 建立相同的 layer-complete 合同：两边都包含等价的 scale、bias 和 FP16 输出转换。
- 保留 SNN fused 合同作为第三张表，但不与 core-only 数字混算。
- 同一进程中按 A/B/B/A 顺序交错测试 baseline 和 candidate，降低 DVFS 漂移影响。
- 每轮插入 CUTLASS sentinel，记录时钟、温度和功耗模式。

正式计时参数：

| 项目 | 设定 |
|---|---|
| warmup | 不少于 20 次，并保证至少 500 ms 稳态预热 |
| timed iteration | 每批不少于 100 次 |
| timing batch | 7 批，报告批均值中位数 |
| 数据重复 | 5 套 SKS 矩阵 |
| 计时工具 | CUDA Events，同一 stream |
| 编译、packing、NPY I/O | 全部排除 |

PROJ-P0 完成以前，不再用旧的 `27.782 us` 和 `77.500 us` 作为新实现的最终加速比依据；它们只用来定位异常。

### PROJ-P1：删除 standalone transpose epilogue

实现内容：

- `K=768`、`N=768`、standalone Projection 改为 `transpose=false`。
- INT32 core-only 直接向预分配输出写回。
- layer-complete 路径直接做 vectorized FP16 half2 store。
- fused QKV、状态更新或真实需要 transpose 的调用继续保留原路径，不能全局删除。

预期资源变化：

- 寄存器从当前约 102 registers/thread 降到接近 66。
- 动态 shared memory 从约 22 KiB 降到接近 18 KiB。
- 资源驻留从 2 CTA/SM 恢复到 3 CTA/SM。
- 删除一次 CTA barrier 和一次 shared-to-global copy。

验收条件：结果完全正确、无其他路由回归、延迟不回退。预计收益区间为 15% 到 30%，但最终只接受实测结果，不把估计写入结果表。

### PROJ-P2：K768 positive-A fragment 复用

实现内容：

- 把 S12.1 FC2 已验证的 positive-A reuse 思路扩展到固定 3 个 K256 tile 的 Projection。
- A fragment 每个 K tile 只做一次 shared-to-register load。
- 四个 W plane 复用同一份 A fragment。
- plane 0 seed running total，其他 plane 使用 compile-time coefficient。
- 只为 `activation_mode=1` 生成该特化，负极或 ternary 不误入。

理论上每个 A fragment 的 shared 读取次数由 4 次下降到 1 次：

$$
N_{\mathrm{A,LDS,new}}
=\frac{1}{4}N_{\mathrm{A,LDS,old}}
$$

验收条件：SASS 中没有额外 local load/store；寄存器增加不能导致 CTA/SM 降级；PROJ-P2 相对 PROJ-P1 不回退。预计独立收益区间为 5% 到 15%。

### PROJ-P3：Orin 专用 CTA/warp tile 搜索

候选不并发编译或运行，逐个产生独立扩展和 JSON 结果：

| 候选 | CTA tile | warp 数 | grid CTA | 目的 |
|---|---|---:|---:|---|
| G0 | `M32×N64` | 8 | 84 | 当前几何控制组 |
| G1 | `M32×N64` | 4 | 84 | 隔离线程/CTA 开销 |
| G2 | `M32×N128` | 8 | 42 | 增加 A tile 重用 |
| G3 | `M64×N64` | 8 | 48 | 增加 W tile 重用 |
| G4 | `M64×N128` | 4 | 24 | 主候选，与 CUTLASS grid 对齐 |

每个候选必须记录：

- grid、block、动态 shared memory。
- registers/thread、理论和实测 active CTA/SM。
- local load/store 数量。
- Tensor Core 指令数。
- barrier、shared load、L2 sector 和 DRAM byte 指标。
- 5 套矩阵的 ABBA 中位数、最差值和变异系数。

G4 的准入目标是：

- 128 threads/CTA。
- 2-stage shared memory 约 36 KiB。
- 不超过 160 registers/thread；若处于 161 到 168，则必须证明仍是 3 CTA/SM。
- 0 local-memory spill。
- 24 CTA 在 8 SM 上形成一波执行。

如果 G4 因寄存器分配只能达到 2 CTA/SM，则优先测试 `N32` 分段缩短 live range；如果仍然失败，再由 G2/G3 中选择实测最快者，不强行保留“大 tile”。

### PROJ-P4：针对恰好三个 K tile 的 pipeline

Projection 恰好包含三个 K256 tile，因此不需要为任意 K 写复杂循环。2-stage 调度固定为：

```text
preload K0
preload K1
compute K0，同时 prefetch K2
compute K1
compute K2
drain
```

优化项目包括：

- `cp.async` 的 group 提交和等待位置。
- A1 与 W4 shared layout 的 bank conflict。
- 地址增量全部 compile-time 化，删除通用 K 循环的整除和分支。
- 在 K0/K1/K2 之间交错 W plane，避免同一类 scoreboard stall 连续堆积。
- 仅在 Nsight Compute 显示 memory dependency 是主瓶颈时测试 3-stage。

3-stage 如果让 active CTA/SM 下降，或者没有带来超过测量噪声的稳定收益，立即回退到 2-stage。

### PROJ-P5：epilogue 与写回收尾

保留两个明确入口：

1. core-only：INT32 直接写回，用于和 CUTLASS 严格比较。
2. layer-complete：完成 scale、可选 bias 和 FP16 half2 直接写回。

scale/bias 采用向量化读取，处理最后 5 个有效 M 行时必须 predicate store。`N=768` 可以被 128 整除，不需要 N 方向 scalar tail。

M 方向的 CTA padding 利用率为：

$$
\eta_M=\frac{197}{4\times64}\approx76.95\%
$$

虽然大 M tile 的 padding 比当前 `M32` 更高，但 G4 只启动 24 CTA。最后一个 M tile 中无效的 M16 fragment 不应执行 BMMA；只保留有效的 5 行写回，避免 OOB。

### PROJ-P6：dispatch、回退与端到端接入

新 kernel 初始只在以下条件同时满足时启用：

```text
M == 197
K == 768
N == 768
activation_mode == 1
weight_bits == 4
standalone_projection == true
```

任何其他 shape、ternary 输入、融合路径或不满足 alignment 的输入都回退到现有 kernel。稳定后再评估是否把 geometry 扩展到 QKV/FC1，不能在 Projection 实验中偷偷改变其他三层的路由。

## 6. ternary W4A2 的独立支线

W4A2 的正负两极使 BMMA 数量翻倍，而且同时保存 P/N fragment 会进一步增加寄存器压力。其优化顺序为：

1. 先复用 PROJ-P1 的直接 epilogue。
2. P/N activation 分别只加载一次并跨四个 weight plane 复用，但不要让两极 fragment 同时长时间存活。
3. 测试 `M32×N128` 和 `M64×N64`，不默认照搬 W4A1 的 4-warp G4。
4. 对独立随机 dense ternary，增加原生 signed INT4 路由作为工程对照；它不再具有 A2 存储合同，必须单列为 hybrid/native-s4 结果。
5. 对真实 SNN trace 再评估 P/N block sparsity 和 tile skip。独立随机 10% 元素稀疏几乎不会产生全空 `M16×K256` tile，不能据此否定真实 trace 的结构化稀疏收益。

binary 和 ternary 最终至少给出两张表，不能用 binary 的优化加速比代表 ternary。

## 7. 正确性测试

### 7.1 数值门禁

core-only INT32 必须逐元素完全等于 CPU/PyTorch reference：

$$
E_{\max}=\max_{m,n}|C^{\mathrm{kernel}}_{m,n}-C^{\mathrm{ref}}_{m,n}|=0
$$

FP16 epilogue 与现有语义比较时，reference 必须使用相同的 INT32 accumulation、scale、bias 和 FP16 conversion 顺序。不能因为 FP16 在大整数上舍入，就把误差归因于 GEMM。

### 7.2 输入覆盖

- binary density：0%、1%、10%、50%、100%。
- 权重值：全零、全 `-8`、全 `7`、交替符号和完整随机 `[-8,7]`。
- 目标 shape：`197×768×768` 的 5 套 SKS 实例。
- M tail：额外测试 `M=193`、`M=197`、`M=208`，验证最后一个 CTA。
- dispatch guard：`N=640/768/896` 和 `K=512/768/1024`，只有目标 shape 命中特化。
- 每个候选连续执行 1000 次 deterministic stress test，任何一次不一致都不得进入性能表。

## 8. Profile 与性能归因

### 8.1 必采集指标

| 类别 | 指标 |
|---|---|
| 静态资源 | registers/thread、shared memory/CTA、block size、grid size |
| 驻留 | active warps/SM、active CTA/SM、achieved occupancy |
| Tensor Core | BMMA/IMMA 指令数、tensor pipe active |
| memory | global/L2/shared sectors、DRAM bytes、shared bank conflict |
| 调度 | eligible warps/cycle、long scoreboard、barrier、not selected |
| spill | local load/store 指令和 local-memory bytes |
| 波动 | GPU clock、温度、功耗模式、批内 CV |

Nsight Systems 的 tracing duration 只用于观察 launch 拓扑和同步关系，不作为最终微秒数。最终延迟只使用 CUDA Events。Nsight Compute 如果因权限无法采集，则至少保存 `ptxas` 资源报告、`cuobjdump`/SASS 指令计数和 CUDA occupancy API 结果，并在报告中标出缺失项。

### 8.2 必须回答的归因问题

每一阶段结束后，报告不只写“快了多少”，还要明确回答：

- PROJ-P1 的收益来自寄存器、shared memory、barrier 还是 store 数量？
- PROJ-P2 是否真的减少 A 的 shared load，而不是把它变成 spill？
- G4 是否达到一波 CTA 覆盖？如果没有，受哪个资源约束？
- A1 的 L2/shared 流量是否低于 CUTLASS，还是仍被地址/布局开销抵消？
- Tensor pipe 是满载、依赖链受限，还是 warp 不够 eligible？
- 最终差距来自 mainloop 还是 epilogue？

## 9. 结果表与消融格式

实施报告使用下面的统一表格，core-only 和 layer-complete 分开填写：

| 版本 | 关键改动 | us | 相对上一版 | 相对 CUTLASS | regs/thread | smem/CTA | CTA/SM | spill |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PROJ-P0 | 公平基线 | 待测 | - | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P1 | direct epilogue | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P2 | K768 A reuse | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P3-G1 | 4-warp small CTA | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P3-G2 | `M32×N128` | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P3-G3 | `M64×N64` | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P3-G4 | `M64×N128` | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| PROJ-P4 | 最终 pipeline | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

性能加速比统一定义为：

$$
S_{\mathrm{ours/CUTLASS}}
=\frac{T_{\mathrm{CUTLASS}}}{T_{\mathrm{ours}}}
$$

数值大于 1 才表示 Ours 更快。

## 10. 验收标准与停止条件

### 10.1 正确性与稳定性硬门禁

- 所有 INT32 测试逐元素误差为零。
- 连续 1000 次 launch 不得出现非确定性错误。
- 不得出现 local-memory spill。
- 5 个 repeat 的中位延迟必须改善，且最差 repeat 不明显回退。
- 非目标 shape 必须稳定回退，ImageNet 其余三个 linear 不得因 dispatch 修改出现超过 3% 的稳定回退。

### 10.2 性能目标

正式目标以 PROJ-P0 的新公平基线为准：

- 最低验收：binary Ours 达到 CUTLASS 延迟的 1.5 倍以内。
- 工程目标：binary Ours 达到 CUTLASS 延迟的 1.2 倍以内。
- 挑战目标：binary Ours 在相同输出合同下达到或超过 CUTLASS。

这些是阶段目标，不是预先承诺的实验结论。若 G4 不能同时满足寄存器和驻留要求，选择 G2/G3 的实测最优方案，不为了追求表面上的大 tile 接受 spill 或不稳定性。

### 10.3 候选立即淘汰条件

- 正确性失败一次。
- 编译产生 local spill。
- occupancy 降低且 ABBA 测试没有稳定收益。
- 3-stage 因 shared memory 使驻留下降，收益又低于测量噪声。
- 只在单次冷启动中更快，五套矩阵中位数不改善。
- 依赖改变输入稀疏分布或减少数学工作量，导致不再与 CUTLASS 计算同一结果。

## 11. 容量与 Orin 安全策略

为了避免 Jetson 内存压力导致系统或模型卡死：

- 设置 `MAX_JOBS=1`，CUDA 扩展串行编译。
- 每次只编译和加载一个候选，不让多个大型 extension 并存。
- benchmark 每次只加载一套 `197×768×768` 数据，完成后显式释放。
- kernel-level 优化阶段不加载完整 ImageNet 和完整 ViT-B checkpoint。
- 每个候选先运行短 correctness test，再进行 profile，最后才运行长计时。
- 运行前检查 `MemAvailable`，低于 3 GiB 时停止新一轮编译或 profile。
- Nsight Compute 串行采样有限 kernel，不对完整模型做全指标 replay。
- 保留通用 kernel fallback；新特化异常时无需重新启动整套端到端流程。

## 12. 预计代码改动位置

| 文件 | 计划改动 |
|---|---|
| `torch_extension/w5a1_bgemm_kernel.cu` | standalone direct epilogue、K768 A reuse、Projection 专用 geometry、严格 dispatch |
| `torch_extension/w5a1_bgemm.cpp` | 增加预分配输出绑定和专用入口 |
| `torch_extension/native_bgemm.py` | 暴露候选选择、build 标识与安全回退 |
| `scripts/benchmark_sks_four_kernels.py` | 统一输出合同、ABBA 计时、资源与环境记录 |
| `scripts/benchmark_projection_orin.py` | Projection 消融、五实例与 stress test |
| `tests/test_projection_w4a1.py` | exact correctness、tail、dispatch guard、1000 次稳定性 |
| `results/` | 保存逐批原始 JSON，不只保存汇总表 |
| `docs/` | 生成最终中文优化报告与消融结果 |

## 13. 实施顺序

严格按以下顺序推进，每一步都保留可独立回退的编译开关：

1. 完成 PROJ-P0，修正 benchmark 合同并冻结基线。
2. 完成 PROJ-P1，只验证 direct epilogue 的独立贡献。
3. 完成 PROJ-P2，只验证 K768 A reuse 的独立贡献。
4. 完成 PROJ-P3，逐个测试 G1 到 G4，不并行占用 Orin 容量。
5. 对胜出 geometry 完成 PROJ-P4 pipeline 调优。
6. 完成 PROJ-P5 的两个输出合同和全面 correctness stress。
7. 完成 PROJ-P6 dispatch 接入，并回归 ImageNet 四个 linear。
8. 最后才运行端到端 ImageNet，报告 kernel-level 与 end-to-end 两种加速。

## 14. 预期最终交付物

- 一个仅命中 `197×768×768` binary Projection 的 Orin 专用 W4A1 kernel。
- 一个保留现有行为的安全 fallback。
- CUTLASS 与 Ours 的 core-only、layer-complete 两套公平表格。
- PROJ-P0 到 PROJ-P4 的逐阶段消融数据和 Nsight 资源证据。
- binary 与 ternary 分开的结论。
- ImageNet 四个 linear 的回归表。
- 完整端到端 ImageNet 结果，且明确区分 kernel-only 与模型端到端计时。

## 15. 当前建议

最值得优先实施的是 PROJ-P1 和 PROJ-P2：它们改动局部、风险低，而且 profiler 已经直接证明 transpose 路径损害寄存器与驻留。完成这两步并重新建立公平基线后，再实现 `M64×N128×K256`、4-warp geometry。这样能够分清收益究竟来自删除错误 epilogue、A fragment 复用，还是 CTA 拓扑本身，也便于论文中给出可信的消融结论。
