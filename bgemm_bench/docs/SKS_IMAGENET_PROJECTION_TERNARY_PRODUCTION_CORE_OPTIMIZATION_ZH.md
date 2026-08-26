# ImageNet Projection Ternary 生产 Linear Core 优化报告

## 1. 本轮纠正的实验目标

本轮不比较 endpoint fusion，也不把 residual、DyHT/ST-BIF 或 P/N producer
计入结果。CUTLASS 与 Ours 使用完全相同的 core-only 边界：

$$
A_{197\times768}W_{768\times768}
\longrightarrow C_{197\times768}^{\mathrm{INT32}}.
$$

双方均使用预打包输入和预分配输出；packing、Python validation、allocation 和
negative-row-count producer 不计时。所有 kernel 计算相同的 signed ternary A 与
signed W4 数学结果，并逐元素与 dense INT32 reference 比较。

本轮首先将端到端生产 linear 中已经验证的优化移入 core-only kernel：

- P/N 两条独立 BMMA accumulator chain；
- W fragment 在 P/N 之间共享；
- P/N A fragment 跨四个 W bit-plane 复用；
- 固定 $$K=768$$ 的三个 K256 stage；
- 16-byte `cp.async` fragment-major global-to-shared；
- 生产 M32×N64 warp ownership 和无 dense 中间分配的 core 输出。

在这个生产双 accumulator 基线上继续做 Orin tile 平衡，最终接受
`T14 balanced M64×N64 complement-Horner`。

## 2. Core-only 最终结果

五个 SKS ImageNet Projection ternary 随机实例的正式多路正反序结果为：

| 实现 | CTA tile | accumulator | 中位延迟 | 配对 CUTLASS/Ours |
|---|---:|---|---:|---:|
| CUTLASS signed W4A4 | CUTLASS | INT32 | **19.182 us** | 1.0000x |
| T1 旧 core | M128×N64 | complement，单结果集 | 25.119 us | 0.7623x |
| T11 生产 linear core | M32×N64 | P/N 双 accumulator | 25.030 us | 0.7547x |
| T12 平衡双链 | M64×N64 | P/N 双 accumulator | 25.412 us | 0.7637x |
| **T14 最终** | **M64×N64** | **complement，单结果集** | **23.076 us** | **0.8321x** |

正式配对收益：

$$
\operatorname{speedup}(\mathrm{T14}/\mathrm{T1})=1.0944\times,
$$

$$
\operatorname{speedup}(\mathrm{T14}/\mathrm{production\ dual})
=1.0877\times.
$$

T14 尚未超过 CUTLASS。按正式配对中位数，CUTLASS 仍快：

$$
\frac{1}{0.8321}=1.2018\times.
$$

因此本轮结论是：生产 linear 优化已经正确移入并作为直接对照；在相同 INT32
core 合同下，T14 将上一版 Ours 提升约 $$9.44\%$$，但距离 CUTLASS 仍有约
$$20.18\%$$ 的倍率差距。

## 3. 端到端生产 Linear 与 CUTLASS 的直接对比

为避免再次把新做的 fusion 当成 core-only 优化，本轮另外保留了一组独立实验：
**不改写生产 kernel**，直接调用端到端代码中原有的
`native.w4a2_linear_packed`，与 CUTLASS 的同输出 linear 路径比较。双方合同均为：

$$
A_{197\times768}^{\mathrm{ternary}}
W_{768\times768}^{\mathrm{signed\ W4}}
\longrightarrow Y_{197\times768}^{\mathrm{FP16}}.
$$

输入已经打包，输出为相同的 FP16 linear 结果；packing、reference 和 Python
validation 不计时。CUTLASS 必须执行 INT32 GEMM 及其所需 FP16 epilogue；生产
W4A2 则使用端到端代码里已有的单 kernel FP16 epilogue，不是本轮临时构造的
fusion。

五个 SKS 随机实例的正式正反序结果如下：

| 同输出 Linear 路径 | 中位延迟 | 相对 CUTLASS |
|---|---:|---:|
| CUTLASS W4A4 INT32 core + FP16 epilogue | 37.965 us | 1.0000x |
| **端到端现有 W4A2 production linear** | **37.807 us** | **1.0147x** |
| T14 INT32 core + 独立 FP16 epilogue（诊断项） | 41.919 us | 0.9056x |

因此，在用户要求的“直接拿端到端 linear kernel 与 CUTLASS 比”的口径下，现有
production ternary linear 已经基本持平，并取得约 $$1.47\%$$ 的小幅领先：

$$
\operatorname{speedup}
=\frac{T_{\mathrm{CUTLASS\ linear}}}
       {T_{\mathrm{production\ W4A2\ linear}}}
=1.0147\times.
$$

第三行仅用于说明边界，不能当成 T14 的最终 linear 性能：T14 的 core 虽然优于
旧 core，但当前尚未接回生产 FP16 epilogue，额外 kernel launch 和 INT32
中间张量使两 kernel 路径变慢。也就是说，正式结论分别是：

- 现有 production linear 与 CUTLASS linear 的直接对比为 $$1.0147\times$$；
- 新 T14 只宣称 INT32 core 相对旧 T1 为 $$1.0944\times$$；
- 在把 T14 的计算主体接入生产 linear 之前，不宣称 T14 有端到端 linear 加速。

该实验的每个实现前后均与 dense FP16 reference 比较，五个实例的最大绝对误差
均为 0。原始 CUDA Event 样本保存在
`results/projection_orin_ternary_linear_vs_cutlass_abba_v1.json`。

## 4. 为什么不能直接照搬生产双 accumulator

### 4.1 生产双链的作用

直接 P/N 形式为：

$$
C_b^+=\operatorname{popc}(P\mathbin{\&}W_b),
$$

$$
C_b^-=\operatorname{popc}(N\mathbin{\&}W_b).
$$

它保留两条互相独立的 BMMA dependency chain，最终计算：

$$
C=\sum_{b=0}^{3}c_b(C_b^+-C_b^-),
\qquad c_b\in\{1,2,4,-8\}.
$$

在端到端 kernel 中，双链与复杂 FP16 endpoint tail 共存，能够用独立 BMMA
覆盖部分 accumulator dependency latency，所以生产实现保留这项设计是合理的。

### 4.2 core-only 中的额外代价

若 direct P/N 对两套结果分别执行 signed-W4 Horner：

$$
C^+=((-2C_3^+ + C_2^+)2+C_1^+)2+C_0^+,
$$

$$
C^-=((-2C_3^- + C_2^-)2+C_1^-)2+C_0^-,
$$

$$
C=C^+-C^-.
$$

则每个输出 fragment 同时保留两套累计值，还需要两套移位/加法和最终相减。
M128×N64 的完整 A-cache 双链版本达到 154 registers/thread，只能驻留
1 CTA/SM。即便通过 shared-A 重读将其降到 90 registers/thread、恢复
2 CTA/SM，筛选结果仍慢，说明瓶颈已经不是 occupancy 单一因素。

### 4.3 complement 恒等式为什么更适合 core-only

对每一个 W4 bit-plane：

$$
\operatorname{popc}(P\mathbin{\&}W_b)
-\operatorname{popc}(N\mathbin{\&}W_b)
$$

可以改写成：

$$
\operatorname{popc}(P\mathbin{\&}W_b)
+\operatorname{popc}(N\mathbin{\&}\neg W_b)
-\operatorname{popc}(N).
$$

由于 signed W4 系数之和为：

$$
\sum_{b=0}^{3}c_b=1+2+4-8=-1,
$$

最终只需要一套 Horner accumulator 和一次 row correction：

$$
R_b=\operatorname{popc}(P\mathbin{\&}W_b)
+\operatorname{popc}(N\mathbin{\&}\neg W_b),
$$

$$
C=((-2R_3+R_2)2+R_1)2+R_0+\operatorname{popc}(N).
$$

它没有减少 dense ternary 的 BMMA 数量，但减少了长期 accumulator、第二套
Horner 整数运算和最终 P/N subtraction。T12 与 T14 使用完全相同的 M64×N64
几何、BMMA 数量和全局加载结构，T14 仅改变上述累计代数，正式中位延迟由
25.412 us 降到 23.076 us。

## 5. Orin tile 重平衡

资源记录如下：

| 版本 | Registers/thread | Shared/CTA | CTA/SM | Grid |
|---|---:|---:|---:|---:|
| T1 M128×N64 complement | 114 | 48 KiB | 2 | 12×2=24 |
| T11 M32×N64 production dual | 54 | 30 KiB | 4 | 12×7=84 |
| T12 M64×N64 dual | 70 | 36 KiB | 3 | 12×4=48 |
| **T14 M64×N64 complement** | **58** | **36 KiB** | **4** | **12×4=48** |

T11 直接复用生产 M32×N64 几何，寄存器和 occupancy 很好，但每个 N tile 要为
7 个 M CTA 重复发起权重搬运，并承担 84 个 CTA 的固定开销。T1 将重复 M block
降到 2 个，但每 CTA 工作过长且只有 24 CTA，Orin 的 8 个 SM 只有两 CTA 驻留。

T14 选择中间点：

- M block 从 2 个变为 4 个；
- grid 从 24 CTA 增至 48 CTA；
- occupancy 从 2 CTA/SM 增至 4 CTA/SM；
- 每个 warp 的输出 fragment 数减半；
- 三个 K256 stage 和跨 W plane 的 A-cache 保留。

相对 T1，T14 会增加 CTA 级权重重复读取，但同一 N tile 的权重能从 L2 重用；
更高的 warp/CTA 并发和更短 CTA 临界路径在 8-SM Orin 上取得净收益。

## 6. 被拒绝的候选

| 候选 | 资源或设计 | 拒绝原因 |
|---|---|---|
| T0 M128×N64 direct dual + A-cache | 154 registers，1 CTA/SM | 双链寄存器导致 occupancy 降级 |
| T6 M128×N48 direct dual | 124 registers，42 KiB，2 CTA/SM | N 变窄后 CTA 数和 activation 重复增加，仍未胜出 |
| T10 M128×N64 N-chunk dual | 128 registers，2 CTA/SM | 分段 accumulator 降低同一时刻的输出级 ILP |
| T11 M32×N64 production dual | 54 registers，4 CTA/SM | 权重重复和 CTA 固定开销过高 |
| T12 M64×N64 balanced dual | 70 registers，3 CTA/SM | 双 Horner/双 accumulator 仍有额外整数和寄存器成本 |
| T13 M128×N64 shared-A dual | 90 registers，2 CTA/SM | shared A 重读消除了 A-cache 收益，双链仍未补回差距 |

这些候选均逐元素正确且无 local memory/spill；拒绝依据是同一 Orin 上的配对或
正式计时，不是编译失败。

## 7. 正确性与计时协议

- 硬件：Jetson Orin Nano，SM87，8 SM，25 W；
- 数据：SKS ImageNet ViT-B Projection，5 个随机 ternary/W4 实例；
- 每个实例先执行所有候选并与 dense INT32 reference 比较；
- 每个实例交错稳定 1000 ms；
- 每个计时块 200 次调用；
- 每轮按 forward/reverse 对称顺序测量所有实现，共 9 轮；
- 正式结果保存全部原始 CUDA Event sample；
- T14 额外同步重放 1000 次；
- 所有实现最大绝对误差均为 0；
- T14 stress 最大绝对误差为 0。

测试期间 GPU 温度从 49.8 摄氏度升至 53.8 摄氏度。PyTorch 进程内最终仅保留
32 MiB allocator cache；没有并行 nvcc，没有触发通用大模板扩展重编译，也没有
出现内存不足。

## 8. 产物

- 公共 CUDA 实现：`torch_extension/projection_w4a2_kernel.cu`；
- T14 编译入口：`torch_extension/projection_w4a2_complement_m64n64_kernel.cu`；
- T14 Python API：`torch_extension/projection_w4a2_complement_m64n64.py`；
- 正式 benchmark：`scripts/benchmark_projection_ternary_production_core_orin.py`；
- 正式 core-only 原始结果：`results/projection_orin_ternary_production_core_abba_v2.json`；
- production linear 直接对比 benchmark：
  `scripts/benchmark_projection_ternary_linear_vs_cutlass_orin.py`；
- production linear 直接对比原始结果：
  `results/projection_orin_ternary_linear_vs_cutlass_abba_v1.json`。

T14 当前是 kernel-level core-only winner。它尚未接入端到端 endpoint；后续如果
要进入 S12.x，negative row count 应在上游 P/N producer 中顺带生成，不能在
linear 前单独启动一个 metadata kernel。
