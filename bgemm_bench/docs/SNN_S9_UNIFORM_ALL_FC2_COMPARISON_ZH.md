# S9 统一全 FC2 调度：S7.2、S9、S9.2 对比与负优化分析

> 历史说明：本文中的 S9.2 是旧的 next-FC1 lazy retained commit。即时 gate、
> 同 timestep retained update、W4A1 switching 和重新 benchmark 的最终结果见
> `docs/SNN_S9_2_REDO_IMMEDIATE_GATE_W4A1_SWITCH_ZH.md`；旧结果仅保留为优化轨迹。

## 1. 结论

本实验严格取消 block-specific 和 timestep-specific scheduling：只选择 Transformer
block 内的 **FC2** 这一种 linear，对 12 个 block 的 FC2、T1--T8 全部使用同一套
tag 算法、阈值和 kernel。

结果是：当前统一调度下，S9 和 S9.2 都是负优化。

- 两轮 200 图 latency 实验中，T8 的 S7.2、S9、S9.2 分别为
  `4.510648 ms`、`4.542841 ms`、`4.679225 ms`；
- S9 比 S7.2 慢 `32.193 us`，即回退 `0.714%`；
- S9.2 比 S7.2 慢 `168.577 us`，即回退 `3.737%`；
- S9.2 的 FC2 consumer 实际节省 `18.625 us`，但 retained-state 提交使 FC1
  producer 增加 `187.205 us`，净回退 `168.580 us`；
- 1000 张 ImageNet 子集上，T8 Top-1 为 S7.2 `78.0%`、S9 `78.4%`、
  S9.2 `77.9%`。该子集不能替代 ImageNet-50K 精度。

因此，之前仅 block0 的正收益不能作为论文主结果。按照当前限制，S9/S9.2 应作为
统一 FC2 dynamic-bit 的负结果与算子优化起点。

## 2. 强制满足的简单调度约束

本实验配置为：

```text
linear scope             = FC2 only
BGEMM_S9_FC2_BLOCKS      = *
BGEMM_S9_TIMESTEPS       = *
tau_binary               = 512
tag rule                 = identical for every block and timestep
```

统一 tag 判定为：

$$
tag =
\begin{cases}
00, & n_{pos}+n_{neg}=0, \\
01, & 0<n_{pos}+n_{neg}<512 \land n_{pos}\ge n_{neg}, \\
10, & 0<n_{pos}+n_{neg}<512 \land n_{pos}<n_{neg}, \\
11, & n_{pos}+n_{neg}\ge512.
\end{cases}
$$

允许 tag 随当前输入 activation 动态变化，但以下内容不随 block 或 timestep 改变：

- 阈值；
- 判定算法；
- FC1 producer；
- FC2 consumer；
- state update 语义；
- CUDA Graph 执行结构。

没有使用“只开 block0”“只开 T7/T8”、逐层阈值、逐 timestep 阈值或 accuracy-driven
schedule search。

## 3. 三个版本

| 版本 | FC2 计算 | 状态语义 |
|---|---|---|
| S7.2 | 所有 FC2 使用 dense W4A2 | candidate spike 正常立即提交 |
| S9 | 统一动态 tag00/W4A1/W4A2 | 先提交 candidate，再严格 rollback minority |
| S9.2 | 统一动态 tag00/W4A1/W4A2 | candidate 不提交；下一 FC1 只提交 retained spike |

S9.2 与 immediate retained-only reference 已有逐元素等价性门禁；S9 的
FP16 rollback round-trip 会产生舍入差异，因此 S9 和 S9.2 不要求 bit-exact。

## 4. Benchmark 协议

- GPU：NVIDIA GeForce RTX 4090；
- quantized base checkpoint：
  `results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt`；
- SNN checkpoint：bias-allocation T1-refine DyHT/ST-BIF `checkpoint-best.pth`；
- fixed horizon：T1--T8，不使用 early exit；
- latency：同进程捕获 S7.2、S9、S9.2 三个 Device-Tail graph，每轮循环交错顺序；
- latency 正式结果：固定 seed 1701，50 warmup、240 rounds，独立运行两次；
- accuracy：同一 seed 的 ImageNet validation 1000 张子集；
- 网络路径保持 S7.2 的端到端 FP16/W4A2 contract；
- 没有 QANN fallback、同步 shortcut、exact/no-multiplier diagnostic 或 FP32
  middle path；
- graph replay invariants 三个版本全部通过。

表中两轮平均 saved 定义为：

$$
\mathrm{saved}=L_{S7.2}-L_{candidate}.
$$

负值表示 candidate 更慢。

## 5. T1--T8 端到端 latency

| Horizon | S7.2 (ms) | S9 (ms) | S9.2 (ms) | S9 saved | S9.2 saved | S9.2 vs S9 saved |
|---:|---:|---:|---:|---:|---:|---:|
| T1 | 0.457501 | 0.461549 | 0.473529 | -4.049 us | -16.029 us | -11.980 us |
| T2 | 1.036830 | 1.045712 | 1.077821 | -8.883 us | -40.992 us | -32.109 us |
| T3 | 1.616431 | 1.630654 | 1.679784 | -14.223 us | -63.352 us | -49.129 us |
| T4 | 2.195154 | 2.215439 | 2.281017 | -20.285 us | -85.864 us | -65.579 us |
| T5 | 2.773239 | 2.800196 | 2.882156 | -26.957 us | -108.916 us | -81.960 us |
| T6 | 3.353195 | 3.384320 | 3.485020 | -31.125 us | -131.825 us | -100.700 us |
| T7 | 3.931934 | 3.963347 | 4.083390 | -31.413 us | -151.456 us | -120.043 us |
| T8 | 4.510648 | 4.542841 | 4.679225 | **-32.193 us** | **-168.577 us** | **-136.384 us** |

1000 图 accuracy 运行也确认负优化符号不变：T8 中 S9 慢 `55.612 us`，S9.2
慢 `182.620 us`。具体绝对差值受进程间 GPU 频率影响，因此 latency 主结果采用两轮
正式实验平均；三个协议都一致地表明 S9/S9.2 没有加速。

## 6. 1000 图 Top-1 accuracy

| Horizon | S7.2 | S9 | S9.2 | S9 - S7.2 | S9.2 - S7.2 |
|---:|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 70.5% | +0.0 pp | +0.0 pp |
| T2 | 75.0% | 74.2% | 74.2% | -0.8 pp | -0.8 pp |
| T3 | 76.2% | 75.9% | 75.5% | -0.3 pp | -0.7 pp |
| T4 | 77.9% | 76.8% | 75.9% | -1.1 pp | -2.0 pp |
| T5 | 77.6% | 77.7% | 76.8% | +0.1 pp | -0.8 pp |
| T6 | 78.0% | 77.8% | 78.0% | -0.2 pp | +0.0 pp |
| T7 | 78.6% | 78.3% | 77.9% | -0.3 pp | -0.7 pp |
| T8 | 78.0% | 78.4% | 77.9% | +0.4 pp | -0.1 pp |

T8 prediction agreement 为：

- S9 vs S7.2：`95.2%`；
- S9.2 vs S7.2：`95.0%`；
- S9.2 vs S9：`96.3%`。

S9 的 `+0.4 pp` 不能解释为调度提高精度：1000 张的统计误差较大，而且 strict
rollback 含有 FP16 舍入伪影。论文 accuracy 必须最终用 ImageNet-50K 验证。

## 7. 统一调度下的 tag 分布

以下是 latency capture 输入上，S9.2 的 12 层合计 1872 个 `M16xK256` block：

| Timestep | tag00 | tag01 | tag10 | tag11 |
|---:|---:|---:|---:|---:|
| T1 | 11 (0.59%) | 1861 (99.41%) | 0 | 0 |
| T2 | 8 (0.43%) | 1684 (89.96%) | 180 (9.62%) | 0 |
| T3 | 24 (1.28%) | 899 (48.02%) | 949 (50.69%) | 0 |
| T4 | 19 (1.01%) | 1154 (61.65%) | 699 (37.34%) | 0 |
| T5 | 25 (1.34%) | 847 (45.25%) | 1000 (53.42%) | 0 |
| T6 | 37 (1.98%) | 1056 (56.41%) | 779 (41.61%) | 0 |
| T7 | 174 (9.29%) | 884 (47.22%) | 814 (43.48%) | 0 |
| T8 | 191 (10.20%) | 879 (46.96%) | 802 (42.84%) | 0 |

重要结论：统一调度主要走 W4A1，而不是 tag00。T1--T6 的 tag00 只有
`0.4%--2.0%`；T7/T8 虽达到约 `10%`，其中大部分仍集中在 block0，并且零散
`M16xK256` 不一定能使整个 `M32` CTA all-zero。因此不能用 tag00 单算子的
`3.67x` 推导全网络收益。

## 8. T8 kernel breakdown

以下使用相同 T8 fixed-horizon graph。T8 内共有：

- 84 次 steady FC1 producer：12 层乘 T2--T8；
- 12 次 T1 FC1 producer；
- 96 次 FC2 consumer：12 层乘 T1--T8。

| Kernel 组 | S7.2 | S9 | S9 - S7.2 | S9.2 | S9.2 - S7.2 |
|---|---:|---:|---:|---:|---:|
| steady FC1 producer | 877.392 us | 875.433 us | -1.959 us | 1046.614 us | **+169.222 us** |
| T1 FC1 producer | 84.014 us | 88.075 us | **+4.061 us** | 101.997 us | **+17.983 us** |
| FC2 consumer | 578.195 us | 611.936 us | **+33.741 us** | 559.570 us | **-18.625 us** |
| 三项合计变化 | -- | -- | **+35.843 us** | -- | **+168.580 us** |

三项合计与正式端到端结果非常接近：S9 回退 `32.193 us`，S9.2 回退
`168.577 us`。其他 attention、QKV、projection、FC2 后端算子只有 profiler
噪声级变化。

按单次调用归一化：

| 路径 | 每次调用变化 |
|---|---:|
| S9 strict FC2 | +0.351 us/FC2 |
| S9 T1 FC1 | +0.338 us/FC1 |
| S9.2 FC2 | -0.194 us/FC2 |
| S9.2 steady FC1 | +2.015 us/FC1 |
| S9.2 T1 FC1 | +1.499 us/FC1 |

## 9. S9 为什么负优化

S9 的 W4A1 减少一个 activation plane 及其 BMMA，但保留：

- 四个 W4 weight plane；
- 12 个 K256 pipeline；
- `cp.async` commit/wait 和 CTA sync；
- tag decode 和动态分支；
- FP16 bias/output epilogue；
- minority voltage/tracer rollback。

因此，减少的 BMMA 没有覆盖 rollback 与控制流。实测 96 个 FC2 的 aggregate
不是变快，而是从 `578.195 us` 增加到 `611.936 us`，回退 `33.741 us`。

## 10. S9.2 为什么回退更多

S9.2 已从 FC2 consumer 删除 rollback，所以 FC2 aggregate 确实减少
`18.625 us`。问题转移到了下一次 FC1 state load：

1. 读取上一 timestep 的 tag；
2. 根据 tag 读取 selected P 或 N word；
3. warp shuffle 广播 32-bit word；
4. 每个 lane 解码 retained bit；
5. 更新 FP16 voltage 和 INT8 tracer；
6. 同时继续执行本 timestep FC1、ST-BIF、tag count 和 atomic aggregation。

这些操作提高 FC1 的指令数、寄存器 live range 和状态访存。当前代价为：

$$
C_{state}=169.222+17.983=187.205\ \mu s,
$$

而 FC2 只节省：

$$
S_{consumer}=18.625\ \mu s.
$$

所以：

$$
\Delta L_{S9.2}=C_{state}-S_{consumer}
=168.580\ \mu s.
$$

这不是 tag builder 单独造成的小开销，而是 retained-only 语义在当前 CTA ownership
下需要跨 timestep 提交多数 spike。统一到 12 层后，该成本按层数和 timestep 线性累积。

## 11. 为什么 T7/T8 的 tag00 仍救不回来

tag00 kernel 从 dense FC2 的 `5.575 us` 降到约 `1.520 us`，但它只跳过
activation/W4 mainloop、BMMA 和 scale；CUDA Graph 仍发射 FC2 kernel，并执行 tag
load、CTA vote、bias load 和 FP16 output store。

更关键的是：T7/T8 只有约 `9%--10%` 的 `M16xK256` tag 为 00，其他约 `90%`
仍是 W4A1。S9.2 W4A1 单算子仅约 `1.06x`，全图实测平均只省
`0.194 us/FC2`，不足以抵消 `1.5--2.0 us/FC1` 的状态提交成本。

## 12. 满足简单调度约束的下一步优化

后续不修改 block scope、timestep scope 或逐层阈值，只允许改进统一 FC2 operator。

### 12.1 第一优先级：改变 FC1 producer 的 CTA ownership

当前一个 `M16xK256` tag 需要多个 N64 CTA 的 count contribution，最后一个 CTA 才能
决定 tag；此前 CTA 已经无法安全地按 retained-only 语义提交状态，S9.2 才把提交推迟
到下一 FC1。

目标是设计统一的 `M16xN256` 或等价 cooperative producer，使一个 CTA 对一个
调度 block 拥有完整 P/N count，并在同一 kernel 内完成：

```text
FC1 accumulation -> candidate ST-BIF -> tag -> retained-only state commit -> P/N pack
```

该 operator 对所有层、所有 timestep 完全相同，不引入调度特例。成功后可以删除下一
FC1 的 previous-tag/P/N decode，直接消除约 `187 us` 的主要回退。

### 12.2 第二优先级：真正的低资源 W4A1 consumer

当前动态 kernel 同时支持 tag00/01/10/11，资源配置仍接近 W4A2。应在算子内部实现：

- 单 activation plane shared-memory layout；
- 单 accumulator 资源路径；
- tag01/tag10 的 compile-time sign specialization；
- 不构造未选 activation fragment；
- 缩短 K256 pipeline 的 barrier/live range；
- 保持四个 W4 plane，因为 W4 权重的四个 bit plane 都参与计算，不能错误删除。

调度规则仍是统一 tag 算法；复杂性只存在于 FC2 operator 内部。

### 12.3 Break-even 目标

统一方案要获得正收益，必须满足：

$$
C_{tag}+C_{state}<S_{FC2}.
$$

当前为：

$$
187.205\ \mu s > 18.625\ \mu s.
$$

所以仅对 tag decode 做 10%--20% 小优化没有意义。需要：

1. 基本删除跨 timestep state commit；或
2. 把 96 个 FC2 的 aggregate 节省提高到超过 `187 us`，即平均至少
   `1.95 us/FC2`；或
3. 同时完成上述两项。

### 12.4 明确拒绝的方向

为保持论文贡献简单、可解释，不再采用：

- block0-only；
- T7/T8-only；
- 每层不同阈值；
- 每 timestep 不同阈值；
- 基于验证集搜索 block/timestep schedule；
- 为隐藏负收益而回退到 S7.2 的条件 shortcut。

## 13. 结果与复现文件

统一全 FC2 三版本 benchmark：

```text
bgemm_bench/scripts/benchmark_snn_s7_2_s9_s9_2_uniform_fc2.py
```

两轮正式 latency：

```text
bgemm_bench/results/snn_s7_2_s9_s9_2_uniform_all_fc2_gpu0_200img_20260810.json
bgemm_bench/results/snn_s7_2_s9_s9_2_uniform_all_fc2_gpu0_200img_r2_20260810.json
```

1000 图 accuracy：

```text
bgemm_bench/results/snn_s7_2_s9_s9_2_uniform_all_fc2_gpu0_1000img_20260810.json
```

T8 kernel profiles：

```text
bgemm_bench/results/profiles/s9_uniform_all_fc2_s7_2_t8_kernel_profile_20260810.json
bgemm_bench/results/profiles/s9_uniform_all_fc2_s9_t8_kernel_profile_20260810.json
bgemm_bench/results/profiles/s9_uniform_all_fc2_s9_2_t8_kernel_profile_20260810.json
```

复现命令：

```bash
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s7_2_s9_s9_2_uniform_fc2.py \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --samples 1000 --warmup 50 --rounds 240 \
  --output bgemm_bench/results/snn_uniform_all_fc2.json
```

相关 CUDA 单测：`6 passed`。
