# S7.2、S9 与 S9.2 对比

> 历史范围说明：本文比较的是 block0 scope。当前论文协议已禁止 block/timestep
> 特殊调度；统一全 12 个 FC2 的正式对比见
> `SNN_S9_UNIFORM_ALL_FC2_COMPARISON_ZH.md`。

## 1. 结论

在同一进程、同一 RTX 4090、同一 checkpoint、同一批 200 张 ImageNet
图片以及交错计时协议下：

- **S7.2** 是不做 inner-timestep dynamic-bit 调度的 W4A2 基线；
- **S9** 在 block 0 的全部 T1--T8 上调度，采用“先发放候选 spike，再回滚
  minority bits”的实现；
- **S9.2** 使用相同调度点，但候选 spike 不修改状态，FC2 只消费 retained bits，
  下一 timestep 的 FC1 再提交 retained bits，因此完全删除 rollback；
- T8 相对 S7.2，两轮平均 S9 节省 **15.482 us**，S9.2 节省
  **7.477 us**；S9.2 当前比 S9 慢 **8.005 us**；
- S9.2 的结果与正确的 immediate retained-only reference **逐元素完全一致**，
  而 S9 的 FP16 rollback 会引入额外舍入，所以 S9 与 S9.2 不是数值等价实现。

因此，**S9 的端到端数字更快，但它不是应继续保留的语义参考；S9.2 的状态语义
正确，但 retained-state commit 仍需继续优化。**

## 2. 三个版本到底有什么不同

| 版本 | FC2 activation | 神经元状态更新 | 动态调度范围 | 主要目的 |
|---|---|---|---|---|
| S7.2 | 始终 W4A2 | 正常发放并立即更新 | 无 | 无损稠密 baseline |
| S9 | tag00/W4A1/W4A2 | 先更新全部候选，再回滚被抑制的 minority bits | block0，T1--T8 | 原始动态 bit 实现 |
| S9.2 | tag00/W4A1/W4A2 | 候选不更新；下一 FC1 只提交 retained bits | block0，T1--T8 | 删除 rollback，保持 retained-only 语义 |

S9 对被抑制 spike 的 FP16 状态操作是：

$$
V_{S9}=\operatorname{FP16}\left(
  \operatorname{FP16}(V_{acc}-c)+c
\right).
$$

S9.2 从根源上不发放该 spike，因此是：

$$
V_{S9.2}=V_{acc}.
$$

数学实数域中二者看似相等，但 FP16 中前者存在两次舍入，所以未来 timestep
可能产生不同 spike。这就是 S9 与 S9.2 精度曲线不完全相同的原因。

## 3. 公平 benchmark 协议

- GPU：NVIDIA GeForce RTX 4090；
- checkpoint：bias-allocation T1-refine checkpoint；
- 样本：ImageNet validation 固定 seed 1701 的 200 张图片；
- dtype：端到端 FP16 网络路径；
- 执行：`DeviceTailEarlyExitCUDAGraph`，固定 horizon T1--T8；
- 计时：同一进程捕获三个 graph，每轮按循环顺序交错执行三个版本；
- 每个 horizon：20/50 次 warmup，240 次计时，独立运行两次；
- 输入转换和 host staging 不计时，captured ingress D2D 计时；
- 表中的 latency 是两轮 median 的算术平均，saved 定义为：

$$
\mathrm{saved}=L_{S7.2}-L_{candidate}.
$$

正值代表 candidate 更快，负值代表 candidate 更慢。

## 4. T1--T8 端到端 latency

| Horizon | S7.2 (ms) | S9 (ms) | S9.2 (ms) | S9 vs S7.2 saved | S9.2 vs S7.2 saved | S9.2 vs S9 saved |
|---:|---:|---:|---:|---:|---:|---:|
| T1 | 0.466658 | 0.464337 | 0.470001 | +2.321 us | -3.342 us | -5.664 us |
| T2 | 1.034828 | 1.032802 | 1.036415 | +2.025 us | -1.588 us | -3.613 us |
| T3 | 1.612086 | 1.610198 | 1.614467 | +1.888 us | -2.382 us | -4.269 us |
| T4 | 2.190444 | 2.187943 | 2.192812 | +2.501 us | -2.368 us | -4.870 us |
| T5 | 2.769082 | 2.765759 | 2.770727 | +3.323 us | -1.645 us | -4.968 us |
| T6 | 3.349510 | 3.344134 | 3.350839 | +5.376 us | -1.330 us | -6.705 us |
| T7 | 3.927589 | 3.916870 | 3.924404 | +10.719 us | +3.185 us | -7.534 us |
| T8 | 4.505925 | 4.490443 | 4.498448 | **+15.482 us** | **+7.477 us** | **-8.005 us** |

T8 的相对收益为：

$$
\mathrm{S9\ reduction}=\frac{15.482}{4505.925}=0.344\%,
$$

$$
\mathrm{S9.2\ reduction}=\frac{7.477}{4505.925}=0.166\%.
$$

T1 的绝对 latency 在两次进程间有明显 GPU 频率漂移，因此不应比较两次运行的
绝对值；三版本在每次运行内部交错执行，表中的相对差值仍可使用。S9.2 在 T1--T6
尚未摊薄额外状态提交成本，T7--T8 才产生小幅净收益。

## 5. 200 张图片的 accuracy

| Horizon | S7.2 | S9 | S9.2 | S9 - S7.2 | S9.2 - S7.2 |
|---:|---:|---:|---:|---:|---:|
| T1 | 73.5% | 73.5% | 73.5% | +0.0 pp | +0.0 pp |
| T2 | 79.0% | 79.0% | 79.0% | +0.0 pp | +0.0 pp |
| T3 | 78.5% | 79.0% | 78.5% | +0.5 pp | +0.0 pp |
| T4 | 79.5% | 80.5% | 79.5% | +1.0 pp | +0.0 pp |
| T5 | 78.5% | 79.5% | 80.5% | +1.0 pp | +2.0 pp |
| T6 | 79.5% | 79.5% | 80.0% | +0.0 pp | +0.5 pp |
| T7 | 78.5% | 79.5% | 79.0% | +1.0 pp | +0.5 pp |
| T8 | 79.0% | 80.0% | 78.5% | +1.0 pp | -0.5 pp |

这个集合只有 200 张，单张图片对应 0.5 pp，因此不能把表中的正负变化当成完整
ImageNet 精度结论。T8 prediction agreement 为：S9/S7.2 `96.5%`、
S9.2/S7.2 `95.5%`、S9.2/S9 `96.5%`。这能证明动态调度确实改变了部分输出，
但完整精度仍需 50,000 张验证集。

## 6. 为什么删除 rollback 后反而没有立即更快

S9 回滚的是 **minority bits**；在激进 tag 下，它通常只需修改较少的被抑制状态。
S9.2 为了让候选 spike 从根源上不影响状态，必须在下一次 FC1 state-load 时提交
**retained majority bits**。因此，虽然 S9.2 删除了 rollback 这个名字所代表的路径，
它当前实际写回的 bit 数量可能更多。

此外，S9.2 还增加了：

1. 前一 timestep tag/fragment 的 ping-pong 读取；
2. FC1 state-load 中 retained-bit decode 与 voltage/tracer 更新；
3. 为消除跨 CTA 读写竞争而保留的双 tag buffer。

这三部分使 S9.2 相比 S9 固定增加约 `3.6--8.0 us`。另一方面，FC2 consumer
的局部优化已经有效：

| FC2 路径 | kernel latency | 相对 dense W4A2 |
|---|---:|---:|
| dense W4A2 | 5.574656 us | 1.000x |
| W4A1 平均 | 5.257216 us | 1.060x |
| tag00 全跳过 | 1.519616 us | 3.669x |

所以当前瓶颈不是 tag00 skip，而是 W4A1 收益很小以及 retained-state commit
抵消了 consumer 节省。

## 7. 正确性判断

- S7.2 是无动态调度的基线，不应与 S9/S9.2 要求逐元素相等；
- S9 是历史实现，其 FP16 rollback round-trip 会改变未来状态，不能作为 S9.2
  的逐元素参考；
- S9.2 与“立即只提交 retained bits”的 reference 在 T1--T8 上均满足：
  `max_abs_error=0`、`mean_abs_error=0`、prediction agreement `100%`；
- 三个 graph 的 replay invariant 全部通过：state tensor identity 不变、native
  cache sealed、无 pending cache。

因此 S9.2 已经满足“不是丢弃已经发放的 spike，而是在发放根源上阻止 minority
spike 更新状态”的要求。

## 8. 结果文件与复现

三版本同进程 benchmark 脚本：

```text
bgemm_bench/scripts/benchmark_snn_s7_2_s9_s9_2.py
```

两轮原始结果：

```text
bgemm_bench/results/snn_s7_2_s9_s9_2_triplet_gpu0_200img_20260810.json
bgemm_bench/results/snn_s7_2_s9_s9_2_triplet_gpu0_200img_r2_20260810.json
```

S9.2 与 immediate retained-only reference 的等价性结果：

```text
bgemm_bench/results/snn_s9_retained_ref_s9_2_equivalence_gpu0_200img_20260810.json
```

S9.2 FC2 micro-profile：

```text
bgemm_bench/results/profiles/s9_2_fc2_lazy_retained_breakdown_gpu0_20260810.json
```

复现命令：

```bash
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s7_2_s9_s9_2.py \
  --snn-checkpoint \
  /home/kang_you/AsyncT/outputs/accuracy_first/\
biasallocation_noschedule_t1_refine_i4000_blr2e-5/\
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_\
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/\
checkpoint-best.pth \
  --samples 200 --warmup 50 --rounds 240 \
  --output bgemm_bench/results/snn_s7_2_s9_s9_2_triplet_gpu0.json
```

## 9. 下一步优化优先级

1. 把 retained-bit commit 与 FC1 已有 voltage/tracer load-update 完全向量化融合，
   避免逐 set-bit 循环；
2. 让 producer 直接输出 retained state delta 的 warp-friendly 编码，减少下一 FC1
   的 tag/fragment decode；
3. 为 tag01、tag10 分裂真正独立的单 plane kernel，使 W4A1 不读取、不构造另一
   activation plane，也不读取无关 weight plane；
4. 在上述三项完成后再做 50,000 张 ImageNet 验证，决定激进调度点是否可接受。
