# SNN S4.1：每个 timestep 检查的 CUDA Graph 早退

> 后续 S4.2 已用 Device Graph Tail Launch 将每步 host sync 移到 GPU，
> T8 控制开销从 326.963 us 降到 54.983 us。实现和新 benchmark 见
> [SNN_S4_2_DEVICE_TAIL_EARLY_EXIT_ZH.md](SNN_S4_2_DEVICE_TAIL_EARLY_EXIT_ZH.md)。

## 1. 结论

S4.1 已实现真正的中间 timestep 早退，不再依赖固定 T8 graph 完成后读取
历史 logits。

在 RTX 4090、batch=1 上：

| 模式 | 延迟 | 相对固定 S4 |
|---|---:|---:|
| S4 固定 T8 graph | 5.270167 ms median | 基线 |
| S4.1 每步检查、强制跑满 T8 | 5.601829 ms median | **+331.662 us / +6.29%** |
| S4.1 实际早退，500 张留出集 | 3.529137 ms mean | **-1.752386 ms / -33.18%** |

强制跑满 T8 的结果是纯机制开销；实际早退结果包含样本退出分布。二者必须
分开解释。

## 2. 实现方式

实现位于
[cuda_graph_inference.py](../cuda_graph_inference.py) 的
`StepwiseEarlyExitCUDAGraph`：

```text
graph 0:
  ingress D2D -> reset -> timestep 1 -> cumulative logits
  -> top1/top2 margin -> host sync/check

graph 1:
  延续固定地址 state -> timestep 2 -> cumulative logits
  -> top1/top2 margin -> host sync/check

...

graph 7:
  延续固定地址 state -> timestep 8 -> cumulative logits
  -> top1/top2 margin -> host sync/check
```

关键合同：

- graph 0 是唯一执行 ingress copy 和 recurrent reset 的 graph；
- graph 1--7 不 reset，直接读取上一 graph 留下的 voltage、tracer、
  cumulative state 和 attention state；
- 八张 graph 共享固定地址 state 与 cumulative-logit buffers；
- 每一步使用 cumulative logits 的 `top1 - top2` margin；
- margin 复制到 pinned host buffer，并在每一步同步决定是否停止；
- batch>1 时采用 batch-wide 策略：所有样本均达到阈值才退出。本次 benchmark
  为 batch=1。

提前退出后，下一请求直接从 graph 0 开始。graph 0 的 T1 初始化/reset
会覆盖上一请求遗留的中间 state，不需要继续执行上一请求剩余 graph。

## 3. 正确性

固定 S4 与 S4.1 在同一输入上的 T1--T8 cumulative logits：

- 每个 timestep 均 bitwise exact；
- maximum absolute error 为 0；
- top1 prediction 一致；
- T1 提前退出后立刻运行另一输入到 T8，结果与独立 reset eager oracle 一致；
- CUDA Graph replay 后 Python runtime counters 和 state tensor identity 不变。

因此 S4.1 只改变 serving schedule 和 readout，不改变 S4 kernel 数学。

## 4. 不早退时的代价

同进程、同 GPU、100 对交错 wall-clock 测试：

| 模式 | mean | median | P10 | P90 |
|---|---:|---:|---:|---:|
| S4 固定 T8 | 5.270789 ms | **5.270167 ms** | 5.265000 ms | 5.275962 ms |
| S4.1 强制 T8 | 5.602178 ms | **5.601829 ms** | 5.582986 ms | 5.620537 ms |

S4.1 中位数增加 331.662 us，即 6.29%。此前用空 graph 微基准得到的
1.6%--2.6% 低估了真实开销，因为真实路径还包括：

- 七个额外 CUDA Graph submission boundary；
- 七个额外 host/device decision synchronization；
- 每一步 top-2 reduction 和 margin kernel；
- graph 之间不能保持单张 graph 内的连续调度。

每一步的 wall-clock 中位数：

| timestep | S4.1 step latency |
|---|---:|
| T1 | 0.584955 ms |
| T2 | 0.734076 ms |
| T3 | 0.710340 ms |
| T4 | 0.711112 ms |
| T5 | 0.709764 ms |
| T6 | 0.710856 ms |
| T7 | 0.709294 ms |
| T8 | 0.710346 ms |

T2 比 steady step 略慢，因为它仍处在两步 realization/bias window 中。

## 5. 每步早退策略

confidence 定义为：

```text
margin_t = cumulative_logits_t[top1] - cumulative_logits_t[top2]
```

使用 seed=1701 的 1000 张 ImageNet 固定样本，随机分为：

- 500 张 calibration；
- 500 张未参与阈值选择的 validation。

阈值搜索约束：

- calibration Top-1 相对 T8 最多下降 0.2 pp；
- 早退 prediction 与 T8 prediction 至少 99% 一致；
- 在满足约束的候选中最小化平均退出 timestep。

得到全 timestep 共用阈值：

```text
margin threshold = 3.3419075
```

### Calibration

| 指标 | T8 | S4.1 early exit |
|---|---:|---:|
| Top-1 | 80.4% | 80.2% |
| 与 T8 prediction 一致率 | 100% | 99.6% |
| 平均退出 timestep | 8.000 | 5.088 |

### Validation

| 指标 | T8 | S4.1 early exit |
|---|---:|---:|
| Top-1 | 76.8% | 76.6% |
| 与 T8 prediction 一致率 | 100% | 99.8% |
| 平均退出 timestep | 8.000 | 5.086 |

阈值在未参与选择的 500 张 validation 上仍保持 -0.2 pp，说明该结果不是
简单地在 calibration split 上过拟合。

1000 张合并后的离线结果为：

- S4 T8：78.6%；
- S4.1 early exit：78.4%；
- prediction agreement：99.7%；
- 平均退出 timestep：5.087。

这仍是 1000 张样本结论，正式部署阈值必须在独立 calibration set 上确定，
再使用完整 50K ImageNet 验证。

## 6. 实际动态 replay

500 张 validation 使用真实 `replay_until()`，不是根据保存的 logits 推算：

| exit timestep | 样本数 | 比例 |
|---|---:|---:|
| T1 | 1 | 0.2% |
| T2 | 101 | 20.2% |
| T3 | 113 | 22.6% |
| T4 | 50 | 10.0% |
| T5 | 18 | 3.6% |
| T6 | 11 | 2.2% |
| T7 | 3 | 0.6% |
| T8 | 203 | 40.6% |

60% 的样本在 T8 前退出。与同样 500 张 resident input、交错执行的固定 S4
相比：

| 指标 | 固定 S4 | S4.1 early exit |
|---|---:|---:|
| mean | 5.281523 ms | **3.529137 ms** |
| median | 5.272220 ms | **2.758910 ms** |
| P90 | 5.277969 ms | 5.611635 ms |
| mean speedup | 1.0x | **1.4965x** |

平均延迟降低 33.18%，但 P90 略慢于固定 S4，因为 40.6% 的难样本跑满
T8，并承担 6.29% 的检查开销。这是 early-exit 系统典型的
“平均延迟下降、最坏与尾延迟上升”。

## 7. 当前限制

- 阈值绑定当前 checkpoint、S4 数值路径和 ImageNet calibration；
- raw-logit margin 不是跨模型通用置信度，换 checkpoint 必须重校准；
- 每步 host sync 会限制多请求并发和 server throughput；
- batch>1 当前只能整批退出，不能为 batch 内单独样本缩短 dense kernel；
- 当前 PyTorch 路径没有使用 CUDA conditional graph node，所以仍有
  331.7 us 的最坏控制开销。

下一步若优化 S4.1，应优先把 top-2 reduction、threshold comparison 和
conditional launch 留在 GPU，消除七次 host sync；这不会改变本次早退策略
或 S4 kernel。

## 8. 固定 T1--T8 的逐点检查开销

为了不混入 early-exit 样本分布，又做了一组 fixed-horizon benchmark。对
每一个 T：

- S4 单独 capture 一张恰好展开到 T 的 fixed graph；
- S4.1 从 T1 开始逐步 replay、每一步同步检查，强制执行到同一个 T；
- 同进程、同 RTX 4090、100 对交错 wall-clock；
- external ingress staging 不计时，graph 内 ingress D2D 计时；
- 两条路径在每个 T 的 cumulative logits 均 bitwise exact。

| horizon | S4 fixed | S4.1 checked | 累计增加 | 本 timestep 新增检查成本 | 退化 |
|---|---:|---:|---:|---:|---:|
| T1 | 0.594731 ms | 0.622828 ms | 28.097 us | 28.097 us | 4.72% |
| T2 | 1.252676 ms | 1.325188 ms | 72.512 us | 44.416 us | 5.79% |
| T3 | 1.924616 ms | 2.039462 ms | 114.845 us | 42.333 us | 5.97% |
| T4 | 2.594699 ms | 2.752338 ms | 157.639 us | 42.793 us | 6.08% |
| T5 | 3.265693 ms | 3.464963 ms | 199.270 us | 41.631 us | 6.10% |
| T6 | 3.935621 ms | 4.175877 ms | 240.256 us | 40.986 us | 6.10% |
| T7 | 4.606731 ms | 4.891378 ms | 284.647 us | 44.391 us | 6.18% |
| T8 | 5.276564 ms | 5.601551 ms | 324.987 us | 40.340 us | 6.16% |

这里“本 timestep 新增检查成本”是当前 horizon 的累计差值减去上一个
horizon 的累计差值。

- T1 即使没有中间 graph boundary，也比 fixed T1 多 28.097 us，因为 fixed
  路径只做最终 argmax，而 S4.1 做 top-2、margin、D2H 和 host decision sync。
- T2--T8 每新增一个检查点平均增加 **42.413 us**。
- 相对退化从 T2 起稳定在约 5.8%--6.2%，说明控制开销基本按 timestep
  线性累积，而不是某个后期 SNN kernel 突然变慢。

固定 horizon artifact：
[snn_s4_s4_1_fixed_horizons_gpu0_20260806.json](../results/snn_s4_s4_1_fixed_horizons_gpu0_20260806.json)。

## 9. 复现

```bash
CUDA_VISIBLE_DEVICES=0 \
python scripts/benchmark_snn_s4_early_exit.py \
  --device cuda:0 \
  --eval-samples 1000 \
  --warmup 20 \
  --pairs 100 \
  --step-timing-rounds 100 \
  --threshold-grid 401 \
  --max-top1-drop-pp 0.2 \
  --min-final-agreement 0.99 \
  --output results/snn_s4_s4_1_early_exit_gpu0_20260806.json
```

Artifacts：

- [完整 benchmark JSON](../results/snn_s4_s4_1_early_exit_gpu0_20260806.json)
- [benchmark 脚本](../scripts/benchmark_snn_s4_early_exit.py)
- [固定 T1--T8 benchmark 脚本](../scripts/benchmark_snn_s4_1_fixed_horizons.py)
- [固定 T1--T8 benchmark JSON](../results/snn_s4_s4_1_fixed_horizons_gpu0_20260806.json)
- [CUDA Graph 实现](../cuda_graph_inference.py)
- [正确性测试](../tests/test_cuda_graph_inference.py)
