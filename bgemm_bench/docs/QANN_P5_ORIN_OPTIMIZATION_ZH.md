# QANN P5：Jetson Orin Projection/FC2 大 tile 优化

## 1. 结论

P5 已在 Jetson Orin Nano 8GB（SM87、8 SM、25W）完成实现、正确性验证和固定
ImageNet 100 图评测。最终配置为：

- QKV/FC1：保留 P3 `M32xN64`、K128、mode 5；
- Projection：实现并测试 `M32xN64` K128/K256，但 Orin 实测均慢于现有
  `M8xN32`，所以最终 P5 默认保留 P1 Projection；
- FC2：从 P1 `M8xN32`、600 CTA 改为 P5 `M32xN64`、84 CTA；
- FC2 最终选择 K128 单 shared-buffer、register prefetch 的 mode 3。

稳定化 ABBA（P3-P5-P5-P3）结果：

| variant | fresh-process median 1 | median 2 | 平均 median | Top-1 | Top-5 |
|---|---:|---:|---:|---:|---:|
| P3 | 14.501782 ms | 14.448532 ms | 14.475157 ms | 81% | 96% |
| **P5** | **9.931869 ms** | **9.943389 ms** | **9.937629 ms** | **81%** | **96%** |

P5 相对 P3：

- 延迟减少 `4.537528 ms`，即 `31.347%`；
- speedup 为 **`1.456601x`**；
- 四个独立进程使用完全相同的 100 张图和 target；
- 四份 logits 与 P3 逐元素 bit-exact，最大差值为 0。

## 2. 实现

P3 原实现把输入 K 固定为 768。P5 将同一 K128 shared-staged mainloop 模板化为
`K=768/3072` 两种编译期特化，从而覆盖：

- Projection：`M=197, N=768, K=768`；
- FC2：`M=197, N=768, K=3072`。

每个 `M32xN64` CTA 使用 8 个 warp，输出 grid 为：

```text
ceil(200 / 32) * (768 / 64) = 7 * 12 = 84 CTA
```

原 P1 `M8xN32` grid 为：

```text
(200 / 8) * (768 / 32) = 25 * 24 = 600 CTA
```

P5 保留了 P3 的 FP16 scale/bias/residual 计算顺序和 producer A4 pack 边界，因而
不改变数值语义，也不增加模型或 graph workspace。

## 3. Projection 消融

Projection 大 tile 已实现，但没有盲目进入最终配置：

| Projection 路径 | K stage / buffer | median |
|---|---|---:|
| P1 `M8xN32`，同轮 A/B 基线平均 | - | **275.656 us** |
| P5 mode 2 | K128 / single | 286.240 us |
| P5 mode 3 | K128 / single + prefetch | 292.944 us |
| P5 mode 4 | K128 / single + fixed index | 289.088 us |
| P5 mode 5 | K128 / double | 284.656 us |
| P5 mode 6 | K256 / single | **282.928 us** |
| P5 mode 7 | K256 / double | 287.184 us |

最佳大 tile mode 6 仍比 P1 慢约 `2.64%`。Projection 的 K 只有 768，P1 已有充足的
CTA 并行度；大 tile 减少重复读取的收益没有覆盖 staging、barrier 和较低 occupancy。
因此 P5 默认设置 `P5_PROJ_MODE=0`，保留这些候选供后续架构实验，但不把负优化包装成
正式结果。

## 4. FC2 mode 选择与资源平衡

独立 FC2 pipeline 代表点：

| FC2 路径 | median | 相对 P1 |
|---|---:|---:|
| P1 `M8xN32` | 556.320 us | 1.000x |
| P5 mode 2 | 282.464 us | 0.508x |
| P5 mode 3 | 278.944 us | 0.501x |
| P5 mode 4 | 281.072 us | 0.505x |
| P5 mode 5 | 277.104 us | 0.498x |

单次 eager FC2 中 mode 3/5 很接近，但连续 CUDA Graph 的受控结果稳定选择 mode 3：

| P5 graph | stabilized median |
|---|---:|
| FC2 mode 3 | **9.875072 ms** |
| FC2 mode 5 | 10.608176 ms |

SASS resource usage 给出了主要硬件原因：

| FC2 mode | registers/thread | dynamic shared/CTA | register 上限 CTA/SM |
|---|---:|---:|---:|
| **3** | **63** | **14,336 B** | **4** |
| 5 | 90 | 20,480 B | 2 |

FC2 的 K=3072 让完全展开的 double-buffer 特化增加到 90 个寄存器，Orin 上理论
resident CTA 数减半。mode 3 虽然多一个 shared-buffer 交接同步，却用更低的寄存器和
shared memory 换回更多 resident CTA，持续 graph 下更快。

当前普通用户没有 CUPTI counter 权限，`torch.profiler` 报
`CUPTI_ERROR_INSUFFICIENT_PRIVILEGES`，所以没有把 Tensor-pipe、L2 或 warp-stall 百分比
写成精确归因；mode 选择依据是相同二进制、相同 graph 和 ABBA 实测，而不是估算值。

## 5. P5 与 S11.1

| 模型 | latency | 相对 P5 | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| **P5 QANN** | **9.937629 ms** | 1.000x | **81%** | **96%** |
| S11.1 T1 | 6.291828 ms | 0.633x（SNN 快 1.579x） | 76% | 89% |
| S11.1 T2 | 12.433210 ms | 1.251x | 78% | 94% |
| S11.1 T3 | 18.821064 ms | 1.894x | 78% | **96%** |
| S11.1 T4 | 25.200302 ms | 2.536x | **81%** | 94% |

P5 把此前 S11.1 T1 相对 P3 的 `2.289x` 优势缩小为 `1.579x`。S11.1 T2 现在已经
比 P5 慢 `25.11%`；达到相同 81% Top-1 的 T4 延迟为 P5 的 `2.536x`。

## 6. 正确性与容量

- P5 mode 2–7 均通过完整 12-block 对 P3 的逐 block bit-exact 测试；
- 稳定化 ABBA 四个 fresh process 的 logits 全部 bit-exact；
- 固定 `seed=1701` 的 100 图 Top-1/Top-5 为 `81/96`；
- 每个进程只驻留一个模型；
- graph capture 后 `MemAvailable` 为 `4651.8–4664.4 MiB`；
- CUDA reserved memory 为 `356 MiB`，未增加模型容量。

## 7. 结果与复现

最终汇总：

```text
bgemm_bench/results/orin_imagenet_p5_qann_vs_p3_s11_1_snn_capacity_safe_n100.json
SHA256 fe4a01c17d8eae6829ee8d6e163980d7d88be57660e25e15deb0e78d02f3f7a5
```

正确性测试：

```bash
TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions \
.venv/bin/python -m pytest -q \
  bgemm_bench/tests/test_qann_w4a4_pipeline.py::test_full_p5_orin_modes_are_bit_exact_to_p3_at_every_block
```

容量安全 P5：

```bash
TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions \
.venv/bin/python bgemm_bench/scripts/benchmark_qann_p3_orin_serial.py \
  --stage p5 --p5-proj-mode 0 --p5-fc2-mode 3 \
  --checkpoint bgemm_bench/results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt \
  --data data/imagenet/val --samples 100 --seed 1701 \
  --warmup 5 --stabilize-ms 1500 --rounds 200 \
  --output bgemm_bench/results/p5.json \
  --logits-output bgemm_bench/results/p5_logits.pt
```

核心代码：

- `torch_extension/qann_w4a4_kernel.cu`：K=768/3072 P3/P5 mainloop 和路由；
- `scripts/benchmark_qann_p1.py`：P5 stage 和 mode 配置；
- `scripts/benchmark_qann_p3_orin_serial.py`：P3/P5 单模型容量安全入口；
- `scripts/merge_qann_p5_orin.py`：ABBA、bit-exact 和 S11.1 汇总。
