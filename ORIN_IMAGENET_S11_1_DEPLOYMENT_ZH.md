# Orin ImageNet P3 QANN / S11.1 SNN 部署与结果

部署日期：2026-08-17（Asia/Shanghai）。

## 结论

项目已在 Jetson Orin Nano Super（25W、SM87）完成 P3 W4A4 QANN 与 S11.1 SNN 部署。完整 ImageNet 2012 validation
已放在：

```text
/home/icrg/spikesprint_orin_20260815/data/imagenet/val
```

数据集合同为 50,000 张、1000 类、每类 50 张。原始 tar 同时通过：

```text
bytes   6744924160
MD5     29b22e2961454d5413ddabcf34fc5622
SHA256  c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0
```

正式 S11/S11.1 结果使用完整 validation 目录、`seed=1701` 的标准分层 100 图，选中
索引 SHA256 为：

```text
5509e70f76e0079cf3725758bad3c44ef44482bd6c50fac05c9abddfeab51bc2
```

## S11.1 结果

参数：batch=1、T1-T8、capture warmup=5、timing warmup=5、每个 horizon 100 rounds、
关闭 early exit。由于 Orin 只有约 7.4 GiB 统一内存，采用四个独立进程的容量安全
`A-B-B-A` 顺序（A=S11，B=S11.1），每个进程只驻留一个模型；表中延迟是每个变体两次
100-round median 的平均。

| T | S11 median (ms) | S11.1 median (ms) | 节省 (us) | 降低 |
|---:|---:|---:|---:|---:|
| 1 | 6.421864 | 6.291828 | 130.037 | 2.025% |
| 2 | 12.776287 | 12.433210 | 343.077 | 2.685% |
| 3 | 19.268306 | 18.821064 | 447.241 | 2.321% |
| 4 | 25.728818 | 25.200302 | 528.517 | 2.054% |
| 5 | 32.173226 | 31.550521 | 622.705 | 1.935% |
| 6 | 38.637089 | 37.931500 | 705.588 | 1.826% |
| 7 | 45.073054 | 44.284630 | 788.424 | 1.749% |
| 8 | 51.513770 | 50.626142 | 887.628 | 1.723% |

S11 与 S11.1 的 Top-1 correct 曲线完全相同：

```text
T1-T8: 76, 78, 78, 81, 79, 80, 80, 80
```

这与项目 S11.1 文档记录的固定 100 图曲线一致。两侧共比较
`100 x 8 x 1000 = 800,000` 个 logits：

```text
maximum absolute logit error = 0
mean absolute logit error    = 0
prediction agreement         = 100%
all logits bit-exact         = true
```

最终汇总文件：

```text
bgemm_bench/results/orin_imagenet_full_s11_vs_s11_1_capacity_safe_abba_n100.json
SHA256 0ed68acc49b240a1d310b61a9a5d67074d0b6ff795f3c638e8f6e4c6eb987805
```

该协议刻意不是原 RTX 4090 的双模型同进程交替计时；它通过独立进程避免 Orin 统一内存
耗尽，并通过 A-B-B-A 平均降低进程顺序偏差。因此结果适合本机容量安全对比，但不应与
RTX 4090 数值横向比较。当前为 25W 模式；由于没有 root 权限，`jetson_clocks` 未锁频。

## P3 QANN 与 S11.1 SNN 对比

P3 使用和上述 S11.1 完全相同的 `seed=1701` 分层 100 图，样本索引 SHA256 同为：

```text
5509e70f76e0079cf3725758bad3c44ef44482bd6c50fac05c9abddfeab51bc2
```

P3 与 SNN 均为 batch=1，输入在计时前已驻留 GPU。P3 请求图包含 D2D ingress copy、完整
W4A4 QANN、设备端 argmax；SNN 请求包含 D2D ingress、state reset、累计到指定 timestep 的
S11.1、margin/exit decision，并包含 device-tail 所需的 exit-status 回读。两者都报告同步完成的
端到端请求响应时间，不包含 ImageNet 解码和 CPU→GPU 数据准备。

P3 使用两个独立单模型进程，各测 100 轮；两次 median 为 `14.408296 ms` 和
`14.392968 ms`，表中取两者平均 `14.400632 ms`。S11.1 延迟沿用前述两个独立进程的
order-balanced median。结果如下：

| 方法 | median (ms) | 延迟 / P3 | Top-1 | Top-5 | Top-1 相对 P3 |
|---|---:|---:|---:|---:|---:|
| P3 W4A4 QANN | 14.400632 | 1.000x | 81% | 96% | 0 pp |
| S11.1 T1 | **6.291828** | **0.437x** | 76% | 89% | -5 pp |
| S11.1 T2 | **12.433210** | **0.863x** | 78% | 94% | -3 pp |
| S11.1 T3 | 18.821064 | 1.307x | 78% | 96% | -3 pp |
| S11.1 T4 | 25.200302 | 1.750x | **81%** | 94% | 0 pp |
| S11.1 T5 | 31.550521 | 2.191x | 79% | 95% | -2 pp |
| S11.1 T6 | 37.931500 | 2.634x | 80% | 94% | -1 pp |
| S11.1 T7 | 44.284630 | 3.075x | 80% | 94% | -1 pp |
| S11.1 T8 | 50.626142 | 3.516x | 80% | 94% | -1 pp |

当前 100 图样本下的主要结论：

- S11.1 T1 相对 P3 减少 `56.31%` 响应时间，即 `2.289x` speedup，代价是 Top-1 降低 5 pp；
- S11.1 T2 相对 P3 减少 `13.66%` 响应时间，即 `1.158x` speedup，Top-1 降低 3 pp；
- S11.1 T4 首次达到 P3 相同的 81% Top-1，但延迟为 P3 的 `1.750x`，且 Top-5 低 2 pp；
- 在这组样本上，T3-T8 均未同时超过 P3 的精度与延迟，因此当前 Pareto 点是 SNN T1、
  SNN T2 和 P3。100 图结果用于优先完成 Orin benchmark，不能替代 50K 精度评测。

两次 P3 进程的 `100 x 1000` logits 完全 bit-exact；每次 P3 eager 与 CUDA Graph logits
也 bit-exact。P3 mode 2/3/4/5 对 P2 的逐 block 验证及 W4A4 基础测试在 Orin 上为
`11 passed`。P3 的正式 native inventory 为 48 个 W4A4 linear、35 个 pipeline producer、
47 个 prepacked consumer、12 层 native INT4 attention 和 12 层 attention output pack；
`P3_MODE=5`。

统一机器可读结果：

```text
bgemm_bench/results/orin_imagenet_p3_qann_vs_s11_1_snn_capacity_safe_n100.json
SHA256 34bde0f0ed5269574bd2c68ef946d39768fb4f19fb8b1070803d38175d7cb902
```

## 容量审计

四次 SNN 正式进程的 CUDA reserved 峰值均为 642 MiB；capture 后及完整评测期间，最低
`MemAvailable` 为 4392 MiB。安全阈值设为 2600 MiB，任一阶段低于阈值都会在下一步前
主动退出。S11 和 S11.1 从未同时常驻。

两次 P3 正式进程的 CUDA reserved 峰值均为 530 MiB，最低记录 `MemAvailable` 为
4599 MiB。P3 与 SNN 从未同时驻留；首次 SM87 编译也使用 `MAX_JOBS=1`。

S11.1 正式运行快照确认 P0/P1/P2 均启用：

```text
BGEMM_S11_1_FC2_PLANE_SEED=1
BGEMM_S11_1_FC1_INIT_VECTOR_STORE=1
BGEMM_S11_1_FC1_LATE_VOLTAGE=1
```

S11 对照进程中三项均为 0。

## 环境和 checkpoint

```text
JetPack       6.2.1
CUDA          12.6
Python        3.10.12
PyTorch       2.5.0a0+872d972e41.nv24.08
torchvision   0.20.0a0+afc54f7 (CUDA ops enabled)
GPU           Orin, compute capability 8.7
```

```text
QANN SHA256
792e45dfb6d065cac46f1de65299167ee6a81918c420caa6352905ce5cada164

SNN refined bias-allocation SHA256
48f2882e4f347e7b622322175a1434eedd1cc626ae8d588a0aa27ff46477e8d8

W4 block/per-channel compact checkpoint SHA256
b63ef04841d9ca5af26b25db8b77e71bf51a37eb809eb64258eb5d412b7c1105
```

项目压缩包 checksum 通过，`pip check` 无损坏依赖；相关转换测试结果为 `13 passed`。

## 复现入口

数据部署（已有目标目录时会拒绝覆盖）：

```bash
cd /home/icrg/spikesprint_orin_20260815
./bgemm_bench/scripts/deploy_imagenet_val.sh \
  /home/icrg/ILSVRC2012_img_val.tar \
  "$PWD/data/imagenet/val" \
  "$PWD/data/imagenet/meta/imagenet_2012_validation_synset_labels.txt"
```

单变体容量安全评测入口：

```text
bgemm_bench/scripts/benchmark_snn_s11_1_orin_serial.py
```

单顺序合并和 A-B-B-A 汇总入口：

```text
bgemm_bench/scripts/merge_snn_s11_1_orin_serial.py
bgemm_bench/scripts/summarize_snn_s11_1_orin_serial_abba.py
```

P3 单模型容量安全评测和 P3/S11.1 汇总入口：

```text
bgemm_bench/scripts/benchmark_qann_p3_orin_serial.py
bgemm_bench/scripts/merge_qann_p3_snn_s11_1_orin.py
```

## P5 Orin 专用 QANN 更新（2026-08-17）

P5 为 FC2 新增 `M32xN64, K=3072` 特化，并在 Orin 上选择 63 registers/thread、
14,336 B dynamic shared/CTA 的单缓冲 mode 3；Projection 的 K128/K256 大 tile 候选
实测均慢于 P1，因此正式 P5 保留 P1 Projection。

稳定化 P3-P5-P5-P3 ABBA 的平均 median 为：P3 `14.475157 ms`，P5
`9.937629 ms`，即 P5 提速 **`1.456601x`**、延迟降低 **`31.347%`**；Top-1/Top-5
仍为 `81%/96%`，四个进程 logits bit-exact。P5 后 S11.1 T1 的速度优势从此前
`2.289x` 缩小为 `1.579x`。

完整设计、消融、资源和复现命令见：
`bgemm_bench/docs/QANN_P5_ORIN_OPTIMIZATION_ZH.md`。

每个单变体进程必须继续使用 `MAX_JOBS=1`、`TORCH_CUDA_ARCH_LIST=8.7` 和
`--min-system-available-mib 2600`，不要恢复双模型同进程 capture。
