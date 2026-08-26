# QANN P1 强基线实现与验证报告

## 1. 最终结论

QANN P1 已完成 A0--A7，实现结果满足“至少快于 FP16 compile”的验收要求。

| 指标 | FP16 compile（A0） | QANN P1（A7） | 结果 |
|---|---:|---:|---:|
| forward-only 中位延迟 | 0.925696 ms | 0.771968 ms | P1 快 1.1991x |
| 延迟降低 | - | - | 16.607% |
| 每次请求 kernel 数 | 141 | 93 | 减少 34.0% |
| replay 显存分配 | - | 0 byte | 通过 |
| ImageNet-1K 50K Top-1 | - | 76.818% | 通过 |
| ImageNet-1K 50K Top-5 | - | 93.160% | 通过 |

这里的 A0 是同一 W4 checkpoint 将权重反量化为 FP16、激活保持 FP16，并使用
`torch.compile(max-autotune)` 的控制组。P1 使用真正的 W4A4 linear、标准
signed-INT4 Tensor Core attention 和直接 CUDA Graph。

## 2. P1 最终执行路径

P1（A7）自动选择通过正确性验证且最快的 A6，包含以下优化：

1. 48 个 Transformer linear 全部使用 signed W4A4 CUDA kernel。
2. 权重离线打包，计时区间内不重新打包。
3. 融合 outer DyHT、bias、residual 和 requantize。
4. 35 个 producer 直接产生 packed A4，47 个 consumer 直接读取 packed A4。
5. 12 层 attention 使用标准 signed-s4 Tensor Core 执行 QK/AV；可达整数范围
   和 QK 后的 requantize 完全来自 checkpoint，没有引入新的低比特近似。
6. 12 层 attention 输出直接产生 projection 所需的 packed A4。
7. 整个固定 batch-1 forward 捕获为一次直接 CUDA Graph replay。
8. 只剩 1 次独立 activation pack；replay 期间显存分配为 0 byte。

数值和运行环境为 PyTorch 2.4.0+cu121、RTX 4090、batch=1、
`1x3x224x224`、TF32 关闭、cuDNN benchmark 开启。

## 3. A0--A7 实测消融

| 阶段 | 新增内容 | runtime | 中位延迟 | kernel 数 | 对规范 W4A4 精确 |
|---|---|---|---:|---:|---|
| A0 | W4-dequant FP16 + `torch.compile(max-autotune)` | compile | 0.925696 ms | 141 | 不适用 |
| A1 | W4A4 linear only | eager callable | 8.346064 ms | 690 | 是 |
| A2 | A1 + outer DyHT/residual fusion | eager callable | 9.161136 ms | 558 | 是 |
| A3 | A2 + producer-consumer A4 pipeline | eager callable | 13.217280 ms | 523 | 是 |
| A4 | A3 + direct forward-only CUDA Graph | direct graph | 1.378304 ms | 525 | 是 |
| A5 | A4 + native INT4 Tensor Core QK/AV | direct graph | 0.782720 ms | 105 | 是 |
| A6 | A5 + attention-output A4 producer fusion | direct graph | 0.770944 ms | 93 | 是 |
| A7 | 从 A4--A6 选择最快且正确的组合（A6） | direct graph | 0.771968 ms | 93 | 是 |

关键增益如下：

| 变化 | 加速比 | 延迟降低 | 原因 |
|---|---:|---:|---|
| A3 -> A4 | 9.5895x | 89.57% | 消除数百个 eager/custom-op 的 CPU launch 与 dispatcher 开销 |
| A4 -> A5 | 1.7609x | 43.21% | 12 层标准 attention/quantizer 子图被 native-INT4 融合路径替换，kernel 从 525 降到 105 |
| A5 -> A6 | 1.0153x | 1.50% | 消除 12 次独立 projection activation pack |
| A0 -> A7 | 1.1991x | 16.61% | INT4 Tensor Core、跨算子 packed 数据流、attention 融合和直接 Graph 的合并收益 |

### 为什么 A1--A3 反而比 FP16 compile 慢

A1--A3 是为了分离 kernel、outer fusion 和 packed pipeline 语义而保留的
**未捕获 eager 阶段**，不是最终部署执行器。低比特 kernel 本身更快，并不能抵消
每次请求中 500--700 次 Python/custom-op/dispatcher 提交的 CPU 开销。

A2 虽将 kernel 数从 690 降到 558，但更大的融合 kernel 加上仍存在的逐算子 host
提交，使总延迟没有降低。A3 又把更多工作放进 producer-consumer pipeline kernel，
但在没有 CUDA Graph 时仍支付 523 次提交开销，所以进一步变慢。

因此 A1--A3 证明的是：**只替换低比特 kernel 或只做局部融合不足以战胜
`torch.compile`；必须同时优化执行图。** A4 用直接 CUDA Graph 隔离并消除了这部分
开销，A5/A6 再解决设备端 attention 和数据格式转换，最终才超过 A0。

## 4. P1 设备端 breakdown

native-INT4 release 代表进程的 profile 总设备时间为 763.955 us：

| 类别 | 时间 | 占比 | 调用数 |
|---|---:|---:|---:|
| W4A4 pipeline linear | 446.445 us | 58.44% | 35 |
| 其他 W4A4 linear | 162.620 us | 21.29% | 13 |
| native INT4 attention | 80.978 us | 10.60% | 24 |
| patch embedding | 41.325 us | 5.41% | 1 |
| pointwise/其他 | 26.770 us | 3.50% | 18 |
| classifier | 3.830 us | 0.50% | 1 |
| 独立 A4 pack | 1.987 us | 0.26% | 1 |

当前约 80.0% 的设备时间仍在 48 个 W4A4 linear 中。attention 和独立 pack 已不再是
首要瓶颈，下一步应优先优化 W4A4 pipeline linear 的访存、tile 和 epilogue，而不是
继续堆叠 attention 融合。

## 5. 稳定性、正确性和准确率

### 独立进程稳定性

| 独立进程 | A0 中位延迟 | P1 中位延迟 | P1 加速比 |
|---:|---:|---:|---:|
| 1 | 0.925696 ms | 0.771072 ms | 1.200531x |
| 2 | 0.925696 ms | 0.771968 ms | 1.199138x |
| 3 | 0.923648 ms | 0.772000 ms | 1.196435x |

配对加速比的 CV 为 0.1419%，三个 P1 进程均通过 bit-exact 检查。

### 正确性

- CUDA 扩展单元测试：14 passed。
- A1--A7 的三个随机输入均与规范 eager W4A4 logits 逐元素 bit-exact。
- ImageNet 前 1000 张逐张验证：1000/1000 bit-exact，Top-1 预测一致率 100%。
- 完整 ImageNet-1K 50K：Top-1 76.818%，Top-5 93.160%。

native-INT4 attention 使用普通 signed-s4 WMMA。Q/K/V pack 和 QK 后的
requantize 是 checkpoint 原模型已经存在的 quantizer 合同，不是为 kernel 新增的
近似量化；A6 只把 attention 输出的 A4 pack 融合进 producer，不改变 logits。

## 6. 延迟边界

论文主表应使用相同的 forward-only 边界：

```text
resident GPU input -> model -> logits
```

该边界用 CUDA event 测量，不包含 H2D、argmax、模型加载、编译、capture 和权重打包。
P1 的 50K 历史运行 forward-only 中位延迟为 0.770816 ms；native-INT4
三进程复测中位数为 0.771968 ms。

另提供更接近部署的边界：

```text
graph-contained D2D ingress -> model -> logits -> device argmax
```

native-INT4 复测中该边界中位延迟为 0.783744 ms。它不能与 forward-only A0
混用，但可供后续 QANN/SNN 共同采用部署边界时比较。

## 7. 复现方法

```bash
cd /home/kang_you/binary_neuron
CUDA_VISIBLE_DEVICES=0 python bgemm_bench/scripts/benchmark_qann_p1.py \
  --all \
  --data /data/ImageNet/val \
  --rounds 100 \
  --p1-rounds 300 \
  --release-processes 3 \
  --warmup 20 \
  --stabilize-ms 1000 \
  --profile-replays 20 \
  --correctness-cases 3 \
  --accuracy-limit 50000 \
  --output-dir bgemm_bench/results/qann_p1/gpu0_reproduce
```

主要产物：

- 本次复测目录：`bgemm_bench/results/qann_p1/gpu0_20260805_native_int4/`。
- `p1_summary.json`：A0--A7、三进程 release 结果和最终验收状态。
- `p1_release_runs.json`：三个独立进程的原始 release 汇总。
- `p1_imagenet50k.json`：50K 准确率、1000 张参考检查、profile 和部署边界。
- `a0.json`--`a6.json`：每个消融阶段的完整计时、正确性和 kernel inventory。

若 A0--A6 已完成，只需增加或重跑最终验证，可加入 `--resume` 复用已有阶段结果。

P1 各代表 linear 和 attention kernel 的重新 profile、FP16 对照以及 FC1
long-scoreboard 根因见 `QANN_P1_SINGLE_OPERATOR_PROFILE_ZH.md`。
