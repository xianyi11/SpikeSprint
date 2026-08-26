# QANN P4：保留 P3 图优化的外部 W4A4 GEMM 接入

## 1. 结论

本轮不再把 P4 当成一条通用库调用流水线，而是保留 P3 的固定 ViT-B shape、CUDA Graph、producer-consumer A4 pipeline、规范 FP16 tail 和 batched attention，只替换 W4A4 GEMM mainloop。

RTX 4090 上三次独立进程的正式结果为：

| 版本 | 三次 latency / ms | 三次中位数 / ms | 相对 P3 | 相对旧通用 P4 | kernels / replay |
|---|---:|---:|---:|---:|---:|
| P3 | 0.556480 / 0.556032 / 0.556032 | **0.556032** | 基准 | - | 93 |
| P4-CUTLASS-P3 | 0.653312 / 0.652288 / 0.650240 | **0.652288** | +17.31% | -7.81% | 177 |
| P4-Atom-P3 | 1.140736 / 1.138688 / 1.139552 | **1.139552** | +104.94% | -4.95% | 177 |
| P4-BitBLAS-P3 | 0.611328 / 0.611328 / 0.609280 | **0.611328** | +9.94% | **-42.26%** | 177 |

三个候选在每个独立进程中都完成 3 组随机输入的完整图验证，logits 与 canonical W4A4 逐 bit 一致；CUDA Graph replay 也与 eager candidate 逐 bit 一致。

最重要的结论有两个：

1. BitBLAS 的 GEMM 本身很有竞争力。修复 attention 的 per-head launch 后，它成为最好的外部 mainloop，距离 P3 只剩约 `9.94%`；
2. P3 仍然更快的主要原因不再是 pack 实现或 BitBLAS GEMM，而是外部库 ABI 仍需要写出 INT32 accumulator，并在 GEMM 之间保留全局同步边界。

## 2. 本轮保留了哪些 P3 优化

### 2.1 完全保留

| P3 优化 | 新 P4-P3 路径 |
|---|---|
| 固定 ViT-B shape 与 `M=200` padding | 保留 |
| signed W4A4 packed 输入和预打包权重 | 保留 |
| FP16 scale、bias、residual 数值边界 | 保留 |
| projection -> FC1、FC1 -> FC2、FC2 -> 下一 block QKV 的 A4 pipeline | 保留 |
| epilogue 与下一层 DyHT/ReLU/quantize/A4 pack 的单 kernel tail | 新增并保留 |
| Q/K/V 一次性 pack | 保留 |
| 12-head batched QK/AV | CUTLASS、Atom 原本支持；BitBLAS 本轮补齐 |
| AV output 与 projection A4 producer | 保留 |
| forward-only CUDA Graph replay | 保留 |
| patch embedding、pointwise、classifier | 与 P3 相同 |

35 个有下一层 W4A4 consumer 的 linear 现在执行：

```text
P3 packed A4 + packed W4
          │
          ▼
external W4A4 GEMM mainloop
          │
          ▼
INT32 accumulator
          │
          ▼
一个统一 tail kernel
  ├─ scale + bias + residual -> FP16 output
  └─ DyHT/ReLU + threshold quantize -> 下一层 packed A4
```

原通用 P4 对同一段使用两个独立 tail kernel：

```text
GEMM -> FP16 epilogue -> FP16 global output -> pack -> next packed A4
```

新路径将后两个阶段合并，pack 直接复用当前线程刚得到的 FP16 值，因而删除 35 次 launch，并避免 pack 为读取中间 FP16 output 产生的 global read。

### 2.2 无法通过现有库 API 原样保留的部分

P3 原生 kernel 可以把 Tensor Core mainloop、epilogue 和下一层 pack 放在同一个 CUDA kernel 中；原生 attention 还可以在一个定制 kernel 内组织 QK、lookup/pack 和 AV。

CUTLASS `device::Gemm`、BitBLAS PyTorch wrapper 和当前 Atom-derived adapter 都是 host 侧 GEMM launch API。它们返回后，下一阶段才能消费 accumulator。因此本轮仍然存在：

```text
external GEMM
    │
    ├─ INT32 accumulator 写回 global memory
    ├─ kernel completion 形成全局阶段边界
    ▼
project-specific fused tail
```

这不是被遗漏的 pack 优化，而是外部 GEMM ABI 的边界。若要达到 P3 的 93 次 launch，需要为每个框架实现项目专用 device collective/custom epilogue，并为 attention 重写 compound kernel；此时已不再是直接插入开源 GEMM。

## 3. 三个 GEMM 后端

### 3.1 CUTLASS

CUTLASS 路径使用真正的 NVIDIA CUTLASS signed INT4 Tensor Core GEMM：

- linear：`cutlass::gemm::device::Gemm`；
- QK/AV：`cutlass::gemm::device::GemmBatched`；
- 输入：signed packed A4/W4；
- accumulator/output：INT32；
- 每个 forward：48 次 linear GEMM + 24 次 batched attention GEMM。

CUTLASS 负责 GEMM mainloop；scale、bias、residual、activation transform 和下一层 pack 由统一 P3 tail 负责。

### 3.2 BitBLAS

BitBLAS 仍使用其生成的 signed `A4 x W4 -> INT32` TileLang kernel，没有修改 CTA shape、shared-memory pipeline、`ldmatrix` 或 Tensor Core 指令。

旧 adapter 没有 batched Matmul 接口，因此执行：

$$
12\ blocks \times 2\ GEMM \times 12\ heads = 288\ attention\ GEMM\ launches.
$$

本轮对固定 batch=12 的生成代码只做两项 ABI 包装：

1. 将 `grid.z` 从 1 设为 12；
2. 在 kernel 入口按 `blockIdx.z` 加上 A、B、C 的固定 batch stride。

GEMM 内部 schedule 完全不变。attention GEMM 因此从 288 次降到 24 次，完整图 GEMM 从 336 次降到 72 次。这是 BitBLAS 端到端延迟降低 `42.26%` 的主要来源。

### 3.3 Atom

Atom 当前不能像 CUTLASS/BitBLAS 那样作为一个官方通用 signed-A4W4 GEMM API 直接插入。Atom 原工程的 kernel 与 mixed-precision keeper、outlier/correction 和系统调度耦合。

因此本报告中的 `P4-Atom-P3` 是纯 W4A4 Atom-derived adapter：保留其 `cp.async`、shared swizzle、`ldmatrix`、double buffering 和 Tensor Core 调度思想，删除 mixed-precision 路由。它适合回答“Atom 风格 schedule 在固定 W4A4 下的表现”，但不能表述为未经修改的官方 Atom kernel。

## 4. 完整算子 breakdown

下表使用每个版本第二次正式进程的 20 次 replay profile；端到端结论使用三次 latency 中位数。

| 类别 | CUTLASS / us / 占比 | Atom-derived / us / 占比 | BitBLAS / us / 占比 | calls |
|---|---:|---:|---:|---:|
| 外部 W4A4 GEMM | 310.983 / 48.09% | 823.130 / 72.57% | 266.527 / 44.09% | 72 |
| fused linear pipeline tail | 133.942 / 20.71% | 122.480 / 10.80% | 135.770 / 22.46% | 35 |
| 非 pipeline linear epilogue | 38.051 / 5.88% | 35.953 / 3.17% | 38.519 / 6.37% | 13 |
| first-QKV / attention QKV pack | 35.048 / 5.42% | 33.754 / 2.98% | 34.679 / 5.74% | 13 |
| QK / AV attention epilogue | 56.448 / 8.73% | 46.588 / 4.11% | 56.707 / 9.38% | 24 |
| patch embedding | 41.686 / 6.45% | 41.772 / 3.68% | 41.590 / 6.88% | 1 |
| pointwise / other | 26.665 / 4.12% | 26.880 / 2.37% | 26.931 / 4.46% | 18 |
| classifier | 3.810 / 0.59% | 3.745 / 0.33% | 3.733 / 0.62% | 1 |
| **合计** | **646.632 / 100%** | **1134.305 / 100%** | **604.456 / 100%** | **177** |

13 个非 pipeline linear epilogue 是 12 个 QKV output 和最后一个 block 的 FC2 output；13 个 pack 是 12 个 attention QKV pack 和全图第一个 QKV 的输入 pack。

BitBLAS 的 72 次 GEMM 可进一步拆分为：

| shape | 语义 | calls | latency / us |
|---|---|---:|---:|
| `M200 N768 K3072` | FC2 | 12 | 96.453 |
| `M200 N3072 K768` | FC1 | 12 | 48.783 |
| `M200 N2304 K768` | QKV | 12 | 42.689 |
| `M200 N768 K768` | projection | 12 | 32.566 |
| `M200 N200 K64` | batched QK | 12 | 25.009 |
| `M200 N64 K224` | batched AV | 12 | 21.026 |
| **合计** |  | **72** | **266.527** |

## 5. 为什么 BitBLAS 仍比 P3 慢 9.94%

P3 profile 只有 93 次 kernel launch；P4-BitBLAS-P3 为 177 次。新增的主要边界为：

- 48 个 linear 从“mainloop + tail 单 kernel”拆成“GEMM + tail”，净增加 48 次 launch；
- P3 每个 block 的 fused QK/AV kernel 被拆成 QK GEMM、QK tail、AV GEMM、AV tail，12 个 block 净增加 36 次 launch；
- 因此总计净增加 $$48+36=84$$ 次，恰好对应 $$177-93=84$$；
- 每个外部 GEMM 都把 INT32 accumulator 写回 global memory，tail 再次读取；35 个 linear tail 同时生成下一层 A4；
- P3 定制 kernel 可以直接从寄存器/shared accumulator 进入 endpoint，而库级 adapter 无法跨 host launch 保留这些数据。

因此当前最准确的结论是：

> 在 P3 图级优化尽可能对齐后，BitBLAS 提供了三者中最强的外部 W4A4 GEMM mainloop；P3 额外的约 9.94% 优势主要来自跨 GEMM/epilogue/pack 的定制融合，而不是来自不同的量化语义。

## 6. 正确性与测试

新增测试覆盖：

1. fused pipeline tail 分别在 none、DyHT、ReLU 三种 transform 下，与独立 `epilogue + pack` 的 FP16 output 和 packed A4 逐 bit 相同；
2. BitBLAS fixed-batch QK 与 CUTLASS batched GEMM 的 INT32 output 逐元素相同；
3. CUTLASS、Atom-derived、BitBLAS 各 3 个独立进程、每进程 3 组完整图输入，logits 全部 bit-exact；
4. CUDA Graph replay 不产生动态 allocation，且与 eager candidate bit-exact。

回归测试结果：

```text
33 passed
```

## 7. 复现

```bash
cd /home/kang_you/binary_neuron/bgemm_bench

for stage in p3 p4-cutlass-p3 p4-atom-p3 p4-bitblas-p3; do
  for run in 1 2 3; do
    CUDA_VISIBLE_DEVICES=7 /home/kang_you/anaconda3/envs/SNN/bin/python \
      scripts/benchmark_qann_p1.py \
      --stage "$stage" --device cuda:0 \
      --rounds 100 --warmup 20 --stabilize-ms 1000 \
      --profile-replays 20 --correctness-cases 3 \
      --output "results/qann_p4/aligned_${stage}_run${run}.json"
  done
done
```

主要实现文件：

- `torch_extension/p4_w4a4_kernel.cu`：CUTLASS、Atom-derived GEMM 与 P3-aligned fused tail；
- `torch_extension/p4_w4a4.py`：统一 external-GEMM adapter 与 BitBLAS fixed-batch wrapper；
- `torch_extension/qann_w4a4.py`：P3 pipeline 接线；
- `scripts/benchmark_qann_p1.py`：`p4-cutlass-p3`、`p4-atom-p3`、`p4-bitblas-p3` stage；
- `tests/test_p4_w4a4.py`：tail 和 batched BitBLAS 正确性测试；
- `results/qann_p4/p3_aligned_external_gemm_summary.json`：正式结果摘要。

## 8. 当前环境复核（2026-08-14）

在当前 `PyTorch 2.4.0+cu121`、RTX 4090 环境重新执行相关单元/集成测试，
并对四条完整图路径各做一次短复测。结果如下：

| 版本 | latency / ms | kernels / replay | canonical bit-exact | graph/eager bit-exact | replay allocation |
|---|---:|---:|---|---|---:|
| P3 | 0.549888 | 93 | 是 | 是 | 0 B |
| P4-CUTLASS-P3 | 0.643072 | 177 | 是 | 是 | 0 B |
| P4-Atom-P3 | 1.161216 | 177 | 是 | 是 | 0 B |
| P4-BitBLAS-P3 | 0.610304 | 177 | 是 | 是 | 0 B |

短复测使用 30 次计时、10 次 warmup、至少 300 ms 稳定阶段和 1 组完整图
随机正确性输入，因此正式论文数字仍以第 1 节的三独立进程中位数为准。短复测用于确认
当前代码、外部依赖和 CUDA Graph 接线没有发生接口漂移；结果再次确认 BitBLAS 是三种
外部 mainloop 中距离 P3 最近的一条路径。

对应原始文件为 `results/qann_p4/current_<stage>_smoke.json`。

## 9. 按“仅替换 GEMM mainloop”要求的再次复核（2026-08-14）

本次再次检查了接线边界：四个 stage 使用同一套 P3 模型转换、固定
ViT-B shape、producer-consumer A4 pipeline、FP16 scale/bias/residual
语义、batched attention、forward-only CUDA Graph 和 input-to-logits 计时
协议。候选路径只通过 `BGEMM_QANN_P4_BACKEND` 改变 GEMM backend；
`BGEMM_QANN_P4_P3_ALIGNED=1` 保证 GEMM 后继续使用 P3-aligned fused
epilogue/A4 producer tail。

30 次 replay、10 次 warmup、至少 300 ms 稳态阶段和 1 组随机完整图
正确性输入的复测结果为：

| 版本 | latency / ms | 相对 P3 | kernels / replay | canonical bit-exact | graph/eager bit-exact |
|---|---:|---:|---:|---|---|
| P3 | **0.550864** | 基准 | 93 | 是 | 是 |
| P4-CUTLASS-P3 | 0.645120 | +17.11% | 177 | 是 | 是 |
| P4-Atom-P3 | 1.166336 | +111.73% | 177 | 是 | 是 |
| P4-BitBLAS-P3 | **0.610304** | **+10.79%** | 177 | 是 | 是 |

四条路径的 CUDA Graph replay 动态 allocation 均为 0 B。测试同时重新
覆盖六种 ViT-B GEMM shape、三种 fused-tail transform 和 BitBLAS fixed-batch
attention，结果为 `33 passed`。

原始文件为：

- `results/qann_p4/requested_p3_smoke.json`；
- `results/qann_p4/requested_p4-cutlass-p3_smoke.json`；
- `results/qann_p4/requested_p4-atom-p3_smoke.json`；
- `results/qann_p4/requested_p4-bitblas-p3_smoke.json`。

需要严格区分“项目其他部分与 P3 对齐”和“仍为同一个 CUDA kernel”两个
概念。当前 external backend 后的 scale/bias/residual/activation/pack 公式与
P3 对齐，并已融合为一个项目 tail；但 CUTLASS/BitBLAS 的公开 host-launch
接口无法把项目 tail 注入其 accumulator register/shared-memory 生命周期，
因此必须形成 `external GEMM -> INT32 global workspace -> P3 tail` 两个 kernel。
若把 tail 写进 CUTLASS collective/custom epilogue 或 BitBLAS 生成模板，才可
消除这道边界，但那已经属于修改外部 GEMM 内部实现，而不是本轮的“插入式”
公平基线。
