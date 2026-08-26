# QANN P4：CUTLASS、Atom、BitBLAS 与 TensorRT 基线实测报告

> 本文保留首次“通用外部 GEMM 接入”的原始结果。后续已完成保留 P3
> pipeline tail 与 batched attention 的公平接入，正式结果见
> `docs/QANN_P4_P3_ALIGNED_EXTERNAL_GEMM_ZH.md`；两组结果不要混用。

## 1. 结论

本轮按照统一的 ViT-B、batch=1 和 GPU-resident input-to-logits 协议实现了四条 P4 路径：

1. `P4-CUTLASS`：QKV、projection、FC1、FC2、QK 和 AV 全部使用 signed `W4A4` INT4 Tensor Core GEMM；
2. `P4-Atom`：取消 Atom 的 mixed-precision keeper/correction，固定 signed `W4A4`，只保留其 `cp.async + shared swizzle + ldmatrix + mma.m16n8k64` 调度思想；
3. `P4-BitBLAS`：六类矩阵乘全部使用 BitBLAS 原生 signed `A4×W4 -> INT32` kernel；
4. `P4-TensorRT-FP16`：完整 QANN 图（包括 attention）导出 ONNX，并构建 TensorRT FP16 engine。

RTX 4090 上三次独立进程的正式结果如下：

| 版本 | 精度语义 | 三次 CUDA Graph latency / ms | 三次中位数 / ms | 相对 P3 延迟 | 相对 P3 吞吐 |
|---|---|---:|---:|---:|---:|
| P3 | signed W4A4，定制融合 | 0.553984 / 0.553984 / 0.556800 | **0.553984** | 基准 | 1.000× |
| P4-CUTLASS | signed W4A4 | 0.707584 / 0.707584 / 0.705536 | 0.707584 | +27.73% | 0.783× |
| P4-Atom | signed W4A4 | 1.215488 / 1.196032 / 1.198864 | 1.198864 | +116.41% | 0.462× |
| P4-BitBLAS | signed W4A4 | 1.060672 / 1.058816 / 1.058816 | 1.058816 | +91.13% | 0.523× |
| P4-TensorRT-FP16 | FP16，与 W4A4 不同 | 0.700416 / 0.701120 / 0.700416 | 0.700416 | +26.43% | 0.791× |

其中 TensorRT 的普通 `enqueueV3` 中位数为 `0.808960 ms`，表中使用与 P3 一致的 CUDA Graph replay 结果。TensorRT FP16 与 W4A4 的数值语义和计算量不同，表中的相对值只用于系统延迟参照，不能作为同精度 kernel 的严格 speedup。

结论是：**P3 仍然是本机上最强的 QANN baseline。** 外部库能提供成熟 GEMM，但 P3 的优势来自“ViT-B 固定 shape kernel + epilogue + 下一层 A4 pack + batched attention”联合优化，而不是只来自单个 Tensor Core 指令。

## 2. 公平比较边界

### 2.1 固定条件

| 项目 | 设置 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，SM 8.9 |
| PyTorch / CUDA | 2.4.0+cu121 / CUDA 12.1 |
| batch | 1 |
| 输入 | 已驻留 GPU 的 `1×3×224×224` FP16 tensor |
| 输出边界 | logits；不含 H2D、数据加载和 argmax |
| timing | CUDA event；20 次 warmup；至少 1000 ms 稳态；100 次采样 |
| graph | forward-only direct CUDA Graph replay |
| 重复 | 三个独立进程；报告三次中位数的中位数 |
| TF32 | 关闭 |

P3 历史文件使用 500 次采样，P4 使用 100 次采样；两者都已经进入稳定平台，且各次 CV 均约为 `0.26%–1.16%`。P4 没有把编译、autotune、ONNX export、TensorRT build 或权重预打包计入推理延迟。

### 2.2 六类矩阵乘

外部 kernel 接收到的是 P3 的 padding 后部署 shape。`M=200` 对应 197 个有效 token 加 3 个 padding token。

| 算子 | 单次 GEMM shape | 每个 forward 的调用语义 |
|---|---:|---|
| QKV | `M200×K768×N2304` | 12 blocks |
| Projection | `M200×K768×N768` | 12 blocks |
| FC1 | `M200×K768×N3072` | 12 blocks |
| FC2 | `M200×K3072×N768` | 12 blocks |
| QK | `M200×K64×N200` | 12 blocks × 12 heads |
| AV | `M200×K224×N64` | 12 blocks × 12 heads |

三条 INT4 路径都执行：

$$
C_{int32}=A_{int4}W_{int4}^{T}.
$$

随后才执行规范 QANN 的 scale、bias、residual、requantization 和下一层 packed-A4 producer。这里没有把 FP16 dequant-GEMM 伪装成 INT4 Tensor Core 结果。

## 3. 四个后端如何实现

### 3.1 P4-CUTLASS

实现基于 [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)，固定使用：

- signed `cutlass::int4b_t` A/B；
- `OpClassTensorOp`；
- INT32 accumulator/output；
- 普通 linear 使用 `cutlass::gemm::device::Gemm`；
- QK/AV 使用 `cutlass::gemm::device::GemmBatched`，因此一个 block 的 12 个 head 只需要一次 batched launch。

这条路径的数学结果与 P3 bit-exact，但 CUTLASS GEMM 输出 INT32 tensor 后，还要分别 launch QANN epilogue 和 pack kernel，无法自动复现 P3 的跨算子融合。

### 3.2 P4-Atom

参考 [Atom](https://github.com/efeslab/Atom) 的系统调度思想，但按你的要求删除 mixed-precision 路由：

```text
packed signed A4 / W4
        │
        ▼
cp.async global -> shared 双 stage
        │
        ▼
XOR shared swizzle
        │
        ▼
ldmatrix shared -> registers
        │
        ▼
mma.sync m16n8k64 signed INT4 -> INT32
```

当前固定 CTA 为 `M128×N128×K128`、8 warps。没有 keeper、outlier、mixed-bit 分支或 Atom correction GEMM；只保留 QANN 本身不可删除的 scale/bias/requantization。该实现使实验真正回答“Atom 风格系统调度在纯 W4A4 下是否优于 P3”，而不是比较不同精度模型。

### 3.3 P4-BitBLAS

使用 [Microsoft BitBLAS](https://github.com/microsoft/BitBLAS) repository runtime，六种 shape 分别生成 signed `A4×W4 -> INT32` kernel。首次调用构建并缓存算子，正式 replay 只计执行。

为使当前 BitBLAS revision 在 RTX 4090 上运行原生 A4W4，做了四类兼容性修正：

- 给 Ada 补上 INT4/INT32 Tensor Core capability，避免错误回退到 SIMT；
- 为 TileLang wrapper 补上 packed `int4/uint4` pointer 映射；
- native A4W4 跳过只服务于压缩/反量化路径的 CPU LLVM compressor；
- TVM 以 `USE_LLVM=OFF` 构建时改走 CUDA wrapper launcher，不创建 LLVM time evaluator。
- runtime 从 PyTorch 当前可见设备显式选择 `sm_89` target，并把 `CUDA_HOME/bin` 加入 JIT PATH，避免多 GPU 主机上的 `nvidia-smi` 物理序号歧义。

这些修改只修复框架的目标识别、打包类型和 launcher，不改变 GPU GEMM 数学公式。安装脚本只初始化必要 submodule，并构建 TVM CUDA 与 TileLang，不需要 `apt install`。

### 3.4 P4-TensorRT-FP16

TensorRT 10.13.3.9 路径导出完整 PyTorch FP16 QANN 图，使用 strongly typed network 构建 engine，再分别测试普通 `enqueueV3` 和 CUDA Graph replay。

选择 FP16 是有意的系统 baseline，而不是实现限制的隐式回退：TensorRT 官方的 [Quantized Types and Schemes](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-schemes.html) 当前没有通用 INT4 activation 方案，[MatrixMultiply](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/operators/MatrixMultiply.html) 的输入类型列表也不包含 INT4。因此不能把原生 W4A4 attention/linear 直接交给标准 TensorRT MatrixMultiply 后仍称为同语义 P4。

## 4. 正确性与精度

### 4.1 W4A4 三条路径

测试覆盖上表六种真实 shape：

- CUTLASS 和 Atom 分别与 FP32 精确整数参考逐元素一致；
- BitBLAS 与 CUTLASS 逐元素一致；
- 三条路径各自完成 3 组随机输入的完整图验证，logits 与 canonical P3 均 bit-exact；
- CUTLASS 直接跑 ImageNet 固定 1000 张，Top-1 `77.20%`、Top-5 `94.20%`，与 P3/P1 参考预测 1000/1000 一致。

Atom 和 BitBLAS 没有重复跑一份数学上冗余的 ImageNet 1000 测试；它们已经在每种 GEMM shape 和完整图 logits 两层都与 CUTLASS/P3 bit-exact，因此继承相同预测结果。

### 4.2 TensorRT FP16

在同一批固定 ImageNet 1000 张图上：

| 路径 | Top-1 | Top-5 |
|---|---:|---:|
| TensorRT FP16 | 77.30% | 93.80% |
| PyTorch FP16，同一批图 | 78.00% | 93.60% |

两者 Top-1 prediction agreement 为 `91.8%`，所有输出有限；1000 张图上的最大/平均 absolute logit difference 为 `4.33594 / 0.23043`。TensorRT 的 tactic、fusion 和 FP16 reduction reassociation 与 PyTorch eager 不同，因此这里要求合理精度而不要求 bit-exact。这也是为什么 TensorRT FP16 不能与三条 exact W4A4 路径合并为同一精度消融。

## 5. 完整 kernel breakdown

### 5.1 P3

| 类别 | latency / μs | 占 profile | calls / replay |
|---|---:|---:|---:|
| W4A4 pipeline linear（含融合端点） | 229.022 | 41.80% | 23 |
| P3 M32N64 linear（含融合端点） | 149.634 | 27.31% | 24 |
| native INT4 attention | 80.654 | 14.72% | 24 |
| patch embedding | 41.559 | 7.59% | 1 |
| 其他 W4A4 linear | 14.213 | 2.59% | 1 |
| pointwise / other | 27.004 | 4.93% | 18 |
| classifier | 3.817 | 0.70% | 1 |
| standalone pack | 1.975 | 0.36% | 1 |
| **合计** | **547.878** | **100%** | **93** |

### 5.2 P4 外部 W4A4 后端

| 类别 | CUTLASS μs / 占比 | Atom μs / 占比 | BitBLAS μs / 占比 |
|---|---:|---:|---:|
| W4A4 GEMM | 303.982 / 43.26% | 820.850 / 68.62% | 659.381 / 62.11% |
| linear epilogue | 125.917 / 17.92% | 118.690 / 9.92% | 128.101 / 12.07% |
| next-A4 / QKV pack | 142.758 / 20.32% | 137.248 / 11.47% | 144.809 / 13.64% |
| attention epilogue | 56.678 / 8.07% | 46.337 / 3.87% | 56.523 / 5.32% |
| patch embedding | 41.821 / 5.95% | 41.701 / 3.49% | 41.827 / 3.94% |
| pointwise / other | 27.805 / 3.96% | 27.632 / 2.31% | 27.225 / 2.56% |
| classifier | 3.754 / 0.53% | 3.762 / 0.31% | 3.706 / 0.35% |
| **合计** | **702.712 / 100%** | **1196.218 / 100%** | **1061.572 / 100%** |
| **kernel calls / replay** | **212** | **212** | **476** |

BitBLAS 的 336 次 GEMM 调用可进一步拆成：

| BitBLAS GEMM | calls / replay | latency / μs |
|---|---:|---:|
| AV `m200n64k224` | 144 | 241.200 |
| QK `m200n200k64` | 144 | 198.239 |
| FC2 | 12 | 94.907 |
| FC1 | 12 | 49.213 |
| QKV | 12 | 43.394 |
| Projection | 12 | 32.428 |
| **合计** | **336** | **659.381** |

BitBLAS 当前 native A4W4 adapter 没有 batched Matmul 接口，所以 QK/AV 的每个 head 都独立 launch：

$$
12\ blocks\times 2\ attention\ GEMMs\times 12\ heads=288\ launches.
$$

CUTLASS/Atom 则是 48 次普通 linear GEMM 加 24 次 batched attention GEMM，共 72 次 GEMM launch。

## 6. 为什么 P4 没有超过 P3

### 6.1 CUTLASS：GEMM 成熟，但图级融合被拆开

CUTLASS 的 GEMM 本身只占 `303.982 μs`。问题是它将 INT32 结果物化到 global memory，之后还需要：

$$
125.917+142.758+56.678=325.353\ \mu s
$$

的 linear epilogue、pack 和 attention epilogue。P3 把这些操作大量融合在其 shape-specialized kernel 中，并将整图 launch 数控制在 93；CUTLASS 路径增至 212。P4-CUTLASS 比 P3 多出的 profile 时间为：

$$
702.712-547.878=154.835\ \mu s,
$$

与端到端增加的约 `153.6 μs` 一致。因此负优化来源已经定位为融合边界和 materialization，不是“CUTLASS INT4 Tensor Core 比 P3 指令慢”。

### 6.2 Atom：通用 M128N128 CTA 不适合这组 shape

纯 W4A4 Atom 路径的 GEMM 达到 `820.850 μs`。主要工程原因是：

- `M=200` 对 M128 CTA 产生明显尾块；
- projection/FC2/AV 的 N 较窄，M128N128 CTA 的部分 warp 利用不足；
- AV 的 `K=224` 需要 K128 residue zero-fill；
- 原 Atom 调度与 mixed-precision keeper/correction 共同设计，删除 mixed precision 后，剩余通用 schedule 并不会自动成为 ViT-B fixed-shape 最优 kernel；
- 仍然承担与 CUTLASS 相同的独立 epilogue/pack materialization。

这说明“采用 Atom 的系统调度原则”不等于“直接获得 P3 已针对六种 shape 完成的专化和融合”。

### 6.3 BitBLAS：attention launch 数压倒单 kernel 自动生成收益

BitBLAS 的 linear shape kernel 是有效的，但 attention 被拆成 288 次 per-head launch，整图达到 476 个 kernel。QK+AV 单独耗时：

$$
198.239+241.200=439.439\ \mu s,
$$

已经是 P3 整图 `547.878 μs` profile 时间的 80.21%。如果以后为 BitBLAS 增加真正的 strided-batched attention adapter，并融合 epilogue/pack，它才有机会成为更有竞争力的 P4；当前结果应作为“开源原生 W4A4 kernel 接入完整 ViT-B 图”的诚实 baseline。

### 6.4 TensorRT FP16：强系统 baseline，但不是低 bit baseline

TensorRT CUDA Graph 为 `0.700416 ms`，说明它的全图 tactic/fusion 能力很强；但 FP16 权重和 activation 的数据量、Tensor Core 吞吐与原生 W4A4 不同。它适合作为成熟 GPU inference framework 的初始参考，不适合替代 P3 的同精度消融。

## 7. 实现和结果文件

| 内容 | 路径 |
|---|---|
| CUTLASS / Atom CUDA kernel | `torch_extension/p4_w4a4_kernel.cu` |
| C++ binding | `torch_extension/p4_w4a4.cpp` |
| Python dispatch / BitBLAS adapter | `torch_extension/p4_w4a4.py` |
| QANN graph 接入 | `torch_extension/qann_w4a4.py` |
| P3/P4 INT4 benchmark | `scripts/benchmark_qann_p1.py` |
| TensorRT export/build/benchmark | `scripts/benchmark_qann_p4_tensorrt.py` |
| BitBLAS 构建脚本 | `scripts/install_p4_bitblas.sh` |
| 六 shape 单测 | `tests/test_p4_w4a4.py` |
| 机器可读汇总 | `results/qann_p4/p4_summary.json` |

修复多 GPU target/PATH 可复现性后又执行了一次 BitBLAS smoke replay，结果保存在 `results/qann_p4/p4_bitblas_postfix_smoke.json`：`1.057792 ms`，完整图仍 bit-exact，与正式三次中位数 `1.058816 ms` 的差异为 `-0.10%`。

固定 third-party revision：

| 项目 | commit |
|---|---|
| CUTLASS | `f7b19de32c5d1f3cedfc735c2849f12b537522ee` |
| Atom | `7e3618b1a7a7c86e1c93cc909b1510c046d76ac6` |
| BitBLAS | `0c51e34ac52747aa3f41f8157a253c2d489d2b11` |

## 8. 复现命令

在 `bgemm_bench` 目录执行：

```bash
# 仅 BitBLAS 首次需要；CUTLASS/Atom 由 PyTorch extension 编译。
BGEMM_BUILD_JOBS=16 scripts/install_p4_bitblas.sh

for backend in p4-cutlass p4-atom p4-bitblas; do
  CUDA_VISIBLE_DEVICES=1 TORCH_CUDA_ARCH_LIST=8.9 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
    scripts/benchmark_qann_p1.py \
    --stage "${backend}" \
    --rounds 100 --warmup 20 --stabilize-ms 1000 \
    --profile-replays 20 \
    --output "results/qann_p4/${backend}_reproduced.json"
done

CUDA_VISIBLE_DEVICES=1 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_qann_p4_tensorrt.py \
  --rounds 100 --warmup 20 --stabilize-ms 1000 \
  --accuracy-images 1000 \
  --output results/qann_p4/p4_tensorrt_fp16_reproduced.json

CUDA_VISIBLE_DEVICES=1 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  tests/test_p4_w4a4.py
```

## 9. 后续优化判断

本轮实验已经支持论文中的核心论断：**P3 大于外部通用 kernel baseline 的原因是全图低 bit 数据流和固定 shape fusion，而不是没有选择足够强的对手。**

如果继续做 P4，优先级应为：

1. 为 CUTLASS 写 custom epilogue，把 requantization、residual 和 next-A4 pack 合并回 GEMM；
2. 为 BitBLAS 增加 12-head strided-batched QK/AV，先把 288 次 attention launch 降到 24 次；
3. 对 Atom 分别专化 `M200N{64,200,768,2304,3072}` CTA，而不是复用单个 M128N128 kernel；
4. TensorRT 只保留 FP16 系统 baseline，除非后续通过 plugin 显式接入 P3/P4 的 W4A4 kernel。

前两项本质上是在外部框架中重新实现 P3 已有的图级优势；因此当前 P4 结果已经足以证明 P3 是合理且较强的 W4A4 QANN baseline。
