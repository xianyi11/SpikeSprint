# QANN 与 SNN 相比 PyTorch 的加速说明

本文简要说明当前 QANN、SNN 推理代码相对普通 PyTorch 执行路径做了哪些加速，以及这些加速在现有实验中带来了什么效果。

> 一句话结论：QANN 的主要收益来自 FP16、`torch.compile` 和 CUDA Graph；W4A4 已经使用真正的 INT4 Tensor Core，但目前还没有超过最强的 compiled-FP16。SNN 的主要收益来自 W4A2 低比特计算、神经元与量化打包融合，以及整段时间步 CUDA Graph。

## 1. “普通 PyTorch”为什么慢

普通 PyTorch eager 推理通常按算子逐个执行：

```text
Python 调度
  -> PyTorch 算子
  -> 启动一个或多个 CUDA kernel
  -> 写回中间张量
  -> 下一个算子
```

在 ViT 和 SNN 中，这会产生三个主要开销：

1. **计算精度较高**：FP32/FP16 矩阵乘法需要读取和计算更多数据。
2. **小算子很多**：量化、残差、阈值判断、状态更新和打包分别启动 kernel。
3. **中间结果反复访问显存**：前一个 kernel 写回，后一个 kernel 再读取。

当前优化就是围绕“降低计算位宽、减少 kernel 数量、减少显存访问、消除 Python 调度”展开的。

## 2. QANN 做了哪些加速

### 2.1 PyTorch 范围内的加速

| 优化 | 做法 | 为什么更快 |
|---|---|---|
| FP16 推理 | 将主要计算从 FP32 改为 FP16 | 数据更小，并可使用 Tensor Core |
| CUDA Graph | 提前录制固定输入形状的 GPU 执行序列 | 减少 Python 和 CUDA kernel 启动开销 |
| `torch.compile` | 让 TorchInductor 合并相邻算子并自动选择实现 | 减少中间张量和 kernel 数量 |
| `max-autotune` | 为固定形状搜索更合适的 GEMM/卷积实现 | 提高固定模型和输入形状下的吞吐 |

当前环境中的复测结果如下。这里使用同一套 QANN forward-only 协议，batch size 为 1：

| 路径 | 延迟（ms/图） | 相对 eager FP32 |
|---|---:|---:|
| PyTorch eager FP32 | 约 7.10 | 1.00x |
| PyTorch CUDA Graph FP16 | 约 2.09 | 3.39x |
| PyTorch compiled FP16 | 约 0.98 | 约 7.2x |

因此，目前 QANN 最明显、也最稳定的加速首先来自 **FP16 + `torch.compile`**。

### 2.2 自定义 W4A4 整数推理

W4A4 路径进一步把权重和激活都压缩到 4 bit：

```text
PyTorch FP16:
FP16 activation x 解量化后的 FP16 weight
  -> FP16 Tensor Core GEMM

QANN W4A4:
activation -> A4 量化并打包
W4 weight  -> 离线打包
  -> INT4 Tensor Core GEMM
  -> INT32 累加
  -> scale + bias
```

具体做法包括：

- 权重提前按 signed INT4 打包，避免每次推理重新处理。
- 激活量化和 A4 打包放到自定义 CUDA 路径中。
- 48 个 Transformer 线性层，包括 `qkv`、`proj`、`fc1` 和 `fc2`，替换为 W4A4 自定义算子。
- GEMM 使用真正的 INT4 Tensor Core 指令；SASS 中可以观察到 `IMMA.8832.S4.S4`。
- 自定义算子通过 `torch.library.custom_op` 注册，使其能够保留在 `torch.compile` 图中，避免 Python/pybind 图断裂。

等优化级别的配对测试结果为：

| 比较协议 | FP16（ms） | W4A4（ms） | 结论 |
|---|---:|---:|---|
| raw CUDA Graph vs raw CUDA Graph | 2.1227 | 1.7986 | W4A4 快 1.18x |
| compile vs compile | 0.9783 | 1.2348 | W4A4 慢约 26.2% |

这说明 W4A4 的整数 GEMM 本身已经有效，但在最强的 compiled-FP16 面前仍有额外开销：

- 激活量化和打包仍需要时间。
- 自定义算子对 TorchInductor 来说是一个较不透明的边界。
- FP16 纯 PyTorch 图可以更充分地融合量化器、残差和周边逐元素操作。
- 模型中还有 patch embedding、分类头、残差以及部分 attention 计算没有全部变成 INT4。

因此，当前应准确表述为：

> W4A4 已经比同级 raw FP16 Graph 更快，但尚未比 compiled-FP16 更快。

## 3. SNN 做了哪些加速

SNN 不只执行一次网络，而是执行 `T` 个时间步，并在每个时间步更新神经元状态。若完全使用 PyTorch 小算子，调度和中间张量开销会随 `T` 累积。

当前 SNN 路径主要做了以下优化。

### 3.1 W4A2 原生低比特线性层

- 权重使用 W4，并拆成 4 个 bit plane。
- 每个时间步的 A2 三值激活 `{-1, 0, +1}` 用正、负两个 bit plane，即 P/N 表示。
- 线性层使用二值 Tensor Core BMMA 和 `popcount` 完成低比特乘加。
- 一个 W4A2 乘法可理解为 4 个权重位平面分别与 P/N 两个激活平面计算，共 8 组二值 MMA 贡献。

它避免了普通 PyTorch 中的浮点激活展开、权重解量化和 dense GEMM。

### 3.2 将神经元更新与前后算子融合

普通 PyTorch 可能按下面的方式执行：

```text
线性层 -> 写回
缩放/残差 -> 写回
阈值判断 -> 写回
膜电位更新 -> 写回
P/N 打包 -> 写回
```

当前 CUDA kernel 会把其中多步合并：

```text
线性层/attention
  + DyHT 或缩放
  + ST-BIF 阈值判断
  + 神经元状态更新
  + 下一层需要的 P/N 打包
```

当前启用的重点融合包括：

- DyHT + ST-BIF producer + P/N pack。
- AA attention + after-attention ST-BIF + P/N pack。
- W4 `fc1` + ST-BIF + P/N pack。
- `fc2` 的精确稀疏 T4 路径，仅在实测有收益的位置启用。

这样可以同时减少 kernel 启动、中间浮点张量和全局显存读写。

### 3.3 原生 attention

QK 和 AV 不再拆成多段 PyTorch 运算，而是使用原生 CUDA attention 路径：

- INT8 Q/K/V。
- INT32 QK 和 AV 累加。
- 使用整数/有理数缩放保持结果一致。
- 与 attention 后的神经元更新和 P/N 打包继续融合。

实验中，bit-serial W3A2 BMMA attention 虽然数值正确，但在 RTX 4090 上反而慢约 1.57--1.63x，因此当前默认使用更快的 fused INT8 AA。这里体现了一个原则：**低 bit 不一定自动更快，最终以完整 kernel 实测为准。**

### 3.4 整段时间步 CUDA Graph

SNN Graph 固定录制：

```text
输入 D2D copy
  -> 状态清零
  -> 静态展开 T 个时间步
  -> 累积 logits
  -> 最终 argmax
```

这会消除每个时间步重复的 Python 调度和动态 CUDA launch 开销，同时固定工作区和缓存地址。

### 3.5 当前效果

在同一时段的 fusion on/off 受控 A/B 测试中，当前融合优化相对关闭融合的 native 路径：

| 时间步 | 融合前（ms） | 融合后（ms） | 加速比 |
|---|---:|---:|---:|
| T1 | 1.986 | 1.531 | 1.297x |
| T4 | 8.851 | 5.017 | 1.764x |
| T8 | 18.467 | 10.614 | 1.740x |

T1--T8 的几何平均加速为 **1.728x**。这部分收益是在已经使用 native 低比特算子的基础上，由进一步的算子融合带来的。

最终 clean SNN Graph 曲线已再次复现：

| 时间步 | 延迟（ms/图） |
|---|---:|
| T1 | 0.692 |
| T2 | 1.494 |
| T3 | 2.321 |
| T4 | 3.097 |
| T5 | 4.005 |
| T6 | 4.726 |
| T7 | 5.519 |
| T8 | 6.294 |

复现值与原始结果的最大偏差约为 1.84%。

## 4. QANN 与 SNN 的加速重点

| 项目 | QANN | SNN |
|---|---|---|
| 主要计算 | 单次 ANN forward | 多时间步、带神经元状态的 forward |
| 主要低比特格式 | W4A4 | W4A2，A2 使用 P/N bit plane |
| 最有效的当前优化 | FP16 + `torch.compile` | 原生低比特算子 + 神经元融合 + CUDA Graph |
| 自定义整数核现状 | raw Graph 下胜过 FP16，compile 下未胜出 | 已成为最终时间步 Graph 的核心路径 |
| 主要剩余瓶颈 | 激活打包、自定义 op 融合边界、未量化算子 | 其他 W4A2 线性层、FC1、attention 和状态更新 |

## 5. 公平比较时必须注意

1. **QANN 必须同优化等级比较。** 不能拿 raw W4A4 Graph 与 compiled-FP16 比，也不能把不同环境的点混成一条曲线。
2. **QANN 与 SNN 的计时边界不同。** QANN 是 forward-only；SNN Graph 包含输入拷贝、状态清零、`T` 个时间步、logits 累积和 argmax，因此两者的绝对延迟不应直接当作同协议横比。
3. **延迟与精度需要同时看。** 当前配对测试中，compiled FP16 为 78.30% Top-1，compiled W4A4 为 76.40%，W4A4 下降 1.90 个百分点。
4. **稀疏不等于一定更快。** 如果只是元素为零，却不能跳过完整计算 tile，稀疏判断本身可能比 dense 路径更贵。
5. **不要把不同阶段的加速比相乘。** native 低比特替代 PyTorch、fusion A/B 和最终 clean Graph 来自不同实验目的，只有同一受控协议内的比值才可直接引用。

## 6. 相关结果与代码

- QANN 当前 FP16 compile 复现：[fair_qann_baseline_reproduced_gpu5_torch240.json](../results/fair_qann_baseline_reproduced_gpu5_torch240.json)
- QANN 当前 FP16 compile 第二次复现：[fair_qann_baseline_reproduced_gpu5_torch240_r2.json](../results/fair_qann_baseline_reproduced_gpu5_torch240_r2.json)
- QANN W4A4 公平配对结果：[qann_w4a4_fair_compiled_imagenet1k_seed1701_gpu3.json](../results/qann_w4a4_fair_compiled_imagenet1k_seed1701_gpu3.json)
- SNN 最终曲线复现：[snn_final_optimized_reproduced_gpu2_t1_t8.json](../results/snn_final_optimized_reproduced_gpu2_t1_t8.json)
- 更完整的优化记录：[W4A4_SNN_OPTIMIZATION_REPORT_ZH.md](../../W4A4_SNN_OPTIMIZATION_REPORT_ZH.md)

## 7. 最简总结

```text
QANN:
PyTorch eager
  -> FP16
  -> CUDA Graph
  -> torch.compile
  -> 约 7.2x（当前复测，compiled FP16 相对 eager FP32）

QANN W4A4:
A4 在线量化/打包 + W4 离线打包 + INT4 Tensor Core
  -> raw Graph 比 FP16 快 1.18x
  -> 但 compile 后仍慢于 compiled FP16

SNN:
PyTorch 多时间步小算子
  -> W4A2 原生低比特计算
  -> attention/神经元/状态更新/P-N 打包融合
  -> 整段 T-step CUDA Graph
  -> fusion 受控 A/B 几何平均再加速 1.728x
```
