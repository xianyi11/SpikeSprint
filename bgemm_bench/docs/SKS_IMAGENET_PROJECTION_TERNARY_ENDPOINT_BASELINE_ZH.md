# Orin ImageNet Projection Ternary 端到端 Kernel 基线

## 1. 结论

本轮先固定正确的端到端 ternary 基线，不引入新的 tile、补码恒等式或稀疏
优化。生产路径使用现有成熟的 P/N 双 accumulator 主循环，并把以下操作融合为
一个 CUDA kernel：

1. `M197 x K768 x N768` signed ternary W4A2 Projection；
2. FP16 activation/weight scale 与 bias；
3. residual add；
4. endpoint DyHT/ST-BIF 状态更新；
5. 直接生成下一层消费的 packed positive/negative planes。

连续四个 timestep 的 `residual_output`、`cumulative_input`、`tracer`、
`positive` 和 `negative` 均与“普通 W4A2 linear + 独立 endpoint producer”逐 bit
一致。五个随机重复共检查 20 个 timestep、100 个字段，最大误差全部为 0。

端到端 fused kernel 的正式中位延迟为：

| timestep 分支 | 等价 unfused 两-kernel流水线 | fused 单 kernel | 节省 | 配对加速 |
|---|---:|---:|---:|---:|
| T1 init，有 half bias | 181.328 us | **125.764 us** | 55.811 us | **1.4386x** |
| T2 early steady，有 half bias | 181.333 us | **126.337 us** | 55.804 us | **1.4399x** |
| T3+ late steady，无 bias | 176.046 us | **119.968 us** | 56.859 us | **1.4736x** |

这里的结果是 Projection endpoint 的完整 kernel 边界，不是此前只输出 INT32 的
core-only 数据；二者不能直接比较。

## 2. 本轮实现边界

### 2.1 输入与输出

输入：

- 预打包 ternary activation：positive plane $$P$$ 和 negative plane $$N$$；
- 四个 signed W4 bit-plane；
- FP16 scale、可选 bias、residual；
- endpoint 累计状态和 INT8 tracer。

输出：

- residual dense output，供后续 skip connection 使用；
- 更新后的 cumulative state 和 tracer；
- 下一层直接消费的 packed $$P/N$$，不物化 dense Projection 中间张量。

### 2.2 双 accumulator 主循环

对每一个 W4 bit-plane $$b$$，kernel 保留互相独立的正、负 BMMA 依赖链：

$$
C_b^+ \mathrel{+}= \operatorname{BMMA}(P,W_b)
$$

$$
C_b^- \mathrel{+}= \operatorname{BMMA}(N,W_b)
$$

最后按照 signed W4 系数合并：

$$
C=\sum_{b=0}^{3}c_b\left(C_b^+-C_b^-\right),
\qquad c_b\in\{1,2,4,-8\}.
$$

这两套 accumulator 提供 P/N 两条独立 BMMA 链。此前实验性的 complement-Horner
core-only 单 accumulator 路径没有接入这里，也不作为本轮端到端实现。

当前生产几何保持：

| 项目 | 配置 |
|---|---|
| CTA tile | M32 x N64 |
| K pipeline | K256，固定 K768 |
| activation | signed ternary P/N |
| weight | signed W4，4 bit-planes |
| A fragment | 跨 4 个 W plane 复用 |
| endpoint | scale/bias、residual、state、P/N pack 全融合 |

## 3. 正确性方法

参考流水线为：

$$
\text{packed ternary}
\xrightarrow{\text{W4A2 linear}}
\text{FP16 dense Projection}
\xrightarrow{\text{endpoint producer}}
\text{residual/state/packed P/N}.
$$

候选流水线为：

$$
\text{packed ternary}
\xrightarrow{\text{one fused CUDA kernel}}
\text{residual/state/packed P/N}.
$$

每个随机实例顺序执行 T1 至 T4，因而不仅检查单次 GEMM，也检查跨 timestep 的
持久状态。T1/T2 传入模型真实的 half-bias 合同，T3/T4 使用无 bias 分支。每一步
都将 P/N padding 清零后再比较，避免未定义 padding 掩盖语义差异。

| 检查项 | 结果 |
|---|---:|
| 随机实例 | 5 |
| 连续 timestep / 实例 | 4 |
| 比较字段 / timestep | 5 |
| 最大绝对误差 | **0** |
| 全部逐 bit 一致 | **是** |

## 4. Benchmark 口径

- 硬件：NVIDIA Jetson Orin Nano，SM87，8 SM；
- 功耗模式：25 W；
- PyTorch：`2.5.0a0+872d972e41.nv24.08`；
- CUDA：12.6；
- 5 个随机矩阵实例；
- 每个实例、每个分支进行 500 ms 交错稳定；
- 每个计时块 200 次调用，每个实例 9 组 ABBA quartet；
- 使用同进程 CUDA Events；
- packing、权重预处理、Python 校验和输出分配不计入 GPU kernel 延迟；
- unfused 基线包含两个必要 CUDA kernel，fused 候选包含一个 CUDA kernel。

正式测试期间 GPU 温度从 51.3 摄氏度上升到 53.9 摄氏度。进程内 PyTorch 峰后
仅保留约 16 MiB cache，没有触发 JIT 编译，也没有出现系统内存压力。

五个实例的 fused 中位数范围如下：

| 分支 | 最小 | 最大 | 跨实例跨度 |
|---|---:|---:|---:|
| T1 | 123.366 us | 127.388 us | 4.022 us |
| T2 | 124.354 us | 127.017 us | 2.663 us |
| T3+ | 118.737 us | 120.347 us | 1.609 us |

## 5. 对 8-timestep ViT-B Projection 池的静态折算

S12/S12.1 使用 8 个 timestep。每个 timestep 有 12 个 transformer block，因此
只对 Projection endpoint kernel 池进行静态折算：

$$
T_{\mathrm{projection\ pool}}
=12\left(t_1+t_2+6t_{3+}\right).
$$

| 路径 | 12 block x 8 timestep Projection endpoint 总时间 |
|---|---:|
| unfused 两-kernel流水线 | 17.027 ms |
| fused 单 kernel | **11.663 ms** |
| 节省 | **5.364 ms** |
| kernel 池加速 | **1.4600x** |

这是由单 kernel 中位数得到的 Projection 池静态估算，不是完整 ImageNet 网络的
实测端到端延迟；不能把 5.364 ms 直接当成最终网络一定获得的净收益。

## 6. 产物

- 实现：`torch_extension/w5a1_bgemm_kernel.cu` 中
  `launch_w4a2_endpoint_stbif`；
- Python API：`torch_extension/native_w4_bgemm.py` 中
  `w4a2_linear_packed_endpoint_stbif`；
- 新增 benchmark：`scripts/benchmark_projection_ternary_endpoint_orin.py`；
- 正式原始结果：`results/projection_orin_ternary_endpoint_abba_v1.json`；
- smoke 结果：`results/projection_orin_ternary_endpoint_smoke.json`。

本文件只固定实现、正确性和基线结果。下一轮优化应以该 fused 单 kernel 的
`125.764 / 126.337 / 119.968 us` 为唯一端到端基线，不能继续用 core-only
INT32 时间替代。
