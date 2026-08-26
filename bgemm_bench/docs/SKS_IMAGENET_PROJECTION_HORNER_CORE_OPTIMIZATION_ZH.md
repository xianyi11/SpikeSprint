# ImageNet Projection Orin Core-only Horner 优化报告

## 1. 优化目标与统计口径

本轮只优化 ImageNet ViT-B Projection：

$$
M=197,\qquad K=768,\qquad N=768
$$

正式 core-only 契约为：

- 输入为预打包 binary A1 和 signed W4；
- 输出为完整的 $$197\times768$$ INT32 矩阵；
- 不统计 packing、tensor allocation、FP16 scale/bias epilogue；
- CUTLASS 和 Ours 都直接调用预分配输出的 C++/CUDA binding；
- 使用同一进程 CUDA Event 和 ABBA 配对计时。

不能把 Python dataclass 检查计入 kernel-level 时间。Orin 上一次 Python wrapper 调用可占数微秒，会严重污染约 $$15\ \mu s$$ 的 kernel。本轮 benchmark 已改为直接调用扩展的 C++ entry。

## 2. 单 accumulator Horner 计算

令四个 W4 bit-plane 在整个 K768 上的 BMMA 累加结果为：

$$
P_b=\sum_{k=0}^{2}\operatorname{BMMA}(A_k,W_{b,k})
$$

signed W4 的直接表达为：

$$
C=P_0+2P_1+4P_2-8P_3
$$

新 kernel 使用 Horner 形式：

$$
C=\left(\left(-2P_3+P_2\right)\times2+P_1\right)\times2+P_0
$$

执行顺序为：

```text
C  = BMMA-sum(A, W3)
C *= -2
C += BMMA-sum(A, W2)
C *=  2
C += BMMA-sum(A, W1)
C *=  2
C += BMMA-sum(A, W0)
```

BMMA 的 accumulator 输入允许直接执行：

$$
D=C+\operatorname{popc}(A\land B)
$$

因此始终只保留一套 INT32 accumulator。旧实现每个 K256 后进行三次 bit-plane 加权，新实现只在完整 plane 结束时缩放一次：

$$
9\ \text{次加权/输出元素}\rightarrow3\ \text{次加权/输出元素}
$$

## 3. CTA 与流水设计

最终候选 `g5_m128n64_horner_m4n2` 使用：

$$
\text{CTA}=M128\times N64
$$

$$
\text{warp}=M32\times N32
$$

$$
8\ \text{warps}=256\ \text{threads}
$$

三个 K256 stage 在计算前全部放入 shared memory：

$$
\operatorname{prefetch}(K_0,K_1,K_2)
\rightarrow\operatorname{wait}
\rightarrow\operatorname{barrier}
\rightarrow\operatorname{compute}
$$

所以整个 kernel 主循环只需要一次 CTA barrier。三个 K tile 的 A fragment 被一次性加载到寄存器，并在四个 W plane 间复用。

将 CTA_M 从64增大到128后，grid 从：

$$
12\times4=48\ \text{CTA}
$$

减少为：

$$
12\times2=24\ \text{CTA}
$$

完整 W4 weight 的 CTA 级重复载入由4遍降为2遍。

## 4. 编译资源和 SASS

| Variant | CTA | Threads | Registers/thread | Dynamic shared | CTA/SM | Grid | Spill |
|---|---:|---:|---:|---:|---:|---:|---:|
| G3 旧版本 | $$64\times64$$ | 128 | 109 | 20 KiB | 4 | 48 | 0 |
| G5 Horner | $$128\times64$$ | 256 | 77 | 36 KiB | 3 | 24 | 0 |
| G6 Horner | $$128\times64$$ | 256 | 108 | 36 KiB | 2 | 24 | 0 |

G5 与旧 G3 的静态 SASS 主体对比：

| 指标 | G3 | G5 Horner |
|---|---:|---:|
| BMMA | 96 | 96 |
| `BAR.SYNC` | 6 | 1 |
| 静态 SASS 指令 | 848 | 488 |

BMMA 数量没有变化，说明结果不是通过减少数学工作量获得。收益来自：

- bit-plane 加权从每个 K tile 延迟到每个完整 plane；
- barrier 从6次下降到1次；
- weight CTA 级重复载入减半；
- 寄存器从109下降到77，并维持零 spill。

静态 SASS 数量下降：

$$
1-\frac{488}{848}=42.45\%
$$

静态指令数不能直接等价于执行周期，但能够验证 Horner 改写确实删除了大量非 BMMA 指令。

## 5. 实验配置

- Device：NVIDIA Jetson Orin Nano，SM87，8 SM；
- Power mode：25 W；
- PyTorch：2.5.0a0，CUDA 12.6；
- SKS repeat：5；
- warmup：20；
- stabilization：1000 ms；
- 每个 timing block：200次；
- ABBA round：9；
- winner exact stress：1000次同步重放。

`jetson_clocks` 需要 root，当前未锁频。因此最终 winner 按每个 repeat 内的配对 CUTLASS 加速比中位数选择，而不是跨时段的孤立绝对延迟。

## 6. Core-only 实验结果

| Repeat | CUTLASS | G5 Horner | Speed-up |
|---:|---:|---:|---:|
| 0 | $$18.634\ \mu s$$ | $$14.848\ \mu s$$ | $$1.2536\times$$ |
| 1 | $$19.075\ \mu s$$ | $$14.890\ \mu s$$ | $$1.2807\times$$ |
| 2 | $$18.438\ \mu s$$ | $$14.738\ \mu s$$ | $$1.2511\times$$ |
| 3 | $$18.966\ \mu s$$ | $$14.627\ \mu s$$ | $$1.2968\times$$ |
| 4 | $$18.622\ \mu s$$ | $$14.755\ \mu s$$ | $$1.2625\times$$ |

跨5个 repeat 的正式汇总：

| Kernel | Median latency | Median paired speed-up vs CUTLASS |
|---|---:|---:|
| G3 旧版本 | $$17.262\ \mu s$$ | $$1.0969\times$$ |
| G5 Horner | $$14.755\ \mu s$$ | $$1.2625\times$$ |
| G6 Horner | $$17.018\ \mu s$$ | $$1.0981\times$$ |

G5 相对旧 G3 的 kernel 内部提升为：

$$
\frac{17.262}{14.755}=1.1699\times
$$

延迟下降：

$$
1-\frac{14.755}{17.262}=14.52\%
$$

G6 的 warp tile 为 $$M64\times N16$$。它需要108 registers/thread，只能达到2 CTA/SM，且 N 向并行较弱，因此没有获得 G5 的收益。

## 7. 正确性与容量安全

- 两个新 variant 的 INT32 和 FP16 输出都与参考结果逐元素完全一致；
- 五个 SKS repeat 在计时前后最大误差均为0；
- G5 winner 额外同步重放1000次，最大误差为0；
- ptxas 报告两个 variant 均无 stack、spill load 或 spill store；
- benchmark 最终仅占用约13 MiB CUDA allocated memory和30 MiB reserved memory。

Orin 上不再触发基础 packing 扩展的 JIT 重编译。benchmark 新增 `--prebuilt-extension-root`，直接加载已有二进制，避免通用 CUDA 模板编译占满系统内存。

## 8. 结论

本轮在不改变 dense W4A1 到 INT32 的 core-only 数学契约、不融合 epilogue、也不减少 BMMA 数量的情况下，将正式加速从：

$$
1.0969\times\rightarrow1.2625\times
$$

核心原因不是“四套 accumulator”，而是单 accumulator Horner 顺序、一次 barrier、M128 CTA weight reuse，以及更低的寄存器压力。

正式原始结果保存在：

`results/projection_orin_horner_core_abba_v2.json`
