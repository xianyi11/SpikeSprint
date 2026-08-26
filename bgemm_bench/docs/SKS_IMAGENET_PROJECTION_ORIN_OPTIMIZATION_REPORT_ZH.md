# ImageNet ViT-B Projection：Orin W4A1 优化与实验报告

> 状态：实现、消融、五实例测试和回退验证均已完成  
> 目标 shape：`197×768×768`  
> 硬件：NVIDIA Jetson Orin，SM87，8 SM，25W  
> 日期：2026-08-25

## 1. 最终结论

本次为 ImageNet ViT-B Projection 新增了独立的 Orin 专用 W4A1 kernel，并完成 13 个 geometry、warp mapping、A-fragment reuse 和 pipeline 候选的同进程 ABBA 消融。

最终不是原计划预估的 `M64×N128` 胜出，而是 `M64×N64`：

- INT32 core-only 胜者：`M64×N64`、4 warp、2-stage。
- FP16 layer-complete 胜者：`M64×N64`、8 warp、2-stage。
- 所有候选在 5 套 SKS 矩阵上 exact，两个胜者分别通过 1000 次逐次同步 exact stress。
- 所有候选均为 0 stack、0 local-memory spill。
- 新 kernel 采用严格的 `M197×K768×N768`、positive binary、SM87 gate；其他输入回退原 kernel。

最重要的公平对比结果如下：

| 合同 | CUTLASS | Ours 胜者 | Ours/CUTLASS | 最大误差 |
|---|---:|---:|---:|---:|
| core-only，双方 INT32 | 18.730 us | 17.318 us | 1.079x | 0 |
| layer-complete，双方 FP16 scale/bias | 38.858 us | 22.702 us | 1.711x | 0 |

加速比定义为：

$$
S_{\mathrm{ours/CUTLASS}}
=\frac{T_{\mathrm{CUTLASS}}}{T_{\mathrm{ours}}}
$$

表中加速比采用每个 A/B/B/A quartet 内归一化后，再跨 5 套矩阵取中位数；由于 Orin 未锁频，这比跨候选直接比较裸微秒更可靠。

core-only 只比较 GEMM，因此说明 W4A1 kernel 本身已经超过当前 CUTLASS W4A4 约 7.9%。layer-complete 中 CUTLASS 是 INT4 GEMM 加一个独立 FP16 epilogue kernel，Ours 在一个 kernel 内完成 scale/bias 和 FP16 写回，因此端到端算子级优势扩大到 1.711x。两者必须分开报告。

## 2. 实验合同

### 2.1 core-only

双方均计算：

$$
C_{m,n}=\sum_{k=0}^{767}A_{m,k}W_{k,n}
$$

输入满足：

$$
A_{m,k}\in\{0,1\},\qquad W_{k,n}\in[-8,7]
$$

合同如下：

- activation 和 weight 均已预打包。
- 输出为预分配 INT32 `197×768`。
- packing、NPY I/O、H2D、JIT 和 allocation 不计时。
- CUTLASS 与 Ours 都只执行一次 GEMM launch。
- 输出逐元素必须与 reference 完全一致。

### 2.2 layer-complete

双方均完成：

$$
Y_{m,n}=\operatorname{FP16}
\left(C_{m,n}\cdot s_n+b_n\right)
$$

本次 SKS 主测采用单位 scale 和零 bias，以确保 FP16 输出仍可 exact 对照。合同如下：

- CUTLASS：signed W4A4 INT32 GEMM，加独立 FP16 scale/bias epilogue。
- Ours：signed W4A1 BMMA、scale/bias 和 FP16 half2 store 融合在一个 kernel。
- 两边输出均为预分配 FP16 `197×768`。
- allocation、packing 和数据传输不计时。

### 2.3 计时

| 项目 | 设定 |
|---|---|
| 数据 | SKS 的 5 套 ImageNet Projection binary 矩阵 |
| warmup | 20 次，并进行 500 ms 交错稳态预热 |
| 每个 timed block | 100 次 launch |
| ABBA | 每轮 CUTLASS/Ours/Ours/CUTLASS |
| ABBA rounds | 7 |
| 汇总 | quartet 加速比中位数，再跨 5 个 repeat 取中位数 |
| 正确性 | 每个候选计时前后 exact check |
| stress | 每个合同的胜者逐次同步 1000 次 |

## 3. 原实现的主要问题

### 3.1 非必要 shared-memory epilogue

原 `K=768`、`N=768` 路由强制使用 `transpose=true`。standalone Projection 先把 FP16 输出写到 shared memory，执行 CTA barrier，再搬到目标 global layout。该操作没有改变最终布局，属于冗余工作。

在新 kernel 的同 geometry 控制组中：

| 版本 | FP16 延迟 | 相对 CUTLASS | dynamic shared |
|---|---:|---:|---:|
| legacy shared epilogue | 31.074 us | 1.249x | 22 KiB |
| direct global epilogue | 29.381 us | 1.322x | 18 KiB |

仅删除 shared epilogue，延迟下降：

$$
\Delta T=31.074-29.381=1.693\ \mathrm{us}
$$

$$
S=\frac{31.074}{29.381}=1.058
$$

这一步带来约 5.45% 的延迟下降。

### 3.2 A fragment 在四个 W plane 间重复读取

W4 权重重构为：

$$
W=W_0+2W_1+4W_2-8W_3
$$

四个 weight plane 使用相同的 positive A。原通用循环在每个 weight plane 内重新读取 A fragment。新实现每个 K256 tile 只读取一次 A，并在四个 plane 间保留在寄存器中；plane 0 的系数为正一，所以直接用 BMMA accumulator seed running total。

FP16 `M32×N64` 控制组结果：

| 版本 | 延迟 | 相对 CUTLASS | registers/thread |
|---|---:|---:|---:|
| direct、无显式复用 | 29.381 us | 1.322x | 34 |
| direct、显式复用 | 24.500 us | 1.586x | 42 |

显式复用带来的变化为：

$$
\Delta T=29.381-24.500=4.880\ \mathrm{us}
$$

$$
S=\frac{29.381}{24.500}=1.199
$$

即约 16.61% 的独立延迟下降。寄存器从 34 增加到 42，但没有 spill；这个交换明显有利。

### 3.3 原 `M32` tile 对 W4 权重重用不足

原 grid 为：

$$
N_{\mathrm{CTA,M32N64}}
=\left\lceil\frac{197}{32}\right\rceil
\left\lceil\frac{768}{64}\right\rceil
=84
$$

把 M tile 增大到 64 后：

$$
N_{\mathrm{CTA,M64N64}}
=\left\lceil\frac{197}{64}\right\rceil
\left\lceil\frac{768}{64}\right\rceil
=48
$$

同一个 N64 weight tile 在 M 方向的 CTA 请求组数从 7 下降到 4。由于 W4 weight tile 远大于 A1 activation tile，优先增加 M 方向的 weight reuse，比先增加 N 方向的 activation reuse 更有效。

实测也支持这一点：

| geometry | 主要增加的复用 | FP16 相对 CUTLASS |
|---|---|---:|
| `M32×N128`、8 warp | A tile 复用 | 1.483x |
| `M64×N64`、8 warp | W tile 复用 | 1.711x |

## 4. 新 kernel 的实现

新增独立扩展，不修改已有融合 kernel 的 packed ABI：

- activation 继续使用现有 fragment-major A1 正极布局。
- weight 继续使用现有四个 signed W4 bit-plane 布局。
- K 维固定展开为三个 K256 tile。
- 采用 `cp.async` global-to-shared pipeline。
- 一个 temporary accumulator 在 weight plane 间复用。
- plane 0 直接 seed running total。
- INT32 和 FP16 使用两个独立 compile-time 输出合同。
- 所有 M tail store 均 predicate，最后 CTA 只写有效的 5 行。

每个 `M64×N64×K256` stage 的 shared memory 为：

$$
B_A=\frac{64\times256}{8}=2048\ \mathrm{B}
$$

$$
B_W=\frac{256\times64\times4}{8}=8192\ \mathrm{B}
$$

2-stage 总量为：

$$
B_{\mathrm{smem}}
=2\times(2048+8192)
=20480\ \mathrm{B}=20\ \mathrm{KiB}
$$

## 5. geometry 与 pipeline 消融

### 5.1 FP16 layer-complete 全部候选

| 候选 | CTA / warp | stages | us | 相对配对 CUTLASS |
|---|---|---:|---:|---:|
| legacy transpose | `M32×N64` / 8 | 2 | 31.074 | 1.249x |
| direct | `M32×N64` / 8 | 2 | 29.381 | 1.322x |
| A reuse | `M32×N64` / 8 | 2 | 24.500 | 1.586x |
| G1 | `M32×N64` / 4 | 2 | 25.962 | 1.494x |
| G2 | `M32×N128` / 8 | 2 | 26.185 | 1.483x |
| G3 | `M64×N64` / 8 | 2 | 22.702 | 1.711x |
| G3 no reuse | `M64×N64` / 8 | 2 | 28.996 | 1.342x |
| G3 stage3 | `M64×N64` / 8 | 3 | 22.838 | 1.703x |
| G3 4-warp | `M64×N64` / 4 | 2 | 23.530 | 1.651x |
| G4 | `M64×N128` / 4 | 2 | 23.948 | 1.623x |
| G4 stage3 | `M64×N128` / 4 | 3 | 26.658 | 1.460x |
| G4 8-warp M-major | `M64×N128` / 8 | 2 | 25.855 | 1.498x |
| G4 8-warp N-major | `M64×N128` / 8 | 2 | 25.278 | 1.537x |

G3 的 A reuse 对照非常明确：

$$
S_{\mathrm{reuse}}
=\frac{28.996}{22.702}
=1.277
$$

2-stage 也略快于 3-stage：

$$
S_{\mathrm{2stage/3stage}}
=\frac{22.838}{22.702}
\approx1.006
$$

三个 K256 tile 太短，第三个 stage 没有足够的稳定区间摊销额外 pipeline 管理；因此最终保留 2-stage。

### 5.2 core-only

| 候选 | INT32 us | 相对配对 CUTLASS |
|---|---:|---:|
| direct `M32×N64` | 27.476 | 0.685x |
| reuse `M32×N64` | 20.734 | 0.909x |
| G3 `M64×N64`、8 warp | 19.069 | 0.979x |
| G3 `M64×N64`、4 warp | 17.318 | 1.079x |
| G4 `M64×N128`、4 warp | 19.382 | 0.977x |

core-only 没有 FP16 scale/bias/store 工作，4-warp G3 用更少线程和更大的 warp tile 获得更好的 instruction-level parallelism。layer-complete 中 8-warp G3 则能用更多线程完成 scale/bias 和输出写回，并把寄存器降到 54，所以两个合同的最优 warp 数不同。

## 6. 为什么 G3 胜过原计划的 G4

资源如下：

| 候选 | threads | regs/thread | smem/CTA | CTA/SM | grid | wave 估算 |
|---|---:|---:|---:|---:|---:|---:|
| G3 FP16 | 256 | 54 | 20 KiB | 4 | 48 | 2 |
| G3 INT32 4-warp | 128 | 109 | 20 KiB | 4 | 48 | 2 |
| G4 FP16 | 128 | 152 | 36 KiB | 3 | 24 | 1 |
| G4 FP16 stage3 | 128 | 147 | 54 KiB | 2 | 24 | 2 |

G4 达到了计划中的 24 CTA 和 3 CTA/SM，也没有 spill，但每个 warp 要保留更大的 `M32×N64` 输出 tile，寄存器达到 152。它只有 4 warp/CTA，在短 kernel 上可调度 warp 数不足，抵消了单 wave 和更低 tile 流量的优势。

G3 的优点是：

1. M64 已经把最重要的 weight 重用问题解决。
2. 54 registers/thread，资源允许 4 CTA/SM。
3. 8 warp/CTA 给 Orin 更多 eligible warp 隐藏 BMMA 依赖与 shared-memory latency。
4. 48 CTA 形成两波，尾部仍有足够 CTA 分散到 8 个 SM。
5. N64 避免了 G4 为 N128 warp tile 付出的 accumulator live-range 成本。

因此“大 CTA、最少 wave”不是唯一目标；对只有三个 K256 tile 的 Projection，warp-level latency hiding 比进一步减少 CTA 数更重要。

## 7. 资源与正确性

### 7.1 静态资源

| kernel | regs/thread | dynamic smem | local bytes/thread | active CTA/SM |
|---|---:|---:|---:|---:|
| FP16 G3 8-warp | 54 | 20 KiB | 0 | 4 |
| INT32 G3 4-warp | 109 | 20 KiB | 0 | 4 |
| FP16 G4 4-warp | 152 | 36 KiB | 0 | 3 |
| FP16 G4 3-stage | 147 | 54 KiB | 0 | 2 |

`ptxas` 对所有实例均报告：

```text
0 bytes stack frame
0 bytes spill stores
0 bytes spill loads
```

Nsight Compute 在本机仍然报权限不足，所以本报告不虚构 L2 sector、tensor-pipe utilization 或 stall counter。资源数字来自 `cudaFuncGetAttributes`、CUDA occupancy API 和 `ptxas`；最终延迟来自 CUDA Events。

### 7.2 正确性

| 检查 | 结果 |
|---|---|
| 新 Projection 专项测试 | 28/28 通过 |
| 既有 W4A1 回归 | 8/8 通过 |
| 13 个候选、5 个 SKS repeat、计时前后 | 全部 exact |
| INT32 winner 1000 次逐次同步 | 最大误差 0 |
| FP16 winner 1000 次逐次同步 | 最大误差 0 |
| stack/local spill | 全部为 0 |

数值门禁为：

$$
E_{\max}
=\max_{m,n}
\left|C^{\mathrm{kernel}}_{m,n}-C^{\mathrm{ref}}_{m,n}\right|
=0
$$

## 8. 四个 ImageNet linear 回归

使用 `BGEMM_PROJECTION_W4A1_VARIANT=AUTO` 运行 CUTLASS/Ours ImageNet 四层回归。该表沿用原四方报告的 algorithm-complete 口径：CUTLASS 是 INT32，Ours 是 FP16，因此只用来检查路由和其他三层回归，不作为公平 headline。

binary 五实例中位数：

| 算子 | CUTLASS | Ours | Ours route |
|---|---:|---:|---|
| Projection | 21.734 us | 30.183 us | Orin G3 FP16，预分配输出 |
| QKV | 54.122 us | 77.492 us | 原 W4A1 路由 |
| FC1 | 69.189 us | 88.351 us | 原 W4A1 路由 |
| FC2 | 43.964 us | 76.335 us | 原 W4A1 路由 |
| 四层合计 | 189.009 us | 272.361 us | - |

相对旧报告中 Ours binary 四层合计 `319.455 us`，当前回归为 `272.361 us`。由于两次运行未锁频，不能把两份绝对时间直接当作正式 ABBA 加速，但 QKV/FC1/FC2 保持在原波动范围内，说明新 dispatch 没有泄漏到其他 shape。

ternary 仍走旧 W4A2，未使用本次 W4A1 specialization；不能用 binary 的 1.711x 代表 ternary。

## 9. 端到端 S12.1 回退验证

真实 S12.1 模型中的 Projection 走融合 residual/ST-BIF endpoint，不调用 standalone W4A1 API。本次 kernel 因此没有直接替换 CUDA Graph 内的 Projection。严格 dispatch 的正确行为是保持旧融合 kernel，而不是拆掉融合强行调用新 standalone kernel。

为了验证这一点，分别以 `OFF` 和 `AUTO` 启动单模型进程，运行相同 10 张 ImageNet、固定 T1 到 T8：

| 项目 | OFF | AUTO |
|---|---:|---:|
| T1 median | 7.318117 ms | 7.302023 ms |
| T8 median | 50.095264 ms | 50.176002 ms |
| logits shape | `10×8×1000` | `10×8×1000` |
| 最大 logit 误差 | - | 0 |
| prediction agreement | - | 100% |

两次是独立进程、每点只有 10 轮，延迟差属于未锁频噪声，不构成端到端加速结论。重要证据是 logits 完全一致，且 fused endpoint 没有误入 standalone route。

要把这次 kernel-level 优势转化为 S12.1 端到端收益，下一阶段需要把 G3 mainloop 移植进现有 fused residual/ST-BIF endpoint，并保留 CUDA Graph 固定地址 workspace。不能先物化 FP16 输出再增加一个 endpoint kernel，否则很可能把约十几微秒的 GEMM 收益重新消耗在中间写回和额外 launch 上。

## 10. 容量安全

正式五实例 ablation：

| 项目 | 值 |
|---|---:|
| CUDA total | 7.99 GB |
| 最终 CUDA free | 3.93 GB |
| PyTorch reserved | 28 MiB |
| Linux MemAvailable，开始 | 3973 MiB |
| Linux MemAvailable，结束 | 3753 MiB |

端到端单模型 CUDA Graph：

| 阶段 | 最低观测值 |
|---|---:|
| capture 后 Linux MemAvailable | 约 2798 MiB |
| capture 后 PyTorch reserved | 590 MiB |

整个过程使用 `MAX_JOBS=1`，候选串行构建，五套矩阵逐实例加载；没有同时驻留两个完整模型，也没有发生 OOM。

## 11. 路由与使用方式

默认保持旧生产路由。显式启用自动选择：

```bash
export BGEMM_PROJECTION_W4A1_VARIANT=AUTO
```

`AUTO` 只在以下条件全部满足时选择 FP16 G3：

```text
rows == 197
in_features == 768
out_features == 768
polarity == positive
weight_bits == 4
compute_capability == 8.7
```

关闭：

```bash
export BGEMM_PROJECTION_W4A1_VARIANT=OFF
```

也可显式指定消融候选，例如：

```bash
export BGEMM_PROJECTION_W4A1_VARIANT=g4_m64n128_w4
```

对于 kernel benchmark，推荐直接使用 `projection_w4a1.linear_out` 或 `projection_w4a1.gemm_out` 的预分配输出接口，避免把 Python allocation 和通用 API 检查计入 kernel 延迟。

## 12. 复现命令

环境：

```bash
cd /home/icrg/spikesprint_orin_20260815/bgemm_bench
export PATH=/home/icrg/spikesprint_orin_20260815/.venv/bin:/usr/local/cuda-12.6/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.6
export TORCH_CUDA_ARCH_LIST=8.7
export MAX_JOBS=1
```

专项测试：

```bash
python -m pytest -q tests/test_projection_w4a1.py
python -m pytest -q tests/test_native_w4.py -k w4a1
```

正式五实例 ABBA：

```bash
python scripts/benchmark_projection_orin.py \
  --output results/projection_orin_ablation.json
```

ImageNet 四 linear 回归：

```bash
BGEMM_PROJECTION_W4A1_VARIANT=AUTO \
python scripts/benchmark_sks_four_kernels.py \
  --backends cutlass ours \
  --workloads imagenet_vit_base_projection imagenet_vit_base_qkv \
              imagenet_vit_base_fc1 imagenet_vit_base_fc2 \
  --warmup 20 --stabilization-ms 500 \
  --iterations 100 --batches 7 \
  --output results/projection_orin_imagenet_four_linear_regression_v2.json
```

## 13. 主要文件

| 文件 | 内容 |
|---|---|
| `torch_extension/projection_w4a1_kernel.cu` | 13 个 compile-time kernel 候选、launch 和资源查询 |
| `torch_extension/projection_w4a1.cpp` | PyTorch C++ binding |
| `torch_extension/projection_w4a1.py` | 预分配 API、严格合同和生产胜者 |
| `torch_extension/native_w4_bgemm.py` | 可选 `AUTO` dispatch 与 fallback |
| `scripts/benchmark_projection_orin.py` | 五实例 ABBA、资源记录和 1000 次 stress |
| `tests/test_projection_w4a1.py` | exact、resource gate 和 dispatch 测试 |
| `results/projection_orin_ablation.json` | 正式逐 batch 原始结果 |
| `results/projection_orin_imagenet_four_linear_regression_v2.json` | 四 linear 回归 |
| `results/projection_orin_e2e_guard/` | OFF/AUTO 端到端回退结果与 logits |

## 14. 最终判断

这次实验已经解决 Projection 的 kernel-level 核心问题：在完全相同的 INT32 数学合同下，Ours W4A1 达到 CUTLASS W4A4 的 1.079x；包含完整 FP16 epilogue 后达到 1.711x。收益主要来自 A-fragment 四 plane 复用和 M64 weight reuse，而不是盲目追求最少 CTA。

本次结果还给出一个重要边界：standalone kernel 优化不能自动等价为 S12.1 端到端优化。当前模型保留融合 endpoint fallback 是正确选择；下一阶段应在 fused endpoint 内复用 G3 mainloop，随后重新做同进程双 CUDA Graph ABBA，才能给出新的 ImageNet 端到端加速结论。
