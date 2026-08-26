# S10.5：W4A2 Linear M32N32 与 Split-K 优化记录

## 1. 结论

本次按《W4A2 Linear M32N32 与 Split-K 优化实现任务》完成了以下实验旁路：

- ordinary dense W4A2 的 `M32N32`；
- FC2 `M32N64 + Split-K=2`；
- FC2 `M32N64 + Split-K=4`；
- FC2 `M32N32 + Split-K=2`。

所有路径均为环境变量显式启用，未设置变量时仍进入原 S10.4 / S10 production dispatch。实验结果是：

> M32N32 在独立 ordinary W4A2 kernel 上只有很小的收益；Split-K 明确负优化；在完整 S10.4 图上，S10.5 没有端到端 latency 下降。

因此 S10.5 保留为实验性消融实现，不替换 production M32N64。

## 2. 实现范围

新增统一选择器：

```bash
unset BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT  # baseline
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=M32N32
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=SPLITK2
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=SPLITK4
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=M32N32_SPLITK2
```

非法字符串与空字符串均回退到 baseline。编译时使用：

```text
BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
```

新路径只覆盖：

```text
W4 + dense + ordinary linear + M197 + N768
```

其中 M32N32 支持 `K768` 和 `K3072`；Split-K 只支持 FC2 `K3072`。以下 production 路径没有改动：

```text
QKV fused
FC1 fused
projection endpoint fused
FC2 next-norm1 endpoint fused
S10/S10.1/S10.4 state 与 epilogue specialization
```

## 3. M32N32 实现

M32N32 复用现有：

```cpp
Wna2FusedGeometry<32, 32>
```

对应资源几何为：

```text
WM=2, WN=4, MT=1, NT=1
8 warps / CTA
```

weight 继续使用 N64 packed layout。kernel 根据 logical `global_n8` 计算：

```text
global_n64 = global_n8 >> 3
n8_in_n64 = global_n8 & 7
```

因此相邻两个 N32 CTA 可以分别读取同一个 packed N64 block 的上下半部分，不需要重新 pack weight。

M32N32 保留了：

```text
dual P/N accumulator
K256 double-buffer pipeline
S7.5 activation-fragment four-plane reuse
```

同时强制关闭 `S101_FIXED_NPAD`、transpose 与 fused endpoint。

## 4. Split-K 实现

Split-K 没有修改现有 `wna2_fused_linear_kernel`，而是新增独立 partial kernel。FC2 有：

$$
3072 / 256 = 12
$$

个 K256 tile。

Split-K=2 时每个 CTA 计算 6 个 tile；Split-K=4 时每个 CTA 计算 3 个 tile。kernel 使用 `grid.z` 作为 split id，并严格区分：

```text
global K256 tile = split_begin + local_tile
shared stage     = local_tile & 1
```

partial kernel 只写 INT32 workspace：

$$
\text{workspace shape}=[\text{SPLIT\_K}, M, N_{pad}]
$$

随后独立 epilogue 先完成：

$$
a_{m,n}=\sum_s a^{(s)}_{m,n}
$$

再执行一次 scale 与 bias：

$$
y_{m,n}=a_{m,n}\cdot s_a\cdot s_{w,n}+b_n
$$

因此不会重复加 bias。

## 5. 正确性

测试 shape：

```text
Projection: M197 N768 K768
FC2:       M197 N768 K3072
```

使用随机 ternary activation、随机 signed W4 weight、FP16 scale/bias。全部候选相对 baseline 的结果为：

| Variant | K768 max error | K3072 max error | NaN/Inf |
|---|---:|---:|---:|
| M32N32 | 0 | 0 | 否 |
| Split-K2 | 0 | 0 | 否 |
| M32N32 Split-K2 | 0 | 0 | 否 |
| Split-K4 | 0 | 0 | 否 |

这里的 `max error=0` 表示 FP16 输出逐元素 bit-exact。

完整网络使用 100 张 ImageNet 图片验证 T1-T8：

```text
maximum_absolute_logit_error = 0
mean_absolute_logit_error    = 0
prediction_agreement         = 100%
top-1 change                 = 0 pp
```

Compute Sanitizer memcheck 覆盖两个 shape 和全部 variant，结果：

```text
ERROR SUMMARY: 0 errors
```

## 6. 单算子 latency

设备为 RTX 4090，`warmup=200`、`repeats=1000`，表中使用中位数。Python API latency 包含 output tensor 创建；Split-K 还包含 workspace 创建、partial kernel 与 reduction epilogue。

### 6.1 Projection，M197 N768 K768

Split-K variant 对 K768 按设计回退 baseline，因此只有 M32N32 是有效候选。

| Variant | CTA | Total latency | Speedup |
|---|---:|---:|---:|
| M32N64 baseline | 84 | 19.456 us | 1.000x |
| M32N32 | 168 | 18.432 us | 1.056x |

M32N32 减少约 `1.024 us`，说明 K768 ordinary projection 在独立测试中确实受到一定 grid parallelism 限制。

### 6.2 FC2，M197 N768 K3072

| Variant | CTA | Partial/GEMM + reduction total | Speedup |
|---|---:|---:|---:|
| M32N64 baseline | 84 | 19.552 us | 1.000x |
| M32N32 | 168 | 19.424 us | 1.007x |
| M32N64 Split-K2 | 168 | 21.504 us | 0.909x |
| M32N32 Split-K2 | 336 | 21.504 us | 0.909x |
| M32N64 Split-K4 | 336 | 21.504 us | 0.909x |

表中的 CTA 定义为 partial GEMM CTA 数；Split-K 另有一个 reduction/epilogue grid，不计入该列。当前事件计时封装了两次 launch，因此没有把 GEMM 与 reduction 的时间强行拆成无法独立同步的伪精确数字，而是报告可复现的总时间。

FC2 M32N32 只减少约 `0.128 us`，约 `0.65%`。额外 CTA 没有转化为明显收益，说明该 kernel 已不主要受 grid 数量限制。

Nsight Compute 对 FC2 baseline 与 M32N32 的同类 kernel 采样如下（各取两次采样的代表值）：

| Metric | M32N64 | M32N32 | 变化 |
|---|---:|---:|---:|
| CTA | 84 | 168 | 2x |
| Achieved occupancy | 16.8% | 21.5%–21.8% | 上升约 4.9 pp |
| SM throughput | 23.0% | 23.5%–24.3% | 小幅上升 |
| IMMA/BMMA active | 23.0% | 23.5%–24.3% | 小幅上升 |
| DRAM throughput | 17.1%–17.7% | 18.0% | 基本持平 |
| L2 throughput | 31.5%–32.3% | 38.3% | 上升 |
| L1 throughput | 14.4% | 19.3%–20.0% | 上升 |
| Long scoreboard | 8.4% | 6.5%–6.7% | 改善 |
| Short scoreboard | 4.6% | 13.1%–13.2% | 明显恶化 |
| Barrier stall | 14.5%–14.7% | 24.6%–25.2% | 明显恶化 |
| Eligible warps/cycle | 0.36–0.38 | 0.38–0.39 | 几乎不变 |

M32N32 的确提高了 resident warp 数量和 cache/SM activity，但一个 N64 output tile 被拆成两个 N32 CTA 后，activation stage 被重复读取，CTA barrier/pipeline 管理也翻倍。新增并行度主要被 `barrier` 和 `short scoreboard` 吞掉，所以 FC2 latency 只改善约 0.7%。

Split-K 比 baseline 增加约 `1.952 us`，即慢 `9.1%`。新增代价包括：

- 1.21 MB（Split-K2）或 2.42 MB（Split-K4）INT32 partial workspace；
- partial global store；
- reduction global load；
- 第二个 epilogue kernel launch；
- PyTorch workspace tensor 创建。

缩短每个 CTA 的 K mainloop 无法抵消这些开销。

## 7. 端到端 S10.4 对比

协议：同进程、两张 CUDA Graph、同一 checkpoint 与输入顺序，`warmup=50`、每个 horizon `500` 次，使用中位数；accuracy 使用 100 张 ImageNet 图片。下表是 baseline-first capture 顺序：

| Timestep | S10.4 | S10.5 M32N32 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| T1 | 0.403480 ms | 0.404472 ms | -0.992 us | -0.246% |
| T2 | 0.851001 ms | 0.851927 ms | -0.926 us | -0.109% |
| T3 | 1.313354 ms | 1.315222 ms | -1.868 us | -0.142% |
| T4 | 1.774876 ms | 1.777530 ms | -2.654 us | -0.150% |
| T5 | 2.238071 ms | 2.240985 ms | -2.914 us | -0.130% |
| T6 | 2.701370 ms | 2.704560 ms | -3.190 us | -0.118% |
| T7 | 3.163644 ms | 3.167885 ms | -4.241 us | -0.134% |
| T8 | 3.628091 ms | 3.632712 ms | -4.621 us | -0.127% |

负的 `Saved` 表示 S10.5 更慢。当前结果不支持 production 切换。

为了排除 capture 顺序偏差，又运行了 candidate-first reverse：

| Timestep | S10.4 | S10.5 M32N32 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| T1 | 0.388048 ms | 0.386496 ms | +1.552 us | +0.400% |
| T2 | 0.854995 ms | 0.852431 ms | +2.564 us | +0.300% |
| T4 | 1.782925 ms | 1.779440 ms | +3.485 us | +0.195% |
| T8 | 3.640346 ms | 3.636761 ms | +3.585 us | +0.098% |

forward 与 reverse 的符号相反，且绝对变化都只有约 `0.1%–0.25%`。因此严谨结论是：

> M32N32 的端到端变化低于当前协议的稳定判定范围，不能宣称有端到端加速，也不能把 forward 的小幅负值解释为确定 regression。

另测 Split-K2 端到端（`warmup=20`、每 horizon 200 次）则出现随 timestep 近似累积的稳定负优化：

```text
T1: -0.816 us
T2: -2.919 us
T4: -4.062 us
T8: -11.437 us
```

这与 FC2 microbenchmark 的负向结论一致，所以 Split-K2 可以直接拒绝。

## 8. 为什么单算子略快，端到端却没有收益

根本原因是优化覆盖面，而不是 M32N32 数值或地址错误。

完整 S10.4 已经启用：

```text
QKV + ST-BIF fusion
FC1 + ST-BIF fusion
projection + residual + norm2 ST-BIF + pack fusion
FC2 + next-block norm1 ST-BIF + pack fusion
```

任务清单又明确规定 M32N32/Split-K 第一版只能进入 ordinary dense linear，不能进入以上 fused specialization。因此独立 microbenchmark 中的 projection/FC2 ordinary kernel 收益，并不能直接覆盖 S10.4 图中的 fused 大头。

Nsight Systems trace 也确认 M32N32 确实命中了少量 ordinary FC2：同一 trace 中 N64 版本均值约 `6.87 us`，N32 版本约 `6.37 us`。但是 QKV、FC1、projection endpoint 和 FC2 endpoint 的主要 fused specialization 仍为 N64。

这解释了完整网络输出完全相同，而 forward/reverse 计时差异只有约 `0.1%` 且符号会翻转：ordinary FC2 的小收益存在，但覆盖面过小，端到端变化被 capture 顺序和 GPU 频率波动淹没，不是可接受的 production 收益。

## 9. 遇到的问题与修复

首版 Split-K FP16 epilogue 出现大误差。partial GEMM 本身没有越界，问题来自接口为兼容现有代码使用 `float*` 传递 half storage，但 epilogue 直接执行 `weight_scale + col`，指针步长按 4 字节而不是 2 字节。

修复方式是在 kernel 内先建立显式视图：

```cpp
const __half* half_weight_scale =
    reinterpret_cast<const __half*>(weight_scale);
const __half* half_bias =
    reinterpret_cast<const __half*>(bias);
__half* half_output =
    reinterpret_cast<__half*>(output);
```

修复后所有 Split-K variant 都与 baseline bit-exact。

## 10. 复现

单算子：

```bash
PYTHONPATH=/home/kang_you/binary_neuron \
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s10_5_linears.py \
  --device 0 --warmup 200 --repeats 1000
```

端到端：

```bash
PYTHONPATH=/home/kang_you/binary_neuron \
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s10_5.py \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --device cuda:0 --samples 100 --warmup 50 --rounds 500 \
  --skip-early-exit
```

## 11. 最终决策

- `M32N32`：实现正确，ordinary K768 有约 5.6% microbenchmark 收益，FC2 仅约 0.7%；保留实验开关。
- `Split-K2/4`：实现正确，但 FC2 约慢 9.1%；拒绝作为 production 路径。
- `M32N32 Split-K2`：CTA 数量进一步增加仍不能覆盖 workspace/reduction 开销；拒绝。
- 端到端 S10.5 M32N32：forward/reverse 的变化分别约为 `-0.13%` 和 `+0.10%`（T8），低于稳定判定范围；不能宣称有下降，不替换 S10.4。
- 端到端 Split-K2：T8 慢约 `11.4 us`，明确拒绝。

如果继续探索，需要单独为 fused projection endpoint 或 fused FC2 endpoint 设计资源正确的 N32 geometry；这已经超出本任务中“ordinary experimental bypass”的安全边界，不能用本次结果直接外推。
