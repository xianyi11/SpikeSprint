# SNN S4.3：全网络浮点张量 FP16 优化记录

## 1. 结论

S4.3 在 S4.2 的 Device Graph Tail Launch 上继续消除网络数据路径中的
FP32 张量。RTX 4090、batch=1、1000 张固定 ImageNet validation 样本的
结果为：

- 网络参数、buffer、运行时 state/workspace、graph 输入和 logits 中的
  FP32 元素数从 **96,273,126** 降为 **0**；
- 固定 T8 Top-1 从 **78.6%** 变为 **78.4%**，即当前 1000 张样本少
  2 张正确，变化为 **-0.2 percentage point**；
- T1 latency 从 0.598962 ms 降到 **0.550790 ms**，节省 48.172 us；
- T8 latency 从 5.307494 ms 降到 **5.127342 ms**，节省 180.152 us；
- 沿用 S4.2 的早退阈值、不重新校准时，500 张独立 validation split 的
  平均 latency 从 3.342478 ms 降到 **3.269557 ms**，节省
  **72.921 us（1.0223x）**。

这里“全 FP16”准确地指所有可见的网络浮点张量和跨 kernel
state/workspace 都使用 FP16。INT4 weight、A2/INT8 code、INT32
accumulator 继续保持整数类型。BMMA/IMMA 的 INT32 accumulator、部分
kernel 内部临时 FP32 寄存器和 FP32 标量 ABI 没有强行改成 FP16；它们不
产生 FP32 global-memory 网络张量。

Device Tail 的 8 个 device threshold 和 8 个 pinned-host threshold 仍是
FP32，共 16 个元素（64 bytes）。它们是调度控制数据，不属于网络
activation/state；dtype audit 单独列出，没有计入“network FP32 = 0”。

## 2. S4.3 修改了什么

S4.2 已经把 transformer block 内的普通 W4A2 output、residual、QKV
voltage 和 DyHT state 改为 FP16，但网络两端和 AA state 仍有 FP32：

```text
S4.2:
FP32 image/patch/cls/pos
  -> FP16 transformer residual/state
  -> FP32 AA scaled workspace 和 after-attention voltage/tracer
  -> FP16 mean/fc_norm
  -> FP32 classifier/logits
```

S4.3 改为：

```text
FP16 image
  -> FP16 patch GEMM、cls/pos、embedding
  -> FP16 transformer residual/state
  -> FP16 AA scaled workspace 和 after-attention voltage/tracer
  -> FP16 mean/fc_norm、classifier、logits
```

具体修改包括：

1. SNN model 的所有浮点 parameter/buffer 转为 FP16，包括 patch weight、
   cls token、position embedding、normalization 参数和 classifier；
2. graph ingress、zero image、每步 logits、累积 logits 和 margin 的网络
   输入/输出路径改为 FP16；
3. IMMA AA 的 `scaled_av_delta`、after-attention voltage/tracer 增加
   `FloatT=__half` 实例化，global-memory state 使用 FP16；
4. classifier 不再执行 FP16 -> FP32 cast，直接使用 FP16 GEMV；
5. 普通 W4A2、QKV state、DyHT、fused FC1 继续复用 S4 已有的 FP16
   实现。

主要实现位于：

- [eval_snn_timesteps.py](../scripts/eval_snn_timesteps.py)
- [deploy_runtime.py](../deploy_runtime.py)
- [imma_aa.py](../torch_extension/imma_aa.py)
- [imma_aa_kernel.cu](../torch_extension/imma_aa_kernel.cu)
- [native_qkv_stbif.py](../torch_extension/native_qkv_stbif.py)
- [native_w4_bgemm.py](../torch_extension/native_w4_bgemm.py)

## 3. FP16 patch convolution 的负优化及修复

直接把 patch `Conv2d(3, 768, kernel=16, stride=16)` 转成 FP16 后，cuDNN
在 batch=1 的 RTX 4090 上选择了很慢的实现：

| patch 路径 | kernel device-time |
|---|---:|
| S4.2 FP32 cuDNN convolution | 41.864 us |
| 原始 S4.3 FP16 cuDNN convolution | **224.279 us** |
| 最终 S4.3 FP16 token GEMM | **7.877 us** |
| 最终 S4.3 patch reorder | 1.928 us |

因此未修复版本的 T1 为 0.766976 ms，比 S4.2 的 0.574464 ms 慢约
192.5 us。根因不是 FP16 算术本身，而是这个特殊卷积形状触发的 cuDNN
algorithm/kernel 不合适。

该卷积的 kernel size 等于 stride，patch 之间完全不重叠，所以它与下面的
矩阵乘严格代数等价：

```text
[B, 3, 224, 224]
  -> reshape/permute
  -> [B, 196, 3*16*16]
  x  [768, 3*16*16]^T
  -> [B, 196, 768]
```

最终 S4.3 使用这个 non-overlap patch GEMM。cuBLAS 选择 FP16 Tensor Core
kernel，patch 主计算降到 7.877 us；单元测试同时比较有 bias 和无 bias
timestep 的 Conv2d/GEMM 输出。

## 4. 固定 T1--T8 latency

测量合同：

- 两个实际的 `DeviceTailEarlyExitCUDAGraph` 在同一进程、同一 GPU 中
  交错测量；
- 每个 horizon 预热 20 次、测量 100 轮；
- 外部 FP32/FP16 input 准备和 `stage_input_` 不计时；
- graph 内 ingress D2D、confidence kernel、Device Tail Launch 和最终
  host sync 均计时；
- 表中是 wall-time median。

| horizon | S4.2 | S4.3 | 节省 | 降幅 | speedup |
|---|---:|---:|---:|---:|---:|
| T1 | 0.598962 ms | **0.550790 ms** | 48.172 us | 8.04% | 1.0875x |
| T2 | 1.250630 ms | **1.186373 ms** | 64.257 us | 5.14% | 1.0542x |
| T3 | 1.928085 ms | **1.843018 ms** | 85.067 us | 4.41% | 1.0462x |
| T4 | 2.604334 ms | **2.499983 ms** | 104.351 us | 4.01% | 1.0417x |
| T5 | 3.278511 ms | **3.155706 ms** | 122.806 us | 3.75% | 1.0389x |
| T6 | 3.953688 ms | **3.813832 ms** | 139.856 us | 3.54% | 1.0367x |
| T7 | 4.632481 ms | **4.472074 ms** | 160.407 us | 3.46% | 1.0359x |
| T8 | 5.307494 ms | **5.127342 ms** | 180.152 us | 3.39% | 1.0351x |

T1 有一次性的 patch GEMM 收益；T2 之后绝对收益继续增加，主要来自每个
timestep 都会访问的 FP16 AA state，以及被删除的 head/cast 开销。

## 5. Kernel breakdown

下面使用 fixed-horizon CUDA Graph profiler；每项为一次 request 的
CUDA device-time。profile 用于归因，端到端结论使用上一节的同进程交错
wall time。

### T1

| 类别 | S4.2 | S4.3 | S4.3 节省 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 222.175 us | 222.343 us | -0.168 us |
| fused FC1 W4A2+ST-BIF+pack | 105.906 us | 106.362 us | -0.456 us |
| AA/after-attention state | 66.782 us | 67.417 us | -0.635 us |
| block DyHT | 65.394 us | 64.775 us | 0.620 us |
| QKV state | 27.419 us | 26.632 us | 0.787 us |
| patch 主计算 | 41.864 us | **7.877 us** | **33.987 us** |
| cast / patch reorder | 4.037 us | **1.928 us** | 2.109 us |
| classifier head | 5.413 us | **3.998 us** | 1.415 us |
| embedding cat | 3.758 us | **1.699 us** | 2.059 us |
| 其余 | 26.473 us | **20.932 us** | 5.541 us |
| **device-time 合计** | **569.221 us** | **524.662 us** | **44.559 us** |

T1 的主要收益是 patch 计算，而不是 W4A2/AA 数量变化。

### T4

| 类别 | S4.2 | S4.3 | S4.3 节省 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 838.608 us | 836.582 us | 2.026 us |
| fused FC1 W4A2+ST-BIF+pack | 539.603 us | 541.339 us | -1.736 us |
| AA/after-attention state | 542.504 us | **507.698 us** | **34.806 us** |
| block DyHT | 327.091 us | 327.679 us | -0.588 us |
| QKV state | 165.097 us | 164.797 us | 0.299 us |
| patch 主计算 | 41.112 us | **7.386 us** | **33.726 us** |
| cast / patch reorder | 16.998 us | **1.826 us** | **15.172 us** |
| classifier head | 21.352 us | **14.427 us** | **6.925 us** |
| embedding cat | 3.526 us | **1.582 us** | 1.944 us |
| 其余 | 60.784 us | **53.682 us** | 7.102 us |
| **device-time 合计** | **2556.674 us** | **2456.998 us** | **99.677 us** |

T4 时 AA 的 FP16 global state/workspace 开始产生累计收益；W4A2、fused
FC1 和 DyHT 本来已是 FP16，因此几乎没有变化。这也验证了 S4.3 的收益
来源不是减少矩阵乘或删算子。

## 6. 精度变化

1000 张固定分层样本、seed=1701：

| timestep | S4.2 Top-1 | S4.3 Top-1 | 变化 | prediction agreement |
|---|---:|---:|---:|---:|
| T1 | 35.9% | 36.4% | +0.5 pp | 65.1% |
| T2 | 61.8% | 59.6% | -2.2 pp | 84.1% |
| T3 | 72.9% | 72.7% | -0.2 pp | 92.1% |
| T4 | 78.0% | 77.7% | -0.3 pp | 93.9% |
| T5 | 78.5% | 78.0% | -0.5 pp | 94.6% |
| T6 | 78.9% | 78.4% | -0.5 pp | 94.8% |
| T7 | 78.5% | 78.4% | -0.1 pp | 94.1% |
| T8 | **78.6%** | **78.4%** | **-0.2 pp** | 94.2% |

S4.3 不是 bitwise-exact 优化。FP16 patch、position embedding、AA state
和 classifier 改变了多个舍入点，所以中间 timestep 的 prediction
agreement 明显低于最终精度变化所暗示的程度。当前 1000 张测试只能说明
观察到的 T8 差值为 2 张，不能替代 ImageNet 50K 的正式精度结论。

## 7. 沿用 S4.2 policy 的真实早退

直接沿用阈值 `3.341907501220703`，没有针对 S4.3 重新 calibration。
测试集为原 policy 的 500 张独立 validation split；每个样本每个版本测
3 次并取 median。

| 指标 | S4.2 | S4.3 |
|---|---:|---:|
| mean latency | 3.342478 ms | **3.269557 ms** |
| median latency | 2.609493 ms | **2.509247 ms** |
| P90 latency | 5.316424 ms | **5.141331 ms** |
| early-exit Top-1 | 76.6% | 76.8% |
| 平均退出 timestep | 5.086 | 5.160 |

S4.3 平均节省 72.921 us，speedup 为 1.0223x。退出 timestep 一致率为
78.8%，prediction 一致率为 94.0%。退出分布为：

| exit timestep | S4.2 | S4.3 |
|---|---:|---:|
| T1 | 1 | 1 |
| T2 | 101 | 98 |
| T3 | 113 | 107 |
| T4 | 50 | 54 |
| T5 | 18 | 18 |
| T6 | 11 | 8 |
| T7 | 3 | 4 |
| T8 | 203 | 210 |

这里 76.8% 不应解读成 S4.3 提升了精度：样本只有 500 张，而且使用的是
为 S4.2 calibration 的阈值。若 S4.3 作为独立部署版本，应重新划分
calibration/validation 并重新选择 threshold。

## 8. Dtype 与存储审计

| 位置 | S4.2 | S4.3 |
|---|---:|---:|
| model FP32 elements | 86,735,774 | **0** |
| model FP16 elements | 0 | 86,735,774 |
| runtime FP32 elements | 9,077,760 | **0** |
| runtime FP16 elements | 23,816,448 | 32,848,128 |
| graph network FP32 elements | 459,592 | **0** |
| graph network FP16 elements | 0 | 459,592 |
| **network FP32 elements** | **96,273,126** | **0** |
| control FP32 elements | 16 | 16 |

按上述可达 tensor 统计，网络浮点存储从约 412.68 MiB 降到
228.96 MiB，减少约 **183.71 MiB（44.5%）**。这不是进程级
`torch.cuda.memory_allocated()` 差值；后者还包含 allocator、CUDA Graph
pool、编译缓存和两套并存 runner。

## 9. 验证与复现

正式结果：

- [snn_s4_2_s4_3_gpu0_20260806.json](../results/snn_s4_2_s4_3_gpu0_20260806.json)
- [S4.2 T1 profile](../results/profiles/snn_s4_2_profile_t1_gpu0_20260806.json)
- [S4.3 T1 profile](../results/profiles/snn_s4_3_gemm_patch_profile_t1_gpu0_20260806.json)
- [S4.2 T4 profile](../results/profiles/snn_s4_2_profile_t4_gpu0_20260806.json)
- [S4.3 T4 profile](../results/profiles/snn_s4_3_gemm_patch_profile_t4_gpu0_20260806.json)

正式 benchmark：

```bash
PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s4_3.py \
  --device cuda:0 \
  --samples 1000 \
  --warmup 20 \
  --rounds 100 \
  --early-exit-repeats 3 \
  --output results/snn_s4_2_s4_3_gpu0_20260806.json
```

测试：

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  tests/test_snn_conversion.py

PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  tests/test_aa_output_pack_deploy_integration.py
```

当前结果为 `tests/test_snn_conversion.py` 10 passed、1 skipped，以及
AA output-pack integration 3 passed。
