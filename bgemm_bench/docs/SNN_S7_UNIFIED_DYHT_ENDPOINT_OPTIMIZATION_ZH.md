# S7：新旧 Checkpoint 共用的 DyHT Endpoint-ST-BIF-Pack 优化

## 1. 最终结论

S7 已完成，核心变化是：

> 旧 compact checkpoint 和新 bias-allocation checkpoint 只在加载阶段提供
> 不同的 schedule 数据；进入计时路径后，25 个 norm 全部使用同一份参数
> 结构、同一份 recurrent state、同一个 CUDA kernel symbol 和同一个
> runtime API。

统一 kernel 为：

```text
dyht_endpoint_stbif_pack_producer_kernel
```

它保留：

```text
cumulative_input : FP16
tracer           : INT8
```

并删除：

```text
voltage
previous DyHT 重算
current DyHT clip
current - previous 差分
新 checkpoint 的 allocated-current 中间 tensor
```

正式结果：

| Checkpoint | 对比 | T1 | T4 | T8 |
|---|---|---:|---:|---:|
| 旧 compact | S6 | 0.487830 ms | 2.248289 ms | 4.635841 ms |
| 旧 compact | **S7** | **0.481736 ms** | **2.207572 ms** | **4.542072 ms** |
| 新 bias allocation | S6 | 0.828124 ms | 3.676346 ms | 7.568263 ms |
| 新 bias allocation | **S7** | **0.586520 ms** | **2.603438 ms** | **5.332116 ms** |

新 checkpoint 的训练有效范围是 T1--T4。表中的 T5--T8 仅用于观察每步
开销，不用于报告该模型的有效 accuracy。

完整 ImageNet 50k 上：

- 旧 checkpoint：S6 T8 77.242%，S7 T8 77.232%，变化 -0.010 pp；
- 新 checkpoint：S6 T4 73.014%，S7 T4 73.056%，变化 +0.042 pp。

S7 不是逐 bit 等价优化，因为它改变了 FP16 运算结合顺序；但完整 50k
结果没有观察到系统性精度损失。

## 2. S6 为什么存在冗余

### 2.1 旧 checkpoint

S6 的旧路径先累计输入：

$$
X_t=X_{t-1}+x_t
$$

然后分别计算当前与上一时刻的 DyHT：

$$
Y_t=
\gamma
\operatorname{clip}
\left(
\alpha X_t+\beta,-1,1
\right)
$$

$$
Y_{t-1}=
\gamma
\operatorname{clip}
\left(
\alpha X_{t-1}+\beta,-1,1
\right)
$$

最后才得到：

$$
\Delta Y_t=Y_t-Y_{t-1}
$$

steady timestep 因此重复执行上一 endpoint 的：

```text
alpha multiply
beta add
clip
gamma multiply
```

ST-BIF 还另存一份 FP16 voltage。

### 2.2 新 checkpoint

新 checkpoint 在 Python/PyTorch 路径中先物化：

```text
current = input_delta * allocated_current_scale
current = current + allocated_current_bias[t]
```

随后再进入通用 ST-BIF producer。T4 profile 中仅这条路径就包含：

| 组成 | S6 T4 |
|---|---:|
| FP16→FP32/current copy-cast | 366.158 us |
| allocated-current multiply | 179.527 us |
| allocated-current add | 179.019 us |
| generic ST-BIF + pack | 648.884 us |
| **小计** | **1,373.588 us** |

它不再显式计算 DyHT 差分，但仍有多个 pointwise launch、FP32 current
落地和独立 voltage。

## 3. S7 的统一数学形式

ST-BIF 的递推为：

$$
V_t=V_{t-1}+u_t-s_t
$$

$$
K_t=K_{t-1}+s_t
$$

当前模型满足：

$$
V_0=0.5,\qquad K_0=0
$$

将两条递推相加，可以直接得到 timestep `t` 发放前的 endpoint：

$$
H_t
=
0.5+\sum_{i=0}^{t}u_i-K_{t-1}
$$

因此不需要单独保存 voltage。

加载时统一生成：

```text
scale_over_threshold[C]
endpoint_bias[T,C]
```

其中：

$$
m_c=\frac{\alpha_c\gamma}{\theta}
$$

$$
b_{t,c}
=
0.5+
\frac{
\beta_c\gamma A^D_{t,c}+A^N_{t,c}
}{\theta}
$$

运行时只计算：

$$
X_{t,c}=X_{t-1,c}+x_{t,c}
$$

$$
H_{t,c}=m_cX_{t,c}+b_{t,c}-K_{t-1,c}
$$

然后：

$$
s_{t,c}=
\begin{cases}
+1,&H_{t,c}\geq1\land K_{t-1,c}<q_{\max}\\
-1,&H_{t,c}<0\land K_{t-1,c}>q_{\min}\\
0,&\text{otherwise}
\end{cases}
$$

旧 checkpoint 的 schedule 是：

```text
DyHT beta current: [1, 0, ..., 0]
neuron current:    [0, 0, ..., 0]
```

新 checkpoint 使用训练得到的两个 schedule。二者完成 prefix sum 后，
CUDA kernel 只能看到相同 shape/layout 的 endpoint table，不知道
checkpoint 类型。

## 4. 为什么可以删除旧 DyHT clip

进入 S7 前会检查：

$$
q_{\min}\theta\geq-|\gamma|
$$

$$
q_{\max}\theta\leq|\gamma|
$$

当前新旧 checkpoint 的 25 个 norm 全部通过：

| 检查 | 结果 |
|---|---:|
| clip-containment | 25 / 25 |
| 最小裕量 | 1.2125x |
| gamma | 全部为正 |
| prefire | 全部为 0 |
| norm bias_channel | 全部为 0 |

当 affine endpoint 超出 DyHT clip 边界时，ST-BIF tracer 已经处于必然
发放或饱和区间，因此 clip 不会改变离散 spike decision。

未来 checkpoint 如果不满足条件，加载阶段会明确拒绝 S7，而不是在 hot
kernel 中增加 checkpoint-specific 分支。

## 5. 代码实现

### 5.1 加载时 canonicalization

实现位于：

- [eval_snn_timesteps.py](../scripts/eval_snn_timesteps.py)

`DeltaDyHTQuant` 在构造时为旧 checkpoint 生成 implicit impulse schedule；
调用 `set_allocated_current_schedule()` 时为新 checkpoint 覆盖成训练得到的
schedule。两条入口最终都设置：

```text
_endpoint_scale
_endpoint_bias
```

S7 forward 在检查到 endpoint producer 后先于旧
`_allocated_current_scale` 分支执行，因此新 checkpoint 不再物化 current。

### 5.2 唯一 runtime API

实现位于：

- [deploy_runtime.py](../deploy_runtime.py)

唯一入口是：

```text
native_dyht_endpoint_stbif_step(...)
```

旧、新 checkpoint 的 runtime metadata 证明：

| 检查项 | 旧 checkpoint | 新 checkpoint |
|---|---|---|
| endpoint layers | 25 | 25 |
| kernel symbol | `dyht_endpoint_stbif_pack_producer_kernel` | 相同 |
| state | `cumulative_input_fp16 + tracer_int8` | 相同 |
| dispatch API | `native_dyht_endpoint_stbif_step` | 相同 |
| schedule source | implicit impulse | allocated current |

最后一行只是审计元数据，不参与 dispatch。

### 5.3 CUDA producer

实现位于：

- [dyht_stbif_pack.py](../torch_extension/dyht_stbif_pack.py)
- [dyht_stbif_pack.cpp](../torch_extension/dyht_stbif_pack.cpp)
- [dyht_stbif_pack_kernel.cu](../torch_extension/dyht_stbif_pack_kernel.cu)

producer 在同一个 launch 中完成：

```text
optional residual add
FP16 cumulative-input update
FP32-register endpoint affine
INT8 tracer update
dense spike（仅 fc_norm）
P/N fragment-major pack（block norm）
```

endpoint 的乘加使用 FP32 寄存器，但：

- input/state/parameter storage 仍为 FP16；
- 没有 FP32 global-memory 中间 tensor；
- 没有 FP32 recurrent state；
- 目的只是避免离散 0/1 阈值附近发生第二次 FP16 舍入。

## 6. 实现轨迹与出现的问题

### 6.1 第一版单算子参考在阈值处不一致

第一版使用 FP16 `mul + add + subtract`。PyTorch 参考与 CUDA half
intrinsic 在少量阈值元素上出现不同 code。

修正：

```text
FP16 storage
    -> convert to FP32 registers
    -> explicit __fmul_rn / __fadd_rn / __fsub_rn
    -> discrete decision
```

修正后，T1--T4、`qrange=-2..2` 与 `qrange=0..2` 的：

```text
cumulative state
INT8 tracer
dense spike
P/N packed fragment
```

全部通过对照。

### 6.2 第一次整网 capture 的 patch bias dtype 错误

报错：

```text
Input type (c10::Half) and bias type (float) should be the same
```

原因不是 endpoint kernel，而是模型侧 FP16 转换名单只写到 S6，S7 runtime
已按 FP16 执行，但 patch/head 仍保留 FP32 参数。

修正：S7 在模型构造侧完整继承 S4.3/S5/S6 的 FP16 转换。

### 6.3 runtime counter 和 QKV state variant gate 漏掉 S7

随后依次暴露：

```text
native_s7_endpoint_parameter_cache_misses KeyError
native_qkv_stbif.py rejects BGEMM_SNN_OPT_VARIANT=S7
```

修正：

- 新增 endpoint cache/call/allocation counters；
- QKV state 和 native W4 state dtype gate 接受 S7；
- CUDA Graph tensor identity audit 纳入 endpoint slots。

### 6.4 第一版端到端反而更慢

最初旧 checkpoint smoke：

| horizon | S6 | 初版 S7 |
|---|---:|---:|
| T1 | 0.485881 ms | 0.542822 ms |
| T4 | 2.347893 ms | 2.544488 ms |

根因是 W4A2 CUDA launcher 通过：

```cpp
strcmp(variant, "S6") == 0
```

决定是否启用双 P/N accumulator、fixed-K 与 FC1 专化。Python/runtime
虽然让 S7 继承了 S6，CUDA 仍把 S7 当成旧 kernel。

修正：S6 的 W4A2 专化门控同时接受 S7。修正后，S6/S7 的 linear、AA、
QKV state 配置相同，消融只剩 endpoint producer。

### 6.5 更广回归测试中的一个既有失败

完整相关回归为：

```text
92 passed, 1 failed
```

唯一失败：

```text
test_s4_fused_fc1_reuses_precomputed_realized_bias
```

测试夹具仍构造旧的 `_realized_bias` 字段，而当前 `SNNMlp.forward()` 已调用
`fc1.bias_for_timestep()`。该问题来自现有 bias-allocation API 与旧测试夹具
不一致，不涉及 S7 endpoint 路径；S7 新增的 15 个 DyHT/endpoint 测试全部
通过。

## 7. 正式延迟

协议：

```text
GPU: RTX 4090
runner: DeviceTailEarlyExitCUDAGraph
input: FP16, batch=1
same process / same GPU / alternating S6-S7 order
warmup: 20
rounds: 100
timer: perf_counter_ns around replay_until + final synchronization
```

### 7.1 旧 compact checkpoint

| Horizon | S6 | S7 | 节省 | Speedup |
|---|---:|---:|---:|---:|
| T1 | 0.487830 ms | **0.481736 ms** | 6.094 us | 1.0127x |
| T2 | 1.063244 ms | **1.047835 ms** | 15.408 us | 1.0147x |
| T3 | 1.654472 ms | **1.624296 ms** | 30.176 us | 1.0186x |
| T4 | 2.248289 ms | **2.207572 ms** | 40.717 us | 1.0184x |
| T5 | 2.844155 ms | **2.788529 ms** | 55.626 us | 1.0199x |
| T6 | 3.438622 ms | **3.371184 ms** | 67.438 us | 1.0200x |
| T7 | 4.033636 ms | **3.953493 ms** | 80.142 us | 1.0203x |
| T8 | 4.635841 ms | **4.542072 ms** | **93.769 us** | **1.0206x** |

T1 收益小是合理的：首步本来不读取旧 cumulative/voltage，主要只减少
voltage 写回和 DyHT 算术。T2 后开始同时减少 steady-state 读取与重算，
收益随 timestep 累积。

### 7.2 新 bias-allocation checkpoint

| Horizon | S6 | S7 | 节省 | Speedup |
|---|---:|---:|---:|---:|
| T1 | 0.828124 ms | **0.586520 ms** | 241.604 us | 1.4119x |
| T2 | 1.755649 ms | **1.250493 ms** | 505.156 us | 1.4040x |
| T3 | 2.717482 ms | **1.927892 ms** | 789.590 us | 1.4096x |
| T4 | 3.676346 ms | **2.603438 ms** | **1,072.908 us** | **1.4121x** |
| T5 | 4.651543 ms | **3.287867 ms** | 1,363.676 us | 1.4148x |
| T6 | 5.622389 ms | **3.968466 ms** | 1,653.923 us | 1.4168x |
| T7 | 6.595434 ms | **4.648779 ms** | 1,946.655 us | 1.4187x |
| T8 | 7.568263 ms | **5.332116 ms** | 2,236.147 us | 1.4194x |

新 checkpoint 的收益更大，不是 kernel 使用了另一套特化，而是 S6
baseline 原先完全绕过 fused DyHT producer，在 PyTorch 中物化 FP32
allocated current。S7 把这条额外路径删除后才回到与旧 checkpoint 相同的
生产代码。

## 8. Kernel breakdown

profile 协议：

```text
FixedHorizonCUDAGraph
50 timing rounds
20 profiler replays
Torch profiler self CUDA device time
```

### 8.1 旧 checkpoint

| Horizon | S6 DyHT/pack | S7 endpoint/pack | Kernel 节省 |
|---|---:|---:|---:|
| T1 | 69.868 us | **62.127 us** | 7.741 us |
| T4 | 350.995 us | **318.500 us** | 32.495 us |

T4 内部：

| Producer | S6 | S7 |
|---|---:|---:|
| 24 个 block norm，deploy-only | 334.683 us | **304.252 us** |
| 1 个 fc_norm，dense output | 16.312 us | **14.248 us** |

这部分节省来自：

- 少一次 FP16 voltage read/write；
- 不再重算 previous DyHT；
- 不再执行两个 clip、gamma multiply 和 delta subtract；
- 参数从 alpha/beta/gamma 变为 precomputed scale/bias。

### 8.2 新 checkpoint

| 路径 | T4 device time |
|---|---:|
| S6 materialized current + generic ST-BIF | 1,373.588 us |
| **S7 unified endpoint producer** | **320.771 us** |
| **kernel-time 减少** | **1,052.817 us** |

端到端减少 1,072.908 us，与 kernel subtotal 基本闭合。剩余约 20 us
来自 launch/scheduling 和 profiler/timer 协议差异。

## 9. State 与显存流量

25 个 norm 的 recurrent elements：

$$
24\times197\times768+768
=
3,631,872
$$

S6 旧状态：

$$
\text{cumulative FP16}
+
\text{voltage FP16}
+
\text{tracer INT8}
=5\ \text{bytes/element}
$$

S7：

$$
\text{cumulative FP16}
+
\text{tracer INT8}
=3\ \text{bytes/element}
$$

因此 recurrent state 容量与 steady-state state IO 理论减少：

$$
\frac{5-3}{5}=40\%
$$

实际删除的 voltage：

$$
3,631,872\times2
=
7,263,744\ \text{bytes}
$$

旧 checkpoint 的完整 DyHT slot（包含 pack workspace）：

| Variant | Allocated bytes |
|---|---:|
| S6 | 27,034,126 |
| S7 | **19,770,382** |
| 减少 | **7,263,744 bytes / 6.93 MiB** |

## 10. 完整 ImageNet 50k 精度

### 10.1 旧 checkpoint

| Timestep | S6 Top-1 | S7 Top-1 | 变化 |
|---|---:|---:|---:|
| T1 | 36.152% | 36.294% | +0.142 pp |
| T2 | 60.480% | 60.444% | -0.036 pp |
| T3 | 72.128% | 72.034% | -0.094 pp |
| T4 | 76.032% | 76.042% | +0.010 pp |
| T5 | 77.064% | 77.008% | -0.056 pp |
| T6 | 77.226% | 77.196% | -0.030 pp |
| T7 | 77.222% | 77.230% | +0.008 pp |
| T8 | 77.242% | **77.232%** | **-0.010 pp** |

### 10.2 新 checkpoint

| Timestep | S6 Top-1 | S7 Top-1 | 变化 |
|---|---:|---:|---:|
| T1 | 68.744% | 68.768% | +0.024 pp |
| T2 | 73.158% | 73.100% | -0.058 pp |
| T3 | 74.498% | 74.338% | -0.160 pp |
| T4 | 73.014% | **73.056%** | **+0.042 pp** |

新 checkpoint 的 S7 仍保留现有 FP32 AA recurrent state；该部分不是
DyHT endpoint state，也不是本次 S7 的优化对象。因此 dtype audit 中仍能
看到 FP32 AA tensor，不能把 S7 描述成“整个新模型零 FP32”。

## 11. 复现命令

### 11.1 正式延迟

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s7.py \
  --samples 1000 \
  --warmup 20 \
  --rounds 100 \
  --skip-early-exit \
  --output bgemm_bench/results/snn_s6_s7_old_final_gpu0_20260807.json
```

新 checkpoint 增加：

```bash
--snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/\
biasallocation_noschedule_t1_refine_i4000_blr2e-5/\
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_\
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/\
checkpoint-best.pth
```

### 11.2 Kernel profile

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/profile_stepwise_cuda_graph.py \
  --snn-opt-variant S7 \
  --horizon 4 \
  --native-dyht-stbif \
  --native-aa-output-pack \
  --native-w4-fc1-stbif \
  --output bgemm_bench/results/profiles/s7_old_S7_t4.json
```

### 11.3 单算子测试

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  bgemm_bench/tests/test_dyht_stbif_pack.py
```

结果：

```text
15 passed
```

## 12. 结果 artifacts

- [旧 checkpoint 正式延迟](../results/snn_s6_s7_old_final_gpu0_20260807.json)
- [新 checkpoint 正式延迟](../results/snn_s6_s7_new_final_gpu0_20260807.json)
- [旧 checkpoint 50k accuracy](../results/s7_old_imagenet50k_8gpu/summary.json)
- [新 checkpoint 50k accuracy](../results/s7_new_imagenet50k_8gpu/summary.json)
- [旧 S6 T1 profile](../results/profiles/s7_old_S6_t1.json)
- [旧 S7 T1 profile](../results/profiles/s7_old_S7_t1.json)
- [旧 S6 T4 profile](../results/profiles/s7_old_S6_t4.json)
- [旧 S7 T4 profile](../results/profiles/s7_old_S7_t4.json)
- [新 S6 T4 profile](../results/profiles/s7_new_S6_t4.json)
- [新 S7 T4 profile](../results/profiles/s7_new_S7_t4.json)

## 13. 后续优化方向

S7 之后，旧 checkpoint 的 DyHT/pack 已从 T4 350.995 us 降到
318.500 us，继续优化的优先级是：

1. 为 `scale/bias` 使用 `half2` 向量化读取与计算；
2. 检查 row-block 4/8/16 对 endpoint producer 的 occupancy 与 L2 request；
3. 将 residual add 的 branch input 与 cumulative update 做更强的向量化；
4. 单独优化新 checkpoint 仍保留的 FP32 AA recurrent state。

不建议重新引入：

- checkpoint-specific runtime 分支；
- materialized allocated current；
- 独立 voltage；
- 为追求逐 bit S6 等价而恢复 previous DyHT/clip/delta。

## 14. 新 checkpoint 精度回归修正

本节覆盖第 10.2 节的旧结论。旧结果中的 T3/T4 下降不是 checkpoint
本身的行为，也不是 S7 DyHT endpoint 的语义，而是 fused FC1 的
per-timestep bias cache 错误。

### 14.1 参考实验合同

严格对照
`/home/kang_you/AsyncT/scripts/vit-base_SNN_distill_avgpool_eval_noschedule_t1_ce.sh`
后，确认训练和原始评估合同为：

- `time_step=4`、`snn_step=2`、`encoding=rate`；
- `inference_mode=multi_step`；
- channel-wise bias allocation；
- `target_timestep=0`；
- checkpoint 严格包含 905 个 model tensor，其中 183 个是
  `biasAllocator`。

新 checkpoint 与其 `bias_allocation_init_checkpoint` 的 722 个
non-allocator tensor 逐元素完全相同；变化只发生在 183 个
`biasAllocator`。

原始 W32 AsyncT 实现的 ImageNet 50K Top-1 为：

| Timestep | Top-1 |
|---|---:|
| T1 | 71.078% |
| T2 | 75.144% |
| T3 | 77.310% |
| T4 | 78.428% |

因此 checkpoint 本身不存在“timestep 越大精度越低”的现象。

### 14.2 根因

S3 以后 fused FC1 需要把 scale/bias 转成 kernel epilogue 对应的精度。
旧实现只在 slot 第一次创建时转换一次 bias：

```text
T1: converted_bias = bias_schedule[0]
T2: 错误复用 converted_bias
T3: 错误复用 converted_bias
T4: 错误复用 converted_bias
```

旧 checkpoint 的前两个 realization step 使用相同 bias，T2 以后没有
bias，因此这个错误没有明显暴露。新 checkpoint 的
`bias_schedule[t]` 每一步都不同，重复使用 T1 bias 会让 FC1 membrane
从 T2 开始偏离，并通过 12 个 block 逐 timestep 累积。

修复后，slot 使用 `epilogue_bias_cache[timestep]`。每个 timestep 在
graph warmup/capture 阶段完成一次 dtype conversion，replay 只读取固定
地址，不在 request 热路径中分配或转换。

同时，对 bias-allocation checkpoint 保留 FP32 AA state 和 FP32 fused
FC1 recurrent voltage，以对齐训练时的 recurrent precision；旧
checkpoint 仍走原有 FP16 快路径。

### 14.3 修复后的完整 ImageNet 50K 结果

| Timestep | 修复前 S7 | 修复后 S7 | 恢复 |
|---|---:|---:|---:|
| T1 | 68.768% | 69.014% | +0.246 pp |
| T2 | 73.100% | 73.348% | +0.248 pp |
| T3 | 74.338% | 75.798% | +1.460 pp |
| T4 | 73.056% | **76.916%** | **+3.860 pp** |

修复后的 T4 与同一 W4 compact checkpoint 的 S0 T4
`76.916%` 完全一致。它仍比原始 W32 AsyncT 的 `78.428%` 低
`1.512 pp`，这部分是 W4 weight quantization/部署数值合同与原始 W32
模型的差异，不能再归因于 S7 或 bias allocation。

完整 50K 的 shard cover、sample count 和 graph replay invariant 均通过。

### 14.4 T5--T8 的解释与外推检查

参考脚本只定义并训练 T1--T4。部署 loader 对 T5--T8 的行为是把
allocator schedule 补零，因此 T5--T8 是额外外推，不是该 checkpoint
的训练精度合同。

修复前的持续下降确实是 cache bug；修复后，在 1000 张固定分层样本上的
外推结果为：

| Timestep | Top-1 |
|---|---:|
| T1 | 71.3% |
| T2 | 75.2% |
| T3 | 76.2% |
| T4 | 77.4% |
| T5 | 78.0% |
| T6 | 78.5% |
| T7 | 78.6% |
| T8 | 79.4% |

精度不再随 timestep 崩落，但正式 checkpoint 指标仍应只报告 T1--T4。

### 14.5 修复验证与 artifacts

新增回归测试显式构造两个不同的 per-timestep FC1 bias，并验证两个 cache
row 独立存在且数值正确。相关测试结果为 `3 passed`。

- [修复后 50K accuracy](../results/s7_new_bias_stepfix_imagenet50k_8gpu/summary.json)
- [修复后 1K T1--T8 外推](../results/s7_new_bias_stepfix_imagenet1k_t1_t8.json)
- [修复后 S6/S7 latency smoke](../results/snn_s6_s7_new_bias_stepfix_gpu0.json)

## 15. 新旧 checkpoint 共用的全 FP16 S7 路径

本节是当前最终部署合同，并覆盖第 14.2 节中“新 checkpoint 保留 FP32
AA/FC1 recurrent state”的旧策略。当前实现不再为新 checkpoint 启用
FP32 AA 或 FP32 fused-FC1 分支。

### 15.1 目标与验收条件

本轮有三个硬要求：

1. 新旧两个已审计 AsyncT checkpoint 必须使用同一份 S7 代码、同一组
   kernel 和同一种 FP16 state；
2. SNN 网络参数、state、workspace、CUDA Graph 网络输入输出中不能残留
   FP32 tensor，也不能出现 checkpoint loader 引入的独立 FP32 cast 算子；
3. 同卡、同进程、交替顺序测量时，新旧 checkpoint 在 T1--T8 的 median
   latency 差距都必须不超过 `1%`。

这里的旧 checkpoint 是 refinement checkpoint 的
`bias_allocation_init_checkpoint`。两个 checkpoint 的 722 个
non-allocator tensor 完全相同，差异只存在于逐 timestep allocator
参数，因此运行时间理论上不应随 allocator 数值变化。

### 15.2 实现修改

#### 15.2.1 AA 和 fused FC1 统一回到 FP16 快路径

checkpoint loader 现在显式设置：

```text
asynct_bias_allocation_fp32_aa = False
asynct_bias_allocation_fp32_fc1 = False
```

因此新旧 checkpoint 都复用 S4.3--S7 已有的：

- FP16 AA output/state；
- FP16 fused-FC1 voltage、scale 和逐 timestep bias；
- FP16 QKV/proj/FC2 output；
- FP16 residual、DyHT cumulative input 和 endpoint table。

没有增加等待、空 kernel 或人为 padding 来拉平延迟。

#### 15.2.2 S7 endpoint table 直接生成 FP16

`scale_over_threshold` 和 `endpoint_bias[t]` 现在按
`norm.gamma.dtype` 生成；S7 已经是 FP16，因此表的最终存储也是 FP16。
S7 endpoint 路径不再保留不会被读取的 legacy
`allocated_current_scale/bias`，避免这些冗余 FP32 buffer 污染模型合同。

#### 15.2.3 attention allocator 前缀移到图外

旧实现每个 block、每个 timestep 都在 CUDA Graph 内执行：

$$
B_t=\frac{\sum_{i=0}^{t}I_i}{\theta}
$$

现在加载 checkpoint 时一次性生成 FP16 的：

$$
\left\{B_0,B_1,\ldots,B_{T-1}\right\}
$$

replay 时只按 timestep 取一行。这样每个 timestep 删除 12 个前缀
reduction 和对应 normalization multiply，同时保留原来
`sum(dim=0)` 的归约顺序。

#### 15.2.4 rate encoding 静态化

对 `R=2` 的 rate 输入：

$$
W\left(\frac{x}{R}\right)+\frac{b}{R}
=
\left(\frac{W}{R}\right)x+\frac{b}{R}
$$

所以现在预先保存 FP16 `patch_weight/R`、`cls_token/R` 和
`pos_embed/R`，图内不再执行 image、cls token 和 position embedding
的逐元素除法/乘法。

T1 和 T2 的 patch 输入完全相同，且 patch bias 也相同，因此 T1 的
patch GEMM 结果由 T2 直接复用。T4 profile 中 patch GEMM 从每次 replay
两次降到一次；T3 以后继续使用已有的 known-zero embedding cache。

### 15.3 严格 dtype 审计

审计不再只看 `parameters()` 和 `buffers()`，还递归检查每个 module 的
普通 Python tensor 属性以及 runtime 的全部 tensor cache。新旧 checkpoint
结果完全一致：

| 范围 | old | new | FP32 |
|---|---:|---:|---:|
| model floating elements | 92,532,094 FP16 | 92,532,094 FP16 | 0 |
| runtime floating elements | 26,055,240 FP16 | 26,055,240 FP16 | 0 |
| graph network floating elements | 459,592 FP16 | 459,592 FP16 | 0 |

`network_fp32_elements=0`。Device-Tail 仍有 16 个 FP32 control elements：
device/host 各 8 个 early-exit threshold。它们属于 tail-launch 控制 ABI，
不进入 SNN 网络计算，也不会触发 FP32 网络 cast；固定 horizon benchmark
把 threshold 设为无穷，只用于禁止提前退出。

需要区分“FP16 网络”与“禁止 kernel 内部高精度 accumulator”。例如 FP16
mean、argmax 和 Tensor Core epilogue 可以在寄存器中使用 FP32 accumulator，
但其输入、输出和持久状态仍是 FP16；这里删除的是独立 FP32 网络 tensor、
FP32 recurrent path 和 FP32 cast 算子。

### 15.4 新旧 checkpoint 延迟对齐结果

协议：

- GPU：同一张 RTX 4090；
- runner：`DeviceTailEarlyExitCUDAGraph`；
- 同一进程内同时 capture 两个 S7 runner；
- 每个 horizon 预热 20 次、正式 200 轮；
- 每轮交替 old/new 执行顺序；
- input staging 与 FP16 转换不计时，captured ingress D2D 计时；
- 1,000 张固定分层样本用于同时检查精度行为。

| Horizon | old median | new median | new 相对 old | `<=1%` |
|---|---:|---:|---:|---:|
| T1 | 0.509934 ms | 0.508942 ms | -0.195% | PASS |
| T2 | 1.080334 ms | 1.079729 ms | -0.056% | PASS |
| T3 | 1.678446 ms | 1.678136 ms | -0.018% | PASS |
| T4 | 2.275070 ms | 2.275506 ms | +0.019% | PASS |
| T5 | 2.872282 ms | 2.871765 ms | -0.018% | PASS |
| T6 | 3.469533 ms | 3.469307 ms | -0.007% | PASS |
| T7 | 4.066447 ms | 4.067598 ms | +0.028% | PASS |
| T8 | 4.671725 ms | 4.672426 ms | +0.015% | PASS |

最大绝对差为 T1 的 `0.195%`，比 `1%` 门槛小约 5.1 倍。T4 只差
`0.436 us`，说明运行时间已经由共同的矩阵形状、kernel 序列和 dtype
决定，而不再由 checkpoint 的 allocator 数值决定。

相对修复 cache 后仍保留 FP32 AA/FC1 的新 checkpoint S7：

| Horizon | 旧 FP32 边界路径 | 当前全 FP16 共用路径 | 降低 |
|---|---:|---:|---:|
| T1 | 0.618043 ms | 0.508942 ms | 17.65% |
| T4 | 2.731756 ms | 2.275506 ms | 16.70% |

该对比使用相同的 Device-Tail wall-time 合同；主要来源是删除 AA cast、
恢复 FP16 fused-FC1 快路径，以及移出 attention/rate 静态计算。

### 15.5 Kernel profile

新 checkpoint 的 strict stepwise T4 profile：

| 指标 | 当前结果 |
|---|---:|
| T4 median | 2.353152 ms |
| profile device sum | 2244.409 us |
| FP32 AA cast kernel | 0 |
| allocator prefix sum/multiply kernel | 0 |
| patch FP16 GEMM | 1 次/replay |

剩余 PyTorch pointwise kernel 是 FP16 add/cat/readout；profile 中不再出现
checkpoint-specific FP32 cast 链。

### 15.6 完整 ImageNet 50K 精度

使用 8 张 GPU 跑 8 个互斥 shard，完整覆盖 50,000 张验证图片；sample
count、shard cover 和所有 CUDA Graph replay invariant 均通过。

| Timestep | 之前 FP32 AA/FC1 | 当前全 FP16 | 变化 |
|---|---:|---:|---:|
| T1 | 69.014% | 68.902% | -0.112 pp |
| T2 | 73.348% | 73.364% | +0.016 pp |
| T3 | 75.798% | 75.846% | +0.048 pp |
| T4 | 76.916% | 76.996% | +0.080 pp |

全 FP16 没有重新引入“timestep 越大精度越低”的错误。T4 反而增加
`0.080 pp`；T1 的 `-0.112 pp` 是 FP16 离散 firing boundary 的数值变化，
不是状态错位或 bias cache 复用错误。

### 15.7 测试

```text
test_snn_conversion.py:
12 passed, 1 skipped

FC1 + AA + DyHT GPU integration:
8 passed
```

新增回归覆盖：

- rate-scaled patch GEMM 与原输入除以 `R` 的逐 bit 等价；
- attention prefix table 与原 `sum(dim=0)` 结果一致；
- 新旧 checkpoint 都能通过 hash/参数合同加载；
- dtype audit 必须满足 `network_fp32_elements == 0`；
- T1--T8 任一 median gap 超过 `1%` 时 benchmark 写完 artifact 后报错。

### 15.8 Artifacts

- [新旧 checkpoint 全 FP16 延迟对齐](../results/snn_s7_old_new_fp16_alignment_gpu0_20260807.json)
- [新 checkpoint 全 FP16 T4 profile](../results/profiles/s7_new_shared_fp16_t4.json)
- [新 checkpoint 全 FP16 ImageNet 50K](../results/s7_new_shared_fp16_imagenet50k_8gpu/summary.json)
- [新旧 checkpoint 延迟 smoke](../results/snn_s7_old_new_fp16_alignment_smoke_gpu0.json)
