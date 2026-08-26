# 新旧 Checkpoint 共用的 DyHT 差分消除与 ST-BIF 融合方案

> 实现状态：已作为 **S7** 完成。最终代码、负优化轨迹、正式延迟、
> kernel breakdown 和新旧 checkpoint 的 ImageNet 50k 精度见
> [SNN_S7_UNIFIED_DYHT_ENDPOINT_OPTIMIZATION_ZH.md](SNN_S7_UNIFIED_DYHT_ENDPOINT_OPTIMIZATION_ZH.md)。

## 1. 设计硬约束

本优化必须满足：

> 旧 checkpoint 和新 bias-allocation checkpoint 在进入部署 runtime 后，
> 使用同一份参数结构、同一份 recurrent state、同一个 CUDA kernel、
> 同一种 CUDA Graph 节点和同一条 dispatch 路径。

新旧 checkpoint 只允许在模型加载阶段提供不同的参数数据，不能在计时路径中
出现两套实现。

具体禁止：

```text
if old_checkpoint:
    run_delta_dyht_kernel()
else:
    run_allocated_current_kernel()
```

最终只允许：

```text
checkpoint
    -> offline canonicalization
    -> UnifiedDyHTEndpointParams
    -> shared endpoint-STBIF-pack kernel
```

因此，旧实现中的 `legacy_delta` 和新实现中的 `allocated_current` 不再是两种
runtime 算法。它们只是生成统一 endpoint 参数的两种 checkpoint 来源。

## 2. 当前两条路径为什么需要合并

当前代码实际上存在两条不同的生产路径。

### 2.1 旧 checkpoint 路径

旧路径在：

```text
bgemm_bench/torch_extension/dyht_stbif_pack_kernel.cu
```

它累计输入，然后分别计算当前和上一时刻的 DyHT：

$$
X_t=X_{t-1}+x_t
$$

$$
Y_t=
\gamma
\operatorname{clip}
\left(
\alpha X_t+\beta,
-1,
1
\right)
$$

$$
Y_{t-1}=
\gamma
\operatorname{clip}
\left(
\alpha X_{t-1}+\beta,
-1,
1
\right)
$$

$$
\Delta Y_t=Y_t-Y_{t-1}
$$

再将：

$$
u_t=\frac{\Delta Y_t}{\theta}
$$

输入 ST-BIF。

这条路径保存：

```text
cumulative_input
voltage
tracer
```

steady timestep 还会重复计算上一时刻的：

```text
alpha multiply
beta add
clip
gamma multiply
```

### 2.2 新 checkpoint 路径

新路径目前在：

```text
bgemm_bench/scripts/eval_snn_timesteps.py
```

中先物化逐 timestep current：

```text
current = input_delta * allocated_current_scale
current = current + allocated_current_bias
```

然后调用通用 ST-BIF producer。

这条路径虽然没有显式计算 DyHT 差分，但仍存在：

- affine current 中间 tensor；
- 额外 pointwise kernel；
- 独立 voltage 递推；
- 与旧 checkpoint 不同的 runtime slot；
- 与旧 checkpoint 不同的 CUDA kernel。

### 2.3 本次重构目标

两条路径都改成：

```text
input delta
    -> cumulative input endpoint
    -> precomputed endpoint affine
    -> tracer-only ST-BIF decision
    -> dense spike / P-N pack
```

也就是说：

- 旧 checkpoint 不再计算 DyHT 差分；
- 新 checkpoint 不再物化逐 timestep affine current；
- 两者都不保存 voltage；
- 两者使用完全相同的 endpoint kernel。

## 3. 共享代码的数学基础

### 3.1 ST-BIF 电荷守恒

定义归一化输入电荷为 `u_t`。

ST-BIF 状态更新为：

$$
V_t=V_{t-1}+u_t-s_t
$$

$$
K_t=K_{t-1}+s_t
$$

其中：

- `V_t` 是 voltage；
- `K_t` 是累计 spike tracer；
- `s_t` 取值为 `-1`、`0` 或 `+1`。

两式相加：

$$
V_t+K_t
=
V_{t-1}+K_{t-1}+u_t
$$

因此：

$$
V_{t-1}+K_{t-1}
=
V_0+K_0+\sum_{i=0}^{t-1}u_i
$$

当前 norm neuron 满足：

$$
V_0=0.5
$$

$$
K_0=0
$$

当前 timestep 发放前的膜电位为：

$$
H_t=V_{t-1}+u_t
$$

代入守恒式：

$$
H_t
=
0.5
+
\sum_{i=0}^{t}u_i
-K_{t-1}
$$

因此只要直接计算截至当前 timestep 的累计电荷端点，就可以同时删除：

- previous DyHT；
- current minus previous；
- 独立 voltage state。

### 3.2 将所有 checkpoint 表示成统一 current schedule

统一定义两个逐 timestep schedule：

```text
dyht_bias_current_schedule[t,c]
neuron_current_schedule[t,c]
```

旧 checkpoint 没有显式 allocator，但可以等价表示成：

```text
dyht_bias_current_schedule[0,c] = 1
dyht_bias_current_schedule[t,c] = 0, t > 0
neuron_current_schedule[t,c]    = 0
```

也就是在第一个 timestep 一次性注入完整的 DyHT beta。

新 checkpoint 使用从 checkpoint 恢复出的真实 schedule：

$$
a^D_{0,c}
=
1-\sum_{t=1}^{T-1}a^D_{t,c}
$$

$$
a^N_{0,c}
=
0-\sum_{t=1}^{T-1}a^N_{t,c}
$$

其中：

- DyHT beta current 的总和为 1；
- neuron extra current 的总和为 0。

加载完成后，旧、新 checkpoint 都得到同样形状的：

```text
dyht_bias_current_schedule[T,C]
neuron_current_schedule[T,C]
```

从这里开始，后续 canonicalizer 和 CUDA runtime 不再知道 checkpoint 是新还是旧。

### 3.3 统一的累计 endpoint

定义：

$$
X_t=\sum_{i=0}^{t}x_i
$$

定义两个 schedule 的 prefix sum：

$$
A^D_{t,c}
=
\sum_{i=0}^{t}a^D_{i,c}
$$

$$
A^N_{t,c}
=
\sum_{i=0}^{t}a^N_{i,c}
$$

截至 timestep `t` 的累计未归一化电荷为：

$$
C_{t,c}
=
\alpha_c\gamma X_{t,c}
+
\beta_c\gamma A^D_{t,c}
+
A^N_{t,c}
$$

归一化 endpoint 为：

$$
E_{t,c}
=
\frac{C_{t,c}}{\theta}
$$

于是旧、新 checkpoint 都使用：

$$
H_{t,c}
=
0.5+E_{t,c}-K_{t-1,c}
$$

这已经是完全相同的 runtime 公式。

## 4. 旧 checkpoint 的 DyHT clip 也可以从共享 kernel 中删除

旧 checkpoint 原始 endpoint 包含：

$$
\gamma
\operatorname{clip}
\left(
\alpha X_t+\beta,
-1,
1
\right)
$$

为了与新 checkpoint 共用纯 affine endpoint kernel，需要确认该 clip 可以由
后面的 ST-BIF tracer 饱和吸收。

### 4.1 合并条件

后续量化器的反量化范围为：

$$
[q_{\min}\theta,\ q_{\max}\theta]
$$

DyHT 输出范围为：

$$
[-|\gamma|,\ |\gamma|]
$$

要求：

$$
q_{\min}\theta\geq-|\gamma|
$$

$$
q_{\max}\theta\leq|\gamma|
$$

当这个条件成立时，量化器/ST-BIF 的可表示区间比 DyHT 输出区间更窄。
DyHT clip 外的值最终本来就会被 tracer 边界饱和。

因此可以使用：

$$
\frac{\gamma(\alpha X_t+\beta)}{\theta}
$$

代替：

$$
\frac{
\gamma
\operatorname{clip}
\left(
\alpha X_t+\beta,
-1,
1
\right)
}{\theta}
$$

### 4.2 每 timestep spike decision 仍然相同

这不只是最终累计输出相同。

当 affine endpoint 超过正 DyHT 边界，并且：

$$
K_{t-1}<q_{\max}
$$

因为 tracer 是整数：

$$
K_{t-1}\leq q_{\max}-1
$$

由：

$$
\frac{\gamma}{\theta}\geq q_{\max}
$$

可得 clipped 路径满足：

$$
H_t
\geq
0.5+q_{\max}-(q_{\max}-1)
=1.5
$$

所以 clipped 和 affine 两条路径都会发放 `+1`。

tracer 到达正上界后，两条路径都会被 `q_max` 禁止继续发放。

负方向同理。只要满足区间包含条件，clipped 和 affine 两条路径在每一个
timestep 都产生相同的 spike decision。

### 4.3 当前新旧 checkpoint 的验证结果

旧 compact checkpoint 和新 bias-allocation checkpoint 共用相同的
DyHT、quantizer 主参数。

25 个 norm 位置的检查结果为：

| 检查项 | 结果 |
|---|---:|
| clip containment | 25 / 25 通过 |
| 最小区间裕量 | 1.2125x |
| gamma | 全部为正 |
| prefire | 25 / 25 为 0 |
| norm bias_channel | 25 / 25 为 0 |

因此本次涉及的新旧两个 checkpoint 都可以进入同一个无 DyHT clip 的 affine
endpoint kernel。

生产 runtime 不为它们保留 clipped 分支。

未来 checkpoint 如果不满足条件，应在加载阶段明确拒绝进入该 fast path，
而不是在共享 kernel 内增加 checkpoint-specific branch。

## 5. 唯一的部署参数格式

所有 checkpoint 必须在 warmup 前转换为：

```python
UnifiedDyHTEndpointParams(
    scale_over_threshold,  # [C]
    endpoint_bias,         # [T,C]
    threshold,             # scalar, only for dense spike output
    qmin,
    qmax,
)
```

### 5.1 Scale

离线计算：

$$
m_c
=
\frac{\alpha_c\gamma}{\theta}
$$

得到：

```text
scale_over_threshold[C]
```

### 5.2 Endpoint bias

统一计算：

$$
b_{t,c}
=
0.5
+
\frac{
\beta_c\gamma A^D_{t,c}
+
A^N_{t,c}
}{\theta}
$$

得到：

```text
endpoint_bias[T,C]
```

旧 checkpoint 的 prefix 为：

```text
A_D[t,c] = 1
A_N[t,c] = 0
```

因此旧 checkpoint 的 `endpoint_bias` 只是每行相同。

新 checkpoint 的 prefix 来自训练得到的 allocator，所以每行可以不同。

但这只是 tensor 内容不同：

- dtype 相同；
- shape 相同；
- layout 相同；
- CUDA 参数相同；
- kernel 访问方式相同。

为了确保 kernel 完全共享，旧 checkpoint 也物化完整的 `[T,C]` bias table，
不在 kernel 内使用 stride-zero 或 static-bias 特殊分支。

该表非常小。以 25 个 norm、T8、C768、FP16 为例，参数量约为：

$$
25\times8\times768\times2
=
307,200\ \text{bytes}
$$

约 300 KiB，远小于删除 voltage 后节省的 recurrent state。

## 6. 唯一的 Recurrent State

旧、新 checkpoint 都使用：

```python
UnifiedDyHTEndpointState(
    cumulative_input,
    tracer,
    current_step,
)
```

其中：

```text
cumulative_input : FP16 / FP32
tracer           : INT8
```

统一删除：

```text
voltage
previous_output
previous_dyht
delta_dyht
allocated_current_tensor
```

对于 batch=1、ViT-B/16，24 个 block norm 加最终 `fc_norm` 共包含：

$$
24\times197\times768+768
=
3,631,872
$$

个 recurrent elements。

删除 FP16 voltage 减少：

$$
3,631,872\times2
=
7,263,744\ \text{bytes}
$$

约 6.93 MiB。

原状态：

```text
cumulative FP16 + voltage FP16 + tracer INT8
= 5 bytes/element
```

共享 endpoint 状态：

```text
cumulative FP16 + tracer INT8
= 3 bytes/element
```

recurrent state 容量和读写量减少约 40%。

## 7. 唯一的 CUDA Kernel

### 7.1 Kernel 接口

新 kernel 建议命名为：

```text
unified_dyht_endpoint_stbif_pack_kernel
```

参数为：

```text
input_delta
optional_branch_delta
cumulative_input
tracer_int8
scale_over_threshold
endpoint_bias
timestep
threshold
qmin
qmax
output/workspace
```

不再传入：

```text
alpha
beta
gamma
voltage
checkpoint_type
allocator_mode
dyht_semantics
```

### 7.2 Kernel 公式

每个元素执行：

$$
X_t
=
X_{t-1}
+
x_t
+
\operatorname{branch}_t
$$

$$
H_{t,c}
=
m_cX_{t,c}
+
b_{t,c}
-K_{t-1,c}
$$

$$
s_t=
\begin{cases}
+1,&H_t\geq1\ \text{且}\ K_{t-1}<q_{\max}\\
-1,&H_t<0\ \text{且}\ K_{t-1}>q_{\min}\\
0,&\text{其他}
\end{cases}
$$

$$
K_t=K_{t-1}+s_t
$$

然后直接生成：

- dense spike；
- positive bit plane；
- negative bit plane；
- 可选 fine flags；
- tile metadata。

### 7.3 Kernel 伪代码

```cpp
const Scalar input =
    input_delta[index]
    + (has_branch ? branch_delta[index] : Scalar(0));

const Scalar cumulative =
    initialize_state
        ? input
        : cumulative_input[index] + input;

cumulative_input[index] = cumulative;

const int old_tracer = int(tracer[index]);
const Scalar bias = endpoint_bias[timestep * columns + column];

const Scalar h =
    scale_over_threshold[column] * cumulative
    + bias
    - Scalar(old_tracer);

int code = 0;
if (h >= Scalar(1) && old_tracer < qmax) {
    code = 1;
} else if (h < Scalar(0) && old_tracer > qmin) {
    code = -1;
}

tracer[index] = int8_t(old_tracer + code);
pack_code(code);
```

这段代码对新旧 checkpoint 完全相同。

### 7.4 允许的模板专化

可以保留以下与 checkpoint 无关的编译期专化：

- FP32 / FP16 / mixed precision；
- dense output / packed output；
- block norm / final `fc_norm`；
- residual branch 是否存在；
- fine metadata 是否需要。

不允许：

- old checkpoint specialization；
- new checkpoint specialization；
- static beta 与 allocated beta specialization；
- delta DyHT 与 affine current specialization。

## 8. 唯一的 Runtime 路径

### 8.1 删除当前 forward 分支

当前 `DeltaDyHTQuant.forward()` 中存在：

```text
if allocated_current_scale is not None:
    materialize affine current
    call generic ST-BIF
else:
    call native delta-DyHT-ST-BIF
```

应重构为：

```text
canonical endpoint params
    -> runtime.native_unified_dyht_endpoint_step()
```

不再根据 allocator 是否存在选择算法。

### 8.2 合并 runtime slot

当前：

```text
_native_stbif_slots
_native_dyht_stbif_slots
```

中与 norm DyHT 相关的状态应合并为：

```text
_native_unified_dyht_endpoint_slots
```

每个 slot 只包含：

```text
key
UnifiedDyHTEndpointState
workspace
linear_token
```

slot key 使用：

```text
shape
device
dtype
scale tensor identity/version
endpoint bias tensor identity/version
qmin
qmax
output policy
```

slot key 不包含：

```text
checkpoint_old_or_new
allocated_current_enabled
legacy_delta_enabled
```

### 8.3 Metadata 只能记录来源，不能参与 dispatch

报告中可以保留：

```text
checkpoint_provenance = compact_old
checkpoint_provenance = asynct_bias_allocation
```

用于结果追踪。

但是 provenance 不能参与 kernel 选择。

应增加 runtime counter：

```text
unified_dyht_endpoint_calls
unified_dyht_endpoint_dense_calls
unified_dyht_endpoint_packed_calls
unified_dyht_endpoint_state_bytes
legacy_delta_dyht_calls
materialized_allocated_current_calls
```

正式运行必须满足：

```text
legacy_delta_dyht_calls == 0
materialized_allocated_current_calls == 0
```

## 9. 代码文件修改计划

### 9.1 新增共享 extension

新增：

```text
bgemm_bench/torch_extension/unified_dyht_endpoint_stbif_pack.py
bgemm_bench/torch_extension/unified_dyht_endpoint_stbif_pack.cpp
bgemm_bench/torch_extension/unified_dyht_endpoint_stbif_pack_kernel.cu
```

### 9.2 重构 checkpoint canonicalization

在：

```text
bgemm_bench/scripts/eval_snn_timesteps.py
```

新增：

```python
canonicalize_dyht_endpoint_params(
    alpha,
    beta,
    gamma,
    threshold,
    dyht_bias_current_schedule,
    neuron_current_schedule,
)
```

旧、新 checkpoint 都调用这个函数。

区别仅在传入的 schedule tensor：

- 旧 checkpoint 传入隐式 impulse schedule；
- 新 checkpoint 传入 checkpoint allocator schedule。

### 9.3 重构模块命名

将：

```text
DeltaDyHTQuant
```

重构为：

```text
UnifiedEndpointDyHTQuant
```

迁移期可以保留 Python alias，避免一次性破坏脚本导入：

```python
DeltaDyHTQuant = UnifiedEndpointDyHTQuant
```

但正式 metadata 和文档不能继续将生产实现描述为 delta DyHT。

### 9.4 重构 deploy runtime

在：

```text
bgemm_bench/deploy_runtime.py
```

新增唯一入口：

```python
native_unified_dyht_endpoint_step(...)
```

旧、新 checkpoint 都必须经过这个入口。

现有：

```text
native_dyht_stbif_step
allocated current -> native_stbif_step
```

只作为开发期 oracle 保留，正式配置禁止调用。

## 10. 分阶段实施

### 阶段 U0：统一参数，不修改 kernel

目标：

- 将新旧 checkpoint 都转换为相同的 current schedule；
- 生成相同格式的 `scale_over_threshold`；
- 生成相同格式的 `endpoint_bias[T,C]`；
- 用 PyTorch endpoint reference 验证两种 checkpoint。

验收：

```text
same parameter class
same shapes
same dtypes
same layouts
same reference function
```

### 阶段 U1：FP32 共享 endpoint kernel

目标：

- 实现唯一 FP32 CUDA kernel；
- 删除 previous endpoint；
- 删除 DyHT subtraction；
- 删除 voltage；
- 暂时禁止 FMA contraction，方便边界定位。

验收：

- 旧 checkpoint 通过；
- 新 checkpoint 通过；
- profiler 中出现同一个 kernel symbol；
- runtime counter 证明两者走同一入口。

### 阶段 U2：共享 clip-free affine

目标：

- loader 对两种 checkpoint 都执行 clip containment gate；
- 25 个 norm 全部通过后，统一使用 affine endpoint；
- kernel 中不包含 hardtanh。

验收：

- 单元素阈值边界穷举；
- 正负饱和后反向输入；
- 每 timestep spike/tracer 对齐；
- 新旧 checkpoint 都不触发 fallback。

### 阶段 U3：FP16 和 mixed precision

目标：

- `scale_over_threshold` 使用 FP16；
- `endpoint_bias` 使用 FP16；
- cumulative state 使用 FP16；
- tracer 使用 INT8；
- 为敏感层保留 mixed register accumulator。

注意：precision policy 可以逐层不同，但 kernel family 和 runtime 路径仍然相同。
不能把 precision fallback 写成 checkpoint-specific fallback。

### 阶段 U4：Graph 和 Device-Tail 接入

目标：

- fixed CUDA Graph 使用共享 endpoint kernel；
- Device-Tail 子图使用同一个 kernel；
- 旧、新 checkpoint 的图结构只因 horizon 或输出策略不同，不因 checkpoint
  类型不同。

### 阶段 U5：正式精度和性能验收

目标：

- 旧 checkpoint 完成 T1-T8；
- 新 checkpoint 按训练合同完成 T1-T4；
- 两者完成相同协议的 kernel profile；
- 最终确认共享代码没有以精度换性能。

## 11. 正确性验证

### 11.1 参数 canonicalization 测试

旧 checkpoint：

```text
dyht schedule = [1,0,...]
neuron schedule = [0,0,...]
```

应得到：

$$
b_{t,c}
=
0.5+\frac{\beta_c\gamma}{\theta}
$$

且对所有 timestep 相同。

新 checkpoint：

```text
dyht schedule = restored trained schedule
neuron schedule = restored trained schedule
```

应得到对应 prefix endpoint table，并满足：

$$
A^D_{T-1,c}=1
$$

$$
A^N_{T-1,c}=0
$$

### 11.2 状态机穷举

覆盖：

- `q_min,q_max=(-2,2)`；
- tracer 的所有整数状态；
- T1-T8；
- 正负阈值邻域；
- DyHT clip 内外；
- 先正饱和再反向；
- 先负饱和再正向；
- beta 正负极值；
- allocator prefix 正负变化。

比较：

```text
reference spike
shared kernel spike
reference tracer
shared kernel tracer
reconstructed voltage
```

如需 debug，可重建：

$$
V_t
=
0.5+E_t-K_t
$$

但生产 kernel 不保存该 tensor。

### 11.3 CUDA 单算子

覆盖：

```text
[1,197,768]
[1,768]
```

测试：

- T0 poisoned state overwrite；
- T1-T8 连续执行；
- residual branch；
- dense spike；
- P/N pack；
- fine flags；
- tile metadata；
- CUDA Graph replay；
- FP32、FP16、mixed。

### 11.4 共享代码验证

除数值正确性外，必须增加结构测试：

1. 新旧 checkpoint 的模块类型相同；
2. state dataclass 类型相同；
3. runtime API 相同；
4. CUDA kernel symbol 相同；
5. 相同 horizon 下 kernel launch 数相同；
6. Graph node 类型序列相同；
7. 没有 old/new runtime branch；
8. 两种 checkpoint 的 legacy counter 都为零。

## 12. 端到端精度门槛

### 12.1 旧 checkpoint

比较：

```text
historical S6 delta kernel
PyTorch unified endpoint reference
FP32 shared endpoint kernel
FP16 shared endpoint kernel
```

报告：

- T1-T8 Top-1；
- prediction agreement；
- logits max/mean error；
- 每层 spike disagreement；
- tracer disagreement。

### 12.2 新 checkpoint

比较：

```text
native AsyncT reference
W4A2 S0
current allocated-current S6
PyTorch unified endpoint reference
FP32 shared endpoint kernel
FP16 shared endpoint kernel
```

新 checkpoint 的训练合同为 T1-T4，因此主结果报告 T1-T4。

当前新 checkpoint 的 S6 在 T3/T4 有明显漂移，不能将当前 FP16 S6 当成
正确性 oracle。正确 oracle 应是：

```text
相同 W4A2 数值合同下的 unfused unified endpoint reference
```

### 12.3 正式 gate

FP32：

- spike/tracer 应逐层逐 timestep 对齐；
- 任何差异必须定位到具体阈值元素；
- 不允许只看最终 Top-1。

FP16：

- 与相同运算顺序的 FP16 reference 对齐；
- ImageNet-50K 不得出现统计显著的额外精度下降；
- 敏感层进入 mixed precision，但仍走共享 kernel。

## 13. 性能测试与消融

### 13.1 必须测试的版本

| 版本 | 实现 | 用途 |
|---|---|---|
| B0 | 历史 delta DyHT | 旧性能 oracle |
| B1 | 当前 materialized allocated current | 新性能 oracle |
| U1 | FP32 shared endpoint | 公式和共享路径验证 |
| U2 | FP16 shared endpoint | 最终候选 |
| U3 | mixed shared endpoint | 精度敏感 fallback |

旧、新 checkpoint 都测试 U1/U2/U3。

不允许出现：

```text
old-U2
new-U2
```

两份不同 kernel。

### 13.2 Benchmark 协议

固定：

- 同一 RTX 4090；
- batch=1；
- resident input；
- 相同输入；
- 相同 warmup 和 rounds；
- 同进程交错测试；
- 相同 CUDA Graph 或 Device-Tail 合同；
- 同时报告 CUDA event 与 host wall time。

### 13.3 Profile 指标

Nsight Systems：

- kernel 数量；
- pointwise kernel 数量；
- graph node 数；
- Device-Tail 子图时间；
- affine current 中间 kernel 是否归零。

Nsight Compute：

- DRAM bytes；
- L1/L2 sectors；
- achieved occupancy；
- registers/thread；
- branch efficiency；
- instruction count；
- FP16/FP32 ALU 指令；
- pack store throughput。

单独报告：

```text
block norm unified endpoint-STBIF-pack
fc_norm unified endpoint-STBIF-dense
```

## 14. 性能目标

历史 S6 的 DyHT/pack 时间为：

| horizon | DyHT/pack |
|---|---:|
| T1 | 70.701 us |
| T4 | 351.901 us |
| T8 | 737.006 us |

共享 endpoint kernel 删除：

- previous endpoint 计算；
- DyHT subtraction；
- voltage 读写；
- runtime gamma multiply；
- runtime threshold division；
- 新 checkpoint 的 affine current 中间 tensor；
- 新 checkpoint 的额外 pointwise kernel。

阶段目标：

| 指标 | 目标 |
|---|---:|
| T1 DyHT/pack | 55-62 us |
| T4 DyHT/pack | 220-270 us |
| T8 DyHT/pack | 430-540 us |
| recurrent state | 减少约 40% |
| 旧 checkpoint T1 | 争取低于历史 0.479 ms |
| 新 checkpoint T1 | 从约 0.826 ms 降至 0.55-0.65 ms |

这些是目标，不是已经测得的结果。

## 15. FP16 运算顺序风险

数学上：

$$
V_{t-1}
+
\frac{Y_t-Y_{t-1}}{\theta}
$$

与：

$$
0.5+\frac{Y_t}{\theta}-K_{t-1}
$$

严格等价。

但历史 FP16 delta kernel 会对：

- current endpoint；
- previous endpoint；
- subtraction；
- threshold multiply；
- voltage accumulation；

分别舍入。

共享 endpoint kernel 删除这些中间舍入后，临界阈值附近可能出现最后几位差异。

处理顺序：

1. FP32 shared endpoint 验证数学语义；
2. FP16 reference 固定新的运算顺序；
3. 统计阈值附近 spike mismatch；
4. 敏感层使用 FP32 register 或 FP32 endpoint 参数；
5. 不为了复现冗余舍入而恢复 delta 或 voltage；
6. precision policy 按层决定，不按 checkpoint 类型决定。

## 16. 最终验收条件

### 16.1 代码共享

- 新旧 checkpoint 使用同一个 module class；
- 使用同一个 parameter dataclass；
- 使用同一个 state dataclass；
- 使用同一个 runtime API；
- 使用同一个 CUDA extension；
- 使用同一个 kernel symbol；
- 不存在 checkpoint-specific CUDA dispatch。

### 16.2 冗余消除

- `previous_DyHT` 不存在；
- `delta_DyHT` 不存在；
- norm voltage tensor 不存在；
- materialized allocated current 不存在；
- runtime gamma multiply 不存在；
- runtime threshold normalization 不存在。

### 16.3 正确性

- clip containment 在两种 checkpoint 上全部通过；
- FP32 逐层逐 timestep 验证通过；
- FP16/mixed 通过 ImageNet-50K gate；
- 旧 checkpoint T1-T8 完整报告；
- 新 checkpoint T1-T4 完整报告。

### 16.4 性能

- 新旧 checkpoint 都提供相同 breakdown；
- 证明 kernel 数和 graph path 已统一；
- 证明 state bytes 减少；
- 证明 DyHT/pack latency 降低；
- 证明端到端收益来自共享 endpoint kernel。

## 17. 最终生产结构

模型加载阶段：

```text
old checkpoint
    -> implicit impulse current schedule
    -> shared canonicalizer
    -> UnifiedDyHTEndpointParams

new checkpoint
    -> trained current schedule
    -> shared canonicalizer
    -> UnifiedDyHTEndpointParams
```

部署阶段：

```text
UnifiedDyHTEndpointParams
    + input/residual delta
    + UnifiedDyHTEndpointState
    -> unified_dyht_endpoint_stbif_pack_kernel
    -> dense spike / P-N pack
```

进入部署阶段后，kernel 不知道当前使用的是旧 checkpoint 还是新 checkpoint。

这就是本优化的最终边界：

> checkpoint 可以提供不同的参数，但不能获得不同的加速代码。
