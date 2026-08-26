# SNN S7.1：Attention Bias FP16 热路径优化与后续计划

## 1. 结论

S7.1 保留 S7 的 DyHT endpoint、W4A2 linear、QKV ST-BIF、状态布局和
CUDA Graph 合同，只修改带 bias allocation 的 attention neuron
归一化热路径：

```text
S7:
    FP32(score * numerator / denominator + bias)

S7.1:
    FP16_FMA(FP16(score), FP16(numerator / denominator), FP16(bias))
```

在 RTX 4090、refined bias-allocation checkpoint 上，同进程交替 wall-time
结果为：

- T1：`0.505690 -> 0.488252 ms`，减少 `17.438 us`，加速 `3.45%`；
- T4：`2.277017 -> 2.235268 ms`，减少 `41.749 us`，加速 `1.83%`；
- T8：`4.666991 -> 4.591157 ms`，减少 `75.834 us`，加速 `1.62%`。

独立 kernel profile 进一步确认：T1 的 fused AA kernel 从 `96.707 us`
降至 `80.004 us`，减少 `16.703 us`；其他主要 kernel 基本不变。因此
S7.1 的收益来自 AA 热路径，而不是 GPU 频率波动或其他 kernel 的偶然变化。

完整 ImageNet 50K 上，S7.1 相对当前 S7 的 Top-1 最大变化为 T3 的
`-0.296 pp`；T8 为 `+0.114 pp`。S7.1 是数值语义变化，不是逐 bit 等价
优化，但当前完整验证集上的精度变化小于 `0.3 pp`。

## 2. S7 原来的热点

实现位于：

- `bgemm_bench/torch_extension/imma_aa_kernel.cu`
- kernel：`aa_row_fused_vitb_kernel`
- 分支：`has_bias_allocation`

对每个有效 attention score，S7 执行：

$$
z_{r,c}
=
\operatorname{FP32}\left(
    \frac{
        \operatorname{FP32}(s_{r,c})\cdot n
    }{d}
    + b_c
\right)
$$

其中：

- `s[row,col]` 是 INT32 QK accumulator；
- `n / d` 是 `score_scale_num / score_scale_den`；
- `bias[col]` 是逐 timestep 累积的 attention allocated-current bias；
- 随后使用 `normalized_score` 与 `tracer +/- 0.5` 比较并产生
  `-1/0/+1` spike。

ViT-B 单个 block、单个 timestep 的有效 score 数为：

$$
12\times197\times197=465708
$$

全网 12 个 block 为：

$$
12\times12\times197\times197=5588496
$$

因此，即使一次 FP32 除法和加法看起来很小，在 T1 中也会执行约 559 万次。
这正是新 bias-allocation checkpoint 比无 bias 的 compact checkpoint
慢约几十微秒的主要来源。

## 3. S7.1 的实现

### 3.1 图外预计算 FP16 ratio

launch 端只计算一次：

$$
r_h
=
\operatorname{FP16}\left(\frac{n}{d}\right)
$$

CUDA kernel 参数直接携带 `__half score_scale_fp16`。因此 hot loop 中不再
执行逐 score FP32 除法。

### 3.2 kernel 内使用 FP16 FMA

每个 score 改为：

$$
z_h
=
\operatorname{FP16FMA}\left(
    \operatorname{FP16}(s_{r,c}),
    r_h,
    b_{c,h}
\right)
$$

对应 CUDA intrinsic 为：

```cpp
const __half normalized_score_fp16 = __hfma(
    __int2half_rn(current_score),
    score_scale_fp16,
    load_half(attention_bias_prefix, col));
```

`__hfma` 是一次舍入的 FP16 fused multiply-add。随后只把结果转换为 float
进行阈值比较；scale、除法折叠和 bias 加法本身不再使用 FP32。

### 3.3 独立 compile-time mode

S7.1 使用 AA `optimization_mode=11`。模板参数
`kBiasFP16Math=true` 只为 S7.1 实例化，S7 的 FP32 分支仍原样保留。
这样可以避免 runtime branch 把两套算术同时留在同一个 kernel 中，也便于
严格 A/B。

SASS resource usage 显示：

| AA kernel | register/thread | shared/CTA | local memory |
|---|---:|---:|---:|
| S7 FP32 bias math | 48 | 12032 B | 0 |
| S7.1 FP16 bias math | 40 | 12032 B | 0 |

所以收益不只来自删除 FP32 除法，也来自 register 从 48 降到 40 后更短的
依赖链和更低的寄存器压力。

### 3.4 新旧 checkpoint 共用

S7.1 没有复制模型或 runtime：

- 有 attention bias allocation 时，选择 mode 11；
- 没有 bias allocation 的 compact checkpoint 自动回退到 S7 mode 8；
- DyHT endpoint、W4A2 linear 和其余状态路径仍由同一套 S7/S7.1 代码
  处理。

compact checkpoint 的 smoke profile 已通过，T1 正常走 S7 AA 实例，
不会因缺少 bias tensor 失败。

## 4. 实现过程中遇到的问题

### 4.1 kernel ABI 增加 FP16 ratio 后漏改旧调用点

第一版给 `aa_row_fused_vitb_kernel` 增加 `__half score_scale_fp16` 参数，
只修改了 fused after-attention 调用点，漏掉普通 `imma_aa_step_out_cuda`
的调用点，NVCC 报参数数量不匹配。

修复方式是让两个调用点都在 launch 前生成相同的 FP16 ratio；无 bias 的
旧路径虽然不会使用该参数，但 ABI 保持统一。

### 4.2 两次 FP16 舍入与 FP16 FMA 不相同

最初单测使用：

```text
FP16(FP16(score * ratio) + bias)
```

而最终 kernel 使用一次舍入的 `__hfma`：

```text
FP16_FMA(score, ratio, bias)
```

随机测试中 465708 个 score 有 4 个落在不同的舍入边界。测试随后改为
明确模拟 FP16 FMA，而不是把两种数值合同误认为相同。

### 4.3 不能只看 1000 张筛查精度

1000 张筛查中单 timestep 曾出现约 `1 pp` 波动，但完整 ImageNet 50K
验证后最大绝对变化只有 `0.296 pp`。因此小样本只用于快速发现灾难性
回归，最终精度结论使用完整验证集。

## 5. 正式延迟

测量合同：

- GPU：NVIDIA GeForce RTX 4090；
- batch size：1；
- runner：`DeviceTailEarlyExitCUDAGraph`；
- S7/S7.1 在同一进程、同一 GPU 上交替测量；
- 每个 horizon 预热 30 次、正式 300 轮；
- 计时包含 graph replay、Device-Tail 控制与最终同步；
- 外部输入 dtype 转换不计入。

### 5.1 Initial bias-allocation checkpoint

| Horizon | S7 | S7.1 | 节省 | 降幅 |
|---|---:|---:|---:|---:|
| T1 | 0.511286 ms | 0.495262 ms | 16.024 us | 3.13% |
| T2 | 1.108432 ms | 1.084256 ms | 24.177 us | 2.18% |
| T3 | 1.727212 ms | 1.692149 ms | 35.063 us | 2.03% |
| T4 | 2.344815 ms | 2.298719 ms | 46.095 us | 1.97% |
| T5 | 2.962908 ms | 2.906417 ms | 56.491 us | 1.91% |
| T6 | 3.588096 ms | 3.520228 ms | 67.868 us | 1.89% |
| T7 | 4.206861 ms | 4.126949 ms | 79.912 us | 1.90% |
| T8 | 4.826001 ms | 4.737336 ms | 88.665 us | 1.84% |

### 5.2 Refined bias-allocation checkpoint

| Horizon | S7 | S7.1 | 节省 | 降幅 |
|---|---:|---:|---:|---:|
| T1 | 0.505690 ms | 0.488252 ms | 17.438 us | 3.45% |
| T2 | 1.081322 ms | 1.058383 ms | 22.940 us | 2.12% |
| T3 | 1.678864 ms | 1.646752 ms | 32.112 us | 1.91% |
| T4 | 2.277017 ms | 2.235268 ms | 41.749 us | 1.83% |
| T5 | 2.873886 ms | 2.823330 ms | 50.556 us | 1.76% |
| T6 | 3.470908 ms | 3.412022 ms | 58.886 us | 1.70% |
| T7 | 4.068744 ms | 4.000798 ms | 67.946 us | 1.67% |
| T8 | 4.666991 ms | 4.591157 ms | 75.834 us | 1.62% |

T1 的百分比更大，因为 attention bias 算术占一次请求的比例最高；后续
timestep 还要读取和更新更多 recurrent state，FP16 bias 算术的相对占比
下降。

## 6. T1 kernel breakdown

Profiler 使用 `FixedHorizonCUDAGraph` 和 CUDA Event；它不等于上一节的
Device-Tail wall-time 合同，因此只用于归因，不能把两个绝对延迟直接混用。

| 类别 | S7 | S7.1 | S7.1 占比 | 变化 |
|---|---:|---:|---:|---:|
| W4A2 linear | 262.428 us | 262.786 us | 56.49% | +0.358 us |
| fused AA | 96.707 us | 80.004 us | 17.20% | **-16.703 us** |
| DyHT endpoint/pack | 62.447 us | 62.152 us | 13.36% | -0.295 us |
| QKV ST-BIF state | 27.026 us | 26.986 us | 5.80% | -0.040 us |
| patch/head/reduction/其他 | 33.406 us | 33.289 us | 7.16% | -0.117 us |
| device time sum | 482.015 us | 465.218 us | 100% | **-16.797 us** |

S7.1 内部的 W4A2 linear 还可细分为：

| Linear | 时间 | T1 总 device time 占比 |
|---|---:|---:|
| fused FC1 W4A2 + ST-BIF + pack | 87.928 us | 18.90% |
| FC2 | 77.187 us | 16.59% |
| QKV | 57.888 us | 12.44% |
| projection | 39.785 us | 8.55% |
| 合计 | 262.786 us | 56.49% |

## 7. 完整 ImageNet 50K 精度

refined checkpoint、完整 ImageNet validation set、8 个互斥 shard：

| Timestep | S7 Top-1 | S7.1 Top-1 | 变化 |
|---|---:|---:|---:|
| T1 | 68.902% | 68.824% | -0.078 pp |
| T2 | 73.364% | 73.322% | -0.042 pp |
| T3 | 75.846% | 75.550% | -0.296 pp |
| T4 | 76.996% | 76.806% | -0.190 pp |
| T5 | 77.258% | 77.282% | +0.024 pp |
| T6 | 77.304% | 77.328% | +0.024 pp |
| T7 | 77.322% | 77.300% | -0.022 pp |
| T8 | 77.216% | 77.330% | +0.114 pp |

两次评估使用相同的 50000 张图、相同顺序和相同 checkpoint SHA256：

```text
48f2882e4f347e7b622322175a1434eedd1cc626ae8d588a0aa27ff46477e8d8
```

所有 shard 的样本覆盖、state tensor identity、cache seal 和 replay counter
不变量均通过。

为什么精度不是逐 bit 相同：S7.1 会把接近 `tracer +/- 0.5` 的
`normalized_score` 舍入到另一个 FP16 值，从而改变少量 attention spike。
变化会沿 recurrent state 累积，所以 logits 和 prediction 不要求与 S7
完全一致。

## 8. S7.1 之后最值得做什么

当前 T1 的 Amdahl 上限非常清楚：

$$
T_{\mathrm{T1}}=465.218\ \mu s
$$

其中 W4A2 linear 占 `56.49%`，AA 占 `17.20%`，DyHT endpoint/pack 占
`13.36%`。后续不能继续把全部精力放在已经缩短到 80 us 的 AA 上。

### P0：预计算整数 attention cutoff，兼顾更快和 S7 bit-exact

这是最优先的正确性/性能联合候选。

对每个 timestep、column 和 tracer 状态，在图外预计算：

$$
C^+_{t,c,q}
=
\min\left\{
s\in\mathbb{Z}\mid
\operatorname{S7FP32}(s,t,c)\ge q+0.5
\right\}
$$

以及：

$$
C^-_{t,c,q}
=
\min\left\{
s\in\mathbb{Z}\mid
\operatorname{S7FP32}(s,t,c)\ge q-0.5
\right\}
$$

运行时只执行 INT32 score 与 cutoff 的整数比较。由于 Q/K tracer 有界，
可枚举全部可能 score 并按 S7 的真实 FP32 表达式生成表，因此能够做到：

- 不执行 FP32/FP16 scale、除法和 bias 加法；
- 恢复 S7 的逐 score spike 决策；
- positive/negative cutoff 可打包成一个 32-bit load；
- 表很小，可驻留 L2/constant-friendly 只读区域。

验收目标：

- 与 S7 的 attention tracer、packed P/N 和最终 logits 逐 bit 相同；
- AA kernel 至少再减少 `4 us`，否则不替换 S7.1 FP16 FMA。

风险是额外 cutoff load 可能抵消算术收益，因此必须用同进程 A/B 判断，
不能只看理论指令数。

### P1：普通 W4A2 linear 的压缩/非对称 pipeline

QKV、projection 和 FC2 合计：

$$
57.888+39.785+77.187=174.860\ \mu s
$$

当前普通 linear 的主要 residency 限制仍是 shared memory：

- QKV/FC2 约 `41 KiB/CTA`；
- projection 约 `45 KiB/CTA`；
- 因此通常只能驻留 2 CTA/SM；
- register 仍有余量。

最值得测试的不是直接删除 double buffer，而是：

1. K256 双 stage，把单 stage 的 A/W tile 同时减半；
2. 非对称 pipeline，只双缓冲 latency 更敏感的 operand；
3. 分 weight-plane staging，避免四个 W4 plane 同时占用完整 shared stage；
4. 目标把显式 shared 压到约 `32 KiB` 以下，比较 2 CTA 与 3 CTA/SM。

若 ordinary linear 整体缩短 10%，T1 理论可减少：

$$
174.860\times10\%=17.486\ \mu s
$$

即约 `3.76%` 端到端，优先级高于继续微调 AA。

### P2：fused FC1 的受控 partial state prefetch

fused FC1 当前为 `87.928 us`。S6 已证明完整 steady-state prefetch 会增加
register live range并形成负优化；下一轮只应预取少量下一 iteration 的
`voltage/tracer`，并保持：

$$
R_{\mathrm{thread}}\le80
$$

候选包括：

- 每次只预取下一组 1--2 个 state item；
- 地址在 epilogue 内重算，不保存长生命周期 index 数组；
- 保留已有 shared transpose 和 half2 scale/bias。

验收目标为 fused FC1 至少减少 `3 us`，否则不保留。

### P3：AA after-attention epilogue 的剩余 FP32 arithmetic

S7.1 只改了 attention-score bias。AA 的 AV/after-attention epilogue 仍有：

```text
float(delta) * output_scale + after_attn_bias
scaled * reciprocal
voltage + normalized
```

可测试两条路径：

1. FP16/half2 FMA 和 voltage 更新；
2. 将 `output_scale / threshold` 图外合并为一个 FP16 factor。

这部分元素数约为 attention score 的三分之一，因此预期收益低于本次
`16.7 us`，并且同样会改变阈值附近的 spike。若要求 bit-exact，优先考虑
像 P0 一样预计算整数或定点 cutoff，而不是直接换 FP16。

### P4：DyHT endpoint/pack 的 half2 与布局优化

DyHT endpoint/pack 仍占 `62.152 us`。候选为：

- 相邻 channel 的 `scale_over_threshold`、endpoint bias 和 cumulative
  input 使用 half2；
- residual add 与 cumulative update 合并成同一向量 load/store；
- 分别 A/B row-block 4/8/16，避免只按理论 occupancy 选 block；
- 保持 endpoint table、cumulative input 和 tracer 的现有共享合同。

若该类缩短 10%，T1 只减少约 `6.2 us`，因此优先级低于 W4A2 linear，
但高于 patch/head 小算子。

### P5：QKV ST-BIF 与尾部小算子

QKV ST-BIF state 为 `26.986 us`，其他小算子合计 `33.289 us`。

可测试：

- QKV voltage/tracer 的更宽向量 IO；
- 将最后的 residual add 与下一 DyHT endpoint 输入消费融合；
- 把 token mean、fc_norm endpoint 和 head 输入整理成一个固定形状 kernel；
- 保留 Device-Tail 控制与网络计算的边界，不把控制用 FP32 tensor
  误记为网络 FP32。

这些方向单项上限较小，应在 P0/P1 后进行。

## 9. 不建议的方向

- 不要恢复 materialized allocated current、previous DyHT 或独立 voltage；
- 不要为了提高 occupancy 直接删除 W4A2 double buffering，已有 A/B 是
  负优化；
- 不要把 S7.1 的精度变化描述为 bit-exact；
- 不要把 profiler 的 `0.470 ms` 与 Device-Tail wall-time 的
  `0.488 ms` 当成同一协议；
- 不要只根据 register 数判断性能，普通 linear 当前首先受 shared memory
  限制。

## 10. 测试与复现

### 10.1 回归测试

新增测试：

```text
test_s7_1_attention_bias_uses_fp16_normalization
```

它直接验证 mode 11 的 attention tracer 与 FP16 FMA oracle 一致。
AA、output-pack 和 deploy hook 相关测试合计 27 项通过；SASS 测试需要把
`/usr/local/cuda/bin` 放入 `PATH` 以找到 `cuobjdump`。

### 10.2 延迟

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s7_1.py \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --samples 1000 \
  --warmup 30 \
  --rounds 300 \
  --skip-early-exit
```

### 10.3 Kernel profile

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/profile_stepwise_cuda_graph.py \
  --snn-opt-variant S7.1 \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --native-dyht-stbif \
  --native-aa-output-pack \
  --native-w4-fc1-stbif \
  --horizon 1 \
  --warmup 30 \
  --timing-rounds 300 \
  --replays 20
```

## 11. Artifacts

- Initial checkpoint 延迟：
  `bgemm_bench/results/snn_s7_s7_1_initial_biasalloc_gpu0_20260807.json`
- Refined checkpoint 延迟与 1000 张筛查：
  `bgemm_bench/results/snn_s7_s7_1_refined_biasalloc_gpu0_20260807.json`
- S7 T1 profile：
  `bgemm_bench/results/profiles/s7_refined_biasalloc_t1_gpu0_20260807.json`
- S7.1 T1 profile：
  `bgemm_bench/results/profiles/s7_1_refined_biasalloc_t1_gpu0_20260807.json`
- S7 完整 ImageNet 50K：
  `bgemm_bench/results/s7_refined_current_imagenet50k_8gpu/summary.json`
- S7.1 完整 ImageNet 50K：
  `bgemm_bench/results/s7_1_refined_imagenet50k_8gpu/summary.json`
