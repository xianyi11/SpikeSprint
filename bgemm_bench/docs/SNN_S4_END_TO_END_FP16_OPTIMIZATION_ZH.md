# SNN S4：普通 W4A2 与时序状态的 FP16 优化记录

## 1. 结论

S4 在 S3 上继续优化普通（非融合）W4A2 QKV、projection、FC2，以及
QKV/DyHT 时序状态。RTX 4090、同进程、同 GPU、100 对交错 CUDA Event
测试结果为：

| horizon | S3 | S4 | 节省 | 降低 | speedup |
|---|---:|---:|---:|---:|---:|
| T1 | 0.609280 ms | **0.587776 ms** | 21.504 us | 3.53% | 1.0366x |
| T2 | 1.325872 ms | **1.249280 ms** | 76.592 us | 5.78% | 1.0613x |
| T3 | 2.077696 ms | **1.922512 ms** | 155.184 us | 7.47% | 1.0807x |
| T4 | 2.823616 ms | **2.596864 ms** | 226.752 us | 8.03% | 1.0873x |
| T5 | 3.571712 ms | **3.265488 ms** | 306.224 us | 8.57% | 1.0938x |
| T6 | 4.311040 ms | **3.941376 ms** | 369.664 us | 8.57% | 1.0938x |
| T7 | 5.058560 ms | **4.612096 ms** | 446.464 us | 8.83% | 1.0968x |
| T8 | 5.806912 ms | **5.289984 ms** | 516.928 us | 8.90% | 1.0977x |

收益随 timestep 累积，说明 S4 不只是优化 T1 初始化。T8 最终 Top-1
为 78.6%，S3 为 78.4%；在当前 1000 张固定样本上没有观察到最终精度下降。
但 S4 改变了 FP16 舍入位置，并不是 bitwise-exact 优化。

## 2. S4 的实际数据流

S4 没有融合 QKV linear 和 QKV ST-BIF；二者仍是两个独立 CUDA kernel。
主数据流如下：

```text
FP32 patch embedding
  -> 一次 FP32->FP16
  -> W4A2 QKV，FP16 scale/bias/output
  -> 独立 QKV ST-BIF，FP16 QKV/voltage，INT8 tracer，输出 A2 pack
  -> fused IMMA AA + after-attention pack
  -> W4A2 projection，FP16 scale/bias/output
  -> block DyHT-ST-BIF-pack，FP16 residual/cumulative/voltage/scale
  -> fused FC1 W4A2+ST-BIF+pack（继承 S3）
  -> W4A2 FC2，FP16 scale/bias/output
  -> FP16 residual/state stream
  -> FP16 mean/fc_norm
  -> 一次 FP16->FP32
  -> FP32 classifier/head
```

需要准确区分两个概念：

- transformer block 中可物化的 QKV、projection、FC2、residual 和神经元状态
  已改为 FP16；
- 当前 IMMA AA kernel 的内部 accumulator/scale-restore workspace 仍为 FP32，
  随后直接生成下一消费者的 A2 P/N pack。它不是一个跨 block 保存的 FP32
  dense residual，但仍是剩余的 FP32 临时 workspace。

因此 S4 更准确的名称是“端到端 FP16 transformer residual/state stream”，
而不是“整个网络没有任何 FP32 临时量”。

## 3. 普通 W4A2 QKV/projection/FC2

实现位于
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu) 和
[native_w4_bgemm.py](../torch_extension/native_w4_bgemm.py)。

保留的已有优化：

- CTA 为 `M32 x N64`；
- packed A2/W4 使用两级 `cp.async` K-tile 双缓冲；
- BMMA accumulator 保持在寄存器中；
- QKV、projection、FC2 不与后续 ST-BIF 融合。

S4 新增：

- weight scale、bias 从 FP32 缓存为 FP16；
- accumulator 在 epilogue 中直接乘 FP16 scale、加 FP16 bias；
- dense output 使用 `half2` 写回，不再物化 FP32 output；
- runtime 分别缓存“有 bias”和“无 bias”的参数版本，CUDA Graph capture
  后不产生 cache miss。

QKV 和 FC2 使用直接 fragment-owned FP16 epilogue。projection 的
`K=N=768` 采用 4 KiB FP16 shared transpose，再由 consumer warp 做连续
`half2` 写回。

第一版曾让 projection 也直接由 accumulator owner 写回。单算子交错测试中
它从 9.760 us 退化到 12.246 us，原因是 projection 的 fragment 到行列映射
导致跨 warp 的 output store 不连续。最终版本只给 projection 恢复 4 KiB
FP16 transpose；最新交错直发测试为 9.175 -> 9.061 us，不再保留负优化。

## 4. QKV state 和 block DyHT

QKV state 实现在
[native_qkv_stbif_kernel.cu](../torch_extension/native_qkv_stbif_kernel.cu)：

- QKV delta 和 voltage 使用 FP16；
- 用 `half2` 连续预取、加载和写回；
- threshold reciprocal 在 host/runtime 预计算，kernel 内做 FP16 multiply；
- cumulative/tracer 继续使用 INT8；
- T1 初始化 kernel 与后续 steady-step kernel 均有 FP16 版本。

block DyHT-ST-BIF-pack 实现在
[dyht_stbif_pack_kernel.cu](../torch_extension/dyht_stbif_pack_kernel.cu)：

- input、residual output、alpha/beta/gamma、cumulative input、voltage 和
  spike workspace 使用 FP16；
- INT8 tracer 与 P/N packed activation 保持不变；
- reciprocal 预计算后用乘法替代逐元素除法；
- 延续按四行分组的 state 预取，减少同一 CTA 内的重复 state transaction。

这些修改没有减少 W4A2 BMMA 数量，也没有减少 QK/AV 次数；收益来自
epilogue、状态和 residual traffic，而不是删掉模型算子。

## 5. 同卡 kernel breakdown

以下 S3/S4 profile 均在同一张 RTX 4090 上顺序采集。数值是 CUDA Graph
replay 内的 kernel device-time；它用于解释来源，不替代上一节的交错
端到端中位数。

### T1

| 类别 | S3 | S4 | S4 节省 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 260.498 us | **222.540 us** | **37.958 us** |
| fused FC1 W4A2+ST-BIF+pack | 108.756 us | **105.266 us** | 3.491 us |
| fused AA | **66.360 us** | 66.683 us | -0.323 us |
| block DyHT-ST-BIF-pack | 66.373 us | **65.141 us** | 1.232 us |
| QKV ST-BIF state | **26.357 us** | 26.965 us | -0.608 us |
| patch convolution | 42.573 us | **41.942 us** | 0.630 us |
| cast/head/reduction/其他 | **37.930 us** | 53.127 us | -15.197 us |
| **device-time 合计** | **608.847 us** | **581.664 us** | **27.183 us** |

T1 的主收益非常明确：普通 W4A2 FP16 output 路径节省 37.958 us。状态刚
初始化一次，FP16 state traffic 尚未积累，因此 QKV state 与 DyHT 在 T1
只有约 0.6 us 的净收益。“其他”多出的 15.2 us 并不主要来自 attention：
其中 13.456 us 是 S4 fused FC1 路径意外重新计算 bias 导致的 12 个冗余
FP32 multiply kernel，4.045 us 是两个真实 FP32/FP16 边界；head、mean
reduction 和 add 合计反而略快。详细归因见 5.1 节。

普通 W4A2 的 222.540 us 又可拆为：

- QKV/FC2 direct FP16 epilogue：约 174.1 us；
- projection FP16 shared-transpose epilogue：约 48.5 us。

### T4

| 类别 | S3 | S4 | S4 节省 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 1023.001 us | **881.234 us** | **141.767 us** |
| fused FC1 W4A2+ST-BIF+pack | 579.920 us | **555.936 us** | 23.984 us |
| fused AA | 581.093 us | **559.261 us** | 21.832 us |
| block DyHT-ST-BIF-pack | 424.714 us | **338.041 us** | **86.674 us** |
| QKV ST-BIF state | 192.926 us | **168.052 us** | **24.874 us** |
| patch convolution | 42.190 us | **42.008 us** | 0.182 us |
| cast/head/reduction/其他 | **92.541 us** | 133.086 us | -40.545 us |
| **device-time 合计** | **2936.387 us** | **2677.618 us** | **258.768 us** |

到 T4 后，FP16 DyHT 和 QKV state 合计节省 111.548 us，证明状态优化对
中间 timestep 是通用的。普通 W4A2 仍是最大单项收益。

S4 没有修改 AA 数学或 AA kernel，也没有再次修改 S3 fused FC1；表中这两类
的差值应视为同卡进程间的 cache/频率联动，不能计入 S4 的独立因果收益。

### 5.1 cast/head/reduction/其他为什么增加

沿用上表完全相同的分类口径，把“其他”再次按 kernel 名称拆开：

#### T1

| 子项 | S3 | S4 | S4-S3 |
|---|---:|---:|---:|
| 冗余 FC1 bias rescale | 0.000 us | **13.456 us** | **+13.456 us** |
| FP32/FP16 cast | 0.000 us | **4.045 us** | **+4.045 us** |
| classifier head | 8.904 us | **8.078 us** | -0.826 us |
| residual/logit add | 5.976 us | **4.837 us** | -1.139 us |
| token mean reduction | 4.867 us | **4.705 us** | -0.162 us |
| fc_norm DyHT | 3.887 us | **3.734 us** | -0.152 us |
| embedding cat | 3.768 us | **3.733 us** | -0.035 us |
| terminal argmax | 2.923 us | **2.898 us** | -0.026 us |
| fill/memcpy/profiler CUDA rows | 7.605 us | 7.641 us | +0.036 us |
| **合计** | **37.930 us** | **53.127 us** | **+15.197 us** |

#### T4

| 子项 | S3 | S4 | S4-S3 |
|---|---:|---:|---:|
| 冗余 FC1 bias rescale | 0.000 us | **26.656 us** | **+26.656 us** |
| FP32/FP16 cast | 0.000 us | **17.894 us** | **+17.894 us** |
| classifier head | 27.840 us | **26.924 us** | -0.916 us |
| token mean reduction | 19.638 us | **18.523 us** | -1.115 us |
| fc_norm DyHT | 18.461 us | **16.923 us** | -1.538 us |
| residual/logit add | 12.159 us | **11.979 us** | -0.180 us |
| embedding cat | 3.774 us | **3.733 us** | -0.042 us |
| terminal argmax | 2.974 us | **2.905 us** | -0.069 us |
| fill/memcpy/profiler CUDA rows | 7.695 us | 7.549 us | -0.146 us |
| **合计** | **92.541 us** | **133.086 us** | **+40.545 us** |

所以结论不是“FP16 让 head/reduction 变慢”。实际情况相反：

- classifier head：T1 快 0.826 us，T4 快 0.916 us；
- mean reduction：T1 快 0.162 us，T4 快 1.115 us；
- residual/logit add：T1 快 1.139 us，T4 快 0.180 us；
- 增量几乎全部由冗余 FC1 bias rescale 和显式 dtype boundary 构成。

#### 根因 1：S4 漏掉了 fused FC1 的预计算 bias 分支（已修复）

`DeltaLinear` 构造时已经把常量 `bias / realization_steps` 保存为
`_realized_bias`。普通 S2/S3 fused FC1 会直接复用它：

```python
if variant in {"S2", "S3", "S4"}:
    bias = self.fc1._realized_bias
```

修复前 S4 没有包含在这个集合中，于是落入：

```python
bias = self.fc1.linear.bias / self.fc1.realization_steps
```

对应代码位于
[eval_snn_timesteps.py](../scripts/eval_snn_timesteps.py) 的
`SNNMlp.forward()`。

这会在 realization window 的 T1、T2 对 12 个 block 各启动一次 FP32
elementwise multiply：

- T1：12 个 kernel，13.456 us；
- T2 累计后：24 个 kernel，约 26.656 us；
- T3 以后不再生成新 kernel，因此 T4/T8 都只累计 24 个。

CUDA 执行顺序也确认每个 multiply 都位于
`norm2 DyHT -> multiply -> fused FC1` 之间，不是 AA scale。更重要的是，
`native_w4_fc1_stbif_step()` 已经缓存并实际使用 FP16 bias；稳态 replay
中的这份新 FP32 临时 bias 不会改变 fused kernel 输入，因此这是纯控制/
带宽负担，不是数值语义所需的计算。额外检查 12 个 block 均满足：

```text
dynamic bias == _realized_bias                         （FP32 bitwise）
dynamic bias.half() == native fused-FC1 cached bias   （FP16 bitwise）
```

所以复用 `_realized_bias` 不需要改变当前 fused FC1 数值。

现在 production S4 已恢复 `_realized_bias` 复用，并直接在真正的 S4.2
Device Tail runner 上完成同进程 A/B，而不是从 S4 profile 外推。

| horizon | 修复前 S4.2 | 当前 S4.2 | median 节省 |
|---|---:|---:|---:|
| T1 | 0.607148 ms | **0.596818 ms** | 10.330 us |
| T2 | 1.273126 ms | **1.250121 ms** | 23.005 us |
| T3 | 1.948316 ms | **1.926889 ms** | 21.428 us |
| T4 | 2.622135 ms | **2.603512 ms** | 18.624 us |
| T5 | 3.296260 ms | **3.278493 ms** | 17.767 us |
| T6 | 3.974746 ms | **3.957434 ms** | 17.312 us |
| T7 | 4.644127 ms | **4.629741 ms** | 14.387 us |
| T8 | 5.318032 ms | **5.304436 ms** | 13.596 us |

Graph 节点从 T1 的 123 降为 111、T2 的 118 降为 106；T3--T8 均保持
104。即前两步恰好各删除 12 个 multiply kernel，结构证据与 12 个 block
完全对应。

500 张 validation 真实早退（每样本 3 次取 median）中，mean 从
3.358886 ms 降为 **3.341665 ms**，节省 **17.221 us（0.513%）**；
median 从 2.627834 ms 降为 **2.608960 ms**。两者都是 76.6% Top-1、
平均退出 T5.086，退出 timestep、prediction、margin 全部一致。固定
T1--T8 logits 均 bitwise exact。

因此原来的 26.656 us 是 24 个独立 kernel device-time 的相加上限，不是
S4.2 端到端 wall-time 保证。Device Tail graph 的调度、同步和 GPU
频率联动后，直接实测收益为 13.6--23.0 us；应以直接 A/B 为准。完整原始
数据见
[snn_s4_2_bias_reuse_ab_gpu0_20260806.json](../results/snn_s4_2_bias_reuse_ab_gpu0_20260806.json)。

#### 根因 2：S4 新增两个真实 dtype boundary

每个 timestep 都有：

1. patch/embedding 后 `[1,197,768]` 的 FP32 -> FP16，在
   [eval_snn_timesteps.py](../scripts/eval_snn_timesteps.py) 中显式执行；
2. `fc_norm` 后 `[1,768]` 的 FP16 -> FP32，由
   [deploy_runtime.py](../deploy_runtime.py) 的 FP32 classifier fallback
   执行。

实测：

| boundary | T1 | T4 累计 |
|---|---:|---:|
| FP32 -> FP16 transformer ingress | 2.114 us | 10.160 us |
| FP16 -> FP32 classifier ingress | 1.931 us | 7.734 us |
| **合计** | **4.045 us** | **17.894 us** |

第二个 cast 只有 768 个元素，1.9 us 几乎全是 kernel launch 成本；第一个
cast 搬运 151,296 个元素，同时有 launch 和显存流量成本。这两项才是 S4
FP16 stream 的真实边界成本。

可行的后续方向按优先级为：

1. 已完成：S4 fused FC1 复用 `_realized_bias`，删除 24 个冗余 kernel；
2. 下一优先级：让 patch/embedding 直接物化 FP16，或把 assemble 与 cast
   融合；
3. 将 `fc_norm` dense output cast 与 classifier 融合，或者使用
   FP16 input、FP32 accumulate 的 head；
4. 不要优先优化 mean/head 本体，因为现有 profile 显示它们没有退化。

S4.2 只改变 timestep graph 的发起方式，没有改变 S4 模型数学。当前
S4.2 已包含 bias 修复，但仍继承两个真实 dtype boundary；额外的 fused
margin/tail-launch 开销应单独计入 early-exit 控制开销，不能混入这里的
S3/S4 模型 kernel 对比。

## 6. 与 QANN P2 的 T1 消融比较

P2 是 W4A4 QANN baseline，S4 是 W4A2 SNN。下面只用于解释性能来源，
不能当作同精度 Pareto 比较：

| T1 类别 | S4 | QANN P2 | P2 - S4 |
|---|---:|---:|---:|
| 48 个主要 linear | **327.8 us** | 571.3 us | +243.5 us |
| attention producer-consumer | 93.6 us | **80.8 us** | -12.8 us |
| block state/pointwise | 65.1 us | **26.6 us** | -38.5 us |
| patch/head/cast/reduction/其他 | 95.1 us | **45.4 us** | -49.7 us |
| kernel device-time 合计 | **581.7 us** | 724.1 us | +142.4 us |
| CUDA Event median | **0.5878 ms** | 0.7310 ms | +143.2 us |

S4 的 T1 优势仍完全来自 W4A2 linear：243.5 us 的 linear 优势覆盖了
约 101 us 的 SNN state、attention 和边界额外成本。P2 的 timing boundary
不含 S4 graph 内的 captured D2D 与 argmax，所以这个结论对 S4 仍偏保守。

精度坐标并不相同：S4 T1 为 35.9%，P2 单步 QANN 为 77.2%。与 P2 精度
更接近的是 S4 T4（78.0%），此时 S4 为 2.5969 ms，不能声称 Pareto
dominance。该表的用途是 W4A2/W4A4 和 state overhead 消融。

## 7. 1000 张 ImageNet 精度

两条路径使用相同 checkpoint、seed=1701 和相同 1000 张固定样本：

| timestep | S3 Top-1 | S4 Top-1 | S4-S3 | 预测一致率 |
|---|---:|---:|---:|---:|
| T1 | 37.4% | 35.9% | -1.5 pp | 66.7% |
| T2 | 60.4% | 61.8% | +1.4 pp | 83.2% |
| T3 | 73.3% | 72.9% | -0.4 pp | 91.6% |
| T4 | 77.5% | 78.0% | +0.5 pp | 94.3% |
| T5 | 78.6% | 78.5% | -0.1 pp | 94.1% |
| T6 | 78.6% | 78.9% | +0.3 pp | 94.7% |
| T7 | 79.1% | 78.5% | -0.6 pp | 94.0% |
| T8 | 78.4% | **78.6%** | +0.2 pp | 94.5% |

可以得出的严格结论是：

- 当前 1000 张样本上，最终 T8 accuracy 没有下降；
- 中间 timestep 的预测发生变化，尤其 T1 为 -1.5 pp；
- 这不能证明总体精度严格等价；正式 release 仍应补 50K ImageNet。

## 8. CUDA replay 能否中间早退

当前
[cuda_graph_inference.py](../cuda_graph_inference.py) 的
`FixedHorizonCUDAGraph` **不能在一次 replay 中间早退**。

原因：

1. capture 时把固定 horizon 的所有 timestep 静态展开为一个 graph；
2. `replay()` 只调用一次 `self.graph.replay()`，会提交完整 graph；
3. `logit_series[t]` 虽然在设备上保存了中间 logits，但 host 只有整个
   replay 完成后才能安全读取；
4. contract 明确拒绝用不同 horizon replay 已捕获的 graph。

S4.1 已新增 `StepwiseEarlyExitCUDAGraph`，采用这里提出的逐 timestep
路线：

- T1 graph 负责 reset/ingress；
- T2--T8 graph 只推进固定地址的 persistent state；
- 每步计算 cumulative-logit top1-top2 margin，并同步到 host；
- 达到阈值立即返回，下一请求重新从 T1 graph 开始。

100 对实测中，强制跑满 T8 的检查开销为 331.662 us / 6.29%。500 张
validation 的真实动态 replay 平均退出在 T5.086，mean latency 从
5.281523 降至 3.529137 ms，Top-1 从 76.8% 变为 76.6%。

完整结果见
[SNN_S4_1_EARLY_EXIT_ZH.md](SNN_S4_1_EARLY_EXIT_ZH.md)。

S4.2 进一步将上述 host 控制改为 Device Graph Tail Launch：

- host 每个请求只启动 T1 graph；
- GPU fused top-2/margin/threshold kernel 决定退出或 tail-launch 下一张
  graph；
- 每个请求不再有中间 host decision sync，结束后只同步一次；
- 强制 T8 的控制开销从 326.963 us / 6.18% 降至
  **54.983 us / 1.04%**；
- 500 张 validation 的真实 early-exit mean 为 3.375051 ms，相比固定
  S4 降低 36.16%。

完整实现和数据见
[SNN_S4_2_DEVICE_TAIL_EARLY_EXIT_ZH.md](SNN_S4_2_DEVICE_TAIL_EARLY_EXIT_ZH.md)。

仍不能直接串联旧的 T1/T2 完整 `FixedHorizonCUDAGraph`，因为每张 graph
都会 reset state。S4.1 使用的是一张 reset graph 加七张无 reset 的
continuation graph；S4.2 保留同样的 state 语义，只把 continuation graph
的发起方从 host 改为 GPU。

## 9. 验证与复现

S4/S4.1 相关回归测试共 67 项通过：

```bash
CUDA_VISIBLE_DEVICES=7 pytest -q \
  tests/test_cuda_graph_inference.py \
  tests/test_native_w4.py \
  tests/test_native_qkv_stbif.py \
  tests/test_dyht_stbif_pack.py \
  tests/test_dyht_deploy_integration.py \
  tests/test_aa_output_pack_deploy_integration.py
```

关键 artifacts：

- [S3/S4 T1-T8 同卡交错延迟](../results/snn_s3_s4_final_same_process_t1_t8_gpu0.json)
- [S3/S4 1000 张精度](../results/snn_s3_s4_accuracy1000_t1_t8_gpu5.json)
- [S3 T1 同卡 profile](../results/profiles/snn_s3_final_profile_t1_gpu0_20260806.json)
- [S4 T1 同卡 profile](../results/profiles/snn_s4_final_profile_t1_gpu0_20260806.json)
- [S3 T4 同卡 profile](../results/profiles/snn_s3_final_profile_t4_gpu0_20260806.json)
- [S4 T4 同卡 profile](../results/profiles/snn_s4_final_profile_t4_gpu0_20260806.json)
- [普通 kernel 交错 A/B](../results/profiles/snn_s4_component_interleaved_ab_gpu4_20260806.json)

复现脚本：

- [benchmark_snn_s0_s1.py](../scripts/benchmark_snn_s0_s1.py)
- [profile_stepwise_cuda_graph.py](../scripts/profile_stepwise_cuda_graph.py)
- [evaluate_snn_s2_s3.py](../scripts/evaluate_snn_s2_s3.py)
- [benchmark_snn_s4_components.py](../scripts/benchmark_snn_s4_components.py)

## 10. S4.3 全网络浮点张量 FP16 更新

S4.3 在当前 S4.2 Device Tail 路径上继续把 patch/embedding、AA
scaled workspace、after-attention state、classifier 和 logits 改为
FP16。dtype audit 中 network FP32 elements 已从 96,273,126 降到 0；
16 个 FP32 threshold 元素属于 Device Tail 调度控制，单独统计。

直接使用 FP16 cuDNN patch convolution 曾使 T1 退化约 192.5 us。最终把
无重叠 `kernel=stride=16` patch convolution 等价改写为 FP16 Tensor Core
GEMM，patch 主计算从 224.279 us 降到 7.877 us。

正式 1000 张样本中，固定 T8 latency 从 5.307494 ms 降到
**5.127342 ms**，Top-1 从 78.6% 变为 **78.4%**。完整 T1--T8、
kernel breakdown、早退结果和 dtype 审计见
[SNN_S4_3_ALL_FP16_OPTIMIZATION_ZH.md](SNN_S4_3_ALL_FP16_OPTIMIZATION_ZH.md)。
