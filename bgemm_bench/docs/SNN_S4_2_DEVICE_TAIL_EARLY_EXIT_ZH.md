# SNN S4.2：Device Graph Tail Launch 早退优化

## 1. 结论

S4.2 已将 S4.1 的逐 timestep host 控制改为 CUDA Device Graph Tail
Launch。host 每个请求只启动 T1 graph 一次，后续 T2--T8 是否执行由 GPU
上的置信度 kernel 决定。

RTX 4090、batch=1、相同进程交错测试的核心结果：

| 模式 | T8 median | 相对固定 S4 |
|---|---:|---:|
| S4 固定 T8 graph | 5.289170 ms | 基线 |
| S4.1 host 每步检查 | 5.616133 ms | +326.963 us / +6.18% |
| 原始 S4.2 device tail launch（bias 修复前） | **5.344153 ms** | **+54.983 us / +1.04%** |

S4.2 相比 S4.1 在强制 T8 时节省 271.980 us，消除了约 83.2% 的控制
开销。使用原 S4.1 阈值在 500 张 validation 样本上真实早退时：

| 模式 | mean | median | P90 |
|---|---:|---:|---:|
| S4 固定 T8 | 5.287058 ms | 5.278078 ms | 5.283713 ms |
| S4.1 host early exit | 3.550178 ms | 2.769358 ms | 5.629208 ms |
| 原始 S4.2 device-tail early exit（bias 修复前） | **3.375051 ms** | **2.641105 ms** | 5.350130 ms |

S4.2 相对固定 S4 的平均延迟降低 36.16%，相对 S4.1 再加速 1.0519x。

上述表格保留 Device Tail Launch 首次实现时的横向结果。当前 production
S4.2 已进一步复用 fused FC1 的预计算 bias。直接用两套实际 S4.2 graph
同进程 A/B 后，真实早退 mean 为 **3.341665 ms**，比修复前基线再节省
**17.221 us（0.513%）**；固定 T8 median 为 **5.304436 ms**。完整数据见
第 8 节。

## 2. 为什么不再需要每步 host sync

S4.1 的控制链是：

```text
host launch T1
  -> GPU top-2/margin
  -> D2H
  -> host synchronize + 判断
  -> host launch T2
  -> ...
```

它每个 timestep 都跨越一次 GPU/CPU 控制边界。即使 margin 计算很小，
submission、D2H 和同步仍会累计到约 327 us。

S4.2 的控制链是：

```text
host launch T1 graph
  -> SNN T1
  -> GPU fused top-2 + margin + threshold
  -> 未退出：cudaGraphLaunch(T2, cudaStreamGraphTailLaunch)
  -> SNN T2
  -> ...
  -> 退出或到 T8
  -> 最终 status/margin D2H
  -> host synchronize 一次
```

因此每个请求的 host decision sync 从最多 8 次变为 0，最终只保留一次
同步。S4.2 仍然是 CUDA Graph replay；只是 T2--T8 从 host replay 改为
前一个 graph 在 GPU 上 tail-launch 下一个 graph。

## 3. 实现

主要代码：

- [cuda_graph_inference.py](../cuda_graph_inference.py)：
  `DeviceTailEarlyExitCUDAGraph` 管理八张 graph、固定地址 recurrent state、
  policy buffer 和 replay 接口。
- [device_tail_graph.cpp](../torch_extension/device_tail_graph.cpp)：
  capture、以 `cudaGraphInstantiateFlagDeviceLaunch` 实例化并 upload graph，
  最终提交 T1 和同步结果。
- [device_tail_graph_kernel.cu](../torch_extension/device_tail_graph_kernel.cu)：
  fused top-2、margin、threshold decision 和
  `cudaStreamGraphTailLaunch`。
- [device_tail_graph.py](../torch_extension/device_tail_graph.py)：
  编译和加载 C++/CUDA extension。

八张 graph 共享同一组固定地址 tensor：

- graph 0：清空 status、ingress D2D、reset、T1、置信度判断；
- graph 1--7：延续上一 graph 留下的 state，执行 T2--T8 和置信度判断；
- `next_graph_handles[t]` 保存下一张 device-launchable graph 的 exec handle；
- threshold、`min_timestep` 和 `max_timestep` 放在 device buffer；
- policy 不变时不重复 H2D 更新。

置信度 kernel 使用一个 CTA 处理 batch，每个样本先做 warp-shuffle top-2
reduction，再做 CTA 级合并。batch>1 仍采用整批退出：所有样本都达到阈值
才停止。

## 4. Graph 与运行时合同

首次 Device Tail benchmark（bias 修复前）中 S4.2 graph 的节点类型为：

| graph | kernel nodes | memcpy nodes |
|---|---:|---:|
| T1 | 123 | 2 |
| T2 | 118 | 0 |
| T3--T8（每张） | 104 | 0 |

这些 graph 只包含 device-launch 支持的 kernel/memcpy 节点。capture 后还
验证了：

- native cache 已 sealed；
- replay 不产生新 allocation 或 cache miss；
- state/workspace tensor identity 不变；
- Python runtime counter 在 replay 中冻结；
- 最多执行 8 次 confidence reduction 和 7 次 device tail launch；
- host decision sync 为 0；
- 结束时执行两笔 D2H：连续 status 和 margin trace，然后同步一次。

当前环境为 PyTorch 2.4.0 + CUDA 12.1，不需要升级 PyTorch，也没有依赖
CUDA conditional graph node。

## 5. 固定 T1--T8 机制开销

每个 horizon 都比较三条数值相同的路径：

- S4：单张 fixed-horizon graph；
- S4.1：host 每步 replay、同步并检查；
- S4.2：host 只启动 T1，GPU tail-launch 后续 graph。

100 轮、三路循环换序、同进程同 GPU，外部 input staging 不计时，graph
内 ingress D2D 计时：

| horizon | S4 fixed | S4.1 host | S4.2 device tail | S4.2 相对 S4 | S4.2 比 S4.1 节省 |
|---|---:|---:|---:|---:|---:|
| T1 | 0.596664 ms | 0.622593 ms | 0.611021 ms | +14.357 us | 11.572 us |
| T2 | 1.255847 ms | 1.325983 ms | 1.280003 ms | +24.156 us | 45.980 us |
| T3 | 1.927234 ms | 2.040625 ms | 1.956218 ms | +28.985 us | 84.407 us |
| T4 | 2.598241 ms | 2.753594 ms | 2.632562 ms | +34.321 us | 121.032 us |
| T5 | 3.268079 ms | 3.467870 ms | 3.307644 ms | +39.565 us | 160.226 us |
| T6 | 3.940047 ms | 4.179338 ms | 3.983914 ms | +43.867 us | 195.424 us |
| T7 | 4.612275 ms | 4.895091 ms | 4.663847 ms | +51.572 us | 231.244 us |
| T8 | 5.289170 ms | 5.616133 ms | 5.344153 ms | +54.983 us | 271.980 us |

S4.2 的 T1 固定成本约为 14.36 us；从 T2 到 T8，每增加一个检查和
tail-launch 边界，累计差值平均只增加 5.80 us。S4.1 对应的每个新增边界
约为 43.0 us，所以主要收益确实来自移除 host round-trip，而不是改变 SNN
kernel。

所有 horizon 的 S4.2 cumulative logits 与 S4 均 bitwise exact。

## 6. 真实早退结果

沿用 S4.1 在独立 calibration split 上得到的统一阈值：

```text
top1 - top2 margin threshold = 3.3419075
```

500 张 validation 的 S4.1 与 S4.2 退出分布完全相同：

| exit timestep | 样本数 | 比例 |
|---|---:|---:|
| T1 | 1 | 0.2% |
| T2 | 101 | 20.2% |
| T3 | 113 | 22.6% |
| T4 | 50 | 10.0% |
| T5 | 18 | 3.6% |
| T6 | 11 | 2.2% |
| T7 | 3 | 0.6% |
| T8 | 203 | 40.6% |

语义验证：

- S4、S4.1、S4.2 的 T1--T8 cumulative logits 全部 bitwise exact；
- S4.1 与 S4.2 的 exit timestep 一致率 100%；
- early-exit prediction 一致率 100%；
- margin trace 一致率 100%；
- 两者平均退出 timestep 都是 5.086；
- S4 T8 为 76.8%，S4.1/S4.2 early exit 都是 76.6%。

S4.2 只改变调度方式，没有改变早退策略或模型数学。

P90 仍比固定 S4 高 66.4 us，因为 40.6% 的难样本执行到 T8 并承担完整
检查成本；但它已明显小于 S4.1 的 345.5 us P90 增量。

## 7. 当前限制

- Device Graph Launch 要求 CUDA runtime 和 GPU 驱动支持；
- graph 必须预先实例化并 upload，且节点类型必须支持 device launch；
- batch>1 是整批早退，不会压缩 batch 内仍活跃样本；
- 阈值绑定当前 checkpoint、数值路径和 calibration set；
- S4.2 优化 latency，但不解决多请求调度、动态 batching 或吞吐隔离；
- 目前 76.6% 是 500 张 validation 结果，正式部署仍应跑完整 ImageNet
  50K。

当前 production S4.2 已消除前两个 timestep 的 fused FC1 bias 重复生成；
每步 patch/head 两次 dtype cast 仍然存在。它们都不属于 Device Graph Tail
Launch 控制开销。详细 kernel 归因见
[SNN_S4_END_TO_END_FP16_OPTIMIZATION_ZH.md](SNN_S4_END_TO_END_FP16_OPTIMIZATION_ZH.md)
的 5.1 节。

## 8. 当前 S4.2 fused FC1 bias 复用实测

这不是把 S4 的 kernel profile 外推到 S4.2，而是同时构造两套真正的
`DeviceTailEarlyExitCUDAGraph`：

- `S4.2_legacy_bias_recompute`：benchmark 内实例 patch，复现原来的动态
  `linear.bias / realization_steps`；
- `S4.2_bias_reuse`：当前 production 代码，直接使用
  `DeltaLinear._realized_bias`。

两套 runner 在同一进程、同一 RTX 4090 上交错计时。每个固定 horizon
预热 20 次、测量 100 轮；外部 input staging 不计时，graph 内 ingress
D2D、Device Tail Launch 和最终同步均计时。

| horizon | 修复前 S4.2 | 当前 S4.2 | median 节省 | 降幅 |
|---|---:|---:|---:|---:|
| T1 | 0.607148 ms | **0.596818 ms** | 10.330 us | 1.701% |
| T2 | 1.273126 ms | **1.250121 ms** | 23.005 us | 1.807% |
| T3 | 1.948316 ms | **1.926889 ms** | 21.428 us | 1.100% |
| T4 | 2.622135 ms | **2.603512 ms** | 18.624 us | 0.710% |
| T5 | 3.296260 ms | **3.278493 ms** | 17.767 us | 0.539% |
| T6 | 3.974746 ms | **3.957434 ms** | 17.312 us | 0.436% |
| T7 | 4.644127 ms | **4.629741 ms** | 14.387 us | 0.310% |
| T8 | 5.318032 ms | **5.304436 ms** | 13.596 us | 0.256% |

Graph 结构直接证明删除发生在哪里：

| graph | 修复前 kernel nodes | 当前 kernel nodes | 删除 |
|---|---:|---:|---:|
| T1 | 123 | **111** | 12 |
| T2 | 118 | **106** | 12 |
| T3--T8（每张） | 104 | **104** | 0 |

也就是 12 个 transformer block 在 T1、T2 各删除一次冗余 bias rescale，
合计 24 个 kernel。T3 后不再计算 bias，因此只是继承前两步省下的绝对
时间；随着 horizon 增长，相同绝对收益占总时间的比例自然下降。

使用原 S4.1 policy、500 张相同 validation split、每个样本重复 3 次取
median 的真实早退结果：

| S4.2 模式 | mean | median | P90 | Top-1 | 平均退出 T |
|---|---:|---:|---:|---:|---:|
| 修复前 bias recompute | 3.358886 ms | 2.627834 ms | 5.329389 ms | 76.6% | 5.086 |
| 当前 bias reuse | **3.341665 ms** | **2.608960 ms** | **5.316807 ms** | 76.6% | 5.086 |

mean 节省 **17.221 us（0.513%，1.00515x）**；逐样本配对差值 median 为
18.123 us，P10/P90 为 8.622/24.529 us。两条路径的退出直方图完全相同，
exit timestep、prediction 和 margin 一致率均为 100%。固定 T1--T8 logits
全部 bitwise exact，最大绝对误差为 0。

此前把 24 个独立 multiply kernel 的 device-time 相加得到约 26.656 us，
这是可回收计算的上限估计，不等于 Device Tail 端到端 wall time。直接
S4.2 A/B 显示实际收益为固定 horizon 的 13.6--23.0 us、真实早退 mean
的 17.2 us；后者应作为最终结论。

## 9. 复现

固定 T1--T8：

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s4_2_fixed_horizons.py \
  --device cuda:0 \
  --warmup 20 \
  --rounds 100 \
  --output results/snn_s4_s4_1_s4_2_fixed_horizons_gpu0_20260806.json
```

真实早退：

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s4_2_early_exit.py \
  --device cuda:0 \
  --warmup 20 \
  --policy-artifact results/snn_s4_s4_1_early_exit_gpu0_20260806.json \
  --output results/snn_s4_s4_1_s4_2_early_exit_gpu0_20260806.json
```

Artifacts：

- [固定 T1--T8 JSON](../results/snn_s4_s4_1_s4_2_fixed_horizons_gpu0_20260806.json)
- [真实早退 JSON](../results/snn_s4_s4_1_s4_2_early_exit_gpu0_20260806.json)
- [bias 复用直接 A/B JSON](../results/snn_s4_2_bias_reuse_ab_gpu0_20260806.json)
- [固定 horizon benchmark](../scripts/benchmark_snn_s4_2_fixed_horizons.py)
- [真实早退 benchmark](../scripts/benchmark_snn_s4_2_early_exit.py)
- [bias 复用直接 A/B benchmark](../scripts/benchmark_snn_s4_2_bias_reuse.py)

当前 bias 复用 A/B：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/home/kang_you/binary_neuron \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s4_2_bias_reuse.py \
  --device cuda:0 \
  --fixed-warmup 20 \
  --fixed-rounds 100 \
  --dynamic-warmup 20 \
  --dynamic-repeats 3 \
  --output results/snn_s4_2_bias_reuse_ab_gpu0_20260806.json
```

## 10. 验证

相关专项测试 16 项通过，包括 fused FC1 预计算 bias 对象复用、每个
horizon 数值一致、GPU 早退、下一请求 state reset、非法 policy 和 graph
node 合同：

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  tests/test_cuda_graph_inference.py \
  tests/test_w4_fc1_deploy_integration.py
```

全量 `tests/` 结果为 341 项通过、4 项跳过。SASS 检查依赖
`cuobjdump`，当前机器需要把 CUDA bin 加入 `PATH`：

```bash
PATH=/usr/local/cuda/bin:$PATH \
PYTHONPATH=/home/kang_you/binary_neuron \
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  bgemm_bench/tests
```
