# SNN S3：FP16 shared-transpose FC1 epilogue 实现与实测

日期：2026-08-06  
设备：NVIDIA GeForce RTX 4090  
对照：S2（FP32 voltage、INT8 tracer、FP32 shared transpose）

## 1. S3 实现范围

S3 只改变 fused FC1 `W4A2 + ST-BIF + P/N pack`，其余 SNN kernel
保持 S2 配置。

最终实现包含：

1. host 侧预计算 `1 / threshold`，kernel 内使用 FP16 乘法，不再执行
   精确 FP32 除法；
2. BMMA accumulator 使用 FP16 scale/bias 后写入
   `__half shared_values[32][64]`，用 4 KiB shared memory 把 fragment
   ownership 重排为 row-major；
3. weight scale、bias、voltage、input delta、accumulated 全部使用 FP16，
   tracer 保持 INT8；
4. consumer warp 的 32 个 lane 连续处理同一行的 32 个通道，分四组预取
   shared input、voltage 和 tracer，然后执行 ST-BIF 和 ballot pack。

BMMA accumulator 的整数计算、packed A2/W4 和 P/N 输出格式不变。

第一版 S3 曾完全删除 8 KiB FP32 transpose，让 BMMA producer warp 直接
更新状态。该版本虽然降低 shared memory，却使同一 warp 的状态请求跨多行
分散；T1 的 12 次 fused FC1 为 116.600 us，未快于 S2 的 116.669 us，
T4 甚至慢 22.257 us。因此 direct 路径已撤销。

最终版本保留 transpose 的线程重排作用，但把 value buffer 从 FP32 改为
FP16。producer 仍用 `half2` 生成并写入两个相邻 activation；consumer
使用 32 lane FP16 标量更新，因为实测半 warp `half2` consumer 需要四次
ballot 和额外位交织，T1 反而达到 128.709 us。32-lane 版本只需要两次
ballot，并保留 S2 的四组预取调度。

资源变化：

| 项目 | S2 | S3 |
|---|---:|---:|
| A/W tile staging | 20 KiB | 20 KiB |
| transpose buffer | 8 KiB FP32 | **4 KiB FP16** |
| dynamic shared memory / CTA | 28 KiB | **24 KiB** |
| FC1 voltage / 12 blocks | 27.70 MiB | **13.85 MiB** |
| FC1 voltage + tracer / 12 blocks | 34.63 MiB | **20.78 MiB** |

## 2. 正确性测试

新增单算子测试使用独立 PyTorch FP16 reference，覆盖：

- M tail：`M=33`；
- K tail：`K=129`；
- `N=512` 的完整 FC2 fragment；
- FP16 scale、bias、reciprocal、voltage；
- INT8 tracer；
- T1 初始化和 T2 状态递推；
- positive/negative fragment-major packed 输出。

结果：

```text
29 passed
```

其中包括 S3 FP16 transpose reference、原 S1/S2 fused-FC1 回归测试和
deploy integration 测试。

## 3. 1000 张 ImageNet 精度

S2、S3 使用相同的分层抽样、seed=1701、相同 checkpoint 和相同 1000 张
ImageNet 图片。一次 T8 CUDA Graph replay 同时保留 T1--T8 logits。

| timestep | S2 Top-1 | S3 Top-1 | S3-S2 | 预测一致率 |
|---:|---:|---:|---:|---:|
| T1 | 36.70% | **37.40%** | +0.70 pp | 67.90% |
| T2 | 60.20% | **60.40%** | +0.20 pp | 82.60% |
| T3 | **73.60%** | 73.30% | -0.30 pp | 91.70% |
| T4 | 77.20% | **77.50%** | +0.30 pp | 94.10% |
| T5 | 78.20% | **78.60%** | +0.40 pp | 95.00% |
| T6 | 77.60% | **78.60%** | +1.00 pp | 94.60% |
| T7 | 78.30% | **79.10%** | +0.80 pp | 94.40% |
| T8 | 78.10% | **78.40%** | +0.30 pp | 94.40% |

结论：

- 1000 张上没有观察到最终 Top-1 下降；
- `+0.30 pp` 不能解释为真实精度提升，仍在 1000 张抽样误差内；
- S3 与 S2 不是 bitwise equivalent，T8 预测一致率为 94.40%；
- 若要把 S3 作为正式精度结论，仍应补完整 50K ImageNet 验证。

## 4. S2/S3 同进程交错速度

口径：相同进程、相同 GPU、相同 extension binary、每个 horizon 100 对
交错 CUDA Event 测量。

| horizon | S2 | S3 | 节省 | speedup |
|---:|---:|---:|---:|---:|
| T1 | 0.623616 ms | **0.608128 ms** | 15.488 us | 1.0255x |
| T2 | 1.359248 ms | **1.331200 ms** | 28.048 us | 1.0211x |
| T3 | 2.149376 ms | **2.081792 ms** | 67.584 us | 1.0325x |
| T4 | 2.937856 ms | **2.816000 ms** | 121.856 us | 1.0433x |
| T5 | 3.707872 ms | **3.567616 ms** | 140.256 us | 1.0393x |
| T6 | 4.496384 ms | **4.307968 ms** | 188.416 us | 1.0437x |
| T7 | 5.249024 ms | **5.064704 ms** | 184.320 us | 1.0364x |
| T8 | 6.068656 ms | **5.809152 ms** | 259.504 us | 1.0447x |

端到端 S3 在全部 horizon 都更快。由于 S2/S3 的 FP32/FP16 数值语义不同，
除 fused FC1 本体外的额外收益仍可能包含 spike pattern 对下游 kernel 的
数据相关影响。

## 5. fused FC1 本体已真正加速

同一份当前 extension binary、相同 profiler 参数的对照：

| horizon | S2 fused FC1 | S3 fused FC1 | S3-S2 |
|---:|---:|---:|---:|
| T1，12 calls | 116.314 us | **107.480 us** | **-8.834 us** |
| T4，48 calls | 620.408 us | **559.711 us** | **-60.697 us** |

对应 fused FC1 加速：

- T1：`1.0822x`，时间减少 7.60%；
- T4：`1.1084x`，时间减少 9.78%。

这里比较的是完全相同的 fused kernel 类别，不包含下游 kernel，因此可以
确认最终 S3 的 FC1 本体已经加速。主要来源是：

- transpose 将 fragment ownership 重新组织成一 warp连续32通道；
- FP16 transpose buffer 比 S2 少 4 KiB shared memory；
- FP16 voltage 每 warp连续流量从 128 B 降为64 B；
- INT8 tracer 保持连续32 B；
- host reciprocal 避免 ST-BIF 内除法；
- 四组预取隐藏 shared/state load 到阈值判断之间的依赖延迟。

## 6. 下一步

最终 FP16 coalescing transpose 已作为 S3 默认实现。后续若继续优化，
应以当前版本为基线，用 NCU 验证 shared bank、eligible warp 和 L2 sector，
而不是再次取消 transpose。

## 7. 复现 artifacts

- 速度：[snn_s2_s3_fp16_transpose_same_process_t1_t8.json](../results/snn_s2_s3_fp16_transpose_same_process_t1_t8.json)
- 精度：[snn_s2_s3_accuracy1000_t1_t8.json](../results/snn_s2_s3_accuracy1000_t1_t8.json)
- S2 T1 profile：[snn_s2_current_t1_gpu0_20260806.json](../results/profiles/snn_s2_current_t1_gpu0_20260806.json)
- S3 T1 profile：[snn_s3_fp16_transpose_scalar_t1_gpu0_20260806.json](../results/profiles/snn_s3_fp16_transpose_scalar_t1_gpu0_20260806.json)
- S2 T4 profile：[snn_s2_current_t4_gpu0_20260806.json](../results/profiles/snn_s2_current_t4_gpu0_20260806.json)
- S3 T4 profile：[snn_s3_fp16_transpose_scalar_t4_gpu0_20260806.json](../results/profiles/snn_s3_fp16_transpose_scalar_t4_gpu0_20260806.json)

复现脚本：

- [benchmark_snn_s0_s1.py](../scripts/benchmark_snn_s0_s1.py)
- [evaluate_snn_s2_s3.py](../scripts/evaluate_snn_s2_s3.py)
- [profile_stepwise_cuda_graph.py](../scripts/profile_stepwise_cuda_graph.py)
