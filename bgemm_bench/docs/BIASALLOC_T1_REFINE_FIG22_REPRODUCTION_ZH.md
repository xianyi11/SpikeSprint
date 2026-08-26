# T1-refine bias-allocation checkpoint 的 Fig.22 复现记录

## 1. 本次使用的模型

SNN checkpoint：

```text
/home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth
```

SHA256：

```text
48f2882e4f347e7b622322175a1434eedd1cc626ae8d588a0aa27ff46477e8d8
```

原生 AsyncT 模型已完成 905/905 tensor 严格载入，没有 missing key、unexpected key 或 shape mismatch。原生 W32、FP32 SNN 在 ImageNet-50K 上的参考精度为：

| timestep | Top-1 |
|---:|---:|
| T1 | 71.078% |
| T2 | 75.144% |
| T3 | 77.310% |
| T4 | 78.428% |

这些数值只用于检查 checkpoint 是否正确载入，不冒充 W4A2 S0/S6 的部署结果。

## 2. checkpoint 如何接入 W4A2 SNN

新 checkpoint 的 Transformer Linear 主权重与现有 compact W4 checkpoint 的源 QANN 对齐。新的关键状态是 183 个逐时间步 bias allocator：

| allocator 类型 | 数量 | 部署处理 |
|---|---:|---|
| Linear bias | 49 | 重建完整时间调度，并作为每一步 GEMM bias |
| DyHT beta current | 25 | 使用 AsyncT 的 allocated-current 语义 |
| 实际参与 forward 的 ST-BIF current | 97 | 注入对应神经元输入 |
| 未参与 forward 的 `feature_IF` | 12 | 强制验证为全零，不参与部署 |

Linear 和 DyHT/ST-BIF 的完整调度由 checkpoint 中保存的 tail 参数恢复：

$$
a_0 = a_{\text{total}} - \sum_{t=1}^{T-1} a_t
$$

其中 Linear 和 DyHT 的总量为 1，ST-BIF current 的总量为 0。

为减少额外 kernel，Q/K/V 神经元 current 被折叠进 QKV Linear bias，MLP activation 神经元 current 被折叠进 FC1 bias。Attention-map 和 after-attention allocator 则直接进入融合 AA CUDA kernel。

本 checkpoint 的训练合约为 `time_step=4`，因此正式前沿只报告 T1-T4。T5-T8 不属于这个模型的训练/验证合约。

## 3. ImageNet-50K 结果

| 实现 | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| S0 W4A2，fixed graph，FP32 recurrent state | 68.686% | 73.264% | 75.774% | 76.916% |
| S6 W4A2，Device-Tail，FP16 deploy path | 68.744% | 73.158% | 74.498% | 73.014% |

QANN 对照：

| 实现 | 延迟 | ImageNet-50K Top-1 |
|---|---:|---:|
| P2 QANN W4A4 | 0.731 ms | 76.818% |
| compiled-FP16 QANN | 0.926 ms | 76.860% |

SNN 延迟：

| timestep | S6 | S0 | S6 相对 S0 |
|---:|---:|---:|---:|
| T1 | 0.826 ms | 0.903 ms | -0.077 ms |
| T2 | 1.752 ms | 1.928 ms | -0.176 ms |
| T3 | 2.713 ms | 2.957 ms | -0.244 ms |
| T4 | 3.674 ms | 3.959 ms | -0.285 ms |

## 4. 当前最重要的结论

新 checkpoint 确实把 W4A2 SNN 的 T1 精度从旧模型约 36% 提升到 68.7%，说明 bias allocation 已生效。

但当前 S6 不是 S0 的精度等价加速版本：

| timestep | S6 - S0 |
|---:|---:|
| T1 | +0.058 pp |
| T2 | -0.106 pp |
| T3 | -1.276 pp |
| T4 | -3.902 pp |

FP32 eager/fixed-graph 路径能够在 T4 保持接近 QANN 的精度，而 S6 Device-Tail/FP16 路径从 T3 开始产生明显漂移。因此下一步应先完成逐 block、逐 timestep 的 S0/S6 state 对齐，定位 QKV state、attention state、after-attention voltage 和 FP16 Linear epilogue各自贡献，再继续优化延迟。

不能把原生 W32 的 78.428% 与 S6 的 0.826 ms T1 延迟拼成一个虚假的坐标；本图只组合相同 W4A2 部署实现的精度和延迟。

## 5. 延迟协议

- S6：Device-Tail graph，host wall time。
- S0：固定 CUDA Graph 外围 CUDA event。
- P2/compiled-FP16：resident input 到 logits 的 CUDA event，不含 ingress copy 和 argmax。

因此图中的点适合观察各自前沿，但不应把小于几十微秒的差异解释为严格同协议收益。

## 6. 产物

- 图：`results/figures/fig22_biasalloc_t1_refine_s6_p2_accuracy_latency_imagenet50k.png`
- 汇总：`results/biasalloc_t1_refine_accuracy_latency_imagenet50k.json`
- S6/P2 50K：`results/biasalloc_t1_refine_s6_p2_imagenet50k_8gpu/summary.json`
- S0/compiled-FP16 50K：`results/biasalloc_t1_refine_s0_fp16_imagenet50k_8gpu/summary.json`
- S6 延迟：`results/biasalloc_t1_refine_s5_s6_latency_gpu0.json`
- S0 延迟：`results/biasalloc_t1_refine_s0_s1_latency_gpu1.json`

