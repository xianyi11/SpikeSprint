# SNN S1 → S2 小优化记录

## 1. 结论

S2 默认保留两项对 T1～T8 均安全的无损优化：

1. FC1 使用预计算的 `bias / realization_steps`，不再在 CUDA Graph 内重复除法；
2. FC1-STBIF 的离散 `tracer` 从 FP32 改为 INT8。

端到端同进程、同 GPU、交错顺序 A/B 的结果为：

| horizon | S1 | S2 | 节省 | 加速 | logits |
|---|---:|---:|---:|---:|---|
| T1 | 0.645120 ms | **0.624448 ms** | 20.672 us | 1.0331x | bitwise exact |
| T2 | 1.411040 ms | **1.364752 ms** | 46.288 us | 1.0339x | bitwise exact |
| T3 | 2.204672 ms | **2.150400 ms** | 54.272 us | 1.0252x | bitwise exact |
| T4 | 2.991104 ms | **2.934784 ms** | 56.320 us | 1.0192x | bitwise exact |
| T5 | 3.776512 ms | **3.718144 ms** | 58.368 us | 1.0157x | bitwise exact |
| T6 | 4.555776 ms | **4.485120 ms** | 70.656 us | 1.0158x | bitwise exact |
| T7 | 5.362688 ms | **5.281168 ms** | 81.520 us | 1.0154x | bitwise exact |
| T8 | 6.157312 ms | **6.066176 ms** | 91.136 us | 1.0150x | bitwise exact |

这里的 S2 不默认启用 QKV 大融合。该候选虽能缩短 T1，但 steady timestep
退化，不能作为所有 horizon 通用的默认优化。

## 2. S1 和 S2 的精确定义

| 项目 | S1 | S2 |
|---|---|---|
| QKV state kernel | `float4/char4` 向量路径 | 相同 |
| FC1 bias | 每次调用在图内计算 | 预计算并复用 |
| FC1 voltage | FP32 | FP32 |
| FC1 tracer | FP32 存储整数值 | INT8 |
| QKV linear + state 融合 | 关闭 | 默认关闭 |
| 数学、量化阈值、权重 | 原 checkpoint | 完全相同 |

运行时开关：

```bash
BGEMM_SNN_STATE_VARIANT=S1
BGEMM_SNN_OPT_VARIANT=S1  # 原路径
BGEMM_SNN_OPT_VARIANT=S2  # 新路径
```

实验性 QKV 融合必须额外显式设置：

```bash
BGEMM_SNN_FUSED_W4_QKV_STBIF=1
BGEMM_W4A2_QKV_FUSE_M_TILE=32
```

## 3. 两项默认优化具体减少了什么

### 3.1 删除 FC1 bias 小 kernel

12 个 block 的 FC1 bias 都是常数：

```text
realized_bias = bias / realization_steps
```

S1 的 fused-FC1 分支绕过了已有的 `_realized_bias` buffer，导致 T1/T2 各启动
12 个向量乘 kernel。S2 直接复用该 buffer：

| 项目 | T1 | T4 累计 |
|---|---:|---:|
| S1 bias kernel 数 | 12 | 24 |
| S1 bias kernel 时间 | 13.414 us | 25.363 us |
| S2 | **0** | **0** |

它节省的主要不是算术量，而是 12/24 个很小 kernel 的启动和调度成本。

### 3.2 FC1 tracer 改为 INT8

FC1 tracer 的取值范围固定为 `[0, 2]`，本质是离散状态，不需要 FP32：

| 项目 | S1 FP32 | S2 INT8 | 节省 |
|---|---:|---:|---:|
| 元素数 | 7,262,208 | 7,262,208 | - |
| persistent bytes | 29,048,832 | 7,262,208 | **21,786,624 B / 20.78 MiB** |
| steady-step 逻辑读+写 | 58,097,664 B | 14,524,416 B | **41.55 MiB/step** |

T1 初始化不需要读取旧 tracer，因此 T1 的逻辑节省主要是一遍写流量；steady
step 同时减少读和写。CUDA kernel 保留 FP32 voltage，只把 tracer 指针按
FP32/INT8 模板分派，所以 S1/S2 共用同一份数学实现。

## 4. T1 详细 kernel breakdown

同一 GPU 的独立 profile；表内为干净 CUDA kernel-time，不重复计算
`aten::fill_` annotation：

| 类别 | S1 | S2 | S2-S1 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 260.808 us | 259.802 us | -1.006 us |
| fused FC1 W4A2+STBIF+pack | 122.376 us | **116.613 us** | **-5.763 us** |
| fused AA | 66.105 us | 66.509 us | +0.404 us |
| block DyHT-STBIF-pack | 68.721 us | 67.488 us | -1.233 us |
| QKV state | 27.002 us | 26.615 us | -0.387 us |
| patch convolution | 42.265 us | 42.296 us | +0.031 us |
| FC1 bias 小 kernel | 13.414 us | **0** | **-13.414 us** |
| head DyHT-STBIF | 3.731 us | 3.766 us | +0.035 us |
| classifier GEMV/epilogue | 9.165 us | 9.448 us | +0.283 us |
| token mean | 4.973 us | 4.947 us | -0.026 us |
| 其余 add/cat/copy/argmax/helper | 17.329 us | 17.267 us | -0.062 us |
| **clean kernel-time** | **635.889 us** | **614.752 us** | **-21.137 us** |
| **kernel launches** | **123** | **111** | **-12** |

S2 T1 当前占比：

| 类别 | 时间 | 占比 |
|---|---:|---:|
| 48 个 W4A2 linear（普通 + fused FC1） | 376.415 us | **61.23%** |
| block/QKV/head 状态 | 97.869 us | **15.92%** |
| fused AA | 66.509 us | **10.82%** |
| patch convolution | 42.296 us | **6.88%** |
| 其余 | 31.663 us | **5.15%** |

## 5. T4 累计 breakdown

| 类别 | S1 | S2 | 差值 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 984.083 us | 974.535 us | -9.548 us |
| fused FC1 | 624.039 us | 619.213 us | -4.826 us |
| fused AA | 566.551 us | 568.367 us | +1.816 us |
| block DyHT-STBIF-pack | 442.964 us | 431.763 us | -11.201 us |
| QKV state | 199.995 us | 195.217 us | -4.778 us |
| patch convolution | 41.144 us | 41.165 us | +0.021 us |
| FC1 bias 小 kernel | 25.363 us | **0** | **-25.363 us** |
| head DyHT-STBIF | 16.936 us | 17.297 us | +0.361 us |
| 其他 | 72.670 us | 71.206 us | -1.464 us |
| **clean kernel-time** | **2973.746 us** | **2918.764 us** | **-54.982 us** |
| **kernel launches** | **440** | **416** | **-24** |

独立 profiler run 会受 GPU 时钟和 cache 状态影响，因此不能把每一个非目标
kernel 的数微秒差异都解释为 S2 的因果收益。可以直接归因的是 bias kernel
消失和 FC1 tracer 模板变化；端到端收益采用同进程交错 A/B 的 56.320 us。

## 6. QKV 融合为什么没有进入 S2

已实现并验证的候选把下面两步合成一个 kernel：

```text
W4A2 QKV linear
+ Q/K/V 三路 ST-BIF
+ code/cumulative 写出
```

M64 原型 T4：

| 路径 | QKV producer-consumer T4 kernel-time |
|---|---:|
| 独立 M32 QKV linear + 向量 state | 约 486.8 us |
| fused M64 | **870.5 us** |

原因是 fused kernel 的 T1 初始化不读旧 voltage/tracer，而 steady step 必须读取
并写回大状态；同时 M64 的 shared-memory、occupancy 和路由后处理比独立的
M32 linear + `float4/char4` state kernel 更差。

本轮又实现了 M32 fused geometry。它显著改善了 T1，但完整融合仍然退化：

| horizon | S2 | 全 timestep fused-M32 |
|---|---:|---:|
| T1 | 0.623536 ms | **0.602112 ms** |
| T2 | **1.358848 ms** | 1.387296 ms |
| T4 | **2.923472 ms** | 3.029936 ms |
| T8 | **6.064128 ms** | 6.336912 ms |

还测试了只在 T1 使用 fused-M32、后续恢复独立路径的 hybrid。300 对 T4～T8
A/B 中，T6/T7 仍分别退化约 14.3/41.9 us，T8 持平，因此也不作为默认项。
结论是：融合减少一次 dense QKV 落地，不代表总 cache/状态流量更低；必须同时
保持 QKV GEMM 的高 occupancy 和 state kernel 的连续向量访存。

## 7. S2 与 QANN P2

| T1 类别 | S2 | P2 | 差值 |
|---|---:|---:|---:|
| 端到端 median | **0.624448 ms** | 0.730992 ms | S2 快 106.544 us |
| linear | **376.415 us** | 571.3 us | S2 快 194.9 us |
| AA 或 QK/AV | **66.509 us** | 80.8 us | S2 快 14.3 us |
| state/pointwise | 97.869 us | **26.6 us** | S2 慢 71.3 us |
| 其他 | 73.959 us | **45.4 us** | S2 慢 28.6 us |
| clean kernel-time | **614.752 us** | 724.1 us | S2 快 109.3 us |

S2 的优势仍来自 W4A2 linear；state 和非矩阵部分仍明显弱于 P2。

## 8. 后续优化方向

### P0：继续优化 W4A2 linear

它占 T1 的 61.23%，是唯一有数十微秒稳定空间的热点：

- ordinary QKV/proj/FC2：259.8 us；
- fused FC1：116.6 us。

优先测试：

1. QKV/proj/FC2 分形状选择 M tile 和 K stage，避免一个 geometry 覆盖所有层；
2. FC1 对 INT8 tracer 使用更轻的 epilogue staging，减少 shared-memory barrier；
3. 对权重 plane、scale 和 P/N tile 做 persistent/L2 locality 实验；
4. 只有 producer 和 consumer 都能保持 coalesced layout 时才扩大融合。

若 linear 整体再降 10%，T1 理论收益约 37.6 us；降 20% 约 75.3 us。

### P1：block DyHT/state

block/QKV/head state 合计 97.9 us。QKV 已经是向量 kernel，下一步重点在 24 个
block DyHT kernel：

- 对 voltage/residual 的 FP16 状态做逐 timestep bit-exact/accuracy 消融；
- 合并同一 block 内真正重复的 state 读写，而不是盲目扩大 rows/CTA；
- 检查 cumulative/residual 是否可由 producer 直接生成消费者布局；
- 用 NCU 验证 L1/L2 request 和 scoreboard stall，避免只看 DRAM。

### P2：AA 与尾部

AA 为 66.5 us，但优先级仍低于 linear/state。patch convolution 已经是单个
cuDNN kernel；classifier 已经是 cuBLAS GEMV，强行写自定义融合不再属于低风险
“小优化”。`copy/argmax` 属于已定义的端到端 timing contract，不能靠删除计时
边界制造加速。

## 9. 复现

S1/S2 T1～T8：

```bash
CUDA_VISIBLE_DEVICES=0 python bgemm_bench/scripts/benchmark_snn_s0_s1.py \
  --device cuda:0 --comparison S1-S2 \
  --horizons 1 2 3 4 5 6 7 8 --warmup 20 --pairs 100 \
  --output bgemm_bench/results/snn_s1_s2_same_process_t1_t8.json
```

S2 T1 profile：

```bash
CUDA_VISIBLE_DEVICES=0 python bgemm_bench/scripts/profile_stepwise_cuda_graph.py \
  --device cuda:0 --horizon 1 \
  --snn-state-variant S1 --snn-opt-variant S2 \
  --no-fused-w4-qkv-stbif \
  --native-dyht-stbif --native-aa-output-pack --native-w4-fc1-stbif \
  --output bgemm_bench/results/profiles/snn_s2_t1_gpu0_20260806.json
```

主要 artifacts：

- `results/snn_s1_s2_same_process_t1_t8.json`
- `results/profiles/snn_s1_recheck_t1_gpu0_20260806.json`
- `results/profiles/snn_s2_t1_gpu0_20260806.json`
- `results/profiles/snn_s1_recheck_t4_gpu0_20260806.json`
- `results/profiles/snn_s2_t4_gpu0_20260806.json`
- `results/snn_s2_fused_qkv_m32_ab_t1_t2_t4_t8.json`
- `results/snn_s2_fused_qkv_t1_hybrid_ab_t4_t8_r300.json`
