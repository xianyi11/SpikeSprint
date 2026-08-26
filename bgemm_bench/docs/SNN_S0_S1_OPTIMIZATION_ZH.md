# SNN S0 → S1 通用状态优化记录

## 1. 结果

本次把优化前 SNN 固定命名为 **S0**，优化后命名为 **S1**。

S1 在 T1～T8 全部 horizon 上更快，并且每个可见 timestep 的累计 logits
都与 S0 逐 bit 相同：

| horizon | S0 | S1 | 节省 | speedup |
|---:|---:|---:|---:|---:|
| T1 | 0.669696 ms | **0.646144 ms** | 23.552 us | 1.0365x |
| T2 | 1.449952 ms | **1.414000 ms** | 35.952 us | 1.0254x |
| T3 | 2.257920 ms | **2.207744 ms** | 50.176 us | 1.0227x |
| T4 | 3.051520 ms | **3.000320 ms** | 51.200 us | 1.0171x |
| T5 | 3.871664 ms | **3.784704 ms** | 86.960 us | 1.0230x |
| T6 | 4.651488 ms | **4.568000 ms** | 83.488 us | 1.0183x |
| T7 | 5.477120 ms | **5.366144 ms** | 110.976 us | 1.0207x |
| T8 | 6.286192 ms | **6.158336 ms** | 127.856 us | 1.0208x |

正式 timing 是同一进程、同一张 RTX 4090、同一个 CUDA extension binary
的交错 A/B。每个 horizon 100 对，顺序交替为 S0→S1、S1→S0。

## 2. S0 和 S1 的准确含义

S0 是原始 QKV ST-BIF state kernel：

- 每个 CUDA thread 处理一个 scalar；
- 从一个 flat index 反推 route、batch-head、token、channel；
- 每个元素执行多次 64-bit division/modulo；
- scalar 读写 FP32 voltage 和 INT8 tracer/cumulative。

S1 是 ViT-B shape 专用路径：

- `grid.z` 直接表示 Q/K/V route；
- `grid.y` 直接表示 attention head；
- 每个 thread 处理连续 4 个 channel；
- 用 `float4` 读写 qkv input 和 voltage；
- 用 `char4` 读写 cumulative、tracer 和 code；
- T1 初始化与 T2+ steady-state 分别模板实例化，移除运行时分支；
- 非 `B=1, head_dim=64` shape 自动回退到通用 scalar kernel。

实现位于
`bgemm_bench/torch_extension/native_qkv_stbif_kernel.cu`。
默认是 S1；设置 `BGEMM_SNN_STATE_VARIANT=S0` 可复现原路径。非法值会直接报错。

## 3. 本次没有改变什么

为了保证归因清楚，S1 没有改变：

- checkpoint、量化阈值和 spike 上下界；
- 48 个 W4A2 linear；
- 12 个 fused AA；
- DyHT、residual、head 和 CUDA Graph 边界；
- FP32 voltage；
- INT8 Q/K/V cumulative state；
- 每个 timestep 的数学顺序和舍入方式。

因此这次不是 W4A1、W4A4 attention 或 INT4 state 容量优化。逻辑状态字节数
没有减少；减少的是地址生成指令、thread/CTA 数和 scalar memory instruction。

## 4. 正确性

正确性分两层验证：

1. CUDA 单元测试：
   - S0/S1 共享测试集：11/11 通过；
   - 新增真实 ViT shape 下同一进程逐步切换 S0/S1 的 4-step bit-exact 测试；
   - 包含 Python state machine、真实 ViT shape、真实 checkpoint T1/T4、
     reset poisoning 和 CUDA Graph fixed-address 测试。
2. 完整 SNN Graph：
   - 分别捕获 S0/S1；
   - 对 T1～T8 比较每个 timestep 的 cumulative logits；
   - 所有比较均 `torch.equal=True`；
   - 最大绝对误差为 0。

逐 bit 等价意味着 S0 与 S1 的 Top-1/Top-5 必然相同。

## 5. T1 完整 breakdown

| 类别 | S0 | S1 | S1 收益 |
|---|---:|---:|---:|
| W4A2 linear | 382.650 us | 382.543 us | +0.107 us |
| fused AA | 65.868 us | 66.114 us | -0.246 us |
| QKV state | 56.198 us | **27.027 us** | **29.171 us** |
| block/head DyHT state | 71.958 us | 72.713 us | -0.755 us |
| patch/head/copy/reduction/其他 | 87.152 us | 87.148 us | +0.004 us |
| **CUDA kernel-time** | **663.826 us** | **635.545 us** | **28.281 us** |
| **端到端 CUDA Event median** | **669.696 us** | **646.144 us** | **23.552 us** |

S1 的端到端收益全部可以由 QKV state kernel 解释。其他类别的差异均小于
1 us，属于 profiler/DVFS 波动。

## 6. QKV state kernel 的硬件根因

NCU 对一个 T1 QKV state kernel 的结果：

| 指标 | S0 | S1 | 解释 |
|---|---:|---:|---|
| Grid | 1872 x 256 | 468 x 256 | 一个 thread 处理 4 个元素 |
| launched threads | 479,232 | 119,808 | -75.0% |
| executed instructions | 3.443 M | 0.571 M | **-83.4%** |
| duration | 6.34 us | 4.42 us | -30.3% |
| memory throughput | 289.35 GB/s | 412.70 GB/s | 向量访存提高有效搬运率 |
| DRAM throughput | 29.68% | 42.46% | 同类数据在更短时间完成 |
| L1/TEX hit rate | 7.24% | 57.00% | 连续 16/4-byte transaction |
| achieved occupancy | 77.78% | 37.32% | S1 只有 0.61 waves/SM |
| Compute(SM) throughput | 51.04% | 12.28% | S0 的高值主要是地址整数指令 |

最重要的观察是：

> S1 没有少更新一个神经元，也没有少保存一份状态，却把 executed
> instructions 减少了 83.4%。

S0 的高 SM throughput 不是有用矩阵计算，而是 flat-index 地址解码产生的整数
ALU 工作。S1 删除这些工作后，occupancy 和 Compute throughput 同时下降，但
kernel 更快。这也是不能只看 occupancy 判断优化好坏的一个直接例子。

## 7. 为什么它对所有 timestep 通用

T1 与后续 timestep 使用两个模板实例：

- T1：`qkv_stbif_vitb_vector_kernel<false, true>`，直接用 initial voltage 和
  zero trace，顺便写 padded token；
- T2+：`qkv_stbif_vitb_vector_kernel<false, false>`，向量读取上一时刻 voltage
  和 cumulative，再写回下一状态。

T4 同卡 profile：

| QKV state | S0 | S1 | 节省 |
|---|---:|---:|---:|
| T1 + T2 + T3 + T4 合计 | 283.775 us | **200.614 us** | **83.161 us** |
| S1 T1 初始化 | - | 25.060 us | - |
| S1 三个 steady step | - | 175.555 us | - |

所以 S1 不是一个只对初始化有用的 special case。T8 端到端累计节省
127.856 us 也验证了这一点。

## 8. 与 QANN P2 的细致比较

P2 是当前充分优化的 QANN W4A4 baseline：

- 48 个 W4A4 linear；
- 12 个 signed-INT4 QK/AV；
- QKV/FC1 使用 `M32 x N64` shared-staged kernel；
- native attention producer-pack；
- direct CUDA Graph；
- 93 个 request kernel。

S1 仍有 123 个 request kernel，但 T1 更快：

| 项目 | S1 | P2 | 差值 |
|---|---:|---:|---:|
| 端到端/请求 median | **0.646144 ms** | 0.730992 ms | S1 快 84.848 us |
| 48 linear | **382.543 us** | 571.3 us | S1 快 188.8 us |
| AA 或 QK/AV | **66.114 us** | 80.8 us | S1 快 14.7 us |
| state/pointwise | 99.740 us | **26.6 us** | S1 慢 73.1 us |
| 其他 | 87.148 us | **45.4 us** | S1 慢 41.7 us |
| kernel-time 合计 | **635.545 us** | 724.1 us | S1 快 88.6 us |

P2 的计时从 resident input 到 logits，不含 ingress copy 和 argmax；S1 还包含
captured D2D 与 argmax，所以这个延迟比较对 P2 更有利。

不过，不能把 S1 的 attention 说成已经超过 P2：

| attention producer-consumer | 时间 |
|---|---:|
| S0 QKV state + AA | 122.066 us |
| S1 QKV state + AA | 93.141 us |
| **P2 QKV pack/requant + INT4 QK/AV** | **80.800 us** |

S1 把该子图相对 P2 的劣势从 41.3 us 缩小到 12.3 us，但没有反超。S1 的整体
优势来自 W4A2 linear：

```text
linear 优势约 188.8 us
- 额外 state/other 成本约 100.2 us
= kernel-time 净优势约 88.6 us
```

T1 的 SNN 和完整 QANN 不在同一个 accuracy 点。这张表用于机制消融，不能替代
等准确率的 Pareto 比较。

## 9. 其他通用候选的实测决策

本轮没有只尝试一个 kernel。以下候选都能作用于多个 timestep，但没有进入 S1：

| 候选 | 实测结果 | 决策 |
|---|---|---|
| DyHT rows/block 4→8 | T4 约 3.1785→3.3495 ms | 退化，不采用 |
| DyHT rows/block 4→16 | T4 约 3.1785→5.9756 ms | 严重退化，不采用 |
| T1 DyHT initialize-state 模板 | T4 约 3.1785→3.2205 ms | 退化，不采用 |
| projection + residual + DyHT-STBIF fusion | 历史同卡 T1 0.6779→0.7393 ms；T4 3.0628→4.1605 ms | 退化，不采用 |
| QKV `float4/char4` producer-consumer | T1 0.6697→0.6461 ms，T1～T8 全正收益 | **采用为 S1** |

projection fusion 虽减少独立 launch 和 dense projection 写回，但把 W4A2 GEMM、
residual 和 DyHT 状态塞进一个大 kernel 后，寄存器/epilogue/同步代价超过被消除
的流量。这个结果说明“融合更多”不是目标；应以完整 Graph A/B 为准。

DyHT 当前单次调用已经很短。扩大 rows/block 会减少 CTA 数，却让每个 CTA 的
工作和寄存器压力上升，无法通过更多行复用获益。因此保持原来的 rows=4。

## 10. INT4/s4 候选为什么没有命名为 S1

仓库中已有实验性的 s4/bitserial/compact attention 路径。现有端到端实测是：

| 实验路径 | T1 | T4 | T8 |
|---|---:|---:|---:|
| 原 W4A2/S0 附近结果 | 约 0.69 ms | 约 3.10 ms | 约 6.34 ms |
| W3A2 bitserial candidate | 1.074 ms | 5.032 ms | 10.286 ms |
| compact candidate | 1.157 ms | 5.137 ms | 10.517 ms |

这些路径同时改变 attention compute，不能作为“只压缩 QKV cumulative state”
的干净消融；但它们已经证明“位宽更低”不会自动变快。persistent packed-INT4
若要进入下一版，必须满足：

1. producer 直接产生最终 packed layout；
2. AA 直接消费该 layout，不能先 unpack 回 INT8 global tensor；
3. 保持 S0/S1 logits bit-exact；
4. T1～T8 交错 A/B 都不退化。

在满足这些条件前，把 INT4 实验称作 S1 会混淆真实收益来源。因此本次只把
已经验证为正收益、逐 bit 等价的向量状态路径命名为 S1。

## 11. 复现

T1～T8 同进程交错 A/B：

```bash
CUDA_VISIBLE_DEVICES=0 python bgemm_bench/scripts/benchmark_snn_s0_s1.py \
  --device cuda:0 --horizons 1 2 3 4 5 6 7 8 \
  --warmup 20 --pairs 100
```

S0/S1 T1 kernel profile：

```bash
CUDA_VISIBLE_DEVICES=0 python bgemm_bench/scripts/profile_stepwise_cuda_graph.py \
  --device cuda:0 --horizon 1 --snn-state-variant S0 \
  --native-dyht-stbif --native-aa-output-pack --native-w4-fc1-stbif

CUDA_VISIBLE_DEVICES=0 python bgemm_bench/scripts/profile_stepwise_cuda_graph.py \
  --device cuda:0 --horizon 1 --snn-state-variant S1 \
  --native-dyht-stbif --native-aa-output-pack --native-w4-fc1-stbif
```

主要 artifacts：

- `bgemm_bench/results/snn_s0_s1_same_process_t1_t8.json`
- `bgemm_bench/results/profiles/snn_s0_t1_gpu0_20260806.json`
- `bgemm_bench/results/profiles/snn_s1_t1_gpu0_20260806.json`
- `bgemm_bench/results/profiles/snn_s0_t4_gpu0_20260806.json`
- `bgemm_bench/results/profiles/snn_s1_t4_gpu0_20260806.json`
- `bgemm_bench/results/profiles/ncu-snn-s0-qkv-state-t1-gpu0-20260806.ncu-rep`
- `bgemm_bench/results/profiles/ncu-snn-s1-qkv-state-t1-gpu0-20260806.ncu-rep`
