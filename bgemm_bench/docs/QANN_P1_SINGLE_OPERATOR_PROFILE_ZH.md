# QANN P1 单算子 Kernel Profile

## 1. 结论

这次重新 profile 的结果表明：P1 超过 FP16 compile，并不是因为每个 W4A4
linear 都更快。

| 对齐 shape | P1 kernel | FP16 kernel | P1 相对 FP16 |
|---|---:|---:|---:|
| QKV block 0，含唯一独立 A4 pack | 19.61 us | 15.97 us | 0.814x，慢 22.8% |
| QKV，prepacked 输入 | 16.10 us | 15.97 us | 0.992x，基本持平 |
| projection + 下一层 A4 pack | 7.55 us | 9.79 us | 1.297x |
| FC1 + 下一层 A4 pack | 22.82 us | 16.38 us | 0.718x，慢 39.3% |
| FC2 + 下一 block A4 pack | 19.07 us | 25.60 us | 1.342x |
| 最后一个 FC2，无输出 pack | 18.14 us | 25.60 us | 1.411x |

当前最明确的单 kernel 瓶颈是 **FC1 的
`M=197, N=3072, K=768` pipeline kernel**。QKV 低比特优势基本被自定义 kernel
效率抵消；projection 和 FC2 才真正从 W4A4 获得了明显收益。

按 48 个 linear 的实际出现次数对隔离 NCU Duration 做静态加权，P1 为
789.06 us，FP16 为 812.88 us，只快 1.030x。这个数字不能代替整图时间，因为隔离
profile 的 cache 和调度环境不同，但它说明 P1 的 linear 净收益很小。整图最终达到
1.199x，主要还依赖 attention 融合、kernel 数减少和直接 CUDA Graph。

## 2. 测量协议

- GPU：NVIDIA GeForce RTX 4090，compute capability 8.9。
- 软件：PyTorch 2.4.0+cu121，Nsight Compute 2025.2.1。
- 输入：batch=1、197 tokens，使用 P1 的真实 checkpoint 参数和 packed 权重。
- 数值：TF32 关闭，FP16 outer I/O。
- NCU：NVTX 只包含一个目标 operator，kernel replay，采集 8 个 section、17 passes。
- 普通计时：30 次 warmup、至少 1 秒稳定、300 次 CUDA event。
- NCU `Duration` 用于分析 kernel 本体；普通 CUDA event 用于观察 eager operator
  提交边界，两者不能混用。

P1 的真实 48-linear inventory 被完整覆盖：

- 1 个 block-0 QKV：独立 input pack + W4A4 linear；
- 11 个 prepacked QKV；
- 12 个 projection pipeline；
- 12 个 FC1 pipeline；
- 11 个 FC2 pipeline；
- 1 个 terminal FC2。

## 3. P1 Kernel 明细

表中的 Compute、Memory 和 DRAM 是 NCU Speed-of-Light 百分比。Memory 表示最忙的
片上/片外内存子系统，不等同于 DRAM 带宽。

| Kernel | Duration | Compute | Memory | DRAM | Occupancy | Waves/SM |
|---|---:|---:|---:|---:|---:|---:|
| block-0 input A4 pack | 3.23 us | 12.11% | 10.16% | 10.16% | 34.50% | 0.39 |
| QKV W4A4 linear | 16.38 us | 29.79% | 67.39% | 6.15% | 78.77% | 1.17 |
| prepacked QKV W4A4 linear | 16.10 us | 29.94% | 67.68% | 6.26% | 80.49% | 1.17 |
| projection pipeline | 7.55 us | 21.11% | 60.00% | 9.48% | 37.23% | 0.39 |
| FC1 pipeline | 22.82 us | 25.58% | 64.51% | 5.79% | 78.19% | 1.56 |
| FC2 pipeline | 19.07 us | 27.40% | 74.07% | 9.69% | 38.27% | 0.39 |
| terminal FC2 | 18.14 us | 30.92% | 75.64% | 10.15% | 38.42% | 0.39 |
| Q/K/V checkpoint requant + signed-s4 pack | 4.16 us | 16.35% | 27.99% | 22.56% | 62.57% | 1.22 |
| native signed-INT4 QK/AV + projection pack | 6.53 us | 15.68% | 31.92% | 3.88% | 37.13% | 0.39 |

native-INT4 attention 的两个 kernel 隔离合计为 10.69 us。整图 CUDA Graph 中它们受益于
更好的 cache/context，不能直接用 `12 x 10.69 us` 替换整图 profile 中的 attention
总时间。

## 4. FP16 Kernel 对照

| Shape | Duration | Compute | Memory | DRAM | Occupancy | Waves/SM |
|---|---:|---:|---:|---:|---:|---:|
| QKV：M197 N2304 K768 | 15.97 us | 19.83% | 29.31% | 24.63% | 8.33% | 0.56 |
| projection：M197 N768 K768 | 9.79 us | 10.90% | 20.61% | 15.63% | 8.33% | 0.38 |
| FC1：M197 N3072 K768 | 16.38 us | 25.95% | 38.13% | 31.38% | 8.33% | 0.75 |
| FC2：M197 N768 K3072 | 25.60 us | 16.39% | 24.78% | 23.68% | 8.26% | 0.94 |

FP16 kernel 的 occupancy 很低并不代表效率低。cuBLAS 每个 CTA 做更多工作，HMMA
活跃度高，较少 CTA 也能有效利用 Tensor Core。P1 虽有更高 occupancy，但大量 warp
在等待数据，不能把 occupancy 直接等价为有效算力利用率。

## 5. FC1 为什么慢

FC1 的关键 NCU 对照如下：

| 指标 | P1 FC1 | FP16 FC1 |
|---|---:|---:|
| Duration | 22.82 us | 16.38 us |
| Tensor Core active | IMMA 4.17% | HMMA 38.35% |
| long-scoreboard stall ratio | 23.42 | 0.43 |
| LG throttle stall ratio | 5.13 | 很低 |
| 执行指令数 | 5,630,976 | 1,121,664 |
| L2 hit rate | 95.96% | 90.83% |
| DRAM throughput | 5.79% | 31.46% |

所以 FC1 不是 HBM/DRAM 带宽受限，而是：

1. 当前 kernel 每个 CTA 只覆盖 `M8 x N32`。FC1 需要 2400 个 CTA，activation 和
   metadata 在大量 N tile 之间重复读取。
2. `wmma::load_matrix_sync` 直接从 global/cache 取每个小 tile，没有类似 cuBLAS 的
   shared-memory 多级 staging、双缓冲和较大的 CTA tile。
3. pipeline epilogue 先写 FP16 output，再从 output 读取相邻元素执行下一层 quantize
   和 A4 pack；虽然多数命中 L1/L2，仍增加片上 traffic、依赖链和指令数。
4. 高 occupancy 没有转化为高 IMMA 利用率。long-scoreboard 是主要 stall，说明 warp
   大量等待 global/cache load，而不是等待 Tensor Core。
5. 同一个通用 kernel 同时服务 projection、FC1 和 FC2，但三种 N/K 比例不同。
   FC2 的 K=3072 计算密度足够高，因此 W4A4 快 1.34x；FC1 的 K=768 无法摊薄当前
   tile 和 epilogue 成本。

## 6. Eager Operator 边界

普通 CUDA event 测到的 eager operator 中位时间如下：

| Operator | P1 eager | FP16 eager |
|---|---:|---:|
| QKV block 0 | 31.744 us | 21.440 us |
| QKV prepacked | 26.624 us | 21.440 us |
| projection pipeline | 38.912 us | 16.464 us |
| FC1 pipeline | 44.032 us | 21.504 us |
| FC2 pipeline | 45.056 us | 23.552 us |
| terminal FC2 | 27.648 us | 23.552 us |
| P1 native-INT4 attention | 15.360 us | - |

P1 eager 时间明显大于 NCU kernel Duration，是 custom-op dispatcher 和 host launch
空隙造成的。这再次解释了 A1--A3 为什么很慢。P1 release 使用直接 CUDA Graph，
所以部署时不支付这些逐算子 host 空隙。

## 7. 下一步优化顺序

第一优先级只针对 FC1 做 shape-specialized kernel：

1. 将 CTA 的 N tile 从 32 扩大到 128 或 256，在 shared memory 中复用同一组 A4
   activation。
2. 用 `cp.async`/shared-memory staging 和双缓冲隐藏 weight load 的
   long-scoreboard。
3. 让下一层 A4 code 直接由寄存器中的 `value0/value1` 产生，避免
   “写 FP16 output 后立刻重新读取”。
4. 分离 FC1 与 FC2 调度参数；不要继续用一个通用 tile 覆盖两种相反的 N/K 比例。
5. 每次修改同时检查 isolated FC1、48-linear 加权值和完整 P1 CUDA Graph，防止
   单 kernel 提升破坏整图 cache locality。

第二优先级是 QKV，使 prepacked W4A4 从“与 FP16 持平”变为有净收益。projection 和
FC2 已明显快于 FP16，暂时不应优先重写。attention 目前只占 P1 整图设备时间约
10.6%，优先级也低于 FC1。

## 8. 产物与复现

汇总结果：

```text
bgemm_bench/results/profiles/qann_p1_single_operator_gpu0_20260805/summary.json
```

本次 native-INT4 attention 与 FC1 复测结果位于：

```text
bgemm_bench/results/profiles/qann_p1_native_int4_breakdown_gpu0_20260805/
```

目录中每个 target 都有：

- `TARGET.ncu-rep`：完整 Nsight Compute report；
- `TARGET_details.csv`：可机器解析的 section/metric 表；
- `TARGET_timing.json`：NCU 外的 300 轮 CUDA event 结果。

单 target 普通计时：

```bash
CUDA_VISIBLE_DEVICES=0 python \
  bgemm_bench/scripts/profile_qann_p1_single_operator.py \
  --target p1_fc1_pipeline \
  --device cuda:0 \
  --warmup 30 \
  --rounds 300 \
  --stabilize-ms 1000 \
  --output /tmp/p1_fc1_timing.json
```

Nsight Compute：

```bash
CUDA_VISIBLE_DEVICES=0 ncu -f -o /tmp/p1_fc1 \
  --target-processes all \
  --nvtx --nvtx-include 'profile/' \
  --replay-mode kernel \
  --section SpeedOfLight \
  --section ComputeWorkloadAnalysis \
  --section MemoryWorkloadAnalysis \
  --section SchedulerStats \
  --section WarpStateStats \
  --section Occupancy \
  --section InstructionStats \
  --section LaunchStats \
  python bgemm_bench/scripts/profile_qann_p1_single_operator.py \
    --target p1_fc1_pipeline \
    --device cuda:0 \
    --warmup 10 \
    --rounds 30 \
    --stabilize-ms 100
```

重新生成汇总：

```bash
python bgemm_bench/scripts/summarize_qann_p1_single_operator.py \
  bgemm_bench/results/profiles/qann_p1_single_operator_gpu0_20260805
```
