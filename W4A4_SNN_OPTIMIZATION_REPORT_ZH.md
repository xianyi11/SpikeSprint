# W4A4 QANN 与 W4 SNN 优化、正确性及性能分析

## 1. 结论先行

本轮工作得到四个主要结论：

1. **旧图的 QANN 点不是一个成对测量的配置。**横坐标 `1.1242 ms` 来自 `torch.compile(max-autotune)` 的 blanket-FP16 模型，纵坐标 `76.8%` 来自另一条 eager dense-W4 QANN 精度路径。重新在同一 seed=1701、同一 1000 张集合、同一 forward-only 边界测量后，compiled FP16 为 **0.9783 ms / 78.30%**，compiled W4A4 为 **1.2348 ms / 76.40%**。所以当前 W4A4 **尚未超过最强 compiled-FP16 baseline**。
2. **W4A4 的整数 Tensor Core kernel 本身仍有真实收益，但必须按相同优化级别比较。**在 raw CUDA Graph 对 raw CUDA Graph 时，FP16 为 **2.1227 ms**，W4A4 为 **1.7986 ms**，W4A4 是 **1.180×**；在 compile 对 compile 时，W4A4 只有 FP16 的 **0.792×**，即慢 26.2%。此前的 1.286× 结论混入了不同请求边界，已作废。
3. **SNN 的 QK/AV 已改成真正的 bit-serial W3A2 BMMA，并且数值完全等效，但在 RTX 4090 上仍然负收益。**T4 从融合 INT8 AA 的 **3.144 ms** 退化到 **5.076 ms（1.615× slowdown）**。反汇编确认是 `BMMA.168256.AND.POPC`，不再是把 W3 放进 signed-s4 容器。
4. **SNN 真正有效的是 producer/consumer fusion 和避免中间张量落地。**相对关闭 fusion 的受控 A/B，最终组合在 T4 为 **1.764×**，T8 为 **1.740×**，T1–T8 几何平均为 **1.728×**。FC2 exact-sparse-T4 只有约 2% 的附加收益；projection/residual fusion 反而退化，未启用。

主图见 `bgemm_bench/results/figures/fig19_w4a4_final_frontier.png`，bit-serial W3A2 消融见 `bgemm_bench/results/figures/fig20_w3a2_attention_ablation.png`。

## 2. QANN W4A4 baseline

### 2.1 公平比较口径

- 两条路径读取同一个 W4 per-output-channel checkpoint。
- FP16 baseline：先将 W4 权重乘 scale 反量化为 FP16，再用 cuBLAS/cuDNN FP16 Tensor Core。
- W4A4：权重离线打包为 signed-s4；激活按原模型量化规则 `floor(x / scale + 0.5)` 后 clamp，再打包为 signed-s4；GEMM 使用整数 Tensor Core，int32 accumulator 在 epilogue 中执行 `acc * activation_scale * weight_scale + bias`。
- 最终数字使用固定 resident input 到模型输出的 forward-only 边界；不包含 ingress copy，也不包含 argmax。compile 只与 compile 比较，raw CUDA Graph 只与 raw CUDA Graph 比较。
- FP32 W4-dequant 模型只作为数值轨迹参考，不进入速度分母。

旧图中的黑色 QANN 点有两个来源：

| 旧图坐标 | 来源 | 实际配置 |
|---|---|---|
| x = 1.1242 ms | `fair_qann_baseline.json` | compiled blanket-FP16 |
| y = 76.8% | deploy frontier `qann_dense` | eager dense-W4 QANN |

因此该点并不是“同一个模型既测得 1.1242 ms 又测得 76.8%”。此外，旧 timing 是 forward-only，而后来 2.4668 ms 的数字包含 ingress 和 argmax，也不能直接互换。

### 2.2 实现

核心文件：

- `bgemm_bench/torch_extension/qann_w4a4_kernel.cu`
- `bgemm_bench/torch_extension/qann_w4a4.cpp`
- `bgemm_bench/torch_extension/qann_w4a4.py`
- `bgemm_bench/scripts/benchmark_qann_w4a4.py`
- `bgemm_bench/scripts/benchmark_qann_w4a4_fair.py`
- `bgemm_bench/tests/test_qann_w4a4.py`

48 个 transformer block linear 被替换，包括 qkv、proj、fc1、fc2。qkv 输入、after-attention、fc1 输入和 ReLU 后四类量化边界被折叠到 pack/linear 路径；patch embedding、head、residual、QK/AV 仍保留原精度路径。

反汇编确认生成了：

```text
IMMA.8832.S4.S4
```

因此这里不是“INT4 存储 + FP16 计算”，而是实际的 signed INT4 Tensor Core 指令。

原先 48 个 W4A4 linear 仅通过 pybind 暴露，`torch.compile` 会对每次 `linear_out` 产生 graph break；直接编译曾退化到 13.26 ms。现在使用带明确 mutation contract 和 fake implementation 的 `torch.library.custom_op` 注册，48 个调用可以留在编译图中，外围 quantizer/residual 也能由 Inductor 处理。

### 2.3 正确性

- W4A4 单层整数 oracle 测试：**10 passed**。
- 覆盖真实 qkv/proj/fc1/fc2 shape、正负激活、非对称取值范围、bias 和 per-channel scale。
- 首个 qkv 与 FP32 W4-dequant 的最大误差约 `9.5e-7`。
- 整图会因后续 activation quantizer 的离散边界放大很小的浮点差异，因此不能用“整图 logits 必须 bitwise equal”作为整数 GEMM 正确性的定义。
- ImageNet 固定 1000 张抽样，seed=1701，与最终 latency 文件成对：

| 路径 | Top-1 | Top-5 | 与 FP16 top-1 预测一致率 |
|---|---:|---:|---:|
| W4-dequant FP16 | 78.30% | 93.20% | 100% |
| W4A4 integer TC | 76.40% | 93.70% | 90.60% |

W4A4 在该 1000 张集合上 Top-1 下降 1.90 个百分点。正式发布前仍建议跑完整 50K ImageNet。

### 2.4 端到端时延

| 优化级别 | FP16 | W4A4 | W4A4 / FP16 结论 |
|---|---:|---:|---:|
| `torch.compile(max-autotune)` | 0.9783 ms | 1.2348 ms | 0.792× speedup，慢 26.2% |
| raw CUDA Graph | 2.1227 ms | 1.7986 ms | **1.180× speedup，快 15.3%** |

两个结论并不矛盾：W4A4 把 48 个 linear 和紧邻的 activation pack 做快了，所以 raw Graph 胜出；但 custom op 仍是编译器不能穿透的 opaque barrier，剩余 FP32 attention、quantizer、residual 的跨算子融合弱于纯 PyTorch FP16 图。当前最强 QANN baseline 仍是 compiled FP16。

### 2.5 QANN kernel breakdown

Torch profiler 的 kernel device-time 总和会受到 profiler 开销和 kernel overlap 影响，因此比例用于定位热点，端到端结论以 CUDA Event/Graph wall time 为准。

W4-dequant FP16 的 3.200 ms profiler device-time 中：

- FP16 GEMM/conv/head：约 **1.277 ms，39.9%**；
- activation quantizer 链（div、mul、abs、clamp、`+0.5`、floor、minimum）：约 **1.685 ms，52.6%**；
- residual、layout 和其他：约 **0.238 ms，7.5%**。

W4A4 的 2.354 ms profiler device-time 中：

- 48 个 W4A4 linear（含 int32 rescale/bias epilogue）：**0.836 ms，35.5%**；
- W4A4 activation quantize+pack：**0.116 ms，4.9%**；
- 尚未整数化的 attention FP32 GEMM：约 **0.338 ms，14.4%**；
- patch/head：约 **0.046 ms，2.0%**；
- 剩余 activation quantizer、residual 和逐元素算子约 **1.018 ms，43.2%**。

W4A4 的收益不只来自 GEMM 位宽，也来自把部分多 kernel quantizer 链折叠成一个 pack kernel。下一轮 QANN 优化的主要目标应是剩余 Q/K/V/attention quantizer 和 FP32 QK/AV，而不是继续微调已经只有 0.836 ms 的 48 个 linear。

## 3. SNN W3A2 attention

### 3.1 等效增量公式

设 timestep `t` 的累计状态为 `Q_t,K_t,V_t,A_t`，当前 spike 增量为 `dQ_t,dK_t,dV_t,dA_t`：

```text
Q_t K_t^T - Q_(t-1) K_(t-1)^T
  = Q_t dK_t^T + dQ_t K_(t-1)^T

A_t V_t - A_(t-1) V_(t-1)
  = A_t dV_t + dA_t V_(t-1)
```

累计 Q/K/V 和 attention tracer 均限制在 `[-2,2]` 或 `[0,2]`，用逻辑 W3 足够；每步增量为 `{-1,0,+1}`，是 A2。第一版确实曾把逻辑 W3 填入 signed-s4 容器并调用 `m8n8k32` INT4 WMMA；这不符合“像 W4A2 一样 bit-serial”的要求，现已只作为旧实验路径保留。

当前路径使用 W3 two's-complement 三个 bit-plane 和 A2 的 P/N 两个 bit-plane：

```text
W3 = b0 + 2*b1 - 4*b2
A2 = P - N

W3 × A2
  = popc(b0 & P) - popc(b0 & N)
  + 2 × [popc(b1 & P) - popc(b1 & N)]
  - 4 × [popc(b2 & P) - popc(b2 & N)]
```

每个 W3A2 点积需要 `3 × 2 = 6` 次 B1 AND+POPC。增量 QK 和 AV 都包含两个 W3A2 项，因此每个输出 tile 是 12 次 BMMA。生成的 SASS 为：

```text
BMMA.168256.AND.POPC
```

实现位于 `bgemm_bench/torch_extension/imma_aa_kernel.cu`，通过：

```bash
BGEMM_IMMA_AA_W3A2=1
```

启用。默认仍走更快的融合 INT8 AA。

两个实验变体：

- 默认 `BGEMM_IMMA_AA_W3A2=1`：CTA-local bit-plane pack，实测更快；
- 再加 `BGEMM_IMMA_AA_W3A2_COMPACT=1`：Q/K/V 每层每 timestep 只 pack 一次并由 row CTA 复用，但多一次 launch 和 global traffic，最终略慢；
- 旧 signed-s4 路径改为 `BGEMM_IMMA_AA_W3A2_S4=1`，不再作为 W3A2 主实现。

### 3.2 等效性验证

`test_aa_output_pack_deploy_integration.py` 已扩展为：

- timestep T1–T4；
- 累计 Q/K/V 显式 clamp 到 `[-2,2]`；
- W4 和 W5 projection 两种消费者；
- 比较 Q/K/V tracer、attention tracer、AV accumulator、after-attention voltage/tracer、P/N bitpack 和 projection 输出。

结果为 **2 passed**，所有字段均 `torch.equal`，即 bitwise exact。

### 3.3 性能消融

| T | 当前融合 INT8 AA | bit-serial W3A2 BMMA | slowdown |
|---:|---:|---:|---:|
| 1 | 0.683 ms | 1.099 ms | 1.610× |
| 2 | 1.540 ms | 2.411 ms | 1.566× |
| 3 | 2.345 ms | 3.726 ms | 1.589× |
| 4 | 3.144 ms | 5.076 ms | 1.615× |
| 5 | 3.912 ms | 6.372 ms | 1.629× |
| 6 | 4.724 ms | 7.675 ms | 1.625× |
| 7 | 5.518 ms | 8.953 ms | 1.623× |
| 8 | 6.357 ms | 10.287 ms | 1.618× |

退化原因：

1. Ada 的 B1 Tensor Core 原生形状是 `m16n8k256`。QK 的 head dimension 只有 K=64，因此每次 BMMA 有 75% 的 K 位是零 padding。
2. 增量恒等式每个 QK/AV 都有两项乘法；每项又有 3 个 W plane × 2 个 A plane。QK 每 CTA 是 `26 × 12 = 312` 次 BMMA，AV 是 `8 × 12 = 96` 次，总计 408 次。
3. 当前融合 INT8 路径同一 CTA 约执行 156 次 IMMA；bit-serial 路径的 Tensor Core 指令数约为 2.6×，还未计 bit packing 和 plane 加权累加。
4. T4 profile 中，bit-serial AA kernel 的 48 次 launch 合计约 **3.396 ms**，而当前融合 INT8 AA 约 **0.577 ms**。瓶颈首先是 BMMA 数量与 K=256 几何不匹配，不只是 pack。
5. producer-packed compact 版已经实做并测试，但相对 CTA-local 版在 T4 从 5.076 ms 变成 5.143 ms；省下重复 pack 不足以抵消额外 launch/global traffic。

因此现在可以严格地说：**负收益结论针对的已经是真正 bit-serial BMMA W3A2，而不是之前的 signed-s4 替代实现。**若要继续优化，关键不是再换存储标签，而是减少 12 次 plane-pair 计算或避免 QK 的 K64→K256 浪费；这受 Ada BMMA 指令形状限制。

## 4. 最终 SNN 优化与 breakdown

### 4.1 最终选择

启用：

- native DyHT-STBIF producer fusion；
- native AA + after-attention STBIF + P/N pack；
- native W4 FC1 + STBIF + P/N pack；
- FC2 exact-sparse-T4（小幅收益）。

不启用：

- bit-serial W3A2 BMMA AA（T1–T8 均慢约 1.57–1.63×）；
- W4 projection/residual/DyHT fusion（T4 从约 3.13 ms 退化到 4.38 ms）；
- 全零 block skip 作为主优化，因为当前问题中该收益不是重点。

最终干净测量的 T1–T8 latency：

```text
0.685, 1.501, 2.294, 3.132, 3.932, 4.695, 5.505, 6.288 ms
```

受控 A/B（同一时段、同一张卡；该时段外部训练任务使绝对值变慢，所以只使用比值）：

| T | 未融合 | 最终融合 | speedup | 降幅 |
|---:|---:|---:|---:|---:|
| 1 | 1.986 | 1.531 | 1.297× | 22.9% |
| 2 | 4.477 | 2.415 | 1.854× | 46.1% |
| 3 | 6.264 | 3.968 | 1.579× | 36.7% |
| 4 | 8.851 | 5.017 | **1.764×** | **43.3%** |
| 5 | 11.526 | 5.777 | 1.995× | 49.9% |
| 6 | 14.245 | 7.914 | 1.800× | 44.4% |
| 7 | 16.795 | 8.861 | 1.895× | 47.2% |
| 8 | 18.467 | 10.614 | **1.740×** | **42.5%** |

T1–T8 speedup 的几何平均为 **1.728×**。

### 4.2 T4 算子级 breakdown

干净 T4 profile 的 kernel device-time 总计 3.174 ms：

| 类别 | 时间 | 占比 |
|---|---:|---:|
| 其余 W4A2 linear | 1.035 ms | 32.6% |
| FC1 + STBIF + pack | 0.645 ms | 20.3% |
| QK + attention neuron + AV + after-attn epilogue/pack | 0.577 ms | 18.2% |
| DyHT + STBIF + pack | 0.454 ms | 14.3% |
| QKV STBIF producer/state update | 0.297 ms | 9.4% |
| patch/head/reduce/argmax/其他 | 0.167 ms | 5.2% |

### 4.3 AA kernel 内部的 memory、compute、epilogue、rescale

Nsight Compute 对一个 `aa_row_fused_vitb_kernel<8,true,false>` launch 的测量：

- duration：**7.78 µs**；
- Compute (SM) Throughput：**19.01%**；
- Memory Throughput：**31.68%**；
- DRAM Throughput：**6.68%**；
- L1 hit rate：**70.74%**；
- L2 hit rate：**93.52%**；
- grid：156 CTA，只有 **0.24 waves/SM**；
- 48 registers/thread，12.03 KiB static shared memory/CTA；
- NCU 识别到 23,760 条 fused FP32 和 19,008 条 non-fused FP32 指令，提示把可合并的 FP32 算术改为 FMA 的局部理论上限约 22%。

这些指标说明：

- **不是 DRAM 带宽瓶颈。**DRAM 只有 6.68%，绝大多数状态命中 L2。
- **也没有把 Tensor Core 吃满。**grid 太小且同步点多，计算吞吐只有 19%。
- kernel 的后半段会读写 `previous_av`、after-attention voltage/tracer 和 P/N plane；这些 memory/epilogue 工作与 QK/AV Tensor Core 计算串在一个 CTA 内，是当前主要尾部。
- rescale 在 epilogue 中执行 `int32 delta -> float -> * output_scale -> / threshold -> voltage accumulation -> STBIF -> P/N ballot`。它没有单独 kernel，因此不能在不改变同步、cache 和 overlap 的情况下给出一个“独立且精确”的 µs 数。根据 NCU 的 FP32 指令和低 DRAM 利用率，它属于 epilogue/compute 尾部，而不是内存搬运。

若强行拆出 rescale 单独计时，会重新引入全局 AV delta 写回、额外 launch 和读回，测到的是另一个实现而不是当前 fused kernel。这里保留真实的 0.577 ms AA 端到端时间，并用 NCU 资源指标解释内部瓶颈，不伪造相加可得的阶段时间。

## 5. A2 activation 存储建议

### 5.1 推荐：producer 直接生成 fragment-major P/N 双 bit-plane

对 ternary `{-1,0,+1}`：

```text
P = (x > 0)
N = (x < 0)
x = P - N
```

优点：

- 恰好 2 bit/element，相对 int8 理论上减少 4×；
- BMMA 可直接消费，无需先解码成 int8；
- producer 可以用 warp ballot 生成；
- fragment-major 排布可让 gmem→smem 是连续 copy，避免 consumer 中重新 transpose/pack。

以一个 block 的四个 linear 输入为例：

```text
qkv/proj/fc1: 3 × 197 × 768
fc2:             197 × 3072
总计:          1,059,072 elements
```

- int8：1,059,072 B/block/timestep；
- 紧凑 2-bit：264,768 B，节省 794,304 B；
- 12 blocks：每 timestep 少约 **9.53 MB** 的逻辑 activation 流量。

若保留当前 M=256、K 对齐后的 fragment-major padding，则约 393,216 B/block/timestep，仍比 int8 小 2.69×，12 blocks 每 timestep 少约 **7.99 MB**。

### 5.2 其他方案

1. **单个 2-bit code**：`00=0, 01=+1, 10=-1`，也是 2 bit/element，作为 cache/传输格式很好；但 BMMA 前仍要拆成 P/N，INT8 IMMA 前要解码，因此不适合当前即时计算热路径。
2. **稀疏 index list**：若使用约 16-bit index 加 sign，只有非零密度低于约 `2/17 ≈ 11.8%` 时才比 dense P/N 更省；计入 offset/alignment 后阈值更低。应由实测 density 决定，不能默认。
3. **每个 16×256 tile 的 2-bit flag**：相对一个 1024 B 的 P/N tile，flag 仅 0.25 B，开销约 0.024%。它适合辅助全零 skip 或选择 W4A1/W4A2，但若不能在 producer 端生成并对 CTA 分组，动态分支/调度成本会抵消收益。

当前最合理的路线是：**保留 P/N 双 bit-plane 作为 W4A2 linear 的 compute-native format，producer 与 consumer 之间不再物化 int8 activation；attention 继续使用当前更快的融合 INT8 IMMA。**W3 三 plane 已在实验路径中实现，但在 Ada 的 K256 BMMA 形状下没有端到端收益，不应默认替换 Q/K/V 的 int8 状态。

## 6. 验证与复现结果

- `test_qann_w4a4.py`：10 passed。
- `test_aa_output_pack_deploy_integration.py`，W3A2、T1–T4、W4/W5：2 passed。
- 最终 `snn_bitpack` T1–T8：
  - eager 与 own backend bitwise exact；
  - 每次 Graph replay bitwise exact；
  - recurrent state poisoning/replay sequence 通过；
  - timed replay 零 tensor allocation；
  - capture counter 与 native state 数量通过；
  - 所有 case `passed=True`。

主要结果文件：

- `bgemm_bench/results/qann_w4a4_fair_compiled_imagenet1k_seed1701_gpu3.json`
- `bgemm_bench/results/snn_s8aa_bitserial_ab_gpu2.json`
- `bgemm_bench/results/snn_w3a2_bitserial_ab_gpu2.json`
- `bgemm_bench/results/snn_w3a2_bitserial_compact_ab_gpu2.json`
- `bgemm_bench/results/snn_final_optimized_gpu2_t1_t8.json`
- `bgemm_bench/results/snn_final_validated_gpu2_t1_t8.json`
- `bgemm_bench/results/profiles/qann-w4-dequant-fp16-gpu2.json`
- `bgemm_bench/results/profiles/qann-w4a4-gpu2.json`
- `bgemm_bench/results/profiles/stepwise-t4-final-optimized-gpu2.json`
- `bgemm_bench/results/profiles/ncu-aa-s8-gpu2.ncu-rep`

注意：后半段验证期间，8 张 4090 均被外部进程占用约 86–91%，因此这些 run 只用于 correctness/release gate，不用于主图的绝对 latency。主图使用外部任务启动前得到的干净测量。
