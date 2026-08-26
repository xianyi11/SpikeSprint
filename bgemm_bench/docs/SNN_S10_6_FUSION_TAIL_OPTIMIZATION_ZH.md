# S10.6：ST-BIF Fusion Tail 优化实现与实验记录

## 1. 结论

本次按照 `SNN_S10.6_optimization.md` 完成了 A 到 F 的实现和消融。最终 S10.6 production 组合为：

```text
A  Endpoint parameter hoist
B  Endpoint direct Packed-A2
C  Steady trace store suppression
D  FC1 CHUNKED state prefetch
```

以下候选不进入 production：

```text
D-LATE  FC1 late prefetch：明确负优化
E       FC1 warp-pair barrier：明确负优化
F       QKV V-route local barrier：端到端存在跨 warp 同步错误
```

在 RTX 4090 上，以同进程 S10.4 为 baseline，100 张 ImageNet 图片的两种 capture 顺序都满足：

```text
T1-T8 maximum_absolute_logit_error = 0
T1-T8 prediction_agreement         = 100%
forward/reverse 所有 timestep 延迟均下降
T8 reduction                       = 1.65% / 2.03%
```

因此 A+B+C+D 通过文档要求的 production gate；E/F 只保留实验开关。

## 2. 实现范围

核心 CUDA 修改位于：

```text
bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu
```

扩展版本升级到：

```text
binary_neuron_w5a1_bgemm_v7
```

新增开关：

```bash
BGEMM_S10_6_ENDPOINT_PARAM_HOIST=0|1
BGEMM_S10_6_ENDPOINT_DIRECT_PACK=0|1
BGEMM_S10_6_TRACE_STORE_SKIP=0|1
BGEMM_S10_6_FC1_PREFETCH=FULL|CHUNKED|LATE
BGEMM_S10_6_FC1_PAIR_BARRIER=0|1
BGEMM_S10_6_QKV_V_DIRECT_PACK=0|1
```

未设置开关时仍使用原 S10.4 specialization。正式 S10.6 只启用 A+B+C+D，并且作用于所有 transformer block 和所有适用的 timestep，不做逐 block 或逐 timestep 的特殊调度。

## 3. 正式优化

### 3.1 A：Endpoint 参数提升

M32N64 endpoint 中，一个线程处理不同 row 的两个 4-channel vector，但二者 channel 相同。旧路径在两次循环中重复读取同一组：

```text
2 x half2 scale
2 x half2 endpoint bias
```

S10.6 在进入循环前根据 `tid % 16` 读取一次，并在两个 row 上复用。数学顺序、FP16/FP32 类型和 state 均不变。

A 单独使用时收益不完全稳定：projection steady 略慢约 0.5%，但 FC2 init/steady 分别快约 3.3%/1.9%。因此 A 不单独发布，而与 B 一起接受。

### 3.2 B：Endpoint 直接生成 Packed-A2

旧 endpoint tail：

```text
ST-BIF 产生 4 个 INT8 code/thread
  -> shared_endpoint_codes 写入
  -> CTA __syncthreads()
  -> 第二遍 shared 读取
  -> 32-lane ballot
  -> Packed-A2 P/N
```

新路径：

```text
ST-BIF 产生 4 个 INT8 code/thread
  -> register 内生成 positive/negative 4-bit nibble
  -> 8-thread subgroup shuffle-OR
  -> subgroup leader 直接写 Packed-A2 P/N
```

因为：

$$
8\ \text{threads}\times4\ \text{channels/thread}=32\ \text{channels},
$$

每个 8-thread subgroup 正好构造一个 `uint32_t` P word 和一个 `uint32_t` N word。该路径删除了每个 M32N64 CTA 的约 2 KiB shared code 写、2 KiB shared code 读、一次 CTA barrier 和第二次 code traversal。

A+B 的正反序 microbenchmark 均为正收益：

| Kernel | Forward speedup | Reverse speedup |
|---|---:|---:|
| Projection endpoint init | 1.118x | 1.116x |
| Projection endpoint steady | 1.084x | 1.084x |
| FC2 endpoint init | 1.007x | 1.007x |
| FC2 endpoint steady | 1.011x | 1.011x |

### 3.3 C：稳态 tracer 无变化时禁止写回

在 T2+ 稳态路径中，cumulative/voltage 仍按原语义每步更新；只有 tracer 写回增加：

```cpp
if (next_trace != old_trace) {
    store(next_trace);
}
```

该判断应用到：

```text
QKV fused ST-BIF
FC1 fused ST-BIF
Projection endpoint
FC2 endpoint
```

T1 init 仍无条件初始化，因而没有历史状态依赖。C 的 microbenchmark 正反序均为正，单 kernel 收益约 0.3% 到 1.2%。

### 3.4 D：FC1 CHUNKED state prefetch

S10.4 FULL 会在 mainloop 前一次性预取全部 FP16 voltage 和 INT8 tracer，并让它们跨整个 mainloop 保持 live。S10.6 CHUNKED 改为：

```text
mainloop 前       预取 state item 0:4
第一个 K tile 后  预取 state item 4:8
继续 BMMA
ST-BIF tail 消费全部 state
```

这不减少 state bytes，只缩短后一半 state 的寄存器 live range。正反序 microbenchmark 分别为 1.017x 和 1.014x。

Nsight Compute 的同配置 FULL/CHUNKED 对比为：

| FC1 steady metric | FULL | CHUNKED |
|---|---:|---:|
| Registers/thread | 110 | 103 |
| Register CTA limit | 3 | 3 |
| Achieved active warps | 27.58% | 27.95% |
| Long scoreboard | 22.75% | 21.92% |
| BMMA instructions | 147456 | 147456 |

即 CHUNKED 实际降低了寄存器数量，同时不改变 BMMA 工作量。

## 4. 被拒绝的候选和问题轨迹

### 4.1 D-LATE：预取过晚

LATE 在第一个 K tile 后才加载全部 state。结果正反序分别为：

```text
8.605696 -> 8.986624 us，0.958x
8.607744 -> 8.995552 us，0.957x
```

状态读取不能再被足够的 BMMA 覆盖，long-latency dependency 进入 tail critical path，因此慢约 4.4%。

### 4.2 E：64-thread warp-pair barrier

E 把 FC1 的 256-thread CTA barrier 拆为四个 64-thread named barrier。虽然 M16N32 consumer 分组在逻辑上成立，但额外的 pair mapping、named-barrier 管理和更不均匀的 warp progress 使延迟从约 8.61 us 增加到约 11.02 us：

```text
forward speedup = 0.781x
reverse speedup = 0.781x
```

这是约 28% 的明确负优化，production 固定关闭。

### 4.3 F：QKV V-route 局部 barrier

F 尝试将 V route 的 CTA barrier 缩小为两个 128-thread group。随机单次 kernel snapshot 可以通过，steady microbenchmark 也约快 0.6%，但完整网络从 T2 开始出现 logit divergence。

根因不是 V 输出坐标，而是 producer dependency：一个局部 consumer group 需要的 shared trace 可能由另一个 warp group 的 BMMA epilogue 写入。128-thread barrier 只能同步本组线程，不能证明所有所需 producer 已完成。因此：

```text
单次随机 exactness 通过 != 连续 timestep 状态机正确
```

F 保留为显式实验开关，但 S10.6 production 强制为 0。若继续优化，必须重新设计 producer ownership，不能只缩小 barrier。

### 4.4 FC1 init microbenchmark 表面回退

accepted-combination microbenchmark 中 FC1 init 约慢 2.3%，但正式 S10.6 的 D/C 只 dispatch 到 steady specialization；init 明确回退原 cubin。这里的差异来自图 capture/测量漂移，不是 production T1 代码变化。完整 T1 仍在两种 capture 顺序下分别快 5.38 us 和 5.87 us，主要来自 12 个 projection endpoint 与 11 个 FC2 endpoint 的 A+B direct-pack。

## 5. Nsight Compute 证据

以下为代表性单次 NCU 采样。NCU replay 会扰动绝对 latency，因此 latency 结论采用 CUDA Graph microbenchmark；此表主要用于解释 traffic 和资源变化。

| Kernel | Metric | S10.4 | S10.6 | 解释 |
|---|---|---:|---:|---|
| QKV steady | BMMA instructions | 96768 | 96768 | GEMM 不变 |
| QKV steady | L1 store sectors | 42552 | 42552 | 随机 fixture 中 C 命中率有限 |
| FC1 steady | Registers/thread | 110 | 103 | CHUNKED 缩短 live range |
| FC1 steady | L1 store sectors | 105888 | 94838 | C 抑制无变化 tracer store |
| Projection steady | L1 load sectors | 144888 | 136632 | A 参数复用和 B 二次 pass 删除 |
| Projection steady | L1 store sectors | 53304 | 47280 | C/B 减少写流量 |
| Projection steady | Shared load wavefronts | 54324 | 49596 | 删除 code secondary pass |
| Projection steady | Shared store wavefronts | 3588 | 2400 | 删除 shared code staging |
| FC2 steady | L1 load sectors | 386808 | 378552 | A/B 减少 endpoint tail 请求 |
| FC2 steady | Shared store wavefronts | 3588 | 2400 | 删除 shared code staging |

所有四种代表 kernel 的 BMMA instruction 数完全相同，说明加速来源是 fusion tail 的 traffic、barrier 和 state 管理，而不是减少矩阵乘计算。

## 6. 单 kernel 最终组合

协议：RTX 4090，同进程两张 CUDA Graph；每张图包含 100 次 kernel，warmup 20，100 rounds，每 round replay 5 次；报告每次 kernel 中位数。

| Kernel | S10.4 | S10.6 | Saved | Speedup |
|---|---:|---:|---:|---:|
| QKV init | 4.146784 us | 4.173696 us | -0.026912 us | 0.994x |
| QKV steady | 4.323328 us | 4.296704 us | +0.026624 us | 1.006x |
| Projection endpoint init | 3.729408 us | 3.338240 us | +0.391168 us | 1.117x |
| Projection endpoint steady | 3.954688 us | 3.637248 us | +0.317440 us | 1.087x |
| FC1 init | 6.547456 us | 6.700608 us | -0.153152 us | 0.977x |
| FC1 steady | 8.605536 us | 8.257536 us | +0.348000 us | 1.042x |
| FC2 endpoint init | 6.905856 us | 6.854656 us | +0.051200 us | 1.007x |
| FC2 endpoint steady | 7.104512 us | 7.026688 us | +0.077824 us | 1.011x |

反序 capture 的符号与数量级一致。QKV init 与 FC1 init 没有 production 修改，不能把微小负值解释为真实代码回退。

## 7. 端到端 latency

协议：同进程、同 GPU、同 checkpoint 和相同 100 张 ImageNet 图片；两张 CUDA Graph 交替计时；warmup 20，每个 horizon 100 rounds；输入 staging 外的 host 转换不计时，graph 内 ingress D2D 和最终同步计时。

### 7.1 Baseline-first capture

| T | S10.4 | S10.6 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| 1 | 0.406601 ms | 0.401218 ms | 5.383 us | 1.324% |
| 2 | 0.859263 ms | 0.844400 ms | 14.863 us | 1.730% |
| 3 | 1.327146 ms | 1.305574 ms | 21.572 us | 1.625% |
| 4 | 1.793818 ms | 1.765415 ms | 28.403 us | 1.583% |
| 5 | 2.261632 ms | 2.225092 ms | 36.540 us | 1.616% |
| 6 | 2.729125 ms | 2.684783 ms | 44.342 us | 1.625% |
| 7 | 3.198270 ms | 3.144800 ms | 53.470 us | 1.672% |
| 8 | 3.664727 ms | 3.604431 ms | 60.296 us | 1.645% |

### 7.2 Candidate-first capture

| T | S10.4 | S10.6 | Saved | Reduction |
|---:|---:|---:|---:|---:|
| 1 | 0.406381 ms | 0.400508 ms | 5.873 us | 1.445% |
| 2 | 0.898401 ms | 0.881792 ms | 16.609 us | 1.849% |
| 3 | 1.327672 ms | 1.303701 ms | 23.971 us | 1.805% |
| 4 | 1.800679 ms | 1.765621 ms | 35.058 us | 1.947% |
| 5 | 2.270055 ms | 2.224601 ms | 45.454 us | 2.002% |
| 6 | 2.740417 ms | 2.684754 ms | 55.664 us | 2.031% |
| 7 | 3.210665 ms | 3.144520 ms | 66.145 us | 2.060% |
| 8 | 3.678864 ms | 3.604257 ms | 74.607 us | 2.028% |

两个顺序的平均 reduction 分别为 1.60% 和 1.90%。二者所有 timestep 同方向，而且 T8 均高于 0.5%，因此不是 S10.5 中会随 capture 顺序翻转的测量噪声。

## 8. 正确性与安全性

100 张 ImageNet 图片、T1-T8 的结果为：

```text
maximum_absolute_logit_error = 0
mean_absolute_logit_error    = 0
prediction_agreement         = 100%
top-1 change                 = 0 pp
```

这证明 A+B+C+D 相对 S10.4 为 bit-exact，而不是精度近似。

Compute Sanitizer memcheck 分别覆盖：

```text
projection_endpoint_steady
fc1_steady
qkv_steady
```

三个正式路径均为：

```text
ERROR SUMMARY: 0 errors
```

另外运行现有 CUDA 回归测试：

```text
test_s10_qkv_tail_t1_t8_matches_s753_with_aux_elided
test_s6_production_fused_fc1_is_bit_exact
test_runtime_w4_fc1_fusion_matches_generic_fc2_t1_t2
```

结果为 `3 passed`。

## 9. 结果文件

```text
bgemm_bench/results/snn_s10_4_s10_6_fusion_tail_forward_gpu0.json
bgemm_bench/results/snn_s10_4_s10_6_fusion_tail_reverse_gpu0.json
bgemm_bench/results/profiles/snn_s10_6_fused_kernel_ablation_forward_gpu0.json
bgemm_bench/results/profiles/snn_s10_6_fused_kernel_ablation_reverse_gpu0.json
bgemm_bench/results/profiles/snn_s10_6_ncu_summary_gpu0.json
bgemm_bench/results/profiles/s10_6_sanitizer/
```

## 10. 复现命令

单 kernel 消融：

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s10_6_fused_kernels.py \
  --device cuda:0 --warmup 20 --rounds 100 \
  --operations-per-graph 100 --replays-per-round 5
```

端到端：

```bash
CUDA_VISIBLE_DEVICES=0 BGEMM_S10_6_CANDIDATE=PRODUCTION \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s10_6.py \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --data /data/ImageNet/val --device cuda:0 \
  --samples 100 --warmup 20 --rounds 100 --skip-early-exit
```

增加 `--candidate-first-capture` 可复现 reverse 顺序。

## 11. 最终决策

- A 单独有混合结果，但 A+B 在 projection/FC2 init/steady 的正反序全部为正，接受组合。
- B 是本轮主要 T1 收益来源；它删除 endpoint 的临时 code shared round-trip 和 CTA barrier。
- C 在所有 steady fused tail 上收益为正，接受。
- D 只接受 CHUNKED；LATE 因 state load 暴露在 critical path 上而拒绝。
- E 慢约 28%，拒绝。
- F 无法满足连续 timestep 正确性，拒绝。
- 正式 S10.6=A+B+C+D，相对 S10.4 在 T1 减少 5.38-5.87 us，在 T8 减少 60.30-74.61 us，并保持 T1-T8 bit-exact。

## 12. S10.6 每个 fused linear 的内部 breakdown

### 12.1 测量口径

本节重新编译带 `-lineinfo` 的正式 S10.6 A+B+C+D kernel，并对下面 8 个 case
各采集 3 次 Nsight Compute `SourceCounters`：

- QKV + ST-BIF：init / steady；
- Projection + residual + endpoint：init / steady；
- FC1 + ST-BIF：init / steady；
- FC2 + residual + next-norm1 endpoint：init / steady。

阶段百分比是三次 `Warp Stall Sampling (All Samples)` 合并后的 PC 驻留占比，完整
kernel 闭合到 100%。它适合回答“warp 的时间主要驻留在哪段代码”，但不是各阶段
独立计时，因此表中的等效微秒只能按下式作为归因 proxy：

$$
t_{stage,proxy}=p_{PC,stage}\times t_{isolated\ CUDA\ Graph\ kernel}
$$

正式 isolated latency 使用 forward/reverse 两种 capture 顺序的中位数均值，避免单一
capture 顺序偏差。shared handoff 使用当前源码的 `__syncthreads()` lineinfo 定位，而
不是误用编译器插入的 reconvergence `BSYNC`。

### 12.2 完整阶段占比

| 算子 | phase | setup | G2S issue | G2S sync | S2R A | S2R W | BMMA | INT/control | FC1 state prefetch | FP16 epi | FP16->shared | handoff | handoff 后 tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV + ST-BIF | init | 9.95% | 1.67% | 13.28% | 0.12% | 4.71% | 19.54% | 14.89% | 0.00% | 8.46% | 0.36% | 0.12% | **26.92%** |
| QKV + ST-BIF | steady | 8.31% | 1.27% | 14.84% | 0.06% | 5.77% | 17.49% | 12.24% | 0.00% | 8.89% | 0.40% | 0.06% | **30.66%** |
| Projection + endpoint | init | 17.22% | 0.44% | 4.75% | 0.11% | 1.21% | 12.91% | 16.23% | 0.00% | 8.72% | 0.33% | 0.55% | **37.53%** |
| Projection + endpoint | steady | 9.29% | 1.69% | 6.34% | 0.00% | 2.22% | 14.68% | 15.73% | 0.00% | 5.70% | 0.21% | 0.21% | **43.93%** |
| FC1 + ST-BIF | init | 2.12% | 0.67% | 20.69% | 5.58% | 1.41% | 8.93% | 8.00% | 0.00% | 5.02% | 0.19% | 0.00% | **47.38%** |
| FC1 + ST-BIF | steady | 6.53% | 0.57% | 0.57% | 1.81% | 3.32% | 12.52% | 16.48% | **23.15%** | 5.93% | 0.19% | 0.00% | **28.95%** |
| FC2 + endpoint | init | 9.99% | 1.50% | 9.02% | 0.15% | 6.55% | 29.87% | 23.81% | 0.00% | 3.59% | 0.10% | 0.10% | **15.32%** |
| FC2 + endpoint | steady | 5.37% | 2.11% | 7.33% | 0.29% | 4.70% | 29.82% | 26.89% | 0.00% | 4.79% | 0.10% | 0.24% | **18.36%** |

### 12.3 Tail 到底占多少

| 算子 | phase | isolated latency | handoff 后 tail | tail 等效时间 proxy | 三次采样范围 |
|---|---:|---:|---:|---:|---:|
| QKV + ST-BIF | init | 4.356 us | **26.92%** | 1.173 us | 26.72%-27.26% |
| QKV + ST-BIF | steady | 4.565 us | **30.66%** | 1.399 us | 30.47%-31.00% |
| Projection + endpoint | init | 3.331 us | **37.53%** | 1.250 us | 35.00%-41.25% |
| Projection + endpoint | steady | 3.657 us | **43.93%** | 1.607 us | 39.12%-46.65% |
| FC1 + ST-BIF | init | 6.644 us | **47.38%** | 3.148 us | 47.02%-47.85% |
| FC1 + ST-BIF | steady | 8.265 us | **28.95%** | 2.392 us | 28.78%-29.15% |
| FC2 + endpoint | init | 6.865 us | **15.32%** | 1.052 us | 14.01%-16.21% |
| FC2 + endpoint | steady | 7.005 us | **18.36%** | 1.286 us | 18.22%-18.52% |

FC1 steady 需要额外解释：S10.6-D 把 state prefetch 从 neuron tail 前移并与 K256
mainloop 重叠。只数 barrier 后代码时 tail 是 28.95%；若按“服务于神经元状态更新的
语义工作”计算，还需包括 23.15% 的 state prefetch，合计为：

$$
p_{FC1,steady,semantic\ tail}=28.95\%+23.15\%=52.09\%
$$

其等效时间 proxy 为 4.305 us。该数不能和 2.392 us 相加成为真实串行延迟，因为
prefetch 正在和 mainloop 重叠；它说明 FC1 steady 仍有约一半的 warp 驻留与状态访问、
神经元更新和 pack 有关。

### 12.4 结论

- **最需要继续优化的是 Projection endpoint**：steady tail 为 43.93%，且其矩阵乘较短，tail 很容易成为主导项。
- **FC1 init 的 tail 最大**：47.38%；T1 没有历史 state read，因此瓶颈主要是新 state 写回、发放判断和 PackedA2 生成。
- **FC1 steady 不能只看 28.95%**：包含被前移的 state prefetch 后语义 tail 为 52.09%，S10.6-D 只是把其中一部分隐藏到 mainloop。
- **FC2 仍以 K3072 mainloop 为主**：tail 仅为 init 15.32%、steady 18.36%，继续只优化 endpoint 的端到端杠杆小于 Projection/FC1。
- **QKV 居中**：正式 S10.6 还在 tail 内直接生成 AA INT4 consumer layout；因此 init/steady tail 分别为 26.92%/30.66%，steady 还包含历史 voltage/cumulative state 读取。

### 12.5 Tail 内部的进一步 breakdown

下面各表只对 **handoff 后 tail 自身**重新归一化，因此每一行加起来为 100%，不是
整个 kernel 的百分比。括号中的数是该子阶段占完整 fused kernel 的比例。

分类口径如下：

- setup/index/parameter：CTA/row/channel 索引、参数读取和循环控制；
- residual：读取 residual、与 linear FP16 输出相加并写 residual output；
- state read/decode/accumulate：读取历史 voltage/cumulative/tracer，并完成 load-dependent decode/accumulate；
- neuron/quantizer：阈值比较、spike/code 生成和 tracer 饱和约束；
- state writeback：voltage/cumulative/tracer 状态写回；
- pack/output：ballot/shuffle、PackedA2 或 Q/K/V INT4 consumer layout 构造与写回；
- padding：对未启动行/列的持久 buffer 清零；
- control/exit/other：编译器 reconvergence、分支尾部和无法再可靠细分的公共控制。

### 12.5.0 每个表项到底表示什么

表中的 `x% (y%)` 有两个分母：`x%` 是该项目占 **handoff 后 tail** 的比例，`y%`
是它占 **完整 fused kernel** 的比例。前者回答 tail 内部谁最慢，后者才表示即使把该项
完全消除，完整 kernel 最多能减少多少。它们来自三次 NCU SourceCounters PC sample
汇总，不是若干个能够独立相加的 CUDA Event 计时。

| 表项 | 包含的具体工作 | 不包含什么 | 合适的优化方向 |
|---|---|---|---|
| setup/index/parameter | 由 CTA/warp/lane 计算 row、channel、word、fragment offset 和 state/output 地址；读取 scale、bias、threshold 等参数；建立循环与有效区 predicate | 不包含真正的 BMMA，也不等于 DRAM payload | 对固定 ViT-B shape 做编译期专化；把重复地址改为 base pointer + 常量增量；跨多个 row 提升相同 scale/bias；减少 64-bit 乘法和 runtime route 分支。需要同时检查新增 live register，不能只看源码指令数 |
| residual | 从 global 读取 residual，将其与本次 linear FP16 输出相加，并把 residual output 写回 | 不包含 neuron state，也不包含 PackedA2 | 使用连续 half2/half4 load/store；让 accumulator ownership 与 residual channel 连续布局一致；若下一消费者允许，继续融合以消除 residual output 的 global round-trip。跨 block residual 仍被后续算子使用时不能直接删写回 |
| state read/decode/accumulate | steady 路径读取历史 voltage/cumulative/tracer，等待 load 后解码 packed/向量 state，并与本次 input/current 累加 | FC1 init 中没有历史 state global load；其对应行主要是 shared transpose 中 `input_delta` 的读取 | init/steady 独立模板；steady state 提前预取并与 mainloop 重叠；连续 half2/64-bit state IO；用多组独立 state item 增加 ILP。若预取延长寄存器 live range导致 occupancy 下降，收益会反转 |
| neuron/quantizer | threshold 比较、tracer 上下界约束、生成 `-1/0/+1` code，以及从 voltage 中减去 spike | 不包含 state global write 和最终 packed layout store | half2/packed-byte SIMD；预计算 inverse threshold；init 利用固定 tracer 简化不可达分支；保持 checkpoint 的比较顺序和边界语义，避免为了少一条指令改变精度 |
| state writeback | 写入供下一 timestep 使用的新 voltage/cumulative/tracer | 不是冗余的 reset；init 也必须产生 T2 的输入状态 | 合并为对齐的 32/64-bit store；只在严格证明旧值仍正确时跳过 store；让 state owner 与输出 owner 一致，减少地址重算。init retained buffer 含上一请求旧值时不能跳过零值写回 |
| pack/output | 将 code 变成下游直接消费的布局：P/N ballot、warp shuffle、PackedA2 swizzle；QKV 还包括 Q/K/V INT4 nibble 打包、V shared transpose 和 global write | 这里的 INT4 指 layout/存储构造，不是本段重新执行 INT4 Tensor Core GEMM | 直接从 neuron owner 生成 consumer layout；删除 shared code round-trip；让多个 lane 合并连续 store；减少 fragment offset 计算；分别 profile Q/K/V，优先处理含 shared remap/barrier 的 V 路径 |
| padding | 将真实 token/通道之外、但仍属于持久 packed contract 的区域写零，防止下一层读取上次请求的旧数据 | 不是有效 token 的计算 | 裁剪无效 CTA；仅在 T1 一次性规范化持久 padding；由活跃 CTA 分摊清零；若能修改下游边界合同，则让 consumer predicate 掉 padding。必须证明跨请求不会读到陈旧值 |
| control/exit/other | loop back-edge、分支 reconvergence、predicate 合流、return 和无法稳定映射到单一源码语义的 SASS | 不能全部解释为“无用整数计算” | 将 init/steady、emit_aux、固定 shape 编译期专化；固定小循环完全展开；减少层层 runtime flag。不要为很小的控制项拆成多个 CUDA kernel，否则 launch/调度开销通常更大 |

各算子的同名表项还具有不同的具体数据：

- QKV 的 pack/output 是三条不同路线的平均值：Q 直接打包、K 做 QK-ready swizzle，
  V 还需要 shared scratch、CTA barrier 和 AV-ready 转置布局；
- projection/FC2 endpoint 的 residual 是真实 residual global read-add-write；
- FC1 的 input 来自 BMMA accumulator 经 shared transpose 后的 FP16 `input_delta`；
- steady state read 的 PC sample 常落在第一条依赖消费者指令，而不是 `LDG` 自身，因此不能把
  `state read/decode` 的百分比解释成纯整数 decode latency。

注意 PC sampling 把 global load 的等待归因到第一条消费结果的指令。例如 QKV steady
的 64-bit voltage load 等待主要落在后续 `SHF.R.U64`。因此将 memory load 与
decode/accumulate 合并，不能把表中的整数 decode 占比误认为纯计算时间。

#### 12.5.1 QKV + ST-BIF tail

| phase | setup/index | state read/decode | neuron/quantizer | state writeback | Q/K/V INT4 pack/output | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|
| init | 22.79% (6.13%) | 0.00% | 17.92% (4.82%) | 11.28% (3.04%) | **31.19% (8.40%)** | 4.65% (1.25%) | 12.17% (3.28%) |
| steady | 19.59% (6.00%) | **33.52% (10.28%)** | 13.37% (4.10%) | 3.01% (0.92%) | **24.11% (7.39%)** | 0.00% | 6.40% (1.96%) |

T1 没有历史 state read，最大单项是生成 Q/K/V 的 INT4 AA consumer layout，占 tail
31.19%、完整 QKV kernel 8.40%。steady 的第一大项转为 state read/decode，占 tail
33.52%；INT4 layout 仍占 tail 24.11%。因此 QKV 下一步不应只优化 neuron compare，
更大的杠杆是 state-load dependency chain 与 Q/K/V layout 写回。

#### 12.5.2 Projection endpoint tail

| phase | setup/index | residual | state read/decode | neuron/quantizer | state writeback | PackedA2 pack/output | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 23.53% (8.83%) | 23.82% (8.94%) | 0.00% | 7.35% (2.76%) | 1.18% (0.44%) | **26.18% (9.82%)** | 5.00% (1.88%) | 12.94% (4.86%) |
| steady | **30.05% (13.20%)** | 19.47% (8.55%) | **21.63% (9.50%)** | 5.77% (2.53%) | 0.48% (0.21%) | 15.14% (6.65%) | 1.68% (0.74%) | 5.77% (2.53%) |

Projection steady 的 tail 虽然总占比最高，但瓶颈不是单一 ST-BIF 比较：setup/index、
历史 state read/decode 和 residual 三项合计占 tail 71.15%。这说明下一步应优先减少
地址生成、状态依赖链和 residual/state 的 global round-trip，而不是继续微调比较指令。

#### 12.5.3 FC1 + ST-BIF tail

| phase | setup/index | shared input read / state decode | neuron/quantizer | state writeback | ballot + PackedA2 output | control/other |
|---|---:|---:|---:|---:|---:|---:|
| init | 1.10% (0.52%) | 25.84% (12.24%) | 7.15% (3.39%) | 8.25% (3.91%) | **53.18% (25.20%)** | 4.48% (2.12%) |
| steady | 2.09% (0.61%) | 12.02% (3.48%) | 20.40% (5.91%) | 12.20% (3.53%) | **47.36% (13.71%)** | 5.92% (1.71%) |

FC1 handoff 后最大项明确是 ballot、fragment offset 和 P/N PackedA2 store：init/steady
分别占 tail 53.18%/47.36%。steady 另有 23.15% 的完整-kernel PC 驻留属于已前移并
与 mainloop 重叠的 state prefetch；该部分不在上表的 handoff 后 100% 中。换言之，
FC1 的两个现实优化目标是：继续隐藏/缩短 state prefetch，以及减少 PackedA2 地址生成
和两 plane 写回，而不是只缩短阈值比较。

这里需要修正一个容易造成错误优化的命名：FC1 init 的 `25.84%` **不是读取全零历史
state**。生产 kernel 已使用 `FC1_STATE_MODE=1`，编译器直接令：

```text
initial voltage = 0.5
initial tracer  = 0
```

并删除历史 voltage/tracer 的 global load。NCU 对该 init 分类测得：

| 证据 | FC1 init | FC1 steady |
|---|---:|---:|
| L1 global tag request | 0 | 0（steady global state load 已在 handoff 前预取） |
| shared wavefront | 18,912 | 18,912 |
| 等效时间代理 | 0.814 us | 0.288 us |

因此 init 的该项实际是读取 shared transpose 中本 timestep 的 `input_delta`，随后构造
accumulated voltage。这个 input 不是已知的零，而是 FC1 W4A2 的本次计算结果，不能删除。
另外，init 产生的新 voltage/tracer 是 T2 的输入；即使历史 state 不读，next-state 写回也
必须保留。retained buffer 还可能含上一张图片的旧状态，所以 code 为零时也不能简单跳过
tracer 覆盖写。

##### G：FC1 init state-elide 候选（正确但拒绝）

为了验证还能否在现有 init 模板上继续消除工作，新增可复现开关：

```text
BGEMM_S10_6_FC1_INIT_STATE_ELIDE=1
```

候选保持 BMMA mainloop、shared transpose、input read 和 next-state write 不变，只在
`FC1_STATE_MODE=1` 中利用固定初值尝试删除 tracer 上界判断、负 spike 判断和恒零的
negative ballot。输出逐 bit 检查覆盖 voltage、INT8 tracer、positive PackedA2 和
negative PackedA2，四项全部 exact。

| capture 顺序 | S10.6 baseline | G candidate | 变化 |
|---|---:|---:|---:|
| forward | 6.373376 us | 6.592512 us | 慢 3.44% |
| reverse | 6.373376 us | 6.598656 us | 慢 3.53% |

该候选在两个 capture 顺序都稳定负优化，说明现有 `FC1_STATE_MODE=1` 已经完成历史 state
消除和大部分常量传播；新增专化没有减少 shared input traffic 或必要 state/output store，
反而改变 SASS 调度并缩短原来四个 state item 之间的 latency-hiding 空间。因此 G 保留为
消融代码但默认关闭，正式 S10.6 仍为 A+B+C+D。要真正消掉这里的 shared input read，
必须重新设计 BMMA accumulator ownership，使 neuron owner 直接取得对应 accumulator；
这属于 mainloop/epilogue layout 重构，不能作为简单的 init state-elide 安全完成。

原始结果：

```text
results/profiles/snn_s10_6_fc1_init_state_elide_forward_gpu0.json
results/profiles/snn_s10_6_fc1_init_state_elide_reverse_gpu0.json
```

#### 12.5.4 FC2 + next-norm1 endpoint tail

| phase | setup/index | residual | state read/decode | neuron/quantizer | state writeback | PackedA2 pack/output | padding | control/other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 20.89% (3.20%) | **29.11% (4.46%)** | 0.00% | 7.28% (1.12%) | 1.58% (0.24%) | 20.25% (3.10%) | 7.28% (1.12%) | 13.61% (2.09%) |
| steady | 17.75% (3.26%) | 19.84% (3.64%) | 7.31% (1.34%) | 9.66% (1.77%) | 1.83% (0.34%) | **25.59% (4.70%)** | 1.31% (0.24%) | 16.71% (3.07%) |

FC2 tail 内 init 以 residual 为主，steady 以 PackedA2 pack/output 为主；但它们折算到
完整 FC2 kernel 后分别只有 4.46% 和 4.70%。因此 FC2 的 endpoint tail 仍不是首选
优化对象，优先级低于 Projection 和 FC1。

机器可读结果和可复现汇总脚本为：

```text
bgemm_bench/results/profiles/snn_s10_6_linear_breakdown_gpu0.json
bgemm_bench/results/profiles/snn_s10_6_fused_kernel_ablation_production_forward_gpu0.json
bgemm_bench/results/profiles/snn_s10_6_fused_kernel_ablation_production_reverse_gpu0.json
bgemm_bench/scripts/summarize_snn_s10_6_linear_breakdown.py
```

重测时同时修正了单-kernel 消融入口：`base_config()` 现在显式使用
`accepted_only=True`，保证 `BGEMM_S10_FC1_VEC4=0`、
`BGEMM_S10_ENDPOINT_VEC4=0`，不再把两个历史负优化候选混入正式 S10.6 latency。

请你帮我给出设计一种新的 accumulator ownership的具体设计方法，要求在不影响mainloop的latency的前提下去除 shared transpose；给出具体的设计方案和理论上的提升
