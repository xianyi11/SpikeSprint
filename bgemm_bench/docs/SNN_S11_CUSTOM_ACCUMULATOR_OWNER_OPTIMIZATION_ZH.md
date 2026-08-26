# SNN S11 自定义 accumulator owner 优化报告

## 1. 结论

S11 在 S10.7 上接受了两类优化：

1. FC1 steady 与 FC2 init/steady 使用 bit-reversed `half4` owner，并直接从 ST-BIF
   predicate 生成联合 P/N pack；
2. projection 使用同一 owner，同时把 residual/state 读取推迟到第一个 mainloop tile
   之后，使它与剩余 BMMA 重叠，并删除旧 shared transpose/handoff。

最终 production 配置没有启用 FC1 init custom owner，也没有启用 QKV custom owner。两者
都已实现并完成 bit-exact 消融，但没有达到接受门槛。

RTX 4090 上，正反 capture 顺序平均后的端到端结果为：

| T | S10.7 | S11 | 节省 | 延迟降低 |
|---:|---:|---:|---:|---:|
| 1 | 0.394523 ms | **0.389952 ms** | 4.572 us | 1.159% |
| 2 | 0.840382 ms | **0.822741 ms** | 17.641 us | 2.099% |
| 3 | 1.264500 ms | **1.231267 ms** | 33.233 us | 2.628% |
| 4 | 1.706352 ms | **1.657947 ms** | 48.406 us | 2.837% |
| 5 | 2.144597 ms | **2.081574 ms** | 63.023 us | 2.939% |
| 6 | 2.583560 ms | **2.506473 ms** | 77.087 us | 2.984% |
| 7 | 3.018261 ms | **2.928431 ms** | 89.831 us | 2.976% |
| 8 | 3.453804 ms | **3.348075 ms** | 105.729 us | 3.061% |

100 张相同 ImageNet 图片上，T1-T8 的 maximum/mean logit error 均为 0，prediction
agreement 均为 100%。因此 S11 不改变端到端数值结果和精度。

## 2. Production 配置

S11 的四个独立 gate 为：

```text
BGEMM_S11_CUSTOM_OWNER=1
BGEMM_S11_FC1_INIT_OWNER=0
BGEMM_S11_PROJECTION_OWNER=1
BGEMM_S11_QKV_OWNER=0
```

其作用范围为：

| Linear | init | steady | S11 production 行为 |
|---|---|---|---|
| QKV + ST-BIF | S10.7 | S10.7 | QKV 候选关闭 |
| Projection + endpoint | S11 | S11 | custom owner + late-prefetch |
| FC1 + ST-BIF | S10.7 | S11 | init 候选关闭，steady 使用公共 owner |
| FC2 + next norm1 endpoint | S11 | S11 | 公共 owner，保留 S10.7 early state prefetch |

这里没有按 block 或 timestep 做动态调度。所有被接受的 specialization 对同一 linear
类型、所有 block 和适用 timestep 统一生效。

## 3. S10.7 owner 的问题

BMMA 仍输出原生 `M16 x N8` lane fragment。S10.7 在每个 4-lane subgroup 内使用四次
任意源 lane gather，把两个 N8 accumulator 变成每 lane 连续四个 channel：

```text
S10.7 lane       0       1       2        3
half4 channel   0:3     4:7     8:11    12:15
```

这个布局便于连续 `half4` state IO，但每一行需要四条 shuffle。随后 pack 阶段又从四个
INT8 code 重新比较正负，并分别归约 positive 和 negative mask。

对于一个 owner subgroup 处理的两行，源码级 shuffle 数为：

$$
N_{shuffle,S10.7}=2\times4+2\times(2+2)=16
$$

第一项是两行 ownership conversion，第二项是两行 P/N 分离归约。

## 4. S11 bit-reversed owner

### 4.1 固定 owner permutation

S11 不要求 lane 的 owner slot 单调递增，而是采用 2-bit bit reverse：

$$
slot(l)=((l\mathbin{\&}1)\ll1)\;|\;((l\mathbin{\&}2)\gg1)
$$

因此映射变成：

```text
S11 lane         0        1       2        3
owner slot       0        2       1        3
half4 channel   0:3     8:11     4:7     12:15
```

四个 lane 覆盖的仍是同一个连续 N16 区间，只是寄存器 owner 顺序改变。state、residual、
scale、bias 和 PackedA2 地址均使用相同 `owner_slot`，所以不需要恢复为单调 lane 顺序。

### 4.2 两次 XOR shuffle 完成 ownership conversion

S11 对 low-N8 和 high-N8 分别做一次 width-4 `shfl_xor(1)`。偶数 lane 组合 low pair，
奇数 lane 组合 high pair：

```text
BMMA accumulator: 每 lane 持有 low-N8 half2 + high-N8 half2
        |
        +-- low  shfl_xor(1) ----+
        +-- high shfl_xor(1) ----+
                                  |
                                  v
lane 0: c0:c3   lane 1: c8:c11   lane 2: c4:c7   lane 3: c12:c15
```

这样每行 ownership conversion 从 4 次 shuffle 降为 2 次。

### 4.3 直接 predicate pack

ST-BIF 的向量 helper 已经产生四个 byte 的 positive/negative predicate，每个 byte 是
`0xff` 或 `0x00`。S11 不再从 signed code 重新执行八次正负比较，而是取每个 byte 的低位，
用一次 `__dp4a` 压成 4-bit nibble：

$$
nibble=dp4a(predicate\ \&\ 0x01010101,\ 0x08040201,\ 0)
$$

然后把 positive 放到低 16 bit、negative 放到高 16 bit，只做一组两级 width-4
shuffle reduction：

$$
packed=(P\ll4\cdot slot)\;|\;(N\ll(16+4\cdot slot))
$$

因此两行完整 owner + pack 的 shuffle 数变为：

$$
N_{shuffle,S11}=2\times2+2\times2=8
$$

相对 S10.7 减少 50%，并且 P/N 仍写入完全相同的 PackedA2 layout。

FC1 steady 的 NCU SourceCounters/SASS 结果与源码推导一致：静态 `SHFL` 从 16 条降到
8 条，单次完整 grid 的动态 warp-level `SHFL` 从 49152 降到 24576，均恰好减少 50%。

## 5. Projection late-prefetch

S10.7 曾因 projection 的 K 维较短而退回 shared transpose 路径：直接 owner 的 fixed
shuffle 成本和过早 state load 的长 live range 无法被 mainloop 摊薄。

S11 的 projection specialization 做了三件事：

1. 用 bit-reversed owner 直接消费 BMMA accumulator；
2. 在第一个 mainloop tile 完成后，按最终 owner 地址发射 residual 的 64-bit load；
3. steady 路径同时预取 cumulative `half4` 和 tracer `uint32`，到 tail 才消费。

```text
tile 0: G2S -> BMMA
                  +-- issue residual/state 64-bit loads
tile 1: G2S -> BMMA ------------------------------+
tail: accumulator owner -> residual add -> neuron -> pack
                                                    ^
                                      consume prefetched state
```

与 mainloop 前预取相比，值只跨越剩余 tile 存活；与 tail 内现读相比，global load latency
被剩余 BMMA 隐藏。最终直接 owner 不再把 FP16 accumulator 写入 transpose shared buffer，
也不需要为该 handoff 执行 CTA barrier。

## 6. 单 kernel latency

协议为 warmup 20、100 rounds、每个 CUDA Graph 含 100 次操作、每 round replay 5 次，
表中为 baseline-first 与 candidate-first 两种 capture 顺序中位数的平均。

| Kernel | S10.7 | S11 | 节省 | 延迟降低 | 决策 |
|---|---:|---:|---:|---:|---|
| Projection init | 3.295 us | **3.217 us** | 0.078 us | 2.362% | 接受 |
| Projection steady | 3.630 us | **3.264 us** | 0.366 us | 10.076% | 接受 |
| FC1 steady | 6.719 us | **6.568 us** | 0.152 us | 2.260% | 接受 |
| FC2 endpoint init | 6.446 us | **6.355 us** | 0.091 us | 1.418% | 接受 |
| FC2 endpoint steady | 6.638 us | **6.620 us** | 0.017 us | 0.262% | 接受，收益小但双顺序为正且无资源退化 |

QKV 与 FC1 init 在 production 中 dispatch 到相同 S10.7 specialization。它们在统一脚本
里仍作为 control case 测量，但同 cubin 的小幅差异不能归因为 S11；这也是最终报告不把
这两行计入优化收益的原因。

isolated kernel 的节省不能直接乘以 12 后与端到端严格相加。两种协议的 GPU clock、cache
热度、前后 kernel overlap 和 CUDA Graph 排列不同；最终结论以同进程端到端 ABBA 结果为准。

## 7. NCU 证据

### 7.1 资源没有退化

| Kernel | Variant | Registers/thread | Register CTA limit | Shared CTA limit | Achieved occupancy | Local load/store |
|---|---|---:|---:|---:|---:|---:|
| FC1 steady | S10.7 | 60 | 4 | 4 | 43.70% | 0 / 0 |
| FC1 steady | S11 | 60 | 4 | 4 | 43.79% | 0 / 0 |
| Projection init | S10.7 | 128 | 2 | 3 | 16.30% | 旧报告未采该 metric |
| Projection init | S11 | 128 | 2 | 3 | 16.51% | 0 / 0 |
| Projection steady | S10.7 | 128 | 2 | 3 | 16.48% | 旧报告未采该 metric |
| Projection steady | S11 | 127 | 2 | 3 | 16.54% | 0 / 0 |
| FC2 init | S10.7 | 128 | 2 | 3 | 16.52% | 旧报告未采该 metric |
| FC2 init | S11 | 128 | 2 | 3 | 16.56% | 0 / 0 |
| FC2 steady | S10.7 | 128 | 2 | 3 | 16.57% | 旧报告未采该 metric |
| FC2 steady | S11 | 128 | 2 | 3 | 16.55% | 0 / 0 |

S11 没有把任一 accepted kernel 退化为 1-CTA，也没有引入 local spill。FC1 的 IMMA
instruction 数保持 147456，projection 保持 32256，FC2 保持 129024；所以加速不来自
减少矩阵乘法。

### 7.2 Dynamic integer/shared counters

| Kernel | Integer inst S10.7 -> S11 | 变化 | Shared load wavefront | Shared store wavefront |
|---|---:|---:|---:|---:|
| FC1 steady | 50.544M -> 47.819M | **-5.39%** | 387072 -> 387072 | 0 -> 0 |
| Projection steady | 9.302M -> 9.684M | +4.11% | **49596 -> 47232** | **2400 -> 0** |
| FC2 init | 22.256M -> 21.545M | **-3.19%** | 188928 -> 188928 | 0 -> 0 |
| FC2 steady | 23.829M -> 23.307M | **-2.19%** | 188928 -> 188928 | 0 -> 0 |

这张表把两种加速来源区分开了：

- FC1/FC2 的 mainloop 和 shared traffic 不变，收益来自 owner/pack 的 integer/control 减少；
- projection 为支持 late-prefetch 多执行少量地址/control 指令，但删除 shared transpose
  traffic 和同步后净收益显著为正。

## 8. 被拒绝的候选

### 8.1 FC1 init custom owner

该候选逐字段 bit-exact，但正反两次正式测量均约慢 3.33%：

```text
forward: 6.453 us -> 6.668 us
reverse: 6.463 us -> 6.679 us
```

init 没有历史 state load 可隐藏，custom owner 只增加 conversion/pack 成本，无法用删除
state read 摊薄。因此 production 对 FC1 init 清除 owner flags，继续 dispatch S10.7 init
template。

### 8.2 QKV consumer-aware owner

Q、K、V 三种 consumer layout 的候选均已实现：Q 直接 token-major 写入，K 做 4-lane
压缩，V 使用 compact byte scratch 再转成 AV fragment。完整 buffer exactness 通过，但 smoke
结果为：

```text
QKV init:   4.890 us -> 4.833 us，约 +1.18%
QKV steady: 5.090 us -> 5.094 us，约 -0.09%
```

它没有达到计划规定的 3% production 门槛，steady 也没有正收益，因此默认关闭。代码保留
在独立 compile-time gate 后，便于以后继续做 V register-only transpose 实验，不影响 S11
production cubin dispatch。

## 9. 正确性与精度

逐算子 exactness 覆盖：

- FC1：voltage、tracer、positive/negative PackedA2；
- projection/FC2：residual output、cumulative、tracer、positive/negative PackedA2；
- QKV 候选：Q/K/V voltage、trace、`cumulative_qk_s4`、`cumulative_v_s4_t`；
- 尾部 padding 区域。

端到端 100 图结果为：

| T | S10.7 Top-1 | S11 Top-1 | Logit max error | Prediction agreement |
|---:|---:|---:|---:|---:|
| 1 | 76.0% | 76.0% | 0 | 100% |
| 2 | 78.0% | 78.0% | 0 | 100% |
| 3 | 78.0% | 78.0% | 0 | 100% |
| 4 | 81.0% | 81.0% | 0 | 100% |
| 5 | 79.0% | 79.0% | 0 | 100% |
| 6 | 80.0% | 80.0% | 0 | 100% |
| 7 | 80.0% | 80.0% | 0 | 100% |
| 8 | 80.0% | 80.0% | 0 | 100% |

这里是固定的 100 图 correctness cohort，不是 ImageNet 50k 最终精度估计；它的作用是证明
S10.7 与 S11 的端到端输出完全一致。

## 10. 端到端原始结果

### 10.1 Baseline-first capture

| T | S10.7 | S11 | 节省 | 延迟降低 |
|---:|---:|---:|---:|---:|
| 1 | 0.393174 ms | 0.389989 ms | 3.184 us | 0.810% |
| 2 | 0.821326 ms | 0.806844 ms | 14.482 us | 1.763% |
| 3 | 1.262803 ms | 1.233588 ms | 29.214 us | 2.313% |
| 4 | 1.702567 ms | 1.660383 ms | 42.184 us | 2.478% |
| 5 | 2.139166 ms | 2.083277 ms | 55.890 us | 2.613% |
| 6 | 2.578921 ms | 2.510197 ms | 68.725 us | 2.665% |
| 7 | 3.014408 ms | 2.933080 ms | 81.328 us | 2.698% |
| 8 | 3.448509 ms | 3.354302 ms | 94.207 us | 2.732% |

### 10.2 Candidate-first capture

| T | S10.7 | S11 | 节省 | 延迟降低 |
|---:|---:|---:|---:|---:|
| 1 | 0.395873 ms | 0.389914 ms | 5.959 us | 1.505% |
| 2 | 0.859437 ms | 0.838637 ms | 20.800 us | 2.420% |
| 3 | 1.266197 ms | 1.228946 ms | 37.251 us | 2.942% |
| 4 | 1.710138 ms | 1.655511 ms | 54.628 us | 3.194% |
| 5 | 2.150027 ms | 2.079871 ms | 70.156 us | 3.263% |
| 6 | 2.588199 ms | 2.502750 ms | 85.449 us | 3.301% |
| 7 | 3.022114 ms | 2.923781 ms | 98.333 us | 3.254% |
| 8 | 3.459099 ms | 3.341848 ms | 117.252 us | 3.390% |

## 11. 代码位置

核心实现：

```text
torch_extension/w5a1_bgemm_kernel.cu
  s11_owner_slot
  s11_reorder_row_half4
  s11_predicate_nibble
  s11_pack_predicates4
  prefetch_s11_projection_state
```

测试与汇总：

```text
scripts/benchmark_snn_s11_fused_kernels.py
scripts/benchmark_snn_s11.py
scripts/profile_snn_s7_5_3_kernel.py --variant s11
scripts/summarize_snn_s11_results.py
```

## 12. 复现命令

逐 kernel production A/B：

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s11_fused_kernels.py \
  --stage C_projection_owner --warmup 20 --rounds 100 \
  --operations-per-graph 100 --replays-per-round 5
```

端到端 baseline-first：

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python scripts/benchmark_snn_s11.py \
  --samples 100 --warmup 20 --rounds 100 --skip-early-exit \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth
```

增加 `--candidate-first-capture` 得到 reverse 顺序。最后运行：

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/summarize_snn_s11_results.py
```

## 13. 结果文件

```text
results/snn_s10_7_s11_custom_owner_final_forward_gpu0.json
results/snn_s10_7_s11_custom_owner_final_reverse_gpu0.json
results/profiles/snn_s11_production_fused_kernel_forward_gpu0.json
results/profiles/snn_s11_production_fused_kernel_reverse_gpu0.json
results/profiles/snn_s11_custom_accumulator_owner_summary_gpu0.json
results/profiles/snn_s11_*_resources_gpu0.ncu-rep
results/profiles/snn_s11_*_instruction_memory_gpu0.ncu-rep
```

本报告为独立 S11 文档，没有覆盖 S10.7 的计划或结果报告。
