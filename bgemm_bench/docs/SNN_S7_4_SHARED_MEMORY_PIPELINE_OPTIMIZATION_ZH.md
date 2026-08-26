# SNN S7.4：shared-memory 复用、QKV transpose 与 FC2 pipeline 优化记录

> 从 QKV 的矩阵分块、K256 双缓冲和 BMMA 到 accumulator/shared/global
> 写回的逐步流程图，见
> [SNN_S7_4_QKV_SHARED_TRANSPOSE_DATAFLOW_ZH.md](SNN_S7_4_QKV_SHARED_TRANSPOSE_DATAFLOW_ZH.md)。

## 1. 最终结论

本轮把 S7.4 已用于 projection 和 fused FC1 的 shared-memory transpose 思路应用到了普通 QKV linear。QKV 的真实矩阵乘形状是：

$$
[197,768]\times[768,2304]\rightarrow[197,2304].
$$

这里没有把 QKV linear 与后续 ST-BIF 融合；修改的是 QKV linear 内部的 FP16 输出 epilogue。最终默认采用 `2cta` 路径：

1. W4A2、双 P/N accumulator、K256 双缓冲和 K=768 编译期专化保持不变；
2. BMMA accumulator 先协作写入 stride-72 的 FP16 shared transpose；
3. transpose buffer 与 20 KiB mainloop stage 复用同一段 shared memory；
4. 再由 CTA 连续、合并地写回 `[197,2304]` FP16 输出；
5. 2-CTA 版本保留 K=768 完全展开；3-CTA 低寄存器实验版本保留为可控开关，但不默认启用。

QKV 单算子在正反 capture order 平衡后从约 `4.043 ms` 每 1,000 次调用降至 `3.957 ms`，即每次从 `4.043 us` 降至 `3.957 us`，提升约 `1.0219x`。输出与 S7.3 direct 路径逐 bit 相同。

最终 S7.4 相对 S7.3 的 ImageNet-1k 子集、300 rounds、正反 capture-order 平衡结果如下。该表包含 S7.4 原有的 projection/fused-FC1 优化和本轮 QKV 优化，不能把全部端到端差值只归因于 QKV。

| horizon | S7.3 latency | S7.4 latency | 节省 | speedup |
|---:|---:|---:|---:|---:|
| T1 | 0.467692 ms | 0.463651 ms | 4.041 us | 1.00872x |
| T2 | 1.033303 ms | 1.023773 ms | 9.530 us | 1.00931x |
| T3 | 1.608510 ms | 1.593973 ms | 14.537 us | 1.00912x |
| T4 | 2.184153 ms | 2.163867 ms | 20.286 us | 1.00937x |
| T5 | 2.759045 ms | 2.734640 ms | 24.405 us | 1.00892x |
| T6 | 3.334224 ms | 3.304917 ms | 29.307 us | 1.00887x |
| T7 | 3.909619 ms | 3.874406 ms | 35.213 us | 1.00909x |
| T8 | 4.485377 ms | 4.444758 ms | 40.619 us | 1.00914x |

所有 T1--T8 logits 的最大绝对误差均为 `0`，Top-1 完全一致。

## 2. 为什么 QKV 也适合使用 transpose epilogue

### 2.1 原 direct-store 路径

QKV 已经是一个完整的 `N=2304` linear，而不是三个独立的 `N=768` GEMM。一个 M32xN64 CTA 中，不同线程持有 BMMA accumulator 的 fragment。direct-store 让 fragment owner 直接向 global output 写回，逻辑输出字节数没有增加，但线程到地址的映射不能充分合并 global store transaction。

NCU 测得 direct 路径为：

$$
56,736\ \text{global-store sectors}.
$$

### 2.2 cooperative transpose 路径

新路径先把 accumulator 写入逻辑 `M32xN64`、物理 `M32x72` 的 FP16 shared buffer，再让线程按连续地址协作写回。global-store sectors 降为：

$$
28,368\ \text{sectors},
$$

恰好减少 50%。输出仍为 `[197,2304]` FP16，变化的是物理写回事务，而不是模型张量大小或数值协议。

## 3. shared-memory 为什么没有增加

QKV 的 W4A2 K256 双缓冲 mainloop 每 CTA 使用：

$$
S_{stage}=20\ \text{KiB}.
$$

stride-72 transpose 需要：

$$
S_{transpose}=32\times72\times2=4608\ \text{byte}=4.5\ \text{KiB}.
$$

mainloop 最后一个 K tile 完成 `pipeline_wait_prior(0)` 和 CTA 同步后，activation/weight stage 已经不再存活。因此 transpose 可覆盖 stage 起始地址：

$$
S_{CTA}=\max(20,4.5)=20\ \text{KiB}.
$$

这与 projection 和 fused FC1 的 S7.4 生命周期复用相同。最后一次 mainloop consume 后的 `__syncthreads()` 必须保留，否则提前进入 epilogue 的 warp 可能覆盖其他 warp 尚未读完的 stage。

stride 使用 72 而不是 64，是为了移动相邻行的 shared-bank 起点：

$$
\frac{72\times2}{4}\bmod32=4.
$$

每一行相对上一行偏移 4 个 bank，避免 stride-64 时每行重新落回相同 bank 集合。

## 4. 2-CTA 与 3-CTA 候选

本轮没有直接假定“更多 resident CTA 一定更快”，而是实现了两个独立 specialization。

| 路径 | registers/thread | dynamic shared/CTA | register block limit | K=768 展开 |
|---|---:|---:|---:|---|
| direct | 80 | 20 KiB | 3 | 完全展开 |
| transpose 2CTA | 128 | 20 KiB | 2 | 完全展开 |
| transpose 3CTA | 80 | 20 KiB | 3 | `unroll 1` |

QKV grid 为：

$$
\frac{2304}{64}\times\left\lceil\frac{197}{32}\right\rceil
=36\times7=252\ \text{CTA}.
$$

RTX 4090 有 128 个 SM，因此整个 grid 平均只有：

$$
\frac{252}{128}=1.97\ \text{CTA/SM}.
$$

也就是说，把资源上限从 2 CTA/SM 提高到 3 CTA/SM 并不能在这个单 kernel grid 中填充第三个槽位。3-CTA 版本却必须压缩 live range、放弃 K=768 完全展开，因此最终比 2-CTA 慢。正式路径选择 2-CTA，而不是追求没有实际利用的理论 occupancy。

## 5. 单算子 A/B

协议为同进程 CUDA Graph、100 kernels/graph、10 replays/round、120 rounds，并分别执行正向和反向配置 capture order。

| 路径 | 正向 median | 反向 median | 两顺序平均 | 相对 direct |
|---|---:|---:|---:|---:|
| S7.3 direct | 4.0437 us | 4.0428 us | 4.0432 us | 1.0000x |
| S7.4 alias-only/direct | 4.0202 us | 4.0643 us | 4.0422 us | 1.0002x |
| QKV transpose 2CTA | 3.9493 us | 3.9639 us | 3.9566 us | 1.0219x |
| QKV transpose 3CTA | 4.0489 us | 4.0668 us | 4.0578 us | 0.9964x |

`alias-only/direct` 是噪声控制组：只打开 S7.4 版本和 alias 总开关，但 QKV 仍 direct store。它与 S7.3 的平衡结果几乎相同，说明收益确实来自 QKV transpose specialization，而不是版本标签。

## 6. NCU breakdown

### 6.1 内存事务和执行时间

| 指标 | direct | transpose 2CTA | transpose 3CTA |
|---|---:|---:|---:|
| kernel duration | 5.632 us | 5.536 us | 5.632 us |
| global-store requests | 7,200 | 7,092 | 7,092 |
| global-store sectors | 56,736 | 28,368 | 28,368 |
| shared-load wavefronts | 276,480 | 283,572 | 284,997 |
| shared-store wavefronts | 0 | 7,434 | 7,200 |
| shared-load bank conflicts | 0 | 0 | 0 |
| shared-store bank conflicts | 0 | 234 | 0 |
| local-load sectors | 0 | 0 | 0 |
| local-store sectors | 0 | 0 | 0 |

2-CTA 多出的 shared load/store 是主动增加的 cooperative transpose 成本；它换来了 28,368 个 global-store sector 的减少。234 个 shared-store conflict 很小，不改变结论。三条路径 local sectors 都为 0，说明没有寄存器 spill 到 local memory。

### 6.2 stall 与 active warps

| 指标 | direct | transpose 2CTA | transpose 3CTA |
|---|---:|---:|---:|
| achieved active warps | 29.18% | 30.02% | 29.97% |
| barrier stall | 21.25% | 24.34% | 22.25% |
| long scoreboard | 13.66% | 11.44% | 9.06% |
| short scoreboard | 3.57% | 3.60% | 3.43% |

2-CTA 的收益并非来自明显的 achieved-occupancy 提升，而是更合并的输出写回。transpose 会增加一次 CTA 协作和 barrier，因此 barrier stall 上升；只要省下的 global transaction 更大，总时间仍为正收益。

## 7. T1 网络级 breakdown

独立 T1 CUDA Graph profiler 的结果如下。该 profiler 会引入 tracing 开销，所以只用于算子归因，不替代无 profiler 的 CUDA-event benchmark。

| 指标 | QKV direct | QKV transpose 2CTA | 变化 |
|---|---:|---:|---:|
| T1 CUDA-event median | 0.456512 ms | 0.451584 ms | -4.928 us |
| profiler device sum | 451.180 us | 423.863 us | -27.317 us |
| QKV linear + projection linear | 93.020 us | 85.337 us | -7.683 us |
| QKV ST-BIF state kernel | 27.043 us | 25.412 us | -1.631 us |

候选 QKV 与 projection 使用相同的 transpose template specialization，所以 profiler 将二者合并为一行：720 calls/30 replays，即每次 T1 有 24 次调用；direct 路径则把 12 次 QKV 和 12 次 projection 分成两行。QKV ST-BIF kernel 的源代码没有修改，它的 1.631 us 变化应视为 profiling/频率噪声，不能算作本轮优化来源。

## 8. 正确性与精度

验证覆盖：

- `[197,768] x [768,2304]` QKV 的 direct、2-CTA 和 3-CTA 输出均 `torch.equal`；
- projection、FC2 和 fused FC1 原有 S7.4 bit-exact 回归继续保留；
- 1,000 张 ImageNet 图片上，S7.3/S7.4 的 T1--T8 logits 最大绝对误差为 0；
- T1--T8 Top-1 都为 `70.5%、75.0%、76.2%、77.9%、77.6%、78.0%、78.6%、78.0%`；
- 本轮没有改变 activation/weight bit-width、bias allocation、DyHT/ST-BIF 语义或网络状态。

## 9. 原 S7.4 优化仍然保留

除新增 QKV transpose 外，S7.4 继续保留：

1. projection 与 fused FC1 的 mainloop shared stage/transpose 生命周期复用；
2. projection 与 fused FC1 的 stride-72 FP16 transpose，消除主要 bank conflict；
3. FC2 weight-only 三级流水的实验实现。

FC2 三级流水依然默认关闭。它把 shared 从 20 KiB 增到 28 KiB，commit group 从 12 增到 23，但没有降低 long-scoreboard，单算子反而慢约 5.29%。复现该负优化可显式设置：

```bash
BGEMM_S7_4_FC2_WEIGHT_3_STAGE=1
```

## 10. 开关与默认行为

正式 S7.4 默认等价于：

```bash
BGEMM_SNN_OPT_VARIANT=S7.4
BGEMM_S7_4_TRANSPOSE_ALIAS=1
BGEMM_S7_4_QKV_TRANSPOSE_MODE=2cta
BGEMM_S7_4_FC2_WEIGHT_3_STAGE=0
```

QKV 可控 A/B：

```bash
BGEMM_S7_4_QKV_TRANSPOSE_MODE=direct
BGEMM_S7_4_QKV_TRANSPOSE_MODE=2cta
BGEMM_S7_4_QKV_TRANSPOSE_MODE=3cta
```

dispatch 被严格限制为 W4、`M=197`、`K=768`、`N=2304`。其他普通 linear shape 不受该实验开关影响。

## 11. 代码与实验产物

主要实现：

- `torch_extension/w5a1_bgemm_kernel.cu`：QKV direct/2-CTA/3-CTA specialization、shared alias 和 dispatch；
- `tests/test_native_w4.py`：三条 QKV 路径的 bit-exact 回归；
- `scripts/benchmark_snn_s7_4_kernels.py`：正反配置顺序单算子 A/B；
- `scripts/profile_snn_s7_4_kernel.py`：QKV NCU 入口；
- `scripts/benchmark_snn_s5.py`：端到端 artifact 中记录正式 QKV 合约。

核心结果：

- `results/profiles/snn_s7_4_qkv_transpose_ab_gpu0.json`；
- `results/profiles/snn_s7_4_qkv_transpose_ab_reverse_gpu0.json`；
- `results/profiles/snn_s7_4_qkv_direct_ncu.csv`；
- `results/profiles/snn_s7_4_qkv_transpose_2cta_ncu.csv`；
- `results/profiles/snn_s7_4_qkv_transpose_3cta_ncu.csv`；
- `results/profiles/snn_s7_4_qkv_direct_t1_breakdown.json`；
- `results/profiles/snn_s7_4_qkv_transpose_2cta_t1_breakdown.json`；
- `results/snn_s7_3_s7_4_qkv_transpose_imagenet1k_abba.json`。

## 12. 复现命令

单算子正向配置顺序：

```bash
cd /home/kang_you/binary_neuron/bgemm_bench
CUDA_VISIBLE_DEVICES=0 /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s7_4_kernels.py \
  --device cuda:0 --warmup 20 --rounds 120 \
  --kernels-per-graph 100 --replays-per-round 10 \
  --output results/profiles/snn_s7_4_qkv_transpose_ab_gpu0.json
```

反向配置顺序增加 `--reverse-config-order`。NCU 分别使用：

```bash
CUDA_VISIBLE_DEVICES=0 ncu --profile-from-start off \
  --target-processes all --cache-control none --csv --page raw \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/profile_snn_s7_4_kernel.py \
  --case qkv --variant S7.4 --transpose-alias 1 \
  --qkv-transpose-mode 2cta
```

端到端仍需分别运行 baseline-first 和 candidate-first 两种 capture order，再用 `scripts/summarize_snn_s7_4_abba.py` 汇总。对于微秒级差异，单一 capture order 的显存地址/cache-set 偏差可能大于优化本身，因此不能只报告一种顺序。
