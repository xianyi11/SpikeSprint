# SNN S7.5：W4 四 weight-plane 的 activation fragment 复用

## 1. 结论

S7.5 在 S7.4 上修改 W4A2 Tensor Core 主循环：同一个 K256 activation
fragment 只从 shared memory 读入寄存器一次，然后连续供 W4 的四个
weight plane 使用。

正式 S7.5 遵循以下范围约束：

- 对 12 个 Transformer block 中的全部 QKV、projection、FC1 和 FC2 生效；
- 对 T1 到 T8 的全部 timestep 生效；
- 不按 block、linear 或 timestep 选择性调度；
- FC2 和 FC1 steady 即使局部收益不理想，也仍然属于正式 S7.5；
- 选择性关闭 FC2/FC1-steady 的配置只作为消融，不作为 S7.5 正式结果。

最终结果：

- 1000 张 ImageNet 样本上，S7.4 与 S7.5 在 T1--T8 的 logits
  最大绝对误差均为 0，预测一致率均为 100%；
- 单算子中 QKV、projection 和 FC1-init 有小幅正收益，FC1-steady 基本持平，
  FC2 慢约 0.55%；
- 正反 graph 捕获顺序配对后的正式端到端结果中，T1/T2/T8 分别节省
  1.169/2.389/4.547 us；
- 第二组 500 轮纯计时配对中，T1/T2/T8 分别节省
  3.440/2.461/6.502 us。两组结果方向一致，但收益只有约 0.1%--0.8%，
  应理解为小优化而不是新的主要加速来源。

## 2. 优化前的问题

S7.4 已经做到：

- W4 四个 two's-complement weight plane 完全展开；
- A2 使用独立的 positive/negative accumulator；
- shared-memory 双 stage；
- K768/K3072 编译期专化；
- M32 x N64 CTA；
- QKV/projection 的 shared transpose 生命周期复用。

但是在每个 K256 上，旧主循环位于 weight-plane 循环内部：

```text
for weight_plane in [0, 1, 2, 3]:
    A_positive = LDS.128(shared_A_positive)
    A_negative = LDS.128(shared_A_negative)
    W = LDS.64(shared_W[weight_plane])
    BMMA(A_positive, W)
    BMMA(A_negative, W)
```

四个 weight plane 使用完全相同的 A fragment，因此 activation 的寄存器载入
被重复了四次。一个 warp、一个 K256 的逻辑载入数为：

$$
N_{A,\mathrm{S7.4}} = 4\ \text{weight planes} \times
2\ \text{activation signs} = 8\ \mathrm{LDS.128}.
$$

## 3. S7.5 主循环

S7.5 把 A fragment 的载入提升到 weight-plane 循环外：

```text
A_positive = LDS.128(shared_A_positive)
A_negative = LDS.128(shared_A_negative)

for weight_plane in [0, 1, 2, 3]:
    W = LDS.64(shared_W[weight_plane])
    BMMA(A_positive, W)
    BMMA(A_negative, W)
```

因此：

$$
N_{A,\mathrm{S7.5}} = 2\ \mathrm{LDS.128},
$$

$$
\frac{N_{A,\mathrm{S7.4}}-N_{A,\mathrm{S7.5}}}
{N_{A,\mathrm{S7.4}}}=75\%.
$$

需要强调：75% 是 activation-fragment shared-load 指令的下降，不是整个 kernel
访存量下降 75%。以下工作没有减少：

- 四个 W4 weight plane 的 shared-memory 读取；
- positive/negative 两条 BMMA 链；
- BMMA 数量；
- global-to-shared `cp.async`；
- barrier/pipeline；
- scale、bias、transpose 或 ST-BIF epilogue。

## 4. 两类实现路径

### 4.1 普通 QKV、projection 和 FC2

普通 K256 consumer 在
`torch_extension/w5a1_bgemm_kernel.cu:1719` 实现。每个 warp 先将
`A+` 和 `A-` 的 `uint4` fragment 放入寄存器，再遍历四个 weight plane。

正式 dispatch 覆盖：

- QKV/projection 的 K768 transpose 路径：
  `torch_extension/w5a1_bgemm_kernel.cu:4152`；
- K768 非 transpose 路径：
  `torch_extension/w5a1_bgemm_kernel.cu:4227`；
- FC2 的 K3072 路径：
  `torch_extension/w5a1_bgemm_kernel.cu:4250`。

### 4.2 fused FC1 W4A2 + ST-BIF + pack

FC1 使用 K512 consumer。一个 K512 包含两个 K256 half，因此 S7.5 同时缓存：

```text
A_positive[2][MT][4]
A_negative[2][MT][4]
```

随后仍保持 `weight_plane -> K256 half` 的原有遍历顺序，避免改变整数累加顺序。
代码位于 `torch_extension/w5a1_bgemm_kernel.cu:1018`。

FC1 init 和 steady 都默认启用；host dispatch 位于
`torch_extension/w5a1_bgemm_kernel.cu:3892`。

## 5. 版本与开关

正式版本由 `BGEMM_SNN_OPT_VARIANT=S7.5` 选择。下列开关全部默认开启，
正式 benchmark 也显式写为 1：

```text
BGEMM_S7_5_FOUR_PLANE_A_REUSE=1
BGEMM_S7_5_ORDINARY_A_REUSE=1
BGEMM_S7_5_FC2_A_REUSE=1
BGEMM_S7_5_FC1_A_REUSE=1
BGEMM_S7_5_FC1_STEADY_A_REUSE=1
```

其中 master 开关关闭时，所有 S7.5 专化都回退到 S7.4。其余开关只用于消融。
正式配置见 `scripts/benchmark_snn_s7_5.py:20` 和
`scripts/benchmark_snn_s7_5_kernels.py:100`。

S7.5 已加入 FP16 voltage、INT8 tracer、S7.3 classifier tail、S7.4
shared transpose 和 Device-Tail runtime 的全部版本继承集合；S7.4/S8/S9
原有路径不因 S7.5 的默认值而改变。

## 6. SASS 与资源审计

数据来自最终扩展的 `cuobjdump --dump-sass` 和
`cuobjdump --dump-resource-usage`。完整机器可读记录为
`results/profiles/snn_s7_5_resource_sass_audit.json`。

| kernel 专化 | 版本 | LDS.128 | LDS.64 | BMMA | SASS 指令 | 寄存器/线程 | local/stack |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV/projection K768 | S7.4 | 24 | 24 | 48 | 832 | 128 | 0/0 B |
| QKV/projection K768 | S7.5 | 6 | 24 | 48 | 808 | 125 | 0/0 B |
| FC2 K3072 | S7.4 | 96 | 96 | 192 | 2288 | 128 | 0/0 B |
| FC2 K3072 | S7.5 | 24 | 96 | 192 | 2232 | 126 | 0/0 B |
| fused FC1 init | S7.4 | 32 | 32 | 64 | 1376 | 61 | 0/0 B |
| fused FC1 init | S7.5 | 8 | 32 | 64 | 1344 | 68 | 0/0 B |
| fused FC1 steady | S7.4 | 32 | 32 | 64 | 1816 | 64 | 0/0 B |
| fused FC1 steady | S7.5 | 8 | 32 | 64 | 1776 | 70 | 0/0 B |

结论：

- 所有目标 kernel 的 A-side `LDS.128` 均严格下降 75%；
- weight-side `LDS.64` 和 BMMA 数完全不变；
- 没有 register spill，没有 local load/store；
- QKV/projection/FC2 的寄存器数没有恶化；
- FC1 因为同时保持两个 K256 half 的 A+/A-，init 从 61 增到 68，steady
  从 64 增到 70 个寄存器/线程。

## 7. NCU 结构指标

原始 CSV 和汇总位于：

- `results/profiles/snn_s7_5_ncu_*.csv`；
- `results/profiles/snn_s7_5_ncu_summary.json`。

| kernel | shared-load wavefronts S7.4 -> S7.5 | bank conflict | local sectors | register CTA limit |
|---|---:|---:|---:|---:|
| QKV | 283572 -> 148788 | 0 -> 0 | 0 -> 0 | 2 -> 2 |
| projection | 94524 -> 49596 | 0 -> 0 | 0 -> 0 | 2 -> 2 |
| FC2 | 368640 -> 188928 | 0 -> 0 | 0 -> 0 | 2 -> 2 |
| FC1 init | 405984 -> 226272 | 0 -> 0 | 0 -> 0 | 4 -> 3 |
| FC1 steady | 405984 -> 226272 | 0 -> 0 | 0 -> 0 | 4 -> 3 |

总 shared-load wavefront 只下降约 44%--49%，而不是 75%，原因是 weight
fragment load 仍然存在。FC1 的寄存器 occupancy 上限从 4 CTA 降至 3 CTA，
这是 FC1-steady 收益接近 0 的主要代价之一。

NCU 是跨 profiler replay 的结构诊断，表中的 NCU duration 不作为正式延迟；
正式延迟统一使用同 GPU、同进程、交替 replay 的 CUDA Graph 计时。

## 8. 单算子正式结果

协议：RTX 4090 GPU 0，正反配置捕获顺序各一轮，每轮 warmup 30、300 rounds、
每个 graph 100 次 kernel、每个 round 10 次 replay。表中为两个顺序的 median
算术平均。

| linear | S7.4 (us) | S7.5 全量 (us) | 节省 (us) | speedup |
|---|---:|---:|---:|---:|
| QKV | 3.944960 | 3.936256 | +0.008704 | 1.00221x |
| projection | 2.763776 | 2.743808 | +0.019968 | 1.00728x |
| FC2 | 5.642688 | 5.673984 | -0.031296 | 0.99448x |
| fused FC1 init | 6.463936 | 6.382784 | +0.081152 | 1.01271x |
| fused FC1 steady | 7.245824 | 7.244288 | +0.001536 | 1.00021x |

机器可读结果：
`results/profiles/snn_s7_4_s7_5_all_linears_all_steps_abba_gpu0.json`。

### 8.1 为什么 FC2 反而慢

FC2 的 A-side `LDS.128` 从 96 降到 24，但仍有：

$$
N_{\mathrm{BMMA}}=192,
$$

$$
N_{W,\mathrm{LDS.64}}=96.
$$

也就是说，FC2 的主要 Tensor Core 工作、weight fragment load、K256 pipeline
和同步均未减少。被删除的 A-load 可以与 BMMA/weight load 重叠，未必位于关键路径；
同时更长的 A fragment lifetime 改变了指令调度。因此总指令减少并不保证 latency
下降，正式 ABBA 中 FC2 慢 0.55%。

按照用户约束，正式 S7.5 不因这个负收益跳过 FC2。

### 8.2 为什么 FC1 init 有收益而 steady 基本持平

两者都删除 75% 的 A-side LDS，但是 steady 包含更多 voltage/tracer/state/pack
epilogue 工作；同时 S7.5 的寄存器数使 CTA 上限从 4 降到 3。因此：

- init 的 shared-fragment load 占比更高，取得约 1.27% 加速；
- steady 的 load 节省被 epilogue 和 occupancy 代价抵消，最终基本持平。

## 9. 端到端正式结果

### 9.1 协议

- checkpoint：
  `results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt`；
- bias-allocation checkpoint：
  `/home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth`；
- ImageNet validation 子集：N=1000，seed=1701；
- fixed horizon T1--T8，Device-Tail CUDA Graph；
- warmup=20，rounds=300；
- 正向捕获 S7.4 -> S7.5，再反向捕获 S7.5 -> S7.4；
- 最终值为两个捕获顺序 median 的算术平均。

### 9.2 全 linear、全 timestep 的正式 S7.5

| horizon | S7.4 (ms) | S7.5 (ms) | 节省 (us) | speedup |
|---:|---:|---:|---:|---:|
| T1 | 0.472774 | 0.471605 | +1.169 | 1.00248x |
| T2 | 1.023454 | 1.021065 | +2.389 | 1.00234x |
| T3 | 1.594266 | 1.591569 | +2.697 | 1.00169x |
| T4 | 2.164566 | 2.161975 | +2.591 | 1.00120x |
| T5 | 2.736384 | 2.732666 | +3.718 | 1.00136x |
| T6 | 3.306900 | 3.303221 | +3.678 | 1.00111x |
| T7 | 3.877526 | 3.873091 | +4.435 | 1.00115x |
| T8 | 4.447976 | 4.443429 | +4.547 | 1.00102x |

机器可读结果：
`results/snn_s7_4_s7_5_all_linears_all_steps_imagenet1k_timing300_abba.json`。

### 9.3 重复计时验证

第二组只用 1 张样本避免重复精度扫描，但保持相同 graph 和 shape，改为
warmup=30、rounds=500，再做一次正反捕获顺序配对：

| horizon | S7.4 (ms) | S7.5 (ms) | 节省 (us) | speedup |
|---:|---:|---:|---:|---:|
| T1 | 0.448636 | 0.445196 | +3.440 | 1.00773x |
| T2 | 1.019601 | 1.017140 | +2.461 | 1.00242x |
| T8 | 4.442473 | 4.435971 | +6.502 | 1.00147x |

机器可读结果：
`results/snn_s7_4_s7_5_all_linears_all_steps_repeat2_timing500_abba.json`。

两组均为正收益，但数值波动大于单算子加总的理论节省。因此最稳妥的结论是：

- S7.5 没有造成端到端退化；
- T1 有约 1--3 us 的可重复收益；
- T2--T8 的累计收益约 2--7 us，但相对比例仅约 0.1%，不应过度解读。

## 10. 精度与数值一致性

1000 张样本的 Top-1 为：

| timestep | S7.4 | S7.5 | 变化 |
|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 0.0 pp |
| T2 | 75.0% | 75.0% | 0.0 pp |
| T3 | 76.2% | 76.2% | 0.0 pp |
| T4 | 77.9% | 77.9% | 0.0 pp |
| T5 | 77.6% | 77.6% | 0.0 pp |
| T6 | 78.0% | 78.0% | 0.0 pp |
| T7 | 78.6% | 78.6% | 0.0 pp |
| T8 | 78.0% | 78.0% | 0.0 pp |

每个 timestep 均满足：

$$
\max |\mathrm{logits}_{\mathrm{S7.5}}-
\mathrm{logits}_{\mathrm{S7.4}}|=0.
$$

此外，QKV、projection、FC2 和连续四步 fused-FC1 state/output 的 CUDA
bit-exact 单元测试全部通过。

## 11. 选择性消融，不属于正式 S7.5

为了理解 FC2 和 FC1-steady 的代价，另做了如下选择性配置：

```text
QKV/projection reuse = on
FC1 init reuse       = on
FC2 reuse            = off
FC1 steady reuse     = off
```

该配置的 1000 张、300 rounds ABBA 结果为：

| horizon | S7.4 (ms) | 选择性消融 (ms) | 节省 (us) |
|---:|---:|---:|---:|
| T1 | 0.472584 | 0.471125 | +1.460 |
| T2 | 1.024177 | 1.022492 | +1.685 |
| T8 | 4.449329 | 4.446422 | +2.907 |

artifact：`results/snn_s7_4_s7_5_final_v2_imagenet1k_timing300_abba.json`。

它只说明选择性关闭路径可用于消融。由于其收益没有在所有 horizon 稳定优于
正式全量配置，而且用户要求统一处理所有 linear/timestep，因此它不作为 S7.5
默认实现或正式主结果。

## 12. 实现与 benchmark 中遇到的问题

### 12.1 QKV 模板约束

最初 S7.5 在 runtime 关闭 transpose alias、但编译实例仍携带 QKV 3-CTA
模板参数时触发 static assertion。修复方式是 non-alias 分支强制实例化普通
2-CTA 资源合同，alias 分支才传播 QKV 3-CTA 模板参数。

### 12.2 FC2 不是 LDS 指令受限

SASS 确认优化确实生效，但 FC2 latency 仍为负，证明“减少 shared-load 指令”
不等于“减少关键路径”。这不是实现未启用，而是瓶颈仍在 BMMA、weight load、
pipeline/sync 与调度。

### 12.3 FC1 occupancy

缓存两个 K256 half 增加 FC1 A fragment 的活跃寄存器，导致寄存器 CTA 上限
4 -> 3。正式 S7.5 仍对 init/steady 都启用，以满足统一优化范围；报告不隐藏
steady 几乎无收益这一事实。

### 12.4 graph 捕获顺序偏差

正式第一组中：

- 正向捕获的 T8 为 S7.5 慢 23.040 us；
- 反向捕获的 T8 为 S7.5 快 32.134 us；
- ABBA 合并后为 S7.5 快 4.547 us。

因此任何只取一次捕获顺序的结论都不可靠。本报告只把正反顺序配对结果作为
正式结果，并额外做第二组重复验证。

## 13. 验证

相关回归测试：

```text
100 passed, 4 warnings
```

覆盖：

- `tests/test_native_w4.py`；
- `tests/test_native_qkv_stbif.py`；
- `tests/test_deploy_runtime.py`。

其中 S7.5 专门加入了 QKV/projection/FC2 bit-exact 与 fused-FC1 连续四步
state/output 对照。

## 14. 复现命令

### 14.1 单算子正式 ABBA

```bash
CUDA_VISIBLE_DEVICES=0 /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s7_5_kernels.py \
  --device cuda:0 --warmup 30 --rounds 300 \
  --kernels-per-graph 100 --replays-per-round 10 --final-only \
  --output results/profiles/snn_s7_4_s7_5_all_linears_all_steps_ab_gpu0.json

CUDA_VISIBLE_DEVICES=0 /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s7_5_kernels.py \
  --device cuda:0 --warmup 30 --rounds 300 \
  --kernels-per-graph 100 --replays-per-round 10 --final-only \
  --reverse-config-order \
  --output results/profiles/snn_s7_4_s7_5_all_linears_all_steps_ab_reverse_gpu0.json

/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/summarize_snn_s7_5_kernel_abba.py \
  --forward results/profiles/snn_s7_4_s7_5_all_linears_all_steps_ab_gpu0.json \
  --reverse results/profiles/snn_s7_4_s7_5_all_linears_all_steps_ab_reverse_gpu0.json \
  --output results/profiles/snn_s7_4_s7_5_all_linears_all_steps_abba_gpu0.json
```

### 14.2 SASS/resource 审计

```bash
CUDA_VISIBLE_DEVICES=0 /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/summarize_snn_s7_5_binary.py \
  --output results/profiles/snn_s7_5_resource_sass_audit.json
```

### 14.3 端到端

端到端入口为 `scripts/benchmark_snn_s7_5.py`。必须分别运行默认捕获顺序和
`--candidate-first-capture`，再用 `scripts/summarize_snn_s7_5_abba.py`
合并；不要使用单轮结果。

## 15. 下一步优化判断

S7.5 证明 A fragment 重复载入可以被正确删除，但端到端贡献很小。下一步若继续
优化这组 linear，不应再只减少相同层级的 LDS 指令，而应针对：

- FC2：weight-plane/BMMA pipeline 的关键路径与 warp 调度；
- fused FC1：在保持所有 timestep 通用的前提下，降低双 K256 A-cache 的寄存器
  lifetime，争取恢复 4-CTA residency；
- QKV/projection：在不提高寄存器占用的前提下扩大 weight-fragment 与 A-fragment
  的跨 BMMA 复用。

这些方向必须继续保持“全 linear/全 timestep 的正式版本 + 选择性消融只作解释”
的实验纪律。
