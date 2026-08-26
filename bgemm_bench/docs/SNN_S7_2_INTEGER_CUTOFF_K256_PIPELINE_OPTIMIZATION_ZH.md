# SNN S7.2：精确整数 Attention Cutoff 与 K256 W4A2 Pipeline

## 1. 结论

S7.2 完成了 S7.1 报告中优先级最高的两项优化：

1. 将 attention bias 路径中的 FP32 scale、除法和 bias 加法替换为预计算
   的整数 cutoff；
2. 将普通 QKV、projection、FC2 的 W4A2 K512 双缓冲改为按形状选择的
   K256 双缓冲。

最终结果不是近似加速：

- S7.2 与 S7 的 T1--T8 logits 最大误差和平均误差均为 `0`；
- 完整 ImageNet 50K 的每个 timestep Top-1、Top-5 和正确图片数均与 S7
  完全一致；
- 相对 S7，Device-Tail T1 从 `0.478476 ms` 降到 `0.457330 ms`，
  减少 `21.147 us`，即 `4.42%`；
- 相对 S7.1，同协议 T1 从 `0.487966 ms` 降到 `0.477390 ms`，
  减少 `10.576 us`，即 `2.17%`。

S7.1 使用 FP16 attention bias arithmetic，会改变阈值附近的少量 spike。
S7.2 的正确性参照是原始 S7 FP32 决策；因此 S7.2 恢复了 S7 的精度曲线，
不要求复制 S7.1 的近似结果。

## 2. 实验协议

### 2.1 硬件与模型

- GPU：NVIDIA GeForce RTX 4090；
- batch size：1；
- 输入：ImageNet `3 x 224 x 224`；
- 网络：ViT-B/16 SNN；
- checkpoint：refined bias-allocation checkpoint；
- S7、S7.1 和 S7.2 使用相同权重、输入样本和 Device-Tail 图合同。

checkpoint 路径：

```text
/home/kang_you/AsyncT/outputs/accuracy_first/
biasallocation_noschedule_t1_refine_i4000_blr2e-5/
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/
checkpoint-best.pth
```

SHA256：

```text
48f2882e4f347e7b622322175a1434eedd1cc626ae8d588a0aa27ff46477e8d8
```

### 2.2 延迟协议

- CUDA Device-Tail graph；
- 每个固定 horizon 预热 30 次；
- 每个点测量 300 次；
- 报告 CUDA Event wall-time 中位数；
- S7 与 S7.2 在同一进程交替测量；
- CUDA Graph capture 后 runtime counter、state tensor identity 和 cache
  均保持不变。

T1 kernel breakdown 使用单张固定图片、20 次 replay、300 轮计时。它和
Device-Tail wall-time 是两种协议，不应直接混用绝对值。

## 3. 优化 1：S7 精确整数 Attention Cutoff

### 3.1 S7 原来的热点

S7 对每个 attention score 执行以下有序 FP32 运算：

$$
y=
\operatorname{FP32}
\left(
  \operatorname{FP32}
  \left(
    \frac{
      \operatorname{FP32}(n\cdot s)
    }{d}
  \right)
  +b
\right)
$$

其中：

- `s` 是 QK 得到的 INT32 score；
- `n/d` 是 attention score scale；
- `b` 是该 timestep 和 token 的 allocated-current bias；
- `q` 是当前 INT8 attention tracer。

随后使用：

$$
\text{positive spike}
\iff
y\ge q+0.5
$$

以及：

$$
\text{negative spike}
\iff
y<q-0.5
$$

S7.1 把这段运算改成 FP16 FMA，速度更快，但 FP16 舍入会改变阈值附近的
决策。

### 3.2 单调性允许把浮点计算移出 replay

在固定 token bias 和 tracer 状态下，`y` 对整数 score `s` 单调递增。
因此可在 warmup 阶段按照 S7 的真实、逐步舍入的 FP32 表达式二分搜索：

$$
C^+_{c,q}
=
\min
\left\{
s\in\mathbb{Z}
\mid
\operatorname{S7FP32}(s,c)\ge q+0.5
\right\}
$$

以及：

$$
C^-_{c,q}
=
\min
\left\{
s\in\mathbb{Z}
\mid
\operatorname{S7FP32}(s,c)\ge q-0.5
\right\}
$$

replay 中的判断变成：

$$
\text{positive spike}
\iff
s\ge C^+_{c,q}
$$

$$
\text{negative spike}
\iff
s<C^-_{c,q}
$$

因此热路径不再执行 scale、除法、bias 加法或 float threshold 比较。

### 3.3 Cutoff 的存储

当前 attention tracer 范围为 `0..2`，每个 token 需要三组 cutoff。
每一组把两个有符号 INT16 cutoff 打包进一个 INT32：

```text
bits  0..15 : positive cutoff
bits 16..31 : negative cutoff
```

一个 `197 x 3` 表只占：

$$
197\times 3\times 4=2364\ \text{bytes}
$$

表在 warmup/capture 前由 checkpoint 对应的 FP16 bias、scale numerator
和 denominator 构建并缓存。CUDA Graph replay 不包含 CPU 二分搜索、
host-to-device copy 或额外 kernel launch。

实现还包含以下安全条件：

- 只允许 `attention_max=2`；
- cutoff 必须能表示为 INT16，否则拒绝启用 S7.2；
- cache 在 graph capture 后封闭，replay 期间不允许隐式创建新表；
- 可用 `BGEMM_S7_2_K256_PIPELINE=0` 单独关闭优化 2，方便定位问题。

### 3.4 AA kernel 收益

T1 中 12 个 block 的 AA 合计：

| 版本 | AA 时间 | 相对 S7.1 |
|---|---:|---:|
| S7.1 FP16 FMA | `79.764 us` | - |
| S7.2 INT32 cutoff | `74.008 us` | `-5.756 us` / `-7.22%` |

整数 cutoff 增加了一个很小的只读表 load，但仍明显快于逐元素 FP16
FMA；同时它恢复了 S7 的精确决策。

## 4. 优化 2：普通 W4A2 的 K256 双缓冲

### 4.1 S7.1 的 K512 stage

普通 QKV、projection 和 FC2 原来每个 stage 暂存：

- P、N 两个 activation plane 的 K512 tile；
- W4 的四个 weight plane 的 K512 tile。

两个 stage 的显式 shared memory 约为：

| 算子 | S7.1 shared memory / CTA |
|---|---:|
| QKV / FC2 | `40 KiB` |
| projection | `44 KiB` |

projection 额外的 `4 KiB` 用于 FP16 transpose。

### 4.2 S7.2 的 K256 stage

S7.2 仍保留双缓冲，但每个 stage 只暂存一个 K256 half tile：

- P 和 N 各一半 activation fragment；
- 四个 W4 plane 各一半 weight fragment；
- global packed layout 不变，仅在 global-to-shared copy 时重映射
  fragment offset。

新的 shared memory 为：

| 算子 | S7.2 shared memory / CTA | 降低 |
|---|---:|---:|
| QKV / FC2 | `20 KiB` | `50.0%` |
| projection | `24 KiB` | `45.5%` |

固定形状直接编译期展开为：

$$
K=768\Rightarrow 3\ \text{个 K256 stage}
$$

$$
K=3072\Rightarrow 12\ \text{个 K256 stage}
$$

P/N 双 accumulator 和 W4 plane 展开仍然保留，所以数学计算和输出 bit
完全不变。

### 4.3 为什么没有对所有形状强制 3 CTA/SM

开发中测试了“所有普通 linear 都要求 3 CTA/SM”的版本：

| 算子 | S6 fixed-K | 强制 3 CTA 的 K256 | 变化 |
|---|---:|---:|---:|
| QKV | `4.100 us` | `4.051 us` | `-1.20%` |
| projection | `2.974 us` | `2.859 us` | `-3.86%` |
| FC2 | `5.954 us` | `6.098 us` | `+2.43%` |

FC2 的 K3072 循环较长。为了满足 3 CTA residency，`launch_bounds` 会压低
单线程可用寄存器，增加调度和长 live-range 压力；shared memory 更小并不
自动等于更快。因此这个统一策略被回退。

最终采用 shape-specific 策略：

- QKV：K768、无 transpose，允许 3 CTA/SM；
- projection：K768、有 transpose，保留 2 CTA/SM 和较宽松寄存器预算；
- FC2：K3072，保留 2 CTA/SM 和完整编译期展开；
- fused FC1 不使用这条普通 linear pipeline，保持 S6/S7 路径不变。

最终 cubin resource usage 也验证了这个选择：

| 模板 | register / thread | local memory | 目标 CTA/SM |
|---|---:|---:|---:|
| QKV K768、K256 pipeline | `80` | `0` | `3` |
| projection K768、K256 pipeline | `128` | `0` | `2` |
| FC2 K3072、K256 pipeline | `128` | `0` | `2` |

这里的 shared memory 是 launch 时指定的 dynamic shared，因此
`cuobjdump` 静态 `SHARED` 字段为 `0`；实际值仍分别是前表中的
`20 KiB` 和 `24 KiB`。

### 4.4 最终单算子结果

单算子使用 CUDA Graph 批量回放相同 kernel，报告 80 轮中位数：

| 算子 | 形状 M x K x N | S7.1/S6 fixed-K | S7.2 K256 | 降低 |
|---|---|---:|---:|---:|
| QKV | `197 x 768 x 2304` | `4.106 us` | `4.062 us` | `1.07%` |
| projection | `197 x 768 x 768` | `2.981 us` | `2.797 us` | `6.18%` |
| FC2 | `197 x 3072 x 768` | `5.954 us` | `5.646 us` | `5.16%` |

三种输出均逐元素精确相同，最大绝对误差为 `0`。

## 5. T1 Kernel Breakdown

同一张图片、同一 profile 协议下：

| 类别 | S7.1 | S7.2 | 变化 |
|---|---:|---:|---:|
| fused FC1 W4A2 + ST-BIF + pack | `87.744 us` | `88.038 us` | `+0.294 us` |
| AA fused | `79.764 us` | `74.008 us` | `-5.756 us` |
| FC2 W4A2 | `76.913 us` | `75.900 us` | `-1.013 us` |
| DyHT endpoint / ST-BIF / pack | `58.733 us` | `58.955 us` | `+0.222 us` |
| QKV W4A2 | `57.888 us` | `56.762 us` | `-1.126 us` |
| projection W4A2 | `39.681 us` | `36.797 us` | `-2.884 us` |
| QKV state | `27.008 us` | `27.040 us` | `+0.032 us` |
| 其他 | `36.877 us` | `36.889 us` | `+0.012 us` |
| **device time 合计** | **`464.608 us`** | **`454.388 us`** | **`-10.220 us` / `-2.20%`** |

两项优化的直接来源为：

$$
\Delta T_{\mathrm{AA}}=-5.756\ \mu s
$$

$$
\Delta T_{\mathrm{ordinary\ linear}}
=
-1.013-1.126-2.884
=-5.023\ \mu s
$$

二者合计 `-10.779 us`；其余 kernel 的小幅测量波动抵消约 `0.559 us`，
最终 device sum 减少 `10.220 us`。

profile graph 的中位数从 `0.470912 ms` 降到 `0.460800 ms`，减少
`10.112 us`，与 kernel sum 一致。

## 6. 端到端延迟

### 6.1 S7 精确基线对比

这是判断“既加速又不改变语义”的主结果：

| Horizon | S7 | S7.2 | 节省 | 降低 |
|---:|---:|---:|---:|---:|
| T1 | `0.478476 ms` | `0.457330 ms` | `21.147 us` | `4.42%` |
| T2 | `1.081837 ms` | `1.045250 ms` | `36.587 us` | `3.38%` |
| T3 | `1.680554 ms` | `1.632451 ms` | `48.102 us` | `2.86%` |
| T4 | `2.277849 ms` | `2.219311 ms` | `58.538 us` | `2.57%` |
| T5 | `2.875841 ms` | `2.807603 ms` | `68.238 us` | `2.37%` |
| T6 | `3.474178 ms` | `3.394288 ms` | `79.890 us` | `2.30%` |
| T7 | `4.072656 ms` | `3.983380 ms` | `89.275 us` | `2.19%` |
| T8 | `4.671198 ms` | `4.570711 ms` | `100.487 us` | `2.15%` |

S7.2 的收益随 timestep 累积。T1 的百分比更高，是因为首次图路径中的
固定成本与后续 timestep 不完全相同。

### 6.2 S7.1 速度基线对比

S7.1 已使用更快但近似的 FP16 attention arithmetic。即便 S7.2 恢复
S7 精确语义，仍比 S7.1 更快：

| Horizon | S7.1 | S7.2 | 节省 |
|---:|---:|---:|---:|
| T1 | `0.487966 ms` | `0.477390 ms` | `10.576 us` |
| T2 | `1.057810 ms` | `1.045637 ms` | `12.173 us` |
| T3 | `1.646362 ms` | `1.632607 ms` | `13.755 us` |
| T4 | `2.233508 ms` | `2.219030 ms` | `14.478 us` |
| T5 | `2.820558 ms` | `2.805726 ms` | `14.832 us` |
| T6 | `3.410508 ms` | `3.394919 ms` | `15.589 us` |
| T7 | `3.997903 ms` | `3.984612 ms` | `13.291 us` |
| T8 | `4.587337 ms` | `4.570777 ms` | `16.560 us` |

两个表来自不同的同进程 A/B run。GPU 频率状态会使跨进程绝对值变化，
因此应比较每个表内部的 baseline/candidate，不应把两个表中的 S7.2
绝对值相减。

## 7. 精度与数值验证

### 7.1 1000 张逐 logits 验证

对 T1--T8：

```text
maximum_absolute_logit_error = 0
mean_absolute_logit_error    = 0
prediction_agreement         = 100%
```

1000 张 Top-1 曲线也逐点相同：

| Timestep | S7 | S7.2 |
|---:|---:|---:|
| T1 | `70.5%` | `70.5%` |
| T2 | `75.0%` | `75.0%` |
| T3 | `76.2%` | `76.2%` |
| T4 | `77.9%` | `77.9%` |
| T5 | `77.6%` | `77.6%` |
| T6 | `78.0%` | `78.0%` |
| T7 | `78.6%` | `78.6%` |
| T8 | `78.0%` | `78.0%` |

### 7.2 完整 ImageNet 50K

8 张 GPU 分片覆盖完整 50,000 张验证集，索引无重复、无遗漏：

| Timestep | S7 Top-1 | S7.2 Top-1 | S7 Top-5 | S7.2 Top-5 |
|---:|---:|---:|---:|---:|
| T1 | `68.902%` | `68.902%` | `88.690%` | `88.690%` |
| T2 | `73.364%` | `73.364%` | `91.350%` | `91.350%` |
| T3 | `75.846%` | `75.846%` | `92.698%` | `92.698%` |
| T4 | `76.996%` | `76.996%` | `93.238%` | `93.238%` |
| T5 | `77.258%` | `77.258%` | `93.418%` | `93.418%` |
| T6 | `77.304%` | `77.304%` | `93.440%` | `93.440%` |
| T7 | `77.322%` | `77.322%` | `93.422%` | `93.422%` |
| T8 | `77.216%` | `77.216%` | `93.418%` | `93.418%` |

每个 timestep 的 Top-1/Top-5 正确图片数也完全相同，不只是百分比舍入后
相同。

## 8. 代码位置

- cutoff 构建与 Python 校验：
  `bgemm_bench/torch_extension/imma_aa.py`
- cutoff CUDA 热路径：
  `bgemm_bench/torch_extension/imma_aa_kernel.cu`
- K256 W4A2 stage、BMMA consume 与 shape dispatch：
  `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu`
- S7.2 cache 和 runtime 接入：
  `bgemm_bench/deploy_runtime.py`
- S7.1/S7.2 benchmark：
  `bgemm_bench/scripts/benchmark_snn_s7_2.py`
- S7/S7.2 exact benchmark：
  `bgemm_bench/scripts/benchmark_snn_s7_2_exact.py`
- 50K accuracy：
  `bgemm_bench/scripts/evaluate_s7_imagenet.py`

## 9. 测试

以下 61 项相关测试全部通过：

```text
bgemm_bench/tests/test_imma_aa.py
bgemm_bench/tests/test_aa_output_pack_deploy_integration.py
bgemm_bench/tests/test_deploy_model_hooks.py
bgemm_bench/tests/test_native_w4.py
```

测试覆盖：

- 连续 4 timestep 的 S7/S7.2 attention state、AV accumulator、
  after-attention state 和 P/N bit-exact；
- 普通 W4A2 K256 pipeline 与原 fixed-K 输出逐元素相同；
- CUDA Graph cache sealing、state identity 和 runtime counter；
- S7.2 variant 的 runtime dispatch 与 output-pack integration。

## 10. 复现命令

### 10.1 S7 与 S7.2 exact A/B

```bash
PATH=/usr/local/cuda/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 \
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s7_2_exact.py \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --samples 1000 \
  --warmup 30 \
  --rounds 300 \
  --skip-early-exit
```

### 10.2 S7.1 与 S7.2 速度 A/B

```bash
PATH=/usr/local/cuda/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 \
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s7_2.py \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --samples 1000 \
  --warmup 30 \
  --rounds 300 \
  --skip-early-exit
```

## 11. 结果文件

- S7/S7.2 exact latency：
  `bgemm_bench/results/snn_s7_s7_2_exact_final_refined_biasalloc_gpu0_20260807.json`
- S7.1/S7.2 latency：
  `bgemm_bench/results/snn_s7_1_s7_2_final_refined_biasalloc_gpu0_20260807.json`
- 最终 T1 profile：
  `bgemm_bench/results/profiles/s7_2_final_refined_biasalloc_t1_gpu0_20260807.json`
- S7.1 对照 T1 profile：
  `bgemm_bench/results/profiles/s7_1_reprofile_refined_biasalloc_t1_gpu0_20260807.json`
- 单算子 K256 A/B：
  `bgemm_bench/results/profiles/snn_s7_2_k256_linear_ab_final_gpu0_20260807.json`
- S7.2 ImageNet 50K：
  `bgemm_bench/results/s7_2_refined_imagenet50k_8gpu/summary.json`
- S7 ImageNet 50K：
  `bgemm_bench/results/s7_refined_current_imagenet50k_8gpu/summary.json`

## 12. S7.2 之后的优化优先级

S7.2 的 T1 device breakdown 中，下一批大项为：

1. fused FC1：`88.038 us`；
2. FC2：`75.900 us`；
3. AA：`74.008 us`；
4. DyHT endpoint / ST-BIF / pack：`58.955 us`；
5. QKV：`56.762 us`；
6. projection：`36.797 us`。

下一步不应继续统一提高 occupancy。更合适的候选是：

- 对 fused FC1 做受控的 partial state prefetch，严格监控 register
  live-range；
- 对 AA after-attention epilogue 做精确定点 cutoff，而不是直接换成会改变
  spike 的 FP16 threshold；
- 对 FC2 的 K3072 pipeline 测试 weight-only 异步预取或更细的 stage
  overlap，但保持 2 CTA/SM；
- 对 DyHT endpoint 的相邻 channel state 使用 half2 IO，并分别 A/B
  row-block 4/8/16。

这些候选必须继续同时满足：S7 logits bit-exact、完整 50K 精度相同和
Device-Tail 同协议加速。
