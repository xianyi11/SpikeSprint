# SNN S8.1：INT4 `m16n8k64` 与 M16×K64 bitmap 跳过

> 文件名中的 `K256` 是旧版 S8.1 留下的历史名称。本报告记录的是最终的
> INT4 Tensor Core、M16×K64 精确跳过实现。

## 1. 结论

S8.1 已完成以下结构目标：

```text
FC1 + ST-BIF producer
  -> 直接生成 M16×K64 uint8 bitmap
  -> 直接生成 fragment-ready signed-INT4 activation A
  -> 全零 tile 不写 activation fragment

静态 weight pack
  -> 直接生成 fragment-ready signed-INT4 weight B

FC2 consumer
  -> mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
  -> M16×N64 CTA，K256 shared stage
  -> 每个 M16×K64 bitmap 独立控制 skip
```

功能正确性通过，但性能门禁没有通过：

- 1000 张 ImageNet 图片上，S8.1 与 S7.2 的 T1--T8 logits 最大误差和
  平均误差均为 `0`，逐图片预测一致率为 `100%`；
- T1：S7.2 为 `0.465583 ms`，S8.1 为 `0.517672 ms`；两个独立 median
  相差 `52.089 us`，同轮配对差值的 median 为 `45.158 us`；
- T8：S7.2 为 `4.496908 ms`，S8.1 为 `4.821027 ms`；两个独立 median
  相差 `324.120 us`，同轮配对差值的 median 为 `323.869 us`；
- 初版 INT4 consumer 的 T1 kernel 合计为 `175.772 us`，最终降低到
  `116.866 us`，优化了 `33.51%`，但 S7.2 BMMA FC2 仍只有
  `76.326 us`。

所以 S8.1 是一个语义严格、没有动态 gather/transpose 的 INT4 稀疏消融，
但当前 checkpoint 上最快的正式 baseline 仍然是 S7.2。

## 2. 精确计算语义

### 2.1 Producer 与 bitmap

FC1 后的 ST-BIF 输出仍为三值 activation：

$$
A=P-N,\qquad P,N\in\{0,1\}
$$

producer 利用已经在 shared memory 中的 P/N ballot word，直接生成：

$$
F_{m,k}
=
\bigvee_{i=0}^{15}
\bigvee_{j=0}^{63}
\left(P_{16m+i,64k+j}\lor N_{16m+i,64k+j}\right)
$$

其中 `F[m,k]` 是一个 `uint8`，准确表示 M16×K64 activation tile 是否
包含任意正或负 spike。它不压缩 K 坐标，也不建立 CSR。

同一 producer 还把三值 activation 映射为 signed INT4：

$$
-1\mapsto 0xf,\qquad 0\mapsto 0x0,\qquad +1\mapsto 0x1
$$

并直接按照 Tensor Core A fragment 的寄存器顺序写出：

```text
[Mpad/16, K/64, lane=32, A-register=4] int32
```

bitmap 为零时，producer 不构造、不写回该 tile 的 INT4 fragment。该位置
可以保留旧数据，因为 consumer 在读取它之前一定先检查 bitmap。

### 2.2 为什么 bitmap 不包含 N8

一条 INT4 Tensor Core 指令计算：

$$
C_{16\times8}
=
A_{16\times64}B_{64\times8}
$$

是否可以跳过只取决于 activation 的 M16×K64 是否全零，与输出 N8 坐标
无关。因此每个 M16×K64 只保存一个 bitmap bit 的逻辑值，再让它控制
全部 `N/8=96` 个 N8 weight tile。为每个 N8 重复保存 bitmap 只会增加
metadata。

### 2.3 静态 weight pack

W4 权重在 graph capture 之前一次性预打包为 Tensor Core B fragment：

```text
[N/8, K/64, lane=32, B-register=2] int32
```

权重 payload 仍然是严格 4 bit，没有运行时量化、gather 或 transpose：

$$
768\times3072\times4/8
=1{,}179{,}648\ \text{bytes/layer}
$$

### 2.4 Consumer CTA

最终 consumer 使用 M16×N64 CTA：

- 128 threads，即 4 warps；
- 每个 warp 负责两个相邻 N8 Tensor Core tile；
- 每个 K256 stage 包含 4 个独立 K64 bitmap；
- active activation fragment 只从 global memory 读取一次，放入 2 KiB
  shared memory，再由 4 个 warps 复用；
- weight 保持连续、fragment-ready 的 `uint2` 读取；
- accumulator 从 mainloop 到 epilogue 始终只存在于寄存器中。

对一个 inactive M16×K64 tile，实际跳过：

1. producer 的 activation fragment 构造和 global write；
2. consumer 的 activation global read；
3. consumer 的 activation shared read；
4. 对应的所有 W4 weight read；
5. 全部 INT4 MMA；
6. 全部 accumulator update。

consumer 只保留 bitmap read 和 uniform branch。不存在 partial accumulator
写回。

最终 FP16 epilogue 不能按 K64 skip：同一输出 tile 可能已有其他 K64 的
累加结果，而且全零输出仍需写入 bias。跳过 epilogue 会改变模型语义。

## 3. 每个 tile 实际省掉多少工作

ViT-B FC2 的形状为：

$$
M=197,\qquad K=3072,\qquad N=768
$$

一个 M16×K64 activation tile 为零时，跨完整 N 维可以省掉：

$$
\frac{N}{8}=96
$$

条 `m16n8k64` INT4 MMA。

相应的逻辑 weight read 为：

$$
768\times64\times4/8
=24{,}576\ \text{bytes}
$$

activation fragment 在 12 个 N64 CTA 中各读取一次，因此逻辑 global read
为：

$$
12\times16\times64\times4/8
=6{,}144\ \text{bytes}
$$

这些是逻辑请求量，不等同于 DRAM bytes；L1/L2 可以命中，但 load 指令、
地址生成和 cache request 仍然存在。benchmark JSON 同时记录每个 timestep
实际跳过的 MMA 数、weight bytes 和 activation bytes。

## 4. 为什么不用 CSR、gather 或 runtime transpose

S8 的主要问题是为了压缩 8×1 稀疏项，引入了：

- segment prefix scan；
- selected-slot compaction；
- 动态 weight gather；
- activation fragment 重建；
- 32×32 transpose；
- 大量 warp shuffle。

S8.1 全部删除这些操作。bitmap 始终对应原始 K64 坐标，weight 也始终是
静态连续布局。consumer 只做固定坐标访问，所以 CUDA Graph 地址稳定，
也没有 host density dispatch。

## 5. 正确性验证

### 5.1 单算子与 runtime

最终测试命令：

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
PYTHONPATH=/home/kang_you/binary_neuron \
TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  bgemm_bench/tests/test_native_w4.py \
  bgemm_bench/tests/test_w4_fc1_deploy_integration.py -k s81
```

结果：

```text
3 passed, 54 deselected
```

覆盖内容包括：

- 人工 K64 零块下，INT4 consumer 与 S7.2 dense FC2 逐元素一致；
- fused FC1+ST-BIF 生成的 bitmap 与重新扫描 P/N fragment 一致；
- runtime 的 producer fragment、consumer 输出与 S7.2 逐元素一致；
- metadata 明确声明无 gather、无 transpose、无 partial accumulator
  writeback。

### 5.2 ImageNet 1000 张

| timestep | S7.2 Top-1 | S8.1 Top-1 | 最大 logits 误差 | 预测一致率 |
|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 0 | 100% |
| T2 | 75.0% | 75.0% | 0 | 100% |
| T3 | 76.2% | 76.2% | 0 | 100% |
| T4 | 77.9% | 77.9% | 0 | 100% |
| T5 | 77.6% | 77.6% | 0 | 100% |
| T6 | 78.0% | 78.0% | 0 | 100% |
| T7 | 78.6% | 78.6% | 0 | 100% |
| T8 | 78.0% | 78.0% | 0 | 100% |

## 6. 正式端到端延迟

### 6.1 协议

- GPU：NVIDIA GeForce RTX 4090；
- batch size：1；
- checkpoint：refined bias-allocation checkpoint；
- Device-Tail CUDA Graph；
- S7.2/S8.1 同进程、同 GPU、交替测量；
- 每个 horizon 预热 30 次、测量 300 轮；
- 表中为 wall-time 中位数；
- graph capture、weight pack 和稀疏快照不计时；
- accuracy 使用同一组 1000 张 ImageNet 图片。

### 6.2 T1--T8

| horizon | S7.2 (ms) | S8.1 (ms) | 独立 median 差 | 配对 median 差 | 相对变慢 |
|---:|---:|---:|---:|---:|---:|
| T1 | 0.465583 | 0.517672 | +52.089 us | +45.158 us | +11.188% |
| T2 | 1.037332 | 1.126056 | +88.724 us | +88.913 us | +8.553% |
| T3 | 1.612581 | 1.747179 | +134.598 us | +134.713 us | +8.347% |
| T4 | 2.189307 | 2.367331 | +178.024 us | +177.964 us | +8.132% |
| T5 | 2.766579 | 2.987673 | +221.094 us | +220.868 us | +7.992% |
| T6 | 3.346385 | 3.605506 | +259.122 us | +259.247 us | +7.743% |
| T7 | 3.921114 | 4.215307 | +294.193 us | +294.420 us | +7.503% |
| T8 | 4.496908 | 4.821027 | +324.120 us | +323.869 us | +7.208% |

配对差值能抵消同一轮中的部分时钟波动。从相邻 horizon 的配对累计差分
得到每个 timestep 的新增时间：

```text
T1 +45.158 us
T2 +43.755 us
T3 +45.800 us
T4 +43.251 us
T5 +42.904 us
T6 +38.379 us
T7 +35.173 us
T8 +29.449 us
```

T6--T8 的负优化逐步减小，说明细粒度 skip 确实产生了收益，只是仍不足以
抵消 INT4 路径的基础成本。

额外的独立 `30/300` latency repeat 得到 T1 `0.456750/0.498553 ms`，
配对差为 `41.392 us`；T1 profile wall-time 差为 `45.056 us`。因此 T1
绝对 median 会随 GPU 频率状态变化，但三种观测都确认约 `41--45 us` 的
配对负优化，性能结论不依赖挑选某一次 run。

## 7. 真实 M16×K64 skip 比例

每个 layer 只统计 13 个逻辑 M16 group，不统计 padding 到 256 rows 后多出的
3 个 group：

$$
12\ \text{layers}\times13\ \text{M16}\times48\ \text{K64}
=7{,}488\ \text{tiles/timestep}
$$

| timestep | 跳过 tile | skip 比例 | 跳过 INT4 MMA | 逻辑 weight read 减少 | 逻辑 activation read 减少 |
|---:|---:|---:|---:|---:|---:|
| T1 | 561 | 7.492% | 53,856 | 13.148 MiB | 3.287 MiB |
| T2 | 427 | 5.702% | 40,992 | 10.008 MiB | 2.502 MiB |
| T3 | 648 | 8.654% | 62,208 | 15.188 MiB | 3.797 MiB |
| T4 | 652 | 8.707% | 62,592 | 15.281 MiB | 3.820 MiB |
| T5 | 775 | 10.350% | 74,400 | 18.164 MiB | 4.541 MiB |
| T6 | 1,325 | 17.695% | 127,200 | 31.055 MiB | 7.764 MiB |
| T7 | 1,666 | 22.249% | 159,936 | 39.047 MiB | 9.762 MiB |
| T8 | 2,037 | 27.204% | 195,552 | 47.742 MiB | 11.936 MiB |

旧版报告曾给出 T1 `24.837%` 的“零 M16×K64 比例”。该统计把 3 个永远
为零的 padded M16 group 也算入分母和分子，不能代表实际 consumer 工作。
本次修正后，真实 T1 skip 只有 `7.492%`。这是此前高估潜在收益的主要原因。

## 8. T1 kernel breakdown

profile 使用同一张图片、同一 CUDA Graph 功能开关、100 次 timing 和 100 次
profile replay。绝对值与正式 Device-Tail wall-time 协议不同，只用于定位
差分。

| 部分（12 层合计） | S7.2 | S8.1 | 变化 |
|---|---:|---:|---:|
| fused FC1 + ST-BIF producer | 89.317 us | 94.025 us | +4.708 us |
| FC2 consumer | 76.326 us | 116.866 us | +40.540 us |
| 其余 device 工作 | 290.802 us | 290.689 us | -0.113 us |
| device time sum | 456.445 us | 501.580 us | +45.135 us |
| profile wall median | 459.776 us | 504.832 us | +45.056 us |

FC2 consumer 占 device 增量：

$$
\frac{40.540}{45.135}=89.82\%
$$

producer 的 bitmap、INT4 pack 和 zero-fragment write elision不是主要瓶颈；
主要问题仍然是新 consumer 的基础成本。

## 9. 为什么完整 skip 仍然没有加速

### 9.1 T1 可跳过的工作太少

T1 仍有：

$$
100\%-7.492\%=92.508\%
$$

的 M16×K64 tile 活跃。bitmap 路径对这些 tile 仍要完成 weight read、
activation staging 和 INT4 MMA。

### 9.2 A2 存储从 2 bit 扩展到 4 bit

S7.2 的 ternary activation 用 P/N 两个 bit-plane，共 2 bit/element；INT4
Tensor Core 必须消费 signed 4-bit code，共 4 bit/element。即使 producer
已经融合，activation fragment payload 仍扩大为两倍。

### 9.3 M16 CTA 降低了跨 token 的 weight 复用

S7.2 使用 M32×N64 CTA，同一 weight stage 可以服务两个 M16。最终 S8.1
使用 M16×N64，是为了让每个 M16×K64 独立 skip，并保持足够 CTA 并行度；
代价是相邻两个 M16 会分别发出 weight load。

T1 只有约 7.5% tile 被跳过，尚不足以抵消这部分 weight request 增长。

### 9.4 细粒度控制破坏完全静态 mainloop

S7.2 的 K3072 BMMA kernel 是编译期固定长度、K256 双缓冲的静态流水线。
S8.1 必须执行 bitmap load、K64 branch、K256 shared staging 和 CTA 同步。
即使 inactive 分支本身很短，active 主路径的调度仍不如 S7.2 静态 kernel。

### 9.5 epilogue 不能删除

bitmap 只证明一个 K64 对 dot-product 的增量为零，并不证明该输出在其他
K64 上也为零。即使所有 K64 都为零，bias 也必须写入。因此最终 FP16
scale/bias/output store 保留是正确性要求，不是实现遗漏。

## 10. 优化轨迹

下表均为 T1 diagnostic profile，FC2 为 12 层合计。失败版本已回退，最终
代码只保留最后一行的结构。

| 版本 | 关键设计 | FC2 | T1 median | 判断 |
|---|---|---:|---:|---|
| S7.2 | W4A2 BMMA M32×N64 | 76.326 us | 459.776 us | baseline |
| INT4 初版 | weight=A、token=B，M16×N64 direct global | 175.772 us | 564.224 us | activation 重读且输出散写 |
| M32 weight reuse | 一个 warp 串行处理两个 M16 | 200.230 us | 587.776 us | 并行 warp 减少、依赖链变长 |
| 自然方向 | activation=A、weight=B、连续 FP16 写回 | 165.993 us | 552.960 us | 写回改善但 activation 重读仍大 |
| K256 shared | M16×N64，active activation CTA 内复用 | 117.591 us | 507.280 us | 最有效的 consumer 优化 |
| 全 K preload | 24 KiB activation 一次性 preload | 182.466 us | 570.720 us | shared footprint/preload 链负优化 |
| 手工双缓冲 | 两个 K256 buffer | 208.650 us | 596.944 us | register/address lifetime 负优化 |
| 最终版 | K256 shared + producer 零 fragment 不写 | 116.866 us | 504.832 us | 当前最优 INT4 版本 |

这些 A/B 说明继续增加复杂 pipeline 不会自然带来收益；当前限制来自真实
稀疏度、activation 位宽扩展、weight 复用和 INT4 mainloop 的共同作用。

## 11. 实现位置

| 功能 | 文件 |
|---|---|
| INT4 weight B prepack 与 FC2 consumer | `bgemm_bench/torch_extension/w4a2_sparse_fc2_kernel.cu` |
| fused FC1+ST-BIF bitmap/activation A producer | `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu` |
| C++/PyBind 接口 | `bgemm_bench/torch_extension/w5a1_bgemm.cpp` |
| workspace、shape 检查与 Python 调用 | `bgemm_bench/torch_extension/native_w4_bgemm.py` |
| runtime dispatch 与 metadata | `bgemm_bench/deploy_runtime.py` |
| 同进程 benchmark 与稀疏统计 | `bgemm_bench/scripts/benchmark_snn_s5.py` |
| S8.1 benchmark 入口 | `bgemm_bench/scripts/benchmark_snn_s8_1.py` |
| 单算子/runtime 测试 | `bgemm_bench/tests/test_native_w4.py`、`bgemm_bench/tests/test_w4_fc1_deploy_integration.py` |

## 12. 结果文件与复现

正式端到端结果：

```text
bgemm_bench/results/snn_s7_2_s8_1_int4_k64_final_imagenet1k_gpu0_20260811.json
bgemm_bench/results/snn_s7_2_s8_1_int4_k64_final_latency_repeat_gpu0_20260811.json
```

最终 T1 profile：

```text
bgemm_bench/results/profiles/snn_s7_2_t1_s81_int4_final_protocol_gpu0_20260811.json
bgemm_bench/results/profiles/snn_s8_1_int4_k64_final_t1_gpu0_20260811.json
```

正式复现命令：

```bash
cd /home/kang_you/binary_neuron
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
PYTHONPATH=/home/kang_you/binary_neuron \
TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s8_1.py \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/\
biasallocation_noschedule_t1_refine_i4000_blr2e-5/\
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_\
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/\
checkpoint-best.pth \
  --samples 1000 --warmup 30 --rounds 300 --skip-early-exit \
  --output bgemm_bench/results/\
snn_s7_2_s8_1_int4_k64_final_imagenet1k_gpu0_20260811.json
```

## 13. 最终建议

1. 当前默认部署仍使用 S7.2；S8.1 作为严格 INT4 稀疏消融保留。
2. 如果训练能让 T1/T2 的逻辑 M16×K64 skip 显著高于当前 `5%--8%`，再
   重新做性能门禁。
3. 若继续优化 kernel，优先解决“M32 weight 复用与 M16 独立 skip 如何
   同时保留”，而不是重新引入 CSR/gather/transpose。
4. 论文中应同时报告真实逻辑 tile 比例，并明确排除 padded M16 group，
   避免再次高估稀疏收益。
