# S10.1：W4A2 tiling 实测与门禁报告

> 本文记录较早的 S10.1 tiling 搜索。后续索引/地址计算专化及最终门禁结论见
> `docs/SNN_S10_1_INDEX_ADDRESS_OPTIMIZATION_ZH.md`。两轮实验的正式 accepted
> set 均为空，生产配置继续使用 S10。

## 1. 结论

S10.1 对 S10 的 FC1、projection 和 FC2 做了新的 CTA tiling、K256
pipeline 与 padding-grid 裁剪实验。所有候选均完成了 CUDA 实现、逐位正确性
检查、正反 capture 微基准和端到端测试。

最终没有候选同时通过以下三个门禁：

1. 数值逐位一致；
2. 单算子正反 capture 都稳定加速；
3. 端到端正反 capture 都稳定加速。

因此正式 S10.1 **不启用负优化**，保留 S10 的生产配置：

```text
FC1                     M32 x N64, K512 single stage
projection endpoint     M32 x N64, K256 double stage
FC2 endpoint             M32 x N64, K256 double stage
```

S10.1 不是“测试失败后仍强行采用候选”的版本，而是一次完整的 tiling
搜索及负结果归档。当前代码保留所有候选为显式实验开关，默认 accepted set
为空。

## 2. 测试环境与协议

- GPU：NVIDIA GeForce RTX 4090；
- CUDA 架构：SM89；
- checkpoint：bias-allocation 新 checkpoint；
- 数据集：ImageNet validation；
- 端到端精度样本：1,000 张；
- 固定 horizon：T1 到 T8；
- 延迟：同进程、同 GPU、CUDA Device-Tail Graph、每轮交替运行 S10/S10.1；
- 正确性：T1 到 T8 logits 最大误差、prediction agreement，以及 FC1/endpoint
  中间 state 和 P/N fragment；
- 反偏置测试：交换 S10 与候选的模型构建和图捕获顺序。

正式结果文件：

- `results/snn_s10_s10_1_gpu0_20260812.json`
- `results/profiles/snn_s10_s10_1_control_reverse_gpu0_20260812.json`

## 3. 为什么测试 M64 x N32

S10 的基线 tile 是 M32 x N64。候选 M64 x N32 保持每 CTA 输出元素数不变：

$$
32 \times 64 = 64 \times 32 = 2048
$$

每个 warp 仍计算 M16 x N16，所以 accumulator 数量不变。变化的是 activation
与 weight 的 CTA 复用方向。

对 M=197、N=768，M64 x N32 的 grid 从

$$
7 \times 12 = 84\ \mathrm{CTA}
$$

变为

$$
4 \times 24 = 96\ \mathrm{CTA}.
$$

每个 K256 stage 的 shared staging 从 M32 x N64 的

$$
2\ \mathrm{KiB}\ A + 8\ \mathrm{KiB}\ W = 10\ \mathrm{KiB}
$$

变为 M64 x N32 的

$$
4\ \mathrm{KiB}\ A + 4\ \mathrm{KiB}\ W = 8\ \mathrm{KiB}.
$$

整层 staging 因此理论减少 8.57%。代价是 M 方向从 224 行 pad 到 256 行，
执行的 BMMA 数增加 14.29%。所以它必须实测，不能只根据访存量判断。

M32 x N32 在静态分析阶段淘汰：它将 CTA 数翻倍、A staging 翻倍，整层
staging 增加 20%，同时把 warp 内 `NT=2` 降为 `NT=1`，没有合理的正收益
来源。

## 4. 实现内容

### 4.1 N32 weight fragment 地址泛化

原 weight layout 仍以 N64 pack，不重新 pack 权重。kernel 把任意本地 N8
fragment 映射回全局 N64 fragment：

$$
global\_n8 = n\_block \times \frac{BN}{8} + local\_n8
$$

$$
global\_n64 = global\_n8 \gg 3
$$

$$
n8\_in\_n64 = global\_n8 \mathbin{\&} 7.
$$

该映射同时用于 K512 与 K256 mainloop，使奇数 N32 CTA 正确读取原 N64
fragment 的后四个 N8 fragment。

### 4.2 FC1 K256 double-stage

FC1 原来每次消费 K512。S10.1 候选复用了普通 linear 的 K256 issue/consume
pipeline：两个 shared stage 交替加载 activation 与四个 weight bit-plane。

### 4.3 FC1 M64 x N32

该候选保留：

- P/N 双 accumulator；
- 四个 W4 plane 完全展开；
- shared FP16 transpose；
- S10 ST-BIF/state/pack 语义；
- init 与 steady 编译期专化。

### 4.4 endpoint M64 x N32

projection 与 FC2 endpoint wrapper 均参数化为 CTA_ROWS/CTA_COLS，并提供独立
开关。最终分别测试，避免把一个算子的结果错误归因给另一个算子。

### 4.5 FC1 padding-grid 裁剪

M32 x N64 的 FC1 为了满足下游 PackedA2 的 M128 padding 合同，原 grid 对
256 行发射；真实 token 只有 197 行。实验候选把 grid 裁成 224 行，由活跃
CTA 协作清零最后 32 行 P/N padding，避免额外 kernel launch。

该路径逐位正确，但收益小于双图地址布局噪声，最终未接受。

## 5. 单算子结果

下表中的 forward/reverse 表示交换 graph capture 顺序后的结果。百分比为
候选相对 S10 的延迟降低。

| 候选 | init forward | init reverse | steady forward | steady reverse | 判定 |
|---|---:|---:|---:|---:|---|
| FC1 K256 | +1.51% | +1.48% | +4.02% | +3.89% | 进入整图，后淘汰 |
| FC1 M64 x N32, K512 | +2.50% | +2.44% | +8.02% | +7.86% | 进入整图，后淘汰 |
| FC1 M64 x N32 + K256 | +3.21% | +3.24% | +6.06% | +6.05% | 进入整图，后淘汰 |
| projection M64 x N32 | +1.70% | +1.62% | +0.24% | -0.18% | steady 变号，淘汰 |
| FC2 M64 x N32 | +2.94% | +2.98% | +1.74% | +1.76% | 进入整图，后淘汰 |

相关原始结果：

- `results/profiles/snn_s10_1_fc1_final_forward_gpu0_20260812.json`
- `results/profiles/snn_s10_1_fc1_final_reverse_gpu0_20260812.json`
- `results/profiles/snn_s10_1_endpoint_m64n32_forward_gpu0_20260812.json`
- `results/profiles/snn_s10_1_endpoint_m64n32_reverse_gpu0_20260812.json`
- `results/profiles/snn_s10_1_endpoint_fc2_m64n32_forward_gpu0_20260812.json`
- `results/profiles/snn_s10_1_endpoint_fc2_m64n32_reverse_gpu0_20260812.json`

所有被报告的候选中间输出均 bit-exact。M64 x N32 endpoint 的静态资源为：

- projection：125 registers/thread；
- FC2：126 registers/thread；
- local memory：0；
- stack：0；
- dynamic shared memory：16 KiB；
- 资源上限仍支持 2 CTA/SM。

## 6. 为什么微基准加速但端到端不加速

微基准在一张 CUDA Graph 内连续重复同一个 layer 和同一份 weight。第二次起，
weight 大量驻留 L2；这会放大减少 shared staging 和改变 CTA wave 的收益。

真实 ViT-B 图依次执行 12 个 block，每层读取不同 weight。Nsight Systems
时间线显示 FC1 M64 x N32 在真实 weight 轮换下，steady kernel 约从 11.8 us
增加到 13.7 us。原因包括：

1. padding BMMA 增加 14.29%；
2. 更大的 M tile 提高 activation footprint；
3. 真实网络不能享受单 weight 连续重放的 L2 热缓存；
4. CTA/SM 调度与前后 kernel 的资源状态不同。

因此“同一算子重复 100 次”的微基准只能作为筛选器，不能作为接受标准。

另一个已修正的问题是：早期 S10.1 harness 曾把 `S10.1` 标签直接传入只识别
`S10` 的底层选择器，导致候选图没有启用 S10 QKV/state 向量化，从 T2 开始
出现约 40 us/step 的假性退化。修正方式是在构图时复用完整 S10 feature
family，只把 S10.1 实验开关独立作用于目标 kernel。该问题不是 kernel 数学
错误，修正后两图 logits 逐位一致。

## 7. 正式 S10.1 端到端结果

由于 accepted set 为空，S10 与 S10.1 环境快照完全相同。下面的差异是同进程
双模型、双图地址布局和 GPU 时钟噪声，不应解释为算法加速。

| Horizon | S10 (ms) | S10.1 (ms) | 表观变化 |
|---:|---:|---:|---:|
| T1 | 0.421036 | 0.421277 | -0.057% |
| T2 | 0.890105 | 0.888482 | +0.182% |
| T3 | 1.368247 | 1.364993 | +0.238% |
| T4 | 1.847618 | 1.843662 | +0.214% |
| T5 | 2.324979 | 2.321404 | +0.154% |
| T6 | 2.803468 | 2.796898 | +0.234% |
| T7 | 3.281185 | 3.274584 | +0.201% |
| T8 | 3.760054 | 3.750028 | +0.267% |

反向 capture 的相同-kernel 控制组在 T8 为 -0.108%，证明这一级差异会随图
布局变号，不能记作 S10.1 收益。

## 8. 精度与数值一致性

1,000 张 ImageNet 样本结果：

| Timestep | S10 Top-1 | S10.1 Top-1 | 变化 | 最大 logit 误差 |
|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 0 pp | 0 |
| T2 | 75.0% | 75.0% | 0 pp | 0 |
| T3 | 76.2% | 76.2% | 0 pp | 0 |
| T4 | 77.9% | 77.9% | 0 pp | 0 |
| T5 | 77.6% | 77.6% | 0 pp | 0 |
| T6 | 78.0% | 78.0% | 0 pp | 0 |
| T7 | 78.6% | 78.6% | 0 pp | 0 |
| T8 | 78.0% | 78.0% | 0 pp | 0 |

每个 timestep 的 prediction agreement 均为 100%，mean/max absolute logit
error 均为 0。

## 9. 复现命令

正式 S10.1 默认 accepted set 为空：

```bash
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s10_1.py \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --data /data/ImageNet/val \
  --samples 1000 --warmup 30 --rounds 300 --skip-early-exit \
  --output results/snn_s10_s10_1_gpu0_20260812.json
```

候选隔离开关通过 `BGEMM_S10_1_COMPONENTS` 选择：

```text
fc1-k256   仅 FC1 K256 pipeline
fc1-m64    仅 FC1 M64 x N32
fc1        FC1 M64 x N32 + K256 pipeline
fc1-tail   仅 FC1 padding-grid 裁剪
fc2        仅 FC2 endpoint M64 x N32
```

例如：

```bash
BGEMM_S10_1_COMPONENTS=fc1 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s10_1.py [其余参数同上]
```

单算子复现脚本：

- `scripts/benchmark_snn_s10_1_fc1_tiling.py`
- `scripts/benchmark_snn_s10_1_endpoint_tiling.py`

## 10. 下一步判断

当前 tiling 搜索表明：S10 linear 已不再受单纯 shared staging 主导。下一步若要
获得可发表、可重复的正收益，应优先减少真实网络中的工作量，而不是继续交换
M/N tile：

1. 跨 layer 的 weight prefetch 或持久化调度，但必须用整网冷/轮换 weight 测试；
2. 进一步缩短 ST-BIF endpoint 指令链；
3. 用 Nsight Compute 对真实 graph 中的 layer 抽样，而不是只 profile 热缓存微基准；
4. 新候选必须通过正反 capture 与 T1/T2/T8 三点门禁。
