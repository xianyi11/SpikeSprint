# SpikeSprint 三任务完整精度与 P3 强基线 Benchmark

## 1. 结论先行

本报告只把完整训练/验证结果作为正式任务精度，`results/smoke` 不进入任何表格。可训练的
Nexar 和 ViTFly 均使用固定、无交叉的 train/validation split，任务 head 训练到早停；部署精度
直接来自 P3 W4A4 QANN 和 S11.1 CUDA Graph，而不是 PyTorch 模型的代理输出。

- ViTFly 的假量化迁移模型在 22,489 个验证帧上达到 RMSE 0.13614，与发布 ViT-LSTM 的
  0.13771 相当；落到 P3 W4A4 后为 0.15035，量化差距为 9.2%。
- Nexar 的 P3 在 1,200 个验证窗口上达到 AP 0.41137、AUC 0.68514。BADAS-Open 报告的
  AP 0.86 使用另一套 ego-collision 标签、1,344 视频测试集和 V-JEPA2，不能当作同协议目标。
- NearCollision 官方模型在完整 1,038 样本测试集上复现 MAE 0.7530 s，与论文报告的约
  0.75 s 一致；官方没有发布训练脚本依赖的 `6ImageTraind2.h5`，因此不能无泄漏地训练
  controlled P3/SNN。测试集没有被拿来训练。
- RTX 4090、batch=1 下，P3 是真实的固定 shape W4A4 INT4 Tensor Core 图；Nexar 与
  ViTFly 的 S11.1 T1 分别比 P3 更早 0.18510 ms 和 0.22832 ms。

## 2. 公平协议

### 2.1 P3 不是 PyTorch baseline

P3 使用以下部署路径：

```text
ViT-B/16, B=1, tokens=197, hidden=768
  -> 48 个 W4A4 signed INT4 Tensor Core linear
  -> 35 个 fused outer/next-A4-pack producer
  -> 47 个 prepacked consumer
  -> 12 层 native INT4 attention
  -> 12 层 attention output pack
  -> 与 SNN 完全相同的任务 head
```

固定开关为 `P3_MODE=5`、`FUSE_OUTER=1`、`PIPELINE_PACK=1`、
`NATIVE_INT4_ATTN=1`、`ATTN_OUTPUT_PACK=1` 和 `P2_M32N64=1`。权重使用逐输出通道
MSE 搜索量化到 signed INT4 `[-8, 7]`。P3 和 S11.1 的计时范围都为“backbone CUDA Graph
+ 相同 task head”；请求事先搬到 GPU，输入 staging 和视频解码不计时。

### 2.2 SNN 精度与时序

整数 SNN 直接从 integer QANN 转换，中间没有 float-QANN fallback。每个新视觉观测重置
backbone neuron state；T1--T4 是同一观测内的累计内部 timestep，不是四个视频帧。Nexar
过去 15 帧使用各自的 SNN-Tmax 特征，当前帧才依次取 T1--T4；ViTFly 的 LSTM state 按方法
在轨迹内独立延续，并只在轨迹边界重置。

### 2.3 延迟统计

所有延迟均用 CUDA event，RTX 4090、batch=1：

| 任务 | 真实请求 | 重复数 | 总测量数 | warmup | 报告 |
|---|---:|---:|---:|---:|---|
| Nexar | 200 | 5 | 1,000 | 100 | p50 / p95 / p99 |
| ViTFly | 1,000 | 3 | 3,000 | 100 | p50 / p95 / p99 |

Nexar 的历史特征在流式系统中已经由过去帧产生，因此延迟控制只计当前观测的响应路径；精度
评测仍真实计算过去 15 帧，二者没有混用。

## 3. 训练是否充分

这里的“充分训练”指：使用完整训练集、每个 epoch 用完整验证集选模、学习率衰减并训练到
early stopping；不是只跑固定 batch 的 smoke。由于 backbone 已经由 AsyncT 在 ImageNet 上
训练，本任务采用冻结 backbone 的迁移学习，并另外在精确 P3 特征上重训任务 head，使 head
适应 W4A4 部署噪声。

| 任务/阶段 | 训练规模 | 验证规模 | 完成 epoch | 最佳 epoch | 完整验证集最佳值 |
|---|---:|---:|---:|---:|---|
| Nexar fake-QANN head | 4,800 windows | 1,200 | 29 | 8 | AP 0.32111 / AUC 0.61534 |
| Nexar P3-aware distilled head | 4,800 windows | 1,200 | 22 | 1 | AP 0.41141 / AUC 0.68515 |
| ViTFly fake-QANN trajectory head | 86,764 frames | 22,489 | 110 | 79 | MAE 0.06695 / RMSE 0.13614 |
| ViTFly P3-aware distilled head | 86,764 frames | 22,489 | 74 | 53 | MAE 0.07310 / RMSE 0.15035 |

ViTFly 按 464/116 条轨迹切分，不会把同一轨迹的相邻帧泄漏到训练和验证两侧。Nexar 按视频
分层切成 1,200/300 个视频，每个视频构造四个 16 帧窗口，因此同一视频也不会跨 split。

## 4. Nexar 碰撞预警

### 4.1 全验证集精度

| 方法 | AP | AUC | 95% recall 下 FPR | 相对 P3 AP |
|---|---:|---:|---:|---:|
| P3 W4A4 QANN | 0.411374 | 0.685143 | 0.796667 | reference |
| S11.1 T1 | 0.382143 | 0.673057 | 0.773333 | -7.11% |
| S11.1 T2 | 0.380607 | 0.662522 | 0.823333 | -7.48% |
| S11.1 T3 | 0.386929 | 0.670463 | 0.805556 | -5.94% |
| S11.1 T4 | 0.391488 | 0.676476 | 0.807778 | -4.83% |

AP/AUC 与阈值无关；“95% recall 下 FPR”是在同一完整 validation 上校准阈值后的工作点。
它揭示当前 task head 的误报仍高，因此本结果适合研究 elastic response，不应包装成已经可部署
的 ADAS 准确率。

### 4.2 P3 与 S11.1 延迟

| 方法 | p50 (ms) | p95 (ms) | p99 (ms) | 相对 P3 p50 |
|---|---:|---:|---:|---:|
| P3 W4A4 QANN | 0.813056 | 0.861184 | 0.863232 | 1.000x |
| S11.1 T1 | 0.627952 | 0.652302 | 0.669729 | 0.772x |
| S11.1 T2 | 1.350864 | 1.391845 | 1.443562 | 1.661x |
| S11.1 T3 | 2.067456 | 2.126944 | 2.204744 | 2.543x |
| S11.1 T4 | 2.783232 | 2.859803 | 2.933780 | 3.423x |

T1 相对 P3 提前 0.185104 ms，即响应时间减少 22.77%，或 1.295x speedup。T2--T4 是继续
细化结果所支付的累计延迟，并非每步增量延迟。

### 4.3 Bias allocation 选择

同一组 200 个 class-balanced validation 窗口上，1,000 样本 checkpoint 的 T1 AP 为
0.44506，i4000 checkpoint 为 0.47174；95% recall 下 FPR 从 0.8533 降为 0.7733。因此正式
全验证集使用 i4000，而不是按先前结果惯性保留较弱 checkpoint。

这个 probe 增益没有完整泛化：在全部 1,200 窗口上，T1 AP 只从 0.382058 增至 0.382143，
但 FPR 仍从 0.7833 降至 0.7733；T2--T4 AP 分别比 1,000 样本 checkpoint 低
0.00228、0.00653 和 0.00340。i4000 的选择依据是预先定义的 T1/FPR 目标，不是它在每个
timestep 都更优。两份全量结果均保留在 `results/formal`，便于复核这个负迁移现象。

## 5. ViTFly 无人机避障

### 5.1 全验证集精度

| 方法 | MAE | RMSE | 相对发布 ViT-LSTM RMSE |
|---|---:|---:|---:|
| 发布 ViT | 0.062002 | 0.142630 | +3.57% |
| 发布 ViT-LSTM | 0.059010 | 0.137713 | reference |
| 充分训练 fake-QANN | 0.066953 | 0.136142 | -1.14% |
| P3 W4A4 QANN | 0.073102 | 0.150349 | +9.18% |
| S11.1 T1 | 0.104642 | 0.191840 | +39.30% |
| S11.1 T2 | 0.100934 | 0.190137 | +38.07% |
| S11.1 T3 | 0.084522 | 0.174003 | +26.35% |
| S11.1 T4 | 0.077548 | 0.155723 | +13.08% |

fake-QANN 已达到论文发布模型水平；剩余差距主要出现在 W4 权重量化和有限 timestep SNN 转换，
而不是 task head 没训练。P3-aware head 已训练 74 epoch；其最佳 RMSE 出现在 epoch 53，继续到
epoch 73 没再提高。SNN T4 接近 P3，但并不严格单调：T1/T2 的差异来自 bias allocation 对不同
timestep 的折中。

### 5.2 P3 与 S11.1 延迟

| 方法 | p50 (ms) | p95 (ms) | p99 (ms) | 相对 P3 p50 |
|---|---:|---:|---:|---:|
| P3 W4A4 QANN | 0.911328 | 0.915456 | 0.954368 | 1.000x |
| S11.1 T1 | 0.683008 | 0.706664 | 0.771040 | 0.750x |
| S11.1 T2 | 1.464320 | 1.511584 | 1.641480 | 1.607x |
| S11.1 T3 | 2.239232 | 2.309029 | 2.508803 | 2.457x |
| S11.1 T4 | 3.013632 | 3.103003 | 3.369992 | 3.307x |

T1 相对 P3 提前 0.228320 ms，响应时间减少 25.05%，即 1.334x speedup。

### 5.3 Bias allocation 负实验

ViTFly 的 i4000 bias allocation 在训练子集上继续降低目标损失，却在独立 validation 上恶化，
降低学习率也没有消除该现象。因此正式结果保留 1,000 样本 W4-aligned checkpoint。这是一次
明确的过拟合负实验，没有挑选 i4000 的训练集数字进入主表。

## 6. NearCollision TTC

### 6.1 官方完整测试集复现

| 模型 | 样本 | MAE (s) | RMSE (s) | Recall TTC<1s | FPR TTC>=1s | Recall TTC<2s | FPR TTC>=2s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 发布六帧 VGG | 1,038 | 0.753000 | 1.019504 | 70.15% | 3.37% | 80.52% | 7.01% |

该结果使用作者发布的 `6Image6s_027` 和全部 `6ImageTest.h5`，MAE 与论文的 0.75 s 对齐。
batch=1 的 200 次推理延迟为 p50 4.62336 ms、p95 4.63131 ms、p99 4.63775 ms。

### 6.2 为什么没有 P3/S11.1 点

官方仓库训练代码硬编码 `6ImageTraind2.h5`，但公开 Drive 只提供原始 `.mat` 目录、测试 HDF5
和发布权重。本机下载内容与官方页面一致，没有训练 HDF5。若拿 `6ImageTest.h5` 训练再在同一
文件汇报，会产生直接 test leakage，数字即使更高也无效。因此当前状态是“官方 reference
完整，controlled P3/SNN 被外部训练数据阻塞”，而不是把缺失结果补成 PyTorch baseline。

## 7. Accuracy--Latency 图

![SpikeSprint formal accuracy latency](../figures/spikesprint_formal_accuracy_latency.png)

左图是 Nexar AP，右图是 ViTFly RMSE。所有 P3 点均来自实际 P3 W4A4 CUDA Graph；橙色 T1--T4
是同一个 S11.1 模型的 elastic outputs。ViTFly 的发布 ViT-LSTM 星号只作任务质量 reference，
其网络和延迟协议不同，不进入 P3/SNN speedup 计算。

## 8. 可复现产物

| 内容 | 路径 |
|---|---|
| 聚合机器可读结果 | `results/formal/summary.json` |
| Nexar 全量部署精度 | `results/formal/nexar_deployed_quality/summary.json` |
| Nexar 逐样本预测 | `results/formal/nexar_deployed_quality/predictions.jsonl` |
| Nexar 多轮延迟 | `results/formal/nexar_p3_s11_1_latency.json` |
| ViTFly 全量部署精度 | `results/formal/vitfly_deployed_quality/summary.json` |
| ViTFly 逐帧预测 | `results/formal/vitfly_deployed_quality/predictions.jsonl` |
| ViTFly 多轮延迟 | `results/formal/vitfly_p3_s11_1_latency.json` |
| NearCollision 发布模型复现 | `results/robot_collision/published_vgg_reference.json` |
| 训练曲线 | `results/full/<task>/<variant>/history.json` |
| PNG/PDF 图 | `figures/spikesprint_formal_accuracy_latency.{png,pdf}` |

正式 QANN checkpoint 分别为：

```text
results/full/nexar/p3_qann_qat_distilled/checkpoint-best.pth
results/full/vitfly/p3_qann_qat_distilled/checkpoint-best.pth
```

正式 bias checkpoint 分别为：

```text
results/full/nexar/bias_t1_w4_i4000/checkpoint-best.pth
results/full/vitfly/bias_t1_w4/checkpoint-best.pth
```

用于防止后续文件被无意覆盖的 SHA-256 为：

| checkpoint | SHA-256 |
|---|---|
| Nexar P3-aware QANN | `420728d5ea3274655dd78b595528baccde57f73a3865c2ed0da644e97894938f` |
| Nexar i4000 bias | `0bf7bb1e28758171d1c59aa220edec379d070aa45109a035bebe264c8441284d` |
| ViTFly P3-aware QANN | `11d4429b3cd148c149f9eedcb1080d2eb171c8a8780d77632c32bf3e131d6ade` |
| ViTFly W4-aligned bias | `fa6afc55d4da5bdf92fabacc12882e49ec20c5d6db97b4277ebefe436be12832` |

## 9. 720×1080 统一分辨率复跑（新增）

### 9.1 分辨率协议

本节是独立于前述 224×224 结果的高分辨率复跑，不覆盖原结果。所有任务送入数据管线的内容
尺寸均为 `H×W=720×1080`；ViT-B/16 要求尺寸可被 16 整除，因此只在归一化后的图像右侧补
8 列零值，内部模型尺寸为 720×1088。没有把输入再次缩回 224×224。

| 任务 | 发布数据的实际输入尺寸 | 本轮内容尺寸 | 处理 |
|---|---:|---:|---|
| Nexar | 720×1280 | 720×1080 | 直接 resize |
| ViTFly | 480×640 | 720×1080 | 直接 resize，上采样不增加原始细节 |
| NearCollision HDF5 | 224×224 | 720×1080 | 直接 resize，上采样不增加原始细节 |

高分辨率 ViT 的 patch 网格和 token 数为：

$$
45\times 68=3060\ \text{patches},\qquad M=3060+1=3061.
$$

位置编码由 14×14 矩形插值到 45×68。相对 224 输入下的 197 tokens，token-linear 工作量
增加约 15.54 倍，attention token-pair 数增加约：

$$
\left(\frac{3061}{197}\right)^2=241.43\times.
$$

### 9.2 P3 与 SNN 实现范围

P3 是本轮新增的原生 3061-token 固定 shape 路径，仍然包含 48 个 W4A4 signed INT4 Tensor
Core linear、35 个 pipeline producer、47 个 prepacked consumer、12 层 native INT4 attention
和 12 层 attention output pack。P3 特征缓存来自实际 CUDA Graph，不是 PyTorch 代理结果。

SNN 可以在 3061 tokens 上运行原生 W4A2 linear 与 IMMA attention，中间没有 float-attention
fallback；但当前 S11.1 的下列优化只为 197 tokens 实现，因而在高分辨率通用路径中显式关闭：

```text
S10.3 AA INT4 / S10.4 compact AA / S10.7 fixed bases
S10 fused ST-BIF vec4 / S10 QKV tail / S5 AA aux elision
S7.5.2 fused QKV+ST-BIF
S7.5.3 projection endpoint / FC2-next-norm1 fusion
```

所以本节可以公平比较功能与精度，但延迟结论是“高分辨率 P3 专化”对“可运行但尚未做
3061-token 专化的 SNN”，不能把它解释成 S11.1 算法在任意分辨率下的最终性能上限。

### 9.3 训练与转换

ImageNet backbone 保持冻结；任务 head 使用完整的原生 P3 高分辨率特征重新训练并 early
stop。Nexar 额外搜索了 distillation weight 和学习率，最终选择 `weight=0.2, lr=1e-3`；
这是完整 validation 选模，不是 smoke 子集。

| 任务 | 训练规模 | 验证规模 | 完成 epoch | 最佳高分辨率 P3 head |
|---|---:|---:|---:|---|
| Nexar | 4,800 windows | 1,200 windows | 79 | AP 0.380548 / AUC 0.653683 |
| ViTFly | 86,764 frames | 22,489 frames | 87 | MAE 0.065267 / RMSE 0.133597 |

两个最终 QANN checkpoint 均重新完成 integer-QANN 和 integer-SNN 转换。高分辨率
bias-allocation 的 BPTT 也做了真实可行性测试：batch=1、T=4 时，单个 Nexar batch 已使用
22.64 GiB，在 attention ST-BIF autograd 继续申请 2.10 GiB 时于 RTX 4090 24 GB 上 OOM。
因此本节的 SNN 使用各任务 224 实验中训练好的 bias schedule 迁移；没有声称完成了
720×1080 bias 重训，也没有使用 validation/test 数据训练 allocator。失败记录保存在
`results/720x1080/bias_allocation_feasibility.json`。

### 9.4 Nexar 完整验证集精度

| 方法 | AP | AUC | 95% recall 下 FPR |
|---|---:|---:|---:|
| P3 W4A4 QANN | 0.380550 | 0.653717 | 0.826667 |
| S11.1 portable-highres T1 | 0.354555 | 0.640987 | 0.817778 |
| S11.1 portable-highres T2 | 0.401347 | 0.665919 | 0.786667 |
| S11.1 portable-highres T3 | 0.396499 | 0.671259 | 0.786667 |
| S11.1 portable-highres T4 | 0.392657 | 0.672357 | 0.780000 |

部署 P3 的 AP 与任务 head 训练记录只差约 $2.6\times10^{-6}$，说明训练缓存、最终 checkpoint
和正式 CUDA Graph 对齐。T1 相对 P3 的 AP 下降 6.83%，但 T2--T4 的 AP 均超过 P3；这表明
迁移来的 bias schedule 仍能产生有效的多 timestep 精度恢复，但不适合作为高分辨率 T1 最优调度。

### 9.5 ViTFly 完整验证集精度

| 方法 | MAE | RMSE |
|---|---:|---:|
| P3 W4A4 QANN | 0.065268 | 0.133599 |
| S11.1 portable-highres T1 | 0.163947 | 0.245717 |
| S11.1 portable-highres T2 | 0.083282 | 0.162942 |
| S11.1 portable-highres T3 | 0.068897 | 0.139901 |
| S11.1 portable-highres T4 | 0.067990 | 0.139382 |

P3 的 RMSE 0.13360 略好于发布 ViT-LSTM 的 0.13771；T4 相对 P3 的 RMSE 增加 4.33%，
但已明显接近 P3。T1 的误差较大，和高分辨率 allocator 无法重训、只能迁移旧 schedule 一致。

### 9.6 正式 GPU 延迟

两项任务均使用 RTX 4090、batch=1、100 次 warmup、200 个预加载真实请求、5 次重复，共
1,000 次测量；输入 staging 和数据解码不计时，P3 与 SNN 使用相同 task head。

| 任务/方法 | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| Nexar P3 | 9.852960 | 9.885696 | 9.900032 |
| Nexar SNN T1 | 27.362305 | 27.586568 | 27.826442 |
| Nexar SNN T2 | 70.387745 | 70.883674 | 72.036052 |
| Nexar SNN T3 | 113.391518 | 114.137365 | 116.804974 |
| Nexar SNN T4 | 156.392525 | 157.303101 | 159.992451 |
| ViTFly P3 | 10.225664 | 10.253352 | 10.261544 |
| ViTFly SNN T1 | 27.674623 | 27.750383 | 27.787264 |
| ViTFly SNN T2 | 70.933582 | 71.061588 | 71.268669 |
| ViTFly SNN T3 | 114.185219 | 114.370629 | 114.580669 |
| ViTFly SNN T4 | 157.440048 | 157.648895 | 157.969467 |

高分辨率下 T1 分别比 P3 慢 2.777 倍和 2.706 倍，不再具有 224 特化路径中的提前响应优势。
Nexar 另做了一轮独立 600 次复测，P3/T1 p50 为 9.966592/27.491520 ms，相对正式值变化
1.15%/0.47%，因此负收益不是偶然抖动。

与 224 结果相比，Nexar P3/T1 延迟分别增加 12.12 倍/43.57 倍，ViTFly 分别增加
11.22 倍/40.52 倍。P3 已有 3061-token INT4 attention 专化，而 SNN 丢失了多项 197-token
融合；这正是 SNN 延迟增长远快于 P3 的主要工程原因。

### 9.7 NearCollision 发布模型

| 模型 | 样本 | MAE (s) | RMSE (s) | Recall TTC<1s | Recall TTC<2s | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 发布六帧 VGG，720×1080 输入 | 1,038 | 1.279919 | 1.520582 | 0.00% | 35.44% | 69.905296 |

该 checkpoint 原本只接收发布 HDF5 中的 224×224 图像；直接上采样到 720×1080 后，MAE
由 224 复现的 0.7530 s 恶化到 1.2799 s，且延迟由 4.6234 ms 增至 69.9053 ms。由于官方
仍未发布 `6ImageTraind2.h5`，无法无泄漏地在 720×1080 上重新训练，故本节只保留诚实的
发布模型分辨率迁移结果，不生成伪造的 P3/SNN 点。

### 9.8 Accuracy--Latency 图与产物

![SpikeSprint 720x1080 accuracy latency](../figures/spikesprint_720x1080_accuracy_latency.png)

| 内容 | 路径 |
|---|---|
| 聚合机器可读结果 | `results/720x1080/summary.json` |
| Nexar 完整部署精度 | `results/720x1080/nexar/deployed_quality/summary.json` |
| Nexar 正式延迟 | `results/720x1080/nexar/p3_s11_1_latency.json` |
| ViTFly 完整部署精度 | `results/720x1080/vitfly/deployed_quality/summary.json` |
| ViTFly 正式延迟 | `results/720x1080/vitfly/p3_s11_1_latency.json` |
| NearCollision 发布模型 | `results/720x1080/nearcollision/published_vgg_reference.json` |
| PNG/PDF 图 | `figures/spikesprint_720x1080_accuracy_latency.{png,pdf}` |

最终高分辨率 checkpoint 的 SHA-256：

| checkpoint | SHA-256 |
|---|---|
| Nexar P3-aware QANN | `e96a952b9de4d3d48e1ff400a63bfbac8192766d42eac34c51ea5e0843a9047e` |
| ViTFly P3-aware QANN | `e29a8bc5e838a929e602de156278f930bcf0dc4fffc0944a8a8afe2f165406dd` |

## 10. S11.1 多分辨率专用路径更新

第 9 节的 SNN 延迟来自旧的 portable-highres control。之后先为 M1601/M3061 恢复了 QKV、
FC1、projection、FC2 的 linear/neuron fusion，本轮又完成了高分辨率 compact signed-INT4
AA。最终 Nexar 720x1080 的 T1/T2/T3/T4 p50 为
**4.785264/13.334016/21.787680/30.226607 ms**，P3 为 9.814352 ms；640x640 的对应结果为
**1.982752/5.106544/8.181264/11.245984 ms**，P3 为 4.067840 ms。两个分辨率的 T1 均比
P3 低约 51%，已经修复“高分辨率 T1 反而更慢”的问题。

正确性比较使用 `aa_control`：保留完全相同的 linear fusion 和 P0-P2，只关闭 compact AA。
M1601/M3061 随机算子在 T1--T4 的 AV、tracer、voltage、P/N 全部 bit-exact；每个分辨率另取
2 个真实 Nexar window，P3 与 SNN T1--T4 共 10 行输出也全部 bit-exact。M197 隔离复测的
T1 为 0.631296 ms，相对扩展前 0.628272 ms 变化 +0.48%，其余 T2--T4 均在 0.2% 内。

完整实现、溢出界、FP16 舍入修复、M197 regression 和复现路径见
`docs/SPIKESPRINT_S11_1_MULTI_RESOLUTION_OPTIMIZATION_ZH.md`。第 9.4/9.5 节完整数据集精度仍
对应 portable-highres 图；虽然 compact AA 已通过逐输出等价检查，正式 accuracy-latency 图
在重新跑完整数据集前仍不改写，避免混用不同运行产物。
