# SpikeSprint 三项紧急避险 benchmark 实现与复现记录

> 本文保留工程实现历史。完整训练、P3 W4A4 强基线、全验证集精度和正式多轮延迟已经更新到
> `SPIKESPRINT_FULL_TASK_ACCURACY_P3_BENCHMARK_ZH.md`；下文的 `smoke` 限制只描述早期阶段。

## 1. 目标与结论

本实现不是把 SNN timestep 当成视频帧，而是在同一个视觉观测内部连续产生 T1、T2、…、Tmax。
因此应用可以先使用 T1 做紧急避险，再在同一帧预算允许时接收后续修正。代码已经在真实 ViTFly
和 Nexar 数据上贯通 QANN QAT、三阶段整数转换、T1 bias allocation、S11.1 CUDA Graph 与逐
timestep 输出。

`results/formal` 已包含 Nexar 和 ViTFly 的完整验证集部署精度以及 P3/S11.1 多轮延迟；
`results/smoke` 仍只用于工程链路检查，不能与正式结果混用。

## 2. 数据与上游模型

| benchmark | 已完成下载 | 已验证内容 | 尚缺内容 |
|---|---|---|---|
| Nexar | 2,844 个视频已完整下载；raw 保持不可变 | 1,500 个训练视频、固定分层 split、真实 16 帧窗口解码 | BADAS gated 权重需要用户 HF 授权 |
| NearCollision | 两个测试 HDF5、`6Image6s_027`、`SingleImage6s_047`、`vgg_on_voc800` | HDF5 schema、真实样本、发布 VGG 严格加载与全测试评估 | 上游没有公开 `6ImageTraind2.h5` |
| ViTFly | data.zip、三份 tar、5 个发布 checkpoint，均已解压 | 580 条轨迹、109,253 个可用训练/验证帧、ViT/ViT-LSTM 严格加载 | ROS/Flightmare 闭环系统环境 |

ViTFly 使用固定 seed 2027 按轨迹而不是按图片划分：训练 464 条轨迹、86,764 帧；验证 116 条
轨迹、22,489 帧。这样同一飞行轨迹不会同时出现在训练集和验证集。

Nexar 包含训练正/负视频各 750 个、public test 667 个和 private test 677 个。固定 seed 2027
按视频分层后，训练集为正/负各 600，验证集为正/负各 150，两个集合完全不相交。正视频的四个
训练窗口前两个采自 `t < time_of_alert`，后两个采自 `time_of_alert <= t <= event`；这样不会因
在约 40 秒视频上均匀稀疏采样而漏掉通常只有约 1 秒的危险区间。

## 3. 已完成的发布模型 reference

### 3.1 NearCollision 六帧 VGG

checkpoint：

```text
/home/kang_you/binary_neuron/SpikeSprint/data/nearcollision/raw/trained_models/6Image6s_027
```

在全部 1,038 个 `6ImageTest.h5` 样本上，严格加载无 missing/unexpected key：

| 指标 | 结果 |
|---|---:|
| TTC MAE | 0.7530 s |
| TTC RMSE | 1.0195 s |
| TTC < 1 s recall | 70.15% |
| TTC >= 1 s FPR | 3.37% |
| RTX 4090 batch=1 p50 | 4.623 ms |

原模型输出的是减去 HDF5 `Mean` 的 TTC，评估时按原仓库逻辑加回 `Mean=2.2997543582`。
结果文件：`results/robot_collision/published_vgg_reference.json`。

### 3.2 ViTFly 发布 ViT 与 ViT-LSTM

checkpoint：

```text
/home/kang_you/binary_neuron/SpikeSprint/third_party/vitfly/models/ViT_model.pth
/home/kang_you/binary_neuron/SpikeSprint/third_party/vitfly/models/ViTLSTM_model.pth
```

在全部 22,489 个验证帧上，使用上游原生 1×60×90 深度输入和 `velcmd / desired_vel` 目标：

| 模型 | 三维速度 MAE | 三维速度 RMSE | RTX 4090 batch=1 p50 |
|---|---:|---:|---:|
| 发布 ViT | 0.06200 | 0.14263 | 1.763 ms |
| 发布 ViT-LSTM | 0.05901 | 0.13771 | 1.828 ms |

ViT-LSTM 的 recurrent state 只在同一轨迹内连续传递，并在轨迹边界重置。结果文件：
`results/uav_obstacle/published_vit_reference.json` 和
`results/uav_obstacle/published_vitlstm_reference.json`。

## 4. AsyncT 三阶段转换

严格执行以下链路：

```text
Stage 1: application fake-QANN QAT
    ↓ prepare_vit_qann_integer_ready + residual scale alignment
Stage 2: integer-QANN
    ↓ 直接转换；禁止回到 fake-QANN
Stage 3: integer-SNN-from-integer-QANN
```

Stage 3 的 manifest 明确记录：

```text
stage3_conversion_source = stage2_integer_qann
no_float_middle_fallback = true
input_at_t0 = true
input_after_t0 = zeros
```

当前 smoke manifest 位于 `results/smoke/vitfly_integer/conversion-manifest.json` 和
`results/smoke/nexar_integer/conversion-manifest.json`。它们证明结构转换和 checkpoint 产出成功，
但固定 T=4 是应用 elastic inference 预算，不等同于 integer-QANN 的
until-silent 数值等价证明。若要报告整数等价性，必须额外给出 `MAX_STEPS`、`SILENT_STEPS`、实际
收敛步数和 fake/integer/SNN 质量；本报告没有把结构 smoke 冒充该结果。

## 5. S11.1 部署接入

S11.1 的底层 runtime family 是 `S7.5`，不是名为 `S10.3` 的 runtime variant。后者只是历史
benchmark harness 的逻辑标签。本实现显式设置 S7.5 family，并继承 S10.3、S10.4、S10.6、
S10.7、S11 和 S11.1 的已接受开关。

部署路径包含：

- 50 个 Linear 的 W4 per-output-channel MSE 量化与静态 weight pack；
- W4A2 Tensor Core QKV/projection/FC1/FC2；
- INT4 Tensor Core attention；
- QKV+ST-BIF、FC1+ST-BIF、projection endpoint 和跨 block FC2 endpoint fusion；
- T1→Tmax 的 stepwise CUDA Graph，首步 graph 内 reset，后续 step 保留状态且不重算前缀。

S11.1 只表示 183 个可部署 bias allocator。AsyncT integer-ready preparation 额外插入 39 个
allocator；它们在 bias BPTT 中被冻结并强制保持零。加载时若这 39 个值非零会直接报错，避免
训练后的语义被部署端静默丢弃。

当前 `DeployRuntime` 元数据仍将这些 native fusion 标记为 `release_eligible=false`。因此现有结果是
S11.1 研究实现的真实 CUDA Graph 数据，但正式论文运行前仍需完成全验证集逐输出对齐和多轮 ABBA
审计，不能仅凭 graph 可 replay 就宣称生产可部署。

## 6. 真实数据端到端 smoke

该 smoke 只执行 1 个 ViTFly QAT train batch、1 个 validation batch、1 个 T1 bias-allocation
train batch 和 1 个 validation batch。它用于验证反向传播、checkpoint、转换、真实数据和 CUDA
Graph 的接口，不代表收敛模型。

200 个真实 ViTFly 验证帧上的 batch=1 延迟：

| 输出 | p50 | p95 | 说明 |
|---|---:|---:|---|
| W4 QANN | 3.678 ms | 3.696 ms | 同一 768-D task head |
| S11.1 T1 | 0.738 ms | 0.750 ms | 首个可行动输出 |
| S11.1 T2 | 1.574 ms | 1.591 ms | 累计延迟 |
| S11.1 T3 | 2.387 ms | 2.407 ms | 累计延迟 |
| S11.1 T4 | 3.194 ms | 3.212 ms | 累计延迟 |

由 p50 计算，T1 相对 W4 QANN 提前 2.940 ms，响应时间约为 QANN 的 20.1%；T4 仍比 QANN
短约 0.484 ms。该结果包含 20 次无计时预热和 200 个真实样本，但任务 head 只做单 batch smoke
训练，且延迟尚未做多轮 ABBA，所以仍不能作为论文精度-延迟结果。聚合结果位于
`results/smoke/vitfly_deployment_latency.json`，逐样本结果位于
`results/smoke/vitfly_deployment_latency.csv`。

实际部署 graph 的 20 样本 quality smoke 位于
`results/smoke/vitfly_deployed_quality/summary.json`。W4 QANN 与 S11.1 T1–T4 均能产生有限输出，
但单步 QAT 的 RMSE 约 0.605，远未达到发布 ViT 的 0.143，故不能据此讨论精度-延迟 Pareto。

Nexar 也已在真实 16 帧窗口上完成 1 train batch + 1 validation batch 的 QAT、直接三阶段转换、
T1 bias allocation 和 20 个均衡 smoke 样本的实际 S11.1 graph 质量检查。初版 bias allocation
将 16 帧同时展开并保留四步 BPTT 图，峰值约 23.6 GiB，发生 OOM；修正后严格采用 streaming
语义：前 15 帧逐帧计算 Tmax 并 detach，只有当前帧保留 T1 allocator 梯度。修正后的单 batch
验证 loss 为 0.5708。20 样本的 AP/AUC 只用于接口验收，不能当作模型质量。

Nexar 的 20 次预热 + 200 个均衡真实窗口部署延迟如下；这里只计当前视觉观测的 backbone graph
和同一个 16 帧 TemporalConv head，历史 15 帧采用固定 shape cache，不重复计入视觉编码：

| 输出 | p50 | p95 | p99 |
|---|---:|---:|---:|
| W4 QANN | 3.510 ms | 3.528 ms | 3.553 ms |
| S11.1 T1 | 0.707 ms | 0.762 ms | 0.898 ms |
| S11.1 T2 | 1.473 ms | 1.556 ms | 1.870 ms |
| S11.1 T3 | 2.203 ms | 2.328 ms | 2.796 ms |
| S11.1 T4 | 2.922 ms | 3.060 ms | 3.718 ms |

T1 的 p50 比 QANN 提前 2.803 ms，约为 QANN 响应时间的 20.1%；T4 p50 仍短 0.588 ms。
不过 T4 p99 出现 3.718 ms 尾部抖动，略慢于 QANN p99，正式结果必须用多轮 ABBA 判断它是
系统噪声还是 stepwise host dispatch 的真实尾延迟。原始逐样本记录位于
`results/smoke/nexar_deployment_latency.csv`。

## 7. 三个任务的完整复现命令

### ViTFly

```bash
SpikeSprint/scripts/run_task_pipeline.sh \
  vitfly \
  SpikeSprint/applications/uav_obstacle/configs/qann_qat.yaml \
  SpikeSprint/results/full/vitfly cuda:0
```

### Nexar

固定 80/20 stratified split 已生成；`train_qann.py` 也会在 split 不存在时自动生成：

```bash
SpikeSprint/scripts/run_task_pipeline.sh \
  nexar \
  SpikeSprint/applications/autonomous_driving/configs/qann_qat.yaml \
  SpikeSprint/results/full/nexar cuda:0
```

BADAS 仅作为 task-quality reference，不进入 QANN/SNN 公平 runtime 对比。

### NearCollision

取得作者的训练 HDF5 后放到：

```text
/home/kang_you/binary_neuron/SpikeSprint/data/nearcollision/h5/6ImageTraind2.h5
```

然后运行：

```bash
SpikeSprint/scripts/run_task_pipeline.sh \
  nearcollision \
  SpikeSprint/applications/robot_collision/configs/qann_qat.yaml \
  SpikeSprint/results/full/nearcollision cuda:0
```

## 8. 正式论文结果的验收门槛

1. 完整 QAT 收敛并保存 train/validation history；禁止引用 `results/smoke`。
2. 报告 fake-QANN、integer-QANN、integer-SNN 的任务指标和转换 drop。
3. 另跑 until-silent 等价审计，并记录上限、静默判据与实际步数；elastic T=4 与该审计分开。
4. S11.1 deployed quality 必须使用 `evaluate_deployed_quality.py`，不能只报告未加速 wrapper。
5. 延迟至少 200 个真实样本、batch=1、输入 staging 不计时，报告 p50/p95/p99 和 GPU 型号。
6. Nexar 阈值只在 validation 校准，分别固定 recall=95% 与 FPR=1%，再计算 WLT。
7. ViTFly 离线 imitation 指标通过后，才进入独立 ROS Noetic 环境做碰撞率、完成率和控制周期。

## 9. 已验证命令

```bash
PYTHONPATH=SpikeSprint /home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q SpikeSprint/tests

CUDA_VISIBLE_DEVICES=6 PYTHONPATH=SpikeSprint \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  SpikeSprint/tools/evaluate_nearcollision_reference.py \
  --h5 SpikeSprint/data/nearcollision/h5/6ImageTest.h5 \
  --checkpoint SpikeSprint/data/nearcollision/raw/trained_models/6Image6s_027 \
  --output SpikeSprint/results/robot_collision/published_vgg_reference.json

CUDA_VISIBLE_DEVICES=6 PYTHONPATH=SpikeSprint \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  SpikeSprint/tools/evaluate_vitfly_reference.py \
  --data-root SpikeSprint/third_party/vitfly/training/datasets/data \
  --split-file SpikeSprint/data/vitfly/split.json \
  --checkpoint SpikeSprint/third_party/vitfly/models/ViT_model.pth \
  --output SpikeSprint/results/uav_obstacle/published_vit_reference.json

CUDA_VISIBLE_DEVICES=6 PYTHONPATH=SpikeSprint \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  SpikeSprint/tools/evaluate_vitfly_reference.py \
  --data-root SpikeSprint/third_party/vitfly/training/datasets/data \
  --split-file SpikeSprint/data/vitfly/split.json \
  --checkpoint SpikeSprint/third_party/vitfly/models/ViTLSTM_model.pth \
  --model-type vitlstm --batch-size 1 \
  --output SpikeSprint/results/uav_obstacle/published_vitlstm_reference.json
```

## 10. 当前未完成项与外部阻塞

- Nexar 和 ViTFly 的完整训练、P3 W4A4 部署精度、S11.1 T1--T4 精度与多轮延迟已经完成；
  结果与 checkpoint 见 `SPIKESPRINT_FULL_TASK_ACCURACY_P3_BENCHMARK_ZH.md`。本节不再以早期
  smoke 状态作为当前结论。
- Nexar 的严格 WLT/AP@0.5/1.0/1.5s 视频级协议以及 ViTFly Flightmare 闭环碰撞率仍未完成；
  当前正式结果分别是窗口级预警和完整 validation 的离线 imitation accuracy--latency。

- `nexar-ai/BADAS-Open` 返回 401：需要用户账户获得 gated 模型许可，代码无法绕过权限。
- NearCollision 发布 share 不含训练 HDF5：需要作者或用户提供，不能以测试集训练。
- ROS Noetic 不支持当前 Ubuntu 24.04 主环境：需要独立 Ubuntu 20.04/容器，并涉及系统级 ROS 安装。

后三项是外部资源或系统权限问题；其余离线数据、训练、转换、质量评估和 S11.1 部署代码均已落地。

## 11. 当前结果可视化

![SpikeSprint formal accuracy latency](../figures/spikesprint_formal_accuracy_latency.png)

上图是当前正式全验证集结果：QANN 为真实 P3 W4A4 INT4 Tensor Core 图，SNN 为 S11.1
T1--T4 累计输出；详细统计见正式报告。

![SpikeSprint elastic latency](../figures/spikesprint_elastic_latency_smoke.png)

这张旧图只展示早期真实部署延迟。它保留作工程历史，不能代替正式精度--延迟图。

![Published reference quality](../figures/published_reference_quality.png)

第二张图展示完整数据集上的上游发布模型复现，用于确认数据、预处理和任务指标，不与不同任务横向比较。
