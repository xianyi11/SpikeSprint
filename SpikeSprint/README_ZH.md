# SpikeSprint 紧急避险应用 benchmark

本目录把 `/home/kang_you/AsyncT` 的 QANN→integer-QANN→integer-SNN 转换流程，与
`/home/kang_you/binary_neuron/bgemm_bench` 的 S11.1 W4A2 CUDA Graph runtime 接到同一套
应用协议中。目前覆盖三项任务：Nexar 碰撞预警、NearCollision TTC 回归和 ViTFly 无人机避障。

## 核心实验协议

```mermaid
flowchart LR
    D[真实应用数据] --> Q[六级 AsyncT fake-QANN QAT]
    Q --> IQ[integer-QANN]
    IQ --> IS[integer-SNN]
    Q --> B[T1 bias allocation BPTT]
    Q --> W[W4 权重打包]
    B --> R[S11.1 W4A2 CUDA Graph]
    W --> R
    R --> T1[T1 立即响应]
    R --> T2[T2 修正]
    R --> TM[Tmax 最终结果]
```

- Stage 3 只允许由 Stage 2 integer-QANN 转换，输入只在 `t=0` 注入，之后输入为零。
- QANN 与 SNN 使用相同 768 维视觉接口、相同任务 head、相同预处理与数据划分。
- 每个新视觉帧重置 SNN；视频历史由任务层缓存的 `Tmax` 特征承担。
- 延迟采用 RTX 4090、batch=1、CUDA event；SNN 的 T1→Tmax 是同一次请求的物理增量执行，不重算前缀。

## 一键完整流程

以 ViTFly 为例：

```bash
cd /home/kang_you/binary_neuron
SPIKESPRINT_PYTHON=/home/kang_you/anaconda3/envs/SNN/bin/python \
  SpikeSprint/scripts/run_task_pipeline.sh \
  vitfly \
  SpikeSprint/applications/uav_obstacle/configs/qann_qat.yaml \
  SpikeSprint/results/full/vitfly \
  cuda:0
```

脚本依次执行：QANN QAT、三阶段整数转换、T1 bias allocation、AsyncT 语义质量评估、
实际 S11.1 graph 质量评估、batch=1 延迟评估。完整训练不会使用 `results/smoke` 中的产物。

## 三项任务配置

| 任务 | 配置 | 输入与任务 head |
|---|---|---|
| Nexar | `applications/autonomous_driving/configs/qann_qat.yaml` | 8 FPS、16 帧、TemporalConv、碰撞风险 |
| NearCollision | `applications/robot_collision/configs/qann_qat.yaml` | 6 帧、TemporalConv、TTC 回归 |
| ViTFly | `applications/uav_obstacle/configs/qann_qat.yaml` | 深度图复制为 3 通道、LSTM 控制 head、三维速度 |

## 结果文件

- `quality/predictions.jsonl`：AsyncT QANN/SNN 每个 timestep 的预测。
- `deployed_quality/predictions.jsonl`：实际 W4 QANN 与 S11.1 graph 的预测。
- `deployment/latency.json`：QANN 与 T1…Tmax 的 p50/p95/p99。
- `deployment/latency.csv`：同一次运行中每个真实样本的逐 timestep CUDA 延迟。
- `integer/conversion-manifest.json`：三个 checkpoint 的来源链、整数结构和输入契约。

重新生成当前结果图：

```bash
PYTHONPATH=SpikeSprint /home/kang_you/anaconda3/envs/SNN/bin/python \
  SpikeSprint/tools/visualize_results.py
```

## 当前外部前置条件

NearCollision 与 ViTFly 原始下载可以用固定校验清单复核：

```bash
cd /home/kang_you/binary_neuron/SpikeSprint
sha256sum -c docs/DATASET_CHECKSUMS.sha256
```

- BADAS 权重仓库是 gated Hugging Face 模型；必须先获得访问权并执行 `huggingface-cli login`。
- NearCollision 官方公开 Drive 目前只有测试 HDF5 与发布权重，没有训练脚本所引用的
  `6ImageTraind2.h5`。不能用测试集代替训练集；取得作者训练集后再启动 controlled QANN 训练。
- 当前主机为 Ubuntu 24.04，未安装 ROS Noetic/catkin。ViTFly 的离线训练和推理可运行；
  Flightmare 闭环必须在独立 Ubuntu 20.04 + ROS Noetic 环境执行。

正式全验证集精度、P3 W4A4 强基线与 accuracy--latency 结果见
`docs/SPIKESPRINT_FULL_TASK_ACCURACY_P3_BENCHMARK_ZH.md`；实现历史、reference 与 smoke 边界见
`docs/SPIKESPRINT_APPLICATION_BENCHMARK_IMPLEMENTATION_ZH.md`。
