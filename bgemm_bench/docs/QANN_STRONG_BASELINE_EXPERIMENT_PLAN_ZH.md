# QANN 强基线与 SNN 公平对比实验计划

> 执行状态：P1 的 A0--A7 已完成并通过验收。native-INT4 三进程复测
> P1 为 0.771968 ms，相对 FP16 compile 的 0.925696 ms 加速 1.1991x；完整结果见
> `QANN_P1_BASELINE_REPORT_ZH.md`。

## 1. 实验目标

本计划建立两层 QANN baseline：

1. **主 baseline：同模型、同量化语义、充分优化的 W4A4 QANN。**
   这条路径与 SNN 共用 checkpoint、量化器和自定义低比特 kernel，最适合回答
   “某一项 SNN 设计究竟带来多少收益”，因此用于主要消融实验。
2. **外部强 baseline：TensorRT、TVM、BitBLAS 等 GPU 加速方案。**
   这组结果用于回答“与现有 GPU 部署框架相比是否仍有优势”，不代替第一层的
   因果消融。

实验最终必须同时给出三种视图：

- **等量化语义消融：** W4A4 QANN 与 SNN 逐项开关相同或对应的优化。
- **等精度比较：** QANN 约 76%--77% Top-1 对 SNN T4/T5，而不是只比较 SNN T1。
- **anytime frontier：** 展示 SNN T1--T8 的延迟和精度，T1 作为低精度早退点单独标注。

## 2. 为什么 W4A4 QANN 应该是主 baseline

`torch.compile` FP16 是重要的工程参考，但不是最适合解释 SNN 加速来源的消融对象。
它与 SNN 同时改变了计算位宽、数据格式、融合边界和运行时，因此无法把差值唯一归因
到某个 SNN 机制。

W4A4 QANN 更适合做主消融，因为它可以固定：

- 同一个 W4 checkpoint 和同一组 activation quantizer；
- 同样的 48 个 Transformer linear 和 12 组 QK/AV；
- 相同的 batch size、输入分辨率和输出 logits；
- 相同的手写 kernel 工程强度、静态 workspace 和 CUDA Graph 边界；
- 只改变 activation 表示、神经元状态、跨时间复用和融合方式。

FP16 `torch.compile` 仍应保留，但其角色是“成熟 PyTorch 编译器上限”，不是唯一的
QANN 主 baseline。

## 3. Baseline 分层

| 层级 | 配置 | 用途 | 是否进入主消融 |
|---|---|---|---|
| R0 | PyTorch eager FP16/FP32 | 历史参考和加速倍数起点 | 否 |
| R1 | `torch.compile(max-autotune)` FP16 | 当前成熟编译器参考 | 否，作为强控制组 |
| P0 | 当前 compiled W4A4 | 主 baseline 的起点 | 是 |
| P1 | 最终充分优化 W4A4 + 直接 CUDA Graph | 论文主 QANN baseline | 是 |
| E0 | TensorRT FP16 | 外部成熟部署参考 | 否 |
| E1 | TensorRT INT8 | TensorRT 原生量化上限 | 否 |
| E2 | TensorRT + 自定义 W4A4 plugin | 同一 W4A4 kernel 的 TensorRT 图优化效果 | 辅助消融 |
| E3 | TVM FP16/INT8 tuned | 外部编译器参考 | 否 |
| E4 | TVM + W4A4 external/TIR kernel | TVM 图调度与低比特 kernel 组合 | 辅助消融 |
| E5 | BitBLAS 或其他低比特 kernel | 线性层微基准和可替换后端 | 通过可行性门槛后再纳入 |

需要严格区分名称：

- TensorRT 10.13 的原生 INT4 是 **weight-only INT4**，激活和计算保持高精度，
  不能命名为 W4A4。真正的 W4A4 TensorRT 路径需要自定义 plugin，或其他明确支持
  A4 输入和 INT4 MMA 的后端。
- TensorRT INT8 可以作为很强的现实部署 baseline，但量化语义不同，应单列。
- TVM 和 BitBLAS 只有在执行清单证明激活确实以 A4 进入低比特计算后，才可标为
  W4A4；否则标为 W4A16/weight-only。

TensorRT 的量化类型限制见
[NVIDIA TensorRT quantized types](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)。
TVM 路线采用 Relax/TIR、MetaSchedule 或外部 kernel 接入，不能预设当前版本会自动
生成端到端 W4A4；相关编译接口见
[Apache TVM documentation](https://tvm.apache.org/docs/)。

## 4. “充分优化 W4A4 QANN”的验收定义

只有同时满足以下条件，P1 才可称为最终强 baseline：

1. 48 个 block linear 全部使用真实 signed W4A4 Tensor Core kernel，不能静默回退。
2. 权重离线打包；计时区间内不分配显存、不重新打包权重、不做 autotune。
3. activation quantize/pack 尽量进入 producer epilogue；所有无法消除的独立 pack
   必须在 operator inventory 中计数。
4. residual、DyHT、bias、requantize 等 pointwise 链尽量融合，不能仅优化 GEMM
   后仍保留大量 dense 中间张量往返。
5. QK/AV 使用当前模型的精确量化语义；若启用 native INT4 attention，必须单独通过
   logits、逐 block 输出和完整 ImageNet 精度验证。
6. 固定 shape、固定 workspace，并使用一次直接 CUDA Graph replay；SNN 和 QANN
   的 ingress、输出和 argmax 边界必须一致。
7. 报告实际 kernel 数、fallback 算子、输入输出 dtype、accumulator dtype 和
   epilogue，不允许只根据配置名推断执行精度。
8. 完整 ImageNet-1K 50K 验证通过；N=1000 只用于开发调试，不能作为最终精度。
9. 至少三个独立进程复测，延迟变异系数不高于 2%，并保存全部原始样本。

“充分优化”指满足执行合同并完成既定优化，不要求预先保证一定超过 FP16。若最终仍
慢于 compiled FP16，这本身也是可信结论，但必须能用 breakdown 解释剩余差距。

## 5. 主 baseline 消融阶梯

每一行只增加一个主要变量，并保存独立 JSON、kernel inventory 和准确率结果。

| 编号 | 配置 | 要回答的问题 | 当前状态 |
|---|---|---|---|
| A0 | compiled FP16 | 成熟 PyTorch 图优化有多快 | 完成：0.925696 ms |
| A1 | W4A4 linear only，关闭 outer/pipeline fusion | 只替换 GEMM 的净收益 | 完成：8.346064 ms |
| A2 | A1 + outer residual/DyHT fusion | pointwise 融合贡献多少 | 完成：9.161136 ms |
| A3 | A2 + producer-consumer A4 pipeline | 跨 linear 复用 packed activation 的贡献 | 完成：13.217280 ms |
| A4 | A3 + 直接固定 CUDA Graph executor | 去掉 eager/custom-op runtime 后的收益 | 完成：1.378304 ms |
| A5 | A4 + native signed-INT4 QK/AV attention | 标准 INT4 attention 融合的收益 | 完成：0.782720 ms |
| A6 | A5 + attention-output A4 producer fusion | 完整 W4A4 数据路径的收益 | 完成：0.770944 ms |
| A7 | 最优正确组合 | 最终 P1 强 baseline | 完成：0.771968 ms（三进程中位数） |

现有开关可支持主要因子实验：

```text
BGEMM_QANN_W4A4_FUSE_OUTER
BGEMM_QANN_W4A4_PIPELINE_PACK
BGEMM_QANN_W4A4_NATIVE_INT4_ATTN
BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK
BGEMM_QANN_W4A4_SINGLE_KERNEL
```

不能只比较 A0 与 A7。A1--A6 的逐级结果用于区分：

- W4A4 MMA 的收益；
- activation pack 和 dense materialization 的成本；
- residual/quantizer fusion 的收益；
- native INT4 attention 融合的收益；
- CUDA Graph host/runtime 的收益。

如果两个优化存在强交互，再补一个 2x2 实验。例如 pipeline pack 与 outer fusion
分别开/关，避免把组合收益错误分摊给最后加入的一项。

## 6. 当前 profile 给出的优化预算

同一 RTX 4090 上现有结果为：

| 路径 | wall time | GPU kernel/device time |
|---|---:|---:|
| SNN T1 direct CUDA Graph | 0.6707 ms | 663.6 us |
| compiled FP16 QANN | 0.9369 ms | 789.8 us |
| compiled W4A4 QANN | 1.0762 ms | 904.8 us |

当前 W4A4 的主要预算是：

| 类别 | 当前时间 | 第一阶段工程目标 |
|---|---:|---:|
| 48 个 W4A4 linear + pack | 627.8 us | 不高于 450 us |
| QK/AV attention | 85.4 us | 不高于 70 us |
| residual/quantizer pointwise | 135.8 us | 不高于 80 us |
| patch/head/其他 | 55.7 us | 不高于 60 us |
| GPU graph 合计 | 904.8 us | 不高于 700 us |
| 端到端 wall time | 1.0762 ms | 不高于 0.80 ms |

这些数字是**优化目标，不是预先成立的实验结论**。优先级为：

1. 降低 W4A4 pipeline 的 L1/L2 traffic 和 dense output materialization；
2. 减少当前 199 次 kernel launch；
3. 把 QK/AV 和相邻 quantizer 纳入低比特融合；
4. 最后再微调已经使用 INT4 MMA 的主体计算。

## 7. TensorRT 实验

### 7.1 必做配置

| 配置 | 精度合同 | 目的 |
|---|---|---|
| TRT-FP16 | 全图 FP16，记录 layer precision | 外部成熟 FP16 baseline |
| TRT-INT8-QDQ | 显式 Q/DQ、同一 calibration subset | 原生量化部署 baseline |
| TRT-INT4-WoQ | INT4 weight-only，FP16 activation/compute | 评估压缩权重收益，不能称 W4A4 |
| TRT-W4A4-Plugin | 48 linear 接现有 W4A4 plugin | 测试 TensorRT 图优化是否改善外围算子 |

实施步骤：

1. 导出语义等价的 ONNX，固定 opset、静态 batch=1 和 224x224 输入。
2. 逐层比较 PyTorch 与 ONNX Runtime CPU 输出，先解决导出语义问题。
3. 构建 FP16 engine，导出 layer-info JSON，检查所有 fallback。
4. 构建显式 INT8 Q/DQ engine，使用与 QANN activation scale 一致的校准集合。
5. 将现有 W4A4 linear 封装为 TensorRT dynamic plugin；先接单层，再接 48 层。
6. 用 `enqueueV3`、预分配 binding 和 CUDA Graph 测量，不包含 engine build 和 H2D。
7. 分别报告纯 TensorRT native 与 plugin 混合路径，不能合并为一个结果。

TensorRT attention 可先保留为 FP16/INT8 强基线；只有当 layer inventory 证明其使用
预期量化 kernel 时，才给出对应精度标签。

## 8. TVM 与其他低比特方案

### 8.1 TVM

本机当前未安装 TVM，因此先建立隔离环境，不修改现有 PyTorch 环境。实验分两步：

1. **TVM-FP16/INT8：** 导入静态 ONNX/Relax，使用 CUDA target 和 MetaSchedule
   调优全部固定 shape，得到框架级外部 baseline。
2. **TVM-W4A4：** 优先把现有 W4A4 CUDA kernel 作为 external function 接入 Relax；
   只有在 TIR 原生 int4 schedule 的单层结果更快且语义一致时，才替换该 kernel。

TVM 的价值主要是测试跨算子图调度，不应为了“使用 TVM”而先重写一个性能未知的
W4A4 kernel。

### 8.2 BitBLAS

本机已有 BitBLAS 0.1.0.post1，但是否适配本模型必须先过可行性门槛：

- A 和 W 都是 packed signed int4，而不是 FP16 activation + INT4 weight decode；
- 支持本模型的固定 M/N/K，特别是 batch=1、197 tokens 的小 M 场景；
- 支持 int32 accumulate、现有 per-channel weight scale、bias 和所需 epilogue；
- 单层端到端必须包含 A4 pack，不能只测已预打包 GEMM；
- 12 个代表 shape 的几何平均和总加权时间优于当前 kernel，才进入整图替换。

如果不满足第一项，只作为 W4A16/weight-only baseline，不用于 W4A4 主消融。

### 8.3 ONNX Runtime

当前环境的 ONNX Runtime 只有 CPU/Azure provider，没有 CUDA 或 TensorRT provider，
因此暂不作为独立 GPU baseline。后续若安装 TensorRT EP，它只作为 TensorRT 的
集成入口报告，不能与 TensorRT native engine 重复计算为两个独立算法 baseline。

## 9. 公平测量协议

### 9.1 固定条件

- GPU：同一张 RTX 4090；记录驱动、CUDA、时钟、功耗上限和温度。
- 输入：batch=1、`1x3x224x224`；吞吐实验的 batch=8/32 另表报告。
- checkpoint：同一个 W4 block-per-channel checkpoint。
- 数据：固定 ImageNet val 50K；开发时固定 seed=1701 的 N=1000 subset。
- 数值：关闭 TF32；记录 FP16/INT8/INT4 的 accumulator 和 scale 位置。
- runtime：静态 shape、resident input、预分配 output/workspace。
- 不计入：模型加载、编译、autotune、engine build、权重预打包和 calibration。
- 单独报告：首次构建时间、engine 大小、peak GPU memory。

### 9.2 统一延迟边界

主结果统一测量：

```text
resident GPU input
-> 必要的 graph 内 D2D ingress
-> 完整模型
-> logits
-> argmax
```

同时额外报告 forward-only，便于与历史数据连接。任何图只要排除了某一项，就不能与
包含该项的点画在同一条主曲线上。

每个配置执行：

- 预热至少 20 次；
- 每个独立进程测 100 次 CUDA Event；
- 至少 5 个独立进程或 3 组交错 A/B/A/B 测量；
- 报告 median、p10、p90、minimum、mean、stdev 和全部 samples；
- Nsight Systems 复核 graph duration，Torch profiler 统计分类时间；
- 对主要 kernel 使用 Nsight Compute 判断 Compute、L1/L2、DRAM 和 occupancy。

## 10. 正确性与性能门槛

### 10.1 正确性

每个新 backend 必须依次通过：

1. 单 kernel integer oracle；
2. 12 个代表 linear shape；
3. 单 block 中间输出；
4. 12 block logits；
5. N=1000 top-1/top-5 和 prediction agreement；
6. ImageNet 50K top-1/top-5。

同量化语义的 backend 应与 W4A4 PyTorch reference 保持相同 top-1，并报告
`max_abs_logit_diff`、`mean_abs_logit_diff` 和 prediction agreement。若因 rounding
规则不同造成精度变化，必须作为新的量化配置单列，不能继续视为纯性能消融。

### 10.2 性能

最终强 baseline 必须满足：

- 计时区间零 allocation；
- 无未声明 fallback；
- kernel inventory 与预期数量一致；
- 独立复测 CV 不高于 2%；
- 比当前 compiled W4A4 的 1.0762 ms 显著更快。

若达到不高于 0.80 ms，则说明 W4A4 数据路径已基本接近当前 SNN T1 的 GPU
执行预算；若仍高于 compiled FP16，则继续依据 breakdown 判断是 linear、attention
还是 runtime，而不是再根据 bit-width 猜测。

## 11. 最终比较表

论文/报告至少包含以下列：

| Backend | W/A | Attention | Runtime | Top-1 | wall median | GPU graph | kernels | peak memory |
|---|---|---|---|---:|---:|---:|---:|---:|
| PyTorch compile | W4/FP16 compute | FP16 | Inductor |  |  |  |  |  |
| QANN P1 | W4A4 | 明确标注 | direct Graph |  |  |  |  |  |
| TensorRT FP16 | FP16 | FP16 | TensorRT |  |  |  |  |  |
| TensorRT INT8 | INT8 | 明确标注 | TensorRT |  |  |  |  |  |
| TensorRT plugin | W4A4 | 明确标注 | TensorRT+plugin |  |  |  |  |  |
| TVM tuned | 明确标注 | 明确标注 | Relax/VM/AOT |  |  |  |  |  |
| SNN T1--T8 | W4A2/状态 | fused AA | direct Graph |  |  |  |  |  |

另做两张图：

1. **主图：** 所有 backend 的 accuracy-latency Pareto frontier。
2. **消融图：** A0--A7 的 stacked breakdown，显示 linear、attention、pointwise、
   runtime 的逐步变化。

## 12. 执行顺序与预计工作量

| 阶段 | 工作 | 预计时间 | 退出条件 |
|---|---|---:|---|
| Phase 0 | 冻结 checkpoint、数据、计时边界和 JSON schema | 1--2 天 | 三条现有路径可重复 |
| Phase 1 | 完成 A1--A3 开关消融和代表 shape 微基准 | 2--3 天 | 得到 pack/fusion 的独立贡献 |
| Phase 2 | 实现 A4 direct Graph，优化 A6 数据路径 | 5--8 天 | W4A4 显著优于 1.0762 ms |
| Phase 3 | 验证 A5 native signed-INT4 attention | 3--5 天 | 50K 精度和 attention breakdown 通过 |
| Phase 4 | TensorRT FP16/INT8/WoQ | 3--5 天 | engine inventory 与精度完整 |
| Phase 5 | TensorRT W4A4 plugin | 5--8 天 | 48 linear 接入且无 fallback |
| Phase 6 | TVM/BitBLAS 可行性与 tuned baseline | 5--10 天 | 通过门槛或记录明确否定结果 |
| Phase 7 | 全量复测、绘图和报告 | 2--4 天 | artifacts 可一键复现 |

优先顺序是 **Phase 0 -> 1 -> 2 -> 3**。只有先完成 P1，SNN 的核心消融结论才可靠；
外部框架基线随后补充论文的外部有效性。

## 13. 每次实验必须保存的 artifact

- 原始 latency samples JSON；
- 环境 manifest 和 GPU 状态；
- checkpoint hash、数据索引和 calibration 索引；
- 编译/engine 配置及缓存 key；
- operator/layer inventory 和实际 dtype；
- accuracy CSV/JSON；
- Nsight Systems report；
- 主要 kernel 的 Nsight Compute CSV；
- 最终汇总表和绘图输入 JSON。

现有分析和复现入口：

- [SNN T1 与 QANN breakdown](SNN_T1_QANN_BREAKDOWN_ZH.md)
- [QANN/SNN PyTorch 加速说明](QANN_SNN_PYTORCH_ACCELERATION_ZH.md)
- [W4A4 公平 benchmark](../scripts/benchmark_qann_w4a4_fair.py)
- [compiled QANN profiler](../scripts/profile_qann_compiled.py)
- [SNN stepwise CUDA Graph profiler](../scripts/profile_stepwise_cuda_graph.py)

## 14. 最终判定规则

实验结束后按以下顺序下结论：

1. **因果结论只来自 P0/P1 的 A1--A7 消融。**
2. **外部性能结论来自 TensorRT/TVM/BitBLAS 的最优正确配置。**
3. **T1 只用于 time-to-first-result/anytime 结论，不代替等精度比较。**
4. **主精度结论比较 QANN 与 SNN T4/T5；T1--T8 全部保留在 frontier。**
5. **任何 weight-only、混合 fallback 或不同 rounding 的结果都明确改名并单列。**

这样即使最终出现“TensorRT INT8 最快”“自定义 W4A4 最快”或“compiled FP16 仍最快”
中的任一种结果，实验仍能准确回答：SNN 的优势来自算法结构、低比特 kernel、融合，
还是运行时工程。
