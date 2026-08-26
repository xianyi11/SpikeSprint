# Binary Neuron 中文代码导读

> 阅读对象：第一次接触本项目、了解 PyTorch 但不熟悉 SNN 或 CUDA 内核的读者  
> 代码快照：远程仓库 `/home/kang_you/binary_neuron`，提交 `76c6e01`  
> 整理日期：2026-08-04

## 1. 一句话认识这个项目

Binary Neuron 的目标是：**利用 NVIDIA GPU 的低比特 Tensor Core，加速量化脉冲神经网络（SNN）中的 Transformer 推理，并让模型在每个时间步都能给出一个可用答案。**

它主要研究 ViT-B/16 模型。模型不是一次性算完，而是分成多个 timestep（也叫 wave）逐步修正结果：

- 第 1 个时间步先快速给出初步分类结果；
- 后续时间步继续累积脉冲和神经元状态，提高精度；
- 理想情况下，最终结果收敛到对应量化神经网络（QANN）的结果。

这种“算到哪一步就能看到哪一步结果”的方式，叫作 **elastic inference** 或 **anytime inference**。

## 2. 先理解几个关键词

### QANN 和 SNN

- **QANN**：Quantized Artificial Neural Network，量化人工神经网络。它是本项目的精度和速度基线，一次前向推理直接得到结果。
- **SNN**：Spiking Neural Network，脉冲神经网络。它按多个时间步运行，每一步只处理本轮新增的脉冲，并维护跨时间步的状态。

### W4A2 和 W5A2

- **W4/W5**：Linear 层权重分别量化为有符号 4 bit 或 5 bit。
- **A2**：每个时间步的激活是三值脉冲 `{-1, 0, +1}`，用正、负两个二进制平面表示。
- 当前主要发布候选是 **W4A2**；W5A2 保留为精度较高的参考配置。

不要把代码中的历史名称 `native_w5a1` 理解成真正的 A1。它只是兼容旧实验名称，实际语义仍然是 W5A2。

### ST-BIF 神经元

ST-BIF 神经元维护两类状态：

- `V`：类似“膜电位”，累积本轮输入；
- `tracer`：记录已经发放的脉冲数量或量化位置。

当状态越过阈值时，神经元发出 `+1` 或 `-1` 脉冲，并进行软复位。每个时间步的输出因此是一个“增量”，最终 logits 是各时间步输出的累加。

### AW 和 AA

- **AW（Activation × Weight）**：动态激活乘固定权重，例如 Transformer 中的 `qkv`、`proj`、`fc1`、`fc2`。
- **AA（Activation × Activation）**：两个动态激活相乘，例如注意力中的 `QKᵀ` 和 `AV`。

本项目对这两类计算使用不同的 CUDA 路径：AW 主要使用二进制 BMMA，AA 可使用 DP4A 或 IMMA。

## 3. 项目当前处于什么阶段

当前仓库已经具备：

- W4A2/W5A2 的 PyTorch 参考与原生 CUDA 推理路径；
- 二进制 Tensor Core GEMM（BGEMM）基准；
- ST-BIF、AW、AA、权重位平面、正负脉冲打包等原型；
- 多种推理后端的统一 Python 调度；
- 固定时间步 CUDA Graph 捕获和重放；
- 精度、延迟、稀疏度、数值语义和守恒性质的测试及实验数据。

但它仍然是研究和部署原型，尚未成为完整产品。`REPO_PLAN.md` 中描述的 `libbnrt`、稳定 C ABI、`.bnmodel` 模型格式和通用 Session API，大部分是后续目标，不要把它们当作当前已经存在的代码。

## 4. 代码目录怎么读

```text
binary_neuron/
├── REPO_PLAN.md                 # 产品目标、架构设想、里程碑和已知阻塞项
└── bgemm_bench/
    ├── README.md                # 当前实验栈最重要的总说明
    ├── deploy_runtime.py        # 推理后端调度中心
    ├── cuda_graph_inference.py  # 固定 horizon 的 CUDA Graph 捕获与重放
    ├── spike_quan_layer.py      # ST-BIF、量化、注意力等 PyTorch 参考实现
    ├── locc.py                  # 电荷守恒、终态和 drain 诊断
    ├── src/                     # 独立 CUDA 基准和算子原型
    ├── torch_extension/         # 可被 PyTorch 调用的 C++/CUDA 原生算子
    ├── scripts/                 # 评测、benchmark、诊断、合并和画图脚本
    ├── tests/                   # 单元测试与集成测试
    ├── docs/                    # 各专项实验和设计文档
    └── results/                 # JSON、CSV、图和已保留的实验结果
```

### 最关键的几个文件

#### `deploy_runtime.py`

这是部署路径的“交通指挥中心”。`DeployRuntime` 根据配置决定每个算子走哪条路径：

- 普通 PyTorch dense；
- PyTorch sparse；
- P/N 位打包后再还原的传输参考；
- 真正的 W4A2/W5A2 CUDA Tensor Core 扩展；
- AA 的 cumulative、incremental 或 IMMA 路径。

它还记录计数器，用来证明实验确实执行了稀疏转换、位打包或原生算子，而不是悄悄回退到 dense。

主要接口是：

- `linear()`：执行 AW Linear；
- `spike()`：处理脉冲表示或 P/N 打包边界；
- `qk()`：计算注意力的 `QKᵀ` 增量；
- `av()`：计算 `Attention × V` 增量。

原生后端失败时不会静默切换为 dense，这能防止性能结果被错误回退污染。

#### `cuda_graph_inference.py`

`FixedHorizonCUDAGraph` 把固定时间步数的完整 SNN 请求捕获为 CUDA Graph：

1. 把输入复制到固定地址；
2. 重置 SNN 状态；
3. 静态展开 `T` 个 timestep；
4. 保存每个 timestep 的累计 logits；
5. 对最后一步执行 `argmax`。

捕获前会预热扩展、权重缓存和 workspace。捕获期间如果又发生显存分配或 cache miss，代码会直接报错。这样 CUDA Graph 重放的计时更可信。

#### `spike_quan_layer.py`

这是最大的 Python 文件，包含研究参考实现和很多历史功能。主要内容包括：

- ST-BIF 的单步、多步实现；
- 量化器 `MyQuan`；
- SNN/QANN 注意力；
- DyHT、LayerNorm、Linear、Conv 等模块；
- 稀疏、Triton 和流式注意力实验代码。

它适合用来确认神经元和模型语义，但不适合作为初学者的第一入口。建议先看 `deploy_runtime.py`，再按类名定位这里的对应参考实现。

#### `src/main.cu` 与 `src/bmma.cuh`

这部分是独立 BGEMM benchmark：

- 生成 binary 或 ternary 激活；
- 构造 random 或 colblock 稀疏模式；
- 对比 cuBLAS FP16、cuBLAS INT8、cuSPARSE 和自定义 b1 Tensor Core 内核；
- 测量中位延迟和有效 TOPS；
- 用参考结果检查自定义 BGEMM 的正确性。

自定义内核使用 `mma.sync.m16n8k256.b1.b1.and.popc`。三值激活会拆成 P/N 两个平面，计算形式可理解为：

```text
结果 = popcount(P AND W) - popcount(N AND W)
```

W4 或 W5 权重再拆成多个二进制位平面，并按照各位权重组合回整数点积。

#### `torch_extension/`

这里把 CUDA 内核包装成 PyTorch 可调用算子。主要公开接口包括：

- `pack_w4()`、`pack_w5()`：离线打包量化权重；
- `pack_a2()`：把三值激活打成 P/N 平面；
- `w4a2_linear()`、`w5a2_linear()`：执行原生低比特 Linear；
- `*_packed`、`*_with_stats`：使用已打包输入或返回稀疏统计。

扩展采用懒编译：第一次调用相关接口时才构建。编译或运行失败会暴露给调用者，不提供隐藏的 dense fallback。

## 5. 一次 SNN 推理是怎么流动的

```text
输入图像
   │
   ├─ 重置 V、tracer、Q/K/V 和注意力累计状态
   │
   └─ 对 timestep = 0 ... T-1：
        │
        ├─ ST-BIF：把当前增量变成 {-1,0,+1} 脉冲
        ├─ AW：QKV Linear（W4/W5 × A2）
        ├─ AA：QKᵀ，再计算 Attention × V
        ├─ AW：投影层 proj
        ├─ 残差、归一化
        ├─ AW：MLP 的 fc1、fc2
        ├─ 更新各层神经元状态
        └─ 输出本 timestep 的 logits 增量

累计 logits[t] = 累计 logits[t-1] + 本轮 logits 增量
```

因此，T1 的答案很快但精度较低；随着时间步增加，累计 logits 通常逐渐接近 QANN。

固定 horizon 的运行可以再被 CUDA Graph 捕获，减少 Python 调度和大量小 kernel launch 的开销。

## 6. 五种实验配置

| 配置 | 含义 | 主要用途 |
|---|---|---|
| `qann_dense` | dense QANN | 单次推理基线 |
| `snn_dense` | dense PyTorch SNN | 正确性参考 |
| `snn_sparse` | PyTorch 稀疏计算 | 判断稀疏是否值得 |
| `snn_bitpack` | SNN + P/N 位打包 | 验证打包传输或原生 BMMA |
| `snn_sparse_bitpack` | 稀疏 + 位打包 | 组合路径实验 |

“bitpack”这个名称要结合 `bitpack_backend` 理解：

- `transport` 只是打包后又解包，用于测量传输语义和开销；
- `native_w4a2`/`native_w5a2` 才是真正执行位打包 Tensor Core 计算。

随机稀疏并不一定能带来加速。位打包 dense 内核本身通过 AND + popcount 处理零值，随机零通常无法让整个 Tensor Core tile 跳过；稀疏转换的额外开销反而可能更大。只有出现合适的块结构，或在固定 CUDA Graph 路径中收益超过调度成本时，稀疏才可能有价值。

## 7. 已记录的代表性结果

以下是仓库文档中保留的 RTX 4090、W4A2 实验结果，用于理解项目进展，不应直接推广到其他 GPU、batch 或模型：

- 50K ImageNet：W4 QANN Top-1 为 76.902%；
- SNN Top-1：T1 为 36.262%，T6 为 77.220%，T8 为 77.112%；
- eager bitpack：T1 约 9.328 ms，T8 累计约 60.051 ms；
- dense W4 QANN：约 10.264 ms；
- CUDA Graph bitpack：T1/T8 约 2.0248/16.4345 ms；
- CUDA Graph combined：T1/T8 约 1.7992/15.5425 ms。

结果说明：第一步 SNN 可以很快给出初步答案，后续步骤换取更高精度；CUDA Graph 对减少调度开销非常重要。

## 8. 如何构建和做最小验证

环境大致需要：

- Linux；
- NVIDIA Ampere 或更新架构，代码要求 `sm_80+`；
- CUDA Toolkit 和 `nvcc`；
- 支持 CUDA 的 PyTorch；
- cuBLAS、cuSPARSE；
- cuSPARSELt 仅在可选的 2:4 路径中需要。

默认构建目标是 RTX 4090 对应的 `sm_89`：

```bash
cd /home/kang_you/binary_neuron/bgemm_bench
make
./bgemm_bench --selftest
```

运行一个小型 benchmark：

```bash
./bgemm_bench \
  --M 4096 --N 4096 --K 4096 \
  --act ternary \
  --pattern random \
  --sparsity 0.90 \
  --reps 50 \
  --csv results/example.csv
```

运行 Python 回归测试：

```bash
cd /home/kang_you/binary_neuron/bgemm_bench
python -m pytest -q
```

评测脚本较多，运行完整 ImageNet 或 deploy frontier 前，先查看帮助和对应专项文档：

```bash
python scripts/eval_qann.py --help
python scripts/eval_snn_timesteps.py --help
python scripts/benchmark_deploy_frontier.py --help
python scripts/benchmark_cuda_graph_inference.py --help
```

完整评测依赖 checkpoint、ImageNet 路径和特定 GPU 环境，不建议在不了解参数时直接执行。

## 9. 当前最重要的限制

### 数值合同还需要统一

native 内核采用“精确整数点积，最后再乘 FP32 scale 和加 bias”；dense 参考常采用“先反量化权重，再做 FP32 GEMM”。两种运算顺序可能在 ST-BIF 严格阈值附近落到不同一侧，差异会从某个 timestep 开始向后传播。

这不是简单加一个 epsilon 就能正确修复的问题，因为 epsilon 会改变神经元语义。发布前需要选定唯一的数值合同，并让所有后端都对它进行验证。

### 还不是通用推理库

当前主要支持特定 ViT-B/16、W4A2/W5A2、单 GPU 推理场景。稳定 C ABI、通用模型文件、独立 Session、更多 GPU 架构和通用 shape 支持仍在规划中。

### 实验结果必须看清计时边界

不同结果可能是：

- 只测一个 CUDA kernel；
- 包含打包但不包含模型；
- eager 全模型；
- 固定 horizon CUDA Graph replay；
- 精度评测或小样本语义验证。

比较数字前应阅读结果 JSON 和对应文档，确认是否包含 reset、打包、状态更新、同步和 graph capture。

## 10. 推荐阅读顺序

1. `bgemm_bench/README.md`：先建立整体认识；
2. 本文档：理解模块和数据流；
3. `deploy_runtime.py`：理解后端如何被选择；
4. `torch_extension/README.md`：理解 W4/W5 × A2 原生算子；
5. `cuda_graph_inference.py`：理解固定 horizon 加速；
6. `src/main.cu`、`src/bmma.cuh`：深入 BGEMM CUDA 实现；
7. `spike_quan_layer.py`：按需要查 ST-BIF、注意力和量化参考；
8. `docs/DENSE_BITPACK_SEMANTIC_AUDIT.md`：理解当前最关键的数值问题；
9. `REPO_PLAN.md`：最后再看产品化目标和路线图。

## 11. 最简总结

可以把 Binary Neuron 看成三层：

1. **语义层**：PyTorch 实现量化、ST-BIF、注意力和逐 timestep 推理；
2. **加速层**：CUDA/PyTorch 扩展用 BMMA、IMMA、P/N 位平面和 CUDA Graph 降低计算与调度成本；
3. **证据层**：测试、诊断脚本和结果文件验证精度、速度、状态正确性及计时边界。

项目已经证明 W4A2 SNN 的首个答案能够很快产生，并完成了较完整的原型验证。下一阶段的核心不是继续堆更多孤立 kernel，而是统一数值语义、固定产品接口，并把现有原型整理成可复用的推理运行时。
