# SNN S5：AA / After-Attention 专项优化记录

## 1. 结论

S5 是以 S4.3 为唯一基线的 AA 专项版本。最终默认配置为：

```text
S5 mode 8
  = FP32 reciprocal 预计算
  + FP16 voltage
  + INT8 after-attention tracer
  + deploy-only auxiliary workspace 删除
```

在同一进程、同一张 RTX 4090、相同 CUDA Graph 和相同 FP16 输入下，
S5 相对 S4.3 的正式结果为：

| 项目 | S4.3 | S5 | S5 收益 |
|---|---:|---:|---:|
| T1 latency | 0.552626 ms | **0.547433 ms** | **5.193 us，0.94%** |
| T4 latency | 2.500803 ms | **2.479100 ms** | **21.702 us，0.87%** |
| T8 latency | 5.123806 ms | **5.080560 ms** | **43.246 us，0.84%** |
| early-exit mean | 3.268090 ms | **3.240699 ms** | **27.391 us，0.84%** |
| T8 Top-1，N=1000 | 78.4% | **78.4%** | 0.0 pp |
| early-exit Top-1，N=500 | 76.8% | **76.8%** | 0.0 pp |

固定 1,000 张 ImageNet 子集上，T1--T8 的 logits、预测和 Top-1 曲线
全部一致；early-exit 的预测、退出 timestep 和退出直方图也全部一致。

需要强调：reciprocal 把 `division` 改为 `multiply`，理论上改变浮点舍入
合同。当前结果证明它在这 1,000 张样本的完整 T1--T8 轨迹上没有产生任何
可见数值差异，但不能用来替代 ImageNet 50K 的正式验证。

## 2. S4.3 的 AA 路径

一个 block、一个 timestep 的 fused AA kernel 完成：

```text
Q_state @ K_state^T
  -> attention neuron / attention tracer
  -> attention_state @ V_state
  -> AV_current - AV_previous
  -> after-attention ST-BIF
  -> projection 输入 P/N bit-plane pack
```

after-attention 的 S4.3 递归为：

```text
scaled_t      = float(AV_current_t - AV_previous_t) * output_scale
normalized_t  = scaled_t / threshold
accumulated_t = voltage_(t-1) + normalized_t
code_t        = threshold_and_saturation(accumulated_t, tracer_(t-1))
voltage_t     = accumulated_t - code_t
tracer_t      = tracer_(t-1) + code_t
```

S4.3 已经包含以下优化，因此不能再次记到 S5：

- QK、attention neuron、AV、after-attention 和 pack 单 launch 融合；
- 8 个 warp 协同执行 epilogue；
- 4 组独立 state load 的 two-phase ILP 调度；
- deploy 路径不写 score、attention frame、AV delta 和 scaled AV delta；
- FP16 voltage、FP16 tracer 和 FP16 transformer state；
- QKV state 由前级 producer 预更新，AA 不再单独发 state-update kernel。

S5 没有减少 QK/AV 矩阵乘次数，没有减少 block 或 timestep，也没有改变
CUDA Graph 与 early-exit 控制流。

主要实现文件：

- [imma_aa_kernel.cu](../torch_extension/imma_aa_kernel.cu)
- [imma_aa.py](../torch_extension/imma_aa.py)
- [stbif_pack.py](../torch_extension/stbif_pack.py)
- [deploy_runtime.py](../deploy_runtime.py)
- [eval_snn_timesteps.py](../scripts/eval_snn_timesteps.py)

## 3. 最终保留的优化

### 3.1 预计算 reciprocal

S4.3 的每个有效 AV 元素执行：

```cpp
normalized = __fdiv_rn(scaled, after_attn_threshold);
```

S5 在 host 端对每层只计算一次：

```cpp
after_attn_reciprocal = 1.0f / float(after_attn_threshold);
```

kernel 内改为：

```cpp
normalized = __fmul_rn(scaled, after_attn_reciprocal);
```

这项优化的来源不是减少内存流量，而是：

1. 删除每个有效元素的一次 FP32 division；
2. 缩短 `delta -> scaled -> normalized -> code -> state store` 依赖链；
3. 当前编译结果中 register 从 48 降到 40；
4. shared memory 保持 12,032 bytes，CTA 与 QK/AV Tensor Core 数量不变。

最终二进制的资源用量：

| kernel | registers/thread | shared/CTA |
|---|---:|---:|
| S4.3 FP16 tracer + division | 48 | 12,032 B |
| S5 INT8 tracer + reciprocal | **40** | 12,032 B |

### 3.2 INT8 tracer

after-attention tracer 的范围固定为：

```text
[-2, 2]
```

它始终是整数，所以由 FP16 改为 INT8 不丢信息。全网络 12 个 block 的
tracer 容量由：

```text
12 * 12 * 197 * 64 * 2 bytes = 3,631,104 bytes
```

降为：

```text
12 * 12 * 197 * 64 * 1 byte = 1,815,552 bytes
```

节省 **1,815,552 bytes**。

INT8 tracer 单独没有测得 latency 收益：microbenchmark 为
64.512 us，对照为 64.416 us。它进入 S5 的原因是：

- 数值严格等价；
- 减少 1.82 MB 持久状态；
- 与 reciprocal 组合不退化；
- 正式 N=1000 的完整 logits 保持一致。

因此不能把 S5 的全部加速归因于 INT8。主要 latency 收益来自 reciprocal。

### 3.3 删除 deploy-only auxiliary allocation

S4.3 的 deploy kernel 已设置 `emit_auxiliary_outputs=False`，但仍分配：

- INT32 score；
- INT8 attention frame；
- INT32 AV delta；
- FP16 scaled AV delta。

S5 用 1-element dummy tensor 保持 ABI 和 CUDA Graph 固定地址，不再为这些
无消费者结果分配完整 tensor。该修改不减少 kernel 写流量，因为 S4.3
原本就已经禁止写回；它的收益是显存而不是直接 latency。

由正式 benchmark 的 runtime counter 得到：

| AA allocation counter | S4.3 | S5 | 减少 |
|---|---:|---:|---:|
| AA state | 44,568,576 B | 19,648,560 B | 24,920,016 B |
| AA output workspace | 16,481,808 B | 84 B | 16,481,724 B |
| after-attention/pack state+workspace | 15,313,536 B | 13,497,984 B | 1,815,552 B |
| **AA 相关合计** | **76,363,920 B** | **33,146,628 B** | **43,217,292 B** |

即 AA 相关 runtime allocation 减少约 **43.22 MB（41.21 MiB，56.6%）**。
这不是整个进程的 allocator 或 CUDA Graph pool 差值。

## 4. 全部优化轨迹

独立 microbenchmark 连续回放一个真实 ViT-B 几何 block 的 8 个 timestep。
所有模式在同一进程中交错执行，100 次 warmup、1,000 轮 CUDA Event
测量。输入形状为 `BH=12, N=197, D=64`。

| 模式 | 8-step median | 相对 AA0 | 结果 | 最终决定 |
|---|---:|---:|---|---|
| AA0：S4.3 kernel | 64.416 us | 基线 | exact | 对照 |
| AA1：整数 cutoff | 67.584 us | **慢 3.168 us** | exact | 回退 |
| AA1 + AA3 padding | 67.584 us | **慢 3.168 us** | exact | 回退 |
| AA1 + AA3 + INT8 tracer | 67.584 us | **慢 3.168 us** | exact | 回退 |
| AA3：只删 padding store | 64.512 us | 慢 0.096 us | exact | 无收益，回退 |
| AA4：只用 INT8 tracer | 64.512 us | 慢 0.096 us | exact | 只保留显存收益 |
| reciprocal only | 62.240 us | **快 2.176 us，3.38%** | exact | 保留 |
| reciprocal + INT8 tracer | **61.440 us** | **快 2.976 us，4.62%** | exact | **S5 默认** |
| AA4：32-bit AoS only | 65.536 us | **慢 1.120 us** | exact | 回退 |
| AoS + reciprocal | 61.440 us | 与 S5 持平 | exact | 因状态更大而回退 |
| AA5：direct cumulative | 67.584 us | **慢 3.168 us** | 内部状态不一致 | 回退 |

这里的 `exact` 指 microbenchmark 的：

- attention tracer；
- AV accumulator；
- FP16 voltage；
- tracer；
- projection P/N plane

逐元素或逐 bit 一致。

### 4.1 为什么整数 cutoff 反而更慢

预计算 cutoff 删除了逐元素 INT64 边界算术，但新增了 6 个 kernel 参数和
按 tracer 索引 cutoff 的路径。当前 QK/AV 与 state epilogue 的关键路径
并不由这些 INT64 指令主导，最终 kernel 慢约 4.9%。因此不能根据“少了
乘法”直接推断 wall time。

### 4.2 为什么 padding prune 没有收益

删掉的是 `197 x 197` 有效区之外的少量 persistent attention store。
shared `a_tile` 的 padding 仍必须清零，因为 AV WMMA 的 K 维使用 208。
剩余可删流量太小，无法改变 transaction 数与 kernel critical path。

### 4.3 为什么 INT8 单独没有加速

INT8 tracer 只把一条状态流从 2 bytes 缩为 1 byte：

- 地址计算与 load/store 指令仍存在；
- transaction granularity 不会按逻辑 byte 数同比缩小；
- previous AV、voltage、attention state、QK 和 AV 仍然存在；
- 该 kernel 的小 grid 与依赖链限制了隐藏 memory latency 的能力。

因此它减少显存容量，但单独不降低 duration。

### 4.4 为什么 AoS 是负优化

AoS 把：

```text
FP16 voltage + INT8 tracer
```

打包为一个 32-bit word。它减少了独立指令流，却把每元素状态从 3 bytes
重新扩大到 4 bytes，并增加 bit extract/insert 与 FP16 bit conversion。
AoS-only 慢 1.120 us；与 reciprocal 组合虽追平 mode 8，却使用更多状态
字节，因此不进入默认 S5。

### 4.5 为什么 direct cumulative 被否决

候选公式为：

```text
charge_t = 0.5 + AV_current_t * output_scale / threshold
residual = charge_t - tracer_(t-1)
```

它试图删除 `previous_av + voltage`。实数数学上成立，但不保留每一步 FP16
voltage store/load 的舍入。microbenchmark 中：

- `av_accumulator` 有 149,030 / 159,744 个元素不再更新；
- `voltage` 有 149,773 / 151,296 个元素不同；
- synthetic trace 的 P/N plane 暂时一致；
- kernel 仍比基线慢 3.168 us。

它既改变内部状态合同又没有加速，所以在进行 ImageNet 精度筛选之前就被
性能门槛否决。

## 5. 正式 T1--T8 延迟

协议：

- GPU：NVIDIA GeForce RTX 4090；
- PyTorch：2.4.0+cu121；
- CUDA 编译工具链：12.4；
- runner：`DeviceTailEarlyExitCUDAGraph`；
- S4.3/S5 同一进程、同一 GPU、逐轮交错顺序；
- FP16 输入，外部输入转换和 staging 不计时；
- captured ingress D2D 计时；
- 20 次 warmup，100 轮；
- 每个 horizon 强制执行到指定 timestep。

| Horizon | S4.3 | S5 | 节省 | reduction |
|---|---:|---:|---:|---:|
| T1 | 0.552626 ms | **0.547433 ms** | 5.193 us | 0.94% |
| T2 | 1.185839 ms | **1.177271 ms** | 8.568 us | 0.72% |
| T3 | 1.844079 ms | **1.829077 ms** | 15.002 us | 0.81% |
| T4 | 2.500803 ms | **2.479100 ms** | 21.702 us | 0.87% |
| T5 | 3.155904 ms | **3.130846 ms** | 25.057 us | 0.79% |
| T6 | 3.812542 ms | **3.780403 ms** | 32.139 us | 0.84% |
| T7 | 4.468860 ms | **4.430712 ms** | 38.148 us | 0.85% |
| T8 | 5.123806 ms | **5.080560 ms** | 43.246 us | 0.84% |

收益随 timestep 基本线性累积，说明它是所有 timestep 通用的 AA 优化，
不是 T1 特化或 early-exit 少算。

## 6. Kernel breakdown

Profiler 用于归因；端到端结论以上一节同进程交错 wall time 为准。

### 6.1 AA kernel

| Horizon | S4.3 AA | S5 AA | 节省 | AA reduction |
|---|---:|---:|---:|---:|
| T1 | 67.666 us | **61.650 us** | **6.016 us** | 8.89% |
| T4 | 510.448 us | **479.927 us** | **30.522 us** | 5.98% |
| T8 | 1,104.387 us | **1,041.799 us** | **62.588 us** | 5.67% |

初始化 T1 不读取旧 state，所以绝对收益小；稳态 timestep 会重复执行
division 与 state 访问，因此 T4/T8 的绝对收益继续累积。

### 6.2 完整类别 breakdown

#### T1

| 类别 | S4.3 | S5 | S4.3 - S5 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 222.100 us | 222.792 us | -0.692 us |
| fused FC1 | 106.001 us | 106.224 us | -0.223 us |
| **AA / after-attention** | 67.666 us | **61.650 us** | **6.016 us** |
| block DyHT | 68.331 us | 69.284 us | -0.953 us |
| QKV state | 26.563 us | 26.544 us | 0.018 us |
| patch GEMM | 7.852 us | 7.917 us | -0.065 us |
| head/copy/reduction/other | 22.877 us | 22.912 us | -0.035 us |

#### T4

| 类别 | S4.3 | S5 | S4.3 - S5 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 837.782 us | 839.973 us | -2.191 us |
| fused FC1 | 540.382 us | 537.093 us | 3.290 us |
| **AA / after-attention** | 510.448 us | **479.927 us** | **30.522 us** |
| block DyHT | 342.652 us | 347.238 us | -4.586 us |
| QKV state | 165.402 us | 162.911 us | 2.491 us |
| patch GEMM | 7.439 us | 7.395 us | 0.044 us |
| head/copy/reduction/other | 53.006 us | 53.101 us | -0.095 us |

#### T8

| 类别 | S4.3 | S5 | S4.3 - S5 |
|---|---:|---:|---:|
| 普通 W4A2 QKV/proj/FC2 | 1,676.789 us | 1,673.937 us | 2.852 us |
| fused FC1 | 1,117.206 us | 1,110.834 us | 6.372 us |
| **AA / after-attention** | 1,104.387 us | **1,041.799 us** | **62.588 us** |
| block DyHT | 716.411 us | 729.459 us | -13.048 us |
| QKV state | 352.415 us | 349.355 us | 3.061 us |
| patch GEMM | 7.435 us | 7.399 us | 0.036 us |
| head/copy/reduction/other | 94.995 us | 94.534 us | 0.461 us |

只有 AA 代码发生语义上的性能修改。其他类别的小幅变化是分开 profile
两套 graph 时的 GPU 频率、调度和 profiler 扰动，不能记为 S5 来源。
AA 节省大于最终 wall-time 节省也说明端到端不能把各 profiler 差值机械
相加。

## 7. 精度与 early-exit

固定分层 ImageNet 子集，`N=1000, seed=1701`：

| timestep | S4.3 Top-1 | S5 Top-1 | prediction agreement | max logit error |
|---|---:|---:|---:|---:|
| T1 | 36.4% | 36.4% | 100% | 0 |
| T2 | 59.6% | 59.6% | 100% | 0 |
| T3 | 72.7% | 72.7% | 100% | 0 |
| T4 | 77.7% | 77.7% | 100% | 0 |
| T5 | 78.0% | 78.0% | 100% | 0 |
| T6 | 78.4% | 78.4% | 100% | 0 |
| T7 | 78.4% | 78.4% | 100% | 0 |
| T8 | 78.4% | 78.4% | 100% | 0 |

沿用阈值 `3.341907501220703` 的 500 张独立 validation split：

| 指标 | S4.3 | S5 |
|---|---:|---:|
| mean latency | 3.268090 ms | **3.240699 ms** |
| median latency | 2.508039 ms | **2.488454 ms** |
| P90 latency | 5.138353 ms | **5.094908 ms** |
| Top-1 | 76.8% | 76.8% |
| 平均退出 timestep | 5.16 | 5.16 |
| prediction agreement | 100% | 100% |
| exit-timestep agreement | 100% | 100% |

S5 平均节省 27.391 us，所有 500 张样本的 paired delta 均为正。

## 8. 实现过程中出现的问题

### 8.1 CUDA 模板编译失败

加入不同 tracer dtype 与优化模板后，非 pack 的旧调用使用无类型
`nullptr`，CUDA 模板推导失败。旧 `.so` 仍可能被 Python cache 命中，
最初容易误判为“代码已经编译”。最终通过直接检查 ninja 输出，把
`nullptr` 改为显式类型指针并强制重新构建。

### 8.2 mode 与 dtype 验证错误

第一版把所有 `mode >= 3` 都当成 INT8 tracer，导致后续浮点 tracer
实验被错误拒绝。现改为显式 mode 集合，不再依赖数值大小隐式分类。

### 8.3 S5 没有完整继承 S4.3 FP16 contract

首个端到端 smoke 在 patch embedding 报错：

```text
Input type (Half) and bias type (float) should be the same
```

原因是 `deploy_runtime.py` 已识别 S5，但 `eval_snn_timesteps.py` 和两个
extension wrapper 仍只判断 `S4.3`。已把 S5 加入所有 S4.3 FP16 模型、
ingress、patch GEMM、state 和 W4A2 路径。

### 8.4 AoS 和 direct cumulative 均未达到门槛

AoS 逐 bit 正确但速度不优、容量更大；direct cumulative 改变内部状态且
更慢。两者保留为显式实验 mode，默认 S5 不启用。

### 8.5 测试 harness 的 pending frame

四 timestep integration test 首版没有消费上一 timestep 的 packed frame，
触发 runtime 的“禁止覆盖未消费 frame”保护。这不是 kernel 错误；测试在
每一步比较后显式消费 pending frame，随后通过。

### 8.6 NCU 硬件 counter

本机此前已确认 `RmProfilingAdminOnly=1`，普通用户不能采集完整 Nsight
Compute 硬件 counter。因此本报告没有虚构 DRAM/L2/scoreboard 指标；
性能来源使用 CUDA Event、CUDA Graph profiler、SASS resource usage 和
严格 A/B 共同确认。

## 9. 没有进入 S5 的后续方向

AA6 2-bit attention state 和 AA7 producer/consumer named-barrier overlap
没有进入默认 S5：

- AA6 会改变 QK epilogue 的 lane ownership、persistent layout 和 AV
  shared materialization，代码与回归风险显著高于当前 0.84% 端到端收益；
- AA7 的 4 个 AV producer warp 基本同步完成，理论 overlap 窗口很小，
  还会引入跨 warp 可见性与 barrier 风险；
- 当前 S5 已确认可用，继续把高风险原型混入同一版本会破坏清晰归因。

这两项应作为 S6 候选单独开发，并要求至少 3% AA kernel 或 1% 端到端
收益后才合入。

## 10. 复现

### 10.1 AA 消融

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_imma_aa_s5.py \
  --device cuda:0 \
  --warmup 100 \
  --rounds 1000 \
  --output \
  bgemm_bench/results/profiles/snn_s5_aa_ablation_final_gpu0_20260806.json
```

### 10.2 正式端到端

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s5.py \
  --device cuda:0 \
  --samples 1000 \
  --warmup 20 \
  --rounds 100 \
  --candidate-mode 8 \
  --early-exit-repeats 3 \
  --output bgemm_bench/results/snn_s4_3_s5_final_gpu0_20260806.json
```

### 10.3 测试

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  bgemm_bench/tests/test_imma_aa.py \
  bgemm_bench/tests/test_aa_output_pack_deploy_integration.py \
  bgemm_bench/tests/test_cuda_graph_inference.py \
  bgemm_bench/tests/test_native_qkv_stbif.py \
  bgemm_bench/tests/test_native_w4.py
```

结果：核心 CUDA/Graph 回归 **74 passed**；另行执行
`test_stbif_pack.py + test_snn_conversion.py` 为 **33 passed, 1 skipped**。

## 11. 结果文件

- [正式 S4.3 vs S5](../results/snn_s4_3_s5_final_gpu0_20260806.json)
- [AA 全消融](../results/profiles/snn_s5_aa_ablation_final_gpu0_20260806.json)
- [S4.3 T1 profile](../results/profiles/snn_s5_final_S4_3_t1_gpu0_20260806.json)
- [S5 T1 profile](../results/profiles/snn_s5_final_S5_t1_gpu0_20260806.json)
- [S4.3 T4 profile](../results/profiles/snn_s5_final_S4_3_t4_gpu0_20260806.json)
- [S5 T4 profile](../results/profiles/snn_s5_final_S5_t4_gpu0_20260806.json)
- [S4.3 T8 profile](../results/profiles/snn_s5_final_S4_3_t8_gpu0_20260806.json)
- [S5 T8 profile](../results/profiles/snn_s5_final_S5_t8_gpu0_20260806.json)

最终结论是：S5 的可确认 latency 来源是删除 after-attention 的逐元素
FP32 division；INT8 tracer 和 auxiliary elision 主要减少状态显存。
所有未达到速度或数值门槛的候选均没有进入默认路径。
