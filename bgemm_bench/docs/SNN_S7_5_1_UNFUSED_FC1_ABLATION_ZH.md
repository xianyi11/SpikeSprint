# S7.5.1：解除 FC1 + ST-BIF fusion 的完整消融

## 1. 结论

S7.5.1 已经完成，并且功能上是正确的：它把 12 个 Transformer block
中的 fused FC1 全部改成

```text
ordinary S7.5 W4A2 FC1
    -> standalone FP16/INT8 ST-BIF + P/N pack
    -> ordinary S7.5 W4A2 FC2
```

所有 block、所有 T1--T8 都使用同一条路径，没有选择性调度。

结果表明，这个消融是明显的负优化：

- T1 从 `0.464014 ms` 增加到 `0.511914 ms`，慢 `10.32%`；
- T8 从 `4.439733 ms` 增加到 `4.998762 ms`，慢 `12.59%`；
- T1--T8 的最终 logits 全部 bit-exact，Top-1 完全一致；
- 因此延迟差异不是精度、dtype 或模型语义变化造成的，而是解除 fusion
  后的真实数据搬运和 launch 开销。

这个实验直接证明：当前 FC1 + ST-BIF + pack fusion 是有价值的，不能仅因为
ordinary linear 单独更快，就认为解除 fusion 会让整个 FC1 路径更快。

## 2. 版本定义

### 2.1 S7.5 baseline

S7.5 使用一个 CUDA kernel 完成：

```mermaid
flowchart LR
    A[上游 Packed A2 P/N] --> B[Fused W4A2 FC1]
    B --> C[FP16 scale + bias]
    C --> D[FP16 voltage / INT8 tracer ST-BIF]
    D --> E[fragment-major P/N]
    E --> F[W4A2 FC2]
```

FC1 的 FP16 中间 activation 只存在于 kernel 内的 shared memory/register，
不会写回 global memory。

### 2.2 S7.5.1 candidate

S7.5.1 使用两个 CUDA kernel 完成相同语义：

```mermaid
flowchart LR
    A[上游 Packed A2 P/N] --> B[ordinary S7.5 W4A2 FC1]
    B --> C[global FP16 hidden delta]
    C --> D[standalone FP16/INT8 ST-BIF]
    D --> E[fragment-major P/N pack]
    E --> F[ordinary S7.5 W4A2 FC2]
```

这里的 ordinary FC1 与 QKV/projection/FC2 使用同一个成熟 W4A2 linear
框架，包括：

- W4 weight-plane 完全展开；
- P/N 双 accumulator；
- K256 两级 pipeline；
- FP16 scale、bias 和输出；
- S7.5 四个 weight plane 复用同一个 A fragment；
- `M32 x N64` CTA。

## 3. 为什么逻辑名是 S7.5.1，但 runtime family 仍是 S7.5

代码中已有多处精确判断 `BGEMM_SNN_OPT_VARIANT == S7.5`。如果直接把环境变量
改成字符串 `S7.5.1`，会静默关闭 S7.4 shared transpose alias、S7.5
A-fragment reuse 等优化，消融就不再只改变 FC1 fusion。

因此本实验采用：

```text
论文/报告逻辑版本：S7.5.1
CUDA runtime family：S7.5
独立 feature flag：BGEMM_S7_5_1_UNFUSED_FC1=1
native_w4_fc1_stbif：false
```

这样 S7.5 与 S7.5.1 的唯一本质差异就是 FC1 是否与 ST-BIF/pack fusion。

## 4. Standalone ST-BIF 如何与 QKV 对齐

QKV 后的 ST-BIF 输出是 route-major INT8 code/cumulative，不能直接交给 FC2；
FC2 需要 fragment-major P/N。因此 S7.5.1 复用的是 QKV 的状态和算术语义，
但保留 FC2 所需的 P/N 输出布局。

具体对齐项为：

- input：FP16；
- voltage：FP16；
- tracer：INT8；
- 初始状态：`voltage = 0.5`、`tracer = 0`；
- reciprocal：先舍入成 FP16，再执行 half FMA；
- T1 和 steady 使用独立编译模板；
- FC1 neuron 的量化范围保持 `[0, 2]`；
- 正、负 spike 都保留，负 spike 是对历史正 spike 的 correction。

归一化 voltage 的更新为：

$$
U_t = \operatorname{fma}_{\mathrm{FP16}}\left(
\Delta Y_t,
\operatorname{round}_{\mathrm{FP16}}(1 / \theta),
V_t
\right)
$$

$$
S_t =
\begin{cases}
+1, & U_t \ge 1 \land T_t < q_{\max} \\
-1, & U_t < 0 \land T_t > q_{\min} \\
0, & \text{otherwise}
\end{cases}
$$

$$
V_{t+1} = \operatorname{round}_{\mathrm{FP16}}(U_t - S_t)
$$

$$
T_{t+1} = T_t + S_t
$$

随后用 warp ballot 直接产生正、负两个 bit-plane，并沿用原来的
`fragment_a_offset` 写成 FC2 可以直接读取的布局。

## 5. 修改内容

### 5.1 FP16/INT8 standalone producer

`torch_extension/stbif_pack_kernel.cu` 新增了专用 half kernel：

- FP16 input 和 voltage；
- INT8 tracer；
- FP16 reciprocal/FMA/compare/subtract；
- 编译期区分 init/steady、dense output 和 fine metadata；
- `emit_dense=false`、`emit_fine=false` 时，相应计算会在编译期删除；
- P/N fragment 格式与原 FP32 producer 完全一致。

原 FP32 路径保留，因此没有破坏旧测试或其他调用方。

### 5.2 Runtime dispatch

`deploy_runtime.py` 的 generic `native_stbif_step` 现在支持：

| input | voltage | tracer | 用途 |
|---|---|---|---|
| FP32 | FP32 | FP32 | 旧兼容路径 |
| FP16 | FP16 | INT8 | S7.5.1 FC1 neuron |

runtime metadata 会记录每个 producer 的 input/voltage/tracer dtype、阈值、
qrange 和输出布局。

### 5.3 模型调用链

模型原本已有正确的 de-fused fallback：

```python
hidden_delta = self.fc1(x_delta, timestep)
hidden_delta = self.activation_quant(hidden_delta, timestep)
return self.fc2(hidden_delta, timestep)
```

S7.5.1 关闭 `native_w4_fc1_stbif` 后直接进入这条路径，不需要复制一份模型
forward，也不会改变 bias-allocation 的 timestep 语义。

## 6. 静态工作量与数据流量

ViT-B FC1 的形状为：

$$
M = 197,\quad K = 768,\quad N = 3072
$$

### 6.1 新增的 dense handoff

单个 block、单个 timestep 的 FC1 FP16 输出大小为：

$$
197 \times 3072 \times 2
= 1{,}210{,}368\ \text{bytes}
= 1.1543\ \text{MiB}
$$

S7.5.1 必须先写、再由 standalone ST-BIF 读取，因此至少新增：

$$
2 \times 1{,}210{,}368
= 2{,}420{,}736\ \text{bytes/block/step}
$$

12 个 block 合计：

$$
12 \times 2{,}420{,}736
= 29{,}048{,}832\ \text{bytes/step}
= 27.7031\ \text{MiB/step}
$$

这是逻辑 global traffic；实际 DRAM traffic 取决于 L2 命中，不能把它全部等同于
DRAM 读取。

### 6.2 CTA 与 BMMA

| 路径 | launch | CTA | 说明 |
|---|---:|---:|---|
| S7.5 fused FC1 | 1 | 384 | 为了完整写出 padded P/N，覆盖 256 个 padded row |
| ordinary FC1 | 1 | 336 | dense output 不需要计算完全越界的最后一行 CTA |
| standalone ST-BIF/pack | 1 | 192 | `M16 x K256` producer grid |
| S7.5.1 合计 | 2 | 528 | ordinary FC1 + producer |

ordinary FC1 确实少做了 `12.5%` 的 padded BMMA，并恢复了普通 linear 的
K256 double buffer；但又增加 192 个 producer CTA、一次 launch 和 dense
global handoff，最终总成本更高。

## 7. 单算子正式 ABBA

协议：RTX 4090，同一物理 GPU；正反捕获顺序；warmup 20；200 rounds；
每个 CUDA Graph 100 次操作，每 round replay 10 次；最终取两个捕获顺序
median 的算术平均。

| phase | S7.5 fused | S7.5.1 de-fused | 增加 | slowdown |
|---|---:|---:|---:|---:|
| T1/init | 6.431416 us | 10.023936 us | +3.592520 us | 1.558589x |
| steady | 7.252992 us | 10.196376 us | +2.943384 us | 1.405817x |

S7.5.1 的 component timing 为：

| component | init | steady |
|---|---:|---:|
| ordinary FC1 linear | 5.214448 us | 5.214448 us |
| standalone ST-BIF/pack | 4.882328 us | 4.995584 us |
| 两者简单相加 | 10.096776 us | 10.210032 us |
| 同一个两-kernel graph 实测 | 10.023936 us | 10.196376 us |

component sum 与 composite 相差不到 `0.08 us`，说明 breakdown 是闭合的。

## 8. 端到端正式 ABBA

协议：

- RTX 4090，同一物理 GPU；
- S7.5 与 S7.5.1 在同一进程中比较；
- 正向、反向模型分配及捕获顺序；
- Device-Tail CUDA Graph fixed horizon T1--T8；
- ImageNet validation 子集 N=1000，seed=1701；
- warmup 20，timing rounds 300；
- 使用相同 quantized checkpoint 和 bias-allocation checkpoint；
- 表中数值为两个捕获顺序 median 的算术平均。

| horizon | S7.5 (ms) | S7.5.1 (ms) | 增加 (us) | slowdown |
|---:|---:|---:|---:|---:|
| T1 | 0.464014 | 0.511914 | +47.900 | 1.103229x |
| T2 | 1.021489 | 1.143175 | +121.686 | 1.119126x |
| T3 | 1.589870 | 1.786003 | +196.133 | 1.123364x |
| T4 | 2.160787 | 2.430258 | +269.471 | 1.124710x |
| T5 | 2.732181 | 3.074766 | +342.585 | 1.125389x |
| T6 | 3.300354 | 3.715583 | +415.229 | 1.125813x |
| T7 | 3.871046 | 4.358375 | +487.329 | 1.125891x |
| T8 | 4.439733 | 4.998762 | +559.030 | 1.125915x |

逐 timestep 新增成本为：

| step | 本 step 新增 latency |
|---:|---:|
| T1/init | +47.900 us |
| T2 | +73.786 us |
| T3 | +74.447 us |
| T4 | +73.338 us |
| T5 | +73.114 us |
| T6 | +72.643 us |
| T7 | +72.100 us |
| T8 | +71.701 us |

CUDA Graph 的每个 timestep 都精确增加 12 个 kernel node，正好对应 12 个
block 各增加一个 standalone ST-BIF/pack launch。

## 9. 精度与 dtype 验证

### 9.1 T1--T8 状态和 P/N

在真实 ViT-B `197 x 768 x 3072` FC1 形状上，逐 timestep 比较：

- positive plane：bit-exact；
- negative plane：bit-exact；
- FP16 voltage：bit-exact；
- INT8 tracer：bit-exact；
- 下游 FC2 output：bit-exact。

### 9.2 端到端 ImageNet-1k 子集

| timestep | S7.5 Top-1 | S7.5.1 Top-1 | logit max error | prediction agreement |
|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 0 | 100% |
| T2 | 75.0% | 75.0% | 0 | 100% |
| T3 | 76.2% | 76.2% | 0 | 100% |
| T4 | 77.9% | 77.9% | 0 | 100% |
| T5 | 77.6% | 77.6% | 0 | 100% |
| T6 | 78.0% | 78.0% | 0 | 100% |
| T7 | 78.6% | 78.6% | 0 | 100% |
| T8 | 78.0% | 78.0% | 0 | 100% |

network dtype audit 中，S7.5 和 S7.5.1 的 network FP32 element 都为 0；
仅 Device-Tail 控制面保留原有的 16 个 FP32 scalar，与网络计算无关。

## 10. 为什么端到端退化大于 hot-kernel microbenchmark

单算子 benchmark 反复使用同一组 FC1 weight、activation 和 state，L2 cache
非常热；端到端则依次执行 12 个不同 block，每个 block 有不同的 weight、输出和
state。因此端到端更真实地暴露了：

1. 每 step 额外约 `27.70 MiB` 的 dense FC1 logical handoff；
2. 12 个额外 kernel launch/node；
3. 12 组不同 FC1 weight 与大尺寸 hidden output 对 L2 residency 的扰动；
4. standalone producer 单独读取、更新 voltage/tracer 并散写 P/N；
5. ordinary FC1 少算的 padded BMMA 无法抵消上述成本。

所以不能用“ordinary FC1 单独比 fused FC1 的 mainloop 快”推出“解除 fusion
端到端会更快”。正确比较对象必须是：

$$
L_{\mathrm{fused}}
\quad \text{vs.} \quad
L_{\mathrm{ordinary\ FC1}}
+ L_{\mathrm{handoff}}
+ L_{\mathrm{STBIF/pack}}
+ L_{\mathrm{extra\ launch}}
$$

## 11. 测试结果

```text
tests/test_stbif_pack.py
tests/test_w4_fc1_deploy_integration.py
33 passed

tests/test_deploy_runtime.py
37 passed
```

新增测试覆盖：

- FP16 voltage + INT8 tracer identity/heads-to-channels；
- qrange `[-2,2]` 和 `[0,2]`；
- T1--T8 init/steady；
- 真实 ViT-B FC1 shape；
- fused/de-fused P/N、state、FC2 output bit-exact。

## 12. 结果文件

- 单算子 ABBA：
  `results/profiles/snn_s7_5_s7_5_1_fc1_decomposition_abba_gpu2.json`；
- 端到端 forward：
  `results/snn_s7_5_s7_5_1_forward_imagenet1k_timing300_gpu1.json`；
- 端到端 reverse：
  `results/snn_s7_5_s7_5_1_reverse_imagenet1k_timing300_gpu1.json`；
- 端到端 ABBA：
  `results/snn_s7_5_s7_5_1_imagenet1k_timing300_abba_gpu1.json`。

## 13. 复现命令

### 13.1 单算子

```bash
CUDA_VISIBLE_DEVICES=2 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s7_5_1_kernels.py \
  --device cuda:0 --warmup 20 --rounds 200 \
  --operations-per-graph 100 --replays-per-round 10
```

反向捕获时添加 `--reverse-capture-order`，然后使用
`scripts/summarize_snn_s7_5_1_kernel_abba.py` 合并。

### 13.2 端到端

```bash
CUDA_VISIBLE_DEVICES=1 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s7_5_1.py \
  --device cuda:0 \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/\
biasallocation_noschedule_t1_refine_i4000_blr2e-5/\
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_\
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/\
checkpoint-best.pth \
  --samples 1000 --warmup 20 --rounds 300 --skip-early-exit
```

反向捕获时添加 `--candidate-first-capture`，然后使用
`scripts/summarize_snn_s7_5_1_abba.py` 合并。

## 14. 最终判断

S7.5.1 是一个功能正确、变量控制严格的 de-fusion 消融，但不是应替代 S7.5 的
性能版本。它证明 fused FC1 的主要价值不是让 BMMA mainloop 本身更快，而是：

- 不物化 12 个大尺寸 FP16 hidden activation；
- 不重新读取这些 activation；
- 不增加 12 个 producer launch；
- 在线性 epilogue 中直接完成 neuron state update 和 FC2 P/N pack。

因此后续继续优化 FC1 时，应保留 fusion，并针对 fused epilogue、state IO、
P/N pack 和 occupancy 优化，而不是退回 ordinary linear + standalone neuron。
