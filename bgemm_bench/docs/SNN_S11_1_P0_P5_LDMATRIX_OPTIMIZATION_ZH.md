# SNN S11.1：P0-P5 与 ldmatrix 优化报告

## 1. 最终结论

S11.1 在 S11 上实现并独立测试了 P0-P5 六个候选，同时为
shared-memory-to-register 路径实现了真实 `ldmatrix` 对照实验。最终 production 配置只接受：

1. **P0：FC2 W4 plane-0 accumulator seed**；
2. **P1：FC1 init PackedA2 64-bit vector store**；
3. **P2：FC1 steady voltage late-prefetch**。

P3 和 P5 因 steady 或主要 linear 路径为负收益而关闭；P4 虽然单 kernel 更快，但改变了
FP16 运算次序，并在 100 张端到端精度检查中造成 1 个样本的分类结果变化，因此关闭；
`ldmatrix` 在不计额外 layout permutation 的情况下已经比现有 `ld.shared.v4.b32` 慢
30.96%，因此也不进入 production。

最终 gate 为：

```text
BGEMM_S11_1_FC2_PLANE_SEED=1
BGEMM_S11_1_FC1_INIT_VECTOR_STORE=1
BGEMM_S11_1_FC1_LATE_VOLTAGE=1
BGEMM_S11_1_QKV_WORD_SCRATCH=0
BGEMM_S11_1_ENDPOINT_HALF2=0
BGEMM_S11_1_ADDRESS32=0
```

这些 gate 均为编译期 specialization，不按 block 或 timestep 动态调度；被接受的优化对
所有适用 block 和所有适用 timestep 统一生效。

## 2. 端到端结果

### 2.1 测量协议

- GPU：NVIDIA GeForce RTX 4090；
- 模型：bias-allocation checkpoint；
- 数据：固定 seed 选取的 100 张 ImageNet validation 图片；
- 延迟：同进程、同 GPU、相同输入，CUDA Graph fixed-horizon T1-T8；
- 每个 horizon 测量 100 次，报告 median；
- 分别执行 baseline-first 和 candidate-first capture，表中为两种顺序的 median 平均；
- 输入 staging 口径与 S11 相同，外部格式转换不计入，captured ingress D2D 计入。

### 2.2 S11 与 S11.1

| T | S11 | S11.1 | 节省 | 延迟降低 |
|---:|---:|---:|---:|---:|
| 1 | 0.390571 ms | **0.383834 ms** | 6.738 us | **1.725%** |
| 2 | 0.828630 ms | **0.808139 ms** | 20.491 us | **2.473%** |
| 3 | 1.235220 ms | **1.201617 ms** | 33.603 us | **2.720%** |
| 4 | 1.662565 ms | **1.615824 ms** | 46.741 us | **2.811%** |
| 5 | 2.086405 ms | **2.027811 ms** | 58.594 us | **2.808%** |
| 6 | 2.509599 ms | **2.437981 ms** | 71.618 us | **2.854%** |
| 7 | 2.932913 ms | **2.849389 ms** | 83.524 us | **2.848%** |
| 8 | 3.356252 ms | **3.258954 ms** | 97.297 us | **2.899%** |

T1 也取得正收益，而不是用牺牲第一个 timestep 换取 steady 加速。随着 timestep 增加，
P2 的 steady-path 收益被重复使用，因此绝对节省从 T1 的 6.738 us 增长到 T8 的
97.297 us。

### 2.3 正确性与精度

100 张图片的 T1-T8 top-1 correct 数均为：

```text
76, 78, 78, 81, 79, 80, 80, 80
```

S11.1 与 S11 在每个 timestep 均满足：

- maximum absolute logit error = 0；
- mean absolute logit error = 0；
- prediction agreement = 100%；
- top-1 change = 0 percentage point。

因此最终 S11.1 是 bit-exact 优化，不改变端到端 accuracy。

## 3. P0-P5 的实现与决策

### 3.1 总表

独立消融均使用正、反两种 capture 顺序。正数表示延迟降低，负数表示变慢。

| 编号 | 作用路径 | 独立结果 | 正确性 | 最终决策 |
|---|---|---:|---|---|
| P0 | FC2 init/steady | init -0.061%，steady **+0.981%** | fixture bit-exact | 接受 |
| P1 | FC1 init | **+3.402%** | fixture bit-exact | 接受 |
| P2 | FC1 steady | **+3.887%** | fixture bit-exact | 接受 |
| P3 | QKV V scratch | init +1.083%，steady **-0.388%** | fixture bit-exact | 拒绝 |
| P4 | Projection FP16 half2 endpoint | init +2.183%，steady +1.019% | 单 kernel exact；端到端不 exact | 拒绝 |
| P5 | fixed-shape 32-bit address | 除 QKV init 外主要路径 -0.23% 至 -5.26% | fixture bit-exact | 拒绝 |

单候选结果不能相加得到组合结果，因为每次 compile-time specialization 都会重新改变
寄存器分配、指令调度和依赖链。最终结论以 P0+P1+P2 组合 kernel 与端到端测试为准。

### 3.2 P0：用 unit plane 为 FC2 total accumulator 赋初值

W4 的四个 bit-plane 系数为：

$$
c_p\in\{1,2,4,-8\}.
$$

原路径对每个 plane 都执行：

$$
total\mathrel{+}=c_p(P_p-N_p).
$$

其中 plane 0 的系数恰好为 1。P0 把 plane 0 调到最后处理，并把已有 `total` 直接作为
positive BMMA 的初始 accumulator：

$$
P_0'=total+P_0,
$$

随后只需：

$$
total=P_0'-N_0.
$$

这样让 BMMA 自带的 accumulator update 完成原来的 `total + P0`，每个输出 fragment、
每个 K256 少一条显式 INT32 vector add。BMMA 数量、activation/weight 读取量和数学结果均不变。

P0 只绑定 `FIXED_K_TILES == 6` 的 FC2 endpoint，避免影响 K768 projection 或其他模板。
它对 init 基本中性，对更常见的 steady 路径稳定减少约 0.98% latency，因此接受。

### 3.3 P1：FC1 init PackedA2 写回向量化

FC1 init 的旧路径由 ballot 生成 32-bit positive/negative word，然后分别执行标量 global
store。PackedA2 的 `frag_off_A` layout 中，`row` 和 `row+8` 对应的两个 word 在地址上相邻，
因此 P1 先保留四个 ballot word，再按：

```text
(g0, g2) -> one uint64
(g1, g3) -> one uint64
```

对 positive 和 negative plane 分别执行对齐 64-bit store。传输字节数不变，但 store 指令
和对应地址发射数减半。

P1 首版曾错误地把连续 loop iteration 当成连续 PackedA2 word，逐字段 exactness 检查立即发现
错位。最终实现按真实 `frag_off_A` 映射配对，只作用于非 packed 的 FC1 init template，所有
voltage、tracer、positive、negative buffer 均 bit-exact。独立 FC1 init 加速 3.40%。

### 3.4 P2：只预取 FC1 steady 的 voltage

S11 breakdown 中 FC1 steady 最大单项是 state/residual/parameter read/decode：

$$
1.397\ \mathrm{us},\quad 21.27\%.
$$

P2 在完成第一个 K256 tile 后，按最终 custom owner 地址预取两组 64-bit voltage：

```text
tile 0 consume
    -> issue 2 x uint64 voltage load
tile 1 ... tile 5 BMMA
    -> hide voltage memory latency
tail
    -> consume prefetched voltage
    -> tracer remains a late load
```

没有同时预取 tracer，是为了控制 live range。NCU 实测 register/thread 从 60 增至 62，仍维持
register limit 4 CTA/SM 和 66.67% theoretical occupancy；因此预取没有退化为 3 CTA。

P2 首版插入点没有覆盖 fixed-K mainloop，后续统一移动到实际 `consume_k256(tile=0)` 后。
最终 FC1 steady 独立加速 3.89%。

### 3.5 P3：QKV V trace word scratch

旧 V route 将一个 `uint32` tracer 拆为四次 byte-strided shared store，consumer 再逐 byte
重建 AV 使用的 nibble fragment。P3 改成 aligned `uint32` row-major scratch store，再从同一个
word decode 四个 channel。

它使 init 提升约 1.08%，但 steady 在正反顺序下都慢约 0.39%。原因是减少 shared store 后，
consumer 增加了 word address/decode 与更长的 register live range；QKV steady 本身还存在既有
consumer layout 和同步约束，局部减少 byte store 没有转化成完整 steady 收益。由于 steady 会在
T2-T8 重复执行，最终拒绝。

### 3.6 P4：Projection half2 endpoint

P4 用 `__hfma2`、half2 trace conversion 和 half2 compare 替换 projection endpoint 中逐元素
FP32 计算。单 kernel fixture 上 init/steady 分别加速约 2.18%/1.02%，且 fixture 输出相同。

但是 FP16 fused arithmetic 改变了完整 checkpoint 分布上的 rounding 和 threshold 边界；100 图
端到端检查中出现 1 个分类结果变化。该候选不满足 S11.1 的 bit-exact 接受标准，因此关闭。
这也说明“小规模随机 fixture exact”不能替代完整模型 accuracy 验证。

### 3.7 P5：固定 shape 的 32-bit 地址

P5 将 mainloop 中可证明小于 2 GiB 的 activation/weight byte offset 从 `int64_t` 改成
`uint32_t`，目的是减少 64-bit multiply/add。实测只有 QKV init 约 +1.70%，其余主要路径均无收益：

| 路径 | init | steady |
|---|---:|---:|
| QKV | +1.70% | -0.23% |
| Projection | -3.54% | -1.85% |
| FC1 | -1.51% | -0.68% |
| FC2 | -1.81% | -5.26% |

固定 ViT-B shape 下，编译器已经能折叠大量常量 stride；显式 32-bit offset 还会引入 conversion、
不同的地址依赖链与寄存器调度。结果说明“源码中少用 int64”不等于 SASS 地址路径更短，P5 拒绝。

## 4. ldmatrix 实验

### 4.1 为什么单独做真实 probe

当前 b1 BMMA shared fragment 每 warp 读取 512 bytes，每 lane 用一次：

```text
ld.shared.v4.b32 -> 4 x uint32 register
```

实验路径改为：

```text
ldmatrix.sync.aligned.m8n8.x4.shared.b16 -> 4 x uint32 register
```

两条路径读取完全相同的 512-byte multiset，使用 256 blocks、每 kernel 1024 次重复、100 rounds，
从而只比较 shared-to-register fragment load，不把端到端其他阶段混入。

### 4.2 结果

| 路径 | latency | 相对 direct |
|---|---:|---:|
| `ld.shared.v4.b32` | **25.333759 us** | 1.000x |
| `ldmatrix.m8n8.x4.b16` | 33.177601 us | **1.309620x** |

`ldmatrix` 已经慢 30.96%。此外，128 个 lane/register 位置中仅 2 个位置与当前 b1 BMMA
fragment owner 相同；虽然两者读取的 word 集合一致，但顺序不同。若接入 production，还需要额外
shuffle/permutation，而该代价尚未计入上述 30.96% 负收益。

因此 `ldmatrix` 对当前 b1 BMMA operand layout 不合适。它不是 b1 专用加载指令；现有连续、对齐、
无 conflict 的 `ld.shared.v4.b32` 已经更接近当前 fragment 的目标 owner。

## 5. 最终组合 kernel 结果

表中是 baseline-first 与 candidate-first 两次正式测量的 median 平均。只有 FC1 和 FC2 的 cubin
因 P0/P1/P2 改变；QKV 和 Projection 是同 cubin control case，其小幅差异只能视为测量噪声。

| Kernel | S11 | S11.1 | 延迟降低 | 归因 |
|---|---:|---:|---:|---|
| QKV init control | 4.562944 us | 4.548368 us | +0.319% | 同 cubin，不归因 |
| QKV steady control | 4.518560 us | 4.573920 us | -1.225% | 同 cubin，不归因 |
| Projection init control | 3.223024 us | 3.213184 us | +0.305% | 同 cubin，不归因 |
| Projection steady control | 3.277824 us | 3.273600 us | +0.129% | 同 cubin，不归因 |
| FC1 init | 6.502144 us | **6.171648 us** | **5.083%** | P1 |
| FC1 steady | 6.640640 us | **6.188912 us** | **6.802%** | P2 |
| FC2 endpoint init | 6.429888 us | **6.363696 us** | **1.029%** | P0 |
| FC2 endpoint steady | 6.650624 us | **6.547456 us** | **1.551%** | P0 |

组合结果大于单候选消融的简单相加或单项值，来自重新编译后的寄存器分配和 instruction scheduling；
本文不把该差值错误地解释为额外减少了 BMMA 或 global traffic。

## 6. NCU 资源检查

| Kernel | Variant | Registers/thread | Dynamic shared/CTA | Register CTA limit | Shared CTA limit | Theoretical occupancy | Achieved occupancy |
|---|---|---:|---:|---:|---:|---:|---:|
| FC1 init | S11 | 68 | 20.48 KiB | 3 | 3 | 50.00% | 44.62% |
| FC1 init | S11.1 | 68 | 20.48 KiB | 3 | 3 | 50.00% | 45.01% |
| FC1 steady | S11 | 60 | 20.48 KiB | 4 | 4 | 66.67% | 43.81% |
| FC1 steady | S11.1 | 62 | 20.48 KiB | 4 | 4 | 66.67% | 45.08% |
| FC2 steady | S11 | 128 | 20.48 KiB | 2 | 3 | 33.33% | 16.56% |
| FC2 steady | S11.1 | 110 | 20.48 KiB | 2 | 3 | 33.33% | 16.57% |

P1 不增加 FC1 init 的寄存器数；P2 增加 2 registers/thread，但没有跨过 4-CTA 到 3-CTA 的
边界；P0 的 plane reorder 使编译器缩短部分 intermediate live range，FC2 从 128 降至 110
registers/thread，但硬件仍受 register limit 约束为 2 CTA/SM，所以 theoretical occupancy 不变。
所有三条 accepted 路径均未观察到 occupancy 退化。

## 7. 实现过程中发现并修复的问题

1. S11.1 flag 最初会在不适用的模板中实例化。最终使用 `FIXED_K_TILES`、state mode、owner mode
   和 fusion type 做编译期约束，使 P0/P1/P2 只改变 FC2、FC1 init、FC1 steady 的目标 cubin；
2. P1 首版按 loop 相邻项执行 64-bit store，但 PackedA2 实际相邻关系是 row 与 row+8；现已按
   `(g0,g2)`、`(g1,g3)` 修复，并用完整 buffer exactness 验证；
3. P2 首版预取位置未覆盖 fixed-K mainloop；现统一在第一个真实 K256 consume 后发射；
4. P4 暴露了随机 fixture 与端到端阈值边界覆盖不同的问题，因此 production 接受条件同时要求
   kernel exactness 和端到端 accuracy/logit audit；
5. `ldmatrix` 不是根据指令名推测收益，而是测量相同 shared byte 集合并验证 lane/register layout。

## 8. 代码与结果文件

主要实现：

```text
torch_extension/w5a1_bgemm_kernel.cu
```

测试与 profiling：

```text
scripts/benchmark_snn_s11_1_fused_kernels.py
scripts/benchmark_snn_s11_1.py
scripts/profile_snn_s7_5_3_kernel.py
scripts/s11_1_ldmatrix_probe.cu
scripts/benchmark_snn_s11_1_ldmatrix.py
```

正式结果：

```text
results/profiles/snn_s11_1_P0_fc2_plane_seed_forward_gpu0.json
results/profiles/snn_s11_1_P0_fc2_plane_seed_reverse_gpu0.json
results/profiles/snn_s11_1_P1_fc1_init_vector_store_forward_gpu1.json
results/profiles/snn_s11_1_P1_fc1_init_vector_store_reverse_gpu1.json
results/profiles/snn_s11_1_P2_fc1_late_voltage_forward_gpu2.json
results/profiles/snn_s11_1_P2_fc1_late_voltage_reverse_gpu2.json
results/profiles/snn_s11_1_P3_qkv_word_scratch_forward_gpu3.json
results/profiles/snn_s11_1_P3_qkv_word_scratch_reverse_gpu3.json
results/profiles/snn_s11_1_P4_projection_half2_forward_gpu4.json
results/profiles/snn_s11_1_P4_projection_half2_reverse_gpu4.json
results/profiles/snn_s11_1_P5_fixed_32bit_address_forward_gpu5.json
results/profiles/snn_s11_1_P5_fixed_32bit_address_reverse_gpu5.json
results/profiles/snn_s11_1_final_kernel_forward_gpu0.json
results/profiles/snn_s11_1_final_kernel_reverse_gpu1.json
results/profiles/snn_s11_1_ldmatrix_probe_gpu5.json
results/snn_s11_s11_1_final_forward_gpu0.json
results/snn_s11_s11_1_final_reverse_gpu1.json
```

快速复现最终组合 kernel：

```bash
python scripts/benchmark_snn_s11_1_fused_kernels.py \
  --stage P0P1P2_accepted --warmup 20 --rounds 100 \
  --operations-per-graph 100 --replays-per-round 5
```

复现 `ldmatrix` probe：

```bash
python scripts/benchmark_snn_s11_1_ldmatrix.py --gpu 0
```

端到端脚本必须显式传入 bias-allocation SNN checkpoint：

```bash
python scripts/benchmark_snn_s11_1.py \
  --device cuda:0 --samples 100 --warmup 5 --rounds 100 \
  --skip-early-exit --snn-checkpoint /path/to/checkpoint-best.pth
```

## 9. 2026-08-15 清理后复现

### 9.1 代码审计与清理

历史正式结果生成后，`w5a1_bgemm_kernel.cu` 和单算子消融脚本又混入了不属于 S11.1 的
S11.2 实验代码：

- `BGEMM_S11_2_FC2_SERIAL_PN`：串行 P/N accumulator 实验；
- `BGEMM_S11_2_FC2_HORNER`：FC2 W4 Horner 重建实验；
- `BGEMM_S11_2_ALL_PLANE_SEED`：将 FC2 plane-seed 扩展到 projection 的实验；
- P6/P7/P8 benchmark stage 及相应额外模板分发。

这些路径在正式 S11.1 的环境变量均为 0 时会被 `if constexpr` 删除，因此清理前后的
P0/P1/P2 单算子相对收益一致；但是它们扩大了 flag 空间、增加了无效 cubin 特化和首次 JIT
编译时间，并存在被外部环境变量误选的风险。本次已从 production CUDA 源和 S11.1 消融脚本中
删除上述分支，正式 S11.1 再次严格限定为 P0/P1/P2，P3/P4/P5 保留为可复测但默认关闭的消融。

同时修正文档中的 `ldmatrix` 命令参数：脚本接受的是 `--gpu`，不是 `--device`。

### 9.2 复现协议

- GPU：两张空闲 RTX 4090，正、反 capture 顺序分别测量；
- 单算子：20 次 warmup、100 rounds、每个 graph 100 次操作、每轮 replay 5 次；
- 端到端：100 张固定 seed ImageNet validation 图片、5 次 warmup、100 rounds；
- runner：`DeviceTailEarlyExitCUDAGraph`，固定 horizon T1-T8，关闭早退；
- checkpoint：与历史正式结果相同的 bias-allocation checkpoint；
- 结果汇总：正向与反向 capture 的 median 算术平均。

### 9.3 清理后端到端结果

| T | S11 | S11.1 | 节省 | 延迟降低 | 历史延迟降低 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.394438 ms | **0.386603 ms** | 7.835 us | **1.986%** | 1.725% |
| 2 | 0.818290 ms | **0.798697 ms** | 19.593 us | **2.394%** | 2.473% |
| 3 | 1.254039 ms | **1.220299 ms** | 33.741 us | **2.691%** | 2.720% |
| 4 | 1.688973 ms | **1.642351 ms** | 46.623 us | **2.760%** | 2.811% |
| 5 | 2.121222 ms | **2.062326 ms** | 58.896 us | **2.777%** | 2.808% |
| 6 | 2.555174 ms | **2.482452 ms** | 72.722 us | **2.846%** | 2.854% |
| 7 | 2.985793 ms | **2.900570 ms** | 85.223 us | **2.854%** | 2.848% |
| 8 | 3.417334 ms | **3.319330 ms** | 98.004 us | **2.868%** | 2.899% |

复现的相对降幅与历史结果一致。S11.1 绝对延迟相对历史值在 T3-T8 高约 1.55%-1.85%，但同轮
S11 baseline 也同步变慢，且 S11.1 相对 S11 的降幅只相差约 0.01-0.05 个百分点。这是 GPU
时钟、温度和系统状态造成的跨运行绝对值漂移，不是 P0/P1/P2 的性能回归。

100 图正确数仍为：

```text
T1-T8: 76, 78, 78, 81, 79, 80, 80, 80
```

S11.1 与 S11 在每个 timestep 均满足 prediction agreement 100%、maximum/mean absolute logit
error 为 0。因此清理没有改变端到端数值或 accuracy。

### 9.4 清理后最终组合 kernel

| Kernel | S11 | S11.1 | 延迟降低 | 说明 |
|---|---:|---:|---:|---|
| QKV init | 4.497824 us | 4.474784 us | +0.512% | 同 cubin control |
| QKV steady | 4.585472 us | 4.627312 us | -0.912% | 同 cubin control |
| Projection init | 3.279872 us | 3.270656 us | +0.281% | 同 cubin control |
| Projection steady | 3.327984 us | 3.320832 us | +0.215% | 同 cubin control |
| FC1 init | 6.589312 us | **6.259584 us** | **+5.004%** | P1 |
| FC1 steady | 6.731776 us | **6.281024 us** | **+6.696%** | P2 |
| FC2 endpoint init | 6.527824 us | **6.480896 us** | **+0.719%** | P0，接近中性 |
| FC2 endpoint steady | 6.749184 us | **6.656000 us** | **+1.381%** | P0 |

8 个 case 的所有输出字段均 bit-exact。QKV 和 Projection 没有启用 S11.1 候选，它们的变化只用于
显示同 cubin 测量噪声，不能归因给 P0/P1/P2。

### 9.5 P0-P5 决策复核

| 候选 | 清理后独立结果 | 正确性 | 决策复核 |
|---|---:|---|---|
| P0 | FC2 init -0.166%，steady +0.848% | fixture bit-exact | 接受，steady 为正且 init 接近中性 |
| P1 | FC1 init +4.943% | fixture bit-exact | 接受 |
| P2 | FC1 steady +4.859% | fixture bit-exact | 接受 |
| P3 | QKV init -0.454%，steady -1.026% | fixture bit-exact | 拒绝 |
| P4 | Projection init +1.387%，steady +1.347% | fixture bit-exact；历史端到端不 exact | 拒绝 |
| P5 | QKV 约 +0.27%-0.75%，其余路径 -1.63% 至 -5.41% | fixture bit-exact | 拒绝 |

不同轮次的微秒级绝对数和个别噪声敏感 control 会漂移，但六项候选的最终接受/拒绝结论没有改变。

### 9.6 `ldmatrix` 复现

| 路径 | 历史 | 本次复现 | 相对 direct |
|---|---:|---:|---:|
| `ld.shared.v4.b32` | 25.333759 us | **25.333759 us** | 1.000000x |
| `ldmatrix.m8n8.x4.b16` | 33.177601 us | 33.178879 us | **1.309671x** |

本次仍只有 128 个 lane/register 位置中的 2 个与 b1 BMMA owner 相同，word multiset 完全一致。
因此 `ldmatrix` 在尚未支付额外 permutation 成本前已经慢 30.97%，拒绝结论得到精确复现。

### 9.7 本次生成的结果文件

```text
results/profiles/snn_s11_1_reproduced_clean_forward_gpu6_20260815.json
results/profiles/snn_s11_1_reproduced_clean_reverse_gpu7_20260815.json
results/profiles/snn_s11_1_p0_p5_reproduced_clean_forward_gpu2_20260815.json
results/profiles/snn_s11_1_p0_p5_reproduced_clean_reverse_gpu3_20260815.json
results/profiles/snn_s11_1_ldmatrix_probe_reproduced_gpu5_20260815.json
results/snn_s11_s11_1_reproduced_clean_forward_gpu0_20260815.json
results/snn_s11_s11_1_reproduced_clean_reverse_gpu1_20260815.json
```
