# QANN P3：P2 Tensor Core 流水线优化与实测报告

## 1. 结论

P3 已在 P2 的 QKV/FC1 `W4A4 M32×N64` kernel 上实现并保留以下五类优化：

1. 16-byte 向量化 memory copy 和循环完全展开；
2. 面向 `m8n8k32` W4A4 WMMA fragment 的 shared-memory tile swizzle；
3. 用寄存器预取模拟 async copy；
4. 固定 ViT-B shape 的索引计算专化；
5. K128 shared-memory 双缓冲。

实现思路来自 [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html)，但没有直接照搬教程中的 FP16/Turing 地址公式，而是按照本项目 signed-INT4 WMMA 的 `m8n8k32` fragment layout 重新设计。

最终端到端结果为：

| 版本 | 三次独立进程 latency / ms | 中位数 / ms | 相对 P2 |
|---|---:|---:|---:|
| P2 | 0.730112 / 0.728992 / 0.731072 | 0.730112 | 1.000× |
| P3 | 0.553984 / 0.553984 / 0.556800 | **0.553984** | **1.318×** |

因此：

$$
\text{latency reduction}
=\frac{0.730112-0.553984}{0.730112}
=24.12\%.
$$

P3 与 P2/规范 W4A4 路径逐 block、逐元素 bit-exact；ImageNet 固定 1000 张结果仍为 Top-1 77.20%、Top-5 94.20%，1000/1000 张预测与 P1 参考一致。

## 2. 优化范围

P3 不改变 P2 的数学语义、量化参数、矩阵分块或 producer-pack 语义，只替换满足以下条件的两个大矩阵 kernel：

| Linear | 逻辑 shape | P3 CTA shape |
|---|---:|---:|
| QKV | `M197×K768×N2304` | `M32×N64` |
| FC1 | `M197×K768×N3072` | `M32×N64` |

Projection 的 `N=768` 和 FC2 的 `K=3072` 继续走 P1/P2 已有路径。因此本报告的端到端加速来自每次 forward 中 12 个 QKV 和 12 个 FC1，共 24 次 P3 kernel 调用。

## 3. P2 的核心瓶颈

P2 为一个 CTA 一次性分配完整的：

$$
A:32\times 768/2=12\ \text{KiB},
$$

$$
W:64\times 768/2=24\ \text{KiB},
$$

$$
C:32\times64\times4=8\ \text{KiB}.
$$

连同对齐/静态 shared 后，NCU 报告的动态 shared memory 为 45.056 KiB。更重要的是，WMMA 从 shared 读取时使用 `ldm=768`；该 stride 与 Ada shared-memory bank 映射形成严重周期冲突。P2 的一次 QKV launch 中，NCU 记录了 1,695,727 次 shared-load bank conflict。

所以 P3 的主要目标并不是减少 BMMA 数量，而是改变 BMMA operand 到达寄存器的路径。

## 4. P3 完整数据流

```text
DRAM packed A4 / W4
        │
        │  每次 16 B uint4，global 侧连续合并访问
        ▼
next K128 registers
每线程最多 2×uint4
        │
        │  [row][K32] -> [K32][row/column] tile swizzle
        ▼
inactive shared stage                    active shared stage
A: 4×M32×16 B                            A: 4×M32×16 B
W: 4×N64×16 B                            W: 4×N64×16 B
        │                                       │
        │ 写下一 stage                          │ fixed ldm=32
        └──────── ping-pong + 1 barrier ────────┤
                                                ▼
                                      shared -> WMMA registers
                                      A fragment + 4 W fragments
                                                │
                                                ▼
                                      signed INT4 Tensor Core
                                      24 个 K32 step 完整累加
                                                │
                                                ▼
                                      INT32 accumulator shared tile
                                                │
                                                ▼
                                      scale/bias/residual/FP16 store
                                      可选下一层 A4 producer pack
```

一个 K128 stage 的 shared 大小为：

$$
32\times128/2+64\times128/2=6\ \text{KiB}.
$$

两个 input stage 加一个 accumulator tile：

$$
2\times6+8=20\ \text{KiB}.
$$

这与 NCU 的 20.480 KiB 动态 shared-memory 结果一致。

## 5. 五项优化如何实现

### 5.1 Vectorized memory copy and loop unrolling

P2 已经使用 `uint4` 做 16-byte global-to-shared 搬运，因此 P3 没有重新引入一个等价的“标量基线”。P3 继续使用 `uint4`，并把每个 K128 stage 拆成：

$$
128\ A\ vectors+256\ W\ vectors=384\ uint4\ vectors.
$$

256 个线程中，每线程负责一个或两个 `uint4`。copy slot、6 个 K128 stage、每 stage 的 4 个 K32 subtile，以及每 warp 的 4 个 N8 fragment 均使用编译期固定边界并完全展开。

这保证了：

- 不使用 1/2/4-byte scalar load 拼接 16-byte 数据；
- 编译器可以把下一 stage 的 LDG 提前到当前 BMMA 之间；
- loop counter 和动态退出判断不会留在 Tensor Core 主循环中。

### 5.2 Shared Memory Swizzling

P2 的物理布局等价于完整 K row-major：

$$
\text{P2 A address}=row\times384+k_{byte}.
$$

P3 先按 global-memory 友好的 `[row][K32]` 顺序读入寄存器，再以 `[K32][row]` 或 `[K32][column]` 顺序写入 shared：

$$
\text{P3 A shared vector}=k_{subtile}\times32+row,
$$

$$
\text{P3 W shared vector}=k_{subtile}\times64+column.
$$

于是每个 WMMA load 都使用标准、连续的 K32 tile 和固定 `ldm=32`。这是适配 W4A4 WMMA 的 tile-level swizzle；它没有 padding，也没有修改逻辑矩阵顺序。

NCU 结果表明 shared-load bank conflict 从 1,695,727 降为 0。shared store conflict 从 54,965 增至 266,112，这是 global-coalesced ownership 转置到 tile-major layout 的代价；但 load+store 总 conflict 仍从 1,750,692 降至 266,112，减少 84.80%。

### 5.3 Makeshift Async Copy

P3.3 在 Tensor Core 计算当前 K128 stage 之前，先发出下一 K128 stage 的 global load，并把结果保存在每线程最多两个 `uint4` 寄存器中：

```text
LDG(next) -> registers
BMMA(current shared stage)
STS(registers -> next shared stage)
barrier
```

它不依赖 `cp.async`，而是利用 LDG 与后续独立 BMMA 指令之间的指令级并行隐藏 global-memory latency，与教程的 makeshift async copy 语义一致。

### 5.4 Optimize Index Calculation

P3.4 对固定 ViT-B shape 做编译期专化：

- `K=768`、`Kstage=128`、`CTA_M=32`、`CTA_N=64` 全部是常量；
- `/4` 和 `%4` 改成 `>>2` 和 `&3`；
- global address 使用 CTA base pointer 加常量增量；
- epilogue 每线程固定处理 8 个输出，而不是运行时做 `item/64`；
- producer pack 每线程固定处理 4 个 row group，而不是运行时做 `pair/32`。

这项优化不仅减少整数指令，也让 half-warp 在 epilogue 中拥有连续 channel，改善 scale/bias/output 的合并访问。

### 5.5 Double Buffering

P3.2 到 P3.4 使用单 shared stage。每次覆盖同一缓冲区必须执行：

```text
barrier: 当前所有 warp 已停止读取
store next stage
barrier: 下一 stage 已完整写入
```

P3.5 使用 stage 0/stage 1 ping-pong。inactive stage 在上一轮 barrier 后已经不再被读取，因此可以直接写入，只保留“下一 stage 已完成”的一个 barrier。

6 个 K128 stage 的同步次数由：

$$
1+5\times2=11
$$

降为：

$$
1+5=6.
$$

虽然双缓冲将 input shared 从 6 KiB 增为 12 KiB，但加上 accumulator 后总动态 shared 仅为 20 KiB，仍显著小于 P2 的 45 KiB。

## 6. 累积消融实验

各 mode 均是编译期独立实例，P3 最终版本为 mode 5：

| Mode | 新增内容 | 端到端 / ms | 相对前一项 | 相对 P2 |
|---:|---|---:|---:|---:|
| 0/1 | P2；`uint4` 已存在 | 0.730112 | — | — |
| 2 | K128 staging + tile swizzle + 显式展开 | 0.576512 | -21.04% | -21.04% |
| 3 | + register makeshift async prefetch | 0.566016 | -1.82% | -22.48% |
| 4 | + fixed-shape index specialization | 0.557824 | -1.45% | -23.60% |
| 5 | + double buffering | **0.553984** | **-0.69%** | **-24.12%** |

单算子 CUDA event 区间也保持正向总体趋势：

| Mode | QKV / μs | FC1 / μs |
|---:|---:|---:|
| P2 | 24.576 | 44.032 |
| 2 | 22.688 | 38.912 |
| 3 | 22.784 | 38.976 |
| 4 | 22.528 | 38.912 |
| 5 | **22.528** | **38.912** |

单算子 mode 2/3 间的 0.06–0.10 μs 变化小于各自 p10–p90 区间，不能据此判定 register prefetch 负优化。固定 CUDA Graph 中 24 次调用累积后，mode 3 相对 mode 2 稳定减少 1.82%。

## 7. NCU 证据

以下为相同 QKV shape、相同输入和相同 NCU metric set 的单 launch 数据：

| 指标 | P2 | P3 | 解释 |
|---|---:|---:|---|
| kernel duration | 13.984 μs | **8.128 μs** | -41.87%，1.720× |
| dynamic shared / CTA | 45.056 KiB | **20.480 KiB** | -54.55% |
| registers / thread | 56 | 72 | prefetch 增加 16 个寄存器 |
| shared-memory CTA limit / SM | 2 | 3 | P3 不再被 45 KiB shared 限制 |
| register CTA limit / SM | 4 | 3 | P3 新瓶颈转为寄存器 |
| achieved occupancy | 30.01% | 31.78% | 小幅上升 |
| shared-load bank conflicts | 1,695,727 | **0** | tile swizzle 的主要收益 |
| shared-store bank conflicts | 54,965 | 266,112 | swizzle 写入端的代价 |
| Tensor-pipe active | 4.92% | **8.68%** | 等待 shared 的时间明显下降 |
| observed DRAM read | 997.248 KiB | 1.041 MB | 逻辑读取量未减少，变化来自 cache/调度 |

端到端 profiler 中 24 次大 linear 的合计 device time：

| Kernel 类别 | P2 | P3 | 变化 |
|---|---:|---:|---:|
| QKV+FC1 共 24 次 | 325.038 μs | **149.634 μs** | **-53.96%** |
| 其他 W4A4 linear 共 23 次 | 230.199 μs | 229.022 μs | 基本不变 |

这说明端到端收益确实由 P2 覆盖的 QKV/FC1 kernel 产生，而不是其他算子、kernel 数量或测量边界变化。P2/P3 均为每次 forward 93 个 kernel。

## 8. 正确性验证

完成了三层检查：

1. P3 mode 2/3/4/5 对同一 P2 模型逐 block bit-exact；
2. P3 对 canonical W4A4 随机输入 logits bit-exact，CUDA Graph capture 前后 bit-exact；
3. ImageNet 固定 1000 张中，P3 对 P1 参考 1000/1000 张输出 bit-exact，Top-1/Top-5 为 77.20%/94.20%。

因此 P3 不改变端到端 accuracy。

## 9. 代码和结果位置

- P3 kernel、prefetch、shared swizzle 和双缓冲：`torch_extension/qann_w4a4_kernel.cu`
- P3 stage 和消融参数：`scripts/benchmark_qann_p1.py`
- QKV/FC1 单算子入口：`scripts/profile_qann_p1_single_operator.py`
- P3 全模式逐 block 测试：`tests/test_qann_w4a4_pipeline.py`
- 三次 P2/P3 原始端到端结果：`results/qann_p3/p2_run*.json`、`results/qann_p3/p3_run*.json`
- 累积消融：`results/qann_p3/p3_mode*_e2e.json`
- 单算子结果：`results/qann_p3/qkv_mode*.json`、`results/qann_p3/fc1_mode*.json`
- NCU report：`results/qann_p3/ncu_p2_qkv.ncu-rep`、`results/qann_p3/ncu_p3_qkv.ncu-rep`
- 1000 张 accuracy：`results/qann_p3/p3_accuracy1000.json`

## 10. 复现命令

最终 P3：

```bash
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_qann_p1.py --stage p3 \
  --rounds 500 --warmup 30 --stabilize-ms 1500 \
  --profile-replays 30 --correctness-cases 3
```

累积消融，例如 P3.4：

```bash
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_qann_p1.py --stage p3 --p3-mode 4 \
  --rounds 500 --warmup 30 --stabilize-ms 1500
```

正确性测试：

```bash
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
tests/test_qann_w4a4_pipeline.py::test_full_p3_modes_are_bit_exact_to_p2_at_every_block
```

## 11. 当前限制和下一步

- P3 的 72 registers/thread 把每 SM 的资源上限限制为 3 CTA；继续增加 prefetch depth 很可能退化为 2 CTA。
- shared-load conflict 已经归零，当前还可研究降低 tile-swizzle 写入端的 266,112 次 store conflict，但不能以破坏 global coalescing 为代价。
- P3 不减少逻辑 DRAM 字节数；后续若要继续提升，应优先降低 72 个寄存器或把 producer 直接写成 P3 tile-major stage，而不是继续扩大 K-stage。
- 当前只专化 `K=768,N>=2304`。若要覆盖 projection/FC2，需要分别为 `N=768` 和 `K=3072` 重新选择 CTA/K-stage，不能直接套用本配置。
