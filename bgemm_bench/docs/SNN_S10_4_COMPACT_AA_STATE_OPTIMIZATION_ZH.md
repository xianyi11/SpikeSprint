# S10.4：AA 紧凑状态与 T1 cutoff 专化优化报告

## 1. 结论

S10.4 已完成并接入端到端 runtime。它以 S10.3 为基线，同时启用以下三项
无损优化：

1. AV cumulative state 和 CTA 内 `c_tiles` 从 INT32 改为可证明无溢出的
   INT16；
2. attention tracer 从每元素 INT8 压缩为每元素 2-bit；
3. T1 使用只包含 `tracer=0` positive cutoff 的专用 shared table。

三项优化适用于全部 12 个 Transformer block。INT16 AV 和 2-bit tracer 对
T1--T8 全部 timestep 生效；第三项只针对所有 block 的 T1 init 路径，不是
模型相关的选择性调度。

RTX 4090、同 GPU 正式单算子消融结果如下：

| 消融 | T1：S10.3 -> candidate | steady：S10.3 -> candidate | 加速 |
|---|---:|---:|---:|
| mode 15：INT16 AV | 3.912 -> 3.805 us | 6.649 -> 5.470 us | steady 1.215x |
| mode 16：再加 2-bit tracer | 3.932 -> 3.768 us | 6.681 -> 4.678 us | steady 1.428x |
| mode 17：再加 T1 cutoff 专化 | 3.912 -> 3.481 us | 6.658 -> 4.682 us | T1 1.124x，steady 1.422x |

mode 15/16/17 分别保留为可复现的消融路径，生产 S10.4 使用 mode 17。

1000 张 ImageNet、正反 capture 顺序 median 平均后的端到端结果为：

| horizon | S10.3 | S10.4 | 减少 | 加速 |
|---|---:|---:|---:|---:|
| T1 | 0.414134 ms | 0.404567 ms | 9.567 us | 1.024x |
| T2 | 0.877556 ms | 0.854741 ms | 22.815 us | 1.027x |
| T3 | 1.355972 ms | 1.319687 ms | 36.285 us | 1.027x |
| T4 | 1.834316 ms | 1.783457 ms | 50.859 us | 1.029x |
| T5 | 2.311271 ms | 2.246643 ms | 64.628 us | 1.029x |
| T6 | 2.789189 ms | 2.709017 ms | 80.172 us | 1.030x |
| T7 | 3.267941 ms | 3.172151 ms | 95.790 us | 1.030x |
| T8 | 3.745652 ms | 3.635533 ms | 110.119 us | 1.030x |

T1--T8 的 maximum absolute logit error 均为 0，prediction agreement 为
100%，Top-1 变化为 0 pp。因此 S10.4 是正确性和性能均通过门禁的正优化。

## 2. 为什么 AV 可以无损使用 INT16

Tensor Core 的 QK 和 AV 乘加仍然使用 INT32 accumulator；S10.4 只压缩
Tensor Core 之后的 CTA shared tile 和跨 timestep AV state。

当前固定 geometry 为：

$$
N=197,\qquad A_{ik}\in[0,\mathrm{attention\_max}],\qquad
V_{kj}\in[-8,7]
$$

部署合同固定 `attention_max=2`。保守使用绝对值 8，可得：

$$
\left|\sum_{k=0}^{196} A_{ik}V_{kj}\right|
\le 197\times2\times8=3152<32767
$$

因此 INT32 Tensor Core 结果写入 INT16 不丢失任何 bit。代码在 Python 和
C++ 两层检查：

$$
197\times \mathrm{attention\_max}\times 8\le32767
$$

不满足时直接报错，不允许静默截断。

### 2.1 具体减少的流量

每个 head 的 AV state 从：

$$
208\times64\times4=53248\ \text{bytes}
$$

降为：

$$
208\times64\times2=26624\ \text{bytes}
$$

12 个 head 共减少 319488 bytes。steady 路径每个有效元素的 previous AV
load/store 从 8 bytes 降为 4 bytes；T1 虽然不读旧状态，store 仍减半。

CTA 内 4 个 `16x16` AV tile 由 INT32 改为 INT16，使 `c_tiles` shared memory
从 4096 bytes 降到 2048 bytes。Tensor Core 寄存器 accumulator 保持 INT32，
只在写 shared 时做已证明精确的窄化。

## 3. 2-bit attention tracer 如何存储

attention tracer 的语义范围为：

$$
A_t\in\{0,1,2\}
$$

所以 2 bit 足够。S10.3 的 lane-major word 为：

```text
uint32: [trace0:8][trace1:8][trace2:8][trace3:8]
```

S10.4 改为：

```text
uint8: [trace0:2][trace1:2][trace2:2][trace3:2]
```

物理 shape 为：

```text
[BH][row_tile=13][N8=26][lane=32] uint8
```

一个 lane 只做一次 byte load，再用 shift/mask 展开成已有
`stbif_vec4::update_trace` 接受的 4 个 byte；更新后反向压回一个 byte。
Tensor Core lane 与状态 owner 没有变化，因此不需要 transpose、scan 或
额外 kernel。

每个 head 的状态容量从：

$$
208\times208=43264\ \text{bytes}
$$

降为：

$$
13\times26\times32=10816\ \text{bytes}
$$

即减少 75%。12 个 head 共减少 389376 bytes。与 INT16 AV 合计减少
708864 bytes，约 692.25 KiB persistent state。

代码额外检查 `attention_max<=3`，因此未来扩大 tracer 范围时不会错误复用
2-bit 格式。

## 4. T1 cutoff 专化

steady 路径必须根据当前 tracer 读取三种 cutoff：

```text
cutoff[col][tracer=0/1/2]
```

每项 INT32 同时打包 signed INT16 positive 和 negative cutoff，因此 shared
table 为：

$$
208\times3\times4=2496\ \text{bytes}
$$

T1 的历史 tracer 编译期恒为 0，而且 init 神经元只能发 positive spike。
所以 mode 17 的 init kernel 只复制每列 `tracer=0` 的 positive INT16 cutoff：

$$
208\times2=416\ \text{bytes}
$$

这同时删除了：

- 另外两个 tracer slot 的 global-to-shared copy；
- negative cutoff 的 shared 存储；
- T1 hot loop 中的 `col*3+tracer` 地址计算；
- 读取 packed INT32 后拆 positive/negative half 的冗余路径。

steady kernel 保持完整 cutoff table，所以这项专化不会改变 T2--T8。

## 5. shared memory、register 与 occupancy

`cuobjdump` 和 Nsight Compute 的最终资源如下：

| kernel | register/thread | static shared/CTA | achieved occupancy |
|---|---:|---:|---:|
| S10.3 T1 | 40 | 8896 B | -- |
| S10.3 steady | 40 | 9664 B | -- |
| S10.4 T1 | 46 | 4768 B | 19.75% |
| S10.4 steady | 38 | 7616 B | 19.96% |

S10.4 T1 shared memory 减少 46.4%，steady 减少 21.2%。T1 多出的 6 个
register 来自 2-bit 展开/压缩和专用 cutoff 临时量，但没有 local spill；
steady 反而由 40 降到 38 register/thread。Nsight Compute 报告 theoretical
occupancy 分别为 83.33% 和 100%，当前约 20% achieved occupancy 是短 kernel、
有限 wave 和依赖链的运行时表现，不是 shared/register 资源把 CTA 限制为 1。

NCU 的 memory throughput 为 T1 54.26 GB/s、steady 153.18 GB/s。这再次说明
收益来自减少状态 traffic 和 shared 工作，而不是提高 Tensor Core 指令数；
QK/AV 的 `m16n8k64.s4.s4.s32` 计算量完全不变。

## 6. 单算子消融如何解释收益

同一张 RTX 4090 GPU7 上的结果为：

| 消融 | T1 | steady 平均 | 解释 |
|---|---:|---:|---|
| mode 14 -> 15 | 3.912 -> 3.805 us | 6.649 -> 5.470 us | AV global/shared 字节减半 |
| mode 14 -> 16 | 3.932 -> 3.768 us | 6.681 -> 4.678 us | 再将 attention state traffic 降为 1/4 |
| mode 14 -> 17 | 3.912 -> 3.481 us | 6.658 -> 4.682 us | T1 cutoff table 2496 B -> 416 B |

由相同 GPU 的 candidate latency 可估计增量来源：

- INT16 AV 让 steady 约减少 1.18 us；
- 2-bit tracer 在 INT16 基础上再减少约 0.79 us；
- T1 cutoff 在 mode 16 基础上再减少约 0.27 us；
- mode 16 与 mode 17 的 steady 平均只差 0.00014 us，符合编译期 T1-only
  设计。

最初仅 3 个 ABBA cycle、每 graph 4 个 operator 的冒烟结果曾显示 mode 15
约 1% 波动甚至负收益。正式协议使用 20 次 warmup、100--200 个 ABBA cycle、
每 graph 50 个独立 state replica 后，正收益稳定复现。这个问题来自短 kernel
测量噪声，不是实现回退；报告不使用冒烟数字作为结论。

## 7. 正确性与 CUDA Graph 门禁

已完成以下检查：

- mode 14/15/16/17 在完整 signed INT4 $[-8,7]$ 随机输入上连续 T1--T8
  bit-exact；
- 2-bit state 解码后与 S10.3 lane-major INT8 tracer 逐元素相同；
- INT16 AV 转为 INT32 后与 S10.3 AV state 逐元素相同；
- after-attention FP16 voltage、INT8 tracer、P/N pack 全部相同；
- eager recurrence 和固定地址 CUDA Graph replay 均通过；
- 1000 张 ImageNet 上 T1--T8 logits 最大误差全部为 0。

Top-1 curve 为：

| timestep | S10.3 | S10.4 |
|---|---:|---:|
| T1 | 70.5% | 70.5% |
| T2 | 75.0% | 75.0% |
| T3 | 76.2% | 76.2% |
| T4 | 77.9% | 77.9% |
| T5 | 77.6% | 77.6% |
| T6 | 78.0% | 78.0% |
| T7 | 78.6% | 78.6% |
| T8 | 78.0% | 78.0% |

端到端 JSON 为复用成熟 harness，内部 key `S10` 表示逻辑 S10.3，内部 key
`S10.3` 表示逻辑 S10.4；每个 runtime 的 metadata 中记录了实际
`logical_snn_variant`，报告表格已使用逻辑名称。

## 8. 实现中发现并解决的问题

### 8.1 状态 ABI 必须一起修改

只改 CUDA pointer 会让 PyTorch 仍分配 INT8/INT32 大 tensor，无法减少容量，
也可能用错误 element size 做 pointer arithmetic。现在 allocator、Python
检查、C++ 检查、kernel raw pointer、runtime state key 和 CUDA Graph reset
全部使用同一 mode 15/16/17 合同。

### 8.2 after-attention tracer 与 attention tracer 是两个状态

首次端到端接线时，mode 17 的 compact attention state 已正确，但 runtime
仍只把 mode 14 列入 after-attention INT8 tracer 集合，导致创建 FP16 tracer
并被 API 拒绝。修复后 mode 15--17 的 after-attention tracer 仍保持 INT8；
只有 $197\times197$ 的 attention tracer 压成 2-bit。

### 8.3 不把 Tensor Core accumulator 改成 INT16

`mma.sync` 仍使用 INT32 accumulator。S10.4 只压缩经过范围证明的 state 和
shared handoff，因此没有更换指令语义，也没有引入饱和或 round-off。

## 9. 代码位置

- mode 15/16/17 kernel、INT16 AV、2-bit state、T1 cutoff：
  `bgemm_bench/torch_extension/imma_aa_kernel.cu`
- state allocator、范围检查和 Python ABI：
  `bgemm_bench/torch_extension/imma_aa.py`
- 端到端 mode 17 路由与 metadata：
  `bgemm_bench/deploy_runtime.py`
- 单算子消融：
  `bgemm_bench/scripts/benchmark_snn_s10_4_aa.py`
- 端到端 benchmark：
  `bgemm_bench/scripts/benchmark_snn_s10_4.py`
- NCU driver：
  `bgemm_bench/scripts/profile_snn_s10_4_aa.py`
- 完整范围回归测试：
  `bgemm_bench/tests/test_imma_aa.py`

## 10. 实验产物

- mode 15 同 GPU 消融：
  `bgemm_bench/results/profiles/snn_s10_3_s10_4_mode15_aa_abba_gpu7_20260813.json`
- mode 16 同 GPU 消融：
  `bgemm_bench/results/profiles/snn_s10_3_s10_4_mode16_aa_abba_gpu7_20260813.json`
- mode 17 同 GPU 消融：
  `bgemm_bench/results/profiles/snn_s10_3_s10_4_mode17_aa_abba_gpu7_20260813.json`
- mode 17 反向 capture 消融：
  `bgemm_bench/results/profiles/snn_s10_3_s10_4_mode17_aa_abba_reverse_gpu7_20260813.json`
- 端到端正序：
  `bgemm_bench/results/snn_s10_3_s10_4_compact_aa_imagenet1k_forward_gpu5_20260813.json`
- 端到端反序：
  `bgemm_bench/results/snn_s10_3_s10_4_compact_aa_imagenet1k_reverse_gpu6_20260813.json`
- NCU report：
  `bgemm_bench/results/profiles/snn_s10_4_aa_t1_steady_gpu7_20260813.ncu-rep`
- NCU CSV：
  `bgemm_bench/results/profiles/snn_s10_4_aa_t1_steady_ncu_gpu7_20260813.csv`

## 11. 当前边界

S10.4 当前限定为经过审计的 ViT-B geometry：batch=1、heads=12、tokens=197、
head_dim=64、`attention_max<=3`、signed INT4 V。其他配置会显式拒绝 compact
mode，不会退回到可能错误的窄状态。

后续 AA 优化已经不再是简单压缩 dtype，优先级应转向真正的 M32 CTA
跨 row-tile K/V fragment 复用，或将 compact state 直接融合到下一消费者；
两者都必须继续通过 T1、T2、T8 和全 timestep bit-exact 门禁。
