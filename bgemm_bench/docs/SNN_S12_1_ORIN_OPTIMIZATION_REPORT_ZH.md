# SNN S12.1：Jetson Orin FC2 优化、原因分析与实验报告

## 1. 结论

S12 的加速小不是 W4A1 BMMA 没有生效，而是“BMMA 数减半”只覆盖 FC2 kernel 的一小部分时间。S12
已把每个 K256/output tile 的 BMMA 从 W4A2 的 8 次降为 W4A1 的 4 次，但 weight 四个 bit-plane 的
global/shared load、`cp.async` 等待、同步、scale/bias、FP16 transpose、endpoint residual/state 更新、spike
pack 和 kernel launch 均未减半。已有双向微基准反推显示，S12 ordinary FC2 的固定部分约占 75.6%，
fused endpoint 固定部分约占 81.3%。因此实测 `1.24x` 和 `1.19x` 符合 Amdahl 定律，不能期待 `2x`。

S12.1 针对 Orin 做两项配套优化：

1. positive A fragment 在四个 W4 plane 间只从 shared memory 读取一次，并用 unit plane 的 BMMA accumulator
   直接 seed `total`，减少 shared load 和一组 INT32 vector add；
2. 本机对比 M32xN64 与 M32xN32。N32 把每线程 N accumulator 数从 2 降为 1，CTA grid 从 84 增至
   168，dynamic shared memory 从 18 KiB 降至 10 KiB，并以 3 CTA/SM 为编译目标。

本机消融最终采用 **M32xN32 + positive-A reuse**。与 S12 相比，n=100 ImageNet 同进程 ABBA 的
对称均值为：T1 `5.795773 -> 5.680544 ms`，节省 `115.23 us`、`1.0203x`；T8
`50.348541 -> 50.243473 ms`，节省 `105.07 us`、`1.00209x`。正反 capture order 的 T1--T8
全部为正收益，800 组 logits 逐元素完全一致。

## 2. 硬件与软件环境

| 项目 | 值 |
|---|---|
| 设备 | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super |
| GPU / capability | Orin / SM87 |
| JetPack/L4T | R36.4.4 |
| Power mode | 25W（`nvpmodel -q`） |
| PyTorch / CUDA | 2.5.0a0+872d972e41.nv24.08 / 12.6 |
| 编译目标 | `TORCH_CUDA_ARCH_LIST=8.7`、`MAX_JOBS=1` |
| clocks | 无 root 权限，`jetson_clocks` 未锁定 |
| Nsight Compute | 无性能计数器权限，报 `Insufficient privileges to launch app for profiling` |

不能取得 NCU hardware counter，因此本文不虚构 L1/L2 sector 或 pipe utilization；瓶颈判断来自 SASS、
资源占用、compile-time 消融和 CUDA event/CUDA Graph 双向计时。

## 3. S12 为什么只有小幅加速

### 3.1 BMMA 减半不等于 kernel 减半

用

\[
T_{A2}=F+8C,\qquad T_{A1}=F+4C
\]

表示固定成本 `F` 与单个 activation/weight plane BMMA 成本 `C`。由 S12 的 AB/BA 中位数反推：

| kernel | W4A2 | S12 W4A1 | 实测加速 | 反推固定成本 F | F 占 S12 |
|---|---:|---:|---:|---:|---:|
| ordinary FC2，AB/BA 均值 | 85.622 us | 68.833 us | 1.244x | 52.044 us | 75.6% |
| fused endpoint，AB/BA 均值 | 104.667 us | 88.212 us | 1.187x | 71.757 us | 81.3% |

固定成本包括：四个 W4 weight plane 的搬运、pipeline/barrier、FP16 epilogue、端点状态递推、packed spike
输出和 launch。S12 只删除 negative activation plane 的 load/BMMA，没有删除这些工作。

### 3.2 原 S12 主循环没有复用 positive A fragment

S11.1 的 W4A2 路径在四个 weight plane 之间复用 P/N A fragment；S12 为避免读取已不再生产的 negative
plane，进入了 generic single-plane 分支。该分支在展开的每个 W plane 内重新声明并读取同一个 positive A
fragment。即使编译器可能做局部调度，代码没有给出跨 plane 的明确复用合同，也无法用 unit plane BMMA
直接吸收 `total + partial`。

### 3.3 端点的寄存器与 latency hiding

S12 fused endpoint 使用 M32xN64、256 threads、84 CTA，资源为 128 registers/thread 和 18 KiB dynamic
shared memory；没有 stack/local spill，但寄存器上限只允许约 2 CTA/SM，即 16 resident warps/SM。Orin 的
SM 数少于 RTX 4090，且内存/同步/endpoint 固定开销占比更高，删掉 BMMA 后更容易暴露等待时间。

### 3.4 端到端 Amdahl 稀释

S12 在 n=100 ImageNet ABBA 中稳定只节省约 0.24--0.26 ms 的一次性 T1 工作；完整 T1 约 6 ms，T8
约 50 ms。因此即便绝对节省保持不变，T8 speedup 也只会在约 `1.005x` 附近。T1 短请求还受未锁频
Orin 的 DVFS 双峰影响，中位数可能掩盖收益；原 S12 ABBA 的 T1 p10 为 `5.970293 -> 5.705531 ms`
（`1.0464x`），而 T2--T8 中位数更稳定地显示同一笔一次性收益。

## 4. S12.1 实现

### 4.1 positive-A 四 plane 复用与 plane seed

新增 compile-time flag `kS121Fc2PositiveAReuse`。T1/K3072 W4A1 mainloop 在进入四个 W plane 前加载
一次 `a_positive`；plane 0 的 coefficient 为 `+1`，故将原有 `total` 作为其 BMMA accumulator 初值，
其余 plane 仍以 `1, 2, 4, -8` 的精确 INT32 系数组合。没有 runtime device branch，也不读取 negative
plane。

### 4.2 Orin tile 与资源重平衡

| 项目 | S12 | S12.1 N64 消融 | S12.1 N32 候选 |
|---|---:|---:|---:|
| CTA tile | M32xN64 | M32xN64 | M32xN32 |
| CTA grid（M197,N768） | 84 | 84 | 168 |
| 每线程 N accumulator tile | 2 | 2 | 1 |
| endpoint dynamic shared | 18 KiB | 18 KiB | 10 KiB |
| launch-bound 目标 | 2 CTA/SM | 2 CTA/SM | 3 CTA/SM |
| A fragment/W plane | 重读/依赖编译器 | 显式复用 | 显式复用 |

N64 消融保留原 register-owner endpoint 与 2 CTA/SM，不人为压低寄存器；N32 使用 generic
shared-transpose endpoint，因为现有 register-owner 映射是 N64 专用。只有本机 endpoint、ordinary 和端到端
AB/BA 均获益的 tile 才能成为最终 S12.1。

### 4.3 路由与安全边界

严格 gate 为 `BGEMM_S12_1_FC2_TILE=0|M32N64|M32N32`，非零值必须同时启用 S12 的两个 paired
gate。S12.1 只作用于：

- timestep 1；
- K=3072、N=768、M=197；
- 11 个 fused FC2 endpoint 和 block 11 的 1 个 ordinary FC2。

K768 Projection、FC1 producer 以及 T2+ 完全保留 S12/S11.1 cubin。runtime 另有 S12.1 fused/ordinary
route counters，便于完整请求审计。

## 5. 正确性与静态资源

### 5.1 正确性

| 检查 | 结果 |
|---|---|
| S12/S12.1 focused gate 单测 | 8/8 通过 |
| `test_deploy_runtime.py` 完整回归 | 51/51 通过（1 条 PyTorch sparse beta warning） |
| N64 微基准 exactness | AB/BA 全部通过 |
| N32 微基准 exactness | AB/BA 全部通过 |
| FC1 negative sentinel | 未被写入 |
| T2+ steady path | 与 S12/S11.1 exact |
| n=100 ImageNet logits | 100 images x 8 timesteps 全部 bit-exact |
| 最大/平均 logit 误差 | 0 / 0 |
| prediction agreement | 100% |
| replay invariant | counters、state tensor identity、cache seal 均不变 |

capture route audit：

| variant | S12 FC1 positive-only | S12 FC2 fused/ordinary | S12.1 fused/ordinary |
|---|---:|---:|---:|
| S12 | 12 | 11 / 1 | 0 / 0 |
| S12.1 | 12 | 11 / 1 | 11 / 1 |

### 5.2 cubin 资源

`cuobjdump --dump-resource-usage` 的候选实例：

| cubin | registers/thread | stack | local | dynamic shared | register 上限对应 CTA/SM |
|---|---:|---:|---:|---:|---:|
| S12 fused endpoint M32N64 | 128 | 0 | 0 | 18 KiB | 2 |
| S12.1 fused endpoint M32N32 | 54 | 0 | 0 | 10 KiB | 4 |
| S12.1 ordinary M32N32 | 52 | 0 | 0 | 10 KiB | 4 |
| S12.1 N64 reuse 消融，endpoint | 86 | 0 | 0 | 18 KiB | 2 |
| S12.1 N64 reuse 消融，ordinary | 80 | 0 | 0 | 18 KiB | 3 |

这里的 CTA/SM 是由 65536 registers/SM 与 256 threads/CTA 算出的寄存器上限；N32 编译时声明的
minimum launch bound 为 3，实际寄存器资源允许最多 4 CTA/SM。候选无 spill，主循环仍调用
`bmma16x8x256`，数学工作保持四个 W4 plane、每 plane 一次 positive BMMA。

## 6. 微基准结果

所有数据使用 CUDA Graph replay 和 CUDA event，报告 AB 与 BA 两种 capture order。

### 6.1 M32xN64 + positive-A reuse

| kernel | S12，AB/BA 均值 | N64 reuse，AB/BA 均值 | 节省 | 加速 |
|---|---:|---:|---:|---:|
| fused endpoint | 88.328 us | 79.831 us | 8.497 us | 1.1064x |
| ordinary FC2 | 69.207 us | 55.440 us | 13.768 us | 1.2483x |
| 按 11 fused + 1 ordinary 加权 | 1040.817 us | 933.578 us | 107.238 us | 1.1149x |

### 6.2 M32xN32 + positive-A reuse

| kernel | S12，AB/BA 均值 | N32，AB/BA 均值 | 节省 | 加速 |
|---|---:|---:|---:|---:|
| fused endpoint | 87.892 us | 77.069 us | 10.823 us | 1.1404x |
| ordinary FC2 | 69.170 us | 60.043 us | 9.127 us | 1.1520x |
| 按 11 fused + 1 ordinary 加权 | 1035.978 us | 907.801 us | 128.176 us | 1.1412x |

N32 的 ordinary 单层不如 N64 reuse，但真实网络有 11 个 fused endpoint、只有 1 个 ordinary，因此
N32 加权后在 AB 与 BA 都胜出，且预测的一次性收益约 0.128 ms，最终选择 N32。

## 7. ImageNet n=100 端到端结果

最终 headline 使用同进程 S12/S12.1 双模型与双 CUDA Graph，避免跨进程 DVFS 和 cache 状态混入差值；
相同 checkpoint、相同 100 张图片、相同 source indices，固定 horizon T1--T8。实测仍保有约
2.3--2.6 GiB available memory，未发生 OOM、编译与 swap 增长。另保留单模型串行入口，用于低余量环境。

### 7.1 同进程 ABBA（最终 headline）

两个模型与 CUDA Graph 同时驻留，但缓存已预编译；测量时系统仍有约 2.3--2.6 GiB 可用内存，没有触发
编译或 swap 增长。每个 horizon 预热 5 次、测量 100 次。

| horizon | S12 对称均值 | S12.1 对称均值 | 节省 | 加速 |
|---:|---:|---:|---:|---:|
| T1 | 5.795773 ms | 5.680544 ms | 115.228 us | 1.020285x |
| T2 | 12.180151 ms | 12.078339 ms | 101.812 us | 1.008429x |
| T3 | 18.570865 ms | 18.470717 ms | 100.148 us | 1.005422x |
| T4 | 24.955787 ms | 24.850183 ms | 105.604 us | 1.004250x |
| T5 | 31.295099 ms | 31.200392 ms | 94.707 us | 1.003035x |
| T6 | 37.645572 ms | 37.554272 ms | 91.299 us | 1.002431x |
| T7 | 43.998413 ms | 43.885384 ms | 113.028 us | 1.002576x |
| T8 | 50.348541 ms | 50.243473 ms | 105.068 us | 1.002091x |

两个 capture order 单独也全部为正：

| horizon | baseline-first 节省/加速 | candidate-first 节省/加速 |
|---:|---:|---:|
| T1 | 119.621 us / 1.021114x | 110.836 us / 1.019459x |
| T2 | 107.460 us / 1.008902x | 96.163 us / 1.007957x |
| T4 | 108.612 us / 1.004374x | 102.595 us / 1.004126x |
| T8 | 85.796 us / 1.001708x | 124.341 us / 1.002475x |

Top-1 correct count T1--T8 为 `76, 78, 78, 81, 79, 80, 80, 80`，S12 与 S12.1 完全相同。

### 7.2 发现并修复的 benchmark 包装错误

第一轮独立进程 ABBA 曾显示只有噪声。审计 environment snapshot 与 route counter 后发现，包装器为了复用
S11.1 构建路径，把 baseline 的内部 variant 参数也改成了 candidate；底层 builder 再次配置环境时，将
baseline 的 tile 从 `0` 覆盖为 `M32N32`，即两边实际上都在运行 S12.1。删除该参数改写后：

- S12 snapshot 为 `BGEMM_S12_1_FC2_TILE=0`，S12.1 counters 为 `0/0`；
- S12.1 snapshot 为 `M32N32`，S12.1 counters 为 `11/1`；
- 端到端节省恢复到微基准预测的约 0.10--0.13 ms。

错误轮次只保留为调试记录，不进入本报告性能结论。

## 8. 容量安全与复现

主 CUDA 翻译单元的 `cicc` 峰值约 5.5 GiB RSS。必须先在无模型进程中编译，再逐进程加载一个模型：

```bash
export TORCH_CUDA_ARCH_LIST=8.7
export MAX_JOBS=1
export PATH=/home/icrg/spikesprint_orin_20260815/.venv/bin:$PATH
```

微基准：

```bash
BGEMM_S12_1_BENCH_TILE=M32N32 python scripts/benchmark_snn_s12_1_fc2_kernels.py \
  --output results/profiles/snn_s12_1_n32_orin_forward.json
BGEMM_S12_1_BENCH_TILE=M32N32 python scripts/benchmark_snn_s12_1_fc2_kernels.py \
  --reverse-config-order \
  --output results/profiles/snn_s12_1_n32_orin_reverse.json
```

容量安全端到端入口：

```bash
python scripts/benchmark_snn_s12_1_orin_serial.py \
  --variant S12.1 \
  --checkpoint results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt \
  --snn-checkpoint /home/icrg/SNN-dyht-6level-78.66-biasallocation.pth \
  --data /home/icrg/spikesprint_orin_20260815/data/imagenet/val \
  --samples 100 --warmup 5 --rounds 100 --capture-warmup 5 \
  --min-system-available-mib 1200 \
  --output results/snn_s12_1_orin/s12_1_n100.json \
  --logits-output results/snn_s12_1_orin/s12_1_n100_logits.pt
```

## 9. 主要文件

- CUDA kernel：`torch_extension/w5a1_bgemm_kernel.cu`
- runtime gate、metadata、route counters：`deploy_runtime.py`
- 微基准：`scripts/benchmark_snn_s12_1_fc2_kernels.py`
- 同进程包装：`scripts/benchmark_snn_s12_1.py`
- Orin 单模型入口：`scripts/benchmark_snn_s12_1_orin_serial.py`
- 独立进程结果合并：`scripts/merge_snn_s12_1_orin_serial.py`
- gate 单测：`tests/test_deploy_runtime.py`
- 最终 baseline-first 结果：`results/snn_s12_1_orin/same_process_forward_n100.json`
- 最终 candidate-first 结果：`results/snn_s12_1_orin/same_process_reverse_n100.json`
