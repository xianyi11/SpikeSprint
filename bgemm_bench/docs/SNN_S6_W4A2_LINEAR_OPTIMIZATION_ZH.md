# SNN S6：W4A2 Linear 与 fused FC1 专项优化记录

## 1. 结论

S6 以 S5 为唯一基线，只优化四类 W4A2 热点：

- QKV linear；
- projection linear；
- FC2 linear；
- fused FC1 W4A2 + ST-BIF + P/N pack。

S5 的 AA mode 8、全网络 FP16、Device Graph Tail Launch、early-exit
合同均保持不变。最终 S6 默认配置为：

```text
普通 QKV / projection / FC2
  = 独立 positive / negative BMMA accumulator
  + 每个 K256 weight fragment 只读一次
  + 4 个 W4 weight plane 完全展开
  + K768 -> 2 个 K512 tile 的编译期专化
  + K3072 -> 6 个 K512 tile 的编译期专化

fused FC1
  = 上述 P/N 双 accumulator 与展开
  + T1 initialize-state 编译期模板
  + 保留 S3 的 FP16 shared transpose
  + 保留 row-major FP16 voltage / INT8 tracer

未启用
  = FC1 steady-state 提前预取 state
  = FC2 M16 x N64 CTA
```

同一进程、同一张 RTX 4090、同一组 CUDA Graph 和 FP16 输入下，正式
S5/S6 结果为：

| 项目 | S5 | S6 | S6 收益 |
|---|---:|---:|---:|
| T1 | 0.545135 ms | **0.479211 ms** | **65.924 us，12.09%** |
| T4 | 2.470928 ms | **2.250644 ms** | **220.284 us，8.92%** |
| T8 | 5.066533 ms | **4.634740 ms** | **431.793 us，8.52%** |
| early-exit mean | 3.227522 ms | **2.944480 ms** | **283.042 us，8.77%** |
| T8 Top-1，N=1000 | 78.4% | **78.4%** | 0.0 pp |

这次优化是 **bitwise exact**：

- 1,000 张 ImageNet 样本的 T1--T8 logits 最大绝对误差均为 0；
- 每个 timestep 的 prediction agreement 均为 100%；
- early-exit 的退出 timestep 和直方图完全一致；
- fused FC1 的 P/N、FP16 voltage 和 INT8 tracer 连续 4 步逐 bit 一致。

## 2. S5 的瓶颈

S5 的 W4A2 mainloop 对每个 W4 weight plane 串行执行：

```text
for weight_plane in [1, 2, 4, -8]:
    partial = BMMA(P, W_plane)
    total += coefficient * partial

    partial = BMMA(N, W_plane)
    total -= coefficient * partial
```

这个写法的优点是只保留一组 `partial`，寄存器压力较低；缺点是：

1. P 与 N 两条互不依赖的 BMMA 链被强制串行；
2. 同一个 shared-memory weight fragment 被 P、N 各读取一次；
3. runtime weight-plane loop 保留系数选择、地址和分支开销；
4. 生产模型固定为 K768/K3072，但 mainloop 仍保留通用 K-tile loop；
5. fused FC1 的 T1 已知不读旧 state，仍执行 runtime
   `initialize_state` 分支。

正式单算子基线为：

| S5 kernel | shape M×K×N | median |
|---|---:|---:|
| QKV | 197×768×2304 | 4.952 us |
| projection | 197×768×768 | 3.710 us |
| FC2 | 197×3072×768 | 8.063 us |
| fused FC1 initialize | 197×768×3072 | 7.942 us |
| fused FC1 steady | 197×768×3072 | 8.306 us |

计时使用“一张 graph 内连续 100 个相同 kernel，再重复 replay”的方法。
这是必要的：单个 kernel 只有 3--8 us，直接由 Python 逐次 launch 时约
10 us 的 host 供给间隔会遮蔽真实 kernel 差异。

## 3. 最终保留的优化

### 3.1 P/N 双 accumulator

S6 在一个 weight plane 内同时保留 P/N accumulator：

```text
for weight_plane in [1, 2, 4, -8]:
    load W_plane once
    partial_positive = BMMA(P, W_plane)
    partial_negative = BMMA(N, W_plane)
    total += coefficient * (partial_positive - partial_negative)
```

代码位于
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L474)。

收益来自：

- 每个 K256 的 shared weight fragment 从两次 load 变为一次；
- P/N BMMA accumulator 互不依赖，scheduler 可以交错发射；
- P/N 差值在整数域合并，不改变 FP16 scale/bias epilogue；
- 增加的 accumulator 寄存器没有破坏当前 M32×N64 的有效并行度。

这里不是减少 BMMA 次数。每个 W4 plane 仍执行一组 P BMMA 和一组 N
BMMA；减少的是重复 shared load、依赖链和控制指令。

### 3.2 W4 weight-plane 完全展开

双 accumulator 的最初版本保留了 runtime weight-plane loop。开发期
CUDA Graph A/B 的大致结果为：

| kernel | S5 serial | 双 accumulator、plane 未展开 | 再展开 4 plane |
|---|---:|---:|---:|
| QKV | 4.97 us | 4.53 us | 4.28 us |
| projection | 3.74 us | 3.46 us | 3.17 us |
| FC2 | 8.12 us | 6.99 us | 6.40 us |

完全展开后，编译器可把 `{1,2,4,-8}` 系数、weight-plane 地址和 loop
branch 常量化，同时在更大的指令窗口内调度 P/N BMMA。最终代码仍只在
每个 plane 内保留两组 accumulator，不会同时保留四个 plane 的全部结果。

### 3.3 K768/K3072 编译期专化

生产 ViT-B 只有两个 K：

```text
K=768   -> padded K=1024 -> 2 个 K512 tile
K=3072  -> 6 个 K512 tile
```

S6 为它们生成 `FIXED_K_TILES=2/6` 实例，并展开 single-stage/double-stage
K loop。实现位于
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L652) 和
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L689)。

正式消融结果：

| kernel | 双 P/N + plane 展开 | 再加 fixed-K | fixed-K 额外收益 |
|---|---:|---:|---:|
| QKV | 4.287 us | **4.101 us** | 0.186 us |
| projection | 3.112 us | **2.980 us** | 0.132 us |
| FC2 | 6.344 us | **5.931 us** | 0.413 us |

dispatch 具备 shape guard：

- 普通 K768 只在 `M=197, K=768` 使用 fixed 2；
- FC2 只在 `M=197, K=3072` 使用 fixed 6；
- fused FC1 还要求 `N=3072`；
- 其他 shape 回到通用 runtime K loop。

对应 dispatch 在
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1453)。

### 3.4 fused FC1 的 T1 state 模板

T1 的 FC1 state 初值固定为：

```text
voltage = 0.5 (FP16)
tracer  = 0   (INT8)
```

S6 使用 `FC1_STATE_MODE=1` 实例，编译器直接删除旧 state load 和
runtime initialize branch；steady timestep 保持原 row-major state IO。
实现位于
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L370) 和
[w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L818)。

| fused FC1 | initialize | steady |
|---|---:|---:|
| S5 runtime state、serial P/N | 7.942 us | 8.306 us |
| 仅 T1 state 模板 | 7.574 us | 8.212 us |
| S6 最终：模板 + 双 P/N + fixed-K | **6.498 us** | **7.225 us** |
| S6 相对 S5 | **-1.444 us，18.18%** | **-1.081 us，13.01%** |

S6 保留 FP16 shared transpose。BMMA fragment 先写入 4 KiB shared buffer，
再由 consumer warp 以连续 row-major half2 访问 input/state 并 ballot
输出 P/N。S6 没有重复 S3 中“删除 transpose 但 state 仍是 row-major”
的负优化。

## 4. 最终单算子结果

| kernel | S5 | S6 | saved | speedup |
|---|---:|---:|---:|---:|
| QKV | 4.952 us | **4.101 us** | 0.851 us | **1.2075×** |
| projection | 3.710 us | **2.980 us** | 0.730 us | **1.2450×** |
| FC2 | 8.063 us | **5.931 us** | 2.132 us | **1.3595×** |
| fused FC1 initialize | 7.942 us | **6.498 us** | 1.444 us | **1.2222×** |
| fused FC1 steady | 8.306 us | **7.225 us** | 1.081 us | **1.1496×** |

一个 block、一个 steady timestep 的四类 linear 合计节省：

```text
ordinary = 0.851 + 0.730 + 2.132 = 3.713 us
FC1      = 1.081 us
total    = 4.794 us / block / steady timestep
```

12 个 block 的单 timestep 预测 kernel 收益为 57.526 us；T1 因 state
模板为 61.882 us。由此预测 T8 累计节省 464.568 us，正式 wall-time
实测为 431.793 us，转化率约 92.9%。

## 5. 未保留的候选与遇到的问题

### 5.1 FC1 steady state 提前预取：负优化

候选曾在 BMMA mainloop 前读取每线程的 8 个 FP16 voltage 和 INT8
tracer，试图把 state latency 与 cp.async/BMMA 重叠。

正式 batched-Graph 结果：

| fused FC1 steady | median |
|---|---:|
| S5 | 8.306 us |
| S6 control，不预取 | 8.212 us |
| 提前预取 8 组 state | **11.063 us** |

相对 S5 反而增加 2.757 us，约 33.2%。原因是这些 state 值从 mainloop
开始一直存活到 epilogue，延长了寄存器 live range；增加的寄存器/调度
压力超过了 global-load overlap 的收益。

开发初期用 Python 逐 kernel launch 时，只观察到约 ±0.1--0.3 us
噪声，曾错误地显得“接近持平”。改用 batched CUDA Graph 后，负优化才
稳定暴露。因此最终默认
`BGEMM_S6_FC1_STATE_PREFETCH=0`。

### 5.2 FC2 M16×N64 CTA：负优化

FC2 的 M32×N64 grid 只有 84 个 CTA，因此尝试 M16×N64，把 grid 增加到
156 个 CTA。结果：

| FC2 CTA | median |
|---|---:|
| M32×N64 | **5.931 us** |
| M16×N64 | 6.478 us |

M16 慢 0.547 us，约 9.2%。虽然 CTA 数增加，但每个 weight tile 原来服务
两个 M16 row group，现在只服务一个，weight staging/读取近似翻倍。
FC2 在当前 kernel 上不是“CTA 越多越快”，最终保留 M32×N64。

### 5.3 首次编译的模板实例化错误

候选 dispatch 最初使用普通 runtime `if`，NVCC 因而也为 W5 和 sparse
路径实例化 `DUAL_A2_ACCUM=true`，触发 static assertion。修正为
`if constexpr` 后，只有 dense W4 M16/M32 会生成候选实例。

这不是运行时错误；它暴露了模板 dispatch 必须在编译期隔离通用 W5/sparse
API。最终通用路径的原实例不变。

### 5.4 T6 正式计时的单个 outlier

T6 的 S6 100 轮中出现一次 4.578 ms outlier，其他样本集中在
4.43--4.45 ms 附近。报告坚持使用预先规定的 median 和 paired median，
没有手工删除样本；T6 median 仍节省 326.303 us。

## 6. 相对 S5 的端到端收益来源

同一 `FixedHorizonCUDAGraph` 的 fresh profile：

| 版本/horizon | ordinary W4A2 | fused FC1 | AA | DyHT/pack | QKV state | 其他 | kernel sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| S5 T1 | 223.309 | 106.620 | 61.761 | 69.332 | 26.603 | 30.911 | 518.536 us |
| S6 T1 | **174.761** | **88.984** | 62.088 | 70.701 | 26.871 | 31.088 | **454.494 us** |
| S5 T4 | 840.053 | 537.120 | 479.821 | 347.395 | 162.982 | 60.470 | 2427.842 us |
| S6 T4 | **657.650** | **486.247** | 482.524 | 351.901 | 165.208 | 60.467 | **2203.996 us** |
| S5 T8 | 1674.287 | 1105.082 | 1040.873 | 730.498 | 351.852 | 103.201 | 5005.794 us |
| S6 T8 | **1313.186** | **1016.455** | 1044.848 | 737.006 | 353.376 | 102.570 | **4567.443 us** |

单位均为 us/request。关键归因：

| horizon | ordinary 节省 | fused FC1 节省 | 两者合计 | 全部 kernel 节省 |
|---|---:|---:|---:|---:|
| T1 | 48.548 us | 17.636 us | 66.184 us | 64.042 us |
| T4 | 182.403 us | 50.873 us | 233.276 us | 223.846 us |
| T8 | 361.101 us | 88.627 us | 449.728 us | 438.351 us |

因此 S6 相对 S5 的收益明确来自 W4A2 linear：

- T8 linear 本身节省 449.728 us；
- AA、DyHT、QKV state 的代码和 launch 数没有改变；
- 这些非 linear 类别合计约增加 11.4 us，属于 profile 波动/间接调度差异；
- 最终 kernel sum 节省 438.351 us，正式 Device-Tail wall time 节省
  431.793 us。

不能把 S5 的 AA mode 8 收益再次记到 S6。S6 只是继承 S5 AA，未减少
QK/AV 次数、block 数或 timestep 数。

## 7. T1--T8 正式结果

| horizon | S5 median | S6 median | saved | reduction |
|---|---:|---:|---:|---:|
| T1 | 0.545135 ms | **0.479211 ms** | 65.924 us | 12.09% |
| T2 | 1.175069 ms | **1.057041 ms** | 118.028 us | 10.04% |
| T3 | 1.823818 ms | **1.653153 ms** | 170.664 us | 9.36% |
| T4 | 2.470928 ms | **2.250644 ms** | 220.284 us | 8.92% |
| T5 | 3.121012 ms | **2.846311 ms** | 274.701 us | 8.80% |
| T6 | 3.768587 ms | **3.442284 ms** | 326.303 us | 8.66% |
| T7 | 4.416980 ms | **4.038576 ms** | 378.403 us | 8.57% |
| T8 | 5.066533 ms | **4.634740 ms** | 431.793 us | 8.52% |

T1 的百分比更高，因为：

- fixed ingress/head/control 开销只出现一次；
- FC1 initialize 模板只在 T1 生效；
- T1 AA 跳过历史为零的交叉项，使 linear 占比更高。

T2--T8 每增加一步，S6 继续稳定节省约 50--55 us，说明优化对所有
timestep 通用，不是只针对 T1。

## 8. 精度与 early-exit

1,000 张固定 ImageNet 子集：

| timestep | S5 Top-1 | S6 Top-1 | 最大 logit 误差 |
|---|---:|---:|---:|
| T1 | 36.4% | 36.4% | 0 |
| T2 | 59.6% | 59.6% | 0 |
| T3 | 72.7% | 72.7% | 0 |
| T4 | 77.7% | 77.7% | 0 |
| T5 | 78.0% | 78.0% | 0 |
| T6 | 78.4% | 78.4% | 0 |
| T7 | 78.4% | 78.4% | 0 |
| T8 | 78.4% | 78.4% | 0 |

最终 CUDA Graph 路径在完整 ImageNet validation 50,000 张图片上的结果：

| 模型 | timestep | Top-1 | Top-5 |
|---|---:|---:|---:|
| P2 W4A4 QANN | 固定一次 forward | 76.818% | 93.160% |
| compiled FP16 QANN | 固定一次 forward | 76.856% | 93.148% |
| S0 W4A2 SNN | T1 | 36.166% | 60.996% |
| S0 W4A2 SNN | T2 | 60.386% | 84.328% |
| S0 W4A2 SNN | T3 | 72.038% | 90.906% |
| S0 W4A2 SNN | T4 | 75.986% | 92.788% |
| S0 W4A2 SNN | T5 | 77.002% | 93.280% |
| S0 W4A2 SNN | T6 | 77.226% | 93.344% |
| S0 W4A2 SNN | T7 | 77.212% | 93.386% |
| S0 W4A2 SNN | T8 | **77.250%** | **93.356%** |
| S6 W4A2 SNN | T1 | 36.152% | 61.032% |
| S6 W4A2 SNN | T2 | 60.480% | 84.280% |
| S6 W4A2 SNN | T3 | 72.128% | 90.822% |
| S6 W4A2 SNN | T4 | 76.032% | 92.752% |
| S6 W4A2 SNN | T5 | 77.064% | 93.332% |
| S6 W4A2 SNN | T6 | 77.226% | 93.346% |
| S6 W4A2 SNN | T7 | 77.222% | 93.438% |
| S6 W4A2 SNN | T8 | **77.242%** | **93.402%** |

这里的 accuracy 已完全对齐：四个变体使用同一个 checkpoint、同一个
ImageNet 预处理和全部 50,000 个 validation 索引。8 个 GPU shard
构成无重复、无遗漏的完整覆盖，S0、S6、P2 和 compiled-FP16 的
replay/call invariants 全部通过。
可复现原始结果见
[summary.json](../results/s6_p2_imagenet50k_8gpu/summary.json) 和
[summary.csv](../results/s6_p2_imagenet50k_8gpu/summary.csv)，S0/compiled-FP16
原始结果见
[baseline summary.json](../results/s0_fp16_imagenet50k_8gpu/summary.json) 和
[baseline summary.csv](../results/s0_fp16_imagenet50k_8gpu/summary.csv)。
四组结果的完整 accuracy-latency 图见
[fig22_s6_p2_accuracy_latency_imagenet50k.png](../results/figures/fig22_s6_p2_accuracy_latency_imagenet50k.png)。

图中采用的代表 latency 坐标为：

| 变体 | T1/forward | T4 | T8 |
|---|---:|---:|---:|
| S0 SNN | 0.669696 ms | 3.051520 ms | 6.286192 ms |
| S6 SNN | **0.479211 ms** | **2.250644 ms** | **4.634740 ms** |
| P2 W4A4 QANN | 0.730992 ms | - | - |
| compiled FP16 QANN | 0.925696 ms | - | - |

### 8.1 “延迟协议尚未完全对齐”的含义

图中的 accuracy 可以直接比较，但当前四组横坐标来自三个计时边界：

| 变体 | timer | graph 内输入/输出边界 |
|---|---|---|
| S6 | CPU `perf_counter_ns` 包围 replay，并在末尾同步 | 包含 captured ingress D2D 与 Device-Tail fixed-horizon 路径 |
| S0 | GPU CUDA events | 包含 D2D、state reset、T1--Tn、logits 与 argmax |
| P2 | GPU CUDA events | resident GPU input 到 logits；排除 ingress copy/argmax |
| compiled FP16 | GPU CUDA events | resident GPU input 到 logits；排除 ingress copy/argmax |

因此 `S6 T1 = 0.479211 ms` 和 `P2 = 0.730992 ms` 目前适合展示工程现状，
S0 与 S6 也不能仅凭图中横坐标计算严格的 apples-to-apples speedup。P2
与 compiled-FP16 的边界已经对齐，可以直接比较。协议差异不影响：

- S5 与 S6 在同一协议下的加速结论；
- P1 与 P2 在同一协议下的加速结论；
- 本节完整 50,000 张图片的 accuracy 对比。

若要得到严格延迟结论，下一步应增加两个共同边界：一组都测
resident-input-to-logits CUDA events，另一组都测包含 ingress、退出检查和
最终同步的 request wall time。50,000 张评测中的总运行时间只用于确认
任务完成和估计评测吞吐，不替代上述稳定 latency microbenchmark。

500 张 validation early-exit：

| 模式 | mean | median | P90 |
|---|---:|---:|---:|
| S5 | 3.227522 ms | 2.477337 ms | 5.073374 ms |
| S6 | **2.944480 ms** | **2.256412 ms** | **4.641282 ms** |

退出直方图两者完全相同：

```text
T1: 1, T2: 98, T3: 107, T4: 54,
T5: 18, T6: 8, T7: 4, T8: 210
```

所以 early-exit 的 283.042 us 平均收益完全来自相同退出决策下的 kernel
加速，不是策略或精度变化。

## 9. 为什么重排仍然逐 bit 一致

S6 只重排整数 BMMA 与整数加减：

```text
S5: coefficient*P + (-coefficient)*N
S6: coefficient*(P-N)
```

两者在当前 K768/K3072 的 INT32 范围内没有溢出，数学结果完全相同。
以下步骤没有改变：

- W4 two's-complement plane 系数；
- A2 positive/negative bit-plane；
- FP16 activation scale、weight scale 和 bias；
- FC1 FP16 voltage、INT8 tracer、threshold 比较；
- BMMA fragment 到 shared row-major 的 transpose；
- P/N ballot 与 fragment-major pack；
- AA、DyHT、residual、head 和 early-exit。

因此本次不是近似误差“碰巧没影响预测”，而是完整网络 logits 逐 bit
一致。

## 10. 实现与开关

主要代码：

- kernel 模板与 P/N accumulator：
  [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L263)
- FC1 state/dual-accumulator dispatch：
  [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1284)
- 普通 linear fixed-K/CTA dispatch：
  [w5a1_bgemm_kernel.cu](../torch_extension/w5a1_bgemm_kernel.cu#L1453)
- S6 runtime/dtype 继承：
  [deploy_runtime.py](../deploy_runtime.py#L508)
- S6 单算子消融：
  [benchmark_snn_s6_linears.py](../scripts/benchmark_snn_s6_linears.py)
- S5/S6 正式端到端：
  [benchmark_snn_s6.py](../scripts/benchmark_snn_s6.py)
- production-shape bit-exact 回归：
  [test_native_w4.py](../tests/test_native_w4.py#L665)

默认只需：

```bash
export BGEMM_SNN_OPT_VARIANT=S6
```

用于消融/回退的环境变量：

```text
BGEMM_S6_DUAL_A2_ACCUM=0
BGEMM_S6_FIXED_K_TILES=0
BGEMM_S6_FC1_DUAL_A2_ACCUM=0
BGEMM_S6_FC1_STATE_PREFETCH=1
BGEMM_S6_FC2_M_TILE=16
```

最终默认分别为 `1, 1, 1, 0, 32`。

## 11. 复现

### 11.1 单算子完整消融

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s6_linears.py \
  --device cuda:0 \
  --warmup 20 \
  --rounds 120 \
  --kernels-per-graph 100 \
  --replays-per-round 10 \
  --output \
  bgemm_bench/results/profiles/snn_s6_linear_ablation_final_gpu0_20260807.json
```

### 11.2 正式端到端

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
bgemm_bench/scripts/benchmark_snn_s6.py \
  --device cuda:0 \
  --samples 1000 \
  --warmup 20 \
  --rounds 100 \
  --candidate-mode 8 \
  --early-exit-repeats 3 \
  --output bgemm_bench/results/snn_s5_s6_final_gpu0_20260807.json
```

### 11.3 核心回归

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

结果：**78 passed**。

## 12. 结果文件

- [S5 vs S6 正式端到端](../results/snn_s5_s6_final_gpu0_20260807.json)
- [S6 W4A2 全消融](../results/profiles/snn_s6_linear_ablation_final_gpu0_20260807.json)
- [S5 T1 profile](../results/profiles/snn_s6_final_S5_t1_gpu0_20260807.json)
- [S6 T1 profile](../results/profiles/snn_s6_final_S6_t1_gpu0_20260807.json)
- [S5 T4 profile](../results/profiles/snn_s6_final_S5_t4_gpu0_20260807.json)
- [S6 T4 profile](../results/profiles/snn_s6_final_S6_t4_gpu0_20260807.json)
- [S5 T8 profile](../results/profiles/snn_s6_final_S5_t8_gpu0_20260807.json)
- [S6 T8 profile](../results/profiles/snn_s6_final_S6_t8_gpu0_20260807.json)

## 13. 后续优化边界

S6 后 T8 profile 的主要类别变为：

```text
ordinary W4A2  1313 us
fused FC1      1016 us
AA             1045 us
DyHT/pack       737 us
QKV state       353 us
```

继续优化 linear 时，下一步不应再简单缩小 CTA 或提前长距离预取 state。
更合理的方向是：

1. fragment-owner persistent state layout，使 FC1 能在不破坏 coalescing
   的前提下删除 shared transpose；
2. 跨 FC1 producer 与 FC2 consumer 统一 P/N layout，减少 fragment
   重排而不是增加单 kernel 寄存器 live range；
3. 针对 FC2 的 weight multicast/cluster 复用；M16 已证明单纯增加 CTA
   会因 weight traffic 退化；
4. 在 linear 已降低 20% 左右后，重新评估 AA 和 DyHT/pack，它们现在已
   与 fused FC1 同量级。

## 14. P/N 双 accumulator 与 W4 weight-plane 完全展开详解

本节解释 S6 中两个容易混淆的概念：

- `P/N 双 accumulator`：在同一个 W4 weight plane 内，同时保留正、
  负 activation 的两条独立 BMMA 累加链；
- `W4 weight-plane 完全展开`：把 4 次 weight-plane 运行时循环变成
  4 段编译期固定代码。

二者没有改变 W4A2 的数学结果，也没有减少理论 BMMA 次数。优化对象是
weight fragment 复用、指令依赖、地址计算和循环控制。

### 14.1 A2 activation 的 P/N 表示

当前 SNN activation 的离散值为：

$$
x\in\{-1,0,+1\}.
$$

kernel 没有把它存成普通二进制整数，而是拆成两个 1-bit plane：

$$
P=[x>0],\qquad N=[x<0],
$$

所以：

$$
x=P-N.
$$

| activation | P | N |
|---:|---:|---:|
| $+1$ | 1 | 0 |
| $0$ | 0 | 0 |
| $-1$ | 0 | 1 |

这里的 `P/N` 是 activation 的正、负 bit mask，不是两个浮点矩阵。
每 32 个 activation bit 打包进一个 `uint32_t`。

### 14.2 W4 signed weight 的四个 bit-plane

INT4 weight 使用 four-bit two's-complement，范围为：

$$
w\in[-8,7].
$$

令四个二进制 plane 为 $W_0,W_1,W_2,W_3$，则：

$$
w=W_0+2W_1+4W_2-8W_3.
$$

四个 plane 的系数为：

$$
(c_0,c_1,c_2,c_3)=(1,2,4,-8).
$$

其中 $W_3$ 是符号位，因此系数是 $-8$。weight pack 在
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L48)
中逐 bit 提取 plane，系数生成位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L59)。

将 A2 的 P/N 表示和 W4 bit-plane 合并，一个输出点的整数 dot product
可以写成：

$$
Y=
\sum_{b=0}^{3} c_b
\left[
\operatorname{popcount}(P\land W_b)
-
\operatorname{popcount}(N\land W_b)
\right].
$$

这正是当前 W4A2 BMMA mainloop 实现的数学式。

### 14.3 一个完整的数值例子

设：

$$
X=[+1,0,-1,+1],\qquad W=[3,-2,5,-8].
$$

activation 被编码为：

$$
P=[1,0,0,1],\qquad N=[0,0,1,0].
$$

四个 INT4 weight 的补码分别为：

| weight | INT4 bits |
|---:|:---:|
| 3 | 0011 |
| -2 | 1110 |
| 5 | 0101 |
| -8 | 1000 |

所以四个 weight plane 为：

$$
\begin{aligned}
W_0&=[1,0,1,0],\\
W_1&=[1,1,0,0],\\
W_2&=[0,1,1,0],\\
W_3&=[0,1,0,1].
\end{aligned}
$$

每个 plane 的 P/N popcount 差为：

$$
\begin{aligned}
d_0 &= 1-1=0,\\
d_1 &= 1-0=1,\\
d_2 &= 0-1=-1,\\
d_3 &= 1-0=1.
\end{aligned}
$$

组合四个 plane：

$$
Y=1d_0+2d_1+4d_2-8d_3=0+2-4-8=-10.
$$

直接进行整数点积同样得到：

$$
1\times3+0\times(-2)+(-1)\times5+1\times(-8)=-10.
$$

因此这种分解不是近似计算，而是对当前 INT4/A2 离散值的严格等价重写。

### 14.4 BMMA accumulator 是什么

当前 kernel 使用：

```text
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
```

其核心语义为：

$$
D=C+\operatorname{popcount}(A\land B).
$$

这里的 `C/D` 是 accumulator。一次 `m16n8k256` BMMA：

- 输入一个 $16\times256$ 的 1-bit A fragment；
- 输入一个 $256\times8$ 的 1-bit B fragment；
- 输出一个 $16\times8$ 的 INT32 tile；
- 每个 warp thread 为一个输出 fragment 保存 4 个 INT32 accumulator
  寄存器。

本项目的 PTX 封装位于
[`bmma.cuh`](../src/bmma.cuh#L53)。NVIDIA PTX ISA 也给出了
`m16n8k256.s32.b1.b1.s32.and.popc` 的 fragment 和寄存器定义：
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/archive/11.1.0/parallel-thread-execution/index.html)。

### 14.5 S5 的串行 P/N accumulator

S5 对每一个 weight plane 串行执行：

```text
partial = 0
partial = BMMA(P, W_plane, partial)
total += coefficient * partial

partial = 0
partial = BMMA(N, W_plane, partial)
total -= coefficient * partial
```

其优点是 P 和 N 复用同一套 `partial` 寄存器，寄存器压力低。缺点是：

1. P 完成并合并之后才开始 N，形成一条较长的 accumulator 依赖链；
2. P/N 使用同一个 weight fragment，但源代码路径会分别读取 shared
   weight fragment；
3. 两个 activation sign 分别执行循环、地址和结果合并逻辑；
4. scheduler 同时可见的独立 BMMA 指令较少。

### 14.6 S6 的 P/N 双 accumulator

S6 对一个 weight plane 同时声明：

```cpp
int partial_positive[G::MT][G::NT][4];
int partial_negative[G::MT][G::NT][4];
```

实现位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L479)。

对一个 K256 fragment，执行过程变为：

```text
load W_plane fragment once
load P fragment
load N fragment

partial_positive = BMMA(P, W_plane, partial_positive)
partial_negative = BMMA(N, W_plane, partial_negative)
```

两个 BMMA 位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L537)。
完成当前 weight plane 后再计算：

$$
total\mathrel{+}=
c_b\left(partial_{P}-partial_{N}\right).
$$

合并代码位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L546)。

这里的“双 accumulator”不是两个新的硬件计算单元，也不是 CUDA
double buffering。它表示同一个 warp 在寄存器中保留两套逻辑独立的
INT32 accumulator fragment。

### 14.7 为什么双 accumulator 可能更快

串行路径的依赖关系近似为：

```text
BMMA P0 -> BMMA P1 -> combine P
                         |
                         v
BMMA N0 -> BMMA N1 -> combine N
```

双 accumulator 路径则有两条独立依赖链：

```text
BMMA P0 -> BMMA P1
BMMA N0 -> BMMA N1
```

`BMMA(P)` 写 `partial_positive`，`BMMA(N)` 写
`partial_negative`，二者不存在 register RAW dependency。warp
scheduler 可以在 P accumulator 结果尚未 ready 时发射使用 N
accumulator 的指令，从而提高 instruction-level parallelism。

“交错发射”不表示两个 BMMA 在同一个时钟周期内由一个 warp 完全同时
执行。实际收益取决于：

- Tensor Core pipeline 的发射吞吐和延迟；
- scoreboard 是否能看到独立寄存器依赖；
- shared-memory load 是否已经完成；
- 当前 SM 的 warp/CTA residency；
- 增加 accumulator 后的寄存器压力。

此外，S6 将一个 K256 的 weight fragment 读入寄存器一次，然后同时提供给
P 和 N 两个 BMMA，减少了 shared-memory operand load 和地址计算。

NVIDIA CUTLASS 对高性能 GEMM 的说明同样强调独立数学指令、register
fragment、software pipeline 和 operand reuse；它也指出 accumulator
经常占用大量寄存器，因此需要在 ILP 与 occupancy 之间权衡：
[CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。

### 14.8 M32xN64 CTA 中的寄存器代价

当前 M32xN64 geometry 中，一个 warp 负责两个 `m16n8` 输出 fragment：

- 一个 `m16n8` fragment 每线程包含 4 个 INT32 accumulator；
- 两个 fragment 对应每线程 8 个 INT32 accumulator。

源码层面的主要 accumulator live set 为：

| 版本 | `total` | temporary partial | 合计 |
|---|---:|---:|---:|
| S5 串行 P/N | 8 | 8 | 16 个 INT32 |
| S6 双 accumulator | 8 | P 8 + N 8 | 24 个 INT32 |

因此双 accumulator 在 mainloop 局部作用域内理论上增加每线程约 8 个
INT32 临时寄存器。最终 kernel 的实际 register count 仍需以
`ptxas -v` 或 Nsight Compute 为准，因为地址、load fragment、predicate
和 epilogue 状态也会占用寄存器。

如果这部分增量使 CTA residency 从每 SM 2 个下降到 1 个，双 accumulator
就可能变成负优化。S6 当前 M32xN64 配置没有跨过不利的 occupancy 阈值，
所以 weight reuse 和 ILP 收益大于寄存器代价。

### 14.9 双 accumulator 没有减少 BMMA 次数

每个 W4 weight plane 仍然需要：

```text
一组 P BMMA
一组 N BMMA
```

四个 weight plane 仍然需要 8 组 binary matrix product。减少或改善的是：

- shared weight fragment 重复读取；
- accumulator 串行依赖；
- 部分循环、地址和合并指令；
- scheduler 可见的独立 BMMA 数量。

因此不能将 S6 的收益解释成“计算量减半”。

### 14.10 W4 weight-plane 完全展开是什么

S5 基线对 weight plane 使用运行时循环并明确禁止展开：

```cpp
#pragma unroll 1
for (int weight_plane = 0; weight_plane < 4; ++weight_plane) {
    ...
}
```

S6 使用：

```cpp
#pragma unroll
for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
    ...
}
```

计算循环位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L478)。
由于 `WEIGHT_BITS=4` 是模板编译期常量，编译器可以将其生成成近似四段
固定代码：

```text
plane 0: coefficient = +1, fixed shared/global offset
plane 1: coefficient = +2, fixed shared/global offset
plane 2: coefficient = +4, fixed shared/global offset
plane 3: coefficient = -8, fixed shared/global offset
```

CUDA 官方文档规定：当 trip count 是常量时，无参数的
`#pragma unroll` 请求完全展开，而 `#pragma unroll 1` 禁止展开：
[CUDA `#pragma unroll` 文档](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)。

### 14.11 完全展开的优化来源

展开后，以下内容都可以被编译器常量化：

- `weight_plane * FRAG_B_BLOCK` 地址偏移；
- weight plane 的 shared-memory 基地址；
- `{+1,+2,+4,-8}` 系数；
- 第四个 plane 的负号；
- loop counter、比较和 back branch。

编译器因而有机会：

1. 用固定立即数、shift/add 或简化后的整数指令实现 plane 系数；
2. 删除动态 plane 索引和循环控制；
3. 更直接地分配、复用 accumulator 寄存器；
4. 在更大的静态指令窗口中调度 shared load、BMMA 和 INT32 combine；
5. 避免短循环中的 branch/predicate 开销。

这些是编译器获得的优化机会，不代表每项都会以固定形式出现在最终
SASS 中；最终仍应使用 `cuobjdump`/`nvdisasm` 和 Nsight Compute 验证。

### 14.12 “展开”不是把 W4 解压成 INT8

完全展开只改变生成的控制流和机器代码。weight 在 global/shared memory
中仍然是四个独立的 1-bit plane：

```text
W0 plane
W1 plane
W2 plane
W3 plane
```

它没有：

- 将 weight 解压成 INT8 或 INT32；
- 在 global memory 中复制四份完整整数 weight；
- 增加单个 weight 的理论存储位数；
- 改变 weight scale 或量化值。

因此这里的“完全展开”是 code unrolling，不是 data expansion。

### 14.13 不会同时长期保留四个 plane 的八套 accumulator

虽然编译器生成了四段 plane 代码，但当前源代码只在一个 weight plane
内部保留：

```text
partial_positive
partial_negative
```

完成该 plane 并合并到 `total` 后，下一 plane 可以复用相同物理寄存器。
当前实现不是：

```text
4 weight planes x 2 signs = 8 套长期存活 accumulator
```

而是：

```text
每次 1 weight plane x 2 signs
```

这避免了过高的 register live range。

### 14.14 完全展开的代价和适用边界

完全展开也存在代价：

- SASS 代码和二进制体积增加；
- instruction-cache 压力增加；
- 编译时间增加；
- 编译器可能扩大部分变量的 live range；
- plane 数较多时可能增加 register spilling 风险。

W4 只有四次固定循环，是比较适合完全展开的情况。若扩展到 W8 或更高
bit width，应重新对比：

```text
完全展开
部分展开，例如 unroll 2/4
保留短循环
```

不能直接假定 plane 越多，完全展开越快。

### 14.15 两个优化如何配合

可以把 W4A2 的计算空间理解为：

| | activation P | activation N |
|---|---|---|
| weight plane W0 | positive accumulator | negative accumulator |
| weight plane W1 | positive accumulator | negative accumulator |
| weight plane W2 | positive accumulator | negative accumulator |
| weight plane W3 | positive accumulator | negative accumulator |

当前实现没有同时保存整张表：

- P/N 双 accumulator 在横向处理同一 plane 的 P/N；
- weight-plane unroll 在纵向把 W0--W3 的控制流编译期固定；
- 一个 plane 完成后立即将 P/N 差值合并到长期 `total`。

这是 weight reuse、ILP、代码大小和寄存器压力之间的折中。

### 14.16 文献支持与表述边界

以下文献或官方资料直接支持组成 S6 的基础原理：

1. **Bit-serial/bit-plane 矩阵乘。** BISMO 将多比特整数矩阵乘表示为
   带权二值矩阵乘之和，并使用 AND+popcount 实现二值点积；其 signed
   算法也包含补码符号 plane 的负系数：
   [BISMO](https://arxiv.org/abs/1806.08862)。
2. **NVIDIA b1 Tensor Core 指令。** PTX ISA 定义了当前 kernel 使用的
   `m16n8k256.s32.b1.b1.s32.and.popc`：
   [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/archive/11.1.0/parallel-thread-execution/index.html)。
3. **独立 accumulator、ILP 和寄存器权衡。** CUTLASS 文档讨论了独立
   数学指令、register fragment、software pipeline，以及 accumulator
   寄存器压力与 occupancy 的关系：
   [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。
4. **固定循环完全展开。** CUDA Programming Guide 定义了
   `#pragma unroll` 的语义：
   [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)。
5. **低 bit 类型到 GPU 的映射。** Ladder/BitBLAS 研究如何把自定义
   低精度类型变换成适合 GPU memory hierarchy 和硬件矩阵指令的布局及
   pipeline：
   [Ladder, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/wang-lei)。

需要注意，`P/N dual accumulator` 是本项目对 S6 具体实现的工程命名。
尚未发现论文用完全相同的名称描述以下完整组合：

```text
ternary P/N activation
+ W4 two's-complement bit planes
+ NVIDIA b1 BMMA
+ 每个 W plane 的双 accumulator
+ shared weight fragment reuse
```

因此对外写作时，建议表述为：

> 基于 bit-serial signed GEMM 分解，在 NVIDIA binary Tensor Core
> mainloop 中为正、负 activation plane 构造独立 accumulator chain，
> 复用同一个 weight-plane fragment，并完全展开固定的四个 W4 plane。

不要表述成“直接复现某篇论文的 P/N 双 accumulator 算法”。

### 14.17 推荐检索关键词

| 检索目标 | 推荐英文关键词 |
|---|---|
| Bit-plane GEMM 基础 | `bit-serial matrix multiplication bit-plane decomposition` |
| Signed bit-plane | `two's complement bit-plane matrix multiplication signed integer` |
| AND+popcount GEMM | `binary matrix multiplication AND popcount` |
| NVIDIA b1 Tensor Core | `mma.sync.aligned.m16n8k256 b1 b1 and.popc` |
| P/N ternary 表示 | `ternary activation positive negative bit planes P N` |
| 直接搜索分解式 | `"x = P - N" ternary matrix multiplication` |
| 搜索 P/N popcount | `"popcount(P & W)" "popcount(N & W)"` |
| 独立 accumulator | `independent accumulator chains tensor core GEMM` |
| 隐藏 MMA 延迟 | `multiple accumulators latency hiding CUDA MMA` |
| Weight operand reuse | `shared memory operand reuse warp level MMA` |
| 寄存器/occupancy | `tensor core accumulator register pressure occupancy` |
| 固定循环展开 | `CUDA GEMM loop unrolling compile time specialization` |
| W4A2 GPU kernel | `W4A2 bit serial GEMM GPU tensor core` |
| GPU 低 bit 库 | `BitBLAS mixed precision GPU bit-level` |
| 低 bit 编译器 | `Ladder low precision tensor transformation GPU` |
| 经典 bit-serial 工作 | `BISMO bit serial matrix multiplication` |

与当前 S6 最接近的组合检索式为：

```text
ternary activation P N bitplanes int4 weight binary tensor core
```

```text
signed bit serial W4A2 GEMM mma and popc GPU
```

```text
independent accumulator chains bmma tensor core
```

## 15. S6 在一个 SM 驻留多个 CTA 后的寄存器余量

本节回答以下问题：

> S6 使用 P/N 双 accumulator 后，一个 SM 同时驻留多个 CTA 时还有多少
> 寄存器余量，后续还能否用更多寄存器换取预取或更高 ILP？

结论是：

- 普通 QKV、projection、FC2 当前由 double-buffer shared memory 限制为
  2 CTA/SM，不是寄存器受限；在不改变当前 2 CTA residency 的前提下，
  仍有约 70--78 registers/thread 的理论余量；
- fused FC1 理论允许 4 CTA/SM，寄存器和 shared memory 同时到达 4 CTA
  阈值；若坚持保留 4 CTA，只能再增加 3 registers/thread；
- 当前 FC1 网格只有 384 CTA，在 128 个 SM 上实际正好是 3 CTA/SM。
  如果生成仅服务当前 FC1 shape 的 3-CTA 专用模板，寄存器可以从 61
  增加到 80，即有 19 registers/thread 的实际可利用空间；
- 未保留的完整 state-prefetch FC1 使用 94 registers/thread，只允许
  2 CTA/SM，这正是它成为负优化的重要原因之一。

### 15.1 测量方法

本节数据来自两种相互核对的方法：

1. 对最终 S6 extension 执行 `cuobjdump --dump-resource-usage`，取得每个
   模板实例的最终 `REG` 数，而不是只按 CUDA 源码中的 accumulator 数组
   估算；
2. 使用 Nsight Compute 的 `LaunchStats` 和 `Occupancy` section，重新
   profile 以下五个实际 S6 launch：

   ```text
   QKV                 M197 x K768  x N2304
   projection          M197 x K768  x N768
   FC2                 M197 x K3072 x N768
   fused FC1 init      M197 x K768  x N3072
   fused FC1 steady    M197 x K768  x N3072
   ```

采样 GPU 为 NVIDIA GeForce RTX 4090，compute capability 8.9。

### 15.2 RTX 4090 每个 SM 的资源

RTX 4090 当前设备具有 128 个 SM。Ada SM 与本节有关的资源为：

| 资源 | 每 SM 容量 |
|---|---:|
| 32-bit register | 65,536 |
| 最大 resident warp | 48 |
| shared memory | 100 KiB |
| 最大 CTA | 24 |

Ada 驱动还为每个 CTA 保留 1 KiB shared memory。因此 kernel 的实际
per-CTA shared 占用应按以下方式计算：

$$
S_{\mathrm{CTA}}=
S_{\mathrm{dynamic}}+1\text{ KiB}.
$$

硬件参数可参考
[NVIDIA Ada Tuning Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)。

S6 W4A2 主 kernel 使用：

```cpp
constexpr int N_THREADS = 256;
```

并声明：

```cpp
__launch_bounds__(N_THREADS, 2)
```

实现位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L266)。
每个 CTA 有：

$$
256/32=8\text{ warps}.
$$

所以 warp 数给出的上限为：

$$
48/8=6\text{ CTA/SM}.
$$

最终 residency 是 register、shared memory、warp 和硬件 CTA 上限中的
最小值。

### 15.3 寄存器不是按源码值逐个分配

GPU register allocation 存在粒度取整。当前架构下，一个 warp 使用的
寄存器数量按 256 registers 向上取整。对 256-thread、8-warp CTA，
可以写成：

$$
R_{\mathrm{allocated/thread}}
=
8\left\lceil
\frac{R_{\mathrm{reported/thread}}}{8}
\right\rceil .
$$

因此：

| ptxas/NCU 报告值 | 实际分配档位 |
|---:|---:|
| 50 | 56 |
| 51 | 56 |
| 58 | 64 |
| 61 | 64 |
| 65 | 72 |
| 73 | 80 |
| 81 | 88 |
| 89 | 96 |

例如，61 和 64 registers/thread 的物理分配量相同；从 64 增加到 65
才会跨入下一个 allocation bucket。register allocation 粒度的说明可参考
[CUDA Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-best-practices-guide/index.html)。

### 15.4 最终 S6 kernel 的实际资源数据

最终 cubin 和 Nsight Compute 给出的结果为：

| kernel | 报告 register/thread | 分配档位 | register/CTA | dynamic + driver shared/CTA |
|---|---:|---:|---:|---:|
| QKV | 50 | 56 | 14,336 | 40 + 1 = 41 KiB |
| projection | 51 | 56 | 14,336 | 44 + 1 = 45 KiB |
| FC2 | 58 | 64 | 16,384 | 40 + 1 = 41 KiB |
| fused FC1 init | 61 | 64 | 16,384 | 24 + 1 = 25 KiB |
| fused FC1 steady | 61 | 64 | 16,384 | 24 + 1 = 25 KiB |

projection 多出的 4 KiB dynamic shared memory 是 FP16 transpose buffer。
普通 dense linear 使用两个 shared-memory pipeline stage；fused FC1 为
单 stage，并保留 4 KiB FP16 shared transpose。

### 15.5 QKV 的 CTA 上限

QKV 的 register 上限为：

$$
\left\lfloor
\frac{65536}{14336}
\right\rfloor=4\text{ CTA}.
$$

shared-memory 上限为：

$$
\left\lfloor
\frac{102400}{41984}
\right\rfloor=2\text{ CTA}.
$$

因此：

```text
register limit = 4 CTA
shared limit   = 2 CTA
warp limit     = 6 CTA
最终           = 2 CTA/SM
```

理论 occupancy 为：

$$
\frac{2\times8}{48}=33.33\%.
$$

本次 Nsight Compute 采样的 achieved occupancy 为 29.76%。

两个 resident CTA 实际分配：

$$
2\times14336=28672
$$

个 register，尚有：

$$
65536-28672=36864
$$

个物理 register 未分配，占 register file 的 56.25%。

### 15.6 Projection 的 CTA 上限

projection 的资源上限为：

```text
register limit = 4 CTA
shared limit   = 2 CTA
warp limit     = 6 CTA
最终           = 2 CTA/SM
```

两个 CTA 使用 28,672 个 register，仍有 36,864 个未分配。限制其第三个
CTA 的是 45 KiB/CTA shared memory，而不是 51 registers/thread。

### 15.7 FC2 的 CTA 上限

FC2 的资源上限为：

```text
register limit = 4 CTA
shared limit   = 2 CTA
warp limit     = 6 CTA
最终           = 2 CTA/SM
```

两个 CTA 使用：

$$
2\times16384=32768
$$

个 register，仍有 32,768 个未分配，正好是整个 register file 的 50%。

### 15.8 Fused FC1 的 CTA 上限

FC1 的 register 使用为：

$$
4\times16384=65536.
$$

shared-memory 使用为：

$$
4\times25\text{ KiB}=100\text{ KiB}.
$$

所以：

```text
register limit = 4 CTA
shared limit   = 4 CTA
warp limit     = 6 CTA
最终           = 4 CTA/SM
```

理论 occupancy 为：

$$
\frac{4\times8}{48}=66.67\%.
$$

本次 Nsight Compute 采样结果为：

| FC1 状态 | achieved occupancy | achieved active warps/SM |
|---|---:|---:|
| initialize | 44.30% | 21.26 |
| steady | 41.51% | 19.93 |

低于理论值的主要原因不是额外的静态资源限制，而是当前 grid 只有 384
个 CTA、warp 生命周期不完全重叠，以及 FC1 epilogue 中不同线程的工作
结束时间不完全一致。

### 15.9 按当前资源上限计算的寄存器余量

如果只要求“不降低当前由所有资源共同决定的 CTA 上限”，各 kernel 的
register/thread 理论上可以增加到：

| kernel | 当前 register/thread | 当前最终 CTA/SM | 保持该 CTA 数的最大值 | 理论余量 |
|---|---:|---:|---:|---:|
| QKV | 50 | 2 | 128 | +78 |
| projection | 51 | 2 | 128 | +77 |
| FC2 | 58 | 2 | 128 | +70 |
| fused FC1 | 61 | 4 | 64 | +3 |

普通 linear 看起来可以使用很多额外 register，是因为 shared memory 已经
先把它们限制在 2 CTA/SM。只要不超过 128 registers/thread，register
不会让它们从 2 CTA 进一步下降到 1 CTA。

这不表示应该主动把 register 用到 128。额外 register 只有在能够减少
load、缩短 dependency chain 或增加有效 ILP 时才有意义；盲目扩大 live
range 仍可能造成调度压力、代码膨胀或 spill 风险。

### 15.10 如果希望未来恢复 4 CTA，普通 linear 只能用到 64

普通 linear 当前虽然只能驻留 2 CTA，但 register 侧都具备 4 CTA 能力。
如果后续计划通过减少 shared memory 将 residency 提升到 3 或 4 CTA，
就不能按照上一节的 128-register 阈值使用余量。

保持 register 侧仍允许 4 CTA 时，分配档位不能超过64：

| kernel | 当前 register/thread | 保留 register-limit=4 CTA 的余量 |
|---|---:|---:|
| QKV | 50 | +14，可到64 |
| projection | 51 | +13，可到64 |
| FC2 | 58 | +6，可到64 |
| fused FC1 | 61 | +3，可到64 |

因此存在两种不同的优化边界：

```text
边界 A：接受普通 linear 长期为 2 CTA
        -> register 可增加到 128/thread

边界 B：准备减少 shared，未来恢复 3/4 CTA
        -> register 应控制在 64/thread 以内
```

后续设计必须先明确采用哪一个目标，不能把两种余量混为一谈。

### 15.11 实际 grid 没有为所有 kernel 提供多个 CTA/SM

资源允许的 CTA 数并不等于当前 ViT-B shape 实际能提供的 CTA 数：

| kernel | grid CTA 数 | 128 SM 上的平均 CTA/SM |
|---|---:|---:|
| QKV | 252 | 1.97 |
| projection | 84 | 0.656 |
| FC2 | 84 | 0.656 |
| fused FC1 | 384 | 3.00 |

QKV 的 252 个 CTA 接近：

$$
128\times2=256,
$$

因此几乎可以实际形成 2 CTA/SM。

projection 和 FC2 各自只有84个 CTA，小于128个 SM。这意味着当前 launch
中：

- 最多只有84个 SM 各执行一个 CTA；
- 其余44个 SM 没有该 kernel 的工作；
- 实际不存在“每个 active SM 同时执行两个 projection/FC2 CTA”的情况。

所以 projection/FC2 当前更突出的问题是 grid parallelism 不足，而不是
register 不够。增加每 CTA register 不会让空闲的44个 SM 获得工作。

### 15.12 当前 FC1 shape 实际还有 19 registers/thread 可用

FC1 grid 为：

$$
384/128=3\text{ CTA/SM}.
$$

虽然硬件资源理论允许4 CTA，但当前 shape 只会提供平均3 CTA/SM。三个
CTA 的 register allocation 为：

$$
3\times16384=49152,
$$

因此当前 grid 下每 SM 仍有：

$$
65536-49152=16384
$$

个物理 register 没有使用，占 register file 的25%。

若生成只服务当前 FC1 shape 的 3-CTA 专用模板，保持3 CTA所允许的最大
register 数为：

$$
\frac{65536}{3\times256}=85.33.
$$

考虑8-register allocation bucket，安全上限为：

$$
80\text{ registers/thread}.
$$

所以 FC1 从当前61开始，可用于 shape-specialized 优化的实际余量为：

$$
80-61=19\text{ registers/thread}.
$$

可考虑生成：

```cpp
__launch_bounds__(256, 3)
```

的 FC1 专用实例，将这19个 register 用于：

- 部分 voltage/tracer state 预取；
- next-K operand fragment 预取；
- 保存少量 epilogue 状态；
- 减少重复地址计算；
- 在不降到2 CTA的前提下增加有限的 independent instruction chain。

这会把该模板的理论 resource limit 从4 CTA降为3 CTA，但当前固定 shape
本来就只有3 CTA/SM，因此不一定损失实际并行度。该判断仍需要正式
A/B benchmark，不能只凭 occupancy 推导直接启用。

### 15.13 完整 FC1 state prefetch 为什么是负优化

未保留的 `FC1_STATE_MODE=2 + dual P/N + fixed-K` 模板在最终 cubin 中
使用：

```text
94 registers/thread
```

其 allocation bucket 为96，每 CTA 分配：

$$
96\times256=24576
$$

个 register。每 SM 只能驻留：

$$
\left\lfloor
\frac{65536}{24576}
\right\rfloor=2\text{ CTA}.
$$

所以完整 state prefetch 会把 FC1 从：

```text
当前 shape：3 CTA/SM
理论资源：  4 CTA/SM
```

降为：

```text
2 CTA/SM
```

相应理论 occupancy 从66.67%降至33.33%，当前 shape 的静态并行度也从
3 CTA/SM降到2 CTA/SM。它隐藏的 state-load latency 不足以弥补这一损失，
因此实测成为负优化。

后续如果重新尝试 state prefetch，应把最终 `ptxas` 目标明确设为：

```text
register/thread <= 80
```

即只做 partial state prefetch，不能再次保存全部 state 索引和长 live-range
数组。

### 15.14 后续优化建议

普通 QKV/projection/FC2 有大量因 shared-memory 限制而“搁置”的 register
容量，可以测试：

1. next-K 的 register fragment 预取；
2. 更长但受控的 BMMA independent chain；
3. 在寄存器中延长只读 weight fragment 生命周期；
4. 用少量 register 缓存重复地址或 epilogue 常量。

但如果目标是把普通 linear 从2 CTA提升到3 CTA，核心工作是减少 shared
memory：

- QKV/FC2 需要将 per-CTA shared 从41 KiB降到约33.3 KiB以内，即减少
  约8 KiB；
- projection 需要从45 KiB降到约33.3 KiB以内，即减少约12 KiB。

直接删除 double buffering 虽然可将 shared memory 大幅降低，但此前
A/B 已证明 global-to-shared overlap 的损失大于 occupancy 收益。因此更
合理的方向是压缩 stage layout 或减少重复 staged operand，而不是直接
退回 single-stage。

fused FC1 则应采用两条明确边界：

```text
通用保守版本：
    register/thread <= 64
    保留理论 4 CTA/SM

当前 M197 x K768 x N3072 专用版本：
    register/thread <= 80
    保留实际 3 CTA/SM
```

当前最值得尝试的是第二种版本中的 partial state prefetch，而不是再次增加
完整 state-prefetch 数组。

## 16. K768/K3072 编译期专化详解

本节详细解释 S6 中：

```text
K768  -> FIXED_K_TILES=2
K3072 -> FIXED_K_TILES=6
```

的含义、实现方式和性能来源。

这里的 `K` 是 GEMM 的 reduction/in_features 维度，不是 Transformer
attention 中的 Key 矩阵。对于当前 ViT-B：

| linear | GEMM shape | reduction K |
|---|---|---:|
| QKV | $197\times768$ 乘 $768\times2304$ | 768 |
| projection | $197\times768$ 乘 $768\times768$ | 768 |
| FC1 | $197\times768$ 乘 $768\times3072$ | 768 |
| FC2 | $197\times3072$ 乘 $3072\times768$ | 3072 |

因此生产模型中的 W4A2 dense linear 只有两种 reduction length：

```text
K = 768
K = 3072
```

### 16.1 为什么主循环以 K512 为一个 tile

当前 W4A2 shared-memory stage 的 K 方向 tile 大小为：

```cpp
BK_BITS = 512;
BKW = BK_BITS / 32 = 16;
```

一个 `uint32_t` 保存32个 bit，所以每行一个 K512 tile 需要：

$$
512/32=16
$$

个 `uint32_t` word。

每次 `issue_tile()` 会将以下内容搬入一个 shared-memory stage：

```text
P activation 的 K512 tile
N activation 的 K512 tile
W0 的 K512 tile
W1 的 K512 tile
W2 的 K512 tile
W3 的 K512 tile
```

随后 `consume_tile()` 将一个 K512 tile 拆成两个 K256 slice：

```cpp
for (int ks = 0; ks < 2; ++ks)
```

这是因为实际使用的 binary Tensor Core atom 是：

```text
mma.sync.aligned.m16n8k256...b1.b1...and.popc
```

即一次 BMMA 消费 K256，而 shared-memory pipeline 一次组织 K512：

```text
一个 K512 shared tile
    = ks=0 的一个 K256 BMMA slice
    + ks=1 的一个 K256 BMMA slice
```

### 16.2 K768 为什么对应两个 K512 tile

packed activation/weight storage 的 K 维度按照 K512 对齐：

$$
K_{\mathrm{pad}}
=
\left\lceil\frac{K}{512}\right\rceil\times512.
$$

对于 K768：

$$
K_{\mathrm{pad}}
=
\left\lceil\frac{768}{512}\right\rceil\times512
=1024.
$$

所以：

```text
K768
  -> storage padded K1024
  -> 2 个 K512 tile
```

但这不表示 kernel 执行完整的 K1024 有效计算。真实 K768 包含：

$$
\left\lceil\frac{768}{256}\right\rceil=3
$$

个有效 K256 slice：

```text
K512 tile 0
    ks=0：K[0:256]       有效
    ks=1：K[256:512]     有效

K512 tile 1
    ks=0：K[512:768]     有效
    ks=1：K[768:1024]    无效 padding
```

kernel 使用：

```cpp
valid_k256 = min(2, k256_tiles - 2 * tile_index)
```

让第二个 K512 tile 只执行一个有效 K256 slice。无效的
`K[768:1024]` 不会产生 BMMA。

因此要区分：

```text
storage tile 数：2 个 K512
有效 BMMA K slice：3 个 K256
```

fixed-K 专化没有把 K768 错当成 K1024 计算。

### 16.3 K3072 为什么对应六个 K512 tile

K3072 可以被512整除：

$$
3072/512=6.
$$

所以：

```text
K3072
  -> 6 个 K512 tile
  -> 12 个有效 K256 BMMA slice
```

不存在 K tail：

| K512 tile | 有效 K256 slice |
|---:|---:|
| 0 | 2 |
| 1 | 2 |
| 2 | 2 |
| 3 | 2 |
| 4 | 2 |
| 5 | 2 |

### 16.4 Generic K loop 如何工作

未专化版本通过运行时参数计算：

```cpp
const int k_tiles = KW / BKW;
const int requested_k_tiles =
    kUseCoarseList ? tile_count[storage_m_block] : k_tiles;
const int active_k_tiles =
    max(0, min(requested_k_tiles, k_tiles));
```

随后执行运行时循环：

```cpp
if (active_k_tiles > 0) {
    issue_tile(0, ...);
}

for (int t = 0; t < active_k_tiles; ++t) {
    if (t + 1 < active_k_tiles) {
        issue_tile(t + 1, ..., (t + 1) & 1);
        wait_prior(1);
    } else {
        wait_prior(0);
    }

    consume_tile(..., t & 1);
}
```

即使 dense 模式下 `kUseCoarseList=false`，以下量仍然来自 runtime：

- `KW`；
- `k_tiles`；
- `active_k_tiles`；
- loop trip count；
- `t + 1 < active_k_tiles`；
- `t & 1` 和 `(t + 1) & 1`；
- activation/weight tile address；
- 是否已经进入最后一个 tile。

因此 NVCC 不能完全展开 K loop，也不能为每个 iteration 固定
double-buffer stage 和最后一次 `wait_prior()` 行为。

### 16.5 FIXED_K_TILES 模板参数是什么

S6 在 kernel 模板中增加：

```cpp
template <
    ...,
    bool DUAL_A2_ACCUM = false,
    int FIXED_K_TILES = 0>
```

其中：

| `FIXED_K_TILES` | 含义 |
|---:|---|
| 0 | 使用通用 runtime K loop |
| 2 | 编译一个固定2次 K512 loop 的实例 |
| 6 | 编译一个固定6次 K512 loop 的实例 |

这不是运行时把一个普通变量赋值为2或6，而是让 NVCC 分别生成独立的
kernel symbol：

```text
wna2_fused_linear_kernel<..., FIXED_K_TILES=0>
wna2_fused_linear_kernel<..., FIXED_K_TILES=2>
wna2_fused_linear_kernel<..., FIXED_K_TILES=6>
```

这些实例在 extension build 时已经编译进 cubin。推理过程中只进行 host
dispatch，不会重新 JIT 编译，也不依赖 CUDA Graph 才能生效。

### 16.6 Fixed double-buffer mainloop 的执行过程

普通 dense QKV/projection/FC2 使用两个 shared-memory stage：

```text
stage 0
stage 1
```

fixed-K 路径先把 tile 0 发到 stage 0：

```cpp
issue_tile(0, ..., 0);
__pipeline_commit();
```

然后使用编译期常量循环：

```cpp
#pragma unroll
for (int t = 0; t < FIXED_K_TILES; ++t) {
    if (t + 1 < FIXED_K_TILES) {
        issue_tile(t + 1, ..., (t + 1) & 1);
        __pipeline_commit();
        __pipeline_wait_prior(1);
    } else {
        __pipeline_wait_prior(0);
    }

    __syncthreads();
    consume_tile(..., t & 1);
    __syncthreads();
}
```

实现位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L647)。

#### K768/FIXED=2 的静态时间线

编译器可以把循环理解成两段固定代码：

```text
prefetch tile 0 -> stage 0

t=0:
    prefetch tile 1 -> stage 1
    wait until tile 0 ready
    consume tile 0 from stage 0

t=1:
    不再发起 next tile
    wait until tile 1 ready
    consume tile 1 from stage 1
```

其中：

```text
t=0 的 stage = 0
t=1 的 stage = 1
```

都是编译期常量。

#### K3072/FIXED=6 的静态时间线

```text
prefetch tile 0 -> stage 0

t=0: prefetch 1 -> S1, consume 0 -> S0
t=1: prefetch 2 -> S0, consume 1 -> S1
t=2: prefetch 3 -> S1, consume 2 -> S0
t=3: prefetch 4 -> S0, consume 3 -> S1
t=4: prefetch 5 -> S1, consume 4 -> S0
t=5: no next prefetch, consume 5 -> S1
```

编译器知道第5次 iteration 是最后一次，可以静态选择：

```text
前5次：wait_prior(1)
最后1次：wait_prior(0)
```

不再每次通过 runtime branch 判断。

### 16.7 Single-stage fused FC1 如何专化

fused FC1 使用一个 shared-memory stage，因此没有 stage 0/1 交替，但
仍然可以固定 K loop：

```cpp
#pragma unroll
for (int tile_index = 0;
     tile_index < FIXED_K_TILES;
     ++tile_index) {
    issue_tile(tile_index, valid_k256, 0);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();
    consume_tile(valid_k256, 0);
    __syncthreads();
}
```

实现位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L687)。

FC1 的 K768 路径因此生成两个固定的：

```text
issue -> wait -> sync -> consume -> sync
```

代码段。

### 16.8 编译器具体能够删除或常量化什么

`FIXED_K_TILES=2/6` 使编译器能够：

1. 删除 `active_k_tiles > 0` 判断；
2. 删除 runtime loop counter compare/back-branch；
3. 将 loop trip count 固定为2或6；
4. 将 `t`、`t+1`、`t&1` 和 `(t+1)&1` 常量化；
5. 将每次访问 stage 0/1 的选择固定；
6. 静态识别最后一个 tile；
7. 静态选择 `wait_prior(1)` 或 `wait_prior(0)`；
8. 将 `k_tiles` 固定为2或6，简化 activation/weight address multiply；
9. 扩大 NVCC 可用于安排 cp.async、shared load、BMMA 和 INT32 combine
   的静态指令窗口；
10. 删除 generic dense path 中只为任意 K 保留的部分控制状态。

这项优化不是减少必要的 W4A2 数学操作，而是将通用循环控制转化为固定
schedule。

### 16.9 当前专化没有完全常量化 K tail

一个重要实现边界是：当前模板只将 `FIXED_K_TILES` 设为2或6，kernel
参数中的 `K` 本身仍然是 runtime 参数：

```cpp
const int k256_tiles = (K + 255) / 256;
```

因此下面的 tail 计算仍保留部分 runtime 数据流：

```cpp
min(2, k256_tiles - 2 * tile_index)
```

host shape guard 保证 `FIXED_K_TILES=2` 实际只用于 K768，但 device
compiler 不会因为 host 端已经判断 `K==768`，就自动假设 kernel 参数
`K` 是编译期常量。

所以当前专化：

```text
已经固定：
    K512 tile 数 = 2/6
    loop schedule
    stage 交替
    last-tile branch

尚未完全固定：
    k256_tiles
    K768 最后一个 tile 的 valid_k256=1
```

未来可以进一步测试：

```cpp
template <int FIXED_K_BITS>
```

或显式生成：

```text
K_BITS=768
K_BITS=3072
```

的实例，使：

```text
K768  valid_k256 = {2, 1}
K3072 valid_k256 = {2, 2, 2, 2, 2, 2}
```

也成为编译期常量。但这会继续增加模板数量和代码体积，需要通过 SASS
及正式 A/B 判断是否仍有收益。

### 16.10 Fixed-K 不会减少 BMMA 数量

对一个输出 `m16n8` fragment，每个有效 K256 slice 仍需：

```text
4 个 W4 weight plane
x 2 个 activation sign（P/N）
= 8 次 BMMA
```

因此：

| K | 有效 K256 slice | 每输出 fragment 的 BMMA |
|---:|---:|---:|
| 768 | 3 | $3\times8=24$ |
| 3072 | 12 | $12\times8=96$ |

generic K loop 和 fixed-K loop 的必要 BMMA 数量完全相同。fixed-K
没有：

- 跳过任何有效 K；
- 减少 weight plane；
- 减少 P/N plane；
- 改变量化值；
- 改变 INT32 accumulator 的数学顺序；
- 把 K768 近似成更短的 K。

它减少的是 loop/control/address/scheduling overhead。

### 16.11 为什么 K3072 的收益更大

正式单算子消融结果为：

| kernel | 双 P/N + plane 展开 | 再加 fixed-K | 节省 | fixed-K speedup |
|---|---:|---:|---:|---:|
| QKV，K768 | 4.287 us | **4.101 us** | 0.186 us | 1.0454x |
| projection，K768 | 3.112 us | **2.980 us** | 0.132 us | 1.0443x |
| FC2，K3072 | 6.344 us | **5.931 us** | 0.413 us | 1.0696x |

K768 只有两个 K512 loop iteration，fixed-K 主要删除一个很短的 runtime
loop 和两个 iteration 的控制逻辑。

K3072 有六个 iteration。以下运行时工作原本会重复六次：

- loop compare/back-branch；
- next-tile 判断；
- stage index；
- tile address induction；
- wait-prior 分支；
- 部分 min/address 计算。

将六次 iteration 完全展开后，编译器得到更大的静态 schedule 窗口，因此
FC2 的收益达到约6.5%，高于 K768 的约4.3%。

这不表示 FC2 减少了更多 BMMA，而是更长的 generic K loop 提供了更多
可删除的控制和地址开销。

### 16.12 Fixed-K 对最终寄存器数量的影响

最终 cubin 中，普通 dual-P/N kernel 的寄存器变化为：

| kernel | dual P/N、runtime K | dual P/N、fixed-K | 变化 |
|---|---:|---:|---:|
| QKV | 65 | 50 | -15 registers/thread |
| projection | 63 | 51 | -12 registers/thread |
| FC2 | 65 | 58 | -7 registers/thread |

通常 loop unroll 可能增加 register pressure，但当前实现反而降低了最终
register count。原因是 generic 路径必须保留：

- runtime `active_k_tiles`；
- runtime induction variable；
- 动态 stage/address 状态；
- generic last-tile 控制；
- 更长的地址和 predicate live range。

fixed-K 路径删除这些状态后，NVCC 为当前2/6次固定 schedule 生成了更
紧凑的寄存器生命周期。

对普通 linear 来说，shared memory 仍然将实际 residency 限制在2 CTA，
所以这次寄存器下降没有直接把实际 CTA/SM 从2提升到4。其主要收益仍来自
更短的指令路径和更好的静态调度。不过它为后续压缩 shared memory、尝试
3/4 CTA 保留了更好的 register 条件。

### 16.13 Shape guard 为什么不可省略

固定 loop count 后，kernel 不再根据 runtime `KW` 决定执行多少次 outer
K loop。如果把 `FIXED_K_TILES=2` 错用于 K3072：

- 只会处理前两个 K512 tile；
- 后四个 tile 被遗漏；
- 输出数值错误。

如果把 `FIXED_K_TILES=6` 错用于 K768：

- kernel 会尝试访问不存在或不属于当前矩阵的后续 tile；
- 可能越界读取；
- 即使 padding 偶然可访问，结果合同也不再可靠。

因此 host dispatch 使用保守 shape guard：

```text
普通 K768：
    M == 197
    K == 768
    -> FIXED_K_TILES=2

FC2 K3072：
    M == 197
    K == 3072
    -> FIXED_K_TILES=6

fused FC1：
    M == 197
    N == 3072
    K == 768
    -> FIXED_K_TILES=2

其他 shape：
    -> FIXED_K_TILES=0
    -> generic runtime loop
```

普通 linear dispatch 位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L1475)，
FC1 dispatch 位于
[`w5a1_bgemm_kernel.cu`](../torch_extension/w5a1_bgemm_kernel.cu#L1284)。

这些 guard 不只是性能选择，也是 fixed-loop kernel 的正确性边界。

### 16.14 Fixed-K 与 W4 plane unroll 的区别

二者展开的是不同循环：

```text
W4 plane unroll：
    展开每个 K tile 内部的 4 个 weight plane

Fixed-K specialization：
    展开整个 GEMM reduction 方向的 2/6 个 K512 tile
```

嵌套关系为：

```text
K512 tile 0
    W0: BMMA(P), BMMA(N)
    W1: BMMA(P), BMMA(N)
    W2: BMMA(P), BMMA(N)
    W3: BMMA(P), BMMA(N)

K512 tile 1
    W0: ...
    W1: ...
    W2: ...
    W3: ...

...
```

W4 plane unroll 让系数 `{1,2,4,-8}` 和 plane 地址常量化；
fixed-K 让 tile 次数、double-buffer stage 和 pipeline timeline
常量化。两者相互独立，但组合后编译器能看到更大的静态 mainloop。

### 16.15 Fixed-K 的代价与适用边界

代价包括：

1. cubin 中增加 K2/K6 独立模板实例；
2. outer loop 完全展开使 SASS code size 增加；
3. K3072 会复制六段 issue/consume schedule，增加 instruction-cache
   压力；
4. extension build 时间和二进制体积增加；
5. 每增加一种 K shape，都需要新增实例和 dispatch guard；
6. sparse/coarse/fine 路径的 active tile 数取决于输入，不能直接固定为
   dense K2/K6 schedule。

当前适合专化的原因是：

- 生产模型只有 K768/K3072 两种热点；
- shape 稳定；
- dense W4A2 是主要 linear 路径；
- 模板数量仍然可控；
- 正式 A/B 已证明 K2/K6 都是正优化。

如果未来模型改为 K1024、K1536、K4096，或者 token/hidden shape 不再
固定，应先走 generic fallback，再为被证明确实是新热点的 K 单独增加
模板，不能为所有可能 K 盲目实例化。

### 16.16 准确理解这项优化

可以将 generic 和 fixed-K 的区别概括为：

```text
generic：
    “运行时告诉我有多少个 K512 tile，
     我在设备端循环并判断什么时候结束。”

fixed-K：
    “编译器已经知道这个 kernel 永远执行2次或6次，
     直接为每一次生成固定的 load/wait/consume schedule。”
```

它本质上是 shape specialization 和 static scheduling，不是新的量化算法，
也不是减少有效矩阵乘计算量。当前约4.3%--6.5%的单算子收益来自：

- 删除通用 K loop 控制；
- 常量化 stage/address；
- 缩短寄存器 live range；
- 改善 cp.async 与 BMMA 的静态调度；
- 降低最终 registers/thread。

## 17. RTX 4090 上 CTA 的 register/shared-memory 分配方法

### 17.1 先区分“资源可行”与“性能最优”

根据每个 SM 的 register、shared memory、warp 和 CTA 上限，可以用公式
精确计算一个 kernel 最多允许多少个 CTA 同时驻留。但是，这个结果只回答：

> 当前 kernel 配置在硬件上最多能驻留多少个 CTA？

它不能单独回答：

> register 和 shared memory 应该分配多少，kernel 才最快？

原因是二者存在相反的性能作用：

- 更大的 CTA tile 通常提高 global/shared 数据复用；
- 更多 register 可以容纳更多 accumulator、operand fragment 和预取状态；
- 更多 shared-memory stage 可以重叠 global load 与 BMMA；
- 但上述优化都会减少 resident CTA/warp，降低 occupancy；
- 更小的资源占用虽然提高 occupancy，却可能增加访存、同步和依赖等待。

因此合理方法是：

1. 用资源公式删除不可能或明显不合理的配置；
2. 用访存量、复用率和 pipeline 分析缩小候选集合；
3. 只在会改变 resident CTA 数量的资源临界点附近做 A/B benchmark；
4. 用 Nsight Compute 判断最终瓶颈。

### 17.2 RTX 4090 的 SM 资源

RTX 4090 属于 Ada、compute capability 8.9。每个 SM 的主要资源为：

| 资源 | 每 SM 上限 |
|---|---:|
| 32-bit register | 65,536 |
| resident warp | 48 |
| resident thread | 1,536 |
| resident CTA | 24 |
| shared memory | 100 KiB |
| 单 CTA shared memory | 最高 99 KiB |

CUDA 还会为每个 CTA 保留 1 KiB shared memory。因此 kernel 显式申请
24 KiB 时，occupancy 计算应按约 25 KiB/CTA，而不是 24 KiB/CTA。

这些参数来自
[NVIDIA Ada GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)。

### 17.3 由 register 计算 CTA/SM

设：

- 每个 CTA 的 thread 数为 $T_{\mathrm{CTA}}$；
- 编译器报告的 registers/thread 为 $R_t$；
- warp size 为 32；
- register allocation unit 为 $G_R$；
- 每个 SM 的 32-bit register 总数为 $R_{\mathrm{SM}}=65536$。

每个 CTA 的 warp 数为：

$$
W_{\mathrm{CTA}}
=
\left\lceil
\frac{T_{\mathrm{CTA}}}{32}
\right\rceil.
$$

register 不是按照源码变量逐个精确分配，而是按硬件 allocation unit
向上取整。当前 RTX 4090 配置中，一个 warp 的 register allocation unit
为 256。因此：

$$
G_R=256\text{ registers/warp}.
$$

每个 warp 的实际 register 分配量为：

$$
R_{\mathrm{warp,alloc}}
=
\left\lceil
\frac{32R_t}{G_R}
\right\rceil G_R.
$$

每个 CTA 的实际 register 分配量为：

$$
R_{\mathrm{CTA}}
=
W_{\mathrm{CTA}}R_{\mathrm{warp,alloc}}.
$$

由 register 限制的 resident CTA 数为：

$$
B_{\mathrm{reg}}
=
\left\lfloor
\frac{R_{\mathrm{SM}}}{R_{\mathrm{CTA}}}
\right\rfloor.
$$

CUDA Best Practices Guide 对 register allocation、allocation granularity
和 occupancy 的关系有官方说明：

[CUDA C++ Best Practices Guide: Occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)

实际使用时仍建议读取 Nsight Compute Occupancy Calculator 返回的
`reg_allocation_unit_size`，避免把某一代架构的分配粒度硬编码到跨架构
工具中。

### 17.4 由 shared memory 计算 CTA/SM

设：

- static shared memory 为 $S_{\mathrm{static}}$；
- dynamic shared memory 为 $S_{\mathrm{dynamic}}$；
- CUDA 每 CTA 保留量为 $S_{\mathrm{reserved}}=1\text{ KiB}$；
- shared-memory allocation unit 为 $G_S$；
- 每 SM shared memory 为 $S_{\mathrm{SM}}=100\text{ KiB}$。

每个 CTA 的实际 shared-memory 占用为：

$$
S_{\mathrm{CTA}}
=
\operatorname{roundUp}
\left(
S_{\mathrm{static}}
+S_{\mathrm{dynamic}}
+S_{\mathrm{reserved}},
G_S
\right).
$$

由 shared memory 限制的 resident CTA 数为：

$$
B_{\mathrm{smem}}
=
\left\lfloor
\frac{S_{\mathrm{SM}}}{S_{\mathrm{CTA}}}
\right\rfloor.
$$

这里必须使用实际选择的 shared-memory carveout。Ada 支持
0、8、16、32、64 或 100 KiB/SM；本文所有 S6 计算均采用当前 kernel
实际使用的 100 KiB 配置。

### 17.5 warp、thread、CTA 和 barrier 上限

由 warp 数限制的 resident CTA 数为：

$$
B_{\mathrm{warp}}
=
\left\lfloor
\frac{W_{\mathrm{SM}}}{W_{\mathrm{CTA}}}
\right\rfloor,
\qquad
W_{\mathrm{SM}}=48.
$$

由 thread 数限制的 resident CTA 数为：

$$
B_{\mathrm{thread}}
=
\left\lfloor
\frac{T_{\mathrm{SM}}}{T_{\mathrm{CTA}}}
\right\rfloor,
\qquad
T_{\mathrm{SM}}=1536.
$$

最终理论 resident CTA 数为：

$$
B_{\mathrm{active}}
=
\min
\left(
B_{\mathrm{reg}},
B_{\mathrm{smem}},
B_{\mathrm{warp}},
B_{\mathrm{thread}},
B_{\mathrm{hw}},
B_{\mathrm{barrier}}
\right).
$$

其中：

$$
B_{\mathrm{hw}}=24.
$$

如果 kernel 使用会消耗硬件 barrier slot 的异步 barrier 或 pipeline，
还必须考虑 $B_{\mathrm{barrier}}$。普通 `__syncthreads()` kernel 中通常
不是这一项先达到上限，但带 `cuda::barrier`、`cp.async` pipeline 或
cluster 的新 kernel 应使用官方 Occupancy Calculator，而不是只手算
register/shared memory。

理论 occupancy 为：

$$
\mathrm{Occupancy}_{\mathrm{theoretical}}
=
\frac{
B_{\mathrm{active}}W_{\mathrm{CTA}}
}{
W_{\mathrm{SM}}
}.
$$

CUDA 官方提供
`cudaOccupancyMaxActiveBlocksPerMultiprocessor()` 来直接计算
$B_{\mathrm{active}}$：

[CUDA Pro Tip: Occupancy API Simplifies Launch Configuration](https://developer.nvidia.com/blog/cuda-pro-tip-occupancy-api-simplifies-launch-configuration/)

### 17.6 当前 256-thread CTA 的 register 临界点

S6 使用：

$$
T_{\mathrm{CTA}}=256,
\qquad
W_{\mathrm{CTA}}=8.
$$

因此 warp/thread 上限最多允许：

$$
B_{\mathrm{warp}}
=
B_{\mathrm{thread}}
=
\frac{48}{8}
=
6\text{ CTA/SM}.
$$

对 256-thread CTA，register/thread 的物理分配档位是 8 的倍数：

$$
R_{\mathrm{alloc/thread}}
=
8
\left\lceil
\frac{R_t}{8}
\right\rceil.
$$

希望保持不同 resident CTA 数量时，register 临界点为：

| 目标 resident CTA/SM | 最大实际分配 registers/thread | 编译器报告值应满足 |
|---:|---:|---:|
| 6 | 40 | $R_t\leq40$ |
| 5 | 48 | $R_t\leq48$ |
| 4 | 64 | $R_t\leq64$ |
| 3 | 80 | $R_t\leq80$ |
| 2 | 128 | $R_t\leq128$ |

因此优化 register 时，重点不是把 61 降到 60：

$$
61\rightarrow64\text{ allocation bucket},
$$

$$
60\rightarrow64\text{ allocation bucket}.
$$

二者没有改变 register residency。真正重要的是不要跨过 64：

$$
64\rightarrow64,
\qquad
65\rightarrow72.
$$

从 64 增加到 65，会让 register 允许的 resident CTA 数从 4 降到 3。
同理，80 增加到 81 会从 3 CTA/SM 降到 2 CTA/SM。

### 17.7 当前 256-thread CTA 的 shared-memory 临界点

采用 100 KiB shared-memory carveout，并计入 CUDA 保留的 1 KiB/CTA：

| 目标 resident CTA/SM | 每 CTA 总 shared 上限 | kernel 显式 shared 预算 |
|---:|---:|---:|
| 6 | 约 16.67 KiB | 约 15.67 KiB |
| 5 | 20 KiB | 19 KiB |
| 4 | 25 KiB | 24 KiB |
| 3 | 约 33.33 KiB | 约 32.33 KiB |
| 2 | 50 KiB | 49 KiB |

表中“显式预算”还需要按照实际 $G_S$ 向下对齐。例如，目标为
4 CTA/SM 时，S6 kernel 显式 shared memory 最多只能使用 24 KiB：

$$
4\times(24+1)\text{ KiB}
=
100\text{ KiB}.
$$

如果从 24 KiB 增加到略高于 24 KiB，就会从 4 CTA/SM 直接掉到
3 CTA/SM。这和 register 的 64/65 临界点属于同一种 occupancy cliff。

### 17.8 代入当前 S6 W4A2 tile

当前普通 W4A2 linear 使用：

$$
M_{\mathrm{CTA}}=32,
\qquad
N_{\mathrm{CTA}}=64,
\qquad
K_{\mathrm{tile}}=512.
$$

A2 activation 使用 positive/negative 两个 1-bit plane，因此单个 stage
的 activation shared memory 为：

$$
S_A
=
\frac{
2M_{\mathrm{CTA}}K_{\mathrm{tile}}
}{8}
=
\frac{2\times32\times512}{8}
=
4\text{ KiB}.
$$

W4 weight 使用四个 1-bit plane，因此单个 stage 的 weight shared memory
为：

$$
S_W
=
\frac{
4N_{\mathrm{CTA}}K_{\mathrm{tile}}
}{8}
=
\frac{4\times64\times512}{8}
=
16\text{ KiB}.
$$

一个 pipeline stage 总计：

$$
S_{\mathrm{stage}}
=
S_A+S_W
=
20\text{ KiB}.
$$

普通 QKV/FC2 使用 double buffering：

$$
S_{\mathrm{user}}
=
2S_{\mathrm{stage}}
=
40\text{ KiB}.
$$

计入 CUDA 保留量：

$$
S_{\mathrm{CTA}}
=
40+1
=
41\text{ KiB}.
$$

所以 shared memory 最多允许：

$$
B_{\mathrm{smem}}
=
\left\lfloor
\frac{100}{41}
\right\rfloor
=
2.
$$

QKV 当前为 50 registers/thread，向上取整到 56：

$$
R_{\mathrm{CTA}}
=
256\times56
=
14336.
$$

register 最多允许：

$$
B_{\mathrm{reg}}
=
\left\lfloor
\frac{65536}{14336}
\right\rfloor
=
4.
$$

因此最终为：

$$
B_{\mathrm{active}}
=
\min(4,2,6)
=
2,
$$

$$
\mathrm{Occupancy}_{\mathrm{theoretical}}
=
\frac{2\times8}{48}
=
33.33\%.
$$

这与第 15 节的 Nsight Compute 结果一致：普通 QKV/FC2 不是
register-limited，而是 double-buffer shared-memory limited。

projection 还包含 4 KiB FP16 transpose buffer：

$$
S_{\mathrm{CTA,proj}}
=
40+4+1
=
45\text{ KiB},
$$

仍然只能驻留 2 CTA/SM。

fused FC1 使用单 stage 加 4 KiB transpose：

$$
S_{\mathrm{CTA,FC1}}
=
20+4+1
=
25\text{ KiB},
$$

因此：

$$
B_{\mathrm{smem,FC1}}
=
\frac{100}{25}
=
4.
$$

FC1 的 61 registers/thread 向上取整到 64：

$$
B_{\mathrm{reg,FC1}}
=
\left\lfloor
\frac{65536}{256\times64}
\right\rfloor
=
4.
$$

所以 fused FC1 同时到达 register 和 shared-memory 的 4 CTA 临界点，
理论 occupancy 为：

$$
\mathrm{Occupancy}_{\mathrm{FC1}}
=
\frac{4\times8}{48}
=
66.67\%.
$$

### 17.9 为什么最大 occupancy 不是最终目标

可将 kernel 时间粗略写为：

$$
T(\theta)
\approx
\max
\left(
\frac{\mathrm{Operations}}{P_{\mathrm{effective}}(\theta)},
\frac{\mathrm{DRAM\ Bytes}}{BW_{\mathrm{DRAM,effective}}(\theta)},
\frac{\mathrm{Shared\ Bytes}}{BW_{\mathrm{shared,effective}}(\theta)}
\right)
+T_{\mathrm{sync}}
+T_{\mathrm{epilogue}}
+T_{\mathrm{tail}}.
$$

其中配置集合为：

$$
\theta
=
\left(
M_{\mathrm{CTA}},
N_{\mathrm{CTA}},
K_{\mathrm{tile}},
N_{\mathrm{warps}},
N_{\mathrm{stages}},
N_{\mathrm{accumulators}}
\right).
$$

问题在于有效计算吞吐和有效带宽还取决于：

- register 中是否有足够的独立 accumulator；
- BMMA 之间是否存在 RAW dependency；
- global-to-shared load 是否与计算重叠；
- shared-memory load 是否有 bank conflict；
- 是否发生 register spill；
- CTA grid 是否足以覆盖 128 个 SM；
- CTA tile 是否产生边界浪费；
- epilogue、同步和状态更新是否足够大。

因此 occupancy 只描述 warp residency，不直接描述 Tensor Core 利用率、
ILP、MLP、数据复用或同步代价。

NVIDIA Best Practices Guide 明确指出：更高 occupancy 不一定产生更高
性能；当 ILP 足够时，较低 occupancy 也可能隐藏延迟。Vasily Volkov 的
经典报告进一步展示了通过让每个 thread 计算更多输出、使用更多 register，
在更低 occupancy 下获得更高吞吐：

[Vasily Volkov, Better Performance at Lower Occupancy](https://www.nvidia.com/content/gtc-2010/pdfs/2238_gtc2010.pdf)

### 17.10 对 GEMM tile 的工程化资源模型

对量化 GEMM，一个 CTA 的 shared memory 可以先按下面的近似式估算：

$$
S_{\mathrm{user}}
\approx
N_{\mathrm{stages}}
\left(
\frac{
b_A M_{\mathrm{CTA}}K_{\mathrm{tile}}
}{8}
+
\frac{
b_W N_{\mathrm{CTA}}K_{\mathrm{tile}}
}{8}
\right)
+S_{\mathrm{epilogue}}
+S_{\mathrm{state}}.
$$

对当前 W4A2：

$$
b_A=2,
\qquad
b_W=4.
$$

register 可做结构性估算：

$$
R_t
\approx
R_{\mathrm{acc}}
+R_{\mathrm{operand}}
+R_{\mathrm{prefetch}}
+R_{\mathrm{address}}
+R_{\mathrm{epilogue}}
+R_{\mathrm{state}}.
$$

但 register 最终数量由 NVCC 的指令调度、live range、内联和模板展开共同
决定，必须以最终 cubin 的 `ptxas -v`、`cuobjdump` 或 Nsight Compute
结果为准，不能只根据 C++ 局部变量数量估计。

NVIDIA CUTLASS 的 GEMM 文档详细说明了 CTA/warp/thread tile、accumulator
register、shared-memory double buffering 和 register-fragment double
buffering之间的权衡：

[NVIDIA CUTLASS: Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)

### 17.11 建议采用“资源临界点搜索”而不是追求单一公式

对当前 S6，建议枚举有限的配置：

$$
\left(
M_{\mathrm{CTA}},
N_{\mathrm{CTA}},
K_{\mathrm{tile}},
N_{\mathrm{stages}},
N_{\mathrm{accumulators}}
\right),
$$

然后执行以下流程。

#### 第一步：编译并读取真实资源

记录：

- registers/thread；
- static/dynamic shared memory；
- spill load/store；
- threads/warps per CTA；
- barrier 数量。

#### 第二步：使用 Occupancy Calculator 过滤

计算：

$$
B_{\mathrm{reg}},
\quad
B_{\mathrm{smem}},
\quad
B_{\mathrm{warp}},
\quad
B_{\mathrm{active}}.
$$

优先删除：

- 发生 local-memory spill 的配置；
- 只有 1 CTA/SM 且没有明确高复用收益的配置；
- CTA grid 远小于 SM 数量的配置；
- tile 边界浪费过大的配置。

Nsight Compute 提供可脚本化的 Occupancy Calculator Python API：

[Nsight Compute Occupancy Calculator Python Interface](https://docs.nvidia.com/nsight-compute/OccupancyCalculatorPythonInterface/index.html)

#### 第三步：只测试会改变 residency 的临界点

256-thread CTA 的重点 register 档位为：

$$
40,\ 48,\ 64,\ 80,\ 128
\text{ registers/thread}.
$$

重点显式 shared-memory 档位约为：

$$
15.7,\ 19,\ 24,\ 32.3,\ 49
\text{ KiB/CTA}.
$$

这比逐个尝试 49、50、51、52 registers/thread 更有效，因为同一 allocation
bucket 内通常不会改变理论 residency。

“只测试改变并发度的 critical points”也有直接研究支持：

[Critical Points Based Register-Concurrency Autotuning for GPUs](https://www.pnnl.gov/publications/critical-points-based-register-concurrency-autotuning-gpus)

#### 第四步：检查 grid 是否足够

即使资源允许多个 CTA/SM，如果整个 kernel 的 CTA 数太少，也无法实现
理论 occupancy。定义：

$$
C_{\mathrm{grid}}
=
\frac{N_{\mathrm{CTA,total}}}{N_{\mathrm{SM}}}.
$$

RTX 4090 有 128 个 SM。当前 projection/FC2 只有 84 个 CTA：

$$
C_{\mathrm{grid}}
=
\frac{84}{128}
=
0.65625.
$$

这表示一次 kernel launch 中最多只有 84 个 SM 获得一个 CTA，其余 44 个
SM 没有工作。因此对 projection/FC2，单纯把理论 resident CTA 从 2 提升
到 3，并不能解决 grid underfill；更相关的方向是 tile 形状、跨层 fusion、
persistent CTA 或重新划分输出 tile。

#### 第五步：用 Nsight Compute 确认瓶颈

至少检查：

- register/shared/warp/block occupancy limit；
- theoretical 与 achieved occupancy；
- achieved active warps/SM；
- Tensor Core/BMMA pipe utilization；
- `long_scoreboard` 和 shared-memory dependency stall；
- shared-memory bank conflict；
- DRAM/L2 throughput；
- local load/store 和 spill；
- barrier/synchronization stall；
- grid 和 tail effect。

### 17.12 对下一轮 S6 优化的具体候选

普通 QKV/FC2 当前是：

```text
K512 tile
20 KiB/stage
2 stages
40 KiB explicit shared
41 KiB total shared
2 CTA/SM
```

值得比较的候选包括：

| 候选 | 目标显式 shared | 目标 CTA/SM | 主要风险 |
|---|---:|---:|---|
| 保持当前双缓冲 | 40 KiB | 2 | occupancy 较低 |
| 非对称/压缩流水 | 不超过约 32 KiB | 3 | pipeline 设计复杂 |
| 单 stage K512 | 20 KiB | 4 | 失去 load/BMMA overlap |
| 双 stage K256 | 约 20 KiB | 4 | tile 次数、同步和地址开销增加 |
| register fragment 预取 | shared 不变 | 2 | register 增长、live range 变长 |

此前 A/B 已证明直接删除 double buffering 是负优化，说明当前 kernel
从 global-to-shared overlap 得到的收益大于从 2 CTA 提升到 4 CTA 的收益。

因此下一步最值得研究的不是机械追求 4 CTA/SM，而是：

1. 保留至少一部分 next-tile 预取；
2. 将显式 shared memory 压到约 32 KiB 以下；
3. 保持 registers/thread 不超过 80；
4. 比较 2 CTA 双缓冲与 3 CTA 非对称流水；
5. 如果目标为 4 CTA，则同时满足：

$$
S_{\mathrm{user}}\leq24\text{ KiB},
\qquad
R_t\leq64.
$$

### 17.13 推荐阅读顺序

1. [Ada GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)：
   确认 RTX 4090 的硬件资源上限。
2. [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)：
   理解 register/shared memory、allocation granularity 与 occupancy。
3. [CUDA Occupancy API 官方博客](https://developer.nvidia.com/blog/cuda-pro-tip-occupancy-api-simplifies-launch-configuration/)：
   将 occupancy 计算接入 benchmark/autotuner。
4. [Nsight Compute Occupancy Calculator](https://docs.nvidia.com/nsight-compute/OccupancyCalculatorPythonInterface/index.html)：
   自动枚举并输出具体 limiter。
5. [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：
   理解 CTA tile、warp tile、register fragment 和 double buffering。
6. [Better Performance at Lower Occupancy](https://www.nvidia.com/content/gtc-2010/pdfs/2238_gtc2010.pdf)：
   理解 occupancy 与 ILP/register reuse 的权衡。
7. [Hong and Kim, MWP-CWP GPU Analytical Model](https://faculty.cc.gatech.edu/~hyesoon/hong_isca09.pdf)：
   从 memory-level 和 thread-level parallelism 建立性能模型。
8. [Critical Points Based Register-Concurrency Autotuning](https://www.pnnl.gov/publications/critical-points-based-register-concurrency-autotuning-gpus)：
   只在改变并发度的 register 临界点做搜索。

### 17.14 本节结论

资源公式能够准确回答 resident CTA 数：

$$
B_{\mathrm{active}}
=
\min
\left(
B_{\mathrm{reg}},
B_{\mathrm{smem}},
B_{\mathrm{warp}},
B_{\mathrm{thread}},
B_{\mathrm{hw}},
B_{\mathrm{barrier}}
\right).
$$

但性能最优配置仍然是一个受约束优化问题：

$$
\underset{\theta}{\operatorname{argmin}}\ T(\theta),
$$

其约束由 register/shared-memory residency 公式给出，其目标函数则受到
ILP、MLP、数据复用、软件流水、同步、bank conflict、grid 数量和 tail
effect 共同影响。

对当前 S6：

- 普通 QKV/FC2 是 shared-memory limited，40 KiB 双缓冲将其限制在
  2 CTA/SM；
- projection 同样是 shared-memory limited，而且 84-CTA grid 本身不足以
  覆盖 128 个 SM；
- fused FC1 同时位于 64 registers/thread 和 24 KiB 显式 shared 的
  4 CTA/SM 临界点；
- 普通 linear 如果目标是 3 CTA/SM，应同时满足显式 shared 不超过约
  32.3 KiB、register 不超过 80/thread；
- 如果目标是 4 CTA/SM，应同时满足显式 shared 不超过 24 KiB、
  register 不超过 64/thread；
- 最终选择必须由固定频率、相同输入和相同 replay 协议下的 A/B benchmark
  决定，不能仅按 occupancy 最大化。
