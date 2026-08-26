# SNN S10：全部融合 ST-BIF 神经元向量化优化与实测报告

## 1. 结论

S10 以 S7.5.3 为唯一基线，对网络中全部 **linear/attention 已融合 ST-BIF** 路径完成了
向量化实现、位级正确性验证和正反 capture 顺序 A/B。正式版本采用“逐路径按实测收敛”：

| 融合边界 | 每 timestep 数量 | S10 处理 | 正式状态 |
|---|---:|---|---|
| QKV + Q/K/V ST-BIF | 12 | half2 voltage、packed INT8 tracer、编译期 init/steady | 启用 |
| AA attention-state + after-attention ST-BIF + pack | 12 | 四路 INT8 update，init/steady 编译期专化 | 启用 |
| FC1 + ST-BIF + P/N pack | 12 | 实现 half2 两元素候选并 A/B | 候选变慢，默认关闭 |
| projection + residual + norm2 ST-BIF + pack | 12 | half2/char4；新增 init-only state 模板 | 启用 init 专化 |
| FC2 + residual + 下一 block norm1 ST-BIF + pack | 11 | half2/char4；新增 init-only state 模板 | 启用 init 专化 |

这里的“覆盖全部路径”不等于无条件打开同一种指令序列。FC1 本来就是
lane-per-channel 的 32 路 SIMT 并行，endpoint 本来已按四个相邻 channel 使用
half2/char4；强行再做 thread-local packed update 会增加拆包和依赖链。因此正式 S10
只默认启用实测正收益的 QKV、AA 和 endpoint init 专化；FC1 half2 grouping 与 endpoint
packed-predicate 两个负收益候选仍保留为可复现开关。

当前 Device-Tail 端到端结果为：

- T1：正反顺序分别为 `0.431396 -> 0.425527 ms` 与
  `0.432482 -> 0.424456 ms`，稳定节省 `5.87--8.03 us`；
- T2：节省 `56.11--56.39 us`，降低约 `5.93%--5.97%`；
- T8：节省 `364.63--380.51 us`，降低约 `8.86%--9.20%`；
- ImageNet 1000 张的 T1--T8 logits 逐值完全一致，Top-1 曲线完全一致。

## 2. 正确的 ST-BIF 向量化对象

设归一化后的输入为 `x`，voltage 为 `v`，INT8 tracer 为 `r`，上下界为
`qmin/qmax`。每个元素仍严格执行：

$$
u_t = \operatorname{FP16}\left(v_t +
\operatorname{FP16}\left(x_t \cdot \theta^{-1}\right)\right),
$$

$$
s_t =
\begin{cases}
+1, & u_t \ge 1 \land r_t < q_{\max},\\
-1, & u_t < 0 \land r_t > q_{\min},\\
0, & \text{otherwise},
\end{cases}
$$

$$
v_{t+1}=\operatorname{FP16}(u_t-s_t),
\qquad
r_{t+1}=r_t+s_t.
$$

S10 不改变阈值、比较符号、正 spike 优先级、FP16 舍入点、tracer 饱和语义和
P/N fragment 布局。优化对象只是一次指令处理的元素数量、状态 IO 粒度和编译期
不可变量。

## 3. 公共 `stbif_vec4` 原语

公共实现位于 `torch_extension/stbif_vec4.cuh`。四个有符号 INT8 tracer 被装入一个
`uint32_t`：

$$
R = r_0 \;|\; (r_1 \ll 8) \;|\; (r_2 \ll 16) \;|\; (r_3 \ll 24).
$$

核心操作为：

1. `__vcmplts4` 一次比较四个 `r_i < qmax`；
2. `__vcmpgts4` 一次比较四个 `r_i > qmin`；
3. 四个正/负 spike predicate 以每字节 `0xff/0x00` 表示；
4. `+1` 编码为 `0x01`，`-1` 编码为 `0xff`；
5. `__vadd4` 一次完成四个独立 INT8 tracer 更新，不允许跨 byte carry；
6. FP16 voltage 路径用两组 half2、`__hge2_mask`、`__hlt2_mask` 和
   `__byte_perm` 构造四个 spike，再用两条 `__hsub2` 更新四个 voltage。

公共 helper 的意义是统一位级语义；它不是要求每个 kernel 都采用相同的 thread 到
element 映射。

## 4. 各融合路径的实现

### 4.1 QKV + ST-BIF：正式启用

QKV 的一个 thread 原本就负责四个连续 channel，因此适合 thread-local vec4：

```text
W4A2 QKV Tensor Core mainloop
  -> shared FP16 Q/K/V tile
  -> 2 x half2 输入和 voltage 运算
  -> 1 x packed INT8 tracer 读/比较/更新/写
  -> 1 x 64-bit FP16 voltage 读写
  -> Q/K/V cumulative code
```

此外继续保留第一阶段 S10 已验证的优化：

- `QKV_S10_STATE_MODE=1/2` 分别编译 init 与 steady；
- `emit_aux=false` 在编译期专化，调试用 aux-on 明确回退 legacy；
- host 预计算 FP16 reciprocal；
- grid `(12, 7, 3)` 直接编码 head/route；
- 所有 12 个 block 和 T1--T8 使用相同路径。

QKV 正反顺序微基准均为正收益：init 约快 `7.5%--9.5%`，steady 约快
`2.8%--3.2%`。资源保持 128 registers/thread、约 20 KiB dynamic shared/CTA、无
stack/local spill，不改变原来的 CTA residency 合约。

### 4.2 AA/after-attention：正式启用 mode 13

AA kernel 内有两段神经元逻辑：

- attention state：QK score 与逐 timestep INT32 cutoff 比较后更新 INT8
  attention tracer；
- after-attention：AV delta 经 scale/bias/reciprocal/voltage 后更新 INT8 tracer，
  同时 ballot 生成 projection 所需 P/N fragment。

mode 13 保持 mode 12 的 exact-cutoff 数学顺序，只将四次 tracer 上下界判断、code
生成和 tracer 更新改为公共 vec4 原语。AV accumulator、FP32 endpoint 顺序、P/N
ballot、padding 和输出 layout 均不变。生产 `emit_aux=false` 使用 mode 13；需要辅助
输出时回退 mode 12。

原 mode 13 只把 `initialize_state` 作为 runtime bool，因此 T1 虽然动态跳过旧状态读取，
同一个 cubin 内仍保留旧状态地址、predicate 和 live range。最终版本在 host 根据
`timestep == 0` 分派两个模板实例：

```text
mode13 + T1   -> kS10InitializeState=true
mode13 + T2+  -> kS10InitializeState=false
```

T1 init 模板在编译期删除：

1. attention tracer 的 global load；
2. 已知为零的 `trace_bits` 四字节构造；
3. tracer=0 时不可能发生的 negative cutoff load、比较和 negative spike；
4. previous AV accumulator load；
5. after-attention voltage/tracer 的历史状态 load。

它仍保留 T1 必需的新 attention/AV/state 写回和 P/N pack；after-attention 的 voltage
可能小于 0，因此这里仍必须保留 qmin/qmax 下的正、负 spike 判断。

优化轨迹中出现过一次真实负优化：为把 init 从 64 registers 压到 40 registers，将
四元素 attention group 改为 `unroll 1`，结果 ILP 不足，正式 ABBA 反而慢 `6.58%`。
最终恢复 fully-unrolled group，同时缩短 init live range，资源收敛为：

| kernel | registers/thread | shared | stack/local |
|---|---:|---:|---:|
| mode 12 baseline | 48 | 12,032 B | 0 B |
| mode 13 init | 48 | 12,032 B | 0 B |
| mode 13 steady | 48 | 12,032 B | 0 B |

对最终 `sm_89` cubin 的 SASS 审计确认这不是源码层面的空分支：

| AA mode 13 | static instructions | LDG | STG | LDS / STS |
|---|---:|---:|---:|---:|
| steady | 1,248 | 144 | 36 | 16 / 20 |
| init-only | 1,192 | 128 | 44 | 16 / 20 |

init-only 实例实际减少 `56` 条静态指令和 `16` 条 `LDG`。这 16 条读取精确对应四路
attention tracer，以及四路 previous AV、after-attention voltage 和 after-attention tracer
历史状态；`trace_bits` 打包和 attention negative-cutoff 路径也被编译期删除。两实例均为
48 registers/thread、无 `LDL/STL`，所以没有 local-memory spill。init 的 `STG` 多 8 条来自
必须保留的 next-state 写回和 padded AV 清零，并不是历史状态访问回归。

最终 T1 单算子 ABBA 每个实现 600 samples，正反 capture 顺序使用相同源码和 binary：

| capture order | mode 12 | mode 13 init | 节省 | speedup |
|---|---:|---:|---:|---:|
| baseline first | 5.406720 us | 5.201920 us | 0.204800 us | 1.03937x |
| S10 first | 5.383680 us | 5.181440 us | 0.202240 us | 1.03903x |
| 两轮均值 | 5.395200 us | 5.191680 us | 0.203520 us | 1.03920x |

12 个 block 静态外推约节省 `2.44 us/T1`。eager、单步 CUDA Graph 和完整 T1--T8
递推均逐字段 bit-exact。

最终源码的 T2--T8 正反单算子 ABBA 为：mode 12 约 `11.40--11.82 us`，mode 13
steady 约 `7.58--7.82 us`，每层节省 `3.58--4.12 us`，即 `1.46x--1.54x`。
12 个 block 静态外推约节省 `43.0--49.5 us/steady step`，与整网每增加一步额外节省
`49--55 us` 的量级一致。旧 runtime-state mode 13 的 Nsight 聚合值
`12.306 -> 9.907 us` 只保留为历史轨迹，不代表最终 steady 模板。

### 4.3 FC1 + ST-BIF：候选已实现，默认拒绝

FC1 M32xN64 CTA 有 8 个 warp。每个 warp 的 32 lanes 同时处理一个 32-channel word，
随后一次 ballot 直接得到 P/N word。也就是说，这段 element-wise 工作已经使用 32 路
CUDA SIMT 并行。

S10 候选尝试把同一 thread 的两个 iteration 合为 half2，但这两个元素位于不同 row，
不是连续 global state：

```text
iteration g=0: row r,     channel c
iteration g=1: row r + 4, channel c
```

因此候选只能向量化寄存器中的乘加，不能合并 global load/store；之后还必须拆回两个
half，分别比较、写回并做两次 ballot。它增加了 pack/unpack 与串行依赖。

| phase | forward 变化 | reverse 变化 | 资源变化 |
|---|---:|---:|---|
| init | 慢 4.16% | 慢 3.72% | 68 -> 68 regs |
| steady | 慢 3.34% | 慢 4.73% | 70 -> 69 regs |

没有 spill 但仍稳定变慢，所以 `BGEMM_S10_FC1_VEC4=1` 仅用于复现实验。生产 S10
继续使用 lane-per-channel + scalar-in-lane + warp ballot；这对当前布局才是更高并行度
的实现。

### 4.4 Projection/FC2 endpoint：保留成熟向量路径并专化 init

S7.5.3 endpoint 已经让一个 thread 处理四个相邻 channel，并包含：

- half2 linear/residual/cumulative state load/store；
- char4 tracer/code load/store；
- half2 scale/bias load；
- 一次写 shared code、再由 warp ballot/pack 生成 P/N。

为保持 checkpoint 的 bit-exact endpoint，四个 channel 的 FP32
scale/bias/trace arithmetic 顺序不能改。S10 packed-predicate 候选只减少少量 INT8
比较，却增加四个 FP32 predicate 到 byte mask 的构造，因此没有净收益：

| endpoint | init | steady | registers/thread |
|---|---:|---:|---:|
| projection | 慢 0.65%--0.79% | 慢 0.99%--1.08% | 125 |
| FC2 -> next norm1 | `-0.30%` 到 `+0.12%`，噪声量级 | 同左 | 126 |

`BGEMM_S10_ENDPOINT_VEC4=1` 保留为消融开关，正式 S10 保持原 half2/char4 实现。
但是正式 S10 新增独立的 `ENDPOINT_S10_STATE_MODE=1` init 模板：T1 直接令
`cumulative=combined`、`trace=0`，编译器删除两条 cumulative load、一条 tracer load、
runtime initialize predicate 和 padding runtime 判断；steady 继续使用已经验证的 mode 0。

sm_89 SASS 审计结果如下：

| endpoint | legacy static instructions / LDG | init-only instructions / LDG | registers | spill |
|---|---:|---:|---:|---:|
| projection K768 | 1,560 / 15 | 1,512 / 12 | 125 | 0 |
| FC2 K3072 | 3,072 / 15 | 3,024 / 12 | 126 | 0 |

正反微基准中 projection init 每次节省 `0.079--0.087 us`，FC2 endpoint init 每次节省
`0.075--0.103 us`；steady 正式 binary 未改变。注意旧 runtime uniform branch 在 T1
本来就不会实际发出这三次 state load，所以收益来自更短的静态路径和 live range，
不能错误解释成大幅减少 DRAM payload。最后一个 FC2 不连接下一 block neuron，本来就
不属于 endpoint fusion。

## 5. 为什么不增加更多线程

“element-wise 没有数据复用”并不等于“block 中线程越多越好”。融合 kernel 的 block
尺寸由 Tensor Core mainloop 决定；额外 warp 在 BMMA 阶段无工作，却仍消耗 block
slot、register allocation 和调度资源。当前映射为：

- FC1：8 warp 已覆盖 256 个并行 lane，状态处理与 ballot 对齐；
- QKV/endpoint：每 thread 负责连续四元素，适合 half2/vec4；
- AA：固定 warp tile 中每 lane 有四个 state item，适合 packed INT8；
- 再增加只服务 epilogue 的 warp 会降低 mainloop occupancy，通常得不偿失。

因此 S10 的原则是先让现有 thread 的 state work 与其地址布局匹配，再用 packed 指令
缩短每条依赖链，而不是盲目扩大 CTA。

## 6. 正确性验证

### 6.1 单算子

- QKV：T1--T8 对 voltage、tracer、code bundle、cumulative bundle 逐值 exact；
- AA：T1--T8 对 attention tracer、AV accumulator、after-attention voltage/tracer、
  P/N fragment 逐值 exact；
- FC1 和 endpoint 候选：所有 state 与 P/N 输出逐值 exact，确认拒绝原因仅为性能；
- aux-on QKV/AA fallback、misaligned voltage 拒绝路径和 endpoint T1--T8 均通过。

分阶段回归时唯一一次失败来自 `cuobjdump` 已安装在 `/usr/local/cuda-12.4/bin`、但不在
pytest 的 PATH，并非 kernel 失败。测试现已显式查找 CUDA toolkit 路径；在最终源码
状态下联合复跑 QKV、AA、projection/FC2 endpoint、FC1 和 runtime 共 **84 个相关测试，
全部通过**。AA 的生产语义测试也已从 4 steps 扩展到完整 8 steps。

### 6.2 ImageNet 1000

| timestep | S7.5.3 Top-1 | S10 Top-1 | prediction agreement | max logit error |
|---:|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 100% | 0 |
| T2 | 75.0% | 75.0% | 100% | 0 |
| T3 | 76.2% | 76.2% | 100% | 0 |
| T4 | 77.9% | 77.9% | 100% | 0 |
| T5 | 77.6% | 77.6% | 100% | 0 |
| T6 | 78.0% | 78.0% | 100% | 0 |
| T7 | 78.6% | 78.6% | 100% | 0 |
| T8 | 78.0% | 78.0% | 100% | 0 |

每个 timestep 的 mean absolute logit error 也为 0。

### 6.3 完整 ImageNet 50,000

8 个 GPU 分别运行一个互不重叠的 6,250-image shard；聚合器验证了完整索引覆盖、
50,000 样本总数和所有 CUDA Graph replay invariant：

| timestep | correct1 | Top-1 | correct5 | Top-5 |
|---:|---:|---:|---:|---:|
| T1 | 34,451 | 68.902% | 44,345 | 88.690% |
| T2 | 36,682 | 73.364% | 45,675 | 91.350% |
| T3 | 37,923 | 75.846% | 46,349 | 92.698% |
| T4 | 38,498 | 76.996% | 46,619 | 93.238% |
| T5 | 38,629 | 77.258% | 46,709 | 93.418% |
| T6 | 38,652 | 77.304% | 46,720 | 93.440% |
| T7 | 38,661 | 77.322% | 46,711 | 93.422% |
| T8 | 38,608 | 77.216% | 46,709 | 93.418% |

最终 init-only S10 CSV 与优化前 S10 的完整 50k CSV 逐字节相同；AA/endpoint init
专化没有改变任何 Top-1/Top-5 count。每个 shard 均记录
`BGEMM_S10_FUSED_STBIF_VEC4=1`、两个拒绝候选为 0 以及当前源码/extension SHA-256。

## 7. Device-Tail 端到端 latency

协议：batch=1、同一 quantized checkpoint 与 bias-allocation checkpoint、resident input、
Device Graph Tail Launch、T1--T8 fixed horizon、每点 50 warmup + 300 paired rounds；正反
顺序各运行一次。

### 7.1 Baseline 先 capture

| T | S7.5.3 | S10 | 节省 | 降低 |
|---:|---:|---:|---:|---:|
| 1 | 0.431396 ms | 0.425527 ms | 5.869 us | 1.36% |
| 2 | 0.945677 ms | 0.889563 ms | 56.114 us | 5.93% |
| 3 | 1.477897 ms | 1.367154 ms | 110.743 us | 7.49% |
| 4 | 2.007816 ms | 1.842627 ms | 165.189 us | 8.23% |
| 5 | 2.542533 ms | 2.323277 ms | 219.256 us | 8.62% |
| 6 | 3.073676 ms | 2.800168 ms | 273.508 us | 8.90% |
| 7 | 3.603661 ms | 3.277538 ms | 326.123 us | 9.05% |
| 8 | 4.135048 ms | 3.754533 ms | 380.515 us | 9.20% |

### 7.2 S10 先 capture

| T | S7.5.3 | S10 | 节省 | 降低 |
|---:|---:|---:|---:|---:|
| 1 | 0.432482 ms | 0.424456 ms | 8.026 us | 1.86% |
| 2 | 0.943835 ms | 0.887444 ms | 56.390 us | 5.97% |
| 3 | 1.471927 ms | 1.363979 ms | 107.948 us | 7.33% |
| 4 | 2.001737 ms | 1.842156 ms | 159.581 us | 7.97% |
| 5 | 2.530601 ms | 2.318780 ms | 211.820 us | 8.37% |
| 6 | 3.058778 ms | 2.798319 ms | 260.459 us | 8.52% |
| 7 | 3.588562 ms | 3.275685 ms | 312.877 us | 8.72% |
| 8 | 4.117456 ms | 3.752825 ms | 364.631 us | 8.86% |

T1 在两种 capture 顺序下均为正，稳定节省 `5.87--8.03 us`。T2--T8 同样均为正，
累计节省近似线性增长；T2 以后每增加一个 steady step，额外节省约 `49--55 us`。
增量大于旧版 S10，是因为 mode 13 现在不仅有 init-only 实例，也让 steady 的
`initialize_state=false` 成为模板常量，编译器同步删除 steady cubin 中的 init 分支。

### 7.3 最终 S10 clean kernel breakdown

这里没有新写 profiler，而是原样复用 `scripts/profile_stepwise_cuda_graph.py`。生产 S10
仍以 `S7.5` runtime family 加 S7.5.2 QKV fusion、S7.5.3 endpoint fusion 和 S10 主开关
选择；T1 捕获 init-only 实例，T2--T8 捕获一次 init 加后续 steady 实例。

采集协议为 batch=1、同一 checkpoint、resident FP16 input、`FixedHorizonCUDAGraph`、
每个 horizon 30 warmup + 300 次无 profiler CUDA Event timing + 20 次 profiler replay。
八个 horizon 分别在八张空闲 RTX 4090 上并行采集。kernel 分类必须满足：

$$
T_{\mathrm{kernel\ sum}}=\sum_c T_c.
$$

下表中的 `rest` 包括 terminal FC2、block-0 norm1 ST-BIF/pack、final residual/norm、
patch embedding、classifier/argmax、residual/logit/position add 和 copy/reset/control。
每一行的类别总和均逐浮点闭合到原 profiler JSON 的 kernel-time sum：

| T | Fixed wall | QKV fused | AA fused | projection endpoint | fused FC1 | FC2 endpoint | rest | kernel sum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 406.528 us | 57.433 us | 69.894 us | 55.495 us | 87.765 us | 87.911 us | 41.140 us | 399.639 us |
| T2 | 871.776 us | 121.830 us | 169.675 us | 115.847 us | 211.338 us | 176.974 us | 63.100 us | 858.765 us |
| T3 | 1387.904 us | 190.355 us | 270.707 us | 178.327 us | 338.805 us | 268.645 us | 82.762 us | 1329.600 us |
| T4 | 1802.240 us | 256.764 us | 371.300 us | 240.970 us | 465.391 us | 359.389 us | 103.288 us | 1797.103 us |
| T5 | 2255.872 us | 320.012 us | 472.792 us | 301.583 us | 591.297 us | 447.321 us | 123.009 us | 2256.014 us |
| T6 | 2719.744 us | 382.152 us | 570.728 us | 364.237 us | 722.549 us | 540.275 us | 143.541 us | 2723.482 us |
| T7 | 3274.560 us | 465.024 us | 686.929 us | 437.802 us | 866.231 us | 647.612 us | 171.181 us | 3274.779 us |
| T8 | 3687.248 us | 524.341 us | 779.437 us | 493.200 us | 975.826 us | 727.032 us | 187.631 us | 3687.467 us |

T3 的无 profiler wall 与 profiler kernel sum 相差约 4.2%，而其他 horizon 为约
`-0.14%--1.70%`。这是八个独立进程/设备在 profiler 前后频率变化造成的测量扰动，
因此本文使用同一 artifact 内的类别占比判断瓶颈，不把相邻两行之差解释成单步耗时。

### 7.4 T1 与 T8 完整分类

T1 的 init-only kernel breakdown：

| 类别 | latency | kernel sum 占比 |
|---|---:|---:|
| fused FC1 + ST-BIF + pack | 87.765 us | 21.96% |
| FC2 -> next norm1 endpoint fusion | 87.911 us | 22.00% |
| AA + after-attention ST-BIF/pack | 69.894 us | 17.49% |
| fused QKV + ST-BIF | 57.433 us | 14.37% |
| projection endpoint fusion | 55.495 us | 13.89% |
| patch embedding | 9.605 us | 2.40% |
| final residual/norm ST-BIF | 6.747 us | 1.69% |
| terminal FC2 | 6.600 us | 1.65% |
| copy/reset/control | 6.925 us | 1.73% |
| classifier GEMV | 4.345 us | 1.09% |
| terminal argmax | 3.074 us | 0.77% |
| block-0 norm1 ST-BIF/pack | 2.347 us | 0.59% |
| residual/logit/position add | 1.498 us | 0.37% |
| **合计** | **399.639 us** | **100.00%** |

T8 的 init + 7 steady kernel breakdown：

| 类别 | latency | kernel sum 占比 |
|---|---:|---:|
| fused FC1 + ST-BIF + pack | 975.826 us | 26.46% |
| AA + after-attention ST-BIF/pack | 779.437 us | 21.14% |
| FC2 -> next norm1 endpoint fusion | 727.032 us | 19.72% |
| fused QKV + ST-BIF | 524.341 us | 14.22% |
| projection endpoint fusion | 493.200 us | 13.38% |
| terminal FC2 | 51.485 us | 1.40% |
| final residual/norm ST-BIF | 50.745 us | 1.38% |
| classifier GEMV | 33.223 us | 0.90% |
| block-0 norm1 ST-BIF/pack | 21.510 us | 0.58% |
| patch embedding | 10.836 us | 0.29% |
| residual/logit/position add | 10.520 us | 0.29% |
| copy/reset/control | 6.528 us | 0.18% |
| terminal argmax | 2.784 us | 0.08% |
| **合计** | **3687.467 us** | **100.00%** |

五类 fused 主路径合计占 T1 kernel time 的 `89.71%`，到 T8 上升为 `94.91%`。
T8 cubin 中可以直接区分 init 与 steady specialization；七个 steady 实例的每步平均为：

| steady specialization | 每步平均 latency | 五类 fused steady pool 占比 |
|---|---:|---:|
| fused FC1 + ST-BIF + pack | 127.607 us | 28.26% |
| AA + after-attention ST-BIF/pack | 101.834 us | 22.55% |
| FC2 -> next norm1 endpoint fusion | 91.935 us | 20.36% |
| fused QKV + ST-BIF | 67.259 us | 14.90% |
| projection endpoint fusion | 62.905 us | 13.93% |
| **五类合计** | **451.540 us** | **100.00%** |

因此当前下一轮优化的优先级很清楚：FC1 第一，AA 第二，FC2 endpoint 第三；继续只优化
小型 head/copy/reduction 不可能获得同量级的端到端收益。T1 仍需同时关注 FC1 与 FC2
endpoint，因为二者各占约 22%，不能只按 T8 排名。

### 7.5 四类 linear 的 kernel 内部 breakdown

本节复用 S7.5.3 已有的 NCU 驱动和 SASS 分类器，但显式增加 `--variant s10`，重新采集
当前生产 S10 的 QKV、projection、FC1、FC2 init/steady specialization。每个 case 包含
warm/cold raw counters 和三次 `SourceCounters` PC sampling，共生成 45 份 `.ncu-rep`。

这里的阶段占比定义为：

$$
p_i=\frac{N_{\mathrm{PC},i}}{\sum_j N_{\mathrm{PC},j}}.
$$

它衡量 warp 在某段 SASS 上的采样驻留，不是可以相加的精确 wall time。尤其
`cp.async` 的 global-to-shared issue 会与 Tensor Core mainloop 重叠，不能把其低占比解释
成没有访存。下面每行完整闭合到 100%。

当前源码下的 isolated CUDA Graph median 采用正反 capture 顺序均值；NCU duration 只用于
结构诊断，因 replay/sampling 开销而更大：

| linear | init production | steady production | init NCU | steady NCU |
|---|---:|---:|---:|---:|
| QKV + ST-BIF | 4.138 us | 4.361 us | 5.888 us | 5.952 us |
| projection endpoint | 3.685 us | 3.944 us | 5.344 us | 5.440 us |
| fused FC1 + ST-BIF | 6.588 us | 7.267 us | 8.672 us | 9.664 us |
| FC2 endpoint | 6.759 us | 7.038 us | 9.408 us | 9.472 us |

#### QKV：BMMA 与 ST-BIF 尾部并列

| phase | setup | G2S issue | wait/sync | S2R A | S2R W | BMMA | INT32/control | FP16 epi | shared/output sync | ST-BIF/state/pack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 12.33% | 0.78% | 14.47% | 0.19% | 6.49% | 22.06% | 15.12% | 6.29% | 0.00% | 22.26% |
| steady | 6.89% | 0.98% | 13.23% | 0.06% | 4.76% | 21.83% | 16.65% | 5.73% | 0.43% | 29.45% |

T1 的 BMMA 和融合尾部几乎相同；steady 增加 voltage/tracer 历史状态读取后，融合尾部
升至 29.45%，成为第一大段。单独压 shared load 的上限很低。

#### Projection：endpoint residual/state/pack 主导

| phase | setup | G2S issue | wait/sync | S2R A | S2R W | BMMA | INT32/control | FP16 epi | shared/output sync | residual/state/pack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 13.64% | 0.82% | 6.97% | 0.00% | 1.33% | 15.59% | 12.82% | 5.85% | 0.10% | 42.87% |
| steady | 11.46% | 0.57% | 7.39% | 0.09% | 1.33% | 12.78% | 12.88% | 3.60% | 0.00% | 49.91% |

projection 只有 84 CTA，Tensor Core mainloop 较短；融合的 residual、norm2 ST-BIF、状态
写回和 P/N pack 占 init 42.87%、steady 49.91%。这也是继续优化 projection 时应优先
处理 endpoint 数据流，而不是 BMMA 的原因。

#### FC1：ST-BIF/state/pack 与 pipeline wait 是重点

| phase | setup | G2S issue | wait/sync | S2R A | S2R W | BMMA | INT32/control | FP16 epi | shared/output sync | ST-BIF/state/pack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| init | 5.59% | 0.40% | 19.65% | 5.67% | 1.66% | 8.57% | 6.95% | 4.19% | 0.15% | 47.17% |
| steady | 7.33% | 0.55% | 14.40% | 4.92% | 1.27% | 8.28% | 8.57% | 2.74% | 0.16% | 51.78% |

FC1 的融合尾部已经占 47.17%--51.78%，其次是 14.40%--19.65% 的 K256 pipeline
wait/sync。BMMA 只有约 8.3%--8.6%；因此解除 fusion 会增加一次巨大中间张量写回，
并不能因为 BMMA 占比较低就推导出解除 fusion 更快。

#### FC2：主循环才是大头

| phase | setup | G2S issue | wait/sync | S2R A | S2R W | BMMA | INT32/control | FP16 epi | shared/output sync | endpoint tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| endpoint init | 8.55% | 1.25% | 1.97% | 0.19% | 0.67% | 32.92% | 31.91% | 1.73% | 0.00% | 20.81% |
| endpoint steady | 9.77% | 1.28% | 1.51% | 0.28% | 1.15% | 30.37% | 28.81% | 3.58% | 0.00% | 23.26% |
| terminal FC2 | 8.68% | 1.70% | 6.19% | 0.43% | 1.09% | 41.17% | 33.76% | 6.80% | 0.00% | 0.18% |

FC2 endpoint 的 BMMA + INT32/control 合计为 init 64.83%、steady 59.18%；最后一个 block
没有 endpoint，二者合计更达到 74.93%。所以 FC2 的下一轮优化必须针对 K3072 mainloop、
weight-plane 发射和 accumulator/control，而不是继续压一个几乎不存在的 output-sync 段。

#### 访存结论

- 每个 K256 tile 的 global-to-shared 逻辑 payload 中，QKV/projection/FC2 的 weight 占
  80%，FC1 因 padded CTA 占 83.12%；shared-to-register useful payload 中 weight 分别占
  68.29% 和 71.11%。
- 所有 case 的 shared-load bank conflict 都是 0；FC1 的少量 shared-store conflict 平均
  仅 init 1.86、steady 4.80 次/CTA，不是当前第一瓶颈。
- warm NCU 的实际 DRAM read 仅 0--4.352 KiB，说明权重请求主要命中 L2；weight 是逻辑
  流量主体，但当前不能简单归类为 DRAM bandwidth-bound。
- 优先级因此是：FC1/Projection 的融合状态尾部，QKV 的状态尾部与 BMMA，FC2 的
  BMMA + INT32/control。继续只减少 S2R 或 output shared store 的端到端上限很小。

这个 clean profiler 使用 Fixed-Horizon graph，而 7.1/7.2 的正式 wall 使用 Device-Tail。
profile 开始时，extension 因同一 `.so` 内一个无关稀疏源文件的时间戳发生重新链接；为让
wall 与当前 binary SHA `7ec68cdc...` 也绑定，额外原样复用 `benchmark_snn_s10.py` 做了
一次正反 capture sanity check：

| capture order / GPU | S10 T1 | S10 T8 | T1 paired saving | T8 paired saving |
|---|---:|---:|---:|---:|
| baseline first / GPU0 | 0.416793 ms | 3.746504 ms | 6.756 us | 383.017 us |
| S10 first / GPU1 | 0.424695 ms | 3.773174 ms | 5.278 us | 362.637 us |

1000 张 T1--T8 的 prediction agreement 为 100%，max/mean logit error 均为 0。不同 GPU
绝对 wall 的展宽再次说明，Fixed-Horizon 与 Device-Tail 的差值同时包含 tail-launch/control
和跨进程频率差；它必须单列，不能冒充某个模型 kernel 类别，也不应用来重标上面的类别。

## 8. 开关与生产合约

正式主开关：

```text
BGEMM_S10_FUSED_STBIF_VEC4=1
```

`BGEMM_S10_QKV_TAIL=1` 保留为兼容别名。正式 benchmark 会显式清零两个拒绝候选，
避免继承调用者 shell：

```text
BGEMM_S10_FC1_VEC4=0
BGEMM_S10_ENDPOINT_VEC4=0
```

开关在 runtime 构造和 CUDA Graph capture 前 snapshot；replay 不读取或动态切换环境
变量。所有 block、所有 timestep 使用同一生产路径，不做 layer/timestep 特调。

## 9. 复现命令

定向回归：

```bash
CUDA_VISIBLE_DEVICES=2 /home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  tests/test_imma_aa.py::test_s7_2_integer_cutoffs_match_s7_fp32_bias_path \
  tests/test_w4_qkv_stbif_fused.py::test_s10_qkv_tail_t1_t8_matches_s753_with_aux_elided \
  tests/test_w4_qkv_stbif_fused.py::test_s10_qkv_tail_emit_aux_true_remains_compatible \
  tests/test_w4_endpoint_stbif_fused.py::test_s753_w4_endpoint_matches_unfused_t1_t8 \
  tests/test_deploy_runtime.py::test_s10_vec4_flag_and_legacy_alias_enable_all_fused_stbif
```

AA init-only 正反 ABBA：

```bash
PYTHONPATH=/home/kang_you/binary_neuron CUDA_VISIBLE_DEVICES=0 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s10_aa.py --device cuda:0 --timesteps 1 \
  --warmup 30 --rounds 300 --operations-per-graph 50
```

端到端：

```bash
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s10.py \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --device cuda:0 --samples 1000 --warmup 50 --rounds 300 \
  --skip-early-exit
```

端到端 clean kernel breakdown 直接复用原有 profiler；修改 `--horizon` 和输出名即可采集
T1--T8，不需要新增 profiling 代码：

```bash
env \
  BGEMM_S7_4_TRANSPOSE_ALIAS=1 \
  BGEMM_S7_4_QKV_TRANSPOSE_MODE=2cta \
  BGEMM_S7_4_FC2_WEIGHT_3_STAGE=0 \
  BGEMM_S7_5_FOUR_PLANE_A_REUSE=1 \
  BGEMM_S7_5_ORDINARY_A_REUSE=1 \
  BGEMM_S7_5_FC2_A_REUSE=1 \
  BGEMM_S7_5_FC1_A_REUSE=1 \
  BGEMM_S7_5_FC1_STEADY_A_REUSE=1 \
  BGEMM_S7_5_1_UNFUSED_FC1=0 \
  BGEMM_S7_5_2_FUSED_QKV_STBIF=1 \
  BGEMM_S7_5_3_FUSED_ENDPOINTS=1 \
  BGEMM_S7_5_3_FUSE_PROJECTION=1 \
  BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1=1 \
  BGEMM_S10_QKV_TAIL=1 \
  BGEMM_S10_FUSED_STBIF_VEC4=1 \
  BGEMM_S10_FC1_VEC4=0 \
  BGEMM_S10_ENDPOINT_VEC4=0 \
  BGEMM_S9_ENABLE=0 \
  CUDA_VISIBLE_DEVICES=7 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/profile_stepwise_cuda_graph.py \
    --device cuda:0 \
    --snn-opt-variant S7.5 \
    --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
    --native-dyht-stbif \
    --native-aa-output-pack \
    --native-w4-fc1-stbif \
    --native-w4-proj-residual-dyht-stbif \
    --horizon 8 --warmup 30 --timing-rounds 300 --replays 20 \
    --output results/profiles/snn_s10_init_only_stepwise_t8_gpu7_20260812.json
```

## 10. Artifact

- 全 fused kernel 候选 A/B：
  `results/profiles/snn_s10_all_fused_vec4_abba_forward_gpu0_20260812.json`
- 生产候选筛选 A/B：
  `results/profiles/snn_s10_accepted_fused_stbif_abba_forward_gpu0_20260812.json`
- W5 fused kernel 资源：
  `results/profiles/snn_s10_w5_fused_stbif_resource_audit_gpu0_20260812.json`
- 历史 runtime-state mode 13 的完整 graph kernel 归因（非最终 init/steady 模板）：
  `results/profiles/snn_s10_all_fused_e2e_gpu3_20260812_cuda_gpu_kern_sum.csv`
- AA init-only 最终正序 A/B：
  `results/profiles/snn_s10_aa_init_d603_final_abba_forward_gpu0_20260812.json`
- AA init-only 最终反序 A/B：
  `results/profiles/snn_s10_aa_init_d603_final_abba_reverse_gpu0_20260812.json`
- AA 最终 T1--T8 正序/反序 A/B：
  `results/profiles/snn_s10_aa_init_steady_d603_final_abba_forward_gpu0_20260812.json`、
  `results/profiles/snn_s10_aa_init_steady_d603_final_abba_reverse_gpu1_20260812.json`
- 40-register/unroll1 负优化轨迹：
  `results/profiles/snn_s10_aa_init_specialization_final_abba_forward_gpu0_20260812.json`
- Endpoint init-only 正序/反序 A/B：
  `results/profiles/snn_s10_init_specialized_fused_kernels_forward_gpu3_20260812.json`、
  `results/profiles/snn_s10_init_specialized_fused_kernels_reverse_gpu4_20260812.json`
- 最终 S10 T1--T8 clean kernel breakdown：
  `results/profiles/snn_s10_init_only_stepwise_t1_gpu0_20260812.json` 至
  `results/profiles/snn_s10_init_only_stepwise_t8_gpu7_20260812.json`
- 当前 S10 四类 linear 内部 NCU breakdown：
  `results/profiles/snn_s10_linear_bottleneck_profile.json`；其 provenance 包含当前 kernel、
  profiler、汇总器和 45 份原始 `.ncu-rep` 的 SHA-256。
- 当前源码 isolated linear 正反顺序 latency：
  `results/profiles/snn_s10_linear_breakdown_latency_forward_gpu0_20260812.json`、
  `results/profiles/snn_s10_linear_breakdown_latency_reverse_gpu1_20260812.json`
- 当前重新链接 binary 的 Device-Tail 正序/反序 sanity check：
  `results/snn_s10_current_profile_wall_forward_gpu0_20260812.json`、
  `results/snn_s10_current_profile_wall_reverse_gpu1_20260812.json`
- 端到端 forward：
  `results/snn_s10_init_only_final_forward_gpu2_20260812.json`
- 端到端 reverse：
  `results/snn_s10_init_only_final_reverse_gpu3_20260812.json`
- 完整 ImageNet 50k：
  `results/snn_s10_init_only_imagenet50k.json`
- 8 个完整集 shard：
  `results/snn_s10_init_only_imagenet50k_8gpu/shard-0.json` 至
  `results/snn_s10_init_only_imagenet50k_8gpu/shard-7.json`

旧文档 `docs/SNN_S10_QKV_TAIL_SPECIALIZATION_OPTIMIZATION_ZH.md` 只描述第一阶段
QKV-only S10；其中旧 50k、旧端到端和旧源码 hash 不应冒充本报告的新版 S10 结果。
