# S7.5 W4A2 linear kernel 瓶颈 profile

## 1. 先给结论

这里分别分析 S7.5 的 QKV、projection、FC2、fused FC1-init 和
fused FC1-steady。所有结论都基于当前正式的 M32 x N64、W4A2、FP16
epilogue 路径，而不是选择性关闭部分 linear 的消融配置。

最重要的结论是：

- **读取数据时 weight 明确占主要部分。** global-address-to-shared 的逻辑
  `cp.async` 请求中，QKV/projection/FC2 的 weight 占 80%，FC1 占
  83.12%；只看本 kernel 的 cold-cache unique mainloop accessed footprint，
  weight 占 87.27%--96.73%。
- **shared-to-register 的流量很大，但不是当前首要瓶颈。** 所有 shared load
  都没有 bank conflict，也没有 local-memory spill。S7.5 已将总 shared-load
  wavefront 减少 44%--49%，正式 latency 却只变化约 -0.55% 到 +1.26%。
- **QKV/projection 是 BMMA/整数主循环与 pipeline 同时受限，projection 还受到
  小 grid 利用率限制。** PC sampling 中，QKV 的 BMMA、INT32/control 和 g2s
  wait/sync 分别占 31.10%、18.37% 和 16.18%；projection 分别占 33.79%、
  22.07% 和 20.54%。projection 只有 84 个 CTA，少于 RTX 4090 的 128 个 SM。
- **FC2 的主路径是 weight fragment + BMMA + K256 pipeline。** 它有 12 个
  K256 iteration；full CTA 执行 1536 条 warp-level BMMA。删除大量 A-side
  shared load 后正式 latency 仍慢 0.55%，说明这些 A load 不在关键路径上。
- **FC1 最大驻留段已经是融合的 neuron/state/pack 尾部，init 还暴露出
  single-stage global/L2 dependency。** 该尾部在 init/steady 分别占
  46.44%/51.18%；warm-L2 下 init/steady 的 long-scoreboard
  分别为 26.39%/25.49%，不能据此声称 steady 的 DRAM dependency 更强；但 cold
  steady 实测读 3.078 MB DRAM、L2 hit 降至 77.00%，duration 比 warm 增加
  22.44%，明确暴露了 state read 的冷缓存代价。
- 现有数据不能把六个阶段伪装成六段可相加的 wall time。普通 linear 的
  `cp.async` 与 BMMA 重叠；FP16 epilogue 与 accumulator-to-shared store 又在
  同一代码块中。本文因此同时给出精确 work/traffic、NCU counter 和正式
  latency，而不把相互重叠的 stall 百分比直接相加。

## 2. Profile 对象与协议

五个独立对象如下。

| 对象 | 矩阵 M x K x N | CTA grid | K256 数 | 输出路径 |
|---|---:|---:|---:|---|
| QKV | 197 x 768 x 2304 | 36 x 7 = 252 CTA | 3 | FP16 shared transpose -> global |
| projection | 197 x 768 x 768 | 12 x 7 = 84 CTA | 3 | FP16 shared transpose -> global |
| FC2 | 197 x 3072 x 768 | 12 x 7 = 84 CTA | 12 | FP16 direct global store |
| fused FC1-init | 197 x 768 x 3072 | 48 x 8 = 384 CTA | 3 | FP16 shared -> ST-BIF -> state/P-N |
| fused FC1-steady | 197 x 768 x 3072 | 48 x 8 = 384 CTA | 3 | FP16 shared -> state read/ST-BIF -> state/P-N |

普通 linear 使用：

$$
N_{M,\mathrm{ordinary}}=\left\lceil\frac{197}{32}\right\rceil=7.
$$

fused FC1 必须把 padding 行的 P/N fragment 也写成 0，因此覆盖 256 行：

$$
N_{M,\mathrm{FC1}}=\frac{256}{32}=8.
$$

这一区别解释了为什么 FC1 会多发射一行完全 padding 的 CTA，也解释了 FC1
的 weight 请求比例更高。

本报告使用三类证据：

1. `cuobjdump` 的 SASS/资源计数，确认 LDS、BMMA、寄存器和 spill；
2. Nsight Compute 的 shared wavefront、bank conflict、stall 和 occupancy；
3. 同 GPU、同进程、正反捕获顺序平衡后的 batched CUDA Graph latency。

NCU profile 前执行了 20 次同一 operation warmup。NCU duration 受 kernel replay
影响，仅用于结构诊断；正式 latency 使用
`results/profiles/snn_s7_4_s7_5_all_linears_all_steps_abba_gpu0.json`。
五类 NCU 结构采样分布在 GPU 0--4；五张卡都是 RTX 4090，确定性
traffic/instruction 可以直接核对，但跨卡 NCU duration 不作为正式绝对延迟。
正式 latency 始终采用 GPU 0 同进程 ABBA 数据。

## 3. 六阶段在当前代码里的真实边界

### 3.1 普通 QKV、projection 和 FC2

| 阶段 | 代码边界 | 当前实现 |
|---|---|---|
| 1. global-address -> shared | `torch_extension/w5a1_bgemm_kernel.cu:1281` | A 的 `cp.async` 在 1345，W 在 1374；K256 双缓冲调度在 1930 |
| 2. shared -> register | `torch_extension/w5a1_bgemm_kernel.cu:1719` | A+/A- 各一次 `LDS.128`；四个 W plane 使用 `LDS.64` |
| 3. BMMA/INT32 accumulate | `torch_extension/w5a1_bgemm_kernel.cu:1767` | 两个 sign x 四个 W plane；plane 系数合并在 1784 |
| 4. accumulator -> shared | `torch_extension/w5a1_bgemm_kernel.cu:2861` | 只存在于 QKV/projection，并与 FP16 epilogue 融合 |
| 5. FP16 epilogue | `torch_extension/w5a1_bgemm_kernel.cu:2861` | INT32 -> FP16、activation scale、weight scale、bias |
| 6. shared -> global | `torch_extension/w5a1_bgemm_kernel.cu:2929` | 只存在于 QKV/projection 的 transpose drain |

需要特别澄清：当前代码**从不把 raw INT32 accumulator 写入 shared memory**。
QKV/projection 先执行：

$$
y_{\mathrm{fp16}}=
\operatorname{fp16}(acc_{\mathrm{int32}})\times
s_A\times s_W+b,
$$

然后直接把 FP16 `half2` 写入 shared。因此阶段 4 和阶段 5 是一个融合代码段，
普通 aggregate counter 不能将二者可靠地拆成两个独立 latency。

FC2 不使用 shared transpose。它在同一个 FP16 epilogue 中直接写 global，代码在
`torch_extension/w5a1_bgemm_kernel.cu:2898` 和 2923。因此 FC2 没有独立的
“accumulator -> shared”或“shared -> DRAM”阶段。

dispatch 也明确区分了这三种情况：

- projection 的 K768/N768 路径强制 transpose：
  `torch_extension/w5a1_bgemm_kernel.cu:5055`；
- QKV 的 K768/N2304 S7.4/S7.5 2-CTA 路径使用 transpose：
  `torch_extension/w5a1_bgemm_kernel.cu:5058`；
- FC2 落入 direct-output 路径：
  `torch_extension/w5a1_bgemm_kernel.cu:5067`。

### 3.2 fused FC1-init 和 FC1-steady

| 阶段 | 代码边界 | 当前实现 |
|---|---|---|
| 1. global-address -> shared | `torch_extension/w5a1_bgemm_kernel.cu:949` | A copy 在 971，W copy 在 1004；single-stage 调度在 2063 |
| 2. shared -> register | `torch_extension/w5a1_bgemm_kernel.cu:1018` | 两个 K256 half 的 A+/A- 预载；W 在 1061 读取 |
| 3. BMMA/INT32 accumulate | `torch_extension/w5a1_bgemm_kernel.cu:1082` | BMMA 后在 1091 合并 sign/weight plane |
| 4+5. FP16 epilogue -> shared | `torch_extension/w5a1_bgemm_kernel.cu:2181` | scale/bias/INT32-to-FP16 后写 shared transpose |
| 6a. shared -> ST-BIF | `torch_extension/w5a1_bgemm_kernel.cu:2386` | 读取 FP16 input delta，执行 state/neuron 更新 |
| 6b. state/P-N -> global | `torch_extension/w5a1_bgemm_kernel.cu:2490` | 写 voltage、tracer 和 packed positive/negative |

FC1 也没有 dense FP16 shared-to-global copy。shared FP16 tile 是 ST-BIF 的 CTA 内部
交接缓冲；最终 global 输出是 voltage、tracer 和 P/N packed fragment。

init 使用编译期 `FC1_STATE_MODE=1`，dispatch 在
`torch_extension/w5a1_bgemm_kernel.cu:3895`。旧 state load 会被编译器删除。
steady 的正式 S7.5 使用 `FC1_STATE_MODE=0`，dispatch 在 3919，并在
`torch_extension/w5a1_bgemm_kernel.cu:2422` 读取 voltage/tracer。

## 4. 每个 full CTA 的精确工作量

M32 x N64 CTA 对一个 K256 的 global-address-to-shared 输入为：

$$
B_{A,\mathrm{g2s}}=
\frac{32\times256\times2}{8}=2048\ \mathrm{B},
$$

$$
B_{W,\mathrm{g2s}}=
\frac{64\times256\times4}{8}=8192\ \mathrm{B}.
$$

所以从 global address 发出的逻辑请求恒为：

$$
B_W:B_A=4:1.
$$

进入 shared 后，A fragment 被四个 `warp_n` 重读，W fragment 被两个
`warp_m` 重读。S7.5 每 K256、每 full CTA 的 shared-to-register useful bytes 为：

$$
B_{A,\mathrm{s2r}}=4\times2048=8192\ \mathrm{B},
$$

$$
B_{W,\mathrm{s2r}}=2\times8192=16384\ \mathrm{B}.
$$

每个 K256 的 warp-level BMMA 发射数为：

$$
N_{\mathrm{BMMA}}=
2\ (M16)\times8\ (N8)\times2\ (P/N)\times4\ (W\ plane)
=128.
$$

因此 full CTA 的结果如下。

| linear | g2s A | g2s W | s2r A | s2r W | 发射 BMMA | FP16 tile |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 6 KiB | 24 KiB | 24 KiB | 48 KiB | 384 | 4 KiB shared + 4 KiB global |
| projection | 6 KiB | 24 KiB | 24 KiB | 48 KiB | 384 | 4 KiB shared + 4 KiB global |
| FC2 | 24 KiB | 96 KiB | 96 KiB | 192 KiB | 1536 | 4 KiB direct global |
| FC1 init | 6 KiB | 24 KiB | 24 KiB | 48 KiB | 384 | 4 KiB shared；约 6.5 KiB state/P-N write |
| FC1 steady | 6 KiB | 24 KiB | 24 KiB | 48 KiB | 384 | init 写回 + 6 KiB state read |

这里的 full CTA 不包含 M tail。需要区分“搬运/发射”与“有效数学工作”：

- ordinary `issue_k256` 不检查 M tail，因此第 7 个 M-CTA 仍搬运完整 M32 A 和
  W；NCU 的 IMMA executed counter 也按完整 CTA 计数；
- ordinary shared A load 和有效输出数学量只覆盖有效 M16，因此另列有效逻辑
  BMMA 数，不用它冒充 NCU executed counter；
- FC1 的 `issue_tile` 会对无效 M16 做 predicate，但 NCU IMMA executed counter
  仍显示每个 launched CTA 384 条；FC1 第 8 个 M-CTA 的有效逻辑 BMMA 为 0。

这正是下一节同时给出 launch 总量、per-launched-CTA 发射均值和有效逻辑数的
原因。

## 5. 每次 kernel launch 和每个 launched CTA 的平均量

### 5.1 每次 launch 的逻辑量

下表的 g2s 是从 global address 发出的 `cp.async` payload。它可能命中 L2，
不能直接称为 DRAM bytes。s2r 是 shared fragment 被各 warp 实际重读的 useful
payload，不是 shared allocation 大小。

| linear | g2s A | g2s W | s2r A | s2r W | NCU executed / 有效 BMMA | FP16 shared tile | 最终 global write |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV | 1.477 MiB | 5.906 MiB | 5.484 MiB | 11.813 MiB | 96768 / 89856 | 0.866 MiB | 0.866 MiB FP16 |
| projection | 0.492 MiB | 1.969 MiB | 1.828 MiB | 3.938 MiB | 32256 / 29952 | 0.289 MiB | 0.289 MiB FP16 |
| FC2 | 1.969 MiB | 7.875 MiB | 7.313 MiB | 15.750 MiB | 129024 / 119808 | 0 | 0.289 MiB FP16 |
| FC1 init | 1.828 MiB | 9.000 MiB | 7.313 MiB | 18.000 MiB | 147456 / 119808 | 1.154 MiB | 1.919 MiB state/P-N |
| FC1 steady | 1.828 MiB | 9.000 MiB | 7.313 MiB | 18.000 MiB | 147456 / 119808 | 1.154 MiB | 1.919 MiB state/P-N |

表中没有把 FP16 scale/bias 混进 activation。两者的 cold unique payload 合计仅为
$$
B_{\mathrm{scale+bias}}=4N\ \mathrm{B},
$$
即 QKV 9 KiB、projection/FC2 3 KiB、FC1 12 KiB；它们的 dependent load
latency 属于 FP16 epilogue，但 payload 远小于 W4 weight。

FC1 的 1.919 MiB global write 由下列部分组成：

$$
1.154\ \mathrm{MiB}\ (voltage\ FP16)
+0.577\ \mathrm{MiB}\ (tracer\ INT8)
+0.188\ \mathrm{MiB}\ (padded\ P/N)
=1.919\ \mathrm{MiB}.
$$

steady 还会额外读取：

$$
197\times3072\times(2+1)\ \mathrm{B}
=1.731\ \mathrm{MiB}
$$

的 FP16 voltage 和 INT8 tracer。

### 5.2 每个 launched CTA 的平均量

CTA 是并行执行的，因此不能用 kernel wall time 除以 CTA 数来声称“每个 CTA
耗时”。但是 counter 和逻辑工作量可以除以实际 launch CTA 数，用于公平比较
tail/padding 开销。

| linear | CTA 数 | g2s A/CTA | g2s W/CTA | s2r A/CTA | s2r W/CTA | executed BMMA/CTA | 有效 BMMA/CTA | final write/CTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV | 252 | 6 KiB | 24 KiB | 22.286 KiB | 48 KiB | 384 | 356.57 | 3.518 KiB |
| projection | 84 | 6 KiB | 24 KiB | 22.286 KiB | 48 KiB | 384 | 356.57 | 3.518 KiB |
| FC2 | 84 | 24 KiB | 96 KiB | 89.143 KiB | 192 KiB | 1536 | 1426.29 | 3.518 KiB |
| FC1 init | 384 | 4.875 KiB | 24 KiB | 19.500 KiB | 48 KiB | 384 | 312.00 | 5.117 KiB |
| FC1 steady | 384 | 4.875 KiB | 24 KiB | 19.500 KiB | 48 KiB | 384 | 312.00 | 5.117 KiB + 4.617 KiB read |

FC1 的 NCU executed BMMA/CTA 仍为 384；有效 BMMA/CTA 较低不是 FC1 数学量
更少，而是 384 个 launched CTA 中包含一行完全 padding 的 CTA。

NCU warm counter 除以实际 grid 后得到下列 launched-CTA 均值。这里的 global
load 已包含 scale/bias，并且 FC1-steady 还包含旧 state，因此与上一张只统计
A/W tile payload 的表用途不同。

| linear | L1 global load/CTA | shared-load wavefront/CTA | BMMA/CTA | L1 global store/CTA | shared-store conflict/CTA |
|---|---:|---:|---:|---:|---:|
| QKV | 31.000 KiB | 590.43 | 384 | 3.518 KiB | 0.38 |
| projection | 31.000 KiB | 590.43 | 384 | 3.518 KiB | 0 |
| FC2 | 121.000 KiB | 2249.14 | 1536 | 7.036 KiB | 0 |
| FC1 init | 29.875 KiB | 589.25 | 384 | 8.617 KiB | 2.02 |
| FC1 steady | 34.492 KiB | 589.25 | 384 | 8.617 KiB | 3.75 |

## 6. Activation 还是 weight 占主要读取

### 6.1 global-address-to-shared 请求

| linear | activation 占比 | weight 占比 |
|---|---:|---:|
| QKV | 20.00% | **80.00%** |
| projection | 20.00% | **80.00%** |
| FC2 | 20.00% | **80.00%** |
| FC1 init/steady | 16.88% | **83.12%** |

FC1 weight 比例更高是因为 padded CTA 仍 stage weight，而不再 stage 无效 A。

### 6.2 shared-to-register NCU wavefront

现有 NCU 的 `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` 可以按当前
代码的 LDS 指令数和输出 drain 精确还原来源。

| linear | A wavefront | W wavefront | transpose/ST-BIF | 总数 | A/W/其他占比 |
|---|---:|---:|---:|---:|---:|
| QKV | 44928 | 96768 | 7092 | 148788 | 30.2% / **65.0%** / 4.8% |
| projection | 14976 | 32256 | 2364 | 49596 | 30.2% / **65.0%** / 4.8% |
| FC2 | 59904 | 129024 | 0 | 188928 | 31.7% / **68.3%** / 0% |
| FC1 init | 59904 | 147456 | 18912 | 226272 | 26.5% / **65.2%** / 8.4% |
| FC1 steady | 59904 | 147456 | 18912 | 226272 | 26.5% / **65.2%** / 8.4% |

全部五个 kernel 的 shared-load bank conflict 都为 0，local load/store sector 也都
为 0。因此 weight 是 shared read 的主要部分，但当前问题不是 shared bank
conflict 或 register spill。shared **store** 不是全部为 0：QKV、FC1-init 和
FC1-steady 分别记录到 96、777 和 1440 个 conflict；但后文 PC sampling 中
FP16 `STS` 驻留只有 0--0.26%，它们没有成为当前首要瓶颈。

## 7. Warm L2 与 cold-cache 必须分开解释

### 7.1 为什么逻辑 g2s bytes 不是 DRAM bytes

`__pipeline_memcpy_async` 从 global address 发出请求，但请求可能由 L2 命中满足。
本 profile 对同一 tensor warmup 20 次；RTX 4090 的 L2 为 72 MiB，而单个 linear
的 W4 weight 唯一 payload 最大只有 1.125 MiB。因此正式 steady microbenchmark
更接近 warm-L2 场景，而不是每次从 DRAM 重新读取全部逻辑请求。

新 warm/cold NCU report 已采集 whole-kernel `dram__bytes_read/write.sum`，但该
counter 仍不能按 activation/weight 地址分别归因。因此本文不把 7--11 MiB 的
logical `cp.async` payload 错写成实测 DRAM traffic；A/W 比例使用确定性的请求量
和 unique storage，实际 DRAM miss 则单独引用 whole-kernel raw counter。
同理，本文所说的 final global store 是 CUDA global-address store；数据通常先进入
cache/write-combine 路径，不能假定每个 store 当场形成等量 DRAM transaction。

### 7.2 cold-cache unique accessed footprint 与实测 DRAM read

packed activation 的物理 allocation 按 M128 fragment padding；M=197 的 allocation
确实覆盖 256 行：

$$
M_{\mathrm{storage}}=
\left\lceil\frac{197}{128}\right\rceil\times128=256.
$$

但“allocation 大小”和“本次 kernel 真正访问的 unique cache footprint”不是同一
件事。ordinary kernel 发射 7 个 M32 CTA，tail copy 不做 M predicate，因此访问
224 行；FC1 发射 8 个 M32 CTA，但 A copy 按有效 M16 predicate，只访问 13 个
M16，即 208 行：

$$
M_{A,\mathrm{ordinary}}=7\times32=224,
$$

$$
M_{A,\mathrm{FC1}}=
\left\lceil\frac{197}{16}\right\rceil\times16=208.
$$

因此 A/W mainloop 的 unique accessed bytes 为：

$$
B_{A,\mathrm{unique}}=\frac{M_A\times K\times2}{8},
$$

$$
B_{W,\mathrm{unique}}=\frac{N\times K\times4}{8}.
$$

| linear | physical A allocation | unique accessed A | unique W | mainloop weight 占比 |
|---|---:|---:|---:|---:|
| QKV | 48 KiB | **42 KiB** | 864 KiB | **95.36%** |
| projection | 48 KiB | **42 KiB** | 288 KiB | **87.27%** |
| FC2 | 192 KiB | **168 KiB** | 1152 KiB | **87.27%** |
| FC1 | 48 KiB | **39 KiB** | 1152 KiB | **96.73%** |

把 scale+bias 也计入后，本 kernel 的 cold unique read 基线为：

| linear | A + W + scale/bias | steady state read | cold DRAM read 实测 |
|---|---:|---:|---:|
| QKV | 936960 B | 0 | 952064 B |
| projection | 340992 B | 0 | 356096 B |
| FC2 | 1354752 B | 0 | 1392896 B |
| FC1 init | 1231872 B | 0 | 1255552 B |
| FC1 steady | 1231872 B | 1815552 B | 3077888 B |

cold raw counter 与上述 unique accessed footprint 只相差约 15--38 KiB，差值来自
cache-line、少量控制数据以及 profiler/replay 行为。这一精确吻合也验证了：不能
用 256 行 physical allocation 冒充普通 linear 的 accessed footprint。warm-L2
中 A/W 会被不同 CTA 重复请求，但多数重复请求可以从 L2 服务。

## 8. NCU bottleneck 指标

### 8.1 warm-L2 raw counter

下面全部来自新的 `*_metrics_*.ncu-rep`。L1 global load/store 是 transaction
bytes，不是去重后的 tensor payload；BMMA 是硬件实际执行的 warp instruction，
不是按有效 M 行折算的逻辑工作量。

| linear | duration | L1 global load/store | DRAM read/write | executed BMMA | tensor active | active warps |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 5.472 us | 8.000 / 0.908 MB | 0 / 0.172 MB | **96768** | 26.96% | 30.22% |
| projection | 3.872 us | 2.666 / 0.303 MB | 0 / 0 MB | **32256** | 12.36% | 16.63% |
| FC2 | 7.936 us | 10.408 / 0.605 MB | 0 / 0.040 MB | **129024** | 24.72% | 16.63% |
| FC1 init | 8.736 us | 11.747 / 3.388 MB | 384 B / 0.204 MB | **147456** | 24.97% | 43.42% |
| FC1 steady | 9.696 us | 13.563 / 3.388 MB | 0 / 0.191 MB | **147456** | 22.36% | 43.59% |

这里 MB 使用 NCU 的十进制显示口径。QKV/projection 的 L1 store transaction
bytes 恰好等于有效 FP16 output；FC2 为 0.605 MB，而有效 FP16 tensor 只有
0.303 MB，说明 direct store 的 transaction footprint 是 useful payload 的 2 倍。
FC1 的 store 还混合 voltage、tracer 和 packed P/N，不能用 transaction bytes
反推出单个 state tensor 的逻辑大小。

把 useful payload 与 L1 store transaction 分开后，写回效率如下：

| linear/写回对象 | useful payload | L1 store transaction | useful/transaction |
|---|---:|---:|---:|
| QKV FP16 output | 907776 B | 907776 B | **100%** |
| projection FP16 output | 302592 B | 302592 B | **100%** |
| FC2 FP16 output | 302592 B | 605184 B | **50.00%** |
| FC1 voltage + tracer | 1815552 B | 1815552 B | **100%** |
| FC1 packed P/N | 196608 B | 1572864 B | **12.50%** |
| FC1 全部写回 | 2012160 B | 3388416 B | **59.38%** |

因此“shared -> global 写回”不是所有 linear 都一样：QKV/projection 的 transpose
drain 已经完全合并；FC2 direct store 有 2 倍 transaction 放大；FC1 的主要写回
低效来自 packed P/N 的 8 倍 transaction 放大，而不是 voltage/tracer。这里仍是
L1 transaction 效率，不代表每个 byte 都最终到达 DRAM。

warm stall 如下：

| linear | barrier | math-pipe throttle | long scoreboard | short scoreboard |
|---|---:|---:|---:|---:|
| QKV | **25.42%** | 22.10% | 12.20% | 2.18% |
| projection | 15.67% | **19.55%** | 10.50% | 2.79% |
| FC2 | 13.08% | **25.78%** | 6.53% | 5.27% |
| FC1 init | 8.43% | 14.72% | **26.39%** | 4.23% |
| FC1 steady | 7.45% | 15.19% | **25.49%** | 3.12% |

### 8.2 warm/cold cache 敏感度

| linear | warm DRAM read | cold DRAM read | warm/cold L2 read hit | warm -> cold duration |
|---|---:|---:|---:|---:|
| QKV | 0 | 0.952 MB | 100% / 88.00% | 5.472 -> 5.632 us (**+2.92%**) |
| projection | 0 | 0.356 MB | 100% / 86.89% | 3.872 -> 4.000 us (**+3.31%**) |
| FC2 | 0 | 1.393 MB | 100% / 86.90% | 7.936 -> 8.224 us (**+3.63%**) |
| FC1 init | 384 B | 1.256 MB | 100% / 89.23% | 8.736 -> 9.248 us (**+5.86%**) |
| FC1 steady | 0 | **3.078 MB** | 100% / **77.00%** | 9.696 -> 11.872 us (**+22.44%**) |

ordinary linear 即使 cold run 也只慢 2.92%--3.63%，所以不能称为单纯 DRAM
bandwidth-bound；FC1-steady 则明显不同，state read 使其 cold footprint 和
long-latency dependency 显著增加。

解释这些指标时必须遵守：

- long scoreboard 表示长延迟 memory dependency，不能直接等同于 DRAM；它也可能
  来自 L1TEX/L2/global state 或 scale/bias load；
- short scoreboard 常与 shared-memory dependency 有关，但它不是“shared 阶段
  latency 百分比”；
- barrier、long-scoreboard 和 short-scoreboard 是不同 warp 在采样周期中的
  issue stall 原因，不能与 BMMA、epilogue 百分比直接相加；
- NCU kernel replay 会改变 cache 和 duration，因此表中 duration 只用于同一 NCU
  协议下的结构比较。

另一个非常强的因果证据来自 S7.4 -> S7.5：

| linear | shared wavefront 减少 | 同 GPU0 ABBA 正式 latency 改善 |
|---|---:|---:|
| QKV | 47.53% | 0.22% |
| projection | 47.53% | 0.72% |
| FC2 | 48.75% | **-0.55%** |
| FC1 init | 44.27% | 1.26% |
| FC1 steady | 44.27% | 0.02% |

这里特意不再把旧结构采样中的 NCU duration 与新 warm/cold report 混在同一张表；
因果结论只使用确定性的 shared counter 变化和正式 GPU0 ABBA latency。

如果 shared-to-register 是首要关键路径，删除接近一半 shared wavefront 应带来
相近数量级的 latency 改善；实际并没有。因此后续不能再把“减少 LDS 数”自动
等同于“kernel 会同比加速”。

## 9. 每种 linear 的独立诊断

### 9.1 QKV

- 252 个 CTA，约 1.97 CTA/SM，grid 能覆盖全部 SM，但尾波仍不满；
- g2s 和 s2r 都是 weight 占主导；
- shared drain 只占 shared-load wavefront 的 4.8%，不是最大项；
- warm barrier stall 25.42% 是五种 kernel 中最高值，short scoreboard 只有 2.18%；
- S7.5 将 A-side LDS 静态指令从 24 降至 6，总 shared wavefront 降 47.53%，
  正式 latency 只快 0.22%。

因此 QKV 的首要限制不是 DRAM activation read，也不是 shared bank conflict；更
接近 **BMMA/INT32 主循环、K256 pipeline/barrier 和未减少的 W load 的联合
关键路径**。另外，transpose drain 的 PC 驻留为 19.72%，它的优化优先级也高于
继续削减 A-side shared load。

### 9.2 Projection

- per CTA 的 mainloop 与 QKV 完全相同；
- 只有 84 个 CTA，小于 128 个 SM，单次 launch 无法让所有 SM 都获得一个 CTA；
- shared transpose 同样只占 shared-load wavefront 的 4.8%；
- warm barrier/long-scoreboard 分别为 15.67%/10.50%，short-scoreboard 为 2.79%；
- cold cache 只使 duration 增加 3.31%，不支持 DRAM 是首要瓶颈的解释。

projection 的首要结构问题是 **小 grid/尾波利用率**；单 CTA 内则以 BMMA、
INT32/control 和 g2s sync 为主。继续减少少量 A-side shared 指令的上限很低。

### 9.3 FC2

- 与 projection 一样只有 84 个 CTA，但每 CTA 有 12 个 K256 iteration；
- NCU 实测每 CTA 执行 1536 条 BMMA，launch 合计 129024 条；扣除 M tail 后的
  有效逻辑量另算为每 CTA 平均 1426.29 条；s2r weight 为 192 KiB；
- 没有 shared transpose，FP16 epilogue 直接写 4 KiB global output；
- S7.5 把 shared wavefront 减少 48.75%，正式 latency 反而增加 0.55%。

因此 FC2 的关键路径主要是 **四个 W plane、P/N BMMA、K256 pipeline/sync 和
INT32 plane reduction**。FP16 direct epilogue 和 global output 很小；A-side
shared load 已被证明不是主瓶颈。

### 9.4 fused FC1-init

- 384 个 CTA，可以形成约三 CTA/SM 的完整网格；
- fused epilogue 为了 residency 使用 single-stage K512，而不是 ordinary linear
  的 K256 double buffer；每个 tile 都执行 issue -> wait -> barrier -> consume；
- init 不读取旧 voltage/tracer，warm long-scoreboard 仍为 26.39%；
- weight 占 g2s 请求 83.12%，占 cold unique mainloop input 96.73%；
- shared-STBIF read 占 shared-load wavefront 8.4%，shared bank conflict 为 0。

init 的最大 active-warp 驻留段其实是 fused neuron/state/pack（46.44%），但最大
non-issued PC 来源是 single-stage g2s wait/sync（31.56%）。所以它同时存在
**尾部指令量大**和**single-stage global/L2-to-shared dependency 暴露**两个问题；
不能把 long scoreboard 全部叫作 DRAM。

### 9.5 fused FC1-steady

steady 与 init 的 W4A2/BMMA 主循环完全相同，但多出：

- 1.731 MiB voltage/tracer global read；
- 对旧 voltage/tracer 的依赖；
- 同样的 FP16 threshold、state update 和 packed P/N write。

warm-L2 下，init/steady 的 long-scoreboard 分别为 26.39%/25.49%，两者都从
L2 命中，不能用 warm stall 证明 state 来自 DRAM。steady 的 warm duration 仍比
init 多 0.960 us，同时 L1 global-load transaction 多 1.816 MB、FP16 thread
instruction 多约 60.5 万条。cold run 进一步把差异放大：steady 读取 3.078 MB
DRAM、L2 hit 只有 77.00%、long-scoreboard 升至 38.39%，duration 比 warm 增加
22.44%；init 的对应惩罚仅 5.86%。BMMA 数不变，因此 steady 的新增瓶颈确实是
**state load + ST-BIF dependent epilogue**，而不是更多 BMMA 或 activation
fragment load。

## 10. 每个 Transformer block 的 linear latency

正式单算子 latency 来自正反捕获顺序平衡后的 median。一个 ViT block 各执行
一次 QKV、projection、FC1 和 FC2。

| linear | T1/init (us) | block 内占比 | steady (us) | block 内占比 |
|---|---:|---:|---:|---:|
| QKV | 3.9363 | 21.01% | 3.9363 | 20.08% |
| projection | 2.7438 | 14.64% | 2.7438 | 14.00% |
| FC2 | 5.6740 | 30.28% | 5.6740 | 28.95% |
| fused FC1 | 6.3828 | **34.07%** | 7.2443 | **36.96%** |
| **每个 Transformer block 合计** | **18.7368** | 100% | **19.5983** | 100% |
| **12 blocks 线性池估计** | **224.842** |  | **235.180** |  |

这是相同形状 synthetic input 上的 isolated-kernel 归因，可以比较 linear 类型，
但不能替代完整网络 kernel timeline。尤其不能把每个 launch 的 wall time再除以
CTA 数，因为 CTA 同时在多个 SM 上并行执行。

## 11. PC sampling 阶段 breakdown

### 11.1 方法和边界

现在已经对五个 production kernel 各执行三次独立 SourceCounters/PC sampling，
没有加入 `clock64` 或修改 kernel。汇总器按 SASS address 去重同一个指令的内联
source mapping；确定性 counter 取三次 median，随机 PC sample 合并三次样本。
pooled all-PC sample 数分别为 QKV 1415、projection 589、FC2 1659、FC1-init
2724、FC1-steady 3089。

下面的比例表示“采样到的 active warp PC 位于哪个阶段”，是 **warp-residency
proxy**，不是阶段 wall time。特别是 `cp.async` issue 与后续 BMMA 可以重叠；
`global-to-shared sync` 才表示 pipeline wait/barrier 暴露出来的位置。由于双缓冲
用 base register 切换 stage，仅看 `LDGSTS` destination immediate 不能可靠区分
A/W，故 PC 表保守合并 g2s issue，A/W 读取占比仍使用第 5--7 节的精确 tile model。
`bmma.cuh` 内联产生的 `WARPSYNC` 归入 BMMA consumer；它不是 CTA-wide
`cp.async` wait/barrier。

### 11.2 mainloop 驻留比例

| linear | g2s issue | g2s wait/sync | s2r A | s2r W | BMMA | INT32 accumulate/control |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 1.34% | 16.18% | 0.28% | 0.49% | **31.10%** | 18.37% |
| projection | 1.19% | 20.54% | 0.17% | 0.68% | **33.79%** | 22.07% |
| FC2 | 1.15% | 6.63% | 0.60% | 1.15% | **44.00%** | **32.07%** |
| FC1 init | 0.48% | **18.76%** | 4.96% | 1.36% | 9.69% | 6.90% |
| FC1 steady | 0.62% | **14.96%** | 4.44% | 1.39% | 7.67% | 9.71% |

这张表直接回答前三个候选瓶颈：

- ordinary QKV/projection 的最大 mainloop 驻留项是 BMMA，g2s wait/sync 和
  integer plane accumulate/control 紧随其后；`LDGSTS` issue 本身只有约 1%；
- FC2 最明确是 BMMA + INT32 plane accumulate/control，二者合计 76.07%；
- 所有 kernel 的 s2r A/W 驻留合计只有 0.78%--6.31%，并且 bank conflict 为 0，
  不支持 shared-to-register 是首要瓶颈的判断。

只统计 warp 没有成功 issue 指令时的 PC sample，可以更直接观察“哪里在等”。它
仍不是 wall-time 百分比，但与上面的全部 active-warp 驻留形成互证：

| linear | 第一大 non-issued PC | 第二大 | 第三大 |
|---|---:|---:|---:|
| QKV | **BMMA 38.63%** | g2s sync 21.83% | shared->global 15.66% |
| projection | **BMMA 39.16%** | g2s sync 27.27% | INT/control 12.59% |
| FC2 | **BMMA 52.17%** | INT/control 18.63% | setup/control 13.11% |
| FC1 init | **g2s sync 31.56%** | neuron/state/pack 27.31% | BMMA 12.19% |
| FC1 steady | **neuron/state/pack 32.50%** | g2s sync 25.29% | setup/control 10.22% |

因此 ordinary linear 的 stalled-warp 证据也指向 BMMA；FC1-init 的最大暴露等待
是 single-stage issue/wait/barrier，而 FC1-steady 则变成 state/neuron 尾部最大。

### 11.3 epilogue/写回驻留比例

| linear | FP16 epilogue | accumulator -> shared | output sync | 最终写回/state-pack | setup/other |
|---|---:|---:|---:|---:|---:|
| QKV | 7.49% | 0.07% | 0% | **19.72% shared -> global** | 4.95% |
| projection | 4.58% | 0% | 0% | **12.39% shared -> global** | 4.58% |
| FC2 | 4.58% | 不存在 | 不存在 | 0.12% direct global | 9.70% |
| FC1 init | 3.63% | 0.26% | 0.07% | **46.44% neuron/state/pack** | 7.45% |
| FC1 steady | 3.17% | 0.16% | 0.03% | **51.18% neuron/state/pack** | 6.67% |

这里也能排除两个常见误判：raw accumulator 没有写入 shared，表中的
`accumulator -> shared` 只是融合 FP16 epilogue 之后的 FP16 `STS`；FC2 连这个
阶段都不存在，FP16 结果直接写 global。QKV/projection 真正可见的是 transpose
drain；FC1 则是 ST-BIF/state/P-N pack，而不是 dense shared-to-global copy。

### 11.4 dominant phase 的 latency-equivalent proxy

为方便和正式 latency 对齐，JSON 还给出：

$$
t_{\mathrm{proxy},i}=p_{\mathrm{PC},i}\times t_{\mathrm{formal}}.
$$

| linear | 第一阶段 | 第二阶段 | 第三阶段 |
|---|---|---|---|
| QKV | BMMA 31.10% / 1.224 us | shared->global 19.72% / 0.776 us | INT/control 18.37% / 0.723 us |
| projection | BMMA 33.79% / 0.927 us | INT/control 22.07% / 0.606 us | g2s sync 20.54% / 0.564 us |
| FC2 | BMMA 44.00% / 2.497 us | INT/control 32.07% / 1.820 us | setup/control 9.70% / 0.551 us |
| FC1 init | neuron/state/pack 46.44% / 2.964 us | g2s sync 18.76% / 1.197 us | BMMA 9.69% / 0.619 us |
| FC1 steady | neuron/state/pack 51.18% / 3.708 us | g2s sync 14.96% / 1.083 us | INT/control 9.71% / 0.704 us |

这些 proxy 数相加会等于 formal latency，只是因为定义如此；它们不能冒充真正
可加的阶段耗时。它们的用途是排序“warp 最常驻留在哪段代码”，并与 raw counter、
warm/cold 差分和 S7.4/S7.5 因果消融交叉验证。

若未来必须得到近似阶段 wall time，只能在独立 diagnostic template 中加入
`clock64`，分别包围 issue、wait/sync、LDS、BMMA、FP16+STS 和 drain；插桩会改变
寄存器与调度，所以插桩绝对时间不能作为 production latency。

## 12. 数据文件

- 正式单算子 ABBA latency：
  `results/profiles/snn_s7_4_s7_5_all_linears_all_steps_abba_gpu0.json`；
- warm raw counter report：
  `results/profiles/snn_s7_5_linear_bottleneck_*_metrics_gpu*.ncu-rep`；
- cold raw counter report：
  `results/profiles/snn_s7_5_linear_bottleneck_*_cold_metrics_gpu*.ncu-rep`；
- 三次 SourceCounters/PC sampling report：
  `results/profiles/snn_s7_5_linear_bottleneck_*_gpu*.ncu-rep`、
  `results/profiles/snn_s7_5_linear_bottleneck_*_r2_gpu*.ncu-rep`、
  `results/profiles/snn_s7_5_linear_bottleneck_*_r3_gpu*.ncu-rep`；
- 可机器读取的完整汇总：
  `results/profiles/snn_s7_5_linear_bottleneck_profile.json`；
- 可复现汇总脚本：
  `scripts/summarize_snn_s7_5_linear_bottlenecks.py`；
- SASS 和资源审计：`results/profiles/snn_s7_5_resource_sass_audit.json`；
- S7.5 优化记录：`docs/SNN_S7_5_FOUR_PLANE_ACTIVATION_REUSE_ZH.md`。

重新生成机器可读汇总：

```bash
cd /home/kang_you/binary_neuron/bgemm_bench
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/summarize_snn_s7_5_linear_bottlenecks.py
```

最终应把当前瓶颈概括为：**读取侧以 weight 为主，但 warm benchmark 并非简单的
DRAM bandwidth-bound；ordinary linear 受 W/BMMA/pipeline/barrier 和小 grid
约束；FC1 的 neuron/state/pack 尾部已是最大驻留段，init 还暴露 single-stage
memory wait，steady 又叠加 state read。shared-to-register load 已无 bank conflict，
并且通过 S7.5 的大幅削减实验被证明不是首要关键路径。**
