# S7.5.3 W4A2 linear kernel 瓶颈 profile

## 1. 结论先行

本报告重新 profile 了 S7.5.3 的 9 个 production specialization：QKV、
projection endpoint、fused FC1、FC2 endpoint 的 init/steady，以及最后一个
Transformer block 使用的 terminal FC2。测试对象均为当前正式的
`M32 x N64`、W4A2 BMMA、FP16 linear epilogue 路径。

最重要的结论如下。

- **读取 linear 主循环时，weight 明确占主要部分。** QKV、projection 和 FC2
  的 global-address-to-shared 逻辑 payload 中 W/A 为 80%/20%，FC1 为
  83.12%/16.88%；shared-to-register 的 W/A 则分别为 68.29%/31.71% 和
  71.11%/28.89%。按每个 Transformer block 加权以后，W 分别占 81.11% 和
  69.29%。
- **warm production kernel 不是 DRAM bandwidth-bound。** warm NCU 的 L2 read
  hit 均为 100%，DRAM read 只有 0--4.352 KB；清空 cache 后，各 kernel 的
  duration 增加 -1.49% 到 21.78%。这说明 stateful steady tail 有 cache
  敏感性，但不能把 warm latency 归因成“从 DRAM 搬 weight 太慢”。
- **shared-to-register 不是当前首要瓶颈。** 9 个 kernel 的 shared-load bank
  conflict 全为 0，PC 驻留中 A/W shared load 合计通常只有 1%--8%；高流量不等于
  它位于关键路径。
- **QKV 的最大部分是 QKV ST-BIF/state 尾部与 BMMA。** init/steady 的两者 PC
  驻留分别为 27.42%/23.35% 和 29.12%/18.47%，其次是 K256 pipeline sync。
- **projection 的最大部分是融合 endpoint。** endpoint residual/state/pack
  在 init/steady 占 40.48%/48.05%；84 CTA 小 grid、state 读取和 endpoint
  计算比 LDS 或 FP16-to-shared store 更重要。
- **FC1 的最大部分仍是融合 ST-BIF/state/pack。** init/steady 占
  46.71%/50.96%，其次是 pipeline sync；steady cold-cache duration 增加
  21.78%，说明 persistent state read 是真实的第二层风险。
- **FC2 的 linear 主循环最接近 compute/front-end-bound。** terminal FC2 的
  BMMA、INT32 accumulate/control 分别占 43.12% 和 29.82%；直接 global store
  只有 0.12%。带 endpoint 的前 11 个 FC2 中，BMMA 与 INT32/control 各约
  29%--31%，endpoint 再占约 22%--23%。
- **“accumulator 写 shared”本身不是瓶颈。** 代码不会先写 raw INT32
  accumulator；它先完成 FP16 scale/bias，再把 FP16 `half2` 写 shared。
  `FP16 output -> shared` 的 PC 驻留只有 0--0.35%。
- **S7.5.3 的融合 kernel 没有 dense shared-to-global drain。** shared FP16 tile
  被 QKV/endpoint/FC1 尾部直接消费，最终写的是 residual、state、tracer 或
  PackedA2；只有 terminal FC2 从寄存器直接写 global，且不经过 shared。

因此当前优先级不是继续压缩 LDS 或 shared store，而是：FC2 的 BMMA +
integer/control 主循环、QKV/endpoint/FC1 的融合尾部，以及 84-CTA kernel 的小
grid 利用率和 state cache dependency。

## 2. 测试对象与正式 latency 协议

| specialization | phase | M x K x N | grid CTA | K256/CTA | S7.5.3 输出路径 |
|---|---|---:|---:|---:|---|
| QKV | init / steady | 197 x 768 x 2304 | 252 | 3 | FP16 shared tile -> Q/K/V ST-BIF/state |
| projection endpoint | init / steady | 197 x 768 x 768 | 84 | 3 | FP16 shared tile -> residual + norm2 ST-BIF + pack |
| fused FC1 | init / steady | 197 x 768 x 3072 | 384 | 3 | FP16 shared tile -> FC1 ST-BIF/state + pack |
| FC2 endpoint | init / steady | 197 x 3072 x 768 | 84 | 12 | FP16 shared tile -> residual + next-block norm1 ST-BIF + pack |
| terminal FC2 | stateless | 197 x 3072 x 768 | 84 | 12 | FP16 register -> global |

正式 isolated latency 来自 GPU 0 的 batched CUDA Graph：每张 graph 重复同一个
specialization 100 次，每轮 replay 10 次，warmup 20，120 轮，轮间正序/逆序交替；
表内报告 CUDA Event median。init/steady 在 capture 前固定，因此同一 graph 不会
混合两个 specialization。

单 kernel 驱动使用固定随机种子生成与 production 完全相同 shape、dtype、layout
和 specialization 的 synthetic tensor。它精确回答 kernel 路径与资源瓶颈，但不是
把真实 checkpoint 的 12 组 activation/weight 逐层采样；mainloop 的工作量不依赖
数值，融合尾部的分支分布则可能随真实 activation 略有变化。

| specialization | init median | steady median | 说明 |
|---|---:|---:|---|
| QKV | 4.340736 us | 4.478752 us | 已融合 QKV ST-BIF |
| projection endpoint | 3.774464 us | 3.938304 us | 已融合 residual/norm2 endpoint |
| fused FC1 | 6.394208 us | 7.563152 us | 已融合 FC1 ST-BIF/pack |
| FC2 endpoint | 6.884352 us | 6.984704 us | 前 11 个 block |
| terminal FC2 | 5.671792 us | 5.671792 us | 最后一个 block；无 endpoint |

NCU duration 受 profiler replay、跨 GPU 和 sampling 影响，只用于结构诊断；它不是
上表的 production latency。后文的 PC 百分比也不会乘到 CUDA Graph latency 后
冒充精确的阶段 wall time。

## 3. 六个候选阶段在代码中的真实含义

### 3.1 mainloop

| 用户关心的阶段 | 当前代码 | 解释 |
|---|---|---|
| global/DRAM -> shared | `torch_extension/w5a1_bgemm_kernel.cu:1314` | `issue_k256`；A 在 1378，W 在 1407，使用 `cp.async`/LDGSTS |
| global -> shared wait/sync | `torch_extension/w5a1_bgemm_kernel.cu:1930` | K256 双缓冲的 commit/wait/barrier；与 BMMA 重叠 |
| shared -> register | `torch_extension/w5a1_bgemm_kernel.cu:1416` | A fragment 和四个 W bit-plane fragment 的 LDS |
| BMMA | `torch_extension/w5a1_bgemm_kernel.cu:1809` | S7.5 A-reuse 路径中 P/N x 四个 W plane 的 BMMA |
| INT32 accumulate/control | `torch_extension/w5a1_bgemm_kernel.cu:1817` | 权重系数、P-N 合并、loop/control |

这里的第一个阶段更准确的名称是 **global-address-to-shared**。LDGSTS 请求可能由
L2 命中满足，所以逻辑 `cp.async` payload 不能直接写成实际 DRAM bytes。实际
DRAM miss 只能由 whole-kernel counter 测得，而且不能再准确拆成 A 与 W 地址。

### 3.2 epilogue、shared hand-off 与最终写回

普通 FP16 epilogue 位于 `torch_extension/w5a1_bgemm_kernel.cu:2871`。它直接执行：

$$
y_{\mathrm{fp16}}=
\operatorname{fp16}(acc_{\mathrm{int32}})\times s_A\times s_W+b.
$$

若需要融合尾部，FP16 `half2` 随后写入 shared transpose tile，代码在
`torch_extension/w5a1_bgemm_kernel.cu:2925`。因此不存在一个独立的
“raw INT32 accumulator -> shared”阶段；FP16 conversion/scale/bias 和 STS 是相邻
且部分融合的代码，aggregate counter 不能把两者变成两个精确 wall-time 段。

各尾部边界如下。

| specialization | shared 后的 consumer | 代码入口 | 最终 global 写回 |
|---|---|---:|---|
| QKV | Q/K/V ST-BIF/state | `w5a1_bgemm_kernel.cu:3182` | voltage/cumulative；不是 dense QKV |
| projection/FC2 endpoint | residual + endpoint + pack | `w5a1_bgemm_kernel.cu:2985` | residual/state/tracer/PackedA2 |
| FC1 | FC1 ST-BIF/state + pack | `w5a1_bgemm_kernel.cu:2214` | voltage/tracer/PackedA2 |
| terminal FC2 | 无 shared consumer | `w5a1_bgemm_kernel.cu:2871` | register 中的 FP16 直接 STG |

QKV launch 在 `w5a1_bgemm_kernel.cu:4441`，endpoint K768/K3072 launch 在
`w5a1_bgemm_kernel.cu:4480`。`BGEMM_NCU_LINEINFO=1` 对应的 `-lineinfo` 编译开关在
`torch_extension/native_bgemm.py:113`。

## 4. 精确 tile work/traffic：activation 还是 weight

M32 x N64 CTA 的一个 K256 tile 需要两张 A bit-plane 和四张 W bit-plane：

$$
B_{A,\mathrm{g2s}}=
\frac{32\times256\times2}{8}=2048\ \mathrm{B},
$$

$$
B_{W,\mathrm{g2s}}=
\frac{64\times256\times4}{8}=8192\ \mathrm{B}.
$$

A 被 4 个 `warp_n` 使用，W 被 2 个 `warp_m` 使用，所以一个 full CTA、一个
K256 的 useful shared-to-register payload 为：

$$
B_{A,\mathrm{s2r}}=4\times2048=8192\ \mathrm{B},
$$

$$
B_{W,\mathrm{s2r}}=2\times8192=16384\ \mathrm{B}.
$$

一个 K256 的 warp-level BMMA 发射量为：

$$
N_{\mathrm{BMMA}}=
2\ (M16)\times8\ (N8)\times2\ (P/N)\times4\ (W\ plane)=128.
$$

### 4.1 每次 kernel launch

下表是 issued/useful 的确定性逻辑量，不是 actual DRAM miss。

| linear | g2s A | g2s W | s2r A | s2r W | BMMA executed/effective | FP16 linear tile |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 1,548,288 B | 6,193,152 B | 5,750,784 B | 12,386,304 B | 96,768 / 89,856 | 907,776 B |
| projection endpoint | 516,096 B | 2,064,384 B | 1,916,928 B | 4,128,768 B | 32,256 / 29,952 | 302,592 B |
| fused FC1 | 1,916,928 B | 9,437,184 B | 7,667,712 B | 18,874,368 B | 147,456 / 119,808 | 1,210,368 B |
| FC2 endpoint | 2,064,384 B | 8,257,536 B | 7,667,712 B | 16,515,072 B | 129,024 / 119,808 | 302,592 B |
| terminal FC2 | 2,064,384 B | 8,257,536 B | 7,667,712 B | 16,515,072 B | 129,024 / 119,808 | 302,592 B |

`executed` 是硬件发射量，`effective` 排除了 M=197 tail/padding 的无效数学。
FC1 为输出 PackedA2 覆盖 256 行，发射 384 CTA；其 A copy 对无效 M16 做
predicate，但 W 仍随 padding CTA stage，所以 FC1 的 W 比例更高。

### 4.2 A/W 读取比例

| linear | g2s A/W | s2r A/W | 结论 |
|---|---:|---:|---|
| QKV | 20.00% / **80.00%** | 31.71% / **68.29%** | W 为主 |
| projection endpoint | 20.00% / **80.00%** | 31.71% / **68.29%** | W 为主 |
| FC2 endpoint/tail | 20.00% / **80.00%** | 31.71% / **68.29%** | W 为主 |
| fused FC1 | 16.88% / **83.12%** | 28.89% / **71.11%** | W 为主且 padding 更明显 |
| 每 Transformer block 均值 | 18.89% / **81.11%** | 30.71% / **69.29%** | W 为主 |

融合后 whole-kernel 的 L1/DRAM load 还包括 residual、voltage、cumulative、tracer、
scale 和 bias，所以不能用 whole-kernel counter 强行反推 A/W。上表只对 linear
mainloop 做精确拆分；下面另外列 raw counter。

### 4.3 融合尾部的 state/pack 读写

下表从源码中谓词生效后的元素覆盖范围计算 global addressed payload。state/residual
只触及 valid element；P/N 则按真实物理 store 统计，因此包含 launched/padded zero。
它既不是 L1/L2 的 32 B sector 流量，也不是最终 DRAM miss bytes。

| specialization | init read / write | steady read / write | 写回内容 |
|---|---:|---:|---|
| QKV | 0 / 1,387,008 B | 1,361,664 / 1,361,664 B | voltage、cumulative |
| projection endpoint | 302,592 / 822,016 B | 756,480 / 799,488 B | residual、state、tracer、P/N |
| fused FC1 | 0 / 2,012,160 B | 1,815,552 / 2,012,160 B | voltage、tracer、P/N |
| FC2 endpoint | 302,592 / 822,016 B | 756,480 / 799,488 B | residual、state、tracer、P/N |
| terminal FC2 | 0 / 302,592 B | 0 / 302,592 B | dense FP16 output |

按 `12 QKV + 12 projection + 12 FC1 + 11 endpoint FC2 + 1 terminal FC2`
加权，T1 的融合 state/residual read 为 6,959,616 B，所有语义输出 write 为
59,998,976 B；steady 分别为 55,525,632 B 和 59,176,704 B。每 Transformer
block 的均值分别是 T1 `579,968 / 4,999,914.7 B`、steady
`4,627,136 / 4,931,392 B`。steady 新增的大量 state read 与 cold-cache
敏感性一致，但 warm profile 中绝大多数请求仍由 L2 命中。

FP16 参数还需要区分两种口径：全网 linear 与 endpoint scale/bias 的唯一 footprint
是 402,432 B，即每 block 33,536 B；若每个 M32xN64 CTA 覆盖的 N64 参数切片计
一次，逻辑下界是每 block 247,040 B。后一个数字仍不是实际 load 指令字节：
warp_m/lane 会重读或广播，NCU 中仅 linear epilogue 的参数访问就对应每 block
724,992 B 的 L1 requested bytes。

## 5. 每个 Transformer block 的正式 linear latency

前 11 个 block 使用 FC2 endpoint，最后一个 block 使用 terminal FC2。因此平均
FC2 必须按 11:1 加权：

$$
t_{\mathrm{FC2,mean}}=
\frac{11t_{\mathrm{FC2,endpoint}}+t_{\mathrm{FC2,tail}}}{12}.
$$

| linear | T1/init | T1 占比 | steady | steady 占比 |
|---|---:|---:|---:|---:|
| QKV | 4.340736 us | 20.39% | 4.478752 us | 19.60% |
| projection endpoint | 3.774464 us | 17.73% | 3.938304 us | 17.23% |
| fused FC1 | 6.394208 us | 30.03% | 7.563152 us | 33.09% |
| FC2 加权均值 | 6.783306 us | 31.86% | 6.875295 us | 30.08% |
| **每 block linear 合计** | **21.292713 us** | **100%** | **22.855503 us** | **100%** |
| **12 block linear pool** | **255.512559 us** | - | **274.266031 us** | - |

FC2 endpoint 相对 terminal FC2 的融合尾部净增量为：

| phase | endpoint - terminal | 相对 terminal |
|---|---:|---:|
| init | +1.212560 us | +21.38% |
| steady | +1.312912 us | +23.15% |

这个差值包含 residual、endpoint state、pack 和不同 store 路径，不应再解释为纯
linear mainloop 差异。

## 6. warm/cold raw hardware counter

下面的 duration 是单次 NCU replay 诊断值；MB 为十进制。warm 运行在同一输入
warmup 20 次后，cold 使用 `--cache-control all`。L2 hit 根据 read sector 计算。

| case | warm duration | warm DRAM read | warm L1 load/store | BMMA | tensor active | barrier/longSB/math | active warps/issue |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV init | 6.432 us | 0.004 MB | 7.999 / 2.295 MB | 96,768 | 23.49% | 22.38/10.58/19.95% | 31.49/39.30% |
| QKV steady | 6.272 us | 0.004 MB | 10.269 / 2.269 MB | 96,768 | 23.03% | 21.36/15.74/18.99% | 31.59/37.82% |
| projection init | 5.408 us | 0 | 3.880 / 1.751 MB | 32,256 | 8.88% | 10.87/14.70/14.26% | 17.11/32.32% |
| projection steady | 5.504 us | 0 | 4.636 / 1.706 MB | 32,256 | 8.70% | 10.89/19.44/13.55% | 17.03/30.27% |
| FC1 init | 8.672 us | 0 | 11.747 / 3.388 MB | 147,456 | 24.93% | 8.53/25.91/14.73% | 43.76/50.79% |
| FC1 steady | 9.696 us | 0.002 MB | 13.563 / 3.388 MB | 147,456 | 22.19% | 7.68/25.32/15.08% | 43.89/53.51% |
| FC2 endpoint init | 9.472 us | 0.002 MB | 11.621 / 1.751 MB | 129,024 | 20.68% | 10.82/8.68/20.93% | 17.48/33.94% |
| FC2 endpoint steady | 9.408 us | 0 | 12.378 / 1.706 MB | 129,024 | 20.44% | 10.80/11.28/20.59% | 17.41/33.05% |
| terminal FC2 | 7.872 us | 0 | 10.408 / 0.605 MB | 129,024 | 24.76% | 12.82/6.39/25.18% | 17.04/32.13% |

所有 kernel 使用 20 KiB dynamic shared。QKV/endpoint/terminal FC2 为
125--126 registers/thread，register limit 为 2 CTA/SM；FC1 为 68/70
registers/thread，register 和 shared limit 都为 3 CTA/SM。更关键的是 projection、
FC2 endpoint 和 terminal FC2 都只有 84 CTA，小于 RTX 4090 的 128 SM，
`waves_per_sm=0.33`；因此低 tensor-active 不能只解释成 kernel 内部 stall。

### 6.1 cold-cache 敏感性

| case | cold DRAM read | cold L2 hit | warm -> cold duration | cold long-scoreboard |
|---|---:|---:|---:|---:|
| QKV init | 0.956 MB | 88.00% | 6.432 -> 6.336 us (-1.49%，测量噪声) | 13.29% |
| QKV steady | 2.317 MB | 74.93% | 6.272 -> 7.328 us (**+16.84%**) | 26.57% |
| projection init | 0.670 MB | 77.90% | 5.408 -> 6.112 us (**+13.02%**) | 23.84% |
| projection steady | 1.124 MB | 67.44% | 5.504 -> 6.592 us (**+19.77%**) | 32.82% |
| FC1 init | 1.255 MB | 89.23% | 8.672 -> 9.120 us (+5.17%) | 28.19% |
| FC1 steady | 3.078 MB | 77.00% | 9.696 -> 11.808 us (**+21.78%**) | 39.34% |
| FC2 endpoint init | 1.709 MB | 84.44% | 9.472 -> 10.240 us (+8.11%) | 14.12% |
| FC2 endpoint steady | 2.162 MB | 80.99% | 9.408 -> 10.816 us (**+14.97%**) | 19.13% |
| terminal FC2 | 1.393 MB | 86.90% | 7.872 -> 8.128 us (+3.25%) | 8.80% |

terminal FC2 的 +3.25% 说明纯 linear 的 W/A cold miss 不是 dominant；steady
QKV/projection/FC1/FC2 endpoint 增幅明显更大，新增部分来自 persistent state、
residual/cumulative 等融合尾部访问。优化时应区分“weight logical traffic 大”和
“state miss 更容易暴露 latency”这两个不同命题。

## 7. SourceCounters PC 驻留 breakdown

每个 specialization 独立运行 3 次 SourceCounters。确定性 counter 取三次 median，
随机 PC samples 合并三次。表内比例表示 active warp 的 sampled PC 驻留在哪段
SASS，不是阶段 wall-time；QKV init/steady 分别有 1696/1765 个 all-PC samples，
projection 为 1129/1053，FC1 为 2749/3075，FC2 endpoint 为 2143/2153，terminal
FC2 为 1700。

### 7.1 每个完整算子的 100% 总表

下面把每个 kernel 的所有分类放在同一张表中。`g2s` 合并 issue 与 wait/sync，
`s2r` 合并 activation 与 weight，`shared hand-off` 合并 FP16 output STS 与随后同步。
最后一列使用未舍入数据校验为 100%；因此这不是只覆盖 Tensor Core 的局部表。

| 完整 fused operator | setup | g2s | s2r | BMMA | INT/control | FP16 epilogue | shared hand-off | fused tail / direct STG | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV init | 9.43% | 13.92% | 4.66% | 23.35% | 13.27% | 7.61% | 0.35% | **27.42%** | **100.00%** |
| QKV steady | 9.46% | 16.60% | 4.53% | 18.47% | 12.97% | 8.67% | 0.17% | **29.12%** | **100.00%** |
| projection endpoint init | 11.25% | 16.92% | 1.06% | 13.91% | 11.34% | 4.87% | 0.18% | **40.48%** | **100.00%** |
| projection endpoint steady | 11.59% | 5.41% | 1.42% | 14.81% | 11.02% | 7.22% | 0.47% | **48.05%** | **100.00%** |
| fused FC1 init | 5.93% | 19.75% | 7.24% | 8.26% | 8.26% | 3.64% | 0.22% | **46.71%** | **100.00%** |
| fused FC1 steady | 7.45% | 15.51% | 5.43% | 8.91% | 8.00% | 3.58% | 0.16% | **50.96%** | **100.00%** |
| FC2 endpoint init | 7.84% | 3.92% | 1.49% | **30.89%** | **30.66%** | 3.31% | 0.14% | 21.75% | **100.00%** |
| FC2 endpoint steady | 9.52% | 3.11% | 2.32% | **29.40%** | **28.75%** | 3.48% | 0.19% | 23.22% | **100.00%** |
| terminal FC2 | 11.59% | 6.65% | 1.82% | **43.12%** | **29.82%** | 6.88% | 0% | direct STG 0.12% | **100.00%** |

因此 QKV 的完整答案是：init 中 27.42% 在 ST-BIF/state，剩余 72.58% 依次由
BMMA 23.35%、g2s 13.92%、INT/control 13.27%、setup 9.43%、FP16 epilogue
7.61%、s2r 4.66% 和 shared hand-off 0.35% 构成。steady 中 29.12% 在
ST-BIF/state，剩余 70.88% 的对应分布也完整列于表中。

### 7.2 init 二级展开

| stage | QKV init | projection init | FC1 init | FC2 endpoint init |
|---|---:|---:|---:|---:|
| setup/control | 9.43% | 11.25% | 5.93% | 7.84% |
| g2s issue | 2.42% | 0.44% | 0.44% | 1.91% |
| g2s wait/sync | 11.50% | 16.47% | 19.32% | 2.01% |
| s2r activation | 0.12% | 0.18% | 5.60% | 0.42% |
| s2r weight | 4.54% | 0.89% | 1.64% | 1.07% |
| BMMA | **23.35%** | 13.91% | 8.26% | **30.89%** |
| INT32 accumulate/control | 13.27% | 11.34% | 8.26% | **30.66%** |
| FP16 epilogue | 7.61% | 4.87% | 3.64% | 3.31% |
| FP16 output -> shared | 0.35% | 0% | 0.22% | 0.09% |
| output sync | 0% | 0.18% | 0% | 0.05% |
| fused tail | **QKV 27.42%** | **endpoint 40.48%** | **FC1 46.71%** | endpoint 21.75% |

### 7.3 steady 二级展开

| stage | QKV steady | projection steady | FC1 steady | FC2 endpoint steady |
|---|---:|---:|---:|---:|
| setup/control | 9.46% | 11.59% | 7.45% | 9.52% |
| g2s issue | 0.85% | 0.86% | 0.52% | 1.44% |
| g2s wait/sync | 15.75% | 4.56% | 14.99% | 1.67% |
| s2r activation | 0% | 0.19% | 4.03% | 0.74% |
| s2r weight | 4.53% | 1.23% | 1.40% | 1.58% |
| BMMA | 18.47% | 14.81% | 8.91% | **29.40%** |
| INT32 accumulate/control | 12.97% | 11.02% | 8.00% | **28.75%** |
| FP16 epilogue | 8.67% | 7.22% | 3.58% | 3.48% |
| FP16 output -> shared | 0.11% | 0.19% | 0.16% | 0.09% |
| output sync | 0.06% | 0.29% | 0% | 0.09% |
| fused tail | **QKV 29.12%** | **endpoint 48.05%** | **FC1 50.96%** | endpoint 23.22% |

### 7.4 terminal FC2

| stage | PC 驻留 | non-issued PC | 判断 |
|---|---:|---:|---|
| setup/control | 11.59% | 15.45% | 小 grid 下固定开销可见 |
| g2s issue + sync | 6.65% | 8.06% | 不是首要瓶颈 |
| s2r A + W | 1.82% | 0.59% | LDS 不是首要瓶颈 |
| BMMA | **43.12%** | **49.24%** | 第一瓶颈 |
| INT32 accumulate/control | **29.82%** | **18.42%** | 第二瓶颈 |
| FP16 epilogue | 6.88% | 8.23% | 有优化价值但不是第一项 |
| direct global write | 0.12% | 0% | 写回不是瓶颈 |

PC 驻留 proxy 若写成时间，只能定义为：

$$
t_{\mathrm{proxy},i}=p_{\mathrm{PC},i}\times t_{\mathrm{NCU,warm}}.
$$

它们相加等于 NCU duration 只是定义结果。`cp.async` 与 BMMA 重叠，warp PC
sampling 又测量 residency 而非阶段起止时间，因此这些数不能宣称是可相加的
production wall-time breakdown。若需要真正的近似阶段时间，只能另外做
`clock64` 插桩消融；插桩会改变寄存器和调度，也不能替代 production latency。

为方便比较，按上述定义折算出的前三大 diagnostic proxy 如下。这里使用的是 NCU
warm duration，不是第 2 节 CUDA Graph latency。

| case | 第一大 | 第二大 | 第三大 |
|---|---|---|---|
| QKV init | QKV tail 27.42% / 1.763 us | BMMA 23.35% / 1.502 us | INT/control 13.27% / 0.853 us |
| QKV steady | QKV tail 29.12% / 1.827 us | BMMA 18.47% / 1.158 us | g2s sync 15.75% / 0.988 us |
| projection init | endpoint 40.48% / 2.189 us | g2s sync 16.47% / 0.891 us | BMMA 13.91% / 0.752 us |
| projection steady | endpoint 48.05% / 2.645 us | BMMA 14.81% / 0.815 us | setup 11.59% / 0.638 us |
| FC1 init | FC1 tail 46.71% / 4.051 us | g2s sync 19.32% / 1.675 us | BMMA/INT 各 8.26% / 0.716 us |
| FC1 steady | FC1 tail 50.96% / 4.941 us | g2s sync 14.99% / 1.454 us | BMMA 8.91% / 0.864 us |
| FC2 endpoint init | BMMA 30.89% / 2.926 us | INT/control 30.66% / 2.904 us | endpoint 21.75% / 2.060 us |
| FC2 endpoint steady | BMMA 29.40% / 2.766 us | INT/control 28.75% / 2.705 us | endpoint 23.22% / 2.185 us |
| terminal FC2 | BMMA 43.12% / 3.394 us | INT/control 29.82% / 2.348 us | setup 11.59% / 0.912 us |

## 8. 每种 linear 的独立瓶颈判断

### 8.1 QKV

- 第一组瓶颈是 fused QKV ST-BIF/state（27%--29%）和 BMMA（18%--23%）。
- g2s sync 为 11.50%/15.75%，说明 K256 pipeline dependency 仍可见；g2s issue
  本身只有 0.85%--2.42%。
- s2r A+W 只有 4.5%--4.7%，且 shared-load conflict 为 0；继续只削 LDS 不会是
  高收益方向。
- steady cold-cache 增加 16.84%，说明 state/cumulative 的 cache locality 值得
  优化；warm 情况不能称为 DRAM-bound。
- dense shared-to-global QKV 已被融合删除，不能再把 tail 的 global state store
  错分为 dense output drain。

#### 8.1.1 为什么 ST-BIF/state 仍占这么多

第 7 节的 27.42%/29.12% 使用统一的机械 hand-off 边界。检查 SASS 后发现，编译器
把源码 3187 行的一部分 route setup 提前到了该 barrier 前：init/steady 分别漏入
18/19 个 all-PC sample，steady barrier 另有 1 个 sample。把它们按语义归回 QKV
tail 后，tail 为整个 kernel 的约 28.48%/30.25%。这只是归类边界修正，不是 latency
发生了变化。

下面继续在语义 QKV tail 内部拆分。比例是三次 SourceCounters pooled PC-sample
residency；括号中为三次 report 占比的经验标准差，不是 wall-time 置信区间。

| QKV tail 子阶段 | init（483 samples） | steady（534 samples） | 含义 |
|---|---:|---:|---|
| route/index/setup | 39.34%（±6.31 pp） | 31.65%（±5.68 pp） | route/head 映射、threshold reciprocal、地址和循环控制 |
| shared tile input/init | 2.69%（±0.94 pp） | 0.94%（±0.36 pp） | 两个 `LDS.64` 或 init state 常量 |
| state-load 源码区域 | 0% | 8.05%（±1.03 pp） | voltage 与 cumulative global load 周边代码 |
| accumulation/dependency | 2.48%（±1.17 pp） | 27.90%（±6.69 pp） | steady 主要是在依赖 HFMA 处等待 state load，并非 HFMA 算力 |
| spike 判定与 state update | **41.41%（±4.42 pp）** | **25.84%（±1.79 pp）** | 正/负阈值、trace 上下界、voltage subtract、trace add |
| state address/store | 11.59%（±2.55 pp） | 3.75%（±0.44 pp） | voltage/cumulative 地址生成、打包与 global store |
| `emit_aux` runtime guard | 0.83%（±0.34 pp） | 1.87%（±1.15 pp） | tracer/code store 已跳过，但运行时控制仍存在 |
| padding clear | 1.66%（±0.68 pp） | 0% | init 清零 cumulative 的 padded rows |
| **合计** | **100%** | **100%** | 完整语义 tail |

steady 表中最容易误读的是 `accumulation/dependency`。SASS `0x37b0 HFMA2`
直接消费 `0x3730 LDG` 读出的 voltage：三次 profile 中有 103 个 not-issued sample，
103/103 全是 long-scoreboard。再加上 cumulative load 的依赖，至少 106/288=
36.81% 的 steady-tail not-issued sample 是 state-load RAW wait；它占整个 QKV kernel
not-issued sample 的 9.42%。因此 27.90% 不能解释成“FP16 乘加很慢”。

QKV tail 对 453,888 个输出逐元素执行。虽然每个线程一次处理 4 个相邻元素，
SourceCounters 仍记录到 init/steady 约 17.15M/18.98M 个 active-thread instruction，
即平均约 37.8/41.8 条指令/输出。语义 tail 的 warp-level instruction event 为
554,374/597,032，是主循环 96,768 条 BMMA 的 5.73/6.17 倍。两类指令吞吐不同，
不能用该比值换算时间，但它解释了为什么“神经元数学量小”并不等于 GPU 指令开销小：
tail 包含大量 `IMAD/LEA/SHF` 地址计算、`PRMT` byte 拆装、`ISETP/HSETP` 判定和
`BRA/BSSY/BSYNC` 控制，而不是一个可由 Tensor Core 批量完成的矩阵算子。

状态流量进一步解释了 init 与 steady 的不同：

| phase | source-level state read | source-level state write | NCU theoretical state read request | NCU theoretical state write request |
|---|---:|---:|---:|---:|
| init | 0 | 1,387,008 B | 0 | 2,294,784 B |
| steady | 1,361,664 B | 1,361,664 B | 2,269,440 B | 2,269,440 B |

每 lane 的 4 个 voltage FP16 当前拆成两个独立 half2 load/store；同一条指令在 warp
内形成间隔 8 B 的 4 B 请求，voltage sector 利用率约 50%。cumulative 的 char4
访问是连续的，所以合并后整体 useful/requested 约为 60%，steady 每个方向多出
907,776 B theoretical request。这里的 requested bytes 是 cache-sector 请求模型，
不是实际 DRAM miss；warm L2 命中仍接近 100%，但 load 到 dependent HFMA 的链条
依然会产生 scoreboard latency。相反，shared 输入已经合并为 `LDS.64`，并且
shared-load bank conflict 为 0。

另外，init 完全不读取旧 state，tail 仍约占 28.5%。这证明基础成本主要来自逐元素
setup/index、spike/trace 判定和 state 写回，而不是 DRAM。steady 再叠加 state read
依赖，cold-cache 下整 kernel 才进一步慢 16.84%。QKV 使用 125 registers/thread，
寄存器把资源限制在 2 CTA/SM；252 CTA 在 128 SM 上接近一轮 resident capacity，
实际 active warps 约 31.5%，隐藏 tail 长依赖的余量有限。

当前 fusion 已经删除了 907,776 B dense QKV global write、对应的再次读取和第二个
ST-BIF launch；`emit_aux=false` 也跳过 tracer/code 两个 global store。剩余高占比
不是 fusion 失效，而是被保留下来的递归 neuron state 语义本身仍是 scalar、
stateful 且存在 RAW dependency。下一步优先级应是：把 voltage 合成对齐的 64-bit
load/store；将 init/steady 和 `emit_aux=false` 编译期专化；预计算 inverse threshold
并删除 runtime route division；最后再验证 packed-INT8 trace 更新和 branchless
spike select。

### 8.2 projection endpoint

- 第一瓶颈是 endpoint residual/state/pack，init/steady 为 40.48%/48.05%。
- BMMA 约 14%，INT/control 约 11%；s2r 仅约 1%，FP16-to-shared 不超过 0.19%。
- 84 CTA 只覆盖部分 128 SM，active warps 约 17%，小 grid 是无法通过单纯减少
  BMMA 指令解决的结构约束。
- cold-cache 增加 13.02%/19.77%，steady endpoint state 的读取比纯 weight miss
  更敏感。

### 8.3 fused FC1

- 第一瓶颈是 FC1 ST-BIF/state/PackedA2 尾部，init/steady 为
  46.71%/50.96%；第二项是 g2s wait/sync 19.32%/14.99%。
- s2r A 看起来高于 W 的 PC 驻留，但两者合计仍只有 7.24%/5.43%，且没有 bank
  conflict。这不推翻逻辑流量中 W 占 71.11%的事实：流量占比与 sampled residency
  是两个不同指标。
- FC1 有 384 CTA、3 CTA/SM 资源上限，active warps 约 44%，不像 endpoint 那样
  首先受 84-CTA underfill 限制。
- steady cold-cache 增加 21.78%，是所有正常正向差分中最大值；state 预取、布局和
  尾部访存合并比继续改 shared fragment 更值得验证。

### 8.4 FC2 endpoint

- linear mainloop 中 BMMA 与 INT/control 各占约 29%--31%，二者合计约 58%--62%；
  endpoint 尾部再占 22%--23%。
- g2s issue/sync、s2r 和 FP16-to-shared 都很小，说明当前不是 LDS 或 shared store
  主导。
- 84 CTA 小 grid、126 registers/thread 和 2 CTA/SM register limit 共同限制调度
  余量；但 grid 本身不足一轮是更直接的事实。
- endpoint 相对 terminal FC2 增加 1.21--1.31 us。后续应分别优化 mainloop 与
  endpoint，不能把整个增量都算给 BMMA。

### 8.5 terminal FC2

- BMMA 43.12%、INT/control 29.82%，non-issued PC 中 BMMA 达 49.24%；这是最清楚
  的 compute/front-end 主导对象。
- s2r A/W 合计 1.82%，direct store 0.12%，cold-cache 只慢 3.25%；三者都不是
  第一瓶颈。
- 优化优先级是降低四 weight-plane x P/N 的 BMMA 周边 control/accumulate 成本，
  同时避免提高寄存器导致更差 occupancy；不是增加一个 shared writeback 路径。

## 9. 每 block 的 traffic/counter 均值

按每 timestep 的 `12 QKV + 12 projection + 12 FC1 + 11 FC2 endpoint + 1
terminal FC2` 加权，确定性 logical mean 为：

| 指标 | 每 Transformer block 均值 |
|---|---:|
| g2s activation | 6,045,696 B |
| g2s weight | **25,952,256 B** |
| s2r activation useful | 23,003,136 B |
| s2r weight useful | **51,904,512 B** |
| BMMA executed / effective | 405,504 / 359,424 |
| FP16 linear tile | 2,723,328 B |
| dense FP16 global output | 25,216 B（仅 1/12 terminal FC2） |
| linear FP16 scale + bias unique footprint | 27,648 B |
| endpoint FP16 scale + bias unique footprint | 5,888 B |
| 全部 FP16 parameter unique footprint | **33,536 B** |
| FP16 parameter CTA-tile logical lower bound | 247,040 B |

这里的 “每 block” 是 12 个真实 block 的算术平均，不代表一个 kernel launch。
特别是 dense FP16 output 只有最后一个 FC2 的 302,592 B，平均后才是 25,216 B；
其他 fused output 都属于 state/residual/PackedA2 tail。

NCU extensive counter 同样可以按 11:1 endpoint/tail 加权，但 NCU duration 不能用
这种方法替代正式 CUDA Graph latency。T1 的 warm counter 每 block 均值包括：

| raw counter | T1/init 每 block 均值 | steady 每 block 均值 |
|---|---:|---:|
| BMMA warp instruction | 405,504 | 405,504 |
| L1 global load | 35,147,008 B | 40,681,920 B |
| shared-load wavefront | 624,817 | 624,813 |
| shared-load bank conflict | **0** | **0** |
| cold DRAM read | 4,563,776 B | 8,617,600 B |

steady 的 higher cold read 主要来自各 fused tail 的 persistent state，并不表示
W/A mainloop 数学量发生变化。

## 10. 可复现方法与数据文件

### 10.1 正式 isolated CUDA Graph latency

```bash
cd /home/kang_you/binary_neuron/bgemm_bench

BGEMM_NCU_LINEINFO=1 CUDA_VISIBLE_DEVICES=0 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s7_5_3_linear_kernels.py \
  --device cuda:0 --warmup 20 --rounds 120 \
  --kernels-per-graph 100 --replays-per-round 10 \
  --output results/profiles/snn_s7_5_3_linear_kernel_latency_gpu0.json
```

`BGEMM_NCU_LINEINFO=1` 必须在扩展第一次加载前设置；否则已有 process 内的
`lru_cache` 不会重新编译带 `-lineinfo` 的 extension。

### 10.2 单 case NCU

以下命令展示 QKV init 的三个 report 类型；其他 case 只需替换 `--case` 和输出名。
raw metrics 的完整列表由汇总脚本中的 `RAW_METRICS` 定义，避免手工维护两份列表。

```bash
cd /home/kang_you/binary_neuron/bgemm_bench

RAW_METRICS=$(/home/kang_you/anaconda3/envs/SNN/bin/python - <<'PY'
from scripts import summarize_snn_s7_5_3_linear_bottlenecks as s
print(",".join(s.s75.RAW_METRICS.values()))
PY
)

BGEMM_NCU_LINEINFO=1 CUDA_VISIBLE_DEVICES=0 /usr/bin/ncu \
  --profile-from-start off --target-processes all --cache-control none \
  --metrics "$RAW_METRICS" --force-overwrite \
  -o results/profiles/snn_s7_5_3_linear_bottleneck_qkv_init_metrics_gpu0 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/profile_snn_s7_5_3_kernel.py \
  --case qkv_init --device cuda:0 --warmup 20

BGEMM_NCU_LINEINFO=1 CUDA_VISIBLE_DEVICES=0 /usr/bin/ncu \
  --profile-from-start off --target-processes all --cache-control all \
  --metrics "$RAW_METRICS" --force-overwrite \
  -o results/profiles/snn_s7_5_3_linear_bottleneck_qkv_init_cold_metrics_gpu0 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/profile_snn_s7_5_3_kernel.py \
  --case qkv_init --device cuda:0 --warmup 20

BGEMM_NCU_LINEINFO=1 CUDA_VISIBLE_DEVICES=0 /usr/bin/ncu \
  --profile-from-start off --target-processes all --cache-control none \
  --section SourceCounters --force-overwrite \
  -o results/profiles/snn_s7_5_3_linear_bottleneck_qkv_init_gpu0 \
  /home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/profile_snn_s7_5_3_kernel.py \
  --case qkv_init --device cuda:0 --warmup 20
```

SourceCounters 重复三次，后两次输出名加 `_r2`、`_r3`。本次并行采集映射为：
QKV init/steady 使用物理 GPU 0/1，projection init/steady 使用 2/3，FC1
init/steady 使用 4/5，FC2 endpoint init/steady 使用 6/7，terminal FC2 使用 0。

生成机器可读汇总：

```bash
cd /home/kang_you/binary_neuron/bgemm_bench

/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/summarize_snn_s7_5_3_linear_bottlenecks.py \
  --latency-json \
  results/profiles/snn_s7_5_3_linear_kernel_latency_gpu0.json \
  --output \
  results/profiles/snn_s7_5_3_linear_bottleneck_profile.json
```

### 10.3 审计文件

- 正式 latency：
  `results/profiles/snn_s7_5_3_linear_kernel_latency_gpu0.json`；
- 完整 machine-readable profile：
  `results/profiles/snn_s7_5_3_linear_bottleneck_profile.json`；
- warm/cold raw NCU：
  `results/profiles/snn_s7_5_3_linear_bottleneck_*_metrics_gpu*.ncu-rep` 和
  `*_cold_metrics_gpu*.ncu-rep`；
- 三次 PC sampling：
  `results/profiles/snn_s7_5_3_linear_bottleneck_*_gpu*.ncu-rep`、`*_r2_gpu*.ncu-rep`
  和 `*_r3_gpu*.ncu-rep`；
- 单 kernel 驱动：`scripts/profile_snn_s7_5_3_kernel.py`；
- latency 驱动：`scripts/benchmark_snn_s7_5_3_linear_kernels.py`；
- 汇总脚本：`scripts/summarize_snn_s7_5_3_linear_bottlenecks.py`；
- S7.5.3 实现记录：`docs/SNN_S7_5_3_LINEAR_ENDPOINT_FUSION_ZH.md`。

## 11. 解释边界

- NCU counter/PC sampling 是结构诊断，不是可相加 wall-time breakdown。
- PC 百分比是三次 pooled warp-residency samples；sample 少的 0% 不等于严格零时间。
- `cp.async`、LDS、BMMA 会 overlap，不能把 stall 百分比相加。
- A/W 拆分来自精确 tile model；actual DRAM counter 是 whole-kernel，不能按地址拆分。
- FP16 conversion/scale/bias 与 FP16 STS 位于同一 epilogue，不能无侵入精确分时。
- per-CTA counter 是 extensive counter 除以 launch CTA；不能把 kernel duration
  除以 CTA 数，因为 CTA 并行运行。
- endpoint、QKV 与 FC1 的最终 store 是融合语义输出，不是 dense linear
  shared-to-global drain。
- isolated driver 使用确定性 synthetic tensor；每 block 均值是按网络调用次数
  加权的 shape-level 代表值，不是从一个 checkpoint 的 12 组权重逐层取样所得。
- 编译器把 QKV 的一条 tail setup 指令提前到 hand-off barrier 前，QKV tail 约低估
  1.1 个百分点、FP16 区域约高估同量；FC1 的 source-line 双向重叠小于约 0.7 个
  百分点，均不改变瓶颈排序。
- `FP16 epilogue` 是 post-BMMA、非 STS 的整个区域，仍含少量 branch/control；因此
  terminal FC2 的 6.88% 是纯 FP16 算术占比的上界。

一句话总结：**S7.5.3 的 linear 读取侧在逻辑流量上由 weight 主导，但 warm
kernel 并非 DRAM-bound；terminal FC2 主要受 BMMA/INT32 主循环限制，QKV、
projection、FC1 和前 11 个 FC2 则在相同主循环之外叠加了占比更大的
ST-BIF/endpoint/state/pack 尾部，shared-to-register 和 FP16-to-shared 均不是当前
第一瓶颈。**
