# SNN S11 四类 Linear 四阶段算子 Breakdown

## 1. 结论先行

本报告把 S11 production 配置中的 QKV、Projection、FC1 和 FC2 融合 linear，统一拆成四个互斥大项：

1. **Loading**：地址/流水建立、global-to-shared、等待内存服务、shared-to-register；
2. **BMMA/结果**：BMMA、P/N 与四个 weight plane 合并、scale/bias、owner/layout；
3. **Tail 神经元**：state/residual/parameter 读取、神经元公式和 packing；
4. **Store**：state、packed P/N/QKV consumer、residual/padding 写回及 store drain。

每条 SASS 指令只归入一个子项，因此每个 kernel 的四个大项严格满足：

$$
f_{loading}+f_{BMMA}+f_{tail}+f_{store}=100\%.
$$

最重要的优化结论是：

- **QKV steady 是均衡瓶颈**：Loading 34.65%、BMMA/结果 35.38%、Tail 26.92%，不能只优化 Tensor Core；QKV 还是四类算子中唯一检测到 shared-load bank conflict 的路径。
- **Projection steady 首先是计算/结果路径**：BMMA/结果 45.88%，其次 Tail 27.00%；继续减少普通 global store 不是第一优先级。
- **FC1 steady 首先是 tail 的 state/residual/parameter read/decode**：单项 21.27% / 1.397 us；其次是内存流水 wait/sync 18.03% / 1.184 us。
- **FC1 init 与 steady 完全不同**：packing 计算加 packed 写回合计 25.32% / 1.669 us，是 T1 特有的大头。
- **FC2 明确是 mainloop 计算瓶颈**：steady 中 BMMA 与 P/N/W4 plane 合并合计 63.39% / 4.197 us；Tail 和 Store 合计只有 15.94%，不应该优先继续压神经元写回。

## 2. 测量口径

### 2.1 为什么不能单独给出“DRAM 读入 global memory”时间

CUDA 的 global memory 是地址空间，不是 DRAM 后面的另一个软件缓冲区。本 kernel 使用的
`cp.async` 同时表达 global-memory read 和 shared-memory write，硬件可能从 L2 命中，也可能访问
DRAM。因此不能把“DRAM -> global”和“global -> shared”拆成两个可相加的独立时间。

本报告将它拆成：

- **G->S activation/weight 发射**：`cp.async`/`LDGSTS` 指令本身的 PC residency；
- **DRAM/L2 服务暴露 + pipeline wait/sync**：数据依赖最终暴露在 active warp 上的等待和同步；
- **S->Reg activation/weight fragment**：shared-memory fragment 被载入寄存器的指令。

这样不会对同一笔 `cp.async` 搬运重复计时。硬件流量表另外给出 warm-cache 与 forced-cold-cache
数据，以区分“逻辑 global 请求量”和“真正到达 DRAM 的流量”。

### 2.2 时间如何得到

每个 case 先用 isolated CUDA Graph 得到 production kernel latency，再用三次 NCU
`SourceCounters` 的 all-PC samples 计算各阶段驻留占比。某阶段的 latency-equivalent proxy 为：

$$
T_i=f_i\times T_{kernel}.
$$

这里的 `us` 是**等效时间归因**，不是在 kernel 内加入串行 timer 得到的墙钟时间。融合 kernel
会重叠 state prefetch、内存服务和 BMMA，因此该表适合寻找瓶颈，但不能把某一行直接解释成
“删除这行就必然减少同样多的端到端时间”。

BMMA 的 register operand read、Tensor Core 执行和 INT32 accumulator update 是同一条硬件 BMMA
指令，NCU 无法把一条指令内部再拆成三个独立时间，所以统一列为一行。

## 3. Steady 路径完整大表

这是 `t > 1` 时应优先参考的表。每个单元格均为“占本 kernel 比例 / 等效时间”。

| 大项 | 子项 | QKV steady | Projection steady | FC1 steady | FC2 steady |
|---|---|---:|---:|---:|---:|
| Loading 合计 | **小计** | **34.65% / 1.576 us** | **22.58% / 0.737 us** | **27.64% / 1.815 us** | **17.48% / 1.157 us** |
| | 地址/流水初始化 | 12.25% / 0.557 us | 12.66% / 0.413 us | 7.97% / 0.523 us | 8.64% / 0.572 us |
| | G->S activation `cp.async` 发射 | 0.11% / 0.005 us | 0.00% / 0.000 us | 0.19% / 0.013 us | 0.65% / 0.043 us |
| | G->S weight `cp.async` 发射 | 0.45% / 0.021 us | 1.08% / 0.035 us | 0.34% / 0.023 us | 0.90% / 0.060 us |
| | DRAM/L2 服务暴露 + pipeline wait/sync | 15.69% / 0.714 us | 5.73% / 0.187 us | 18.03% / 1.184 us | 5.59% / 0.370 us |
| | shared->register activation fragment | 0.40% / 0.018 us | 0.36% / 0.012 us | 0.53% / 0.035 us | 0.35% / 0.023 us |
| | shared->register weight fragment | 5.76% / 0.262 us | 2.75% / 0.090 us | 0.57% / 0.038 us | 1.35% / 0.089 us |
| BMMA/结果合计 | **小计** | **35.38% / 1.610 us** | **45.88% / 1.498 us** | **32.25% / 2.118 us** | **66.58% / 4.408 us** |
| | BMMA：reg 读 + Tensor Core + INT32 accumulate | 16.65% / 0.757 us | 24.97% / 0.815 us | 10.29% / 0.676 us | 34.62% / 2.292 us |
| | P/N 与 W4 plane 合并/累加/control | 8.47% / 0.385 us | 15.89% / 0.519 us | 15.02% / 0.987 us | 28.77% / 1.905 us |
| | INT32->FP16 scale/bias + owner/layout | 9.54% / 0.434 us | 5.02% / 0.164 us | 6.94% / 0.456 us | 3.20% / 0.212 us |
| | accumulator shared handoff/sync | 0.73% / 0.033 us | 0.00% / 0.000 us | 0.00% / 0.000 us | 0.00% / 0.000 us |
| Tail 神经元合计 | **小计** | **26.92% / 1.225 us** | **27.00% / 0.881 us** | **34.58% / 2.271 us** | **13.09% / 0.866 us** |
| | tail setup/index/control | 6.38% / 0.290 us | 1.91% / 0.062 us | 1.60% / 0.105 us | 1.10% / 0.073 us |
| | state/residual/parameter 读与 decode | 10.16% / 0.462 us | 6.33% / 0.207 us | 21.27% / 1.397 us | 5.39% / 0.357 us |
| | 神经元公式 | 5.70% / 0.259 us | 11.95% / 0.390 us | 6.21% / 0.408 us | 4.50% / 0.298 us |
| | packing 计算 | 4.68% / 0.213 us | 6.81% / 0.222 us | 5.49% / 0.361 us | 2.10% / 0.139 us |
| Store 合计 | **小计** | **3.05% / 0.139 us** | **4.54% / 0.148 us** | **5.53% / 0.363 us** | **2.85% / 0.188 us** |
| | residual output 写回 | 0.00% / 0.000 us | 0.12% / 0.004 us | 0.00% / 0.000 us | 0.10% / 0.007 us |
| | state 写回 | 0.11% / 0.005 us | 1.55% / 0.051 us | 0.42% / 0.028 us | 1.75% / 0.116 us |
| | packed P/N 或 QKV consumer 写回 | 2.54% / 0.116 us | 2.27% / 0.074 us | 3.58% / 0.235 us | 0.60% / 0.040 us |
| | padding zero / store drain | 0.40% / 0.018 us | 0.60% / 0.020 us | 1.52% / 0.100 us | 0.40% / 0.026 us |
| **总计** | **kernel latency** | **100.00% / 4.550 us** | **100.00% / 3.264 us** | **100.00% / 6.568 us** | **100.00% / 6.620 us** |

## 4. Init 路径完整大表

这是 T1 的 init specialization。它没有历史 timestep 的 state，但仍可能读取当前 input、residual、
scale/bias 等数据。尤其需要注意，FC1 init 沿用旧 shared-transpose/ballot 路径，不能用 steady 表替代。

| 大项 | 子项 | QKV init | Projection init | FC1 init | FC2 init |
|---|---|---:|---:|---:|---:|
| Loading 合计 | **小计** | **34.25% / 1.510 us** | **26.24% / 0.844 us** | **32.15% / 2.119 us** | **17.57% / 1.117 us** |
| | 地址/流水初始化 | 12.49% / 0.551 us | 15.72% / 0.506 us | 5.85% / 0.385 us | 10.45% / 0.664 us |
| | G->S activation `cp.async` 发射 | 0.35% / 0.015 us | 0.38% / 0.012 us | 0.29% / 0.019 us | 0.77% / 0.049 us |
| | G->S weight `cp.async` 发射 | 1.11% / 0.049 us | 0.13% / 0.004 us | 0.29% / 0.019 us | 0.67% / 0.042 us |
| | DRAM/L2 服务暴露 + pipeline wait/sync | 15.23% / 0.671 us | 8.49% / 0.273 us | 18.89% / 1.245 us | 4.20% / 0.267 us |
| | shared->register activation fragment | 0.29% / 0.013 us | 0.25% / 0.008 us | 5.37% / 0.354 us | 0.51% / 0.033 us |
| | shared->register weight fragment | 4.78% / 0.211 us | 1.27% / 0.041 us | 1.46% / 0.096 us | 0.97% / 0.062 us |
| BMMA/结果合计 | **小计** | **37.51% / 1.654 us** | **46.39% / 1.492 us** | **21.74% / 1.432 us** | **69.36% / 4.408 us** |
| | BMMA：reg 读 + Tensor Core + INT32 accumulate | 17.44% / 0.769 us | 15.21% / 0.489 us | 9.39% / 0.619 us | 35.66% / 2.266 us |
| | P/N 与 W4 plane 合并/累加/control | 11.26% / 0.497 us | 17.36% / 0.559 us | 4.82% / 0.318 us | 25.77% / 1.637 us |
| | INT32->FP16 scale/bias + owner/layout | 8.05% / 0.355 us | 13.81% / 0.444 us | 7.20% / 0.474 us | 7.94% / 0.505 us |
| | accumulator shared handoff/sync | 0.76% / 0.033 us | 0.00% / 0.000 us | 0.33% / 0.022 us | 0.00% / 0.000 us |
| Tail 神经元合计 | **小计** | **21.70% / 0.957 us** | **21.04% / 0.677 us** | **25.03% / 1.649 us** | **10.30% / 0.654 us** |
| | tail setup/index/control | 9.22% / 0.406 us | 1.52% / 0.049 us | 4.17% / 0.274 us | 0.56% / 0.036 us |
| | state/residual/parameter 读与 decode | 0.47% / 0.021 us | 4.18% / 0.135 us | 8.11% / 0.534 us | 3.28% / 0.208 us |
| | 神经元公式 | 7.29% / 0.322 us | 7.98% / 0.257 us | 3.80% / 0.250 us | 3.53% / 0.225 us |
| | packing 计算 | 4.73% / 0.208 us | 7.35% / 0.237 us | 8.95% / 0.590 us | 2.92% / 0.186 us |
| Store 合计 | **小计** | **6.53% / 0.288 us** | **6.34% / 0.204 us** | **21.08% / 1.389 us** | **2.77% / 0.176 us** |
| | residual output 写回 | 0.00% / 0.000 us | 0.00% / 0.000 us | 0.00% / 0.000 us | 0.10% / 0.007 us |
| | state 写回 | 1.11% / 0.049 us | 0.38% / 0.012 us | 3.80% / 0.250 us | 0.26% / 0.016 us |
| | packed P/N 或 QKV consumer 写回 | 2.68% / 0.118 us | 3.04% / 0.098 us | 16.37% / 1.079 us | 1.28% / 0.081 us |
| | padding zero / store drain | 2.74% / 0.121 us | 2.92% / 0.094 us | 0.91% / 0.060 us | 1.13% / 0.072 us |
| **总计** | **kernel latency** | **100.00% / 4.410 us** | **100.00% / 3.217 us** | **100.00% / 6.589 us** | **100.00% / 6.355 us** |

表中的 FC1 init `state/residual/parameter 读与 decode` 不代表读取历史零 state；它主要包含当前
input/shared reconstruction、参数与地址 decode。真正的 history-state read 已由 init specialization
去除。

## 5. Loading 的硬件流量证据

下表是 steady case 的整次 kernel launch 统计。warm-cache 是与当前 isolated CUDA Graph latency
相同的缓存环境；forced-cold 只用来估计冷启动时真实 DRAM 流量，不能与 warm latency 混合计算。

| Linear steady | L1 global load | L1 global store | warm DRAM read | warm L2 read hit | forced-cold DRAM read | shared load wavefront | shared bank conflict | BMMA warp inst | reg/thread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV | 9.361 MB | 1.273 MB | 9.984 KB | 100.00% | 2.315 MB | 167700 | 13824 | 96768 | 128 |
| Projection | 3.660 MB | 1.323 MB | 0.000 KB | 100.00% | 1.120 MB | 47232 | 0 | 32256 | 127 |
| FC1 | 14.168 MB | 3.636 MB | 6.272 KB | 100.00% | 3.067 MB | 387072 | 0 | 147456 | 60 |
| FC2 | 11.402 MB | 1.302 MB | 7.936 KB | 100.00% | 2.159 MB | 188928 | 0 | 129024 | 128 |

这说明当前 isolated replay 中权重已被 L2 缓存。L1 global request 大于 cold DRAM bytes，主要来自
不同 CTA 对相同权重区域的逻辑请求；它不能直接解释成每次都从 DRAM 重新读取。因此当前数据支持
“QKV/FC1 存在暴露的 pipeline/sync 延迟”，但不支持“当前 kernel 已经 DRAM 带宽饱和”的结论。

## 6. 四种 Linear 的优化方向

### 6.1 QKV：先解决 shared 路径与 tail，而不是单押 BMMA

QKV steady 的前三项非常接近：Loading 1.576 us、BMMA/结果 1.610 us、Tail 1.225 us。建议顺序：

1. 单独定位 13824 个 shared-load bank conflict 的来源，重点检查旧 shared-transpose/fragment 布局；
2. 将 `shared->register weight fragment` 的 0.262 us 与 V consumer packing 一起优化，避免只是把冲突转成更多 shuffle；
3. 缩减 tail setup/index 的 0.290 us，并尝试 resource-capped late state prefetch；
4. 保持 QKV custom-owner gate 独立。此前整条 custom-owner 候选在 steady 上约为 -0.09%，不能因为局部表项大就整路重新开启。

### 6.2 Projection：BMMA/plane combine 第一，神经元公式第二

Projection steady 的 BMMA 指令和 plane 合并共 1.334 us，占 40.86%。优先优化 W4 plane coefficient
合并、整数依赖链和 BMMA issue scheduling。Tail 的神经元公式为 0.390 us，当前 endpoint 路径仍有
逐元素转换/算术机会；可以实验 half2/half4 公式，但必须做 bit-exact 或端到端 accuracy 验证。

Loading 只有 0.737 us，且 pipeline wait/sync 仅 0.187 us；在 BMMA/plane combine 未下降前，不应把
主要工程量放到继续增加 global-memory staging。

### 6.3 FC1：steady 优先隐藏 state read，init 优先精简 ballot/pack/store

FC1 steady 最大单项是 state/residual/parameter read/decode 的 1.397 us。S11 direct owner 仅使用
60 registers/thread，理论上仍可测试一行 owner-native late prefetch，但必须限制寄存器不超过 64；若
live range 扩大导致每 SM 从 4 CTA 降到 3 CTA，收益很可能反转。

第二项 pipeline wait/sync 为 1.184 us。这里可测试 activation/weight stage 的 producer-consumer
距离和 wait-group 位置，但不能简单删除必要的 CTA 同步。

FC1 init 应单独优化：packing compute 0.590 us，加 packed P/N 写回及其地址/control 1.079 us，合计：

$$
T_{FC1,init,pack+store}=1.669\ \mathrm{us}=25.32\%.
$$

应针对旧 shared-transpose 路径减少 ballot、`frag_off_A` 地址计算、分支 reconvergence 与 padding；
此前 FC1 init custom owner 实测约 -3.33%，所以不建议直接把 steady owner 路径照搬到 init。

### 6.4 FC2：先优化 BMMA mainloop，不要先优化 state/store

FC2 steady 的 BMMA 本体为 2.292 us，P/N 与 W4 plane 合并为 1.905 us，二者合计：

$$
T_{FC2,mainloop}=4.197\ \mathrm{us}=63.39\%.
$$

而 Tail + Store 合计只有 1.054 us。优化优先级应是：

1. 缩短 P/N 双 accumulator 与四个 W4 plane 的整数合并依赖链；
2. 检查 weight fragment 的驻留顺序和 BMMA issue 间隔，减少 control/scoreboard 暴露；
3. 对 compile-time 固定 K3072 完全展开后的 coefficient combine 做 SASS 级消除；
4. 只有 mainloop 有实质下降后，再处理 0.357 us state read 和 0.139 us packing。

此前 M32N32 对 FC2 只有约 0.7% 局部收益，Split-K 约为 -9.1%，不能在没有新资源证据时重复同一路径。

## 7. 统计稳定性与限制

三次 SourceCounters 的 pooled sample 和四个大项 min/max 如下：

| Linear steady | pooled samples | Loading range | BMMA/结果 range | Tail range | Store range |
|---|---:|---:|---:|---:|---:|
| QKV | 1772 | 34.09%-35.15% | 34.69%-36.52% | 25.91%-27.75% | 2.81%-3.48% |
| Projection | 837 | 19.77%-27.06% | 41.58%-49.22% | 26.07%-27.90% | 3.88%-5.28% |
| FC1 | 2623 | 26.31%-29.19% | 31.05%-33.94% | 33.60%-35.48% | 5.13%-6.16% |
| FC2 | 2002 | 13.63%-20.66% | 66.06%-67.32% | 10.26%-17.19% | 2.71%-3.02% |

Projection 和 FC2 的 Loading/Tail 互相有一定采样摆动，但“Projection 以 BMMA/结果为第一大项”和
“FC2 约三分之二在 BMMA/结果”在三次采样中均成立。

另外需要注意：

- `0.000 us` 表示该子项低于当前 PC sampling 分辨率，不代表硬件绝对没有开销；
- store 大项包含地址/control、实际 `STG`、padding 和观测到的 store drain；异步 memory service 不能被单独完整计时；
- 这些是四个融合 kernel 的 isolated latency，不是把端到端网络 latency 按四种 linear 次数相乘后的总占比；
- NCU 会扰动执行，绝对 latency 取自非 NCU 的 CUDA Graph 计时，NCU 只提供比例和硬件计数器。

## 8. 代码位置与复现

主要代码区域：

- global-to-shared staging 与双缓冲：`torch_extension/w5a1_bgemm_kernel.cu` 的 mainloop staging；
- shared fragment load/BMMA：同文件的 W4A2 BMMA mainloop；
- FC1 direct tail：`torch_extension/w5a1_bgemm_kernel.cu:2656` 附近；
- endpoint direct tail：`torch_extension/w5a1_bgemm_kernel.cu:3691` 附近；
- QKV old shared tail：`torch_extension/w5a1_bgemm_kernel.cu:4594` 附近。

机器可读结果：

```text
results/profiles/snn_s11_four_stage_breakdown_gpu0.json
```

汇总脚本：

```text
scripts/summarize_snn_s11_four_stage_breakdown.py
```

在已有 NCU report 上重建 JSON：

```bash
python3 scripts/summarize_snn_s11_four_stage_breakdown.py
```

输入的 SourceCounters report 命名为：

```text
results/profiles/snn_s11_four_stage_<case>[_r2/_r3]_gpu0.ncu-rep
```

warm/cold raw metric report 分别以 `_metrics_gpu0.ncu-rep` 和
`_cold_metrics_gpu0.ncu-rep` 结尾。JSON 中记录了每份 report 的 SHA256，便于检查报告和原始数据
是否仍对应同一轮 profiling。

---

## 9. S11.1 优化总览

S11.1 以本报告前面给出的 S11 四阶段 breakdown 为依据，一共实现并测试了 P0-P5 六个候选，
同时测试了 `ldmatrix` 能否替换当前 shared-to-register fragment load。最终只启用 P0、P1、P2：

| 编号 | 修改位置 | 直观作用 | 最终状态 |
|---|---|---|---|
| P0 | FC2 BMMA/结果 | 让 BMMA 顺便完成一次 INT32 加法 | **启用** |
| P1 | FC1 init Store | 将相邻两个 32-bit PackedA2 word 合并为一次 64-bit 写回 | **启用** |
| P2 | FC1 steady Tail/Loading overlap | 提前读取 voltage，并用后续 BMMA 隐藏等待 | **启用** |
| P3 | QKV Tail/consumer handoff | 用一个 32-bit shared word 替代四次 byte store | 关闭：steady 变慢 |
| P4 | Projection Tail 神经元 | 用 FP16 half2 并行执行 endpoint 公式 | 关闭：端到端不再 bit-exact |
| P5 | Loading 地址计算 | 将固定 shape 的部分 64-bit offset 改成 32-bit | 关闭：主要路径变慢 |
| ldmatrix | shared-to-register | 尝试用矩阵加载指令代替 `ld.shared.v4.b32` | 关闭：microbenchmark 慢 30.96% |

### 9.1 P0-P5 在完整 fused linear 中的位置

下面这张图把 S11.1 的每个候选映射回本文的四阶段定义：

```text
                 S11/S11.1 fused W4A2 linear

 Global activation / W4 weight / state
                    |
                    v
 +--------------------------------------------------------------+
 | 1. Loading                                                   |
 | address -> cp.async -> shared double buffer -> register frag |
 |   ^ P5                                      ^ ldmatrix probe |
 +--------------------------------------------------------------+
                    |
                    v
 +--------------------------------------------------------------+
 | 2. BMMA / 结果                                               |
 | A+/A- x W0,W1,W2,W3 -> P/N accum -> coefficient combine      |
 |                                      ^ P0                    |
 +--------------------------------------------------------------+
                    |
                    v
 +--------------------------------------------------------------+
 | 3. Tail 神经元                                               |
 | owner layout -> state read -> ST-BIF -> predicate -> packing |
 |                    ^ P2         ^ P4          ^ P3(QKV V)    |
 +--------------------------------------------------------------+
                    |
                    v
 +--------------------------------------------------------------+
 | 4. Store                                                     |
 | state / residual / PackedA2 P/N / QKV consumer output        |
 |                              ^ P1(FC1 init)                   |
 +--------------------------------------------------------------+
```

这六个候选没有改变网络结构，也没有按 block 或 timestep 做动态调度。所有选择都在编译期完成：

```text
同一种 linear + 同一种 init/steady specialization
                     |
                     +-- 所有 transformer block 使用同一条路径
                     +-- 所有适用 timestep 使用同一条路径
```

## 10. P0：FC2 unit-plane accumulator seed

### 10.1 它解决什么问题

FC2 steady 中，BMMA 本体与 P/N/W4 plane 合并合计占 63.39%。P0 不减少 BMMA 数量，而是针对
其中 `P/N 与 W4 plane 合并/累加/control` 的整数依赖链，删除一次可避免的显式 accumulator add。

W4 权重四个 bit-plane 的有符号系数是：

$$
c_p\in\{1,2,4,-8\}.
$$

每个 activation 又由 positive 和 negative 两个 A1 plane 表示，所以一个 weight plane 的结果为：

$$
R_p=P_p-N_p.
$$

### 10.2 S11 原来的流程

```text
plane 0: BMMA(A+, W0) -> P0 --+
         BMMA(A-, W0) -> N0   +-> R0=P0-N0 -> total += 1*R0

plane 1: BMMA(A+, W1) -> P1 --+
         BMMA(A-, W1) -> N1   +-> R1=P1-N1 -> total += 2*R1

plane 2: BMMA(A+, W2) -> P2 --+
         BMMA(A-, W2) -> N2   +-> R2=P2-N2 -> total += 4*R2

plane 3: BMMA(A+, W3) -> P3 --+
         BMMA(A-, W3) -> N3   +-> R3=P3-N3 -> total += -8*R3
```

即使 plane 0 的系数是 1，旧代码仍先计算 `P0-N0`，然后再执行一次 `total += R0`。

### 10.3 S11.1 的流程

P0 先处理 plane 1、2、3，最后处理 unit plane 0：

```text
planes 1,2,3
    |
    v
total = 2*R1 + 4*R2 - 8*R3
    |
    |  把 total 直接放入 positive BMMA accumulator
    v
BMMA(A+, W0, accumulator=total)
    |
    v
P0' = total + P0
    |
    v
total = P0' - N0
```

等价关系为：

$$
P_0'=total+P_0,
$$

$$
P_0'-N_0=total+(P_0-N_0).
$$

可以把它理解为：原来需要“Tensor Core 算一次，CUDA Core 再加一次”；现在把已有结果作为
Tensor Core accumulator 的初值，让 Tensor Core 自带的 accumulate 机制顺便完成这次加法。

### 10.4 它减少和不减少什么

| 项目 | 是否变化 |
|---|---|
| BMMA 次数 | 不变 |
| activation/weight 读取字节 | 不变 |
| 数学结果与 INT32 累加顺序 | 等价，bit-exact |
| 显式 INT32 vector add | 每个输出 fragment、每个 K256 少一次 |
| intermediate live range | 缩短，NCU 中 FC2 register/thread 从 128 降到 110 |

P0 独立测试中 FC2 steady 提升约 0.98%；P0+P1+P2 最终组合中 FC2 init/steady 分别提升
1.03%/1.55%。它只对 `FIXED_K_TILES == 6` 的 FC2 specialization 生效，不会误改 K768
projection。

## 11. P1：FC1 init PackedA2 64-bit 写回

### 11.1 它解决什么问题

FC1 init 没有历史 state，但它的 packing compute 和 PackedA2 写回合计为：

$$
0.590+1.079=1.669\ \mathrm{us},
$$

占整个 FC1 init kernel 的 25.32%。P1 针对的是其中的 Store 指令和地址发射，不改变 ballot
本身，也不减少需要写入的有效数据字节。

### 11.2 PackedA2 word 是怎样生成的

一个 warp 的 32 个 lane 分别判断自己的 spike code：

```text
32 lanes 的 code
      |
      +-- ballot(code > 0) --> positive_word: uint32
      |
      +-- ballot(code < 0) --> negative_word: uint32
```

每个 bit 对应一个 activation 位置。旧路径对每个 word 分别执行 32-bit global store：

```text
positive: STG32(g0), STG32(g1), STG32(g2), STG32(g3)
negative: STG32(g0), STG32(g1), STG32(g2), STG32(g3)
```

### 11.3 为什么配对的是 g0/g2 和 g1/g3

loop iteration 的先后顺序不等于 PackedA2 的物理地址顺序。`frag_off_A` 中，row 与 row+8 的
word 才彼此相邻：

```text
逻辑产生顺序:   g0       g1       g2       g3
对应行组:       row0     row1     row0+8   row1+8

物理相邻关系:  [ g0 ][ g2 ]     [ g1 ][ g3 ]
                   |                 |
                   +--- uint64 ------+
```

因此 S11.1 先在寄存器中保留四个 ballot word，再执行：

```text
uint64 pair0 = g0 | (uint64(g2) << 32)
uint64 pair1 = g1 | (uint64(g3) << 32)

positive: STG64(pair0), STG64(pair1)
negative: STG64(pair0), STG64(pair1)
```

### 11.4 为什么会更快

```text
S11:    8 x STG32 + 8 次标量 store 地址发射
S11.1:  4 x STG64 + 4 次向量 store 地址发射
```

总写回字节数相同，但 store 指令、地址/control 和 store queue 请求数下降。P1 没有增加
FC1 init 的寄存器数量：S11 和 S11.1 都是 68 registers/thread，理论 occupancy 都是 50%。

首版实现曾错误配对相邻 iteration，导致 PackedA2 word 错位；最终通过 voltage、tracer、positive、
negative 全 buffer exactness 检查后才接受。P1 独立提升 3.40%，最终组合中的 FC1 init 提升
5.08%。

## 12. P2：FC1 steady voltage late-prefetch

### 12.1 它解决什么问题

S11 的 FC1 steady 最大单项是 state/residual/parameter read/decode：1.397 us，占 21.27%。
旧路径直到 mainloop 完全结束才读取 neuron voltage，global-load latency 会直接暴露在 tail 上。

```text
S11 时间线

K256 tile0 -> tile1 -> tile2 -> tile3 -> tile4 -> tile5
                                                    |
                                                    v
                                       load voltage + wait
                                                    |
                                                    v
                                           ST-BIF + pack
```

### 12.2 S11.1 如何隐藏读取延迟

P2 在第一个实际 K256 tile consume 完成后，按最终 custom-owner channel 地址发出两组 64-bit
voltage load：

```text
S11.1 时间线

K256 tile0 -> issue 2 x uint64 voltage load
                       |
                       +-------------------------------+
                                                       |
tile1 -> tile2 -> tile3 -> tile4 -> tile5              |
  ^                                                     |
  +------ 后续 BMMA 与 global load memory service 重叠 -+
                                                       |
                                                       v
                                             consume voltage
                                                  |
                                                  v
                                           ST-BIF + pack
```

理想化地说，旧时间接近：

$$
T_{old}=T_{mainloop}+T_{voltage\ load}+T_{tail},
$$

预取后变成：

$$
T_{new}=T_{tile0}+\max(T_{remaining\ BMMA},T_{voltage\ load})+T_{tail}.
$$

它没有删除 voltage 读取，而是把等待放到本来就要执行的 BMMA 背后。

### 12.3 为什么只预取 voltage，不连 tracer 一起预取

预取越多，数据在寄存器中存活得越久。若寄存器跨过资源边界，FC1 steady 可能从 4 CTA/SM
下降到 3 CTA/SM，局部隐藏 latency 的收益会被 occupancy 退化抵消。

最终选择是：

```text
提前预取: 2 x uint64 voltage
tail 再读: tracer
```

NCU 结果为：

| Variant | Registers/thread | Register CTA limit | Theoretical occupancy | Achieved occupancy |
|---|---:|---:|---:|---:|
| S11 | 60 | 4 | 66.67% | 43.81% |
| S11.1 | 62 | 4 | 66.67% | 45.08% |

所以 P2 增加了 2 个 registers/thread，但没有跨过 occupancy 边界。P2 独立提升 3.89%，最终组合
中的 FC1 steady 提升 6.80%。

## 13. P3-P5 为什么没有进入最终 S11.1

“已经实现”不等于“必须启用”。S11.1 对每个候选同时要求：目标路径有稳定收益、steady 不退化、
资源不跨边界、端到端数值满足要求。

### 13.1 P3：QKV V word scratch

P3 试图消除 V consumer handoff 中分散的 byte store：

```text
S11

uint32 tracer
    |
    +-> byte0 -> shared[1]
    +-> byte1 -> shared[3]
    +-> byte2 -> shared[5]
    +-> byte3 -> shared[7]
                         |
                         v
                 逐 byte 读取并拼 AV nibble

P3

uint32 tracer -> one aligned shared uint32 store
                         |
                         v
                 load word -> shift/mask -> AV nibble
```

它确实使 init 提升约 1.08%，但 steady 在正反 capture 顺序下都慢约 0.39%。减少 byte store 后，
consumer 新增了 word address、shift/mask 和更长的 live range；QKV 还存在 consumer layout 与 CTA
同步约束，所以局部优化没有形成 steady 净收益。T2-T8 都会执行 steady，最终关闭 P3。

### 13.2 P4：Projection half2 endpoint

P4 将四个 channel 的 endpoint 公式从逐元素路径改成两组 half2：

```text
S11 scalar path

channel0 -> convert/scale/bias/trace/compare
channel1 -> convert/scale/bias/trace/compare
channel2 -> convert/scale/bias/trace/compare
channel3 -> convert/scale/bias/trace/compare

P4 half2 path

(channel0, channel1) -> __hfma2 -> half2 compare
(channel2, channel3) -> __hfma2 -> half2 compare
```

单 kernel fixture 中 init/steady 分别提升 2.18%/1.02%，但 half2 fused arithmetic 改变了完整模型
上的 FP16 rounding 和 threshold 边界。100 张端到端检查出现 1 个分类结果变化，因此不满足本轮
bit-exact 接受条件。P4 被关闭，而不是用小幅精度变化换取 latency。

### 13.3 P5：32-bit fixed-shape address

P5 的动机是用 32-bit offset 替代部分 64-bit multiply/add：

```text
base pointer + int64(row * stride + tile_offset)
                    |
                    v
base pointer + uint32(pre-specialized offset)
```

但是固定 ViT-B shape 下，编译器已经能折叠大量常量 stride。显式改成 32-bit 后还可能增加类型转换、
改变地址依赖链和寄存器调度。实测结果为：

| Linear | init | steady |
|---|---:|---:|
| QKV | +1.70% | -0.23% |
| Projection | -3.54% | -1.85% |
| FC1 | -1.51% | -0.68% |
| FC2 | -1.81% | -5.26% |

因此不能仅根据 CUDA 源码中的 `int64_t` 数量判断地址优化是否有效；必须检查最终 SASS 和 latency。
P5 默认关闭。

## 14. 为什么 ldmatrix 没有加速当前 b1 BMMA fragment load

### 14.1 两条加载路径

当前每个 warp 从 shared memory 取得 512 bytes fragment，每个 lane 直接得到 4 个连续 `uint32`：

```text
shared memory
    |
    v
ld.shared.v4.b32
    |
    v
lane 0: r0 r1 r2 r3
lane 1: r4 r5 r6 r7
...
    |
    v
当前 b1 BMMA 需要的 owner layout
```

实验路径为：

```text
shared memory
    |
    v
ldmatrix.sync.aligned.m8n8.x4.shared.b16
    |
    v
四个 8x8 b16 matrix 的 ldmatrix lane layout
    |
    v
还需要额外 lane/register permutation
    |
    v
b1 BMMA owner layout
```

`ldmatrix` 是按照矩阵行和 lane group 分发寄存器，不是“任何 Tensor Core operand 都能自动更快”的
通用 load。当前 BMMA 是 b1 operand，而试验指令是 b16 matrix-load layout。

### 14.2 实测结果

| Shared-to-register 路径 | 读取量 | latency | 相对 direct |
|---|---:|---:|---:|
| `ld.shared.v4.b32` | 512 B/warp | **25.333759 us** | 1.000x |
| `ldmatrix.m8n8.x4.b16` | 512 B/warp | 33.177601 us | **1.309620x** |

两条路径读取的 128 个 word 集合完全相同，但只有 2/128 个 lane/register 位置相同。也就是说，
`ldmatrix` 在尚未支付 permutation/shuffle 成本前就已经慢 30.96%；真正接入 production 只会更差。
所以 S11.1 保留现有连续、对齐的 `ld.shared.v4.b32`。

## 15. S11.1 最终数据流

将三个接受项放在一起，最终路径如下：

```text
                               S11.1

activation / weight
        |
        v
cp.async + double-buffer shared staging
        |
        v
ld.shared.v4.b32                         <- ldmatrix rejected
        |
        v
A+/A- and W4 plane fragments
        |
        +---------------- FC1 steady tile0 ----------------+
        |                                                   |
        |                                      prefetch voltage (P2)
        |                                                   |
        v                                                   |
BMMA + P/N accum                                            |
        |                                                   |
        +-- FC2: planes 1/2/3 -> plane0 accumulator seed ---+-- P0
        |
        v
INT32 result -> FP16 scale/bias -> custom owner
        |
        v
ST-BIF neuron + ballot/pack
        |
        +-- FC1 init: pair row,row+8 words -> STG64 ----------- P1
        |
        v
state / PackedA2 / residual output
```

三个优化分别覆盖了三个不同阶段：

- P0 减少 FC2 BMMA 结果合并的整数指令；
- P1 减少 FC1 init PackedA2 store 指令和地址发射；
- P2 将 FC1 steady state load 与 BMMA 重叠。

这也是它们能够组合而不互相冲突的主要原因。

## 16. S11.1 kernel 与端到端收益

### 16.1 目标 kernel

表中为 baseline-first 与 candidate-first 两种 capture 顺序的 median 平均。QKV 和 Projection 的
cubin 没有被最终 P0/P1/P2 修改，所以它们只是 control case，不把测量摆动归因于 S11.1。

| Kernel | S11 | S11.1 | 延迟降低 | 主要来源 |
|---|---:|---:|---:|---|
| FC1 init | 6.502144 us | **6.171648 us** | **5.083%** | P1 store vectorization |
| FC1 steady | 6.640640 us | **6.188912 us** | **6.802%** | P2 voltage prefetch overlap |
| FC2 endpoint init | 6.429888 us | **6.363696 us** | **1.029%** | P0 plane seed |
| FC2 endpoint steady | 6.650624 us | **6.547456 us** | **1.551%** | P0 plane seed |

isolated kernel 的百分比不能直接乘以 12 个 block 后与端到端严格相加，因为 CUDA Graph 中还存在
其他 kernel、cache 热度、跨 kernel overlap 和 launch 排列。端到端必须单独测量。

### 16.2 端到端 T1-T8

100 张固定 ImageNet 图片，正反 capture 顺序平均：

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

T1 的 1.725% 主要来自 FC1 init 的 P1 和 FC2 init 的 P0；T2-T8 额外重复使用 FC1 steady P2 与
FC2 steady P0，因此绝对节省随 timestep 增长。

### 16.3 正确性

最终 P0+P1+P2 在 100 张图片的 T1-T8 上均满足：

```text
maximum absolute logit error = 0
mean absolute logit error    = 0
prediction agreement         = 100%
top-1 accuracy change        = 0 percentage point
```

top-1 correct 曲线在 S11 和 S11.1 中均为：

```text
T1-T8: 76, 78, 78, 81, 79, 80, 80, 80
```

## 17. 如何结合原 S11 breakdown 理解下一步优化

第 3、4 节的大表是 **S11 baseline 的四阶段占比**；S11.1 用这些数据选择优化方向，但没有把
SourceCounters 比例机械地减去。原因是 P2 会让 state load 与 BMMA 重叠，P0/P1 也会改变编译器
调度，因此阶段时间不是简单串行相加。

可以按下面方式理解 S11.1 之后的剩余问题：

| Linear | S11.1 已处理 | 仍然值得关注 |
|---|---|---|
| QKV | P3 与 ldmatrix 已试验并拒绝 | shared bank conflict、V consumer layout、steady tail |
| Projection | P4 已试验但因数值变化拒绝 | 保持 FP16 bit-exact 前提下缩短 plane combine 和 neuron 公式 |
| FC1 init | P1 减少 PackedA2 store 发射 | ballot/pack compute、shared-to-register activation、pipeline wait |
| FC1 steady | P2 隐藏一部分 voltage load | tracer/state decode、pipeline wait；继续预取必须守住 4-CTA 边界 |
| FC2 | P0 删除 unit-plane 显式 add | BMMA issue、其余三个 plane coefficient combine、2-CTA 资源上限 |

S11.1 的完整实验轨迹、所有 P0-P5 正反顺序 JSON、NCU 资源文件和复现命令另见：

```text
docs/SNN_S11_1_P0_P5_LDMATRIX_OPTIMIZATION_ZH.md
```
