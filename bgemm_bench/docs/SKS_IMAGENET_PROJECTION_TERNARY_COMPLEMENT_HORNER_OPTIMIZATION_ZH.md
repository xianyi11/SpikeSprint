# ImageNet Projection Ternary W4A2 Orin 优化报告

> 更新：本文记录的 T1 已被后续 T14 M64×N64 core-only 结果取代。生产
> linear 双 accumulator 的回迁实验及最新 CUTLASS 对比见
> `SKS_IMAGENET_PROJECTION_TERNARY_PRODUCTION_CORE_OPTIMIZATION_ZH.md`。

## 1. 结论

本轮只优化 SpikeSprint Kernel Suite 中 ImageNet ViT-B 的 ternary
Projection：

$$
M=197,\qquad K=768,\qquad N=768.
$$

最终接受 `t1_complement_horner_m4n2`：

- 用补集恒等式把 P/N 两套计算压缩到一套 INT32 accumulator；
- 用 Horner 顺序完成 signed W4 bit-plane 合并；
- 使用 $$M128\times N64$$ CTA，将完整权重的 CTA 级重复载入从7个
  M-block 降到2个；
- 三个 K256 stage 一次性驻留 shared memory，mainloop 只保留一次 CTA
  barrier；
- 三个 K stage 的 P/N fragment 全部缓存并跨四个 W plane 复用。

正式 core-only 结果为：

| Kernel | Median latency | Paired result vs CUTLASS |
|---|---:|---:|
| CUTLASS signed W4A4 | $$19.006\ \mu s$$ | $$1.0000\times$$ |
| T1 complement Horner | $$24.408\ \mu s$$ | $$0.7733\times$$ |

T1 仍比 CUTLASS 慢。按 ABBA 配对比值，CUTLASS 相对 T1 为：

$$
\frac{1}{0.7733}=1.2931\times.
$$

这是 ternary 的两倍 BMMA 数量所形成的主要下限，而不是正确性、spill 或
shared bank conflict 问题。

## 2. 现有 ternary 路径已经完成的优化

现有通用 W4A2 路径不是朴素 kernel。其优化来自多个历史版本，主要包括以下
方面。

### 2.1 P/N fragment-major 预打包

Ternary activation 被表示为正、负两个 bit-plane：

$$
A=P-N.
$$

P/N 与 W4 都离线打包成 BMMA 原生 fragment-major 布局。global-to-shared 是
连续16字节 `cp.async`，shared-to-register 不需要 `ldmatrix`，而且实测没有
shared-load bank conflict。

### 2.2 P/N 共享 W fragment

对每个 W4 plane，现有 kernel 只加载一次 W fragment，并依次送给 P、N 两条
BMMA dependency chain：

$$
C_b=\operatorname{BMMA}(P,W_b)-\operatorname{BMMA}(N,W_b).
$$

因此 ternary 的 activation 计算量是 binary 的两倍，但权重流量不是两倍。

### 2.3 双 BMMA dependency chain

现有 `DUAL_A2_ACCUM` 同时保留 positive/negative partial accumulator。两条独立
链可以隐藏单条 BMMA accumulator dependency latency，避免先完整计算 P、再串行
计算 N。

### 2.4 A fragment 跨四个 W plane 复用

S7.5 路径把一个 K stage 的 P/N fragment 先加载到寄存器，再在四个 W4 plane
之间复用，避免 shared A 被重复读取四遍。代码开关为
`S75_REUSE_A_W4_PLANES`。

### 2.5 K256 两级流水和固定形状展开

S7.2 将 K512 stage 拆成 K256 stage，并使用双缓冲 `cp.async` pipeline。ViT-B
固定形状还将 K tile 数模板化：

$$
K768=3\times K256.
$$

这删除了通用循环边界、部分除法和动态地址计算。

### 2.6 成熟的 tile、资源和尾部处理

现有普通 Projection 使用 $$M32\times N64$$ CTA、256 threads，并针对 Orin/4090
反复平衡过寄存器、shared memory 和 CTA/SM。它还具备：

- FP16 scale/bias epilogue；
- QKV/Projection shared transpose 与 alias；
- FC1/FC2 的 ST-BIF、state、residual 和下一层 P/N pack 融合；
- dense、coarse、fine、sign-aware 多种稀疏模式；
- 固定 N64 weight-fragment 地址专化；
- 尾行 predicate 和 padded fragment 语义。

因此，新优化不能靠简单增加 `cp.async`、改变 bit packing 或删除 bank conflict
获得明显收益；这些工作现有路径已经完成。

## 3. 现有路径仍然存在的固定成本

### 3.1 Ternary 的 BMMA 数量下限

对一个 $$M16\times N8\times K256$$ 输出 fragment：

- CUTLASS signed W4A4：4条 `m16n8k64.s4`；
- binary W4A1：4个 W plane，共4条 BMMA；
- ternary W4A2：P/N 两极乘4个 W plane，共8条 BMMA。

所以 ternary 在不改变数学语义时必须发射：

$$
N_{\mathrm{BMMA,ternary}}=2N_{\mathrm{BMMA,binary}}.
$$

本轮优化不减少这8条 BMMA；它只减少 BMMA 周围的 accumulator、整数加权、同步
和 weight 重复加载。

### 3.2 两套 partial accumulator 和逐 tile 重组

现有通用路径对每个 W plane 建立：

$$
\text{partial}_{+},\qquad \text{partial}_{-},
$$

随后执行：

$$
C\mathrel{+}=c_b(\text{partial}_{+}-\text{partial}_{-}).
$$

这个结构有利于暴露两条 BMMA 依赖链，但增加了 live range、INT32 subtract/multiply
和 register pressure。并且通用 kernel 在每个 K 分块后做一次 plane 重组，不能利用
固定 K768 把重组推迟到完整 plane 结束。

### 3.3 $$M32\times N64$$ 的 weight 重复载入

Projection 的 M 方向需要7个 CTA block：

$$
\left\lceil\frac{197}{32}\right\rceil=7.
$$

每个 N64 weight tile 因而被7个 M block 重复读取。现有路径通过较小 CTA 获得更高
occupancy，但对固定 K768 Projection，weight 重复和 CTA 数量成为明显成本。

## 4. 新的单 accumulator 补集恒等式

对任意 W bit-plane，有：

$$
\operatorname{popc}(P\land W_b)-\operatorname{popc}(N\land W_b)
$$

$$
=\operatorname{popc}(P\land W_b)
+\operatorname{popc}(N\land\neg W_b)-\operatorname{popc}(N).
$$

Signed W4 的 bit-plane 系数为：

$$
c_0=1,\qquad c_1=2,\qquad c_2=4,\qquad c_3=-8,
$$

并满足：

$$
\sum_{b=0}^{3}c_b=-1.
$$

因此完整结果可以精确改写为：

$$
C=
\sum_{b=0}^{3}c_b
\left[
\operatorname{popc}(P\land W_b)
+\operatorname{popc}(N\land\neg W_b)
\right]
+\operatorname{popc}(N).
$$

定义：

$$
R_b=\sum_k
\left[
\operatorname{BMMA}(P_k,W_{b,k})
+\operatorname{BMMA}(N_k,\neg W_{b,k})
\right],
$$

则用 Horner 顺序计算：

$$
C=\left(\left(-2R_3+R_2\right)2+R_1\right)2+R_0
+\operatorname{popc}(N).
$$

这个形式只保留一套 accumulator。`~W` 在寄存器中生成，不增加 weight global 或
shared payload。最后的 $$\operatorname{popc}(N)$$ 是每行一个 INT32 correction；
完整元数据只有：

$$
197\times4=788\ \mathrm{B}.
$$

本轮 core-only benchmark 在计时区间外生成该 metadata。真正接入端到端时，应让
现有 ST-BIF/P-N pack producer 顺带累计 negative row count，而不是增加独立 producer
launch。

## 5. T1 固定形状 kernel

最终 T1 的几何为：

$$
\mathrm{CTA}=M128\times N64,
$$

$$
\mathrm{warp}=M32\times N32,
$$

$$
8\ \mathrm{warps}=256\ \mathrm{threads}.
$$

Grid 为：

$$
12\times2=24\ \mathrm{CTA}.
$$

三个 K256 stage 的 P、N 和四个 W plane 同时驻留 shared memory：

$$
3\times(4\ \mathrm{KiB}+4\ \mathrm{KiB}+8\ \mathrm{KiB})
=48\ \mathrm{KiB}.
$$

kernel 先完成全部 `cp.async`，然后只执行一次 `wait + barrier`。P/N 的全部 K768
fragment 缓存在寄存器中，并跨四个 W plane 复用。

与旧 $$M32\times N64$$ Projection 相比，weight CTA 级重复次数从7下降到2：

$$
\frac{7}{2}=3.5\times.
$$

## 6. T5 高 occupancy 负消融

T5 保留同一个补集/Horner 算法，但只把 W 放入 shared memory；P/N 每个 plane 从
global/L2 重读。资源变化为：

| Variant | Registers/thread | Dynamic shared | CTA/SM | Spill |
|---|---:|---:|---:|---:|
| T1 cached P/N | 114 | 48 KiB | 2 | 0 |
| T5 global P/N | 64 | 24 KiB | 4 | 0 |

T5 的24个 CTA 可以在8个 SM 上一波驻留，但 P/N 被读取四遍。正式 ABBA 的 paired
结果为：

$$
\frac{t_{T1}}{t_{T5}}=0.9305,
$$

所以 T5 反而慢：

$$
\frac{1}{0.9305}-1=7.47\%.
$$

结论是 Projection 并非只由 occupancy 决定。T1 已经达到2 CTA/SM、16 active
warps/SM；继续增加 CTA 的收益不足以覆盖三遍额外 P/N 读取和相应地址指令。

## 7. SASS 和资源

| 指标 | T1 cached P/N | T5 global P/N |
|---|---:|---:|
| Static SASS slots | 1056 | 1088 |
| BMMA | 192 | 192 |
| `BAR.SYNC` | 1 | 1 |
| `LDGSTS` | 18 | 12 |
| `LDS` | 60 | 48 |
| `LDG` | 4 | 52 |
| Registers/thread | 114 | 64 |
| Local bytes/thread | 0 | 0 |

两者 BMMA 数完全一致，证明 T5 不是少算。T5 的 static `LDG` 从4增加到52，是
occupancy 提升仍然变慢的直接机器码证据。

## 8. 正式实验口径

- Device：NVIDIA Jetson Orin Nano，SM87，8 SM；
- Power mode：25 W；
- 输入：5组 SKS ternary activation 和对应 signed W4 weight；
- packing、allocation、negative-row-count producer 均不计时；
- CUTLASS 与 T1 都输出预分配 $$197\times768$$ INT32；
- 直接调用 C++/CUDA binding，不统计 Python dataclass 检查；
- warmup 20次，stabilization 1000 ms；
- 每个 block 200次，ABBA 9轮；
- 最终 winner 额外同步重放1000次。

当前用户没有 root 权限锁定 `jetson_clocks`，因此正式结论使用每个 ABBA quartet
内的配对比值，不使用跨时段绝对延迟比。

## 9. 五组 SKS 正式结果

| Repeat | CUTLASS core | T1 core | Paired T1/CUTLASS | T5 core | Legacy W4A2 FP16 |
|---:|---:|---:|---:|---:|---:|
| 0 | $$19.819\ \mu s$$ | $$25.328\ \mu s$$ | $$0.7826\times$$ | $$27.354\ \mu s$$ | $$49.286\ \mu s$$ |
| 1 | $$19.155\ \mu s$$ | $$25.816\ \mu s$$ | $$0.7420\times$$ | $$26.712\ \mu s$$ | $$49.268\ \mu s$$ |
| 2 | $$19.006\ \mu s$$ | $$24.408\ \mu s$$ | $$0.7733\times$$ | $$26.730\ \mu s$$ | $$49.308\ \mu s$$ |
| 3 | $$18.863\ \mu s$$ | $$24.258\ \mu s$$ | $$0.7731\times$$ | $$26.546\ \mu s$$ | $$48.958\ \mu s$$ |
| 4 | $$18.976\ \mu s$$ | $$24.333\ \mu s$$ | $$0.7743\times$$ | $$26.425\ \mu s$$ | $$48.963\ \mu s$$ |

跨 repeat 中位数：

| Path | Median latency | 说明 |
|---|---:|---|
| CUTLASS | $$19.006\ \mu s$$ | core INT32，同口径 |
| T1 | $$24.408\ \mu s$$ | core INT32，同口径 |
| T5 | $$26.712\ \mu s$$ | core INT32；以 T1/T5 配对比判定 |
| Legacy | $$49.268\ \mu s$$ | FP16 epilogue + returned-output allocation，不与 core 直接等价 |

Legacy 数字用于显示现有部署路径的量级，不能把：

$$
\frac{49.268}{24.408}=2.0186\times
$$

直接写成严格的 core speed-up，因为旧路径包含 FP16 epilogue 和输出分配，而 T1 是
预分配 INT32 core。严格可比较的结论只有 T1 对 CUTLASS，以及 T1 对 T5。

## 10. 正确性和容量安全

- 5个 SKS repeat 在计时前后最大 INT32 误差均为0；
- T1 winner 同步重放1000次，最大误差为0；
- 新增3个 CUDA pytest 均通过；
- T1/T5 均无 local spill；
- benchmark 最终 CUDA allocated 约12 MiB、reserved 约28 MiB；
- 所有编译均设置 `MAX_JOBS=1`；
- 两次候选合并编译在可用内存接近3 GiB时主动终止，最终改成纯 CUDA/绑定分离并
  逐候选编译，未新增 swap 占用。

## 11. 后续仍可做的优化

### 11.1 融合 correction producer

端到端接入的第一优先级，是在现有 ST-BIF/P-N pack producer 内同步生成：

$$
r_m=\sum_k[N_{m,k}=1].
$$

这样 T1 不需要独立 row-count kernel，也不会增加一次额外 launch。

### 11.2 融合 FP16/endpoint epilogue

当前结果是 core-only。端到端 Projection 需要把 T1 的 INT32 fragment 直接接到：

- FP16 scale/bias；
- residual；
- endpoint ST-BIF state；
- 下一层 P/N pack。

只有完成这一层融合，才能把 core 收益计入 S12 的正式端到端结果。

### 11.3 利用真实 polarity sparsity 减少 BMMA

本轮 SKS activation 的非零密度约10%，P/N 各约5%。随机分布下，一个
$$M16\times K256$$ sign tile 几乎不会整块为空，因此 sign-aware skip 基本不能减少
BMMA。若真实 SViT timestep 存在大量 pure-positive、pure-negative 或全零 tile，可以
用 tag 动态把8条 BMMA降到4条或0条；这需要使用真实端到端 polarity histogram，不能
由随机 SKS 数据推断。

### 11.4 超越 CUTLASS 需要减少数学工作

T1 已经删除多 accumulator、降低 weight 重复、保持零 spill和一次 barrier，但仍有
两倍 tensor instruction。若要求稳定超过 CUTLASS，需要至少满足一项：

- 动态跳过一极 P/N；
- 改变 ternary 编码，使一次硬件指令表达三值乘法；
- 融合下游算子，让 CUTLASS 必须支付而 T1 可以删除的中间读写消失。

仅继续微调寄存器或 shared tile，不足以消除两倍 BMMA 的结构性差距。

## 12. 最终接纳状态

- 接受：`t1_complement_horner_m4n2`，作为 Projection ternary core 的正式候选；
- 拒绝：`t5_complement_global_a_m4n2`，原因是 paired latency 退化7.47%；
- 不宣称：T1 已经替换 S12 端到端 Projection；当前还缺 FP16/endpoint epilogue 与
  row-count producer 融合。

原始结果：`results/projection_orin_ternary_horner_abba_v1.json`。
