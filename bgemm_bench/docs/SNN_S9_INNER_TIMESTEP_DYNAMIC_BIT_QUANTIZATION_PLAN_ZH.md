# SNN S9：基于密度 Tag 的 Inner-Time-Step Dynamic-Bit Quantization 计划

## 1. 修订结论

S9 继续以 S7.2 为性能基线，但四状态 Tag 的定义严格服从：

```text
/home/kang_you/AsyncT/docs/tag_determination_algorithm_zh.md
```

并以以下 Python 代码作为数值参考实现：

```text
/home/kang_you/AsyncT/mlp_binary_tag_scheduling.py
/home/kang_you/AsyncT/spike_quan_layer.py
/home/kang_you/AsyncT/main_finetune_distill.py
```

`_ASPLOS2027__SpikeSprint.pdf` 只提供 inner-time-step dynamic-bit 的动机；
当 PDF、旧计划中的工程推断和上述判定算法不一致时，以判定算法和 Python
参考实现为准。

本次修订纠正了旧计划中的三个核心错误：

1. Tag 不是由正、负 bit-plane 是否非空直接决定，而是由完整
   `16×256` block 的总非零密度和多数极性决定；
2. `01/10` 会主动抑制少数极性 spike，`00` 也可能抑制非空 block，
   因此 S9 不再与无调度的 S7.2 逐 timestep bit-exact；
3. 被抑制的 spike 必须回滚到 ST-BIF membrane，不能只在 Linear consumer
   中少发一条 BMMA 指令。

S9 的正确合同是：CUDA S9 必须与“密度 Tag + membrane rollback”的 Python
参考实现一致；相对无调度 S7.2 的精度变化需要作为算法精度代价单独报告。

本计划把 `tau_skip_count=0、tau_binary_count=512` 选为
`S9-Aggressive` 主要性能候选，同时保留 `tau_binary_count=64` 的
`S9-Balanced` 作为精度锚点。aggressive 点必须通过正式 50K 精度复核，
不能只凭 5000 张 sweep 直接发布。

## 2. 算法合同

### 2.1 Block 布局

对每个 Linear 输入的 `[B,N,C]` 布局独立分块：

$$
H_{\mathrm{block}}\times W_{\mathrm{block}}=16\times256
$$

其中 16 是 token/row 方向，256 是 channel/K 方向。不同 batch 样本不得
跨样本合并成同一个 M16 block。

`after_attn_IF` 的原始布局为 `[B,H,N,D]`，判定前必须转换为：

$$
[B,H,N,D]\rightarrow[B,N,H\times D]
$$

调度完成后再恢复原布局。边缘 block 补零，但密度分母仍固定为：

$$
16\times256=4096
$$

### 2.2 统计量

候选 spike 先取符号：

$$
s_i\leftarrow\operatorname{sign}(s_i),
\qquad s_i\in\{-1,0,+1\}
$$

每个 block 统计：

$$
N_{\mathrm{pos}}=\sum_i\mathbf{1}(s_i>0)
$$

$$
N_{\mathrm{neg}}=\sum_i\mathbf{1}(s_i<0)
$$

$$
N_{\mathrm{nz}}=N_{\mathrm{pos}}+N_{\mathrm{neg}}
$$

$$
\rho=\frac{N_{\mathrm{nz}}}{4096}
$$

阈值必须满足：

$$
0\le\tau_{\mathrm{skip}}\le\tau_{\mathrm{binary}}\le1
$$

判定变量是总非零密度，不是少数极性占比，也不是 dominant-sign ratio。

### 2.3 四状态判定

| Tag | 条件 | 当前 timestep 发放 |
|---|---|---|
| `00` | 空 block，或 `0 < rho < tau_skip` | 全部抑制 |
| `01` | `tau_skip <= rho < tau_binary` 且 `N_pos >= N_neg` | 仅正 spike |
| `10` | `tau_skip <= rho < tau_binary` 且 `N_neg > N_pos` | 仅负 spike |
| `11` | `rho >= tau_binary` | 完整 ternary spike |

比较必须保持参考实现的边界语义：

- 密度等于 `tau_skip` 时不 skip；
- 密度等于 `tau_binary` 时选择 `11`；
- 正负计数相等时选择 `01`；
- `tau_skip=0` 时，只有完全为空的 block 使用 `00`。

### 2.4 两个整数运行点

S9 保留一个精度锚点，并新增一个主要性能候选：

| Profile | `tau_skip_count` | `tau_binary_count` | 用途 |
|---|---:|---:|---|
| `S9-Balanced` | 0 | 64 | 已有 50K T1 精度结果的稳健点 |
| `S9-Aggressive` | 0 | 512 | 本计划选择的激进性能点 |

对应阈值为：

$$
\tau_{\mathrm{skip}}=0
$$

$$
\tau_{\mathrm{binary,B}}=\frac{64}{4096}=0.015625
$$

$$
\tau_{\mathrm{binary,A}}=\frac{512}{4096}=0.125
$$

两个 profile 都不 skip 非空 block，避免 active skip 较高的精度代价；激进性
只来自扩大 binary 区间。部署热路径不需要 FP32 除法或比较，统一使用：

```text
if N_nz == 0:       tag = 00
elif N_nz < C_bin:  tag = 01 if N_pos >= N_neg else 10
else:               tag = 11

S9-Balanced:   C_bin = 64
S9-Aggressive: C_bin = 512
```

S9 的 kernel 模板支持 host 侧传入或编译期专化的整数 `C_bin`。若以后开放
任意浮点阈值，也应先在 host 侧生成并校验整数 cutoff，CUDA kernel 仍只
接收整数，不新增 FP32 算子。

## 3. S9 改变了什么

设候选 spike 为 `S_raw`，实际发放为 `S_scheduled`。四种模式分别是：

$$
S_{00}=0
$$

$$
S_{01,i}=\begin{cases}
S_{\mathrm{raw},i},&S_{\mathrm{raw},i}>0\\
0,&S_{\mathrm{raw},i}\le0
\end{cases}
$$

$$
S_{10,i}=\begin{cases}
S_{\mathrm{raw},i},&S_{\mathrm{raw},i}<0\\
0,&S_{\mathrm{raw},i}\ge0
\end{cases}
$$

$$
S_{11}=S_{\mathrm{raw}}
$$

因此 `01/10` 不等价于“原始 tile 天然只有一个符号平面”。一个原本同时
含正负 spike 的 block 也会因为密度低而进入 binary，并删除少数极性。

这带来两个同时发生的效果：

1. 算法层面改变当前 timestep 的 spike 发放时序；
2. 硬件层面把 ternary W4A2 的两个 activation bit-plane 减少到一个，
   从而少发一半 BMMA。

旧计划中的 `S9-E natural exact mode` 和额外的 `S9-L LoCC` 两阶段划分删除。
本计划中的 S9 就是算法文档定义的 density-tag scheduling。

## 4. ST-BIF 状态更新是正确性的核心

### 4.1 不能永久丢弃被抑制 spike

需要回滚的 spike 为：

$$
S_{\mathrm{rollback}}
=S_{\mathrm{raw}}-S_{\mathrm{scheduled}}
$$

如果先按 raw spike 更新了状态，则必须执行：

$$
V_t\leftarrow V_t+S_{\mathrm{rollback}}
$$

$$
T_t\leftarrow T_t-S_{\mathrm{rollback}}
$$

更适合融合 kernel 的等价形式是直接只用 scheduled spike 更新状态：

$$
H_t=V_{t-1}+X_t
$$

$$
V_t=H_t-S_{\mathrm{scheduled},t}
$$

$$
T_t=T_{t-1}+S_{\mathrm{scheduled},t}
$$

部署 CUDA 路径必须和 `ST_BIFNodeATGF_SS_CUDA` 的 prefire/reset 语义一起
核对，不能只复制上面三行的简化形式。

### 4.2 为什么每个 timestep 都必须重新判定

被抑制 spike 保留在 membrane 中，下一 timestep 可能再次成为候选 spike。
因此 Tag 的索引必须包含：

```text
sample × layer × M16 block × K256 block × timestep
```

Tag 不是 checkpoint 中的固定参数，也不能跨 timestep 缓存复用。early-exit
检查仍可每个 timestep 执行，但任意 horizon 的结果必须与相同调度算法的
参考实现比较，不能再要求与无调度 S7.2 完全一致。

## 5. 48 个调度位置

ViT-Base 的 12 个 block 中，每个 block 调度四个 Linear 输入：

| 模块 | 下游 Linear |
|---|---|
| `blocks.{i}.norm1.1` | QKV |
| `blocks.{i}.attn.after_attn_IF` | projection |
| `blocks.{i}.norm2.1` | FC1 |
| `blocks.{i}.mlp.act.1` | FC2 |

总数必须严格等于：

$$
12\times4=48
$$

明确不调度 `q_IF`、`k_IF` 和 `v_IF`。runtime 初始化时必须检查模块集合，
不允许匹配不足时静默继续。QKV Linear 消费经过调度的 `norm1.1` 输入，
但 QKV 输出的 q/k/v ST-BIF 不生成 density Tag，也不执行该回滚算法。

## 6. 数据通路

S9 的完整数据通路为：

```text
FP16 current / membrane
  -> ST-BIF raw candidate {-1,0,+1}
  -> P/N ballot + integer popcount
  -> M16×K256 count reduction
  -> 2-bit density tag
  -> suppress plane / scheduled P/N pack
  -> membrane/tracer rollback
  -> tag-aware W4A2 BMMA
```

所有计数和 Tag 使用整数；voltage、scale、bias 和原 S7.2 的 epilogue 保持
FP16。S9 不引入 FP32 kernel 或 FP32 中间 tensor。

## 7. Metadata ABI

### 7.1 最终 Tag 必须直接对应 M16×K256

推荐逻辑布局：

```text
tag_m16_k256: uint8 [B, ceil(N/16), ceil(C/256)]
```

每个元素只使用低 2 bit。第一版用一个 byte 换取简单、对齐且无位级写冲突
的访问；确认 tag 带宽成为瓶颈后，再评估四个 tag 打包到一个 byte。

以 batch 1、197 token 为例：

$$
K=768:\quad13\times3=39\ \mathrm{bytes}
$$

$$
K=3072:\quad13\times12=156\ \mathrm{bytes}
$$

### 7.2 旧的 K64 sign flags 不能直接代替 Tag

当前 `positive_fine_flags`、`negative_fine_flags` 和 `s81_k64_flags` 可复用来
产生局部统计，但不能通过 OR 四个 K64 flag 得到本算法的 Tag，原因是：

- 判定需要完整 K256 的 `N_nz`；
- binary 的正负选择需要比较完整 K256 的
  `N_pos` 和 `N_neg`；
- 一个 K64 中同时出现正负 spike，不代表完整 K256 一定使用 `11`。

正确的 partial metadata 是计数，而不是 presence bit：

```text
partial_pos_count: uint16 [B, M16, K64]
partial_neg_count: uint16 [B, M16, K64]
```

每个 M16×K64 最多包含 1024 个 spike，`uint16` 足够。最终计数为四个
相邻 K64 partial count 的整数和。

### 7.3 `PackedA2` 合同

建议扩展为：

```text
positive: scheduled positive plane
negative: scheduled negative plane
tag_m16_k256: final density tag
tag_policy_id: threshold/layout/version identifier
```

consumer 必须检查 tag policy 与 checkpoint/runtime policy 一致。缺失或不匹配
时只能显式报错或切回完整无调度 S7.2；不能把旧 presence flag 解释成新 Tag。

## 8. Producer 设计

### 8.1 正确性版本：两阶段 reference CUDA 路径

先实现一个不追求最终 latency 的 CUDA reference：

```text
producer A:
    generate raw P/N and raw-state update

tag_finalize B:
    reduce four K64 counts
    determine M16×K256 tag
    mask raw P/N into scheduled P/N
    rollback suppressed entries in V/T
```

这条路径用于把 Python 参考、CUDA Tag、scheduled P/N 和 V/T 状态逐项对齐，
并提供后续融合版本的 golden result。它不能作为 S9 最终性能结果。

### 8.2 普通 ST-BIF/pack producer

对于能够让一个 CTA 直接拥有 M16×K256 输出的普通 pack 边界，重构 CTA
ownership，使同一个 CTA 完成：

1. raw spike ballot；
2. `__popc` 得到正负计数；
3. CTA reduction 得到完整 K256 count；
4. 一个 warp-uniform Tag 判定；
5. 只写 scheduled P/N；
6. 直接用 scheduled spike 更新 voltage/tracer。

这条路径不需要 materialize rollback tensor、atomic 或独立 finalize kernel。

### 8.3 fused FC1 N64 producer

现有 fused FC1 CTA 只拥有 M32×N64，四个 CTA 才能覆盖一个
M16×K256 判定 block，无法在普通 CTA barrier 内完成 K256 归约。不能为了
省事把判定尺寸改成 M16×K64。

优先实现 threadblock-draining finalizer：

1. 每个 N64 producer CTA 写 raw P/N、raw-state update 和两个 M16 的
   `uint16` partial counts；
2. `__threadfence()` 后，对对应 M16×K256 completion counter 执行 atomic；
3. 第四个到达的 CTA 成为该 block 的 finalizer；
4. finalizer 汇总四个 K64 计数并写最终 Tag；
5. finalizer 原地清零被抑制的 P/N plane；
6. finalizer只对被抑制 bit 执行 voltage/tracer rollback；
7. 写完成后重置 counter，下一 timestep 依靠同 stream kernel boundary
   保证不会和本 timestep 重叠。

`S9-Balanced` 的 binary block 只有 1 至 63 个非零 spike，少数极性最多
31 个；`S9-Aggressive` 的 binary block 有 1 至 511 个非零 spike，少数
极性最多 255 个。相对 4096 元素 block，激进点的最坏 rollback 仍只有
`6.23%`，但已经不能沿用 balanced 点的成本假设。finalizer 必须按 suppressed
bit 稀疏更新，并为两个 profile 分别测量 rollback 时间；不能使用 4096 元素
dense FP16 rollback kernel。

该方案必须专门验证 memory ordering、counter 重置和 CUDA Graph replay。
如果 atomic/finalizer 成本不能回本，则备选方案是把 scheduler finalize 保留
为一个批量 kernel，而不是牺牲算法语义。

### 8.4 `after_attn_IF` 布局

AA producer 应直接按下游 `[B,N,H×D]` 的线性 K 坐标产生 partial count 和
scheduled pack，避免真实 transpose/copy。逻辑映射必须与 Python 中
`transpose(1,2).reshape(...)` 完全一致。

## 9. W4A2 Consumer

S7.2 每个 W4 bit-plane 的计算为：

$$
Y_b=\operatorname{BMMA}(W_b,P)-\operatorname{BMMA}(W_b,N)
$$

S9 对 scheduled P/N 使用 Tag 选择：

$$
Y_b=\begin{cases}
0,&m=00\\
\operatorname{BMMA}(W_b,P),&m=01\\
-\operatorname{BMMA}(W_b,N),&m=10\\
\operatorname{BMMA}(W_b,P)-\operatorname{BMMA}(W_b,N),&m=11
\end{cases}
$$

最终 W4 two's-complement 合并保持不变：

$$
Y=\sum_{b=0}^{3}c_bY_b,
\qquad c_b\in\{1,2,4,-8\}
$$

### 9.1 第一版只减少 BMMA

S8.1 已证明在 K256 外层做动态 stage skip 会破坏固定展开和
`cp.async`/BMMA overlap。S9 v1 因此保持：

- M32×N64 CTA；
- 2×4 warp 网格；
- K256 双缓冲；
- K768 的 3 stage 和 K3072 的 12 stage 编译期展开；
- weight prefetch、commit/wait 和 CTA sync 顺序；
- W4 fragment 与 FP16 epilogue。

Tag 只在每个 warp 的 BMMA 发射点产生 warp-uniform 分支。同一个 M16
activation tile 的所有 N8 warp 复用同一个 byte tag。

### 9.2 第二版再减少 activation plane 访存

v1 通过 all-`11` overhead 门禁后，再逐项测试：

- `01` 不读取 N plane；
- `10` 不读取 P plane；
- `00` 不读取 P/N plane；
- 保持固定 async-copy group 数和 barrier 结构。

weight plane 只有在同一个 M32 CTA 的两个 M16 Tag 都为 `00` 时才可能跳过；
这不是首要优化，因为推荐配置不会 skip 非空 block，S8.1 也已经证明自然
M32×K256 全零比例很低。

## 10. 理论收益上限

设四种 Tag 的比例为：

$$
f_0+f_++f_-+f_{11}=1
$$

S7.2 每个 W4 plane 固定执行两次 BMMA，S9 平均执行：

$$
B_{S9}=f_++f_-+2f_{11}
$$

BMMA 指令减少比例为：

$$
R_{\mathrm{BMMA}}
=1-\frac{f_++f_-+2f_{11}}{2}
=f_0+\frac{f_++f_-}{2}
$$

现有数据给出两个 profile 的 active-block 计算代理：

| Profile | active skip | active binary | BMMA/节省代理 |
|---|---:|---:|---:|
| `S9-Balanced` | 0% | 约 28.13% | 约 14.06% |
| `S9-Aggressive` | 0% | 61.255% | 30.628% |

其中 balanced 数据来自最终 T1 微调后的 5000 张分布统计；aggressive 数据
来自无调度 checkpoint 的 5000 张 T1--T4 联合 sweep。两者协议不同，不能
用这张表比较模型精度，只用于估计各自 Tag 覆盖率。

仅 binary 带来的 balanced BMMA 减少约为：

$$
\frac{28.127\%}{2}=14.0635\%
$$

aggressive 点的对应值为：

$$
\frac{61.2550955\%}{2}=30.6275478\%
$$

此外还要加上真正空 block 的 `f_0`，该比例必须按 layer、timestep 和
consumer N8 multiplicity 实测。

S7.2 T1 的 W4A2 pool 为：

$$
88.038+75.900+56.762+36.797
=257.497\ \mathrm{us}
$$

占 `454.388 us` device sum 的 `56.67%`。设 W4A2 pool 中能随 BMMA 数量
缩放的比例为 `eta`，调度额外成本为 `T_schedule`：

$$
\Delta T_{\mathrm{step}}
\approx257.497\times\eta\times R_{\mathrm{BMMA}}
-T_{\mathrm{schedule}}
$$

例如只做敏感性分析，若忽略空 block 且 `eta=0.5`，balanced 点为：

$$
257.497\times0.5\times0.140635
=18.107\ \mathrm{us}
$$

相当于 T1 device sum 的约 `3.99%`。aggressive 点为：

$$
257.497\times0.5\times0.306275478
=39.433\ \mathrm{us}
$$

相当于 T1 device sum 的约 `8.68%`。如果 `eta=0.7`，aggressive 的未扣费
上限约为 `55.2 us` 或 `12.15%`。这些数值都没有扣除 count、atomic、mask
和 rollback；`S9-Aggressive` 的正式目标是端到端净加速至少 `5%`，不是把
`8.68%` 直接当作实测结果。

由此可见 S9 是否端到端加速，关键不是 Tag 本身只有 2 bit，而是能否把
scheduler producer 成本压到远低于省下的 BMMA 时间。

在统计完整 `f_0` 和 Nsight BMMA 占比前，不承诺固定的 5% 或 10% 加速。

## 11. 精度合同

### 11.1 两种比较必须分开

S9 需要同时报告：

1. **实现误差**：CUDA S9 相对 Python density-tag reference 的差异；
2. **算法误差**：density-tag reference 相对无调度 control/S7.2 的差异。

实现误差必须为零或满足已有 FP16 kernel 的严格数值容差；算法误差不是
kernel bug，但必须报告 T1 至 T8 的 Top-1/Top-5 和 prediction agreement。

`S9-Balanced` 已有的同预算 8-GPU 微调和 ImageNet 50K 结果是：

- `tau_skip=0`；
- `tau_binary=64/4096`；
- 约 `28.127%` block 为 binary；
- control T1 为 `71.248%`，scheduled T1 为 `71.194%`；
- T1 Top-1 相对 control 下降 `0.054` 个百分点；
- T2--T4 分别下降 `0.432/0.444/0.466` 个百分点。

本计划选择的 `S9-Aggressive` 证据来自 5000 张联合 sweep：

| Profile | T1 | T2 | T3 | T4 | 相对 control |
|---|---:|---:|---:|---:|---|
| control | 70.28 | 74.38 | 76.52 | 77.54 | 基准 |
| `S9-Aggressive` | 70.44 | 74.02 | 75.96 | 77.18 | `+0.16/-0.36/-0.56/-0.36 pp` |

该点的 active binary 为 `61.255%`，deferred spike 为 `2.138%`，最差
T1--T4 Top-1 下降 `0.56 pp`。它位于现有 sweep 的 Pareto 前沿，也是
“T1--T4 每点下降不超过 1 pp”预算下节省代理最高的点。

但 aggressive 结果尚未完成同预算微调后的 ImageNet 50K 复核，也没有 T5--T8
数据，所以它是 S9 的主要性能候选，不是已经通过的最终默认点。S9 必须用
相同 checkpoint、数据集、预处理和 timestep 协议重新训练/复现；若 50K
精度门禁失败，则回退到 `S9-Balanced`，不能临时放宽精度预算。

现有数据来源：

```text
/home/kang_you/AsyncT/docs/density_tag_t1_biasallocator_finetune_zh.md
/home/kang_you/AsyncT/docs/linear_input_density_tag_joint_sweep_16x256_t4_zh.md
/home/kang_you/AsyncT/outputs/polarity_scheduling/all_linear_density_tag_joint_sweep_16x256_t4/sweep_summary.json
```

### 11.2 训练和部署语义

训练 forward 使用硬 scheduled spike，backward 使用 identity STE：

```python
scheduled = spike + (hard_scheduled - spike).detach()
```

当前训练只更新 `biasAllocator` 是实验配置，不是 Tag 算法限制。部署不需要
STE，但必须加载与这套调度语义匹配的 checkpoint，并记录 checkpoint SHA256。

新旧 checkpoint 可以复用同一 S9 kernel，但只有配置和训练语义匹配的
checkpoint 才能复用同一精度结论。

## 12. Runtime 与 CUDA Graph

增加：

```text
BGEMM_SNN_OPT_VARIANT=S9
BGEMM_S9_TAG_POLICY=density_16x256_v1
BGEMM_S9_PROFILE=balanced|aggressive
BGEMM_S9_TAU_SKIP_COUNT=0
BGEMM_S9_TAU_BINARY_COUNT=64|512
BGEMM_S9_CONSUMER=off|bmma|bmma_mem
BGEMM_S9_PRODUCER=reference|fused
```

性能实验默认显式指定 `aggressive`，精度回归默认同时运行两个 profile。
`BGEMM_S9_PROFILE` 和 count 不一致时 runtime 必须报错，不能让环境变量覆盖
policy artifact 后静默运行。

固定 workspace 至少包含：

```text
tag_m16_k256
partial_pos_count
partial_neg_count
completion_counter
```

CUDA Graph capture 后要求：

- tensor 地址、shape 和 dtype 固定；
- 每个 timestep 完整覆写 Tag 和 partial count；
- 无 D2H 决策、无动态分配；
- counter 在同一 producer invocation 内安全复位；
- Device-Tail launch 和逐 timestep early-exit check 保持 S7.2/S7.2-derived
  现有合同；
- request reset 覆盖所有 S9 state 和 counter。

policy artifact 至少记录：

```text
checkpoint_sha256
tag_policy_version
profile_name
block_height/block_width
tau_skip_count/tau_binary_count
edge_denominator
target_module_list
GPU/driver/CUDA/extension_sha
```

## 13. 代码改动位置

| 文件 | 主要改动 |
|---|---|
| `torch_extension/native_bgemm.py` | `PackedA2` 增加 final Tag 与 policy 检查 |
| `torch_extension/native_w4_bgemm.py` | S9 workspace、阈值和 wrapper |
| `torch_extension/w5a1_bgemm_kernel.cu` | count producer、finalizer、mode-aware BMMA |
| `torch_extension/w5a1_bgemm.cpp` | S9 C++/PyBind 接口 |
| `torch_extension/dyht_stbif_pack_kernel.cu` | DyHT/ST-BIF density scheduling 与 rollback |
| `torch_extension/imma_aa_kernel.cu` | AA 线性布局 Tag 和 scheduled pack |
| `deploy_runtime.py` | S9 variant、固定 workspace、graph/reset |
| `scripts/eval_snn_timesteps.py` | T1--T8 reference/CUDA 精度对齐 |
| `scripts/profile_snn_s9_tags.py` | Tag、count、rollback 和 mode histogram |
| `scripts/benchmark_snn_s9.py` | S7.2/S9 同进程交替 benchmark |

实现时应复用现有 P/N ballot、`positive_fine_flags`、
`negative_fine_flags` 和 S8.1 K64 producer 的局部 reduction，但最终 ABI 和
判定不能复用旧 flag 语义。

## 14. 分阶段实施计划

### P0：冻结参考合同

1. 固定 checkpoint、ImageNet 预处理和 T1--T8 协议；
2. 运行 `tag_and_schedule_spikes` 保存小规模 golden tensor；
3. 保存 raw spike、Tag、scheduled spike、rollback、V 和 T；
4. 检查 48 个 target，排除 `q_IF/k_IF/v_IF`；
5. 同时冻结 `S9-Balanced=(0,64)` 和 `S9-Aggressive=(0,512)`；
6. 对 aggressive 点按 balanced 的最终 8-GPU 预算微调 `biasAllocator`，
   生成独立 checkpoint，禁止用 5000 张 sweep 直接代替正式精度结果。

交付物是 reference JSON/NPZ 和模块清单，不涉及性能结论。

### P1：CUDA Tag 与 rollback reference

实现两阶段 CUDA reference，并逐项对齐：

- 完整 M16×K256 正负计数；
- 两个严格小于边界；
- tie 选择 positive；
- padding 分母固定 4096；
- scheduled P/N；
- voltage/tracer rollback；
- after-attention layout。

P1 不通过时禁止开始 BMMA 优化。

### P2：预计算 Tag 的 W4A2 consumer

先使用 P1 生成的 Tag 和 scheduled P/N，只实现 consumer：

1. synthetic `00/01/10/11` microbenchmark；
2. all-`11` 与 S7.2 overhead；
3. 分别按 balanced/aggressive 真实 mode histogram 测 BMMA reduction；
4. QKV、projection、FC1、FC2 单算子；
5. Nsight 验证实际 BMMA 指令数。

这一步把 consumer 收益和 scheduler 成本解耦。

### P3：普通 producer 融合

为能直接拥有 M16×K256 的 ST-BIF/pack producer 实现单 CTA 融合，删除 P1
独立 finalize kernel。验证 producer 前后 scheduled P/N 和 V/T 完全一致。

### P4：fused Linear producer

为 fused FC1 N64 producer 实现 threadblock-draining finalizer：

- partial count；
- completion counter；
- release/acquire 可见性；
- 稀疏 suppressed-bit rollback；
- counter replay/reset audit。

同时保留 P1 reference 环境开关，用于快速定位融合错误。

### P5：memory-aware consumer

按单项消融顺序测试：

1. binary 模式省一个 activation plane load；
2. zero 模式省两个 activation plane load；
3. Tag load 与下一 K256 prefetch 重叠；
4. 仅对已证明回本的 layer/shape 启用动态 consumer。

不能重新引入 S8.1 的外层 K256 动态 mainloop。

### P6：端到端与 50K 验证

1. T1 kernel breakdown；
2. T1--T8 fixed-horizon Device-Tail latency；
3. 每 timestep early-exit latency/accuracy；
4. ImageNet 1K 快速门禁；
5. ImageNet 50K Top-1/Top-5；
6. `S9-Balanced` 与 `S9-Aggressive` 的 T1--T8 Tag/rollback 分布；
7. S7.2 control、Python scheduler 和 CUDA S9 三方同表比较。

## 15. 验证矩阵

### 15.1 单算子正确性

至少覆盖：

- `N_nz=0,1,63,64,511,512,4096`；
- `tau_skip` 和 `tau_binary` 等号边界；
- 正负相等、正多数、负多数；
- binary block 中同时存在正负 spike；
- 最后一个 token、最后一个 channel 和 padded edge；
- batch 大于 1，确保不跨样本分块；
- `[B,H,N,D]` after-attention layout；
- K768、K3072；
- 新旧 checkpoint；
- graph replay 多次后的 counter/state identity。

必须验证：

$$
\operatorname{Tag}_{\mathrm{CUDA}}
=\operatorname{Tag}_{\mathrm{Python}}
$$

$$
S_{\mathrm{scheduled,CUDA}}
=S_{\mathrm{scheduled,Python}}
$$

$$
(V_t,T_t)_{\mathrm{CUDA}}
=(V_t,T_t)_{\mathrm{Python}}
$$

### 15.2 性能 breakdown

每个调度位置至少拆成：

| 阶段 | 必测时间/计数 |
|---|---|
| raw ST-BIF | candidate 生成时间 |
| ballot + popcount | P/N pack 和局部计数 |
| K256 reduction/tag | partial reduction、atomic、finalizer |
| mask + rollback | 清 plane 和状态回滚 |
| consumer load | Tag、P/N、W4 访存 |
| BMMA | 指令数和 Tensor Core 时间 |
| epilogue | scale/bias/output |

必须同时给出 QKV、projection、FC1、FC2 的 12 层总计，不能只报告端到端
差值；balanced 和 aggressive 必须使用同一 profiling 进程交替测量。

## 16. 接受标准与停止条件

| 项目 | 门禁 |
|---|---|
| Tag | 与 Python reference 逐 block 完全一致 |
| scheduled P/N | 逐 bit 完全一致 |
| recurrent state | 每 timestep 的 V/T 与 reference 严格对齐或满足已定义 FP16 容差 |
| dtype | S9 新增热路径无 FP32 operator/tensor |
| all-`11` consumer | 相对 S7.2 对应 Linear 回退不超过 2% |
| BMMA count | 与 Tag histogram 理论值误差不超过 2% |
| register/local | 不降低既定 CTA residency，local spill 为 0 |
| graph | 重复 replay 无 counter、Tag 或 state 污染 |
| producer 成本 | 小于实测 BMMA 节省的 50%，否则停止融合并重新设计 |
| `S9-Balanced` 精度 | 50K T1 drop 不超过 0.1 pp，并完整报告 T1--T8 |
| `S9-Aggressive` 精度 | 50K T1--T8 任一步 drop 不超过 1.0 pp |
| `S9-Aggressive` 性能 | 同协议 T1 相对 S7.2 净加速至少 5% |
| 端到端 | 精度和性能门禁同时通过后才命名为最终 S9 |

算法精度门禁不写成“必须与 S7.2 bit-exact”。balanced 使用 `0.1 pp` T1
预算作为精度锚点；aggressive 预先固定 `1.0 pp` 的 T1--T8 单点预算，以换取
约两倍的 BMMA 节省代理。不能看完 50K 结果后再修改预算。

如果 P2 证明 BMMA 理论节省不足以覆盖 scheduler producer 成本，应停止在
P2 并报告负结果，而不是用不同矩阵尺寸、不同 latency 协议或隐藏 fallback
制造加速。

## 17. 消融实验

至少报告：

| 版本 | Profile | rollback | dynamic BMMA | plane-load skip |
|---|---|---:|---:|---:|
| S7.2 control | off | 否 | 否 | 否 |
| S9-P1 reference | balanced/aggressive | 是 | 否 | 否 |
| S9-C1 | balanced/aggressive | 是 | 是 | 否 |
| S9-C2 | balanced/aggressive | 是 | 是 | 是 |
| S9 fused | balanced | fused | 是 | 最优配置 |
| S9 fused | aggressive | fused | 是 | 最优配置 |

还要分别强制：

```text
all 11
00 only optimization
01/10 only optimization
real 00/01/10/11 histogram
```

从而区分收益来自空 block、binary bit reduction，还是 producer/consumer
控制流变化。

## 18. 最终交付物

```text
docs/SNN_S9_INNER_TIMESTEP_DYNAMIC_BIT_QUANTIZATION_REPORT_ZH.md
results/s9_tag_policy_<profile>_<checkpoint_sha>_<gpu>.json
results/profiles/snn_s9_tag_producer_breakdown_<profile>_<gpu>.json
results/profiles/snn_s9_t1_breakdown_<profile>_<gpu>.json
results/snn_s7_2_python_tag_s9_imagenet1k_<profile>_<gpu>.json
results/snn_s7_2_python_tag_s9_imagenet50k_<profile>_<gpu>.json
```

最终论文表述应为：S9 根据每个 timestep 的 M16×K256 总非零密度选择
zero、positive-binary、negative-binary 或 ternary 执行，并通过 membrane
rollback 延迟被抑制 spike；CUDA 实现与该调度算法一致，而不是与无调度
S7.2 逐 timestep bit-exact。

## 19. W4A1 consumer 实现状态

单极性专用 kernel 和动态 Tag 原型的实现、正确性及单算子 benchmark 已记录
在 `docs/SNN_S9_W4A1_CONSUMER_OPTIMIZATION_ZH.md`。经过 coarse branch 和
packed 2-bit Tag 优化，全 `01/10` 动态路径已取得 `1.026x--1.130x` 加速。
S9-Aggressive 混合分布下，shape-static adaptive routing 的普通 Linear
consumer 合计为 `1.0053x`；该数字尚不包含 producer/rollback，不能直接
表述成端到端 S9 收益。下一阶段仍需用真实 checkpoint Tag histogram 和完整
CUDA Graph 验证 producer/consumer 联合调度。
