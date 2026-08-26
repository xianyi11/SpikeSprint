# SpikeSprint S11.1 多分辨率专用优化报告

## 1. 结论

本轮把部署端从单一的 `M=197` 扩展为三个经过审计的固定 shape：

| 输入 | patch grid | token 数 M | 运行路径 |
|---|---:|---:|---|
| 224x224 | 14x14 | 197 | 原 S11.1 路径，保持不变 |
| 640x640 | 40x40 | 1,601 | 新增 M1601 专用路径 |
| 720x1080 | 45x68 | 3,061 | 新增 M3061 专用路径；右侧补 8 像素 |

token 数统一由下式决定：

$$
M=\left\lceil\frac{H}{16}\right\rceil
  \left\lceil\frac{W}{16}\right\rceil+1.
$$

M1601/M3061 不仅恢复了 QKV、FC1、projection、FC2 的 linear/neuron fusion，也已经使用
独立编译的 signed-INT4 compact AA。相对“linear fusion 已恢复、但 AA 仍走通用整数路径”的
上一版 S11.1，640x640 与 720x1080 的 T1 p50 分别再降低 **72.94%** 和 **80.28%**。

最终 640x640 的 T1 为 **1.982752 ms**，720x1080 的 T1 为 **4.785264 ms**；对应 P3
W4A4 QANN 分别为 4.067840 ms 和 9.814352 ms。因此两个高分辨率下 SNN T1 均约为 P3
延迟的一半，而不再出现 T1 随分辨率增大后反而慢于 P3 的现象。整个 attention 仍为整数
Tensor Core 路径，不存在 float attention fallback。

## 2. 如何保证不影响 M197

本轮没有用一个含 runtime 分支的“大一统 kernel”替换 M197。分派关系是：

```text
tokens == 197  -> 原 M197 template / 原 CUDA Graph / 原 compact AA
tokens == 1601 -> M1601 graph + M32N64 linear + M16 compact INT4 AA
tokens == 3061 -> M3061 graph + M32N64 linear + M16 compact INT4 AA
其他 tokens    -> 明确报错，不静默退回 PyTorch
```

CUDA 修改只放宽了原来外层的 `M == 197` 白名单；M197 仍进入相同 template、相同 flag 和
相同 cubin。Python 的高分辨率 override 也只在 `tokens != 197` 时执行。因此 M197 的 kernel
序列、地址布局、寄存器/shared-memory 配置和 CUDA Graph 均未改变。

最终源码在其他高分辨率作业结束后单独复测 M197。与扩展前的同协议结果相比，P3 和
SNN T1--T4 的变化均小于 0.5%，满足“不影响 M197”的 1% 目标。高分辨率 FP16 舍入兼容
分支由编译期条件裁剪，M197 cubin 不执行该分支。

| M197 项目 | 扩展前 p50 (ms) | 最终隔离复测 p50 (ms) | 变化 |
|---|---:|---:|---:|
| P3 QANN | 0.858160 | 0.860992 | +0.33% |
| S11.1 T1 | 0.628272 | 0.631296 | +0.48% |
| S11.1 T2 | 1.353728 | 1.353680 | -0.00% |
| S11.1 T3 | 2.065456 | 2.068448 | +0.14% |
| S11.1 T4 | 2.779136 | 2.782736 | +0.13% |

## 3. S11.1 优化如何推广到大 M

S11.1 最终 production 只接受 P0-P2；P3-P5 和 `ldmatrix` 在原报告中已被拒绝，本轮没有把
负优化重新打开。

| 优化 | 原理 | 对 M 的依赖 | 高分辨率状态 |
|---|---|---|---|
| P0 FC2 plane-0 seed | 用系数为 1 的 W4 plane 直接初始化 accumulator | 只依赖 K3072/N768 | 已启用 |
| P1 FC1 init 64-bit store | 合并连续 PackedA2 word 写回 | 只依赖 packed word layout | 已启用 |
| P2 FC1 steady late-prefetch | 第一块 K256 后预取 voltage，覆盖 mainloop | 只依赖 K768/N3072 | 已启用 |

相关 kernel 仍使用 M32xN64 CTA。M 只改变 `grid.y=ceil(M/32)` 和最后一个 CTA 的边界判断，
不会改变 P0-P2 的 accumulator、PackedA2 或 voltage 布局。固定 K768/K3072 路径也因此可以
直接复用，避免大分辨率退回 runtime-K loop。

### 3.1 实现中发现并修复的 padding race

第一次泛化后，重复运行同一输入会得到不同 SNN logit。定位发现 S11 register-owner endpoint
的 init 路径把 `launched_rows=224`、`padded_rows=256` 写成编译期常量。在大 M 下，它会清零
第 224--255 行，而这些行已经是有效 token，因而与其他 CTA 的正常写回发生跨 CTA data race。

修复后，高分辨率 cubin 使用：

$$
\text{launched\_rows}=\text{gridDim.y}\times32,
$$

$$
\text{padded\_rows}=\left\lceil\frac{M}{128}\right\rceil\times128.
$$

这个修复由独立的 `BGEMM_S11_1_DYNAMIC_M_PADDING` 编译期 flag 控制，仅 M1601/M3061 启用；
M197 继续编译原常量路径，不增加 runtime 分支。

## 4. 融合与数据流

```text
patch/position pack
        |
        v
QKV W4A2 + Q/K/V ST-BIF + PackedA2
        |
        v
signed-INT4 QK/AV + compact attention state + after-attention pack
        |
        v
projection W4A2 + residual + norm2 ST-BIF + pack
        |
        v
FC1 W4A2 + ST-BIF + pack  [P1 init / P2 steady]
        |
        v
FC2 W4A2 + residual + next norm1 ST-BIF + pack [P0]
```

每个分辨率分别捕获静态 CUDA Graph，并拥有独立的 state/workspace slot；不同 shape 不共享
指针或 stride。这样既避免 replay 中的动态 shape 分支，也不会让 M1601/M3061 的 workspace
覆盖 M197 graph。

### 4.1 Compact AA 如何泛化

每个 AA CTA 负责一个 M16 query tile，8 个 warp 分别负责 8 个 N8 输出 tile。QK 使用
`mma.sync.m16n8k64.s4.s4.s32`；AV 沿 token 维按 K64 推进：M1601 为 26 个 stage，M3061
为 48 个 stage。QKV+ST-BIF producer 直接写出 consumer 所需布局：

```text
Q: [BH, Npad, 32]                       row-major signed-INT4
K: [BH, Npad/8, 2, 32 lanes, uint32]   fragment-major signed-INT4
V: [BH, N8, K64, half, 32 lanes, uint32]
```

因此 timed path 不再执行独立的量化、transpose 或 fragment rebuild。attention tracer 从
INT8 压缩为 2 bit：

$$
S_{attn}=BH\times\frac{N_{pad}}{16}\times
\frac{N_{pad}}{8}\times32\ \text{bytes},
$$

是原 INT8 $BH\times N_{pad}^2$ 状态的四分之一；O($N^2$) 的 INT32 score/debug tensor
完全不分配。cutoff 表在 M1601/M3061 下分别约 19 KiB/36 KiB，若复制进每个 CTA 的 shared
memory 会压低驻留率，因此改为只读 global/L2；它被所有 row CTA 复用，实际不会反复访问
DRAM。

AV 累加器不能一律使用 INT16。保守界为：

$$
|AV|_{max}\leq A_{max}\times N\times |V|_{max}.
$$

取 $A_{max}=2$、$|V|_{max}=8$ 时，M1601 的界为 25,616，可安全使用 INT16；M3061 的界为
48,976，超过 32,767，因此自动使用 INT32。模式 15/16/18 也增加了显式 shape/dtype 检查，
不会把 M3061 误发射到只适用于 INT16 或 M197 的 cubin。

最后，高分辨率 fused tail 保留旧通用路径的 FP16 舍入边界：`AV*scale`、bias add、
reciprocal、voltage update 分别按 half 运算。最初把它们合并为 FP32 寄存器表达式虽然更简洁，
但会改变少量临界神经元的发放；该实现已被撤回。

## 5. 延迟结果

正式协议均为 RTX 4090、batch=1、10 个预加载请求、10 次 warmup、每请求 3 次重复，报告
30 次样本的 p50；输入 staging 不计时，P3 和 SNN 包含相同任务 head。

### 5.1 640x640

| 方法 | T1/P3 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| P3 W4A4 QANN | 4.067840 | - | - | - |
| S11.1 linear fusion + generic AA | 7.328272 | 20.004240 | 32.633936 | 45.244480 |
| S11.1 + compact INT4 AA | **1.982752** | **5.106544** | **8.181264** | **11.245984** |
| 相对上一版降低 | **72.94%** | **74.47%** | **74.93%** | **75.14%** |

### 5.2 720x1080

| 方法 | T1/P3 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| P3 W4A4 QANN | 9.814352 | - | - | - |
| S11.1 linear fusion + generic AA | 24.260689 | 62.673920 | 100.980671 | 139.286469 |
| S11.1 + compact INT4 AA | **4.785264** | **13.334016** | **21.787680** | **30.226607** |
| 相对上一版降低 | **80.28%** | **78.72%** | **78.42%** | **78.30%** |

T1 分别比同分辨率 P3 低 51.26% 和 51.24%。T2 开始慢于单次 P3 是合理的：SNN 的弹性
响应优势集中在第一个 timestep，后续每一步仍需推进 12 层 recurrent AA。这里没有按 block
或 timestep 做选择性调度，所有 linear、所有 block、所有 timestep 使用同一规则。

## 6. 正确性协议

提供两个仅用于验证的 profile：

```text
BGEMM_S111_RESOLUTION_PROFILE=specialized  # 默认，启用大 M fusion
BGEMM_S111_RESOLUTION_PROFILE=aa_control   # 保留 linear fusion，只关闭 compact AA
BGEMM_S111_RESOLUTION_PROFILE=generic      # 保守通用路径
BGEMM_S111_ACCEPTED_FEATURE_PROFILE=control # 保留 fusion，只关闭 P0-P2
```

`aa_control` 是本轮新增的干净消融：QKV、FC1、projection、FC2 及 P0-P2 均与 candidate
相同，只把 AA 切回旧通用整数实现。它避免把其他融合已有的 FP16 舍入差异归因给 compact AA。

修复 padding race 后的真实图对照结果为：

| 检查 | 范围 | 结果 |
|---|---|---|
| 随机算子审计 | M1601/M3061，各 T1--T4 | AV、tracer、voltage、P/N 全部 bit-exact |
| 640x640 实际 CUDA Graph | 2 个 Nexar window，共 10 行 | 10/10 完全一致，最大误差 0 |
| 720x1080 实际 CUDA Graph | 2 个 Nexar window，共 10 行 | 10/10 完全一致，最大误差 0 |
| 选择性 IMMA 测试 | compact 与 M197 回归 | 12 passed |
| SpikeSprint core | profile/geometry/manifest | 11 passed |

高分辨率模型仍有一个独立的数据语义限制：bias checkpoint 的 attention allocator 是 M197
位置表，无法直接解释为 M1601/M3061。candidate 与 control 都显式使用零表，以严格复现此前
通用高分辨率路径；代码不会静默 broadcast 或插值。若未来训练高分辨率 allocator，应单独
定义 2D grid remap 并重新做 accuracy 审计。

## 7. 代码与产物

| 内容 | 路径 |
|---|---|
| 多分辨率 graph 分派 | `spikesprint/models/binary_adapter.py` |
| SNN W4A2 template 分派 | `../../bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu` |
| Compact INT4 AA | `../../bgemm_bench/torch_extension/imma_aa_kernel.cu` |
| Compact AA Python contract | `../../bgemm_bench/torch_extension/imma_aa.py` |
| P3 M1601 INT4 attention | `../../bgemm_bench/torch_extension/qann_w4a4_kernel.cu` |
| 640x640 三任务配置 | `applications/*/configs/qann_qat_640x640.yaml` |
| 640x640 最终延迟 | `results/640x640/nexar/p3_s11_1_compact_aa_fp16_exact_formal.json` |
| 640x640 通用 control | `results/640x640/nexar/p3_s11_1_generic_control_formal.json` |
| 720x1080 最终延迟 | `results/720x1080/nexar/p3_s11_1_compact_aa_fp16_exact_formal.json` |
| M197 隔离 regression | `results/formal/nexar_p3_s11_1_compact_aa_m197_isolated_repeat.json` |
| Compact AA 正确性审计 | `results/s11_1_compact_aa_correctness_audit.json` |

## 8. 当前性能上限

高分辨率最主要的 AA 回退已经消除。当前 T1 仍包含 patch/position、12 个 W4A2 block、最终
reduction/head，以及 compact AA 的 O($N^2$) 必需计算；继续优化不能再靠删除语义等价工作。
下一步较合理的是单独 profile steady AA 的 global cutoff load、K/V register pipeline 与 AV
stage 数，而不是扩大 M32 CTA：M3061 使用 INT32 AV shared accumulator 后，M32 很容易因 shared
memory 和 16-warp CTA 退化为低驻留率。任何后续实验仍应保留 `aa_control` 和 M197 隔离回归。
