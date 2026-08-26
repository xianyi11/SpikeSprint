# S9：Inner-time-step 动态 2-bit block 调度优化记录

## 1. 最终结论

本轮严格按照 `AsyncT/docs/tag_determination_algorithm_zh.md` 实现了逐样本、逐层、逐
time-step、逐 `M16 x K256` block 的四状态动态调度。它不是整层固定为全 `+1`
或全 `-1`，也不是静态 W4A1 kernel。

最终保留的激进调度点为：

$$
\tau_{\mathrm{skip}}=0
$$

$$
\tau_{\mathrm{binary}}=\frac{512}{4096}=0.125
$$

当前按实验要求在以下动态作用域启用：

```text
Transformer block: 0
FC2 timestep: T1, T2, T3, T4, T5, T6, T7, T8
```

这里的“只在一个层启用”只是选择 layer 调度域；域内每个样本、每个 timestep、每个
`M16 x K256` block 仍独立产生 `00/01/10/11`，不是把该层静态替换成 W4A1。

在 RTX 4090、S7.2 公平基线、200 张 ImageNet 图像、两轮各 240 次交替计时下：

| Horizon | 两轮平均 S9 节省时间 |
|---:|---:|
| T1 | -1.082 us |
| T2 | +0.260 us |
| T3 | +1.364 us |
| T4 | +2.697 us |
| T5 | +4.462 us |
| T6 | +6.750 us |
| T7 | +8.094 us |
| T8 | +10.676 us |

因此当前结论是：**strict rollback 的全 timestep 调度在 T1 负优化约 `1.08 us`，
T2 累计基本持平，T3--T8 累计为正；T8 端到端加速为 `1.00238x`，约 `0.237%`。**
200 张 accuracy 在 T1 与 S7.2 完全一致，T2 起出现近似误差，T8 Top-1 从 `79.0%`
变为 `80.0%`；该子集分辨率只有 `0.5 pp`，正式精度结论需要 50K 验证。

优化过程中还出现过以下无效正值，均未作为最终结果：

- 仅给 S9 使用 FC1 CTA launch-order swizzle 时，T8 看似快 21.267 us；让 S7.2
  使用同一优化后，S9 实际慢 37.644 us，因此该收益来自通用 FC1 优化，不是调度；
- `tau_skip=64/4096` 的短测 T8 快 0.882 us，但 100 张图 T8 accuracy 从 85%
  降至 70%，不是“少量精度损失”，因此拒绝；
- `tau_skip=16/4096` 或 `32/4096` 的 100 张图精度仅下降约 1.0 pp，但 T8
  仍慢 15.854--18.072 us。

此前 T5--T8 scope 的 1000-image 结果和筛选过程保留在第 3、8、9、14 节作为历史
ablation；当前默认与最终 benchmark 以第 15 节的 T1--T8 全调度为准。

最终结果文件：

```text
bgemm_bench/results/profiles/s9_all_timesteps_rollback_200img_20260810.json
bgemm_bench/results/profiles/s9_all_timesteps_rollback_200img_r2_20260810.json
```

## 2. 动态 tag 算法

对 FC1 神经元输出的每个 `16 x 256` block，统计：

$$
N_{\mathrm{nz}}=N_{\mathrm{pos}}+N_{\mathrm{neg}}
$$

严格使用 `<` 比较：

$$
\mathrm{tag}=
\begin{cases}
00, & N_{\mathrm{nz}}=0 \\
01, & 0<N_{\mathrm{nz}}<512,\ N_{\mathrm{pos}}\ge N_{\mathrm{neg}} \\
10, & 0<N_{\mathrm{nz}}<512,\ N_{\mathrm{neg}}>N_{\mathrm{pos}} \\
11, & N_{\mathrm{nz}}\ge512
\end{cases}
$$

对应 FC2 计算为：

| tag | 激活 plane | BMMA |
|---|---|---|
| `00` | 不读 P/N | 跳过 |
| `01` | 只读 P | W4A1 positive |
| `10` | 只读 N | W4A1 negative |
| `11` | 读取 P/N | 精确 W4A2 |

W4 权重始终保留四个二补码 plane：

$$
W=W_0+2W_1+4W_2-8W_3
$$

所以 W4A1 的含义是“一个 activation polarity plane”，不是 binary weight，也
不是把 QANN/SNN 退化成别的模型。

## 3. 历史 ablation：为什么此前只调度 block0 的 T5--T8

第一层筛选确定只考虑 FC1 producer 到 FC2 consumer：QKV、projection 等位置
包含更多 `11`，动态控制成本超过 BMMA 节省。

第二层筛选发现，对 12 个 FC2 全开时，虽然几乎所有 block 都进入 `00/01/10`，
producer 原子统计和严格 rollback 的固定成本仍使 T8 慢 `43.916 us`。block0 在
后期 timestep 的密度最低：T5/T6 同时存在正、负 binary block，T7/T8 则有大量
空 block。只在 block0 的 T5--T8 启用后：

- T5/T6 提供真实 `01/10` 近似，确保不是静态全零 shortcut；
- T7/T8 的 `00` 可跳过 activation 和 BMMA；当前实现仍保留 W4 plane load；
- 其余 11 层及 T1--T4 完整复用 S7.2，不支付 tag/rollback 固定成本。

该选择是由 density probe 得到的 scheduling domain，不是把负收益算子替换成其它
非调度优化。域内 tag 仍由当前样本和当前 timestep 的实际 spike 重新计算。

## 4. 数据格式与 producer

### 4.1 逻辑格式

每个 `M16 x K256` block 的调度信息仍是 2 bit：

```text
bit 0: positive plane enabled
bit 1: negative plane enabled
```

物理 workspace 使用一个 `uint8` 保存每个 tag，而不是对同一 `int32` 做四个 CTA
的 CAS。低两位是论文定义的 2-bit tag。bit 2 只表示“被抑制 plane 是否真的非空”，
用于避免纯单极 block 的无效状态读取；它不改变调度选择。

布局为：

$$
\mathrm{tag\_storage.shape}=
\left[\frac{M_{\mathrm{pad}}}{16},\frac{K}{256}\right]
$$

ViT-B FC2 输入为 `M=197, K=3072`，因此每层 workspace 为：

$$
16\times12=192\ \mathrm{bytes}
$$

### 4.2 融合生成

tag 不由独立 scheduler kernel 扫描 P/N。FC1 的 fused
`W4A2 + ST-BIF + pack` producer 在 ballot word 仍位于寄存器时执行 `popc`。

当前 FC1 CTA 为 `M32 x N64`。一个 `M16 x K256` block 收到四个 N64 CTA 的
贡献。每个贡献打包为一个 `uint32`：

```text
positive_count[12:0]
negative_count[25:13]
arrival_count[28:26]
```

第四个到达的 CTA 计算 tag、写一个 byte，并清零计数器。该路径不需要 prefix
scan、CSR builder、slot compaction、weight gather 或 transpose，因此确实比 S8
稀疏格式轻量。

## 5. consumer 与严格回滚

FC2 使用 `M32 x N64`、K256 双缓冲和
`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`。

对 `01/10`，BMMA 和 activation-plane load 减半；但是以下成本不变：

- 四个 W4 weight plane 的全量读取；
- FP16 scale/bias/output epilogue；
- K256 pipeline commit/wait 和 CTA 同步；
- output store。

被抑制 spike 必须满足：

$$
S_{\mathrm{rollback}}=S_{\mathrm{raw}}-S_{\mathrm{scheduled}}
$$

$$
V\leftarrow V+S_{\mathrm{rollback}}
$$

$$
T_{\mathrm{state}}\leftarrow T_{\mathrm{state}}-S_{\mathrm{rollback}}
$$

最终实现把 12 个 K256 block 分配给 FC2 的 12 个 N64 CTA。每个 CTA 只处理一个
K256 block 的 rollback，不增加 kernel launch。bit 2 为 0 时连 suppressed plane
都不读取；bit 2 为 1 时只遍历非零 packed word 的 set bits。

## 6. 公平性审计

### 6.1 被否决的 CTA swizzle 正收益

S9 producer 的四个 N64 CTA 会竞争同一个计数器。把 K256 group 交错发射后，
初测结果为：

| Horizon | 表面节省 |
|---:|---:|
| T4 | +3.956 us |
| T8 | +21.267 us |

但该 swizzle 同时让 FC1 主 kernel 本身更快，和动态 tag 无关。把相同 launch order
应用到 S7.2 后，公平结果变为：

| Horizon | S9 相对公平 S7.2 |
|---:|---:|
| T1 | -3.680 us |
| T4 | -20.395 us |
| T8 | -37.644 us |

最终代码将 swizzle 作为双方共享实现，不把它计入 S9 contribution。

### 6.2 latency contract

最终结果使用同一进程、同一 GPU、交替顺序的 Device-Tail CUDA Graph：

- 输入为 resident FP16；
- ingress D2D 包含在 timing 内；
- 外部预处理和 H2D 不包含；
- 每个 horizon 100 warmup、500 rounds；
- S7.2 与 S9 使用相同 checkpoint、图协议和通用 CTA swizzle。

## 7. 优化轨迹

下表中的“节省”为 `S7.2 - S9`；负数表示 S9 更慢。短测只用于筛选候选，最终
判断以 1000 张图和长 rounds 为准。

| 候选 | T1 | T8 | 结论 |
|---|---:|---:|---|
| 独立全局 scheduler | 大幅负收益 | 大幅负收益 | 多一次全量 P/N 扫描和 launch |
| FC2 scoped standalone scheduler | -83.960 us | -- | 拒绝 |
| fused producer 初版 | -15.280 us | -- | tag builder 仍过重 |
| shared aggregate | -8.719 us | -162.451 us | consumer/rollback 过重 |
| direct tag + tag11 fallback | -4.727 us | -139.476 us | 拒绝 |
| M16 x N128 producer | -48.578 us | -258.405 us | CTA/occupancy 负优化 |
| paired u64 atomic | -6.105 us | -175.876 us | 原子路径更慢 |
| M16 x N64 consumer | -15.864 us | -206.566 us | CTA 数增加，不抵消控制成本 |
| uint8 direct tag | -7.276 us | -91.073 us | 显著改善但仍为负 |
| CTA swizzle，仅 S9 | -2.820 us | +21.267 us | 公平性审计后作废 |
| CTA swizzle，双方共享 | -3.680 us | -37.644 us | 公平结果 |
| batch rollback，每 timestep 一次 | -8.277 us | -110.079 us | 独立状态扫描串行化 |
| rollback 延迟到下一 FC1 | -0.956 us | -137.641 us | 旧 P/N/tag 读取拖慢 FC1 |
| producer 最后 CTA rollback | -31.857 us | -330.666 us | producer tail 串行化 |
| rollback-needed bit | -1.868 us | -19.519 us | 有效优化，最终保留 |
| mode-7 强制 3 CTA/SM | -5.949 us | -53.130 us | 80 reg 但 32-byte spill，拒绝 |
| shared byte tags | -4.772 us | -28.738 us | barrier/共享访问负优化 |
| `tau_skip=16/4096` | -4.382 us | -18.072 us | 约 -1 pp，但仍慢 |
| `tau_skip=32/4096` | -3.461 us | -15.854 us | 约 -1 pp，但仍慢 |
| `tau_skip=48/4096` | -3.646 us | -12.143 us | 约 -7 pp，仍慢 |
| `tau_skip=64/4096` | -3.711 us | +0.882 us | 约 -15 pp，精度不可接受 |
| T1 不 skip、T2+ 使用 64 | -3.601 us | -10.841 us | 约 -4 pp，仍慢 |
| 4-bit nibble tag stream | -0.671 us | -59.702 us | 无 spill，但 64-bit 解码更慢 |
| packed 2-bit tag + rollback 位域 | -5.148 us | -53.812 us | 110 reg，拒绝 |
| `tau_binary=256/4096` | -5.904 us | -42.410 us | 真正混合 tag，但仍慢 |
| `tau_binary=128/4096` | -8.813 us | -56.085 us | 更多 tag11，双平面成本上升 |
| 仅 block0、全部 timestep | -2.259 us | -4.227 us | 接近零点但仍慢 |
| 仅 block0、T7--T8 | -- | +8.057 us | 全为空 block，视为退化候选，不采用 |
| 仅 block0、T6--T8 | -- | +7.716 us | 有非零 logit 误差，Top-1 不变 |
| **仅 block0、T5--T8** | **-0.710 us** | **+6.695 us** | **最终；调度净收益 +4.231 us** |

主要 artifact 位于：

```text
bgemm_bench/results/profiles/s9_fair_shared_swizzle8_ablation.json
bgemm_bench/results/profiles/s9_deferred_rollback_candidate.json
bgemm_bench/results/profiles/s9_next_fc1_warp_tag_candidate.json
bgemm_bench/results/profiles/s9_producer_rollback_candidate.json
bgemm_bench/results/profiles/s9_rollback_needed_bit_candidate.json
bgemm_bench/results/profiles/s9_tau_skip_16_candidate.json
bgemm_bench/results/profiles/s9_tau_skip_32_candidate.json
bgemm_bench/results/profiles/s9_tau_skip_48_candidate.json
bgemm_bench/results/profiles/s9_tau_skip_64_single_word_candidate.json
bgemm_bench/results/profiles/s9_tau_skip_0_then_64_candidate.json
bgemm_bench/results/profiles/s9_nibble_tag_stream_candidate.json
bgemm_bench/results/profiles/s9_packed_tag_rollback_candidate.json
bgemm_bench/results/profiles/s9_tau_binary_256_candidate.json
bgemm_bench/results/profiles/s9_tau_binary_128_candidate.json
bgemm_bench/results/profiles/s9_block0_only_candidate.json
bgemm_bench/results/snn_s7_2_s9_block0_t7_t8_long_gpu0_20260810.json
bgemm_bench/results/snn_s7_2_s9_block0_t6_t8_partial_long_gpu0_20260810.json
bgemm_bench/results/snn_s7_2_s9_block0_t5_t8_aggressive_long_gpu0_20260810.json
```

## 8. 最终 accuracy 与 tag 分布

1000 张图结果：

| Timestep | S7.2 Top-1 | S9 Top-1 | 差值 |
|---:|---:|---:|---:|
| T1 | 70.5% | 70.5% | 0.0 pp |
| T2 | 75.0% | 75.0% | 0.0 pp |
| T3 | 76.2% | 76.2% | 0.0 pp |
| T4 | 77.9% | 77.9% | 0.0 pp |
| T5 | 77.6% | 77.8% | +0.2 pp |
| T6 | 78.0% | 78.1% | +0.1 pp |
| T7 | 78.6% | 78.1% | -0.5 pp |
| T8 | 78.0% | 78.5% | +0.5 pp |

一个固定样本在最终调度域内的有效 tag 如下。T1--T4 未调度，workspace 中的零值
只是初始化值，不能解释为实际 tag00；因此表中标为 `N/A`。

| Timestep | `00` | `01` | `10` | `11` |
|---:|---:|---:|---:|---:|
| T1 | N/A | N/A | N/A | N/A |
| T2 | N/A | N/A | N/A | N/A |
| T3 | N/A | N/A | N/A | N/A |
| T4 | N/A | N/A | N/A | N/A |
| T5 | 2 | 92 | 62 | 0 |
| T6 | 14 | 56 | 86 | 0 |
| T7 | 156 | 0 | 0 | 0 |
| T8 | 156 | 0 | 0 | 0 |

T5/T6 同时出现不同极性 tag，直接证明最终实现是 block-level partial scheduling，
而非整层固定为全 `+1` 或全 `-1`。T5 的预测一致率为 `95.6%`，平均绝对 logit
误差为 `0.1818`；这也证明近似路径实际生效。

## 9. 全 12 层候选的 kernel breakdown

以下 T8 profiler 对应被拒绝的“12 层全开”实现，用于解释为何必须收缩调度域：

| 部分 | S7.2 | S9 | 差值 |
|---|---:|---:|---:|
| steady FC1 producer | 899.252 us | 912.210 us | +12.958 us |
| FC2 consumer | 596.685 us | 631.683 us | +34.998 us |
| T1 FC1 producer | 87.733 us | 93.438 us | +5.705 us |

FC1 的差值来自 `popc + packed atomic + tag store`。FC2 的差值来自 tag 寄存器、
动态分支和严格 state rollback。虽然 `01/10` 把 activation BMMA 减半，但 W4
weight bytes、pipeline 和 epilogue 均不变，因此不能把理论 BMMA 减半直接解释为
2 倍 kernel 加速。

Profiler artifact：

```text
bgemm_bench/results/profiles/s9_rollback_bit_s7_2_t8_kernel_profile.json
bgemm_bench/results/profiles/s9_rollback_bit_s9_t8_kernel_profile.json
```

## 10. 正确性与 dtype 审计

CUDA 单测：

```text
55 passed
```

覆盖：

- W4A1 positive/negative；
- byte tag 的 `00/01/10/11`；
- integrated rollback 与 batched reference 等价；
- K768/K3072；
- FP16 scale/bias/output；
- S7.2 W4A2 回归。

1000 张图 graph invariant 全部通过：

```text
runtime_counters_unchanged = true
state_tensor_identity_unchanged = true
native_pending_cache_empty = true
native_caches_sealed = true
```

网络 FP32 元素数为 0；仅 Device-Tail 控制面保留 16 个 FP32 元素，S7.2 与 S9
完全一致。

## 11. 复现命令

```bash
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s9.py \
  --snn-checkpoint \
  /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --samples 1000 \
  --warmup 100 \
  --rounds 500 \
  --skip-early-exit \
  --output \
  bgemm_bench/results/snn_s7_2_s9_block0_t5_t8_aggressive_long_gpu0_20260810.json
```

```bash
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest \
  bgemm_bench/tests/test_native_w4.py \
  bgemm_bench/tests/test_w4_fc1_deploy_integration.py -q
```

## 12. 下一步建议

最终点已经跨过零点，但净 scheduling 收益只有 `4.231 us`，余量仍小。下一步若要
扩大论文贡献，应优先研究以下架构级方案：

1. 训练时加入 scheduling-aware loss，使较低 `tau_skip` 的 accuracy 不再崩塌；
2. 用 cooperative producer 在 tag 确定后直接提交 scheduled state，避免事后 rollback；
3. 将 voltage/tracer 与 deferred charge 设计成统一的紧凑状态格式，降低随机双数组写回；
4. 为常见 `M32` tag pair 生成少量专用 kernel，并由 device-side conditional graph
   调度，而不是在一个高寄存器 kernel 内支持全部分支。

此前 scope-ablation 可以如实报告：2-bit block scheduling 在密度筛选后的
block0/T5--T8 作用域获得了端到端正收益；第 15 节进一步取消 timestep scope 后，
block0/T1--T8 的 T8 累计结果仍为正。若把 layer scope 也取消并在 12 层全开，严格
recurrent-state conservation 仍会淹没 BMMA 节省。

## 13. “不 rollback、只 update 保留脉冲”实验

### 13.1 实现

新增了一个默认关闭的实验路径：

```text
BGEMM_S9_DEFER_STATE_COMMIT=1
```

FC1 producer 不再先提交 raw spike，而是暂存 pre-reset membrane：

$$
H_t = V_{t-1} + X_t,
\qquad
V_t \leftarrow H_t,
\qquad
Q_t \leftarrow Q_{t-1}.
$$

四个 N64 CTA 仍用原有 packed atomic 得到 M16xK256 tag。FC2 consumer 已经知道
最终 tag，因此在读取 selected plane 后只提交真正参与 FC2 的 spike：

$$
V_t \leftarrow H_t-S_t^{\mathrm{scheduled}},
\qquad
Q_t \leftarrow Q_{t-1}+S_t^{\mathrm{scheduled}}.
$$

实现没有重新读取 selected P/N plane：FC2 直接复用 K256 pipeline 已搬入 shared
memory 的 BMMA fragment。由于 shared 中是 fragment-major 而不是 row-major，提交路径
用 `frag_off_A` 反算 K256-local offset。原 integrated rollback 保留为默认路径。

### 13.2 正确性

增加了 4-step 状态测试，显式构造 raw tag 5 和 6，也就是：

- tag 5：保留正脉冲，同时确实存在被抑制的负脉冲；
- tag 6：保留负脉冲，同时确实存在被抑制的正脉冲。

在 eager kernel 级测试中，两条路径的 P/N frame、tag、FP16 voltage、INT8 tracer 和
FC2 output 逐元素一致。

完整 Device-Tail 网络则揭示了 FP16 语义上的细微差别。T5 后只有 block0 FC1 的
`voltage` 出现 233 个元素不同，最大差值为 `0.000244140625`；tracer、frame 和 tag
均相同。原因是原路径对被抑制 spike 实际执行两次 FP16 舍入：

$$
V_t^{\mathrm{old}} = \operatorname{fp16}
\left(\operatorname{fp16}(H_t-S_t)+S_t\right),
$$

而 no-update 路径只存一次：

$$
V_t^{\mathrm{deferred}} = \operatorname{fp16}(H_t).
$$

两式在实数域等价，但不保证 FP16 bit-exact。同进程 20 张检查中 T1--T5 logits
完全一致；差异从下一步 T6 开始传播，T8 最大 logit 差为 `2.390625`。因此该路径是
数学语义更直接的 no-update 实现，但不是旧 rollback 路径的逐位等价替换。

### 13.3 端到端性能

协议：同一 checkpoint，200 张 accuracy、50 次 warmup、240 次计时，block0/T5--T8。
为抵消两次独立进程的频率漂移，比较各自相对同进程 S7.2 的 saved latency：

| horizon | rollback 相对 S7.2 | deferred commit 相对 S7.2 | deferred 净变化 |
|---:|---:|---:|---:|
| T5 | +7.607 us | +6.304 us | -1.303 us |
| T6 | +8.788 us | +7.502 us | -1.286 us |
| T7 | +11.802 us | +9.830 us | -1.972 us |
| T8 | +13.140 us | +10.680 us | -2.460 us |

虽然 deferred FC2 kernel 的资源从 `102 registers + 16-byte stack` 改善为
`100 registers + 0-byte stack`，端到端仍更慢。根因不是寄存器，而是工作集合：

- rollback 只遍历被抑制的 minority bits；
- deferred commit 必须遍历并写回全部 selected majority bits；
- tag 3 时 rollback 不做状态工作，而 deferred 必须提交完整 P/N；
- voltage 和 tracer 是两个独立数组，逐 set-bit 写回的代价大于省掉的 minority rollback。

结论：该实现证明“不 rollback、只提交 scheduled spike”在语义上可行，但在当前
M32xN64 producer/consumer 分工下是负优化，故不作为默认 S9。复现实验：

```bash
BGEMM_S9_DEFER_STATE_COMMIT=1 \
TORCH_CUDA_ARCH_LIST=8.9 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s9.py \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --samples 200 --warmup 50 --rounds 240 --skip-early-exit
```

对应 artifact：

```text
bgemm_bench/results/profiles/s9_rollback_control_rerun_20260810.json
bgemm_bench/results/profiles/s9_deferred_commit_candidate_20260810.json
```

若要让 no-update 真正获益，tag 必须在 FC1 写 state 前可见。RTX 4090（SM89）没有
Hopper thread-block cluster 的 distributed shared memory；下一步只能评估 cooperative
grid barrier 或把 FC1 改成单 CTA 覆盖完整 N256。两者都会引入全局同步或明显降低
producer occupancy，必须单独 benchmark，不能假设一定快。

## 14. 回到 rollback 后的 T1 与 FC2 详细 profile

### 14.1 此前的 T5--T8 scope 合同（已由第 15 节替代）

本节 profile 当时使用以下合同；当前默认已经在第 15 节改为 T1--T8 全调度：

- `BGEMM_S9_DEFER_STATE_COMMIT=0`，保留 integrated minority rollback；
- 只调度 `block0`；
- 只调度零基 timestep `4,5,6,7`，即 T5--T8；
- T1--T4 完整复用 S7.2 dense W4A2 图。

`benchmark_snn_s9.py` 现在会在没有显式诊断覆盖时把 deferred commit 固定为关闭；
单算子 profiler 也强制使用 rollback，不会误测 no-update kernel。

### 14.2 T5--T8 scope 的 T1 不存在“算法负优化”

在同一张 RTX 4090、同一 checkpoint、160 rounds 下重新 profile：

| 配置 | T1 median | CUDA kernel sum | S9 FC2 calls | S9 scheduler calls |
|---|---:|---:|---:|---:|
| S7.2 | 0.459776 ms | 452.503 us | 0 | 0 |
| 最终 S9 rollback | 0.460800 ms | 453.094 us | 0 | 0 |
| 表面差值 | +1.024 us | +0.591 us | 0 | 0 |

两份 artifact 的 kernel symbol 集合、每个 symbol 的调用次数和 capture counter 完全相同。
S9 T1 的单次异常值达到 `0.771968 ms`，因此 mean 和 standard deviation 被系统噪声
污染；median 的 `1.024 us` 差值也只有 `0.223%`。这里没有执行 tag、W4A1 或 rollback，
所以不能把该差值归因于 S9 优化。它只是独立进程间的 GPU 时钟、温度和 profiler
扰动。

对应 artifact：

```text
results/profiles/s9_final_scoped_rollback_s7_2_t1_kernel_profile_20260810.json
results/profiles/s9_final_scoped_rollback_s9_t1_kernel_profile_20260810.json
```

### 14.3 旧的“全 timestep 调度”为什么在 T1 真正负优化

旧候选在 T1 也为 12 层 FC2 生成 tag，因此它与最终版本不同。原始 T1 profile 为：

| 部分（12 层合计） | S7.2 | 旧 S9 | 差值 |
|---|---:|---:|---:|
| T1 FC1 producer | 88.861 us | 93.715 us | **+4.854 us** |
| FC2 consumer | 76.123 us | 74.733 us | **-1.390 us** |
| 其余两类普通 W4A2 linear | 93.688 us | 94.219 us | +0.531 us |
| 全图 CUDA kernel sum | 453.044 us | 457.874 us | **+4.830 us** |
| T1 wall median | 0.459776 ms | 0.464832 ms | **+5.056 us** |

FC2 的确省了 `1.390 us`，但 FC1 producer 额外执行了：

1. 每个输出 word 的 `popc`；
2. warp 局部正/负计数与 shared reduction；
3. 四个 N64 CTA 对同一 M16xK256 block 的 packed `atomicAdd`；
4. 最后到达 CTA 的 tag 判定、rollback-needed bit 和 byte-tag store。

producer 的 `+4.854 us` 已经是 consumer 收益的 `3.49x`。因此旧 T1 负优化的首要
原因是 **tag producer 固定成本**，不是 W4A1 Tensor Core 计算本身变慢。其余约
`0.8 us` 来自同一轮 profile 中共享 kernel 的时钟漂移。

对应旧候选 artifact：

```text
results/profiles/s9_final_s7_2_t1_kernel_profile.json
results/profiles/s9_final_s9_t1_kernel_profile.json
```

### 14.4 FC2 controlled-tag 分解方法

FC2 使用真实 production template：M32xN64 CTA、12 个 K256 iteration、`cp.async`
双缓冲、byte tag、FP16 scale/bias epilogue、FP16 voltage 与 INT8 tracer rollback。
为了不在 kernel 内加入 `clock64` 并改变寄存器/occupancy，采用同一 kernel 的 tag
消融：

$$
t_{\mathrm{fixed}} = t(00),
$$

$$
t_{\mathrm{one\ plane}} = \frac{t(01)+t(10)}{2}-t(00),
$$

$$
t_{\mathrm{rollback}} =
\frac{[t(01+R)-t(01)]+[t(10+R)-t(10)]}{2}.
$$

所有 tag 变体都传入 state pointer，所以使用同一个 `S9_ROLLBACK=true` 编译模板；
`01+R`/`10+R` 只比对应无 rollback-needed bit 的变体多真实 minority state 恢复。
计时使用 100 kernels/CUDA Graph、每轮 10 次 replay、正反顺序交替，避免测到 Python
和 launch 开销。rollback bit 不改变 FC2 输出，实测 `01 == 01+R`、`10 == 10+R`
均 bit-exact。

### 14.5 FC2 结果

以每个有效 M16xK256 block 含 150 个 minority spike 为代表点：

| FC2 phase | latency | 占 binary FC2 |
|---|---:|---:|
| tag decode + 四个 W4 plane + K256 pipeline/sync + epilogue | 4.050 us | 60.59% |
| selected activation plane + 四个 weight-plane BMMA | 1.195 us | 17.87% |
| minority voltage/tracer rollback | 1.440 us | 21.54% |
| **binary FC2 合计** | **6.685 us** | **100.00%** |
| S7.2 dense W4A2 | 5.579 us | -- |

因此该代表点只有 `0.835x`，即比 dense FC2 慢 `19.8%`。第二个 activation plane 的
增量为 `2.562 us`，所以 `tag11` 为 `7.807 us`。第二 plane 更贵，是因为 common
`01/10` 路径只把一个 plane 搬入 shared；`tag11` 的 negative fragment 从 global
fragment workspace 直接读取，减少了 `cp.async` pipeline 的重叠机会。

rollback 密度 sweep：

| 每个 M16xK256 的 minority bits | rollback | binary FC2 | dense FC2 | binary/dense speedup |
|---:|---:|---:|---:|---:|
| 1 | 0.250 us | 5.495 us | 5.575 us | 1.014x |
| 8 | 0.403 us | 5.656 us | 5.581 us | 0.987x |
| 16 | 0.470 us | 5.725 us | 5.583 us | 0.975x |
| 32 | 0.582 us | 5.827 us | 5.575 us | 0.957x |
| 64 | 0.777 us | 6.022 us | 5.576 us | 0.926x |
| 128 | 1.255 us | 6.505 us | 5.577 us | 0.857x |
| 150 | 1.440 us | 6.685 us | 5.579 us | 0.835x |
| 255 | 2.303 us | 7.558 us | 5.586 us | 0.739x |

无 rollback 写回时，单 plane 固定路径约为 `4.05+1.20=5.25 us`，相对 dense 只留下
约 `0.33 us` 的预算。即便每个 block 只有 8 个 minority bit，state scan/RMW 已超过
这份预算。当前算法的可盈利区域近似只有 **每个 M16xK256 block 1--4 个 minority
spike**；这远小于 `tau=512` 允许的上限。因此“BMMA 数量减半”不是充分条件，必须
同时对 rollback 数量设置性能门禁。

### 14.6 FC2 的工作量为什么没有减半

单次 FC2 有 `7 x 12 = 84` 个 CTA，每个 CTA 固定遍历 12 个 K256：

- 每个 K256/CTA 固定读取四个 W4 plane，共 `8192 B`；
- 一个 selected activation plane 为 `1024 B`；
- 一个 activation plane 发出 `64` 条 BMMA；
- 全 launch 的 logical W4 request 为 `8,257,536 B`，在七个 M32 row CTA 间依赖 L2
  复用；
- 单 plane activation request 为 `1,032,192 B`；
- 单 plane BMMA 为 `64,512` 条；
- FP16 output store 为 `302,592 B`。

所以 W4A1 只减少 activation plane 与对应 BMMA；四个 W4 plane、12 次 pipeline
commit/wait、CTA sync、tag decode 和 output epilogue 全部保留。`tag00` 当前也仍会
搬运四个 W4 plane，这正是固定项占 `60%` 的直接原因。

### 14.7 下一步优化顺序

1. **先加 profitability gate**：除 `nonzero<512` 外，再要求 minority count 极低；
   按本次数据，初始候选设为 `minority<=4`，再用真实 ImageNet 分布 sweep。
2. **tag00 跳过 W4 staging**：当前 `issue_k256()` 对 tag00 仍无条件搬四个 W4 plane；
   T7/T8 全 tag00 时这是最明确的固定成本浪费。
3. **避免事后 state RMW**：只有在不增加 FC1 producer CTA 同步/occupancy 成本的前提下，
   才重新考虑 producer-side selective commit；本轮 deferred commit 已证明 consumer
   逐 majority-bit 写回更慢。
4. **不要只优化 BMMA**：即使把单-plane BMMA 项完全删除，150-bit 代表点仍有
   `4.050+1.440=5.490 us`，相对 dense `5.579 us` 的理论上限也只有 `1.016x`。

新增复现脚本与 artifact：

```text
scripts/profile_s9_fc2_rollback_breakdown.py
results/profiles/s9_fc2_rollback_phase_breakdown_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority1_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority8_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority16_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority32_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority64_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority128_20260810.json
results/profiles/s9_fc2_rollback_breakdown_minority255_20260810.json
```

## 15. block0 的 T1--T8 全 timestep 调度

### 15.1 当前配置

根据新的实验要求，S9 不再筛选某几个 timestep。当前默认配置为：

```text
BGEMM_S9_ENABLE=1
BGEMM_S9_FC2_BLOCKS=0
BGEMM_S9_TIMESTEPS=*
BGEMM_S9_DEFER_STATE_COMMIT=0
```

即 block0 的 FC1 producer、dynamic W4A1 FC2 consumer 和 strict minority rollback
在 T1--T8 每一步都生效。这里仍只调度 block0，没有同时扩大到 12 层，因而测量只回答
“取消 timestep scope”这一变量。

代码入口：

```text
bgemm_bench/scripts/benchmark_snn_s9.py
bgemm_bench/scripts/profile_stepwise_cuda_graph.py
```

### 15.2 Benchmark 协议

- GPU：RTX 4090，`cuda:0`；
- checkpoint：bias-allocation T1-refine `checkpoint-best.pth`；
- 对照：同进程 S7.2；
- S9：block0、T1--T8、strict rollback；
- accuracy：固定 seed 的 ImageNet validation 200 张；
- latency：50 warmup、240 rounds、S7.2/S9 正反交替；
- fixed horizon：分别捕获并测量 T1--T8 Device-Tail graph；
- dtype：网络 FP32 元素为 0；两边只保留 16 个 Device-Tail control FP32 元素，
  不属于网络算子；
- 未使用 early exit、fallback、deferred commit 或 exact diagnostic shortcut；
- 完整协议独立重复两次。

复现命令：

```bash
TORCH_CUDA_ARCH_LIST=8.9 \
BGEMM_S9_DEFER_STATE_COMMIT=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s9.py \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/\
biasallocation_noschedule_t1_refine_i4000_blr2e-5/\
noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_\
vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/\
checkpoint-best.pth \
  --device cuda:0 --samples 200 --warmup 50 --rounds 240 \
  --skip-early-exit
```

### 15.3 T1--T8 latency

| Horizon | Run 2 S7.2 | Run 2 S9 | Run 1 saved | Run 2 saved | 两轮平均 saved |
|---:|---:|---:|---:|---:|---:|
| T1 | 0.478774 ms | 0.480026 ms | -0.912 us | -1.252 us | **-1.082 us** |
| T2 | 1.036432 ms | 1.035931 ms | +0.019 us | +0.501 us | **+0.260 us** |
| T3 | 1.613314 ms | 1.611587 ms | +1.001 us | +1.727 us | **+1.364 us** |
| T4 | 2.192323 ms | 2.189008 ms | +2.078 us | +3.315 us | **+2.697 us** |
| T5 | 2.769761 ms | 2.764603 ms | +3.765 us | +5.158 us | **+4.462 us** |
| T6 | 3.348116 ms | 3.341470 ms | +6.855 us | +6.645 us | **+6.750 us** |
| T7 | 3.926604 ms | 3.918267 ms | +7.851 us | +8.337 us | **+8.094 us** |
| T8 | 4.504603 ms | 4.493892 ms | +10.641 us | +10.711 us | **+10.676 us** |

两轮的方向一致：T1 稳定负优化约 `1.08 us`，T2 累计基本持平，从 T3 开始稳定
转正；T8 平均减少 `10.676 us`，平均 latency speedup 为：

$$
\frac{4.505536}{4.494860}=1.00238\times,
$$

即约 `0.237%`。这是正收益，但幅度很小，不能表述为显著的端到端加速。

把相邻 horizon 的累计 saved 相减，可以估计每个新增 timestep 的边际贡献：

| 新增 timestep | 边际 saved |
|---:|---:|
| T1 | -1.082 us |
| T2 | +1.342 us |
| T3 | +1.104 us |
| T4 | +1.332 us |
| T5 | +1.765 us |
| T6 | +2.288 us |
| T7 | +1.344 us |
| T8 | +2.582 us |

该差分同时包含 timestep 间 recurrent state 变化和微秒级测量噪声，因此用于解释趋势，
不能当作隔离单 kernel latency。可靠结论是：T1 为负，T2 后逐步偿还 T1 成本，T3--T8
的累计结果为正。

### 15.4 Accuracy 与数值差异

| Timestep | S7.2 Top-1 | S9 Top-1 | 变化 | prediction agreement | mean abs logit error |
|---:|---:|---:|---:|---:|---:|
| T1 | 73.5% | 73.5% | 0.0 pp | 100.0% | 0.0000 |
| T2 | 79.0% | 79.0% | 0.0 pp | 98.0% | 0.1673 |
| T3 | 78.5% | 79.0% | +0.5 pp | 95.5% | 0.1879 |
| T4 | 79.5% | 80.5% | +1.0 pp | 94.5% | 0.1917 |
| T5 | 78.5% | 79.5% | +1.0 pp | 93.5% | 0.1932 |
| T6 | 79.5% | 79.5% | 0.0 pp | 93.5% | 0.1929 |
| T7 | 78.5% | 79.5% | +1.0 pp | 94.0% | 0.1934 |
| T8 | 79.0% | 80.0% | +1.0 pp | 96.5% | 0.1970 |

T1 logits bit-exact，但 T2 起不再等价。这是预期的 aggressive dynamic-bit 近似：T1
在 block0 被抑制的 spike 需要经过后续 block/timestep 才传播到最终 logits。200 张样本
的 Top-1 分辨率只有 `0.5 pp`，因此表中的 `+0.5/+1.0 pp` 不能解释为精度提升；正式
accuracy 结论仍需 50K ImageNet 验证。

### 15.5 实际 tag 分布

固定 benchmark 样本的 block0 M16xK256 tag：

| Timestep | `00` | `01` | `10` | `11` |
|---:|---:|---:|---:|---:|
| T1 | 0 | 156 | 0 | 0 |
| T2 | 0 | 156 | 0 | 0 |
| T3 | 0 | 3 | 153 | 0 |
| T4 | 0 | 152 | 4 | 0 |
| T5 | 0 | 4 | 152 | 0 |
| T6 | 38 | 117 | 1 | 0 |
| T7 | 156 | 0 | 0 | 0 |
| T8 | 156 | 0 | 0 | 0 |

所有 timestep 的 `scheduled=true`，并且 graph capture 有 `8` 次 block0 dynamic FC2
调用；不存在 T1--T4 偷走 dense baseline 的 scope fallback。T1/T2 是全 `01`，T3/T5
主要为 `10`，T6 开始出现 `00`，T7/T8 全为 `00`。

### 15.6 为什么 T1 仍然负优化

额外对 block0/T1 做 kernel profile。S9 图中 11 层继续走 dense producer/FC2，block0
单独走 scheduled producer/dynamic FC2：

| block0 T1 部分 | 同图未调度层的单层平均 | block0 scheduled | 差值 |
|---|---:|---:|---:|
| FC1 producer | 7.401 us | 7.947 us | +0.546 us |
| FC2 consumer | 6.342 us | 6.349 us | +0.007 us |
| 合计 | 13.743 us | 14.296 us | **+0.553 us** |

T1 虽然全部是 `01`，但 dynamic FC2 仍保留四个 W4 plane 搬运、K256 pipeline、同步、
tag decode、epilogue 和 strict state rollback；少发一个 activation plane 的 BMMA 只够
抵消 FC2 自身固定成本，无法再支付 FC1 tag producer 的约 `0.55 us`。图级 CUDA kernel
sum 相对 S7.2 增加 `0.981 us`，与两轮端到端 T1 平均 `-1.082 us` 一致。

### 15.7 结论

取消 timestep scope 后，当前 block0 S9 的准确描述是：

- T1 是约 `1.08 us` 的稳定负优化；
- T2 累计基本回本；
- T3--T8 累计为正；
- T8 端到端只加速约 `0.237%`；
- 200-image accuracy 没有发现退化，但不足以替代 50K accuracy；
- 全 timestep 调度已成为当前代码默认，不再使用 T5--T8 scope。

Artifacts：

```text
bgemm_bench/results/profiles/s9_all_timesteps_rollback_200img_20260810.json
bgemm_bench/results/profiles/s9_all_timesteps_rollback_200img_r2_20260810.json
bgemm_bench/results/profiles/s9_all_timesteps_block0_rollback_t1_kernel_profile_20260810.json
```

## 16. T1 block 数量与 FC2 固定项硬件计数

### 16.1 T1 到底有多少 W4A1/skip block

当前 block0/T1 的真实 M16xK256 tag 为：

| tag | block 数 | FC2 行为 |
|---:|---:|---|
| `00` | 0 | skip |
| `01` | 156 | positive W4A1 |
| `10` | 0 | negative W4A1 |
| `11` | 0 | exact W4A2 |

因此答案是：`156/156` 个真实 block 都变成 positive W4A1，真实 skip 为 `0`。
M32 consumer pair 口径下共有 `84` 个 M32xK256 pair：`72` 个是 `11`，即两个有效
M16 都为 tag01；`12` 个是 `10`，即最后一个 M32 row 中只有第一个 M16 有效，第二个
是 padding。padding 不能计为模型产生的 skip block。

### 16.2 为什么 FC2 consumer 只减少不到 2%

旧的 12 层 T1 profiler 中，FC2 consumer 从 `76.123 us` 降到 `74.733 us`：

$$
\frac{76.123-74.733}{76.123}=1.83\%.
$$

Nsight Compute 对同 shape 的 dense W4A2、单-plane tag01 和 tag00 做了同一组硬件
计数。NCU 多 pass 会扰动 wall time，因此下表只比较硬件工作量，不使用 NCU duration
替代 CUDA-event latency：

| Metric | Dense W4A2 | tag01 W4A1 | tag00 | tag01 相对 dense |
|---|---:|---:|---:|---:|
| IMMA/BMMA instructions | 129,024 | 64,512 | 0 | **-50.00%** |
| `LDGSTS` instructions | 31,248 | 19,488 | 17,472 | -37.64% |
| shared-load instructions | 124,416 | 94,464 | 0 | -24.07% |
| L1 global-load requested bytes | 10,407,936 | 9,456,384 | 8,424,192 | -9.14% |
| L2 requested bytes | 11,467,232 | 11,220,896 | 10,179,456 | **-2.15%** |
| DRAM read bytes | 1,393,664 | 1,334,784 | 1,248,640 | -4.22% |
| L1 global-store requested bytes | 605,184 | 605,184 | 605,184 | **0.00%** |
| branch instructions | 85,920 | 137,460 | 56,820 | **+59.99%** |

BMMA 减半没有转化为同等 latency，原因是：

1. 四个 W4 weight plane 完全不变，只有 activation P/N 从两 plane 变为一 plane；
2. W4 在七个 M32 CTA row 间由 L2 复用，所以 BMMA/activation load 减少后，L2 总请求
   只下降 `2.15%`；
3. 12-stage K256 `cp.async` commit/wait 和两次 CTA barrier/iteration 全部保留；
4. 151,296 个 FP16 output 的 scale、bias 和 store 完全保留；
5. byte-tag load、shift/mask、动态分支与 strict rollback 控制是新增工作；
6. 当前 kernel 不是纯 Tensor-Core-bound，BMMA 与下一 K256 的 W4 `cp.async` 本来就有
   overlap，删除 BMMA 会暴露原先隐藏的 memory/sync latency。

隔离 CUDA-event 测量中，无 rollback 的理论较好情况为 dense `5.579 us`、tag01/10
平均 `5.245 us`，约快 `5.99%`；加入真实 graph context、tag producer、控制和 state
合同后，旧 12 层 FC2 aggregate 只剩 `1.83%`，当前 block0/T1 profile 中 dynamic FC2
甚至与同图 dense FC2 基本持平。因此不能用“BMMA 减半”预测 consumer latency。

### 16.3 `4.050 us` 固定项的更细 breakdown

tag00 controlled ablation 的 `4.050 us` 表示没有 activation load、没有 BMMA、没有
minority rollback 时仍然存在的 kernel 时间。由于 `cp.async` 与指令执行重叠，下面
各项不能伪装成可以相加的独立 wall time；应报告精确工作量和整体 wall time：

#### A. Byte-tag decode

- 每个 CTA 有 8 个 warp、两个 M16；
- 每个 M16 的 12 个 uint8 tag 被读成 3 个 uint32 word；
- issue 路径每 CTA 执行 `2 x 3` 个 lane0 word load；
- compute 路径每 CTA 执行 `8 x 3` 个 lane0 word load；
- 合计每 CTA 30 个 32-bit tag load，即 120 B logical load；
- 全部 84 CTA 合计 `10,080 B` logical tag load；
- 每 CTA 还执行 48 个 warp shuffle，以及每个 K256 的 shift/mask/tag branch。

Tag 本身字节数很小，但它增加了分支和寄存器 live range，不能只按 10 KB 带宽估算。

#### B. 四个 W4 plane staging

每个 K256/CTA 的 W4 工作量为：

$$
4\ \mathrm{planes}\times64\ \mathrm{columns}\times256\ \mathrm{bits}
=8192\ \mathrm{B}.
$$

每个 CTA 固定走 12 个 K256，因此为 `98,304 B/CTA`；84 CTA 的 logical W4 load 为：

$$
98,304\times84=8,257,536\ \mathrm{B}.
$$

NCU 的 tag00 L1 global-load request 为 `8,424,192 B`，其中理论 W4 load 占
`98.02%`。同时观察到 `17,472` 条 `LDGSTS`。物理 DRAM read 只有 `1,248,640 B`，
说明大量 W4 请求由 L2/cache reuse 服务，但请求、`cp.async` issue 和 shared staging
工作仍然真实存在。

#### C. K256 pipeline 与同步

每个 CTA 固定执行：

- 12 次 `__pipeline_commit()`；
- 11 次 `wait_prior(1)` 加最后 1 次 `wait_prior(0)`；
- 每个 K256 前后各一次 `__syncthreads()`，共 24 次 CTA barrier。

全 launch 为 `1008` 次 commit、`1008` 次 wait 和 `2016` 次 CTA barrier。tag00 的
`consume_k256()` 会立即返回，但 commit/wait/barrier 和 W4 stage-buffer 生命周期并未
删除。这一项与 B 重叠：W4 copy 完成得越慢，wait 越长，不能把两者 latency 直接相加。

#### D. FP16 scale/bias epilogue

输出大小固定为：

$$
197\times768=151,296\ \mathrm{elements}.
$$

即使 tag00 accumulator 全零，仍对每个输出执行 int32-to-FP16、FP16 scale multiply、
bias add 和 FP16 store。有效输出 store 为 `302,592 B`；NCU 的 L1 store transaction
bytes 为 `605,184 B`，dense/tag01/tag00 三者完全相同。实现以 half2 处理，对应
`75,648` 个有效 half2 output pair。

因此 `4.050 us` 更准确的表述是：

| 固定子项 | 精确证据 | 是否与其他项重叠 |
|---|---:|---|
| tag decode/control | 10,080 B tag、4,032 warp shuffle/launch | 与 issue/control 重叠 |
| W4 staging | 8,257,536 B logical、17,472 LDGSTS | 与 pipeline wait 重叠 |
| pipeline/sync | 1008 commit、1008 wait、2016 barrier | 与 W4 copy 重叠 |
| epilogue | 151,296 outputs、302,592 B useful store | 主循环之后，不与 BMMA 重叠 |
| **四项整体** | **4.050 us CUDA-event median** | -- |

最主要的固定项是 W4 staging + pipeline/sync，而不是 10 KB tag metadata。要获得真正
可相加的每阶段微秒值，必须编译 diagnostic ablation 或写 `clock64` instrumented kernel；
这会改变寄存器、occupancy 和 overlap。本节因此没有把 NCU counter 人为换算成虚假的
独立 latency。

NCU artifacts：

```text
bgemm_bench/results/profiles/ncu_s7_2_fc2_dense_20260810.csv
bgemm_bench/results/profiles/ncu_s9_fc2_tag01_no_rollback_20260810.csv
bgemm_bench/results/profiles/ncu_s9_fc2_tag00_fixed_20260810.csv
```
