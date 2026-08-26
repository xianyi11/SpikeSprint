# S9.2：等价 no-rollback 动态 W4A1/skip 优化记录

> 历史范围说明：本文的端到端正收益来自 block0 scope，仅保留为实现轨迹，不能作为
> 当前论文主结果。当前论文协议要求 12 个 block 的 FC2、T1--T8 使用完全统一的
> 调度，正式结论见 `SNN_S9_UNIFORM_ALL_FC2_COMPARISON_ZH.md`。

## 1. 结论

S9.2 已把 S9 的状态处理从“先发放 candidate spike，再 rollback 被 tag 抑制的
spike”改成“candidate 只用于生成 tag；只有 retained spike 才能改变神经元状态和
进入 FC2”。因此，被抑制的 spike 从语义根源上没有发放，不是发放后丢弃。

当前保留的调度域与已接受的 S9-Aggressive 一致：Transformer block 0 的 FC2，
T1--T8 每个 timestep 都动态调度。全 12 层开启是单独的负 ablation，不属于 S9.2
主结果。

正确性门禁使用“tag 后立即只提交 retained spike”的 no-fire 参考。在 200 张
ImageNet、T1--T8 上：

- 最大 logit 误差全部为 `0`；
- mean logit 误差全部为 `0`；
- prediction agreement 全部为 `100%`；
- Top-1 全部一致。

## 2. 为什么这不是直接丢弃 spike

令当前输入积分后的 FP16 电压为：

$$
V_t^{\mathrm{acc}}=\operatorname{FP16}(V_{t-1}+X_t)
$$

普通 ST-BIF 先得到 candidate code：

$$
c_t\in\{-1,0,+1\}
$$

动态 tag 对每个 `M16 x K256` block 选择最终保留的 code：

$$
r_t=\operatorname{Select}(c_t,\mathrm{tag})
$$

正确的 no-fire 状态应为：

$$
V_t=\operatorname{FP16}(V_t^{\mathrm{acc}}-r_t)
$$

$$
T_t=T_{t-1}+r_t
$$

S9.2 producer 不执行 `V -= c_t` 和 `T += c_t`，只保存
`V_t^{acc}`、旧 tracer、candidate P/N 和 tag。FC2 只消费 `r_t`。下一个 timestep
的同一个 FC1 kernel 在加载状态时执行 `V -= r_t`、`T += r_t`，随后立刻计算新的
ST-BIF。由于中间没有其它算子读取该 FC1 神经元状态，它与当前 timestep 末尾立即
提交 retained spike 完全等价。

最后一个 timestep 会留下一个“逻辑上待提交”的 retained code，但请求随后直接
readout 并 reset，该状态不会被任何算子读取。单元测试还显式提交最后一个 retained
code，并验证 canonical voltage/tracer 与立即提交参考相同。

## 3. 实现

### 3.1 Retained-only 状态提交

CUDA 模板增加 `S9_LAZY_RETAINED_COMMIT`：

- FC1 producer 保存 accumulated voltage 和旧 tracer，不提交 candidate；
- FC2 consumer 不再读取或写回 voltage/tracer；
- 下一次 FC1 state load 从上一帧 P/N 与 tag 解码 retained code，在寄存器中更新
  voltage/tracer；
- suppressed plane 从未进入神经元状态。

对应代码位于：

```text
torch_extension/w5a1_bgemm_kernel.cu
torch_extension/native_w4_bgemm.py
```

### 3.2 Tag 双缓冲

最初的单 tag buffer 会在下一 timestep 被不同 CTA 同时读取和覆盖。CUDA kernel
没有 grid-wide barrier，晚启动 CTA 可能读到本 timestep 的新 tag，导致 T3 以后
accuracy 漂移。

S9.2 现在使用两个 `uint8 [16,12]` tag buffer 乒乓：

```text
previous tag buffer: 整个 FC1 launch 只读
current tag buffer : 四个 N64 contribution 完成后写入
```

每层只增加 `192 B` workspace。CUDA Graph 在捕获时固定 T1--T8 的交替地址，不增加
kernel launch、D2D copy 或 host dispatch。

### 3.3 tag00 真正跳过

旧动态 kernel 即使 tag00，也会进入 K256 pipeline 并读取四个 W4 plane。S9.2 先用
一次 CTA hardware vote：

```text
__syncthreads_or(local_active)
```

当整个 M32 CTA 的 tag 都为 00 时，直接跳过：

- activation P/N 读取；
- 四个 W4 plane 的 `cp.async`；
- pipeline commit/wait；
- BMMA；
- scale load 和 accumulator conversion。

epilogue 只写 bias/output。逐 K256 动态分支曾使展开流水退化，故最终只保留整 CTA
全零 fast path。

### 3.4 W4A1 路径

tag01/10 只保存和读取一个 activation plane，并只执行该 plane 的四组 BMMA。W4
仍是二补码四 plane：

$$
W=W_0+2W_1+4W_2-8W_3
$$

所以四个 weight plane 不能因为 activation 变成 A1 而删除。可以删除的是另一极性
activation plane、对应 BMMA 和 consumer 状态 RMW。

## 4. FC2 单算子结果

RTX 4090，`M=197, N=768, K=3072`，M32xN64，CUDA Graph batched replay：

| 路径 | median latency |
|---|---:|
| S7.2 dense W4A2 | 5.575 us |
| S9.2 tag00 | 1.520 us |
| S9.2 tag01/10 W4A1 平均 | 5.257 us |
| S9.2 tag11 W4A2 | 7.789 us |
| consumer state update/rollback | 约 0 us |

因此：

- tag00 相对旧 `4.05 us` 路径约 `2.66x`；
- W4A1 相对 dense W4A2 为 `1.059x`；
- consumer 中 rollback 和 retained-state RMW 已完全删除；
- tag11 仍慢于 dense kernel，因为它承担动态 tag decode、CTA vote 和双 plane 动态
  控制，因此不应把 tag11 当作常态收益路径。

W4A1 的实测 breakdown：

| 阶段 | latency | 占比 |
|---|---:|---:|
| tag decode + CTA vote + bias epilogue | 1.520 us | 28.91% |
| 单 activation plane + 四 W4 plane + BMMA | 3.740 us | 71.13% |
| consumer state update | 测量噪声 | 约 0% |

原始数据：

```text
results/profiles/s9_2_fc2_lazy_retained_breakdown_gpu0_20260810.json
```

## 5. 端到端结果

协议：RTX 4090，200 张 ImageNet，20 warmup，240 rounds，Device-Tail CUDA Graph，
两轮独立运行。表中正数表示 S9.2 更快。

| Horizon | Run 1 | Run 2 | 平均节省 |
|---:|---:|---:|---:|
| T1 | +0.335 us | +0.416 us | +0.375 us |
| T2 | -1.883 us | -0.886 us | -1.384 us |
| T3 | -2.013 us | -0.897 us | -1.455 us |
| T4 | -0.681 us | -0.866 us | -0.774 us |
| T5 | -0.201 us | -0.115 us | -0.158 us |
| T6 | +1.016 us | +0.567 us | +0.792 us |
| T7 | +5.503 us | +5.267 us | +5.385 us |
| T8 | +9.519 us | +9.444 us | +9.482 us |

T8 从约 `4.504 ms` 降到 `4.494 ms`，约 `1.0021x`。收益集中在 T7/T8，因为 block 0
此时全部 tag00；T2--T5 主要是 W4A1，约 0.31 us/FC2 的 consumer 收益不足以稳定
覆盖 producer tag 成本。

200 张 Top-1：T1 与 S7.2 均为 `73.5%`，T8 为 `78.5%` vs `79.0%`。这是 aggressive
动态 bit 调度的近似误差，不是 no-rollback 实现误差；与 retained-only 立即提交参考
对比，T1--T8 logits 全部 bit-exact。

结果文件：

```text
results/snn_s7_2_s9_2_all_timesteps_no_rollback_gpu0_200img_20260810.json
results/snn_s7_2_s9_2_all_timesteps_no_rollback_gpu0_200img_r2_20260810.json
results/snn_s9_retained_ref_s9_2_equivalence_gpu0_200img_20260810.json
```

## 6. 旧 rollback 的 FP16 数值边界

旧 strict rollback 对 suppressed candidate 实际执行：

$$
V'=\operatorname{FP16}
\left(\operatorname{FP16}(V^{\mathrm{acc}}-c)+c\right)
$$

理想 no-fire 则是：

$$
V'=V^{\mathrm{acc}}
$$

实数域二者相等，但 FP16 中减加往返可能产生舍入差。因此 S9.2 保证与正确的
retained-only 语义等价，不刻意复现旧 rollback 的数值伪影。当前 200 图旧 strict
rollback T8 为 `80.0%`，S9.2 为 `78.5%`；这个差异必须透明报告，不能错误宣称
S9.2 与旧 FP16 rollback bit-exact。

## 7. 被拒绝的优化

| 尝试 | 结果 | 处理 |
|---|---|---|
| 每个 K256 都做 active branch | W4A1 从约 5.24 us 退化到约 7.3 us | 删除，恢复完全展开流水 |
| 两次 shared reduction 生成 all-zero | W4A1 同样约 7.3 us | 改为一次 `__syncthreads_or` |
| FC1 改 M16xN128 | T1 额外慢约 59 us | 恢复 M32xN64 |
| producer named barrier | 两轮无收益，T1 略退化 | 撤回 |
| 全 12 个 FC2 层调度 | T8 一度慢约 177 us | 仅作为负 ablation |
| 单 tag buffer | 发生跨 CTA read/write race | 改为双缓冲 |

四个独立 `00/01/10/11` kernel 目前没有保留：tag 是逐 M16xK256、同一 CTA 内可混合，
若先构造 CTA list 再分别 launch，会重新引入 prefix scan、compaction、额外 launch 和
动态 weight gather。当前单 kernel 的 coarse fast path 对 tag00 和常见 W4A1 更便宜。

## 8. 下一步瓶颈

下一步应优先优化 producer，而不是继续削减已接近 0 的 consumer state update：

1. 在不改变 M32xN64 GEMM geometry 的前提下，减少四个 N64 contribution 的 atomic
   finalize 成本；
2. 对 T1--T5 的 W4A1 active CTA 减少动态 tag decode 和 pipeline 固定控制；
3. 研究 producer cooperative-cluster 或单独轻量 finalizer，但必须把额外 launch 与
   grid synchronization 计入端到端；
4. 只有当真实 tag11 比例显著上升时，才增加 dense fallback 路由。
