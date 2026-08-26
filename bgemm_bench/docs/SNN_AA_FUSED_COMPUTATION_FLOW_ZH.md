# SNN AA Fused 计算流程

## 1. 一句话概括

当前 S10 的 AA fused kernel 在每个 Transformer block、每个 timestep 内，将
QK、attention ST-BIF、AV、after-attention ST-BIF 和 projection 输入 P/N 打包合并为
一次 kernel launch。

它避免了中间 attention spike、AV delta 和 scaled AV 等张量在多个独立 kernel 之间反复
写回和读取。

## 2. 完整流程图

```mermaid
flowchart TD
    A["上游 QKV fused 输出<br/>Q_state / K_state / V_state<br/>INT8，已完成当前 timestep 更新"]

    B["CTA 划分<br/>一个 CTA 负责一个 Head 的 M16 token 行块<br/>12 heads × 13 row tiles = 156 CTAs"]

    C["QK 矩阵乘<br/>Q[16×64] × Kᵀ[64×208]<br/>INT8 Tensor Core → INT32 score[16×208]"]

    D["Attention ST-BIF<br/>score 与预计算 exact cutoff 比较<br/>更新 INT8 attention tracer<br/>产生 -1 / 0 / +1 spike"]

    E["生成累计 Attention State<br/>写回 global attention_state<br/>同时写入 shared A tile[16×208]"]

    F["CTA 同步<br/>保证完整 A tile 对 AV 可见"]

    G["AV 矩阵乘<br/>A[16×208] × V[208×64]<br/>INT8 Tensor Core → INT32 AV_current[16×64]"]

    H["AV 增量<br/>delta = AV_current - previous_AV<br/>previous_AV ← AV_current"]

    I["After-Attention ST-BIF<br/>scaled = delta × output_scale + bias<br/>voltage += scaled × reciprocal_threshold<br/>根据 voltage 和 qmin/qmax 产生 code"]

    J["更新神经元状态<br/>voltage ← voltage - code，FP16<br/>tracer ← tracer + code，INT8"]

    K["P/N bit-plane 打包<br/>code > 0 → positive plane<br/>code < 0 → negative plane<br/>warp ballot → uint32"]

    L["输出 Packed W4A2 Activation<br/>12 heads × 64 channels = 768 bit<br/>直接交给 Projection W4A2 kernel"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L
```

## 3. CTA 与 warp 分工

ViT-B 的固定 attention 几何为：

```text
tokens           = 197
tokens_padded    = 208
heads            = 12
head_dimension   = 64
row_tile         = 16
```

一个 CTA 负责一个 head 的 16 个 token 行，因此一个 block 的 AA kernel grid 为：

$$
12\ \text{heads}\times\frac{208}{16}\ \text{row tiles}
=156\ \text{CTAs}.
$$

每个 CTA 使用 8 个 warp：

| 阶段 | warp 分工 |
|---|---|
| QK | 8 个 warp 共同处理 13 个 $16\times16$ column tile |
| AV | 前 4 个 warp 分别处理四个 $16\times16$ 输出 tile |
| after-attention epilogue | 8 个 warp 共同处理 $16\times64$ 神经元状态和打包 |

当前 kernel 使用 256 threads、48 registers/thread、12,032 B shared memory，且没有
local-memory spill。

## 4. 阶段一：QK 与 Attention ST-BIF

每个 CTA 首先计算 16 个 query token 与全部 208 个 padded key token 的相关性：

$$
S_t=Q_tK_t^{\mathsf T}.
$$

具体数据类型为：

| 数据 | 类型 |
|---|---|
| `Q_state` | INT8 |
| `K_state` | INT8 |
| Tensor Core accumulator | INT32 |
| `score` | INT32，仅调试路径需要写回 |

QK 计算后不执行浮点 softmax。kernel 使用预计算的 exact integer cutoff，直接对每个
score 执行 attention ST-BIF 判断，并更新累计 attention tracer：

$$
A_t=A_{t-1}+\operatorname{spike}(S_t,A_{t-1}).
$$

当前 attention tracer 的取值范围是：

$$
A_t\in\{0,1,2\}.
$$

更新后的 `attention_state` 同时写到两个位置：

1. 写入 global memory，作为下一个 timestep 的持久状态；
2. 写入 CTA shared-memory `a_tile`，供紧接着的 AV Tensor Core 计算使用。

生产路径不写出完整 `score` 和临时 `attention_frame`，从而减少中间显存流量。

## 5. 阶段二：AV 矩阵乘

在 QK 和 attention ST-BIF 完成后，CTA 执行一次同步，保证完整的 shared A tile 对所有
AV warp 可见。

随后计算：

$$
Y_t=A_tV_t.
$$

矩阵尺寸为：

$$
[16\times208]\times[208\times64]
\rightarrow[16\times64].
$$

其中：

| 数据 | 类型 |
|---|---|
| shared `A_t` | INT8 |
| global `V_state` | INT8 |
| Tensor Core accumulator | INT32 |
| `AV_current` | INT32 |

64 个输出 channel 被拆成四个 N16 tile，由 4 个 warp 分别计算。结果暂存在 shared-memory
`c_tiles`，随后由全部 8 个 warp 执行 after-attention epilogue。

## 6. 阶段三：AV 增量与 After-Attention ST-BIF

`AV_current` 是截至当前 timestep 的累计结果。为了得到本 timestep 的新增输入，需要读取
上一个 timestep 保存的 `previous_AV`：

$$
\Delta Y_t=Y_t-Y_{t-1}.
$$

随后立即更新持久状态：

$$
Y_{t-1}\leftarrow Y_t.
$$

after-attention 的输入为：

$$
x_t=\Delta Y_t\cdot s+b_t,
$$

其中 $s$ 是 `output_scale`，$b_t$ 是当前 timestep 的 allocated attention bias。
threshold 的倒数已经在 host 侧预计算，因此 kernel 使用乘法完成归一化：

$$
u_t=u_{t-1}+x_t\cdot\operatorname{reciprocal}(\theta).
$$

ST-BIF 发放规则为：

$$
z_t=
\begin{cases}
+1, & u_t\ge1\ \land\ tracer_t<q_{\max},\\
-1, & u_t<0\ \land\ tracer_t>q_{\min},\\
0, & \text{其他}.
\end{cases}
$$

状态更新为：

$$
u_{t+1}=u_t-z_t,
$$

$$
tracer_{t+1}=tracer_t+z_t.
$$

当前持久状态的数据类型为：

| 状态 | 类型 | 作用 |
|---|---|---|
| `previous_AV` | INT32 | 计算当前 timestep 的 AV delta |
| `after_attn_voltage` | FP16 | 保存未发放的剩余电压 |
| `after_attn_tracer` | INT8 | 保存累计发放状态 |

## 7. 阶段四：P/N bit-plane 打包

after-attention 的输出只有 $-1/0/+1$，因此不需要保存为普通 FP16 activation，而是拆成
两个 1-bit plane：

$$
P=\mathbb{1}[z_t>0],
$$

$$
N=\mathbb{1}[z_t<0].
$$

原始激活可由下面的关系恢复：

$$
z_t=P-N.
$$

warp 使用 `ballot` 将 32 个神经元的判断结果压缩为一个 `uint32`。每个 head 有 64 个
channel，因此输出两个 positive word 和两个 negative word；12 个 head 合起来覆盖 768 个
有效 channel。

这些 packed P/N bit-plane 直接作为下一层 W4A2 projection kernel 的 activation 输入，
不再经过独立的 activation pack kernel。

## 8. T1 与 Steady 路径的区别

T1 使用单独的 init-only 编译期实例。因为所有历史状态都已知为初始值，编译器能够删除：

- 旧 attention tracer 的 global load；
- `previous_AV` 的 global load；
- 旧 after-attention voltage 的 global load；
- 旧 after-attention tracer 的 global load；
- attention tracer 为零时不可能触发的 negative-spike 分支。

T1 仍然必须执行完整的 QK、attention ST-BIF、AV、after-attention ST-BIF、新状态写回和 P/N
pack。T2 及之后使用 steady 实例，读取并更新上一个 timestep 的全部持久状态。

## 9. 对应代码位置

- production mode 13 选择：[`deploy_runtime.py`](../deploy_runtime.py#L3813)
- production AA 调用：[`deploy_runtime.py`](../deploy_runtime.py#L3992)
- fused kernel 定义：[`imma_aa_kernel.cu`](../torch_extension/imma_aa_kernel.cu#L370)
- QK 和 attention ST-BIF：[`imma_aa_kernel.cu`](../torch_extension/imma_aa_kernel.cu#L443)
- AV Tensor Core：[`imma_aa_kernel.cu`](../torch_extension/imma_aa_kernel.cu#L664)
- after-attention epilogue：[`imma_aa_kernel.cu`](../torch_extension/imma_aa_kernel.cu#L697)
- P/N pack：[`imma_aa_kernel.cu`](../torch_extension/imma_aa_kernel.cu#L992)

## 10. S10.3 更新

本文件第 1--9 节描述 S10 的 INT8 mode 13 数据流。S10.3 保持相同数学和
ST-BIF/pack 语义，但让 fused QKV producer 直接生成 signed-INT4 Q/K/V，并
用原生 `m16n8k64.s4.s4.s32` 完成 QK/AV。新的 fragment-major operand、
lane-major recurrent state、register ping-pong pipeline、负优化轨迹和完整
benchmark 见 [`SNN_S10_3_INT4_AA_OPTIMIZATION_ZH.md`](SNN_S10_3_INT4_AA_OPTIMIZATION_ZH.md)。
