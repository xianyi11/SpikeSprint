# LoCC 验证与无损稀疏加速边界

更新日期：2026-07-23  
范围：level-6 W4A2 QANN-to-SNN 转换、ST-BIF、DyHT、softmax-free
attention、终态 temporal folding。本文不把固定 T 的近似输出当作平衡态。

## 1. 结论

当前转换网络在**精确实数算术**下具备 LoCC：

1. 每个 ST-BIF 更新严格保存输入 charge；
2. `DeltaLinear`、`DeltaConv2d`、残差、pooling 是线性的；
3. `DeltaDyHTQuant`、QK 和 AV 使用 endpoint delta，逐时间步求和恢复
   最终非线性输出；
4. 整个 forward graph 是 DAG，因此在输入停止并充分 drain 后有唯一终态。

但是，当前 FP32 executor **尚不能声称 bit-exact 的时序不变性或无损重排**。
同一数学总 charge 的不同加法顺序会在严格量化边界两侧产生约 `1e-6`
的差异，并改变离散 code。真实 W4 checkpoint 已找到这种反例。

因此当前决策是：

- 保留 A2 `{-1,0,+1}`，负 spike 不能删除；
- LoCC closed-form、temporal folding 和 DiffEncode 只作为验证/设计原型；
- 不把它们接入发布路径，直到整数/定点 canonical charge contract 完成；
- 固定 T1-T8 曲线与 terminal-equilibrium 结果必须分别报告。

## 2. 论文结论与适用条件

参考：

- [VISTREAM, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/You_VISTREAM_Improving_Computation_Efficiency_of_Visual_Streaming_Perception_via_Law-of-Charge-Conservation_CVPR_2025_paper.pdf)
- [VISTREAM supplementary](https://openaccess.thecvf.com/content/CVPR2025/supplemental/You_VISTREAM_Improving_Computation_CVPR_2025_supplemental.pdf)
- [Determinism in the Undetermined, arXiv:2603.15987](https://arxiv.org/abs/2603.15987)

归一化 ST-BIF 的当前更新是：

\[
H_t=V_{t-1}+\Delta x_t/\theta ,
\]

\[
s_t=
\begin{cases}
+1,&H_t\ge1,\ K_{t-1}<K_{\max},\\
-1,&H_t<0,\ K_{t-1}>K_{\min},\\
0,&\text{otherwise},
\end{cases}
\]

\[
V_t=H_t-s_t,\qquad K_t=K_{t-1}+s_t.
\]

所以每一步都有：

\[
\boxed{V_t+K_t=V_0+K_0+\sum_{\tau\le t}\Delta x_\tau/\theta}.
\]

在 `V0=0.5, K0=0` 且充分 drain 后：

\[
\boxed{
K^*=\operatorname{clip}
\left(\left\lfloor0.5+\sum_t\Delta x_t/\theta\right\rfloor,
K_{\min},K_{\max}\right)
}.
\]

它与 checkpoint 的 `floor(x/theta + 0.5)` 完全相同。

LoCC 本身只是一条账本恒等式。终态唯一还要求：

- silent-set 对输入 charge 构成不交完备划分；
- 每个 spike 严格向 silence 前进，事件最终会执行；
- soft/subtractive reset，不丢 overshoot；
- 无 leak 或其他时间衰减；
- 输入 episode 有限，终态读取前充分 drain；
- synaptic filter 总 charge 归一化；
- interaction graph 是 DAG；循环图不在保证内。

## 3. 当前代码映射

| 论文对象 | 当前实现 | 合同 |
|---|---|---|
| ST-BIF | `spike_quan_layer.py:518`、native AW/QKV producer | `V+K` 局部守恒 |
| affine | `DeltaLinear` / `DeltaConv2d` | bias 在两步内完整实现 |
| nonlinear norm | `DeltaDyHTQuant` | `sum delta = DyHT(final)` |
| QK | `AttentionMulti` | `sum delta = Q_final K_final^T` |
| AV | `AttentionMulti1` | `sum delta = A_final V_final` |
| residual | `SNNBlock` | 线性 delta 相加 |
| readout | cumulative logits | `sum delta_logits` |

VISTREAM 的纯 affine+ST-BIF 网络定理不能未经说明直接覆盖 Transformer。
这里依赖上述逐算子 telescoping 证书扩展到 DyHT 和双线性 attention。

## 4. 已实现验证

新增 [`locc.py`](../locc.py) 和
[`tests/test_locc.py`](../tests/test_locc.py)，覆盖：

- signed `[-2,2]` 和 asymmetric `[0,2]`；
- 每一步 LoCC residual；
- permutation、chunking、idle insertion 后的终态一致；
- closed-form terminal decoder；
- 最坏 drain progress bound；
- 线性层时间折叠的整数严格等价；
- DyHT、QK、AV 的 endpoint telescoping。

真实 checkpoint 诊断由
[`validate_locc_checkpoint.py`](../scripts/validate_locc_checkpoint.py) 生成。它同时
记录 97 个 ST-BIF、QANN 逐量化器对账，以及 48 个 W4 Linear 的时间折叠统计。

```bash
CUDA_VISIBLE_DEVICES=6 \
/home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/validate_locc_checkpoint.py \
  --device cuda:0 \
  --source-index 33896 \
  --output-dir results/locc_validation/w4-source33896
```

保留 artifact：
[`results/locc_validation/w4-source33896`](../results/locc_validation/w4-source33896/)。

## 5. 真实 W4 结果

条件：RTX 4090、TF32 off、W4 maxabs compact checkpoint、ImageNet source
index `33896`。

| 检查 | analog | rate |
|---|---:|---:|
| 全网零-spike wave | 21 | 19 |
| T8 非静默量化器 | 56 / 97 | 59 / 97 |
| terminal local decoder mismatch | 0 | 0 |
| terminal LoCC residual max | `1.53e-5` | `1.91e-5` |
| terminal prediction | 684 | 684 |
| QANN prediction | 488 | 488 |
| terminal vs QANN max logit diff | 0.856362 | 0.856362 |

FP32 residual 全部位于按 dtype epsilon 和状态幅值计算的误差界内；这验证了
ST-BIF 更新的数值守恒。analog/rate terminal logits 最大差仅
`2.3841858e-6`，预测相同，但不 bit-exact。

首个 QANN/SNN 离散分歧是：

```text
quantizer       blocks.7.norm2.1
coordinate      [0, 27, 277]
threshold       3.6378262043
QANN input      1.8189138174
SNN charge      1.8189120293
QANN argument   x/theta + 0.5 = 1.0000002384
SNN argument    sum/theta + 0.5 = 0.9999997020
QANN/SNN code   1 / 0
```

随后 analog 和 rate 都有 35/97 个量化器出现终态 code 分歧。这不是 LoCC
方程错误，而是 FP32 非结合性跨越严格 floor 边界。给阈值添加 epsilon 会改变
模型语义，不是修复。

## 6. 时间折叠与稀疏性实测

在两个只读取 terminal output 的 barrier 之间，线性层允许：

\[
\sum_t W s_t=W\left(\sum_t s_t\right).
\]

`sum_t s_t` 是有界的小整数 code。正负事件可以严格抵消，净零
coordinate/tile 可以跳过。真实 analog 样本得到：

| horizon | W4 AW A2 事件 | 正负抵消 | logical BMMA plane-pair reduction |
|---|---:|---:|---:|
| T8 | 14,227,726 | 68.31% | 78.12% |
| terminal wave 21 | 17,944,791 | 74.71% | 91.67% |

plane-pair 数是基于数据所需 sign-magnitude plane 的逻辑工作量，不是 wall
time。更保守的固定实现可使用：

- 冷启动 terminal code `[-2,2]`：W4 x signed A3，或现有 P/N magnitude
  表示；
- 跨帧 endpoint delta `[-4,4]`：W4A4 two's-complement；
- 简单基线：一次 s8 IMMA，累加保持 int32。

关键负结论：折叠后的 endpoint **不是 tile-sparse**。

| folded terminal tile | exact empty fraction |
|---|---:|
| `128x512` | 0.0000% |
| `16x256` | 0.1832% |

所以 LoCC 确实消除了大量时间事件，但它没有在这个静态 ImageNet 样本上制造
可用的 coarse tile sparsity。正确方向是**减少时间维和 plane work**，不是继续
优化当前 coarse Tile Skip。Tile Skip 只有在 DiffEncode 视频 delta 或主动
deferred buffer 确实形成净零 tile 后才值得重新测。

## 7. 可保证终态的优化候选

| 优先级 | 优化 | 精确性边界 | 当前判断 |
|---|---|---|---|
| P0 | canonical integer/fixed-point charge | 所有 backend 同一 rounding、scale、bias 顺序 | 必须先完成 |
| P1 | GPU zero-output frontier | code 不变则不调度下游 | 同 timestep 也可无损 |
| P2 | device-side quiescence | 完整零-spike wave 后结束 | 当前 CPU 诊断已验证停止条件 |
| P2 | DiffEncode persistent state | bias/CLS/position 只冷启动注入 | 理论成立，当前 wrapper 未通过 |
| P3 | deferred exact-zero tile | charge 必须保留并最终 flush | 只适合真实视频 delta 再评估 |
| P3 | remaining-charge certificate | 剩余上下界落在同一量化 bin | 正确但界可能太松 |

`equilibrium jump` 和 temporal folding 只保留为终态验证工具，不属于 deploy
候选，因为产品必须逐 timestep 暴露输出。其局部 closed form 是维护 `r=V+K`：

\[
r'\leftarrow r+\Delta Q/\theta,\quad
K'=\operatorname{clip}(\lfloor r'\rfloor,K_{\min},K_{\max}),\quad
V'=r'-K'.
\]

只向下游传播 `delta K=K'-K`。这跳过逐个 tail spike，但只保 terminal
语义，不保原有中间 curve。

## 8. 不能做的优化

- 不能删除 A2 的负 spike；
- 不能按低 occupancy 丢掉非零 tile；
- 不能使用 2:4 pruning 并声称无损；
- 不能丢掉 saturated neuron 收到的 charge；
- 不能跨用户可观察的 timestep 合并后声称 T1-T8 不变；
- 不能把输入直接跨过 DyHT/QK/AV 求和，必须计算 nonlinear endpoint；
- 不能把 DAG 结论推广到 recurrent graph；
- 不能在 deferred queue 未 flush 时读取 terminal；
- 不能在当前 FP32 非 canonical executor 上承诺 bit-exact 重排。

## 9. 下一步

1. 定义 exported W4 integer QANN 为唯一 reference，AW/QKV 用 int32 charge，
   scale/bias/threshold 使用固定点或可证明的有理比较。
2. 为 DyHT、residual、QK/AV 定义同一 canonical arithmetic，并逐量化器
   bit-exact 对账。
3. 继续融合同一 timestep 内的 W4Ax/IMMA producer、残差、DyHT 和 ST-BIF，
   不读取未来输入、不合并状态转移。
4. 扩展为全网 current-step device work queue 和零输出 frontier，不在 hot
   loop D2H。
5. canonical gate 通过后，在 DAVIS 连续帧上实现真正的 no-reset DiffEncode，
   分别报告 cold-start、update、accuracy 和 wall time。
