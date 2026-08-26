# S7.3：SNN 分类头尾部融合优化

## 1. 结论

S7.3 以 S7.2 为严格基线，只优化 transformer blocks 之后的分类头尾部，不修改 QKV、projection、FC1、FC2、AA 或神经元语义。

本轮实现和验证了三个优化：

1. 将 `final residual add + non-CLS token mean + fc_norm DyHT/ST-BIF` 合成一个 CUDA kernel；
2. 将 cumulative-logit 的 T1 copy / T2-T8 FP16 add 合并到 Device-Tail top-2 决策 kernel；
3. 实现 `head GEMV + bias + cumulative logits` 自定义融合候选并完成同进程 A/B。

最终默认 S7.3 启用优化 1 和优化 2。优化 3 虽然更快，但不能保持逐元素 logits 完全相同，因此只保留为显式实验开关 `custom_gemv`。

在 RTX 4090、同一 checkpoint、1000 张 ImageNet 验证图像上，默认 S7.3 得到：

- T1：`0.480824 ms -> 0.478946 ms`，减少 `1.878 us`；
- T8：`4.497487 ms -> 4.468548 ms`，减少 `28.938 us`；
- T1-T8 所有累计 logits 与 S7.2 逐元素相同；
- T1-T8 prediction agreement 均为 `100%`；
- T8 Top-1 均为 `78.0%`（1000 张子集）。

结果文件：

- `results/snn_s7_2_s7_3_final_imagenet1k_gpu0_20260811.json`
- `results/snn_s7_3_head_ab_gpu0_20260811.json`
- `results/profiles/snn_s7_2_t1_for_s73_gpu0.json`
- `results/profiles/snn_s7_3_t1_gpu1.json`

## 2. S7.2 原始尾部

S7.2 每个 timestep 的 blocks 输出是两个未相加的 FP16 residual stream。原路径依次执行：

```text
residual stream + branch stream
    -> [B,197,768] FP16
    -> 去掉 CLS，沿 196 个 image token 求 mean
    -> [B,768] FP16
    -> fc_norm canonical DyHT/ST-BIF endpoint
    -> [B,768] FP16 spike
    -> FP16 classifier GEMV 768 -> 1000
    -> delta logits
    -> cumulative-logit copy/add
    -> top-2 margin / Device-Tail decision
```

其中以下操作是独立 CUDA launch：

- 最终 residual add；
- token mean reduction；
- fc_norm endpoint；
- head GEMV；
- cumulative-logit copy 或 add；
- top-2 margin decision。

## 3. 优化一：residual + mean + fc_norm 融合

### 3.1 新 kernel 做什么

新 kernel 为：

```text
dyht_endpoint_residual_mean_stbif_kernel_fp16
```

每个线程负责一个 `(batch, channel)`，并严格执行：

1. 跳过 token 0，即 CLS token；
2. 对每个 token 先执行一次 FP16 residual add；
3. 按 token 顺序使用 FP32 register 累加 196 个 FP16 结果；
4. 除以 196 后只舍入一次到 FP16；
5. 在 register 中更新 fc_norm 的 FP16 cumulative input；
6. 用 FP32 register 计算 canonical endpoint；
7. 更新 INT8 tracer 并写出 FP16 spike。

其数值顺序可写为：

$$
m_{t,c}=\operatorname{FP16}\left(
\frac{1}{196}\sum_{n=1}^{196}
\operatorname{FP16}(r_{t,n,c}+b_{t,n,c})
\right)
$$

$$
X_{t,c}=\operatorname{FP16}(X_{t-1,c}+m_{t,c})
$$

$$
e_{t,c}=s_c X_{t,c}+\beta_{t,c}-T_{t-1,c}
$$

$$
z_{t,c}=
\begin{cases}
+1,&e_{t,c}\ge 1\ \land\ T_{t-1,c}<q_{\max}\\
-1,&e_{t,c}<0\ \land\ T_{t-1,c}>q_{\min}\\
0,&\text{otherwise}
\end{cases}
$$

$$
T_{t,c}=T_{t-1,c}+z_{t,c}
$$

### 3.2 为什么能减少访存

对生产形状 `[1,197,768]`，仅计算 endpoint 之前的张量流量：

S7.2：

$$
2\times197\times768\times2
+197\times768\times2
+196\times768\times2
+768\times2
=1,210,368\ \text{bytes}
$$

依次对应 residual 两路读取、residual 输出写回、mean 输入读取和 mean 输出写回。

S7.3：

$$
2\times196\times768\times2
=602,112\ \text{bytes}
$$

pooled value 直接留在 register 中进入 endpoint，不写入再读回 global memory。因此每 timestep 在 endpoint 之前减少：

$$
1,210,368-602,112=608,256\ \text{bytes}
$$

同时删除两个独立 launch：final residual add 和 token mean；原 fc_norm endpoint launch 被融合 kernel 替代。

### 3.3 T1 kernel profile

S7.2 原路径的相关 kernel 时间为：

| 部件 | 时间 |
|---|---:|
| 被删除的 final residual add（由两次 vector add 的差值估计） | `1.248 us` |
| token mean | `4.646 us` |
| fc_norm endpoint | `3.535 us` |
| 合计 | `9.429 us` |

S7.3 融合 kernel：

| 部件 | 时间 |
|---|---:|
| fused residual + mean + endpoint | `6.820 us` |
| 局部净减少 | `2.609 us` |

这里的 profile 来自两个固定 T1 CUDA Graph。整网 wall time 的单次差值更容易受 GPU 时钟和测量波动影响，因此正式结论使用同进程多轮 wall-time 结果。

### 3.4 等价性

专用单元测试在 8 个 timestep 上逐项比较：

- FP16 cumulative input；
- INT8 tracer；
- FP16 spike。

三者均逐元素完全相同。整网 1000 张测试中的累计 logits 也全部完全相同。

## 4. 优化二：cumulative logits 合并到 Device-Tail 决策

### 4.1 S7.2

S7.2 每个 Device-Tail 子图先生成 delta logits，然后：

```text
T1: delta_logits -> D2D copy -> cumulative_logits
T2+: previous_logits + delta_logits -> cumulative_logits
cumulative_logits -> top-2 scan -> margin decision
```

### 4.2 S7.3

S7.3 的 top-2 kernel 在读取 1000 个 delta logits 时同步完成累计：

$$
L_{1,j}=\Delta L_{1,j}
$$

$$
L_{t,j}=\operatorname{FP16}(L_{t-1,j}+\Delta L_{t,j}),\quad t>1
$$

然后把已经舍入到 FP16 的 `L[t,j]` 写入 cumulative buffer，并使用同一个 FP16 value 参与 top-2 reduction。

因此：

- T1 删除一次独立 D2D copy；
- T2-T8 每步删除一次独立 FP16 add；
- cumulative logit 的 FP16 舍入点不变；
- top-2 比较读取的值不变；
- 没有增加 host polling，也没有取消 Device Graph Tail Launch。

CUDA Graph node inventory 也验证了实际删除，而不是仅在 Python 层隐藏：

| timestep 子图 | S7.2 | S7.3 | 减少来源 |
|---|---|---|---|
| T1 | 107 kernel + 2 memcpy | 105 kernel + 1 memcpy | residual/mean 两个净 kernel + logit copy |
| T2 | 104 kernel | 101 kernel | residual/mean 两个净 kernel + cumulative add |
| T3-T8（每个） | 102 kernel | 99 kernel | residual/mean 两个净 kernel + cumulative add |

测试使用一个 S7.3 toy CUDA Graph 强制执行 T1-T8，并与原 fixed-horizon cumulative logits 比较，所有 timestep 均逐元素相同。

## 5. 优化三：head GEMV 融合候选

### 5.1 实现

候选 kernel 为：

```text
fused_head_gemv_accumulate_kernel_fp16
```

生产形状为 `768 -> 1000`，实现采用：

- 一个 warp 计算一个 output class；
- 一个 CTA 包含 8 个 warp；
- warp 内沿 K=768 做 FP32 FMA 和 shuffle reduction；
- lane 0 加 FP16 bias；
- GEMV 结果舍入到 FP16；
- 同一 kernel 完成 cumulative-logit FP16 add。

可通过以下开关复现：

```bash
--s73-head-accumulation custom_gemv
```

默认严格路径为：

```bash
--s73-head-accumulation decision
```

### 5.2 单算子结果

随机 `[1,768] x [1000,768]` FP16 测试：

| 路径 | 延迟 |
|---|---:|
| `F.linear` | `7.144 us` |
| `F.linear + cumulative add` | `11.719 us` |
| custom fused GEMV | `3.033 us` |

这是非 CUDA Graph 的单算子调用结果，只用于判断候选是否值得进入整网 A/B，不能直接与端到端 graph wall time相加。

### 5.3 同进程整网 A/B

| T | decision 默认路径 | custom GEMV | custom 额外减少 | 最大 logit 误差 |
|---:|---:|---:|---:|---:|
| 1 | 0.476598 ms | 0.476203 ms | 0.396 us | 0.0002441 |
| 2 | 1.031424 ms | 1.029562 ms | 1.862 us | 0.0004883 |
| 3 | 1.606246 ms | 1.601919 ms | 4.326 us | 0.0004883 |
| 4 | 2.179704 ms | 2.175288 ms | 4.416 us | 0.0004883 |
| 5 | 2.752874 ms | 2.746579 ms | 6.295 us | 0.0004883 |
| 6 | 3.326833 ms | 3.319948 ms | 6.885 us | 0.0004883 |
| 7 | 3.900598 ms | 3.891715 ms | 8.883 us | 0.0004883 |
| 8 | 4.475530 ms | 4.464729 ms | 10.802 us | 0.0004883 |

1000 张图上 custom GEMV 的 T1-T8 Top-1 和 prediction 均与 S7.2 相同，但最大累计 logit 误差在 T8 达到 `0.00390625`。

误差来源不是 FP16 cumulative add，而是自定义 warp reduction 与 cuBLAS GEMV 的 FP32 reduction tree 不同。两者都合法，但不逐元素相同。

### 5.4 最终选择

本项目当前把逐元素 logits 等价作为默认部署路径的验收条件。因此：

- `decision`：作为 S7.3 默认；
- `custom_gemv`：代码保留、结果保留，但不进入默认 S7.3。

若后续论文实验只要求 Top-1 不变而不要求 bit-exact，可以单独把 custom GEMV 定义为 relaxed 数值协议，不能与默认 S7.3 混写。

## 6. 正式 T1-T8 结果

协议：RTX 4090、batch=1、Device-Tail CUDA Graph、staged input 不计时、每点 100 轮、1000 张 ImageNet 子集做精度和 logits 对比。

| T | S7.2 | S7.3 默认 | 减少 | 加速倍数 | 延迟下降 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.480824 ms | 0.478946 ms | 1.878 us | 1.0039x | 0.391% |
| 2 | 1.037402 ms | 1.030697 ms | 6.705 us | 1.0065x | 0.646% |
| 3 | 1.614636 ms | 1.604576 ms | 10.060 us | 1.0063x | 0.623% |
| 4 | 2.192396 ms | 2.176067 ms | 16.329 us | 1.0075x | 0.745% |
| 5 | 2.769084 ms | 2.748879 ms | 20.205 us | 1.0074x | 0.730% |
| 6 | 3.344782 ms | 3.320900 ms | 23.881 us | 1.0072x | 0.714% |
| 7 | 3.922196 ms | 3.895605 ms | 26.591 us | 1.0068x | 0.678% |
| 8 | 4.497487 ms | 4.468548 ms | 28.938 us | 1.0065x | 0.643% |

精度曲线：

| T | S7.2 Top-1 | S7.3 Top-1 | prediction agreement | 最大 logit 误差 |
|---:|---:|---:|---:|---:|
| 1 | 70.5% | 70.5% | 100% | 0 |
| 2 | 75.0% | 75.0% | 100% | 0 |
| 3 | 76.2% | 76.2% | 100% | 0 |
| 4 | 77.9% | 77.9% | 100% | 0 |
| 5 | 77.6% | 77.6% | 100% | 0 |
| 6 | 78.0% | 78.0% | 100% | 0 |
| 7 | 78.6% | 78.6% | 100% | 0 |
| 8 | 78.0% | 78.0% | 100% | 0 |

## 7. 实现位置

- `torch_extension/dyht_stbif_pack_kernel.cu`
  - fused residual/mean/endpoint kernel；
- `torch_extension/dyht_stbif_pack.py`
  - S7.3 state/workspace 验证和 Python API；
- `deploy_runtime.py`
  - S7.3 endpoint cache、固定地址 state 和 runtime contract；
- `scripts/eval_snn_timesteps.py`
  - S7.3 classifier-tail dispatch；
- `torch_extension/device_tail_graph_kernel.cu`
  - fused logit accumulation/decision 和 custom head GEMV；
- `cuda_graph_inference.py`
  - 两个 S7.3 Device-Tail capture 分支；
- `scripts/benchmark_snn_s7_3.py`
  - S7.2/S7.3 正式比较；
- `scripts/benchmark_snn_s7_3_head_ab.py`
  - decision/custom GEMV 同进程 A/B；
- `tests/test_dyht_stbif_pack.py`
  - 融合尾部逐元素等价测试；
- `tests/test_cuda_graph_inference.py`
  - Device-Tail fused accumulation T1-T8 等价测试。

## 8. 本轮出现的问题和处理

### 8.1 新 counter 未初始化

首次整网 smoke 在记录 `s73_classifier_tail_fused_calls` 时触发 `KeyError`。原因是 runtime 使用封闭 counter schema。修复方式是把新 counter 加入初始化表，而不是在 `_count` 中静默创建，保留了错误检测能力。

### 8.2 profile 首次没有启用完整 S7.2 contract

首次 profile 未传 `native_dyht_stbif/native_aa_output_pack/native_w4_fc1_stbif`，因此不是合法 S7.2/S7.3 配置。正式 profile 已使用与 benchmark 相同的完整 native contract 重跑。

### 8.3 custom GEMV 的 reduction tree 不同

custom GEMV 的性能收益为正，1000 张 Top-1 也不变，但它与 cuBLAS 的 FP32 reduction tree 不同，不能通过 bit-exact gate。因此没有为了更好看的延迟数字放宽默认协议。

## 9. 复现命令

默认严格 S7.3：

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s7_3.py \
  --device cuda:0 \
  --samples 1000 \
  --warmup 20 \
  --rounds 100 \
  --skip-early-exit \
  --s73-head-accumulation decision \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --output results/snn_s7_2_s7_3.json
```

head 候选同进程 A/B：

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  scripts/benchmark_snn_s7_3_head_ab.py \
  --device cuda:0 \
  --rounds 200 \
  --warmup 20 \
  --snn-checkpoint /path/to/checkpoint-best.pth \
  --output results/snn_s7_3_head_ab.json
```

测试：

```bash
PATH=/home/kang_you/anaconda3/envs/SNN/bin:/usr/local/cuda-12.4/bin:$PATH \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  bgemm_bench/tests/test_dyht_stbif_pack.py::test_s73_residual_mean_endpoint_is_bit_exact_to_three_kernel_tail \
  bgemm_bench/tests/test_cuda_graph_inference.py::test_s73_device_tail_fused_accumulation_matches_fixed_horizons
```
