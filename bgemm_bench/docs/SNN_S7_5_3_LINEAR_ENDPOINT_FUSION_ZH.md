# SNN S7.5.3：Projection/FC2 Linear + Residual + DyHT/ST-BIF + Pack 融合

## 1. 最终结论

S7.5.3 在 S7.5.2 上实现并正式启用两类融合：

1. 12 个 block 的 `projection + residual + norm2 DyHT/ST-BIF + pack`；
2. 前 11 个 block 的 `FC2 + residual + 下一 block norm1 DyHT/ST-BIF + pack`。

两项都覆盖 T1--T8，不按 block 或 timestep 做选择性调度。第 12 个 FC2 保留原路径，
因为它的输出进入 `fc_norm/classifier tail`，不存在“下一 block norm1”。

RTX 4090、Device-Tail CUDA Graph、batch size 1 的 1000 张 ImageNet 子集结果为：

| timestep | S7.5.2 | S7.5.3 | 节省 | latency 降幅 |
|---:|---:|---:|---:|---:|
| T1 | 0.451789 ms | 0.436185 ms | 15.605 us | 3.454% |
| T2 | 0.982921 ms | 0.948643 ms | 34.278 us | 3.487% |
| T3 | 1.531722 ms | 1.479139 ms | 52.582 us | 3.433% |
| T4 | 2.079555 ms | 2.009756 ms | 69.799 us | 3.356% |
| T5 | 2.630197 ms | 2.541158 ms | 89.039 us | 3.385% |
| T6 | 3.179853 ms | 3.072781 ms | 107.072 us | 3.367% |
| T7 | 3.727950 ms | 3.604779 ms | 123.171 us | 3.304% |
| T8 | 4.279229 ms | 4.137427 ms | 141.801 us | 3.314% |

T1--T8 的 logits 最大绝对误差全部为 0，预测一致率全部为 100%。两版的
1000 张 Top-1 曲线完全相同：

| timestep | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Top-1 | 70.5% | 75.0% | 76.2% | 77.9% | 77.6% | 78.0% | 78.6% | 78.0% |

正式机器可读结果为：

- `results/snn_s7_5_2_s7_5_3_final_gpu0_20260812.json`；
- `results/profiles/snn_s7_5_3_resource_audit_gpu0_20260812.json`。

## 2. 融合前后的数据流

### 2.1 Projection 边界

S7.5.2 的每个 block 执行：

```text
after-attention packed A2
  -> W4A2 projection
  -> dense FP16 projection_delta 写回 global address
  -> standalone residual + norm2 endpoint ST-BIF
  -> packed A2
  -> FC1
```

S7.5.3 改为：

```text
after-attention packed A2
  -> W4A2 projection mainloop
  -> shared FP16 projection tile
  -> residual + norm2 endpoint + tracer update
  -> packed A2
  -> FC1
```

projection 的矩阵形状保持：

$$
[197,768]\times[768,768]\rightarrow[197,768].
$$

### 2.2 FC2 跨 block 边界

S7.5.2 的 block $i$ 末尾执行：

```text
FC1 + ST-BIF + pack
  -> W4A2 FC2
  -> dense FP16 FC2_delta
  -> residual add
  -> 返回 block output

block i+1:
  -> standalone norm1 endpoint ST-BIF + pack
  -> QKV
```

S7.5.3 在 block $i$ 末尾只保留一个固定地址的 deferred descriptor：

```text
(residual_tensor, packed_FC1_activation, FC2_module, timestep)
```

进入 block $i+1$ 后立即执行：

```text
packed FC1 activation
  -> W4A2 FC2 mainloop
  -> shared FP16 FC2 tile
  -> previous residual + next block norm1 endpoint + tracer update
  -> packed A2
  -> next block QKV
```

FC2 的矩阵形状保持：

$$
[197,3072]\times[3072,768]\rightarrow[197,768].
$$

`DeferredFC2Boundary` 只在 Python graph capture 阶段建立依赖；CUDA Graph replay
不执行 Python，也没有跨 timestep 的 pending frame。每个 FC2 与下一 norm1 仍位于
同一个 timestep 子图和同一条 capture stream 中。

## 3. 数值语义

两个 fusion 共用同一套 endpoint kernel。首先完全复用 S7.5 的 W4A2 linear
整数累加和 FP16 epilogue：

$$
s_n=\mathrm{FP16}(s_A\times s_{W,n}),
$$

$$
y_{t,m,n}=\mathrm{FP16}
\left(\mathrm{FP16}(c_{t,m,n})\times s_n+b_{t,n}\right).
$$

随后以 FP16 顺序完成 residual 和累计输入：

$$
r'_{t,m,n}=\mathrm{FP16}(r_{t,m,n}+y_{t,m,n}),
$$

$$
C_{t,m,n}=\begin{cases}
r'_{t,m,n},&t=1,\\
\mathrm{FP16}(C_{t-1,m,n}+r'_{t,m,n}),&t>1.
\end{cases}
$$

DyHT 与 ST-BIF 已使用 S7 的 endpoint 形式，不重新计算差分 DyHT：

$$
e_{t,m,n}=\mathrm{FP32}
\left(\mathrm{FP16}(a_n)\times\mathrm{FP16}(C_{t,m,n})
+\mathrm{FP16}(d_{t,n})-q_{t-1,m,n}\right),
$$

$$
z_{t,m,n}=\begin{cases}
+1,&e_{t,m,n}\ge1\land q_{t-1,m,n}<q_{\max},\\
-1,&e_{t,m,n}<0\land q_{t-1,m,n}>q_{\min},\\
0,&\text{otherwise},
\end{cases}
$$

$$
q_{t,m,n}=q_{t-1,m,n}+z_{t,m,n}.
$$

其中 $C$、scale、bias、linear 输出和 residual buffer 都是 FP16，$q$ 是 INT8。
endpoint 比较仍在同一个 CUDA kernel 的 FP32 寄存器中执行，以保持与 S7.5.2
逐 bit 一致；它不是一个 FP32 tensor 或独立 FP32 operator。网络与 runtime 的
FP32 tensor 元素均为 0，仅 Device-Tail policy 保留 16 个 FP32 control 元素。

## 4. 复用的 S7.5 主循环

两类 fusion 都复用成熟的普通 linear 模板，而不是早期的 FP32 projection prototype：

- CTA 为 M32 x N64，256 threads；
- projection 固定 K768，即 2 个 K256 pipeline group；
- FC2 固定 K3072，即 6 个 K256 pipeline group；
- positive/negative 双 INT32 accumulator；
- W4 two's-complement 系数为 $1,2,4,-8$；
- 四个 weight plane 完全展开；
- A+/A- fragment 跨四个 weight plane 复用；
- global-to-shared 双 stage；
- transpose buffer 与 mainloop stage 生命周期覆盖。

一个 M32 x N64 x K256 stage 的逻辑大小为：

$$
32\times256\times2/8+64\times256\times4/8
=10\ \mathrm{KiB}.
$$

双 stage 共 20 KiB。FP16 transpose tile 为：

$$
32\times(64+8)\times2=4608\ \mathrm{B}.
$$

最终 endpoint 另需一个 M32 x N64 的 INT8 code tile：

$$
32\times64=2048\ \mathrm{B}.
$$

它放在 mainloop 已完成后的 shared stage 空闲区域，和 transpose tile 不重叠，
因此 kernel 的 dynamic shared launch 大小仍为 20 KiB。

## 5. 最终向量化 endpoint

最初实现让每个 lane 每次处理一个 channel，并在 8 次展开迭代中执行：

```text
load cumulative -> load tracer -> compute -> store -> ballot
```

这在 T1 不读取旧 state 时尚可，但 T2+ 形成很长的 state dependency chain。
最终版本改为每个 thread 处理连续四个 channel：

- 两个 `half2` 读取 linear tile；
- 两个 `half2` 读取 residual；
- 两个 `half2` 读取/写回 cumulative state；
- 一个 `char4` 读取/写回 INT8 tracer；
- 四个 endpoint 保持原 FP32 标量比较顺序；
- 一个 `char4` 将四个 code 写入 2 KiB shared code tile；
- CTA 同步后由 warp 连续读取 32 个 code，并用两次 ballot 直接生成 P/N fragment。

这个布局同时满足两点：state IO 是连续向量访问，P/N 的最终布局仍严格等于
`frag_off_A(row, word)` 定义的 fragment-major 格式。

## 6. 实际删除的工作

一个边界的 dense 输出元素数为：

$$
197\times768=151296.
$$

删除一次 FP16 linear store 和一次 standalone endpoint FP16 reload，逻辑 handoff 为：

$$
2\times151296\times2=605184\ \mathrm{B}.
$$

每 timestep 有 12 个 projection 和 11 个 FC2 边界：

$$
23\times605184=13919232\ \mathrm{B}
=13.274414\ \mathrm{MiB}.
$$

T8 累计：

$$
8\times13.274414=106.195312\ \mathrm{MiB}.
$$

这是被删除的 global-address/L2 handoff，不应直接写成 DRAM traffic。以下工作没有删除：

- W4 weight 和 packed A2 的主循环读取；
- W4A2 BMMA 数量；
- residual stream 的必要写回；
- FP16 cumulative state 和 INT8 tracer 的必要读取/写回；
- P/N packed fragment 写回。

CUDA Graph 每个 timestep 精确删除 23 个 kernel node：

| graph | S7.5.2 | S7.5.3 | 删除 |
|---|---:|---:|---:|
| T1 | 93 kernel + 1 memcpy | 70 kernel + 1 memcpy | 23 kernel |
| T2 | 89 kernel | 66 kernel | 23 kernel |
| T3--T8 | 87 kernel | 64 kernel | 23 kernel/step |

8-step capture counter 也严格吻合：projection 96 次、FC2-next-norm1 88 次，
共省略 184 次 standalone endpoint launch。

## 7. 优化轨迹与出现的问题

### 7.1 V0：标量 endpoint，负优化

第一版已经 bit-exact，并正确删除了 23 个节点，但完整 Device-Tail 路径从 T2 起
每增加一个 timestep 反而慢约 35--40 us；T8 曾慢约 267--281 us。

组件消融为：

| V0 组件 | T1 saved | T8 saved |
|---|---:|---:|
| projection-only | +1.332 us | -134.526 us |
| FC2-only | +0.005 us | -141.628 us |

这不是 Device-Tail 的固定开销。先用 T1 建立 state，再直接从 host replay
`graph[1]`，S7.5.2 与 V0 S7.5.3 分别为 0.576992 ms 和 0.619136 ms，
steady graph body 本身仍慢约 42.144 us。

根因是 standalone endpoint 使用轻量 CTA 和四路 state 预取，而 V0 把标量
state dependency chain 串在只有 84 个重 GEMM CTA 的尾部。

### 7.2 V1：四路预取，只修复一半

第二版仿照 standalone producer，先预取四组 cumulative/tracer，再统一计算。
它没有增加 spill，但完整 T8 仍慢 155.850 us：

| V1 组件 | T8 saved |
|---|---:|
| projection-only | -83.706 us |
| FC2-only | -84.292 us |

说明 memory-level parallelism 改善正确，但 scalar load/store 和 ballot 前的逐元素
处理仍然过重。

### 7.3 M16 备选：未纳入正式版本

曾评估用 M16 x N64 将 84 CTA 增为 156 CTA。现有成熟 K256 pipeline、S7.4
transpose alias 和 S7.5 A-fragment reuse 都以 M32 x N64 为静态合同；强行切到 M16
会同时丢掉三项已验证优化，并重复读取 weight tile。因此没有通过放宽静态断言来
制造一个不可公平比较的 M16 结果。

### 7.4 V2：half2/char4 + shared code，正式版本

最终版本把 state IO 向量化，并把 ballot 与 state update 分成两个 CTA phase。
组件消融转为正收益：

| V2 组件 | T1 saved | T2 saved | T8 saved |
|---|---:|---:|---:|
| projection-only | 10.416 us | 20.255 us | 80.361 us |
| FC2-only | 7.442 us | 16.204 us | 62.058 us |
| 两项同时启用 | 15.605 us | 34.278 us | 141.801 us |

反向 capture 顺序复测的 T1/T2/T8 分别节省 19.014/37.862/156.260 us，
方向和幅度一致，排除了 graph pool 与 capture 顺序偏差。

对应记录：

- `results/snn_s7_5_3_projection_only_ab.json`：V0 projection；
- `results/snn_s7_5_3_fc2_only_ab.json`：V0 FC2；
- `results/snn_s7_5_2_s7_5_3_prefetch_forward.json`：V1 完整；
- `results/snn_s7_5_3_projection_only_prefetch_ab.json`：V1 projection；
- `results/snn_s7_5_3_fc2_only_prefetch_ab.json`：V1 FC2；
- `results/snn_s7_5_3_projection_only_vectorized_ab.json`：V2 projection；
- `results/snn_s7_5_3_fc2_only_vectorized_ab.json`：V2 FC2；
- `results/snn_s7_5_2_s7_5_3_vectorized_reverse.json`：V2 反向 capture。

## 8. 资源审计

最终 `cuobjdump --dump-resource-usage` 结果：

| specialization | registers/thread | local | stack | dynamic shared | CTA/SM 资源可行性 |
|---|---:|---:|---:|---:|---:|
| projection K768 | 125 | 0 B | 0 B | 20 KiB | 2 |
| FC2 K3072 | 126 | 0 B | 0 B | 20 KiB | 2 |

FC2 的向量化版本反而从 V1 的 128 registers 降到 126；两条路径均无 spill，
也没有退化成 1 CTA/SM。

## 9. 正确性与运行时合同

测试 `tests/test_w4_endpoint_stbif_fused.py` 覆盖：

- K768 projection 和 K3072 FC2；
- T1--T8 init/steady state；
- FP16 residual output；
- FP16 cumulative state；
- INT8 tracer；
- P/N fragment 全量逐元素相等；
- poisoned workspace 的 padded row/column 必须归零。

正式 1000 张运行还验证：

- 所有 timestep logits `max_abs_error=0`；
- runtime counters replay 期间不变化；
- state/workspace tensor identity 不变化；
- native pending cache 在每次请求后为空；
- graph capture 后 cache sealed，无 allocation/cache miss；
- network FP32 tensor elements 为 0。

## 10. 开关与复现

正式 S7.5.3 同时启用：

```text
BGEMM_S7_5_3_FUSED_ENDPOINTS=1
BGEMM_S7_5_3_FUSE_PROJECTION=1
BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1=1
```

后两个开关只用于组件消融；正式版本必须都为 1。复现命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
scripts/benchmark_snn_s7_5_3.py \
  --device cuda:0 \
  --data /data/ImageNet/val \
  --samples 1000 \
  --warmup 50 \
  --rounds 200 \
  --skip-early-exit \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --output results/snn_s7_5_2_s7_5_3_final_gpu0_20260812.json
```

主要代码位置：

- `torch_extension/w5a1_bgemm_kernel.cu`：W4A2 + endpoint CUDA kernel；
- `torch_extension/native_w4_bgemm.py`：Python native wrapper；
- `deploy_runtime.py`：统一 projection/FC2 endpoint dispatch 与 state cache；
- `scripts/eval_snn_timesteps.py`：projection 路径和跨 block FC2 boundary；
- `scripts/benchmark_snn_s7_5_3.py`：正式 S7.5.2/S7.5.3 benchmark。
