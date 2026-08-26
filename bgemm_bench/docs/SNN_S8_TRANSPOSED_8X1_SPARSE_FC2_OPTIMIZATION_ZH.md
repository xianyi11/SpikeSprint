# SNN S8：INT32 CSR 8x1 稀疏 FC2 重写报告

## 1. 最终结论

S8 已按标准 CSR 语义重写完成，并通过端到端验证：

1. M 维 metadata 使用 `int32 row_ptr[M_group + 1]`；
2. 每个非零 8x1 block 只使用一个 `int32 entry`，其中同时编码
   `K_index`、`pos_mask` 和 `neg_mask`；
3. `pos_mask == 0 && neg_mask == 0` 的 block 不写入 CSR，也不会被 FC2
   从 CSR 读取；
4. CSR builder 不使用 atomic，不使用 cooperative grid barrier；
5. FC2 默认使用原生 INT4 Tensor Core 指令，不再使用 W4 bit-plane BMMA；
6. T1--T8 logits 与 S7.2 逐元素完全一致，1000 张 ImageNet top-1 完全一致。

最终性能结论需要分成两层看：

| 层级 | 结果 | 结论 |
|---|---:|---|
| CSR 重写阶段 builder micro | `2.486 us` | 相比最初单 CTA 的 `16.815 us` 快 `6.76x` |
| CSR 重写阶段 consumer micro | `8.561 us` | gather 优化前的历史数据 |
| CSR 重写阶段合计 micro | `11.047 us` | gather 优化前的历史数据 |
| 优化后 T1 FC2 consumer | `90.717 us` | 原始 `119.126 us`，减少 `23.85%` |
| 优化后 T1 端到端 | `0.537003 ms` | 原始 CSR-S8 为 `0.561304 ms` |
| 优化后 T8 端到端 | `4.903486 ms` | 原始 CSR-S8 为 `5.067117 ms` |
| 对 S7.2 | T1 慢 `58.024 us` | 差距由原来的 `80.557 us` 明显缩小 |

因此，新 S8 已解决之前 CSR 数据结构和重复 compaction 的问题，但动态
稀疏 FC2 仍没有超过 S7.2 的 dense W4A2 强 baseline。现在的主要问题已经
不是 CSR builder，而是动态 K gather、S4 fragment 构造和 K64 padding。

## 2. CSR 的准确含义

### 2.1 M 不是逐 entry 保存

ViT-B FC2 activation 的 shape 是：

```text
M = 197 tokens
K = 3072 hidden channels
```

8x1 稀疏编码把相邻 8 个 token 合成一个 M group：

$$
G=\left\lceil\frac{197}{8}\right\rceil=25
$$

标准 CSR 使用：

```text
row_ptr [G + 1] = int32[26]
entries [capacity] = int32[25 * 3072]
```

第 g 个 M group 的有效 entry 区间是：

$$
\text{entries}[\text{row\_ptr}[g]:\text{row\_ptr}[g+1]]
$$

所以 M 信息由 `row_ptr` 区间隐式表达。没有必要在每个 entry 中重复保存
`M_index`，否则相同 M group 下数百个 entry 都会重复保存同一个整数。

这里 `row_ptr[g]` 是累计 entry offset，不是 M 的编号。因此其最大值可以
达到：

$$
G\times K=25\times3072=76800
$$

这正是 `row_ptr` 必须使用 `int32`，不能使用 `int8` 的原因。

### 2.2 一个 entry 的 32-bit ABI

每个 K 坐标最多对应 8 个 token。正、负 spike 分别用 8-bit mask 表示：

$$
P_k=\sum_{r=0}^{7}[a_{r,k}=+1]2^r
$$

$$
N_k=\sum_{r=0}^{7}[a_{r,k}=-1]2^r
$$

只有满足下式的 K 坐标才进入 CSR：

$$
P_k\lor N_k\ne0
$$

entry 布局是：

```text
bits  0..11 : K_index，范围 0..3071
bits 12..19 : positive mask P_k
bits 20..27 : negative mask N_k
bits 28..31 : reserved
```

因此没有独立的 K index、P mask、N mask 数组，也没有逐 entry 的 M index。
一个 4-byte load 就能取回 FC2 所需的全部动态 activation 信息。

## 3. 最终数据流

```text
fused FC1 W4A2 + ST-BIF
    -> 生成固定地址 K32 临时 segment
    -> 25-CTA INT32 CSR builder
    -> row_ptr[26] + compact entries[nnz]
    -> direct CSR S4 consumer
    -> mma.sync.m16n8k64.s4.s4
    -> FP16 scale / bias / output
```

部署时仍为固定 CUDA Graph 地址。`entries` 分配最坏情况 capacity，但只有
`row_ptr[25]` 之前的元素有效；无效 capacity 不会被 consumer 读取。

## 4. 为什么还保留 K32 临时 segment

fused FC1 的 grid 为多个 `M32 x N64` CTA。同一 M8 row 的 96 个 K32
segment 分布在不同 CTA 中。FC1 epilogue 产生某个 segment 时，其他 CTA
尚未完成，因而它不知道该 row 的最终 CSR 起点。

直接在 FC1 中写全局 CSR 会需要以下至少一种机制：

- 全局 atomic reservation，破坏 M/K 稳定顺序；
- cooperative grid barrier，限制 residency 并增加三次 grid sync；
- CTA 自旋等待，存在调度死锁风险；
- 每个 entry 重复保存 M，退化成 COO 而不是 CSR。

最终实现让 FC1 写确定地址的临时 segment：

```text
segment_counts  [25, 96]
segment_entries [25, 96, 32]
```

需要注意：`segment_entries` 虽然按最坏情况分配，但 FC1 只写
`pos_mask | neg_mask != 0` 的 entry。全零 block 不会产生 entry 写流量。

## 5. CSR builder 的实现

### 5.1 一行一个 CTA

最终 builder 启动 25 个 CTA，每个 CTA 独占一个 M8 row。第 g 行的绝对
起点可以直接由所有前序行的 segment count 求和：

$$
\text{row\_begin}_g=
\sum_{i=0}^{g-1}\sum_{s=0}^{95}\text{count}_{i,s}
$$

当前行的 entry 数为：

$$
\text{row\_nnz}_g=
\sum_{s=0}^{95}\text{count}_{g,s}
$$

于是：

$$
\text{row\_ptr}[g]=\text{row\_begin}_g
$$

$$
\text{row\_ptr}[25]=
\text{row\_begin}_{24}+\text{row\_nnz}_{24}
$$

各 CTA 写入的 CSR 区间互不重叠，因此不需要 atomic 或 grid-wide barrier。

### 5.2 为什么允许重复读取前序 count

第 g 个 CTA 会重新读取前 g 行的 count。总读取量约为：

$$
\frac{25\times24}{2}\times96\times4
=115200\ \text{bytes}
$$

这约为 112.5 KiB，而且不同 CTA 读取的是同一片只读 count 数据，可以被
L2 cache 复用。与 atomic chain、grid sync 或串行 copy 相比，这个小规模
冗余读取更便宜，实测也是所有方案中最快的。

### 5.3 使用的专用指令

builder 优先使用 GPU 原语，而不是通用扫描框架：

- `__reduce_add_sync`：在 SM80+ 映射为 `redux.sync.add.s32`；
- `__shfl_up_sync`：完成 warp 内 inclusive prefix scan；
- CTA shared memory：只保存当前 row 的 97 个 prefix 和 4 个 warp offset；
- 无 global atomic；
- 无 cooperative group；
- 无 host synchronization。

## 6. direct CSR INT4 consumer

### 6.1 删除的工作

旧 segmented-S4 consumer 的每个输出 CTA 都会重复执行：

1. 扫描 96 个 K32 count；
2. 计算 segment prefix；
3. 把 selected entry 压缩进 K64 page；
4. 两次 CTA synchronization。

每个 M8 row 有 6 个 N-direction CTA，因此同一 activation metadata 会被
重复处理 6 次。新 consumer 直接读取：

```text
begin = row_ptr[m]
end   = row_ptr[m + 1]
```

并顺序读取 `entries[begin:end]`，删除了 consumer 内的 prefix scan 和
selected-slot compaction。

### 6.2 权重读取

W4 权重在模型初始化时预打包为 K-major INT4：

```text
[K, N/2] uint8
```

每个 selected K 使用一次 16-byte `uint4` vector load，读取连续 32 个
output channel 的 W4 权重。相比旧 BMMA bit-plane 路径，删除了：

- 4 个独立 W4 bit-plane；
- 32x32 butterfly transpose；
- 大量 warp shuffle；
- P/N 两套 BMMA accumulator。

### 6.3 Tensor Core 指令

activation 的 P/N mask 在寄存器中转换成 signed INT4：

```text
zero     -> 0x0
positive -> 0x1
negative -> 0xf
```

最终使用：

```text
mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
```

INT32 accumulator 再执行 FP16 scale、bias 和输出写回。

### 6.4 仍然存在的开销

CSR 只能让 selected K 连续存储，不能让它对应的权重行在 K 维连续。因此
以下成本仍然存在：

- 根据动态 `K_index` gather W4 row；
- 把 64 个不规则 W4 row 组装成 MMA A fragment；
- 从 P/N mask 生成 signed-S4 B fragment；
- 每个 row 的 entry 数向 K64 上取整；
- 固定的 FP16 output epilogue。

这些是新 S8 没有超过 S7.2 的主要原因。

## 7. CSR builder 优化轨迹

测试 shape 为 `M=197, N=768, K=3072`，随机 scalar nonzero probability
为 `1.2%`，对应 8x1 active fraction 为 `9.0716%`、`nnz=6967`。

| 方案 | builder 时间 | 结果 |
|---|---:|---|
| 单 CTA，128 threads，串行 scatter | `16.815 us` | 串行度过高 |
| 单 CTA，1024 threads，thread-owned scatter | `5.702 us` | 明显改善 |
| CUB BlockScan，512 x 5 items | `8.070 us` | scan/transpose 开销过大 |
| CUB BlockScan，1024 x 3 items | `7.249 us` | 仍慢于手写 scan |
| 单 CTA，warp-per-segment scatter | `11.968 us` | 循环次数和空 lane 过多 |
| **25 CTA，独立绝对 offset + redux.sync** | **`2.486 us`** | 最终选择 |

最终方案相对初始方案：

$$
\text{speedup}=\frac{16.815}{2.486}=6.76\times
$$

## 8. 单层 FC2 microbenchmark

同一进程中每轮先执行旧 segmented-S4，再执行新 CSR-S4；warmup 20 次，
torch profiler 记录 200 次，输出逐元素一致。

| 部分 | 时间 |
|---|---:|
| 旧 segmented-S4 consumer | `11.211 us` |
| 新 CSR builder | `2.486 us` |
| 新 direct CSR-S4 consumer | `8.561 us` |
| 新 builder + consumer | `11.047 us` |

只看 consumer：

$$
1-\frac{8.561}{11.211}=23.64\%
$$

计入 CSR builder 后：

$$
1-\frac{11.047}{11.211}=1.47\%
$$

这说明真实 CSR 确实消除了 consumer 的重复 metadata 工作，但 builder
仍会吃掉大部分收益。

原始记录：

- `results/snn_s8_csr_fc2_microprofile_gpu0_20260808.json`

## 9. Gather 与 shared-fragment 优化

### 9.1 实现方法

原始 kernel 中，一个 warp 固定负责 N32，32 个 lane 分别读取 32 个动态 K
坐标。每个 lane 的 `uint4` 虽然是连续 16-byte load，但整个 warp 访问的是
32 个离散 K row，不能形成理想的合并访存。

优化后，一个 CTA 的 128 个 thread 共同处理一个 K64 x N128 page。thread
按照 `(selected_K_slot, N32_chunk)` 映射，因此连续 4 个 lane 为同一个 K
读取连续的 64-byte N 区间。尾部无效 K64 slot 使用 predicated load，不再
读取 `K=0` 权重。

第二个优化是 shared-memory swizzle。权重临时布局由逻辑上的
`[output_warp][K_slot][component]` 改为：

```text
[component][K_slot][swizzled_output_warp]
```

其中：

$$
\text{swizzled\_warp}=
(\text{output\_warp}+\lfloor\text{K\_slot}/8\rfloor)\bmod4
$$

这样 cooperative store 的 32 个 lane 分布到不同 shared-memory bank；后续
weight-fragment 构造中，四个不同 K8 group 的读取也落在不同 bank，并继续
保留相同地址的 8-lane broadcast。

### 9.2 优化轨迹

固定相同 T1 输入、100 次 replay。`warp` 和最终 `cta_swizzle` 各交替复测
三轮，表中使用三轮 median；中间候选为单轮定位数据。

| gather 方案 | consumer | FC2 含 builder | T1 event | 结论 |
|---|---:|---:|---:|---|
| 原始 warp gather | `119.326 us` | `154.289 us` | `542.720 us` | baseline |
| 仅 predicated tail | `119.467 us` | `154.383 us` | `541.696 us` | 分支抵消节省，负优化 |
| CTA cooperative gather | `110.005 us` | `144.219 us` | `536.576 us` | gather 改善，但 shared read 变慢 |
| **CTA gather + shared swizzle** | **`90.750 us`** | **`125.650 us`** | **`514.048 us`** | **最终默认** |

单层合成输入 `M=197, N=768, K=3072`、scalar density `1.2%`、
`active_entries=6931` 的独立 CUDA-event microbenchmark 中，builder + consumer
也从 `24.576 us` 降到 `21.504 us`，减少 `12.50%`，所有模式输出 bit-exact。

最终相对原始 warp gather：

| 指标 | 减少 | 加速/降幅 |
|---|---:|---:|
| FC2 consumer | `28.576 us` | `23.95%`，`1.315x` |
| FC2 builder + consumer | `28.639 us` | `18.56%`，`1.228x` |
| 所有 kernel | `29.118 us` | `5.43%` |
| T1 CUDA event | `28.672 us` | `5.28%` |

### 9.3 优化后 FC2 latency breakdown

最终 production consumer 没有计时插桩。下表使用 diagnostic `clock64()`
得到阶段比例，再按未插桩 production consumer 的 `90.717 us` 分摊；诊断
输出与 production 输出逐元素一致。

| 阶段 | 12 层时间 | 每层平均 | 占完整 FC2 |
|---|---:|---:|---:|
| CSR builder | `35.024 us` | `2.919 us` | `27.85%` |
| CSR metadata + entry load + CTA sync | `12.963 us` | `1.080 us` | `10.31%` |
| cooperative W4 `uint4` gather + shared store | `41.510 us` | `3.459 us` | `33.01%` |
| P/N 到 signed-S4 activation fragment | `6.548 us` | `0.546 us` | `5.21%` |
| swizzled shared W4 到 weight fragment | `20.661 us` | `1.722 us` | `16.43%` |
| INT4 Tensor Core MMA + tile sync | `2.156 us` | `0.180 us` | `1.71%` |
| FP16 scale + bias + store | `6.879 us` | `0.573 us` | `5.47%` |
| **FC2 合计** | **`125.742 us`** | **`10.478 us`** | **`100%`** |

阶段 A/B 表明：

| 阶段 | 原始 | 优化后 | 变化 |
|---|---:|---:|---:|
| dynamic gather | `50.205 us` | `41.510 us` | `-17.32%` |
| weight fragment build | `37.349 us` | `20.661 us` | `-44.68%` |
| 两项合计 | `87.554 us` | `62.171 us` | `-29.00%` |

### 9.4 优化后 T1 整网 breakdown

固定样本 `source_index=41689` 的最终 CUDA-event median 为 `514.048 us`，
CUDA kernel 合计 `506.349 us`。

| 整网部分 | T1 时间 | 占 kernel 总时间 |
|---|---:|---:|
| S8 FC2：builder + consumer | `125.742 us` | `24.83%` |
| fused FC1 + ST-BIF + producer | `93.066 us` | `18.38%` |
| AA / after-attention | `73.192 us` | `14.46%` |
| DyHT endpoint + ST-BIF + pack | `59.435 us` | `11.74%` |
| QKV W4A2 linear | `56.951 us` | `11.25%` |
| projection W4A2 linear | `36.444 us` | `7.20%` |
| QKV ST-BIF state update | `27.185 us` | `5.37%` |
| patch embedding | `7.875 us` | `1.56%` |
| head/mean/argmax | `11.703 us` | `2.31%` |
| 其余 add/reset/copy/cat | `14.757 us` | `2.91%` |
| **所有 CUDA kernel** | **`506.349 us`** | **`100%`** |

相同协议的 S7.2 kernel 合计为 `454.628 us`。优化后的 S8 仍慢
`51.721 us`，其中 FC2 相对 S7.2 dense FC2 的差值为 `49.165 us`，解释了
约 `95.06%` 的剩余 kernel 差距。

原始记录：

- `results/profiles/snn_s8_gather_warp_t1_gpu0_20260808.json`
- `results/profiles/snn_s8_gather_cta_swizzle_t1_gpu0_20260808.json`
- `results/profiles/snn_s8_gather_optimized_final_t1_gpu0_20260808.json`

## 10. 端到端精度

完整 1000 张 ImageNet 验证结果：

| T | S7.2 top-1 | 新 S8 top-1 | 变化 |
|---:|---:|---:|---:|
| 1 | `70.5%` | `70.5%` | `0 pp` |
| 2 | `75.0%` | `75.0%` | `0 pp` |
| 3 | `76.2%` | `76.2%` | `0 pp` |
| 4 | `77.9%` | `77.9%` | `0 pp` |
| 5 | `77.6%` | `77.6%` | `0 pp` |
| 6 | `78.0%` | `78.0%` | `0 pp` |
| 7 | `78.6%` | `78.6%` | `0 pp` |
| 8 | `78.0%` | `78.0%` | `0 pp` |

每个 timestep 均满足：

```text
prediction agreement       = 1.0
maximum absolute logit err = 0
mean absolute logit err    = 0
```

因此 S8 的 CSR 重写没有改变 spike、state、DyHT、输出或 accuracy 语义。

## 11. 端到端 latency

协议：同一进程、同一 GPU、S7.2/S8 交替计时、Device-Tail CUDA Graph、
1000 张 accuracy、20 次 warmup、100 个 latency rounds。

| T | S7.2 median | gather 优化 S8 | 对 S7.2 差值 | 相对原始 CSR-S8 节省 |
|---:|---:|---:|---:|---:|
| 1 | `0.478980 ms` | `0.537003 ms` | `+58.024 us` | `24.301 us` |
| 2 | `1.042649 ms` | `1.161635 ms` | `+118.986 us` | `57.299 us` |
| 3 | `1.630014 ms` | `1.798706 ms` | `+168.692 us` | `78.809 us` |
| 4 | `2.219627 ms` | `2.435771 ms` | `+216.144 us` | `100.418 us` |
| 5 | `2.807688 ms` | `3.060338 ms` | `+252.650 us` | `118.033 us` |
| 6 | `3.393020 ms` | `3.677829 ms` | `+284.809 us` | `137.455 us` |
| 7 | `3.981407 ms` | `4.294202 ms` | `+312.796 us` | `151.595 us` |
| 8 | `4.567109 ms` | `4.903486 ms` | `+336.378 us` | `163.631 us` |

结果表明 cooperative gather 和 shared swizzle 对所有 timestep 都有效，且
收益随 timestep 累积；但动态 CSR-S8 仍未超过 S7.2 dense 强 baseline。

完整结果：

- `results/snn_s8_gather_optimized_final_imagenet1k_gpu0_20260808.json`

## 12. 为什么新 S8 仍慢于 S7.2

### 12.1 S7.2 baseline 已经很强

真实 T1 profile 中，S7.2 的 12 层 FC2 合计仅 `76.577 us`，平均：

$$
\frac{76.577}{12}=6.381\ \text{us/layer}
$$

S7.2 使用固定 K=3072、双 P/N accumulator、完全展开 W4 plane 和 K256
pipeline。它虽然计算 dense K，却没有任何动态 index、gather 或 fragment
重建。

### 12.2 8x1 union 会放大 block density

若单元素非零概率为 d，则 8x1 block 非零概率约为：

$$
d_{8\times1}=1-(1-d)^8
$$

所以 scalar sparsity 很高，不代表 8x1 block 同样稀疏。完整 benchmark
记录的 12 层聚合 active fraction 为：

| timestep | active 8x1 fraction |
|---:|---:|
| 1 | `9.186%` |
| 2 | `11.401%` |
| 3 | `8.982%` |
| 4 | `8.875%` |
| 5 | `6.830%` |
| 6 | `6.158%` |
| 7 | `5.501%` |
| 8 | `4.754%` |

不同 layer 的分布还不均匀，部分 row 需要多个 K64 page，造成 padding 和
CTA 尾效应。

### 12.3 稀疏省掉算术，但增加前端工作

S8 省掉大量零 activation 对应的 Tensor Core 运算，却新增：

- CSR builder launch；
- 动态 K index 解码；
- 不连续 K-major weight gather；
- S4 A/B fragment 构造；
- 每 row 的 K64 padding；
- 小 tile 下更明显的 synchronization 和尾效应。

在 RTX 4090 上，dense S7.2 的规则流水线足够快，因此少算的收益没有覆盖
动态前端成本。

## 13. 代码位置

| 内容 | 文件 |
|---|---|
| CSR builder、S4/BMMA consumer | `torch_extension/w4a2_sparse_fc2_kernel.cu` |
| fused FC1 K32 segment producer | `torch_extension/w5a1_bgemm_kernel.cu` |
| C++ binding | `torch_extension/w5a1_bgemm.cpp` |
| Python workspace/API | `torch_extension/native_w4_bgemm.py` |
| S8 runtime dispatch/metadata | `deploy_runtime.py` |
| benchmark harness | `scripts/benchmark_snn_s8.py` |
| kernel profiler | `scripts/profile_stepwise_cuda_graph.py` |
| correctness tests | `tests/test_native_w4.py` |
| deploy integration test | `tests/test_w4_fc1_deploy_integration.py` |

## 14. 复现命令

### 14.1 correctness

```bash
cd /home/kang_you/binary_neuron
TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0 \
/home/kang_you/anaconda3/envs/SNN/bin/python -m pytest -q \
  bgemm_bench/tests/test_native_w4.py::test_s8_transposed_8x1_slots_and_fc2_are_bit_exact \
  bgemm_bench/tests/test_native_w4.py::test_s8_csr_vit_b_specialization_is_bit_exact \
  bgemm_bench/tests/test_w4_fc1_deploy_integration.py::test_s8_runtime_fc1_slots_and_transposed_fc2_match_dense
```

### 14.2 端到端 benchmark

```bash
cd /home/kang_you/binary_neuron
TORCH_CUDA_ARCH_LIST=8.9 BGEMM_S8_FC2_KERNEL=s4 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/benchmark_snn_s8.py \
  --device cuda:0 \
  --samples 1000 --warmup 20 --rounds 100 --skip-early-exit \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --output bgemm_bench/results/snn_s8_gather_optimized_final_imagenet1k_gpu0_20260808.json
```

### 14.3 T1 profile

```bash
cd /home/kang_you/binary_neuron
TORCH_CUDA_ARCH_LIST=8.9 BGEMM_S8_FC2_KERNEL=s4 \
/home/kang_you/anaconda3/envs/SNN/bin/python \
  bgemm_bench/scripts/profile_stepwise_cuda_graph.py \
  --device cuda:0 --snn-opt-variant S8 --horizon 1 \
  --warmup 20 --timing-rounds 100 --replays 100 \
  --native-dyht-stbif --native-aa-output-pack --native-w4-fc1-stbif \
  --snn-checkpoint /home/kang_you/AsyncT/outputs/accuracy_first/biasallocation_noschedule_t1_refine_i4000_blr2e-5/noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_NormTypedyht/checkpoint-best.pth \
  --output bgemm_bench/results/profiles/snn_s8_gather_optimized_final_t1_gpu0_20260808.json
```

## 15. 后续优化门禁

优化后 CSR builder 占 FC2 的 `27.85%`，cooperative gather 占 `33.01%`，
weight-fragment build 占 `16.43%`。下一步优先级应为：

1. 让离线权重布局直接匹配 selected-K S4 fragment，继续降低 gather；
2. 研究多个 M8 row 合并，在可控 union density 下恢复 M32 权重复用；
3. 减少 K64 padding，研究 K32 或 tail-specialized consumer；
4. 评估 producer 到 CSR builder 的更低成本连接，但不能引入 atomic 或
   grid-wide barrier；
5. 按真实逐层 density 做静态 hybrid dispatch：稀疏层走 CSR，较密层走
   S7.2 dense K256；
6. 任何新方案都必须同时满足 bit-exact、T1--T8 accuracy、单层 FC2 和
   端到端四个门禁。

当前 consumer 已从约 `9.94 us/layer` 降到 `7.56 us/layer`。在它进一步
下降到约 `3 us/layer` 以前，S8 不应替换 S7.2 作为
正式最快 baseline。

三个剩余主瓶颈的分阶段实现方案、收益上限和验证门禁见：

- `docs/SNN_S8_SPARSE_FORMAT_CSR_FRAGMENT_OPTIMIZATION_PLAN_ZH.md`
