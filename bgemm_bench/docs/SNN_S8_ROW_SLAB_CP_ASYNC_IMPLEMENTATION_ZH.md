# SNN S8：Producer 直写 Row-Slab 与 `cp.async` Gather 实现报告

## 1. 最终结论

本轮按 sparse-format/CSR/fragment 优化计划完成并保留了两项正优化：

1. `FC1 + ST-BIF` producer 直接写最终 M8 row-slab，production CUDA Graph
   不再启动独立 CSR builder；
2. FC2 使用 predicated `cp.async.ca.shared.global` 完成动态 INT4 weight
   gather 和 padding zero-fill。

同时完成了两项诊断：

- 加入逐层、逐 timestep 的 selected-K run、K64 occupancy 和 M32 union
  overlap 统计；
- 实现并实测 fragment-ready shared 候选，但因为动态 warp shuffle 成本过高，
  判定为负优化，没有设为默认路径。

固定同一张图片的 T1 CUDA-event profile 从 `0.512896 ms` 降为
`0.478208 ms`，减少：

$$
512.896-478.208=34.688\ \mathrm{us}
$$

相对下降：

$$
\frac{34.688}{512.896}=6.76\%
$$

新路径保持原来的 `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`，
没有改变权重、activation、accumulator 或 epilogue 的数值语义。

## 2. 最终数据流

优化前：

```text
FC1 + ST-BIF
  -> [M8, K32] segment count/entry
  -> 独立 CSR builder
  -> compact CSR
  -> FC2 dynamic W4 gather
  -> manual INT4 fragment build
  -> INT4 Tensor Core
```

优化后：

```text
FC1 + ST-BIF
  -> 每个 K64 producer warp 直接形成两个 K32 的 P/N mask
  -> 对所属 M8 row 一次 atomicAdd 预留连续区间
  -> 直接写 [M8, K] row-slab entry
  -> FC2 cp.async gather + predicated zero-fill
  -> 保留已验证的 manual INT4 fragment build
  -> INT4 Tensor Core
```

一个 entry 仍为 32 bit：

```text
bits  0..11 : K_index
bits 12..19 : positive_mask
bits 20..27 : negative_mask
bits 28..31 : reserved
```

M 位置由 row-slab 的行号隐式表示，因此没有额外保存 `M_index`。

## 3. 为什么不再需要 CSR builder

旧 producer 为每个 K32 segment 生成局部紧凑数组。不同 segment 的最终
offset 未知，所以要由 builder 做 prefix scan 和搬运。

新 producer 让同一 warp 同时处理相邻两个 K32 segment。lane 0 对所属 M8
row 执行一次：

$$
\mathrm{base}=\mathrm{atomicAdd}(\mathrm{row\_count},
\mathrm{nnz}_{K32,0}+\mathrm{nnz}_{K32,1})
$$

然后两个 segment 按各自 ballot rank 直接写入：

$$
\mathrm{row\_entries}[M8,\mathrm{base}+\mathrm{local\_offset}]
$$

不同 K64 CTA 的追加顺序可以变化，但每个 entry 的 K 和 P/N mask 不变。
FC2 做的是 INT32 整数累加，结果与 entry 的遍历顺序无关，因此保持 bit-exact。

### 3.1 Header 的无轮询复用协议

第一版 row-slab 使用 ready bit。每个 producer CTA 都先原子读取 header，
第一个 CTA 再用 CAS 清理旧 generation。这虽然正确，但 48 个 K64 CTA 会在
同一行 header 上产生额外竞争，FC1 producer 增加约 `18 us`。

最终 header 使用一个 `int32` 的两个 16-bit 半区：

```text
producer 执行期间：high16 = 上一轮统计，low16 = 当前 row nnz
consumer 完成后：  high16 = 本轮 row nnz，low16 = 0
```

consumer kernel 与下一次 producer kernel 在同一 CUDA stream 上严格有序，
所以 consumer 的一个指定 CTA 可以在退出前执行：

$$
\mathrm{header}=\mathrm{active\_count}\ll16
$$

下一次 producer 只对 low16 做 `atomicAdd`，不再读取 ready bit，也不需要 CAS
循环。high16 只供 graph 外的诊断读取，不进入计算。

## 4. `cp.async` Gather 如何实现

每个 selected K 对一个 N32 输出块需要读取 16 bytes packed INT4 weight。
现有 shared layout 按 4 个 32-bit component 分开并带 bank swizzle，不能用一条
连续 16-byte copy 直接写到四个离散目标地址。因此最终实现发出四条 4-byte：

```text
cp.async.ca.shared.global [shared_component_i], [global_row + 4*i], 4, valid_bytes
```

其中 `valid_bytes` 为 `4` 或 `0`。尾部 slot 无效时由 `cp.async` zero-fill，
删除显式 global load 分支和四次普通 shared store。一个 tile 的 copy 全部发出
后执行 `commit_group`、`wait_group 0` 和一次 CTA 同步。

这里使用 `.ca`，因为 PTX 对 `.cg` 的 `cp.async` 要求 16-byte copy，不能用于
当前 4-byte component 目标布局。

## 5. 优化轨迹与 T1 Breakdown

下表使用同一 GPU、同一图片、100 次 CUDA-event timing 和 100 次 profiler
replay。producer、builder 和 consumer 都是 12 层合计。

| 版本 | T1 event | kernel sum | FC1 producer | builder | FC2 consumer |
|---|---:|---:|---:|---:|---:|
| 原始 compact CSR | `512.896 us` | `504.464 us` | `93.153 us` | `35.117 us` | `90.016 us` |
| row-slab，保留 ready 轮询 | `498.560 us` | `491.011 us` | `111.060 us` | `0` | `92.713 us` |
| row-slab + `cp.async` | `490.496 us` | `483.416 us` | `111.539 us` | `0` | `84.296 us` |
| **最终：无轮询 row-slab + `cp.async`** | **`478.208 us`** | **`470.647 us`** | **`99.005 us`** | **`0`** | **`83.919 us`** |

最终相对原始 CSR 的组成变化为：

| 项目 | 变化 |
|---|---:|
| 删除 CSR builder | `-35.117 us` |
| producer 直写 row-slab 增量 | `+5.851 us` |
| FC2 consumer 改善 | `-6.096 us` |
| kernel sum 净变化 | `-33.817 us` |

最终 FC2 consumer 的 phase breakdown：

| 阶段 | 时间 | consumer 占比 |
|---|---:|---:|
| row metadata 和 entry load | `9.723 us` | `11.59%` |
| dynamic W4 `cp.async` gather | `35.596 us` | `42.42%` |
| P/N 到 signed-S4 activation fragment | `6.848 us` | `8.16%` |
| manual W4 fragment build | `22.416 us` | `26.71%` |
| INT4 Tensor Core MMA 和 tile sync | `2.261 us` | `2.69%` |
| FP16 scale/bias/store | `7.075 us` | `8.43%` |
| **合计** | **`83.919 us`** | **`100%`** |

## 6. Fragment-Ready 候选为什么没有保留

实验路径在 gather warp 内把动态 K8 x N8 INT4 子块用 `__shfl_sync` 转置，
shared memory 直接保存 MMA 寄存器顺序。它确实把 fragment build 从约
`22.1 us` 降到 `1.57 us`，但代价更大：

| 阶段 | `cp.async` 默认 | fragment-ready 实验 |
|---|---:|---:|
| gather | `35.96 us` | `63.28 us` |
| fragment build | `22.07 us` | `1.57 us` |
| MMA/tile sync | `2.24 us` | `4.89 us` |
| consumer 合计 | `84.30 us` | `95.14 us` |
| T1 event | `490.50 us` | `500.74 us` |

原因是每个动态 K8 block 需要多次跨 lane shuffle 和 shared store；fragment
成本只是从 consumer 后半段搬到了 gather 前半段。按照“gather + fragment
合计必须下降”的门禁，该路径被拒绝，仍可通过
`BGEMM_S8_GATHER_MODE=cta_fragment` 复现实验。

## 7. T1--T8 与精度

1000 张 ImageNet 快速门禁使用同一进程、同一 GPU、S7.2/S8 交替计时。

| timestep | S7.2 | 最终 S8 | S8-S7.2 | Top-1（两者相同） |
|---|---:|---:|---:|---:|
| T1 | `0.478540 ms` | `0.501199 ms` | `+22.659 us` | `70.5%` |
| T2 | `1.051586 ms` | `1.103955 ms` | `+52.369 us` | `75.0%` |
| T3 | `1.641222 ms` | `1.706601 ms` | `+65.379 us` | `76.2%` |
| T4 | `2.230108 ms` | `2.309522 ms` | `+79.415 us` | `77.9%` |
| T5 | `2.819118 ms` | `2.904812 ms` | `+85.694 us` | `77.6%` |
| T6 | `3.408114 ms` | `3.491128 ms` | `+83.014 us` | `78.0%` |
| T7 | `3.995572 ms` | `4.078902 ms` | `+83.330 us` | `78.6%` |
| T8 | `4.582975 ms` | `4.660131 ms` | `+77.156 us` | `78.0%` |

每个 timestep 都满足：

```text
maximum_absolute_logit_error = 0
mean_absolute_logit_error = 0
prediction_agreement = 100%
Top-1 change = 0 percentage point
```

S8 内部旧 CSR 与新默认格式的独立同卡固定-horizon结果为：

| horizon | 旧 CSR S8 | 新 S8 | 减少 |
|---|---:|---:|---:|
| T1 | `0.533511 ms` | `0.496486 ms` | `37.025 us` / `6.94%` |
| T8 | `4.943894 ms` | `4.671309 ms` | `272.585 us` / `5.51%` |

这组数据用于比较 S8 自身格式；正式 S7.2/S8 数字采用上面的 1000 张同进程
结果。最终 S8 已明显快于旧 S8，但仍未超过 S7.2，不能把两件事混为一谈。

## 8. 稀疏结构诊断与下一步判断

T1 全网络统计：

```text
active slots            = 84,176
K64 padded slots        = 94,208
padding fraction        = 10.65%
M32 union slots         = 47,313
M8 independent slots   = 84,176
union / independent     = 56.21%
```

T1--T8 的 M32 union ratio 为 `51.92%--60.10%`，说明相邻四个 M8 row 的
selected K 相关性很强，weight fragment 复用在数据上有潜力。但直接采用
M32 x N128 CTA 时，每层 grid 只有约：

$$
\left\lceil\frac{25}{4}\right\rceil\times6=42\ \mathrm{CTA}
$$

RTX 4090 有 128 个 SM，这会造成明显 grid underfill。因此 M32-union 不能只
根据 gather 次数启用。更合理的下一候选是 M32 x N32，或 M16 x N64，使 CTA
数量至少覆盖一个 SM wave，再实测 register/occupancy 和完整 FC2。

当前剩余的主要可优化量仍是：

$$
35.596+22.416=58.012\ \mathrm{us}
$$

即 dynamic gather 和 manual fragment build。下一步应使用真正的 crosswise
shared layout + `ldmatrix`，而不是重复本轮已证明为负优化的 shuffle transpose。

## 9. 默认配置、回滚和数据

最终默认值：

```text
BGEMM_S8_FORMAT=rowslab
BGEMM_S8_GATHER_MODE=cta_async_swizzle
```

严格回滚：

```text
BGEMM_S8_FORMAT=csr
BGEMM_S8_GATHER_MODE=cta_swizzle
```

关键结果文件：

- `results/profiles/snn_s8_csr_reprofile_gpu1_20260808.json`
- `results/profiles/snn_s8_rowslab_cpasync_archived_count_t1_gpu1_20260808.json`
- `results/profiles/snn_s8_rowslab_fragment_ready_t1_gpu1_20260808.json`
- `results/snn_s8_csr_ctaswizzle_baseline_t1_t8_gpu1_20260808.json`
- `results/snn_s8_rowslab_cpasync_final_s7_2_imagenet1k_gpu1_20260808.json`

测试结果：

```text
test_w4_fc1_deploy_integration.py: 5 passed
S8 transposed/CSR native bit-exact tests: 2 passed
1000-image T1--T8 logits: bit-exact
```
