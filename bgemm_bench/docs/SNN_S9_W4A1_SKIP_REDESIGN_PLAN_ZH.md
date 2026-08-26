# S9 W4A1 与 Skip 数据通路重构方案

## 1. 结论

当前 S9 并不是“根据 tag 切换四种 kernel”，而是在一个为 W4A2 设计的通用
M32xN64 kernel 中动态少做一部分 activation BMMA。结果是：

- `tag=00` 虽然不加载 activation、也不执行 BMMA，但仍加载四个 W4 weight plane，
  仍执行 12 轮 K256 pipeline、commit/wait、CTA barrier 和完整 FP16 epilogue；
- `tag=01/10` 的 consumer 已经只加载被选择的一张 activation plane，但 FC1 producer
  在 tag 产生前已经把 P/N 两张 plane 都写入 global memory；
- producer 先按照原始 spike 更新 voltage/tracer，consumer 再逐个 minority bit 做
  rollback，因此 minority spike 越多，consumer 越慢；
- byte tag 在每个 N64 CTA 中重复加载和解码，tag 并没有在 CTA 入口处被归约成
  `active-K mask` 或 whole-layer/whole-CTA class；
- `tag=00` 仍然沿用 W4A2 kernel 的寄存器和 shared-memory 资源合同，所以即使主计算
  被跳过，仍然不是一个真正的轻量 skip kernel。

因此下一版不能继续在现有动态 kernel 中增加分支，而应同时重构 producer 输出格式、
FC2 mainloop 和设备端 dispatch。

## 2. 已测量的现状

FC2 shape 为：

$$
M=197,\qquad N=768,\qquad K=3072.
$$

当前 M32xN64 consumer 包含 84 个 CTA，每个 CTA 固定遍历 12 个 K256 tile。
受控 tag profile 的 CUDA-event median 为：

| 路径 | latency |
|---|---:|
| S7.2 dense W4A2 | 5.579 us |
| S9 `tag=00` | 4.050 us |
| S9 `tag=01`，无 rollback | 5.238 us |
| S9 `tag=10`，无 rollback | 5.252 us |
| S9 `tag=11` | 7.807 us |
| S9 binary，包含典型 rollback | 6.685 us |

当前 binary 路径的加法式 breakdown 为：

| 阶段 | latency | 占比 |
|---|---:|---:|
| tag/weight/pipeline/sync/epilogue 固定项 | 4.050 us | 60.59% |
| 一张 activation plane + 四次 W-plane BMMA | 1.195 us | 17.87% |
| minority state rollback | 1.440 us | 21.54% |

rollback 的增长也已经被单独测到：

| 每个 M16xK256 的 minority 数 | rollback latency |
|---:|---:|
| 1 | 0.250 us |
| 8 | 0.403 us |
| 16 | 0.470 us |
| 32 | 0.582 us |
| 64 | 0.777 us |
| 128 | 1.255 us |
| 255 | 2.303 us |

这证明当前瓶颈不是 tag metadata 的字节数，而是 tag 产生太晚，导致状态先提交、再按
minority spike 做离散 rollback；同时 consumer 没有根据 `00` 删除 W4 pipeline。

## 3. 当前冗余操作的代码定位

### 3.1 Producer 先写两张 plane，后得到 tag

当前 fused FC1 producer 先执行：

```text
output_positive[offset] = positive_word
output_negative[offset] = negative_word
```

然后才把每个 N64 CTA 的 positive/negative count 写入全局 packed counter，通过
`atomicAdd` 等待同一 M16xK256 的 4 个 N64 contributor 到齐，最后一个 contributor
才得到 `00/01/10/11`。

因此 consumer 虽然对 `01/10` 只读一张 plane，producer 的双-plane global store 已经
发生，另一张 plane 的生成和写回没有被删除。

### 3.2 `tag=00` 仍加载全部 W4

当前 `issue_k256()` 无条件执行四个 weight-plane 的 `cp.async`。每个 K256/CTA 的
logical W4 load 为：

$$
4\times64\times256/8=8192\ \mathrm{B}.
$$

整个 FC2 launch 即使全部为 `00`，仍产生：

$$
84\times12\times8192=8{,}257{,}536\ \mathrm{B}
$$

logical W4 request，并执行 1008 次 commit、1008 次 wait 和 2016 次 CTA barrier。

### 3.3 rollback 是逐 bit 的稀疏随机状态更新

当前每个线程读取一个 suppressed plane word，然后通过：

```text
while (rollback_word != 0):
    bit = ffs(rollback_word)
    voltage[index] += rollback_code
    tracer[index] -= rollback_code
```

逐个 set bit 恢复 FP16 voltage 和 INT8 tracer。每个 rollback spike 至少产生 6 B 的
状态读写，而且循环长度、地址和指令数都随 minority 数增长。

### 3.4 Byte tag 被每个输出 CTA 重复解码

每个 CTA 为两个 M16 row 重复加载 12 个 uint8 tag。当前全 launch 大约执行：

- 10,080 B logical tag load；
- 4,032 次 warp shuffle；
- 每个 K256 内部的 shift/mask/branch。

字节数不大，但它延长寄存器 live range，并让所有路径都保留通用分支。

### 3.5 全零路径仍写完整 FC2 输出

当全部 activation 为零时：

$$
Y_{FC2}=b.
$$

当前 kernel 仍为全部 151,296 个输出执行 int32-to-FP16、scale multiply、bias add 和
store。至少应改成 bias-only kernel；更进一步，应将 bias 直接融合进后续 residual /
DyHT / ST-BIF pointwise，避免 materialize FC2 输出。

## 4. 必须澄清：W4A1 仍需要四个 weight plane

对于一个 INT4 two's-complement weight：

$$
W=W_0+2W_1+4W_2-8W_3.
$$

当 activation 为一张 binary plane $A$ 时：

$$
WA=\operatorname{BMMA}(W_0,A)
+2\operatorname{BMMA}(W_1,A)
+4\operatorname{BMMA}(W_2,A)
-8\operatorname{BMMA}(W_3,A).
$$

因此 `tag=01/10` 的四个 W4 plane 和四次 BMMA 都是数学上必要的，不能删除某个
weight plane。真正可以删除的是：

- `tag=00` 的全部 activation、weight 和 BMMA；
- `tag=01/10` 中未选中的另一张 activation plane；
- W4A2 的第二组四次 BMMA；
- suppressed plane 的 global store/read 和逐 bit rollback；
- 通用 kernel 中与当前 tag 无关的控制、同步和寄存器状态。

## 5. Producer 重构：在提交 state 前得到 tag

### 5.1 推荐方案：cooperative fused FC1 producer

目标是严格保持原算法语义，但不再“先 update，再 rollback”。建议把 fused FC1 producer
改成 cooperative kernel，使用 grid-wide synchronization 分成两个阶段。

#### 阶段 A：计算候选 spike，但不提交状态

每个 M32xN64 CTA：

1. 完成 FC1 W4A2 和 ST-BIF candidate code 计算；
2. 将 candidate P/N ballot 暂存在 CTA shared memory，不写 global P/N workspace；
3. 将 `accumulated_voltage` 和旧 tracer 暂存在 shared memory；
4. 将每个 M16/N64 contributor 的 `(positive_count, negative_count)` 以一个 packed
   uint32 写入小型 partial-count workspace；
5. 不执行 `voltage -= code`，也不执行 `tracer += code`。

partial-count workspace 只需要约：

$$
13\times12\times4\times4=2496\ \mathrm{B},
$$

其中 13 是有效 M16 数、12 是 K256 数、4 是每个 K256 的 N64 contributor 数。

然后执行第一次 `grid.sync()`。

#### 阶段 B：无 atomic 地生成 tag

指定每个 M16 的一个 CTA 读取 12x4 个 packed partial count，构造一个 uint32
`tag_word`：

$$
\text{tag\_word}=\sum_{k=0}^{11}\text{tag}_k\ll(2k).
$$

这样每个 M16 只需一个 uint32，12 个 2-bit tag 共使用 24 bit。因为后面不再 rollback，
也不需要当前 byte tag 中的 bit 2 `rollback_needed`。

同时生成：

- `active_k_mask`：该 M16 哪些 K256 非零；
- `row_class`：整个 M16 row 是否全 `00`、全 `01`、全 `10`、全 `11` 或 mixed；
- `layer_class`：整个 FC2 输入是否为全 `00/01/10/11` 或 mixed。

完成后执行第二次 `grid.sync()`。

#### 阶段 C：只提交被保留的 spike

原 CTA 读取 `tag_word`，对每个 candidate code 执行：

```text
tag 00: retained_code = 0
tag 01: retained_code = max(code, 0)
tag 10: retained_code = min(code, 0)
tag 11: retained_code = code
```

然后只写一次最终状态：

$$
V_{new}=V_{accumulated}-\text{retained\_code},
$$

$$
T_{new}=T_{old}+\text{retained\_code}.
$$

这与“先提交全部 code，再 rollback minority”严格等价，但没有任何 rollback state RMW。

### 5.2 新 activation 存储格式

FC1 producer 输出改成：

- `primary_plane`：`01` 存 P、`10` 存 N、`11` 存 P、`00` 不写；
- `secondary_plane`：只有 `11` 存 N；
- `tag_word`：记录 primary 的符号以及是否存在 secondary。

所以：

| tag | primary | secondary | global activation plane 写入数 |
|---|---|---|---:|
| 00 | 无 | 无 | 0 |
| 01 | P | 无 | 1 |
| 10 | N | 无 | 1 |
| 11 | P | N | 2 |

这才是真正从 producer 到 consumer 的 W4A1，而不是只在 consumer 入口选择旧 P/N
workspace 的一张 plane。

### 5.3 Cooperative launch 的硬约束

RTX 4090 是 SM89，不能依赖 Hopper CTA cluster/DSM。必须验证 cooperative grid 能完整
驻留：

$$
\text{grid CTA count}\le
\text{SM count}\times\text{active CTA per SM}.
$$

M32xN64 FC1 producer 共约 336 个 CTA。RTX 4090 有 128 个 SM，因此至少需要：

$$
\left\lceil336/128\right\rceil=3
$$

个 resident CTA/SM。实现前必须用 occupancy API 和 ptxas/NCU 同时验证：

- dynamic shared memory 增加后仍能保持 3 CTA/SM；
- registers/thread 不超过维持 3 CTA/SM 的边界；
- cooperative launch 能被当前 CUDA Graph capture 接受。

如果只能达到 2 CTA/SM，不能使用该 grid-wide 方案，否则 cooperative launch 无法成立。

### 5.4 Cooperative 方案不可行时的回退

不能回退到错误的 no-update 语义。可接受的精确回退是：

1. 保留现有 producer 双-plane candidate；
2. 将 rollback 延迟到同一神经元下一 timestep 的 FC1 producer state-load 阶段；
3. 在 state 已经载入寄存器后融合 rollback，避免 consumer 再做一次 global state RMW；
4. 最后一个 timestep 或 early-exit 后直接丢弃 pending rollback，因为状态将 reset；
5. 对 pending minority word 使用 warp-lane 并行更新，而不是每线程 `while(ffs)`。

此前 `next-FC1 rollback` candidate 出现 T2 之后数值不一致，说明其 state/tag 映射存在
correctness bug，不能把旧结果当成该方向无效。重新实现时必须先做逐 timestep state
bit-exact test，再做 latency 判断。

## 6. FC2 consumer 重构

### 6.1 CTA 入口一次性解码

每个 M32 CTA 只加载两个 M16 `tag_word`，在 CTA 入口生成：

```text
positive_k_mask
negative_k_mask
ternary_k_mask
active_k_mask
cta_class
```

之后 mainloop 使用寄存器 mask，不再每个 K256 重复加载 byte tag、shift、shuffle。

### 6.2 真正的 `tag=00` fast path

如果两个 M16 row 的 `active_k_mask` 均为零，必须在任何 W4 `cp.async`、pipeline commit
和 CTA barrier 之前跳转：

```text
if all_zero:
    write_bias_only_or_run_fused_next_pointwise()
    return
```

该路径不得：

- 读取 primary/secondary activation；
- 读取任何 W4 plane；
- 初始化 BMMA accumulator；
- 执行 K256 commit/wait/barrier；
- 执行 int32-to-FP16 和 scale multiply。

第一阶段可实现 `bias_only_fp16` kernel；最终应融合 FC2 bias 与后续 residual/DyHT/ST-BIF，
删除 302,592 B FC2 output materialization。

### 6.3 只遍历 active K256

对于 mixed CTA，使用 12-bit `active_k_mask`：

```text
while active_k_mask != 0:
    k = ffs(active_k_mask)
    active_k_mask &= active_k_mask - 1
    issue_weight_and_selected_activation(k)
    consume(k)
```

只有至少一个 M16 在该 K256 非零时才加载四个 W4 plane。若一个 M16 为 `00`、另一个
非零，W4 只加载一次，BMMA 只对有效 M16 发射。

### 6.4 W4A1 专化 geometry

`01/10` 只有一组 accumulator，寄存器压力低于 W4A2。应重新搜索：

- M32xN64；
- M64xN64；
- M32xN128。

优先测试 M64xN64。它可以让同一份 W4 K256 tile 服务四个 M16 row，将 M 方向 CTA
数量从 7 降为 4，并减少重复的 W4 logical request、commit/wait 和 CTA launch。前提是
register 数量仍允许足够 occupancy。

W4A1 kernel 应具备：

- compile-time `A_SIGN=+1/-1`；
- 只存在一个 activation pointer；
- 无 byte-tag decode；
- 无 rollback pointer 和 state live range；
- 四个 W4 plane 完全展开；
- K3072 的 12 个 K256 iteration 编译期专化；
- primary activation 与 W4 使用双缓冲 `cp.async`；
- 仅在 active K 上执行 commit/wait/barrier。

## 7. 是否分别写四个 kernel

可以写，但不能简单地让“一个 M16xK256 tag 对应一个独立输出 CTA”。原因是一个 FC2
输出需要累加全部 12 个 K256；如果把每个 tag tile 拆成独立 CTA，就会引入 partial
output、atomic accumulation 或额外 reduction，可能比省下的 BMMA 更贵。

推荐的专化集合是：

1. `fc2_all_zero`：bias-only 或融合后续 pointwise；
2. `fc2_all_positive_w4a1`：compile-time 正号、单 primary plane；
3. `fc2_all_negative_w4a1`：compile-time 负号、单 primary plane；
4. `fc2_all_ternary_w4a2`：两张 plane、dense W4A2；
5. `fc2_mixed_tag`：按 `active_k_mask` 处理任意混合 tag。

第五个 mixed fallback 是必需的，因为同一个 M16 row 的 12 个 K256 tag 可能不同，同一
M32 CTA 中两个 M16 的 tag 也可能不同。

### 7.1 设备端 dispatch

当前环境的 extension 使用 CUDA 12.4，已有 Device Graph Tail Launch 基础。dispatch
按以下顺序实现：

1. producer 输出一个 device-side `layer_class`；
2. CUDA Graph conditional node 根据 `layer_class` 选择四个 uniform kernel 之一；
3. `layer_class=mixed` 时进入 mixed kernel；
4. downstream graph node 只依赖 conditional node 完成，不做 host sync。

如果 conditional graph 接入当前 PyTorch/CUDA Graph wrapper 的成本过高，第一版不要
同时固定发射五个满 grid kernel；多个空 kernel 的 launch/CTA early-return 会抵消收益。
第一版应使用一个 kernel 的 CTA-uniform 顶层分支验证数据通路收益，再决定是否拆成
独立 graph node。

## 8. T7/T8 全 skip 为什么当前只省很少

当前 200-image profile 的 device snapshot 中，Block 0 FC2：

- T7：156/156 个 M16xK256 block 为 `00`；
- T8：156/156 个 M16xK256 block 为 `00`。

但当前 `tag=00` consumer 仍需要 4.050 us，而 dense W4A2 是 5.579 us，所以一个 FC2
最多只省约：

$$
5.579-4.050=1.529\ \mathrm{us}.
$$

此外当前实验只调度 Block 0 的一个 FC2，在约 4.5 ms 的 T8 网络累计 latency 中，
即使该 FC2 完全消失，端到端占比也很小。这不是 skip 没有价值，而是：

1. skip kernel 本身仍执行了 W4 pipeline 和 epilogue；
2. 只覆盖了 12 个 FC2 中的一个；
3. 当前图没有把 all-zero 信息传递给下一 pointwise/residual operator。

真正的 all-zero 目标不是从 5.579 us 降到 4.050 us，而是：

- bias-only 路径小于 2.0 us；
- 与后续 pointwise 融合后，FC2 独立 kernel 和 output store 都被删除。

## 9. 实施顺序与验收门槛

### P0：补齐可观测性

- 记录每层、每 timestep 的 `00/01/10/11`、minority bit 数和 active-K mask；
- 分别统计 producer P/N store bytes、W4 load bytes、BMMA 数、rollback state bytes；
- controlled tag microbenchmark 必须同时覆盖 uniform 与 mixed pattern。

验收：计数器能解释 NCU 的 W4/activation load 与 BMMA 指令数。

### P1：先修 consumer skip

- `tag_word` CTA 入口解码；
- all-zero 在 W4 issue 前退出；
- mixed kernel 只遍历 active K；
- 实现 bias-only epilogue。

验收：

- `tag=00` W4 global/L1 request 为 0；
- `tag=00` BMMA 为 0；
- `tag=00` 无 commit/wait/CTA barrier；
- latency 从 4.050 us 降到 2.0 us 以下。

### P2：实现纯 W4A1 consumer

- primary-plane 输入；
- 正/负 compile-time kernel；
- 搜索 M32xN64、M64xN64、M32xN128；
- 删除 rollback 参数、byte tag 和第二 activation plane。

验收：

- `01/10` activation global load 是 W4A2 的一半；
- BMMA instruction 是 W4A2 的一半；
- W4 weight load 只包含必要的四个 plane；
- 无 rollback 时目标小于 4.3 us，即相对 5.579 us 至少 1.30x。

### P3：实现 cooperative no-rollback producer

- shared candidate plane；
- packed partial count，无 atomic tag aggregation；
- 两次 grid sync；
- tag 后一次性提交最终 voltage/tracer；
- 只写 primary，只有 `11` 写 secondary。

验收：

- 与 Python reference 的 tag、scheduled spike、voltage、tracer bit-exact；
- producer 的 `01/10` activation store bytes 减半；
- rollback state bytes 和 rollback latency 均为 0；
- 至少保持 3 CTA/SM，否则停止该 geometry。

### P4：设备端专化 dispatch

- all-zero、positive、negative、ternary、mixed 五类；
- conditional graph/device dispatch，无 host sync；
- 禁止固定发射五个满 grid kernel 作为最终实现。

验收：T7/T8 all-zero 时 NCU 中只出现 bias/fused-pointwise kernel，不出现 W4 FC2 kernel。

### P5：恢复完整 S9-Aggressive 调度域

上述优化先在 Block 0 FC2 做算子正确性和性能验证，之后必须扩展到原算法的 48 个
linear 输入位置。Block 0 FC2-only 结果只能称为 ablation，不能代替完整 S9。

## 10. 预期收益边界

W4A1 不可能仅因 BMMA 从 8 次降为 4 次就获得 2x，因为四个 W4 plane 的 weight traffic
仍然存在。合理的单 FC2 目标是：

| 路径 | 当前 | 第一阶段目标 |
|---|---:|---:|
| `00` | 4.050 us | < 2.0 us |
| `01/10` 无 rollback | 约 5.245 us | < 4.3 us |
| `01/10` 有 rollback | 约 6.685 us | rollback=0，回到 < 4.3 us |
| `11` | 7.807 us | 不应慢于 S7.2 dense 5.579 us |

其中 `11` 当前也明显不合理：动态 tag11 kernel 比原生 S7.2 dense 慢约 40%，所以 uniform
`11` 必须直接 dispatch 回成熟的 S7.2 W4A2 kernel，不能继续走 S9 通用 kernel。

端到端收益必须用完整调度层数加权。只优化 Block 0 的一个 FC2，即使算子速度显著提升，
也不会形成明显的端到端百分比；恢复 48 个目标位置后才有资格报告 S9 端到端收益。

## 11. 相关实现和 profile

- 当前 producer/tag/consumer：`bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu`
- Python dispatch：`bgemm_bench/torch_extension/native_w4_bgemm.py`
- runtime 接入：`bgemm_bench/deploy_runtime.py`
- rollback breakdown：
  `bgemm_bench/results/profiles/s9_fc2_rollback_phase_breakdown_20260810.json`
- NCU tag00：`bgemm_bench/results/profiles/ncu_s9_fc2_tag00_fixed_20260810.csv`
- NCU tag01：
  `bgemm_bench/results/profiles/ncu_s9_fc2_tag01_no_rollback_20260810.csv`

