# S10.6：ST-BIF Fusion Tail 优化实验方案

## 1. 实验目标

S10.5 已经验证：

- ordinary `M32N32` 的局部收益无法稳定转化为端到端收益；
- Split-K 会增加 workspace、global memory traffic 和额外 kernel launch，明确负优化；
- 当前 S10.4 的主要执行时间已经集中在 fused kernel，包括：
  - QKV + ST-BIF；
  - FC1 + ST-BIF；
  - Projection + residual + endpoint ST-BIF + Packed-A2；
  - FC2 + next-block endpoint ST-BIF + Packed-A2。fileciteturn12file0L256-L273

因此 S10.6 不再继续增加 GEMM 并行度，而是优化：

```text
Linear
  ↓
ST-BIF
  ↓
Packed activation
```

之间的 **fusion tail**。

核心原则：

```text
1. 保持现有 W4A2 GEMM 不变
2. 保持 FP16 / FP32 数值顺序不变
3. 保持 state 和 Packed-A2 格式不变
4. 删除 fusion 内部不必要的：
   - 重复 global load
   - shared-memory 中间表示
   - CTA-wide synchronization
   - unchanged state store
```

---

# 2. 当前 Fusion 的整体结构

当前典型 fused kernel：

```text
Packed A2 P/N
      │
      ▼
W4A2 BMMA
      │
      ▼
INT32 accumulator
      │
      ▼
FP16 Linear epilogue
      │
      ▼
shared_half_values
      │
      ▼
CTA synchronization
      │
      ▼
ST-BIF / endpoint
      │
      ▼
spike code
      │
      ▼
Packed A2 / S4
```

`shared_half_values` 的作用是把 BMMA fragment ownership 转换成适合 ST-BIF 的 row-major 布局，使后续 state 访问和 32-channel ballot 保持 coalesced。fileciteturn16file3L279-L320

因此 S10.6 第一阶段**不删除 `shared_half_values`**，而优先删除 ST-BIF 后面的冗余工作。

---

# 3. 优化优先级

| 顺序 | Candidate | 风险 | 预期收益 |
|---|---|---:|---:|
| **S10.6-A** | Endpoint Parameter Hoist | 极低 | 中 |
| **S10.6-B** | Endpoint Direct Packed-A2 | 低 | 高 |
| **S10.6-C** | Steady Trace Store Suppression | 低 | 中~高 |
| **S10.6-D** | FC1 Chunked State Prefetch | 中低 | 中 |
| **S10.6-E** | FC1 Warp-Pair Barrier | 中 | 中~高 |
| **S10.6-F** | QKV V-route Direct S4 Pack | 中 | 中 |

第一版 **不实现 Fragment-owner ST-BIF**。该方案改变 BMMA→ST-BIF 的 thread ownership，风险较高，留给后续版本。

---

# 4. S10.6-A：Endpoint Parameter Hoist

## 4.1 当前问题

Endpoint tail 每处理一个 4-channel vector 都读取：

```text
scale_over_threshold[column : column+4]
endpoint_bias[column : column+4]
```

但这两个参数：

```text
只与 channel 有关
与 row 无关
```

当前 M32N64 endpoint：

```text
CTA_ROWS = 32
CTA_COLS = 64

kVectorsPerRow = 64 / 4 = 16
kVectorsPerCTA = 32 × 16 = 512

threads = 256
```

因此每个 thread 通常处理两个 vector：

```text
vector_index = tid
vector_index = tid + 256
```

而两次迭代：

```text
vector_index % 16
```

相同，即：

```text
相同 channel chunk
不同 row
```

当前 scale/bias load 位于 vector processing 内。fileciteturn14file2L264-L280

---

## 4.2 优化

从：

```text
load scale/bias
process row A

load same scale/bias
process row B
```

改成：

```text
load scale/bias once

process row A
process row B
```

推荐重构成：

```cpp
const int channel_chunk = tid % kVectorsPerRow;
const int local_column = channel_chunk * 4;

const __half2 scale01 = ...;
const __half2 scale23 = ...;
const __half2 bias01  = ...;
const __half2 bias23  = ...;

#pragma unroll
for (int row_iteration = ... ) {
    // reuse the same parameters
}
```

---

## 4.3 理论收益

理论上可以减少接近：

```text
50% scale_over_threshold loads
50% endpoint_bias loads
```

并减少对应：

```text
64-bit address calculation
pointer arithmetic
L1 requests
```

不改变任何数学，因此作为第一个实验。

---

# 5. S10.6-B：Endpoint Direct Packed-A2

这是 S10.6 的核心优化。

## 5.1 当前逻辑

Endpoint ST-BIF 当前 thread mapping：

```text
1 thread
→ 4 continuous channels
```

这样可以使用：

```text
2 × half2
+
char4 / uint32 trace
```

高效完成 state update。

ST-BIF 得到：

```text
code0
code1
code2
code3
```

后，目前会先写：

```text
shared_endpoint_codes
```

然后：

```text
__syncthreads()
```

之后换成：

```text
1 lane = 1 channel
```

的 warp mapping，再读取 code 并进行：

```cpp
positive_word =
    __ballot_sync(..., code > 0);

negative_word =
    __ballot_sync(..., code < 0);
```

最终产生下一层需要的 Packed-A2。fileciteturn19file1L9-L36 fileciteturn14file2L344-L377

因此：

```text
shared_endpoint_codes
```

本质上只是：

```text
4-channel/thread ST-BIF layout
        ↓
32-channel/warp A2 layout
```

之间的临时转换缓冲。

---

## 5.2 当前开销

M32N64：

```text
32 × 64
= 2048 neurons
```

每个 code：

```text
INT8 = 1 byte
```

因此：

```text
shared code write ≈ 2 KB
shared code read  ≈ 2 KB
```

总计：

```text
≈ 4 KB shared traffic / CTA
```

还额外需要：

```text
1 × CTA-wide __syncthreads()
```

以及：

```text
shared store
   ↓
barrier
   ↓
dependent shared load
```

这条 dependency chain。

---

# 6. Direct Pack 新逻辑

保留：

```text
1 thread = 4 channels
```

完全不改变 endpoint arithmetic。

假设 thread 得到：

```text
channel       c0 c1 c2 c3

code          +1  0 -1 +1
```

直接在 register 中生成：

```text
positive mask = 1001
negative mask = 0100
```

例如：

```cpp
uint32_t positive_nibble =
    ((code0 > 0) << 0) |
    ((code1 > 0) << 1) |
    ((code2 > 0) << 2) |
    ((code3 > 0) << 3);

uint32_t negative_nibble =
    ((code0 < 0) << 0) |
    ((code1 < 0) << 1) |
    ((code2 < 0) << 2) |
    ((code3 < 0) << 3);
```

---

# 7. 8-thread subgroup 直接生成 Packed-A2

一个 thread：

```text
4 channels
```

所以：

```text
8 threads × 4 channels
= 32 channels
```

刚好对应一个：

```text
uint32_t positive_word
uint32_t negative_word
```

因此每个 8-thread subgroup：

```text
thread 0 → bits 0:3
thread 1 → bits 4:7
...
thread 7 → bits 28:31
```

可以使用：

```text
warp shuffle
+
shift
+
OR reduction
```

组合。

例如逻辑上：

```cpp
uint32_t pos =
    positive_nibble << (4 * subgroup_lane);

uint32_t neg =
    negative_nibble << (4 * subgroup_lane);

// subgroup OR reduction
pos |= __shfl_down_sync(mask, pos, 4);
pos |= __shfl_down_sync(mask, pos, 2);
pos |= __shfl_down_sync(mask, pos, 1);

neg |= ...
```

subgroup leader 直接写：

```cpp
output_positive[offset] = pos;
output_negative[offset] = neg;
```

需要正确构造 8-lane subgroup mask，避免不同 subgroup 互相通信。

---

# 8. S10.6-B 删除的内容

旧：

```text
ST-BIF
 ↓
4 codes in registers
 ↓
shared_endpoint_codes store
 ↓
CTA barrier
 ↓
shared_endpoint_codes load
 ↓
ballot
 ↓
Packed A2
```

新：

```text
ST-BIF
 ↓
4 codes in registers
 ↓
4-bit local masks
 ↓
8-thread register reduction
 ↓
Packed A2
```

删除：

```text
shared_endpoint_codes storage
≈ 4 KB shared R/W / CTA
1 × CTA-wide barrier
second code traversal
dependent shared load
```

同时保持：

```text
FP16 Linear
FP16 cumulative arithmetic
FP32 endpoint comparison
trace semantics
Packed-A2 layout
```

完全不变。

这是 S10.6 最重要的候选。

---

# 9. S10.6-C：Steady-State Trace Store Suppression

## 9.1 原理

ST-BIF state 可以分成两类：

```text
voltage / cumulative
→ 每 timestep 都需要更新

trace / tracer
→ 只有 spike != 0 时才改变
```

但当前 endpoint packed path 会直接：

```cpp
tracer[index] = next.trace;
```

QKV 也会：

```cpp
cumulative[index] = next.state.trace;
```

即使：

```text
next.trace == old.trace
```

也执行 global store。fileciteturn19file1L29-L36 fileciteturn19file2L72-L90

---

# 10. 优化方式

只针对：

```text
T2+
steady-state
```

增加：

```cpp
if (next_trace != old_trace) {
    store(next_trace);
}
```

T1 initialize 仍保持 unconditional store。

Endpoint：

```cpp
if constexpr (ENDPOINT_S10_STATE_MODE == 2) {
    if (next.trace != old_trace_bits) {
        *reinterpret_cast<uint32_t*>(tracer + index)
            = next.trace;
    }
}
```

QKV 同理。

---

# 11. 理论模型

如果单 neuron spike rate：

$$
\rho
$$

一个 vec4 中至少一个 neuron spike 的概率约：

$$
P_{\mathrm{write}}
=
1-(1-\rho)^4.
$$

例如：

$$
\rho=0.05
$$

得到：

$$
P_{\mathrm{write}}
\approx18.5\%.
$$

理论上约：

```text
81.5% vec4 trace store
```

可以避免。

但实际收益必须根据真实 SNN spike density 验证。

需要额外统计：

```text
T1-T8 spike rate
trace changed ratio
global store sectors
```

---

# 12. S10.6-D：FC1 Chunked State Prefetch

## 当前实现

FC1 steady：

```text
FC1_STATE_MODE = 2
```

在 GEMM 期间提前 load：

```text
FP16 voltage
INT8 tracer
```

并保存：

```cpp
prefetched_voltage[]
prefetched_tracer[]
```

目的是把 state global read latency 与 BMMA overlap。fileciteturn18file1L164-L194

这个优化本身是合理的，但 state register 会跨很长 mainloop 保持 live。

---

## 问题

对于 M32N64：

$$
kOutputWordsPerRow=2
$$

$$
kFc1StateItems
=
\frac{32\times2}{8}
=8.
$$

所以每 thread 可能长期持有多组：

```text
voltage
tracer
```

可能增加：

```text
register/thread
```

并降低 occupancy。

---

# 13. 优化方式

增加三种实验模式：

```text
FULL
CHUNKED
LATE
```

### FULL

保持现有实现。

### CHUNKED

例如：

```text
early GEMM
    ↓
prefetch state 0:3

继续 BMMA
    ↓
prefetch state 4:7

final BMMA
    ↓
ST-BIF
```

### LATE

只在最后 1~2 个 K256 tile 前 preload 全部 state。

目标：

```text
减少 register live range
```

而不是减少 state bytes。

---

# 14. 判断标准

关注：

```text
register/thread
achieved occupancy
eligible warps/cycle
long scoreboard
FC1 kernel latency
```

理想结果：

```text
register/thread ↓
occupancy ↑
eligible warps ↑
long scoreboard ≈ unchanged
```

如果 long scoreboard 大幅增加，则说明 prefetch 太晚。

---

# 15. S10.6-E：FC1 Warp-Pair Barrier

## 当前结构

FC1 FP16 epilogue：

```text
BMMA fragment
 ↓
shared_half_values
 ↓
__syncthreads()
 ↓
ST-BIF
```

这次 barrier 是：

```text
256-thread CTA-wide
```

。fileciteturn16file3L279-L320

---

# 16. Dependency 实际可以更局部

M32N64 有：

```text
2 × 4 warp grid
```

相邻两个 N16 warp：

```text
N16 + N16
= N32
```

而 ST-BIF 最终 ballot 恰好需要：

```text
32 contiguous channels
```

因此可以分成：

```text
4 × M16N32 consumer groups
```

每组：

```text
2 warps
= 64 threads
```

理论上只需要本组 producer 完成即可开始 neuron tail。

---

# 17. 新结构

旧：

```text
8 warps
   ↓
__syncthreads()
   ↓
所有 warp 同时进入 ST-BIF
```

新：

```text
warp pair 0
    ↓
64-thread barrier
    ↓
ST-BIF

warp pair 1
    ↓
64-thread barrier
    ↓
ST-BIF

...
```

目标：

$$
256\text{-thread synchronization}
\rightarrow
64\text{-thread synchronization}.
$$

保留：

```text
shared_half_values
row-major neuron mapping
coalesced state IO
32-channel ballot
```

不尝试删除 FP16 transpose。

---

# 18. 为什么理论上有收益

假设四组 producer 完成时间：

$$
t_0,t_1,t_2,t_3.
$$

CTA barrier：

$$
T_{\mathrm{start}}
=
\max(t_0,t_1,t_2,t_3).
$$

因此早完成的 pair 必须等待。

局部 barrier 后：

$$
T_{\mathrm{start},i}
=
t_i.
$$

减少：

```text
independent output group
之间的 synchronization coupling
```

预期指标：

```text
barrier stall ↓
eligible warps/cycle ↑
```

---

# 19. S10.6-F：QKV V-route Direct S4 Pack

QKV 普通 ST-BIF update 暂时不动。

当前已经具有：

```text
4 channels/thread
2 × half2 arithmetic
64-bit voltage IO
32-bit trace IO
```

。fileciteturn17file1L304-L361

剩余明显中间过程主要在 V route。

当前：

```text
V trace
 ↓
写 shared scratch
 ↓
__syncthreads()
 ↓
第二次 CTA pass
 ↓
transposed S4
```

。fileciteturn17file1L408-L420

---

# 20. 优化方向

尝试把：

```text
trace
 ↓
shared scratch
 ↓
CTA barrier
 ↓
S4 transpose
```

改为：

```text
trace register
 ↓
local subgroup exchange
 ↓
direct transposed S4
```

第一版也可以仅将：

```text
CTA-wide barrier
```

缩小为实际共享 8-token group 的同步范围。

这一项风险高于 endpoint，因此最后实现。

---

# 21. 本轮暂不实现：Fragment-Owner ST-BIF

该方案目标是彻底取消：

```text
BMMA
 ↓
shared_half_values
 ↓
ST-BIF
```

之间的 FP16 transpose。

即：

```text
BMMA fragment owner
 ↓
直接 ST-BIF
 ↓
compact bit masks
```

理论上可以消除约：

```text
4 KB FP16 shared store
+
4 KB FP16 shared load
```

每 CTA。

但会改变：

```text
ST-BIF thread ownership
voltage/tracer access pattern
state coalescing
```

风险明显高于 S10.6 的其它优化，因此放到后续版本。

---

# 22. 实验开关建议

所有优化必须 opt-in。

建议：

```bash
BGEMM_S10_6_ENDPOINT_PARAM_HOIST=1
BGEMM_S10_6_ENDPOINT_DIRECT_PACK=1
BGEMM_S10_6_TRACE_STORE_SKIP=1
BGEMM_S10_6_FC1_PREFETCH=CHUNKED
BGEMM_S10_6_FC1_PAIR_BARRIER=1
BGEMM_S10_6_QKV_V_DIRECT_PACK=1
```

默认：

```bash
unset ...
```

必须保持 S10.4 production cubin/path。

---

# 23. 实验阶段

## Stage A

只启用：

```text
Endpoint Parameter Hoist
```

比较：

```text
Projection endpoint
FC2 endpoint
```

---

## Stage B

增加：

```text
Endpoint Direct Packed-A2
```

重点检查：

```text
shared load/store ↓
barrier stall ↓
short scoreboard ↓
```

---

## Stage C

增加：

```text
Trace Store Skip
```

重点检查：

```text
global store sectors ↓
```

以及不同 timestep 的变化。

---

## Stage D

单独测试：

```text
FC1 FULL
vs CHUNKED
vs LATE prefetch
```

不要和其它 FC1 改动一起启用。

---

## Stage E

选择最好的 prefetch 策略后，再增加：

```text
FC1 Warp-Pair Barrier
```

---

## Stage F

最后测试：

```text
QKV V-route Direct S4
```

---

# 24. Correctness 要求

所有 candidate 都必须满足：

```text
maximum_absolute_logit_error = 0
prediction agreement = 100%
```

至少验证：

```text
T1-T8
100 ImageNet samples
```

并运行：

```text
compute-sanitizer
```

尤其检查：

```text
subgroup shuffle mask
Packed-A2 offset
tail row
padding
T1 state initialization
T2+ conditional trace store
```

---

# 25. Profiling 指标

每个 fused kernel 单独记录：

```text
kernel latency

register/thread
achieved occupancy
eligible warps/cycle

barrier stall
short scoreboard
long scoreboard

shared load throughput
shared store throughput

global load sectors
global store sectors

BMMA active
SM throughput
```

---

# 26. 预期优化特征

### Parameter Hoist 成功

应看到：

```text
global/L1 load instructions ↓
integer/address instructions ↓
```

BMMA 不变。

### Direct Packed-A2 成功

应看到：

```text
shared LD ↓
shared ST ↓
barrier stall ↓
short scoreboard ↓
```

### Trace Store Skip 成功

应看到：

```text
global store sectors ↓
```

且收益随 spike density 变化。

### Chunked Prefetch 成功

应看到：

```text
register/thread ↓
occupancy ↑
eligible warps ↑
```

但：

```text
long scoreboard 不能明显恶化
```

### Warp-Pair Barrier 成功

重点：

```text
barrier stall ↓
eligible warps/cycle ↑
```

---

# 27. 端到端验收

S10.5 已经说明：

```text
±0.1% ~ 0.2%
```

很容易因为 graph capture 顺序和 GPU 波动翻转符号。fileciteturn12file0L215-L243

因此 S10.6 production gate 建议：

```text
ABBA / reverse 同方向
+
T1-T8 大部分 timestep 均有收益
+
T8 至少稳定 >0.5%
```

否则仅保留 experimental switch。

---

# 28. 最终目标

S10.4 当前大致：

```text
BMMA
 ↓
FP16 dense shared tile
 ↓
barrier
 ↓
ST-BIF
 ↓
temporary code/shared state
 ↓
barrier / secondary packing
 ↓
Packed A2 / S4
```

S10.6 的目标：

```text
BMMA
 ↓
FP16 shared tile
 ↓
更局部的 synchronization
 ↓
ST-BIF
 ↓
尽早 register-level compression
 ↓
Packed A2 / S4
```

即本轮不再追求：

```text
更多 CTA
更多 kernel
更多 intermediate workspace
```

而追求：

```text
更少中间表示
更少 shared round-trip
更少 barrier
更少 persistent-state write
更短 fusion critical tail
```

推荐首先完成：

```text
S10.6-A  Endpoint Parameter Hoist
S10.6-B  Endpoint Direct Packed-A2
S10.6-C  Steady Trace Store Suppression
```

这三个候选修改范围最小、数值风险最低，同时直接作用于当前 production fused endpoint，是 S10.6 最值得优先验证的一组优化。

---

# 29. 实现结果

本计划已经完成实现与验证。最终 production 采用：

```text
S10.6 = A + B + C + D-CHUNKED
```

`D-LATE` 和 `E` 为负优化，`F` 不能满足连续 timestep 正确性，均未进入正式路径。完整实现轨迹、T1-T8 latency、逐 kernel 消融、Nsight Compute 和 Compute Sanitizer 结果见：

```text
bgemm_bench/docs/SNN_S10_6_FUSION_TAIL_OPTIMIZATION_ZH.md
```
