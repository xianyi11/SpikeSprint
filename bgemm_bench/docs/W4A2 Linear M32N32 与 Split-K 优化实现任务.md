# W4A2 Linear：M32N32 与 Split-K 优化实现任务

## 1. 任务目标

在当前 CUDA W4A2 Linear 实现基础上新增两类实验性优化：

1. **M32N32 CTA geometry**
2. **FC2 Split-K**

目标是提高 ViT-B 中以下 shape 的 GPU 并行度：

```text
Projection:
M = 197
N = 768
K = 768

FC2:
M = 197
N = 768
K = 3072
```

当前主要 production geometry 为：

```text
M32N64
```

因此 CTA 数量为：

```text
ceil(197 / 32) * (768 / 64)
= 7 * 12
= 84 CTA
```

M32N32 后：

```text
7 * 24
= 168 CTA
```

FC2 Split-K=2 后：

```text
84 * 2
= 168 CTA
```

要求在**不破坏现有 S10.4 / S10 / S10.1 production 路径**的前提下实现这些实验优化，并保证可以通过环境变量一键回退到现有 baseline。

---

# 2. 最重要的设计原则

## 2.1 不修改 S10.4 production kernel 行为

不要修改以下已有 production specialization 的行为：

```text
QKV S10
Endpoint S10
FC1 S10
S10 packed ST-BIF
S10.1 index specialization
S101_FIXED_NPAD specialization
现有 M32N64 production dispatch
```

特别注意当前代码中已经存在如下约束：

```cpp
S101_FIXED_NPAD != 0
    -> CTA_COLS == 64
```

以及：

```cpp
QKV_S10_STATE_MODE != 0
    -> CTA_ROWS == 32
    -> CTA_COLS == 64
```

因此：

> 不允许直接将 S10/S10.1/S10.4 的 `CTA_COLS=64` 修改为 32。

M32N32 和 Split-K 必须作为 **ordinary dense W4A2 linear 的实验旁路**。

---

## 2.2 默认行为必须与当前代码完全一致

如果没有设置任何新环境变量：

```bash
unset BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT
```

程序必须：

```text
100% 进入原来的 dispatch
```

即：

```text
新代码必须 opt-in
旧代码必须 default
```

---

# 3. 新增统一实验 variant selector

新增：

```cpp
enum class W4A2LinearVariant {
  kBaseline = 0,
  kM32N32,
  kSplitK2,
  kSplitK4,
  kM32N32SplitK2,
};
```

新增 selector：

```cpp
W4A2LinearVariant w4a2_experimental_linear_variant() {
  const char* mode =
      std::getenv("BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT");

  if (mode == nullptr)
    return W4A2LinearVariant::kBaseline;

  if (std::strcmp(mode, "M32N32") == 0)
    return W4A2LinearVariant::kM32N32;

  if (std::strcmp(mode, "SPLITK2") == 0)
    return W4A2LinearVariant::kSplitK2;

  if (std::strcmp(mode, "SPLITK4") == 0)
    return W4A2LinearVariant::kSplitK4;

  if (std::strcmp(mode, "M32N32_SPLITK2") == 0)
    return W4A2LinearVariant::kM32N32SplitK2;

  return W4A2LinearVariant::kBaseline;
}
```

要求：

```text
非法字符串
→ baseline

环境变量不存在
→ baseline
```

---

# 4. 建议增加 compile-time 总开关

为了最大程度保证 production path 不受影响，可以增加：

```cpp
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
...
#endif
```

所有新 dispatch 放在：

```cpp
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
```

中。

未定义该宏时：

```text
新 kernel 不参与 production dispatch。
```

推荐结构：

```cpp
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR

const auto experimental_variant =
    w4a2_experimental_linear_variant();

if (...) {
  ...
  return;
}

#endif

// 原 production dispatch
// 原代码尽可能保持不变
```

---

# 5. 第一阶段：实现 M32N32

## 5.1 不需要修改 `Wna2FusedGeometry`

当前 geometry：

```cpp
template <int CTA_ROWS, int CTA_COLS = 64>
struct Wna2FusedGeometry
```

已经支持：

```cpp
CTA_COLS == 32
```

因此直接使用：

```cpp
Wna2FusedGeometry<32, 32>
```

即可。

对于：

```text
CTA_ROWS = 32
CTA_COLS = 32
```

应得到：

```text
WM = 2
WN = 4
THREADS = 256
MT = 1
NT = 1
```

即：

```text
2 x 4 warps
8 warps / CTA
```

不要修改这一 geometry 设计。

---

# 6. 不修改 weight packing

不要为 M32N32 重新生成 weight layout。

当前 `issue_k256()` 已经通过：

```cpp
const int global_n8 =
    n_block * (G::BN / 8) + local_n8;

const int global_n64 =
    global_n8 >> 3;

const int n8_in_n64 =
    global_n8 & 7;
```

将 logical CTA-N 映射回原有 N64 packed weight。

因此：

```text
CTA0, N32
→ N0:N31

CTA1, N32
→ N32:N63
```

仍然可以读取同一个 N64 packed weight block。

要求：

> M32N32 必须继续兼容已有 packed weight，不增加新的 weight preprocessing。

---

# 7. 修改 S7.5 A-fragment reuse 的编译期限制

当前 `S75_REUSE_A_W4_PLANES` 普通路径仅允许：

```text
M32N64
```

将其扩展为：

```text
ordinary M32N32
```

但不能扩大到 S10 fused 路径。

建议增加：

```cpp
constexpr bool kPlainM32N32 =
    CTA_ROWS == 32 &&
    CTA_COLS == 32 &&
    !FUSE_STBIF &&
    !FUSE_QKV_STBIF &&
    !FUSE_DYHT_ENDPOINT_STBIF &&
    !LINEAR_FP16_TRANSPOSE &&
    S101_FIXED_NPAD == 0;
```

然后将原：

```cpp
static_assert(
    !S75_REUSE_A_W4_PLANES ||
        (... &&
         ((CTA_ROWS == 32 && CTA_COLS == 64) ||
          (...M64N32...)) &&
         ...),
    ...);
```

修改为：

```cpp
static_assert(
    !S75_REUSE_A_W4_PLANES ||
        (WEIGHT_BITS == kW4Planes &&
         SPARSITY == kSparsityDense &&
         ((CTA_ROWS == 32 && CTA_COLS == 64) ||
          kPlainM32N32 ||
          ((FUSE_STBIF || FUSE_DYHT_ENDPOINT_STBIF) &&
           CTA_ROWS == 64 &&
           CTA_COLS == 32)) &&
         DUAL_A2_ACCUM &&
         ACTIVATION_MODE == 0),
    "S7.5 A-fragment reuse requires a supported dense W4A2 dual-P/N tile");
```

关键限制：

```cpp
S101_FIXED_NPAD == 0
```

必须保留。

---

# 8. Projection M32N32 dispatch

目标 shape：

```text
M = 197
N = 768
K = 768
```

仅在满足原 mature W4A2 条件时启用，例如：

```text
W4
dense
M32
dual A2 accumulator
fixed K
K256 pipeline
ordinary linear
non-fused
```

在原 K=768 production dispatch **之前**加入：

```cpp
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR

const auto variant =
    w4a2_experimental_linear_variant();

if (variant == W4A2LinearVariant::kM32N32 &&
    M == 197 &&
    N == 768 &&
    K == 768 &&
    !s10_1_index_optimization_enabled()) {

  launch_wna2_fused_linear_geometry<
      WEIGHT_BITS,
      SPARSITY,
      32,                     // CTA_ROWS
      LINEAR_FP16,
      false,                  // LINEAR_FP16_TRANSPOSE
      true,                   // DUAL_A2_ACCUM
      2,                      // FIXED_K_TILES -> K768
      true,                   // K256_PIPELINE
      false,                  // K256_ZERO_SKIP
      0,                      // ACTIVATION_MODE
      32,                     // CTA_COLS
      true,                   // S9_ROLLBACK
      false,
      false,
      false,                  // S74_PADDED_TRANSPOSE_ALIAS
      false,                  // S74_FC2_WEIGHT_3_STAGE
      false,                  // S74_QKV_TRANSPOSE_3CTA
      true,                   // S75_REUSE_A_W4_PLANES
      0                       // S101_FIXED_NPAD
  >(...);

  return;
}

#endif
```

如果现有 template 参数顺序与上述示意有差异：

> 必须按照当前 `launch_wna2_fused_linear_geometry<>` 的真实参数顺序填写，不要机械复制示例。

---

# 9. FC2 M32N32 dispatch

目标：

```text
M = 197
N = 768
K = 3072
```

新增：

```cpp
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR

if (variant == W4A2LinearVariant::kM32N32 &&
    M == 197 &&
    N == 768 &&
    K == 3072 &&
    !s10_1_index_optimization_enabled()) {

  launch_wna2_fused_linear_geometry<
      WEIGHT_BITS,
      SPARSITY,
      32,
      LINEAR_FP16,
      false,
      true,                   // dual A2
      6,                      // K3072 specialization
      true,                   // K256 pipeline
      false,
      0,
      32,                     // CTA_COLS
      true,
      false,
      false,
      false,
      false,                  // NO S7.4 FC2 weight 3-stage
      false,
      true,                   // S7.5 A reuse
      0                       // NO S10.1 fixed N
  >(...);

  return;
}

#endif
```

必须满足：

```text
S74_FC2_WEIGHT_3_STAGE = false
S101_FIXED_NPAD = 0
LINEAR_FP16_TRANSPOSE = false
```

第一版 M32N32 不允许进入：

```text
QKV fused
Endpoint fused
ST-BIF fused
S10.x
transpose
```

---

# 10. M32N32 grid 不要专门修改

现有 launcher 已经使用：

```cpp
dim3 grid(
    Npad / Wna2FusedGeometry<
               CTA_ROWS,
               CTA_COLS>::BN,
    (M + CTA_ROWS - 1) / CTA_ROWS);
```

所以：

```text
CTA_COLS = 64
→ grid.x = 12

CTA_COLS = 32
→ grid.x = 24
```

自动成立。

不要增加 M32N32 专用 grid 逻辑。

---

# 11. 第一阶段 correctness 验证

测试：

```text
M=197 N=768 K=768
M=197 N=768 K=3072
```

比较：

```bash
unset BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT
```

与：

```bash
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=M32N32
```

要求输出与 baseline 一致。

对于 FP32 output，检查：

```text
max_abs_error
mean_abs_error
allclose
```

如果整数 accumulator 逻辑完全相同，应当达到非常严格的一致性。

同时检查：

```text
cuda-memcheck / compute-sanitizer
```

避免 N32 weight addressing 越界。

---

# 12. 第二阶段：实现 FC2 Split-K

Split-K 第一版只支持：

```text
W4
dense
ordinary FC2
M = 197
N = 768
K = 3072
```

不支持：

```text
S10
ST-BIF
QKV
endpoint
transpose
sparse
```

---

# 13. Split-K 不要修改已有 `wna2_fused_linear_kernel`

这一点非常重要。

不要直接给：

```cpp
wna2_fused_linear_kernel
```

增加：

```cpp
split_id
split_begin
split_end
```

等参数。

原因：

```text
即使 production S10 不使用 Split-K，
修改大 kernel 的 template / 参数 / control flow
也可能改变 NVCC 生成的 register allocation 和 SASS。
```

因此新增独立 kernel：

```cpp
template <int SPLIT_K, int CTA_COLS = 64>
__global__ void
w4a2_fc2_splitk_partial_kernel(...);
```

该 kernel 只负责：

```text
packed A P/N
+
packed W4
+
cp.async K256 pipeline
+
dual A2 accumulator
+
S7.5-style A reuse
+
raw INT32 partial output
```

不要包含：

```text
ST-BIF
QKV
endpoint
rollback
S8
S9
S10
scale
bias
```

---

# 14. Split-K 的数学定义

完整输出：

```text
acc =
acc_split0 +
acc_split1 +
...
```

然后：

```text
output =
acc * activation_scale * weight_scale
+ bias
```

绝对不能在每个 split 上单独加 bias。

正确：

```text
(acc0 + acc1) * scale + bias
```

错误：

```text
(acc0 * scale + bias)
+
(acc1 * scale + bias)
```

---

# 15. FC2 的 K256 划分

FC2：

```text
K = 3072
```

所以：

```text
3072 / 256
= 12 K256 tiles
```

### Split-K=2

```text
split 0:
global K256 = 0..5

split 1:
global K256 = 6..11
```

每个 CTA：

```text
6 K256
```

### Split-K=4

```text
split 0: 0..2
split 1: 3..5
split 2: 6..8
split 3: 9..11
```

每个 CTA：

```text
3 K256
```

---

# 16. Split-K 使用 grid.z

建议：

```cpp
dim3 grid(
    Npad / CTA_COLS,
    (M + 31) / 32,
    SPLIT_K);
```

kernel 内：

```cpp
const int n_block  = blockIdx.x;
const int m_block  = blockIdx.y;
const int split_id = blockIdx.z;
```

---

# 17. 必须区分 global tile 和 local pipeline stage

计算：

```cpp
constexpr int TOTAL_K256 = 12;
constexpr int TILES_PER_SPLIT =
    TOTAL_K256 / SPLIT_K;

const int k256_begin =
    split_id * TILES_PER_SPLIT;

const int k256_end =
    k256_begin + TILES_PER_SPLIT;
```

pipeline 中：

```text
global K index:
global_tile

shared-memory ping-pong buffer:
local_tile & 1
```

示例：

```cpp
#pragma unroll
for (int local_tile = 0;
     local_tile < TILES_PER_SPLIT;
     ++local_tile) {

  const int global_tile =
      k256_begin + local_tile;

  ...

  issue_k256(
      global_tile,
      local_tile & 1,
      local_tile & 1,
      true,
      true);

  ...

  consume_k256(
      global_tile,
      local_tile & 1,
      local_tile & 1);
}
```

不要错误地将：

```cpp
global_tile = local_tile;
```

否则 split 1 会重新读取 K=0 开始的数据。

---

# 18. Split-K 必须继续使用原始 packed layout

现有 `issue_k256()` 中：

```cpp
const int kt =
    global_k256 >> 1;

const int ks =
    global_k256 & 1;
```

必须保留。

A 和 W 地址都应该继续使用：

```text
global_k256
```

而不是 split 内局部编号。

---

# 19. 建议复制 ordinary `issue_k256()` / `consume_k256()`

为了避免修改 production kernel，允许适度代码 duplication。

从现有 ordinary dense W4A2 路径复制：

```text
issue_k256
consume_k256
```

并删除不需要的 compile-time branch。

Split-K partial kernel 可以固定：

```text
WEIGHT_BITS = 4
SPARSITY = dense
ACTIVATION_MODE = 0
DUAL_A2_ACCUM = true
K256_PIPELINE = true
S75_REUSE_A_W4_PLANES = true
```

这样新 kernel 本身可以更简单。

不要为了去除代码 duplication 而重构 production S10 mainloop。

本任务优先级：

```text
production stability
>
code elegance
```

---

# 20. Split-K partial output

partial kernel 不进行：

```text
activation scale
weight scale
bias
FP16 conversion
```

只写：

```cpp
int32_t
```

workspace layout：

```text
[SPLIT_K][M][Npad]
```

flatten：

```cpp
const int64_t offset =
    ((int64_t)split_id * M + row) *
        Npad +
    col;

partial_output[offset] = accumulator;
```

---

# 21. Workspace 大小

Split-K=2：

```text
2 * 197 * 768 * sizeof(int32)
≈ 1.21 MB
```

Split-K=4：

```text
≈ 2.42 MB
```

第一版允许使用 PyTorch CUDA tensor 作为 workspace。

例如：

```cpp
auto workspace =
    torch::empty(
        {SPLIT_K, M, Npad},
        torch::TensorOptions()
            .device(input.device())
            .dtype(torch::kInt32));
```

第一阶段不需要实现复杂的 persistent allocator。

---

# 22. 新增 reduction + epilogue kernel

新增：

```cpp
template <int SPLIT_K>
__global__ void
w4a2_splitk_scaled_epilogue_kernel(
    const int* __restrict__ partial,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int N,
    int Npad,
    float activation_scale,
    bool has_bias) {

  const int64_t index =
      (int64_t)blockIdx.x *
          blockDim.x +
      threadIdx.x;

  const int64_t elements =
      (int64_t)M * N;

  if (index >= elements)
    return;

  const int m =
      index / N;

  const int n =
      index -
      (int64_t)m * N;

  int total = 0;

#pragma unroll
  for (int split = 0;
       split < SPLIT_K;
       ++split) {

    total += partial[
        ((int64_t)split * M + m) *
            Npad +
        n];
  }

  float value =
      (float)total *
      activation_scale *
      weight_scale[n];

  if (has_bias)
    value += bias[n];

  output[index] = value;
}
```

尽量与现有：

```cpp
scaled_epilogue_kernel
```

的数值行为一致。

---

# 23. 新增 Split-K launcher

新增独立：

```cpp
template <int SPLIT_K, int CTA_COLS = 64>
void launch_w4a2_fc2_splitk(...);
```

内部：

```text
1. launch partial GEMM
2. launch reduction + scaled epilogue
```

伪代码：

```cpp
template <int SPLIT_K, int CTA_COLS = 64>
void launch_w4a2_fc2_splitk(
    ...,
    int* workspace,
    cudaStream_t stream) {

  dim3 grid(
      Npad / CTA_COLS,
      (M + 31) / 32,
      SPLIT_K);

  w4a2_fc2_splitk_partial_kernel<
      SPLIT_K,
      CTA_COLS>
      <<<grid,
         256,
         shared_bytes,
         stream>>>(
          ...,
          workspace);

  constexpr int threads = 256;

  const int64_t elements =
      (int64_t)M * N;

  const int blocks =
      (elements + threads - 1) /
      threads;

  w4a2_splitk_scaled_epilogue_kernel<
      SPLIT_K>
      <<<blocks,
         threads,
         0,
         stream>>>(
          workspace,
          weight_scale,
          bias,
          output,
          M,
          N,
          Npad,
          activation_scale,
          has_bias);
}
```

---

# 24. Split-K dispatch

只在 ordinary dense FC2 K3072 路径加入。

结构必须类似：

```cpp
if (M == 197 &&
    N == 768 &&
    K == 3072 &&
    s7_2_k256_pipeline_enabled() &&
    s6_fixed_k_tiles_enabled()) {

#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR

  const auto variant =
      w4a2_experimental_linear_variant();

  if (variant ==
      W4A2LinearVariant::kSplitK2) {

    launch_w4a2_fc2_splitk<
        2,
        64>(...);

    return;
  }

  if (variant ==
      W4A2LinearVariant::kSplitK4) {

    launch_w4a2_fc2_splitk<
        4,
        64>(...);

    return;
  }

#endif

  // ==========================
  // Existing production code
  // 尽可能逐字保持不变
  // ==========================

  if (s7_5_a_reuse_enabled(...)) {
    ...
    return;
  }

  ...
}
```

重点：

> experimental dispatch 必须位于 production FC2 specialization 前，但只有显式环境变量才能进入。

---

# 25. 第三阶段：M32N32 + Split-K2

只有在：

```text
M32N32
```

和：

```text
SplitK2 M32N64
```

分别验证正确且有性能收益后才实现组合。

组合只需要：

```cpp
launch_w4a2_fc2_splitk<
    2,
    32>(...);
```

对应 grid：

```text
x = 768 / 32 = 24
y = ceil(197 / 32) = 7
z = 2
```

总 CTA：

```text
24 * 7 * 2
= 336
```

不要第一版就实现组合路径。

---

# 26. 推荐实验顺序

严格按照以下顺序完成和 benchmark：

## Baseline

```bash
unset BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT
```

```text
M32N64
84 CTA
```

## Experiment A

```bash
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=M32N32
```

```text
M32N32
168 CTA
```

## Experiment B

```bash
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=SPLITK2
```

```text
M32N64 + SplitK2
168 CTA
```

## Experiment C

```bash
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=M32N32_SPLITK2
```

```text
M32N32 + SplitK2
336 CTA
```

## Experiment D

最后再测试：

```bash
export BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT=SPLITK4
```

---

# 27. 重点比较 M32N32 vs SplitK2

两者都是：

```text
168 CTA
```

但是 trade-off 不同。

### M32N32

优点：

```text
无额外 reduction kernel
无 partial workspace
smem / accumulator footprint 更小
```

缺点：

```text
相同 activation tile 被更多 N CTA 重复读取
```

### SplitK2

优点：

```text
不增加 N 方向 activation duplication
缩短单 CTA K mainloop
```

缺点：

```text
增加 INT32 partial write
增加 reduction kernel
增加 workspace
```

这两者的 benchmark 是最重要的实验。

---

# 28. 性能测试要求

至少测试：

```text
Projection:
M197 N768 K768

FC2:
M197 N768 K3072
```

分别统计：

```text
kernel latency
end-to-end linear latency
CTA count
achieved occupancy
SM utilization
DRAM throughput
L2 throughput
shared-memory throughput
BMMA utilization
long scoreboard
short scoreboard
barrier stall
eligible warps / cycle
```

使用：

```text
Nsight Compute
```

重点判断：

```text
baseline 是否主要受 grid parallelism 限制
```

以及 M32N32 后：

```text
CTA 增加是否真正提升 SM utilization
```

---

# 29. Correctness 测试要求

每个 variant 都必须与 baseline 比较。

至少检查：

```text
max absolute error
mean absolute error
relative error
allclose
NaN
Inf
```

另外运行：

```bash
compute-sanitizer
```

检查：

```text
out-of-bounds
misaligned memory access
race condition
```

特别关注：

```text
M32N32 的 N64 packed weight 映射
Split-K global_k256 addressing
Split-K workspace indexing
M=197 tail
```

---

# 30. S10.4 回退验证

必须测试：

```bash
unset BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT
```

然后执行现有 S10.4 benchmark。

要求：

```text
functional output unchanged
performance statistically unchanged
dispatch unchanged
```

如果条件允许，进一步比较 SASS：

```bash
cuobjdump --dump-sass before.so > before.sass
cuobjdump --dump-sass after.so  > after.sass
```

确认现有 S10 production kernel 没有因为新实验代码而发生意外变化。

---

# 31. 代码修改范围要求

优先新增代码，减少修改已有代码。

推荐：

```text
新增：
- W4A2LinearVariant
- experimental variant parser
- M32N32 dispatch branches
- Split-K partial kernel
- Split-K reduction kernel
- Split-K launcher

最小修改：
- S75_REUSE_A_W4_PLANES static_assert
- ordinary dense dispatch
```

不要重构：

```text
wna2_fused_linear_kernel mainloop
S10 kernel
S10 state machinery
S10 epilogue
QKV fused path
Endpoint fused path
FC1 fused path
```

---

# 32. 实现优先级

## P0

先完成：

```text
M32N32
```

要求：

```text
复用现有 kernel
不修改 weight format
不修改 S10
```

---

## P1

然后完成：

```text
M32N64 SplitK2
```

要求：

```text
独立 partial kernel
INT32 reduction
独立 epilogue
```

---

## P2

如果 P0/P1 至少一个有明显收益，再做：

```text
M32N32 SplitK2
```

---

## P3

最后才测试：

```text
SplitK4
```

---

# 33. 最终需要输出的 benchmark 表

请最终给出类似：

| Variant | M | N | K | CTA | GEMM us | Reduction us | Total us | vs Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M32N64 | 197 | 768 | 3072 | 84 | | 0 | | 1.00x |
| M32N32 | 197 | 768 | 3072 | 168 | | 0 | | |
| M32N64 SplitK2 | 197 | 768 | 3072 | 168 | | | | |
| M32N32 SplitK2 | 197 | 768 | 3072 | 336 | | | | |
| M32N64 SplitK4 | 197 | 768 | 3072 | 336 | | | | |

同时给出：

```text
best variant
speedup
主要 stall 原因变化
occupancy 变化
SM utilization 变化
memory traffic 变化
```

---

# 34. 最终验收标准

实现只有在满足以下全部要求时才算完成：

- [ ] 未设置新环境变量时行为与原 baseline 一致
- [ ] S10/S10.1/S10.4 dispatch 没有被修改
- [ ] S10 production specialization 仍然使用 M32N64
- [ ] M32N32 不需要重新 pack weight
- [ ] M32N32 支持 K768
- [ ] M32N32 支持 K3072
- [ ] M32N32 可以使用 dual A2 accumulator
- [ ] M32N32 可以使用 K256 pipeline
- [ ] M32N32 可以使用 S7.5 A reuse
- [ ] M32N32 禁止使用 `S101_FIXED_NPAD`
- [ ] Split-K 不修改原 `wna2_fused_linear_kernel`
- [ ] Split-K partial 使用 INT32 accumulator
- [ ] Split-K reduction 在 scale/bias 之前完成
- [ ] Split-K 使用 global K256 index
- [ ] Split-K=2 correctness 与 baseline 一致
- [ ] compute-sanitizer 无错误
- [ ] baseline 性能没有明显 regression
- [ ] 输出完整 benchmark 对比

---

# 35. 核心目标总结

不要试图继续侵入式修改已经成熟的：

```text
S10.4
```

本次工作应该形成三个互相独立的候选：

```text
Production:
M32N64
    ↓
原 S7/S10 路径
```

```text
Experimental A:
M32N32
    ↓
增加 N 方向 CTA parallelism
```

```text
Experimental B:
M32N64 + SplitK2
    ↓
增加 K 方向 CTA parallelism
```

最终用 benchmark 决定哪个更适合：

```text
M197 × N768 × K3072
```

而不是提前替换 production 实现。

最高优先级原则：

```text
Correctness
>
S10.4 可回退
>
Production cubin 稳定
>
Performance
>
代码去重 / 美观
```