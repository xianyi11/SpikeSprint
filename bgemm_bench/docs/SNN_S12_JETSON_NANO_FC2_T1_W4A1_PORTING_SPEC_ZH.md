# SNN S12 FC2 T1 Positive-only W4A1：Jetson 复现与 Codex 实现规范

## 0. 文档用途

本文是一份可直接交给另一台 Jetson 上 Codex 的实现合同。目标是在不改变模型数学语义、T2 及后续
timestep、PackedA2 ABI 和 CUDA Graph 地址的前提下，复现 S12 的两项配套优化：

1. T1 的 `FC1 + ST-BIF` producer 只生成 positive spike plane；
2. T1 的 FC2 consumer 只消费 positive plane，用四个 W4 weight bit-plane 完成 4 次 BMMA，而不是
   positive/negative 两套共 8 次 BMMA。

原始详细报告见
`bgemm_bench/docs/SNN_S12_FC2_T1_POSITIVE_ONLY_W4A1_OPTIMIZATION_ZH.md`。

本文描述的是 **S12 基础版本的 M32xN64 路径**。S12.1 的 M32xN32 和 S12.2 的
register-owner tail 是 RTX 4090 上的后续几何优化，不属于跨设备复现的必选项。

---

## 1. 必须先判定是哪一款 Jetson

“Jetson Nano”可能指两类完全不同的 GPU。Codex 在改代码前必须先运行：

```bash
python3 - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
device = torch.cuda.current_device()
print("name:", torch.cuda.get_device_name(device))
print("capability:", torch.cuda.get_device_capability(device))
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
PY

nvcc --version
cat /etc/nv_tegra_release
```

判定规则如下：

| 设备 | GPU 架构 | 能否复现同一条 BMMA Tensor Core 路径 | 处理方式 |
|---|---|---:|---|
| 原版 Jetson Nano 4 GB | Maxwell，通常为 SM53 | 否 | 只能实现相同数学语义的 CUDA-core `__popc` fallback，不能声称复现相同 kernel |
| Jetson Orin Nano | Ampere，通常为 SM87 | 是 | 编译 SM87 cubin，复现 S12 BMMA，再在本机重新调 CTA/pipeline |

[NVIDIA 原版 Jetson Nano 页面](https://developer.nvidia.com/embedded/jetson-nano)列出的 GPU 是
128-core Maxwell；[NVIDIA Orin Nano 介绍](https://developer.nvidia.com/blog/develop-ai-powered-robots-smart-vision-systems-and-more-with-nvidia-jetson-orin-nano-developer-kit/)
列出的 GPU 是 Ampere 并带 Tensor Cores。PTX ISA 对
`mma.sync.aligned.m16n8k256...b1.b1...and.popc` 的要求是 `sm_80+`，参见
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/pdf/ptx_isa_9.1.pdf)。

当前代码也在 `bgemm_bench/torch_extension/native_bgemm.py::_require_supported_device` 中主动拒绝
compute capability 小于 8.0 的设备。因此：

- capability 为 `(8, 7)`：继续执行本文的 Orin Nano BMMA 方案；
- capability 小于 `(8, 0)`：不得尝试编译 BMMA inline PTX，转到第 8 节 fallback；
- 不得把 RTX 4090 的 `TORCH_CUDA_ARCH_LIST=8.9` 原样带到 Orin Nano，应使用本机 capability。

---

## 2. 不可改变的数学合同

### 2.1 T1 为什么没有 negative spike

FC1 后 ST-BIF 的 init tracer 为：

$$
T_0=0.
$$

原始发放规则为：

$$
s_t=
\begin{cases}
+1, & A_t\ge 1\ \land\ T_t<2,\\
-1, & A_t<0\ \land\ T_t>0,\\
0, & \text{otherwise}.
\end{cases}
$$

在 T1，negative 条件恒为假：

$$
A_0<0\ \land\ T_0>0=\mathrm{false}.
$$

所以 init specialization 可以精确化简为：

$$
s_0=\mathbb{1}[A_0\ge 1]\in\{0,+1\}.
$$

这不是观察某批数据后做的近似，而是由 `T_0=0` 严格推出。若目标模型、checkpoint 或 ST-BIF 实现
不能保证 FC1 的 init tracer 为 0，必须停止移植，不得启用 S12。

### 2.2 状态更新不能删除

S12 只删除不可达的 negative 发放与 negative plane 存取，仍必须执行原状态更新：

$$
V_1=A_0-s_0,
$$

$$
T_1=T_0+s_0=s_0.
$$

`voltage/cumulative_input`、`tracer`、positive packed output 和 endpoint residual 必须与 S11.1
完全一致。不能因为 T1 只输出 positive spike 就跳过 membrane/tracer 更新，否则 T2 开始即不等价。

### 2.3 W4A2 到 W4A1 的精确化简

activation 用两个 B1 plane 表示：

$$
A=P-N.
$$

有符号 W4 使用二进制补码四个 plane：

$$
W=W_0+2W_1+4W_2-8W_3.
$$

因此普通 W4A2 为：

$$
Y=\sum_{b=0}^{3}c_b
\left[\operatorname{BMMA}(P,W_b)-\operatorname{BMMA}(N,W_b)\right],
\qquad c_b\in\{1,2,4,-8\}.
$$

T1 中 `N=0`，精确变成：

$$
Y=\sum_{b=0}^{3}c_b\operatorname{BMMA}(P,W_b).
$$

“W4A1”只表示 activation 从 P/N 两个 bit-plane 减为 P 一个 bit-plane。weight 仍是 W4，必须读取并
计算全部四个 bit-plane；不能把 weight 改成 W1，也不能把符号 plane 系数从 `-8` 改成 `+8`。

---

## 3. 目标数据流与覆盖范围

```mermaid
flowchart LR
    A[FC1 W4A2 INT32 accumulators] --> B[T1 ST-BIF init]
    B --> C[positive predicate]
    C --> D[positive ballot and packed store]
    B --> E[exact voltage and tracer update]
    D --> F[FC2 load positive A1 only]
    F --> G[W0 BMMA x 1]
    F --> H[W1 BMMA x 2]
    F --> I[W2 BMMA x 4]
    F --> J[W3 BMMA x -8]
    G --> K[INT32 weighted accumulator]
    H --> K
    I --> K
    J --> K
    K --> L[unchanged FP16 epilogue or fused endpoint]
    B -. forbidden at T1 .-> M[negative predicate ballot store]
    M -. forbidden at T1 .-> N[negative activation load and BMMA]
```

覆盖必须统一：

- 12 个 Transformer block 的 FC1 T1 producer 都使用 positive-only specialization；
- block 0 至 block 10 的 FC2 T1 使用 fused endpoint W4A1 specialization；
- block 11 没有下一 block norm1 endpoint，使用普通 W4A1 linear；
- T2 及以后所有 block 都回到原 S11.1 W4A2 路径；
- 不允许按图片、稀疏度、block 或 timestep 子集做动态调度。

---

## 4. Packed layout 与 ABI 合同

### 4.1 Activation

`PackedA2` 必须继续包含 `positive` 和 `negative` 两个地址，不能因 T1 不使用 negative 就缩小或重排
workspace。T2+、CUDA Graph 和 persistent slot 都需要稳定地址。

逻辑 plane 每 32 个 K 元素打包为一个 `uint32_t`：

$$
\operatorname{bit}(word,b)=1\iff k=32\times word+b.
$$

实际 kernel 使用 fragment-major layout，不是直接的 `[M][K/32]` row-major。布局的唯一真源是：

- `bgemm_bench/src/pack.cuh::frag_off_A`；
- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu::pack_a2_hierarchy_kernel`。

一个 A block 是 M128xK512：

$$
128\times\frac{512}{32}=2048\ \text{个 uint32}=8\ \text{KiB/plane}.
$$

ViT-B FC2 的 `M=197, K=3072` 中，M pad 到 256，K 已对齐：

$$
256\times\frac{3072}{32}=24576\ \text{个 uint32/plane}=98304\ \text{B/plane}.
$$

S12 T1 的严格规则是：

- positive plane 正常写入；
- negative plane 的 tensor、指针和容量仍存在；
- producer 完全不写 negative plane，包括真实行和 padded tail；
- consumer 完全不读 negative pointer；
- 测试前用非零 sentinel 填满 negative plane，kernel 后必须逐字保持不变。

“把 negative plane 清零”不合格，因为它仍产生 global store，也会掩盖 consumer 错误读取 negative。

### 4.2 Weight

原始量化 weight 为 contiguous `int8 [N,K]`，范围 `[-8,7]`。离线 pack 后为：

```text
PackedW4.data: int32 [4, padded_N * (padded_K / 32)]
padded_N = round_up(N, 64)
padded_K = round_up(K, 512)
```

bit-plane 和 fragment-major B layout 的唯一真源是：

- `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu::pack_weight_frag_kernel<4>`；
- `bgemm_bench/src/pack.cuh::frag_off_B64`。

一个 B block 是 N64xK512：

$$
64\times\frac{512}{32}=1024\ \text{个 uint32}=4\ \text{KiB/plane}.
$$

weight pack 必须在模型准备阶段完成，不能放进端到端 latency 测量。

### 4.3 Python ABI

保留现有 `PackedA2` 字段：

```text
positive, negative,
coarse_flags, fine_flags,
positive_fine_flags, negative_fine_flags,
tile_list, tile_count,
input_shape, rows, in_features,
padded_rows, padded_in_features, activation_scale
```

普通 block 11 的 `w4a1_linear_packed` 可以选择 positive plane，但 native 函数签名仍保持与现有 extension
兼容。热路径使用 `validate_packed=False, validate_binary=False`；正确性检查放在单独测试中，不能让
`torch.any(...).item()` 的同步进入 latency。

---

## 5. Orin Nano 上必须完成的代码改动

优先从本仓库复制并裁剪已验证的 specialization，不要重新发明 packed layout、lane mapping 或 ST-BIF
公式。相关文件与符号如下：

| 文件 | 要复用或核对的符号 |
|---|---|
| `bgemm_bench/src/bmma.cuh` | `bmma16x8x256` |
| `bgemm_bench/src/pack.cuh` | `frag_off_A`, `frag_off_B64`, `FRAG_A_BLOCK`, `FRAG_B_BLOCK` |
| `bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu` | S12 flags、FC1 init producer、FC2 positive-only mainloop、host dispatch |
| `bgemm_bench/torch_extension/native_w4_bgemm.py` | `PackedW4`, `pack_w4`, `w4a1_linear_packed` |
| `bgemm_bench/torch_extension/native_bgemm.py` | `PackedA2`、capability check、extension build |
| `bgemm_bench/deploy_runtime.py` | 配对 gate、T1 普通 FC2 分发、counter/metadata |
| `bgemm_bench/scripts/benchmark_snn_s12_fc2_kernels.py` | producer sentinel、FC2 exactness、单算子计时 |
| `bgemm_bench/scripts/benchmark_snn_s12.py` | 完整 S11.1/S12 AB benchmark |

### 5.1 两个 feature gate 必须成对

添加或保留：

```text
BGEMM_S12_FC1_T1_POSITIVE_ONLY=1
BGEMM_S12_FC2_T1_W4A1=1
```

运行时只接受 `0/1`，且必须满足二者相等。只开 producer 会让 FC2 错误按 A2 消费；只开 consumer 会
丢弃真实 negative spike。两种情况都应直接抛出异常，不能 silent fallback。

CUDA 内部使用不同的 compile-time bit：

```cpp
constexpr int kS12Fc1InitPositiveOnly = 1 << 20;
constexpr int kS12Fc2InitW4A1 = 1 << 21;
```

bit 位置可按目标代码库未占用范围调整，但 producer/consumer 不能共用含义模糊的 runtime 分支。

### 5.2 FC1 init producer specialization

只在以下条件同时满足时令 `kS12Fc1PositiveOnly=true`：

```cpp
constexpr bool kS12Fc1PositiveOnly =
    (FLAGS & kS12Fc1InitPositiveOnly) != 0 &&
    FUSE_STBIF &&
    FC1_STATE_MODE == kInit;
```

必须保留 FC1 W4A2 主计算、accumulator 到 neuron-owner layout 的现有变换、positive firing/ballot/store、
voltage/cumulative-input 更新、tracer 更新和其他 endpoint 输出。

在 `if constexpr (kS12Fc1PositiveOnly)` 中编译期删除：

- `tracer > 0` negative firing predicate；
- negative `__ballot_sync`；
- negative scalar、half-word 或 64-bit packed store；
- padded row 对 negative plane 的清零写；
- 仅服务 negative 输出的临时寄存器和地址计算。

推荐结构：

```cpp
const bool fire_positive = accumulated >= threshold;
uint32_t positive_word = __ballot_sync(mask, fire_positive);

if constexpr (!kS12Fc1PositiveOnly) {
  const bool fire_negative = accumulated < 0 && tracer > 0;
  uint32_t negative_word = __ballot_sync(mask, fire_negative);
  store_negative_fragment(negative_word);
}

store_positive_fragment(positive_word);
update_voltage_and_tracer_exactly_as_baseline(...);
```

真实代码中 firing 和 state update 可能使用同一 `spike` 变量。specialization 必须令 negative 发放不可达，
同时仍让负的 accumulated value 进入 voltage；不能简单 clamp accumulated value。

### 5.3 Fused FC2 endpoint W4A1（block 0 至 10）

host 只在以下条件全部满足时选择该 cubin：

```text
initialize_state == true
K == 3072
N == 768
FC2 endpoint fusion enabled
S12 producer/consumer gates both enabled
```

基础移植先使用：

```text
CTA tile = M32xN64
K slice = K256
K slices = 12
activation planes = 1
weight planes = 4
accumulator = INT32
```

每个 K256 slice 执行：

1. global 到 shared 只搬 positive A fragment；
2. global 到 shared 搬四个 W4 bit-plane；
3. shared 到 register 只载入一次 positive A fragment；
4. 四个 weight plane 分别载入 B fragment；
5. 每个 plane 发出一次 `bmma16x8x256`；
6. 用 `1,2,4,-8` 合并到 INT32 total accumulator；
7. 进入与 baseline 完全相同的 residual/state/ST-BIF/pack endpoint。

当前验证过的 mainloop 使用 plane 1、2、3、0 的次序，并让 plane 0 seed accumulator。移植时保持该次序；
若更改，必须重新比较 SASS、寄存器数和 bit-exactness。

核心结构必须是 compile-time specialization：

```cpp
if constexpr (kS12PositiveOnly) {
  uint32_t a_positive[MT][4];
  load_positive_a_from_shared(a_positive);
  bmma_and_accumulate<1, +2>(a_positive, ...);
  bmma_and_accumulate<2, +4>(a_positive, ...);
  bmma_and_accumulate<3, -8>(a_positive, ...);
  bmma_and_seed<0, +1>(a_positive, ...);
} else {
  run_original_w4a2_positive_and_negative_mainloop(...);
}
```

不接受 kernel 内 runtime `if (timestep == 0)` 包围大段 mainloop。host 必须在 T1 选择独立模板实例，
T2+ 选择原模板实例，使编译器真正删除 negative 地址、load 和 BMMA。

### 5.4 Shared memory 计算

M32xN64 的每个 K256 shared stage 中：

- W4 四个 weight plane 合计 8 KiB；
- W4A2 的 P/N activation 合计 2 KiB；
- S12 W4A1 的 P activation 为 1 KiB。

双缓冲 mainloop 从约 20 KiB 降为约 18 KiB。shared 分配使用 compile-time 值：

```cpp
constexpr int kActivationStageWords =
    kS12PositiveOnly ? G::A_WORDS / 2 : G::A_WORDS;
constexpr int kStageBytes =
    (2 * kActivationStageWords + 2 * 4 * (G::W_WORDS / 2)) * sizeof(uint32_t);
```

若 transpose/tail buffer 比 mainloop stage 更大，动态 shared memory 取二者最大值而不是相加，前提是
生命周期确实不重叠。必须用资源报告确认，不能只按源码推断。

### 5.5 普通 FC2 W4A1（block 11）

block 11 没有 “FC2 + 下一 block norm1 ST-BIF” endpoint。运行时在 `timestep == 0` 且 layer 名为
`.mlp.fc2.0` 时调用已有 positive `w4a1_linear_packed`：

```python
if s12_enabled and timestep == 0 and name.endswith(".mlp.fc2.0"):
    if activation.rows != 197 or activation.in_features != 3072:
        raise RuntimeError("S12 requires M197/K3072")
    return w4a1_linear_packed(
        activation,
        packed_weight,
        weight_scale,
        bias,
        polarity="positive",
        validate_packed=False,
        validate_binary=False,
    )
```

用 counter 验证每个完整 T1 forward 恰好有 11 次 fused endpoint W4A1 和 1 次 ordinary W4A1，不能
依赖“理论上应该如此”。

### 5.6 T2+ 必须显式清除 S12 flag

host dispatch 在 `initialize_state == false` 时必须清除：

```cpp
flags &= ~kS12Fc2InitW4A1;
```

FC1 steady path 也不能实例化 positive-only producer。验收标准是 T2+ 的 kernel symbol、template flags、
shared bytes 和 baseline S11.1 一致。

---

## 6. BMMA 指令与理论工作量

Orin Nano 路径使用：

```cpp
asm volatile(
    "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
      "r"(b[0]), "r"(b[1]));
```

单个 M32xN64、K3072 CTA 的逻辑 BMMA 数：

$$
2\ \text{个 M16}
\times 8\ \text{个 N8}
\times 12\ \text{个 K256}
\times 4\ \text{个 W plane}
\times 2\ \text{个 activation plane}
=1536.
$$

S12 为：

$$
2\times 8\times 12\times 4\times 1=768.
$$

`M=197, N=768` 的 M32xN64 grid 为：

$$
\left\lceil\frac{197}{32}\right\rceil
\times\frac{768}{64}=7\times12=84\ \mathrm{CTA}.
$$

所以每层逻辑 BMMA 从 129024 减为 64512，activation CTA logical load 减半；weight load、epilogue、
residual、state update 和输出 store 不变。logical load 不是 DRAM bytes，多个 N CTA 对相同 A 的读取
可能命中 L2。

### 6.1 原 RTX 4090 结果只作为实现是否合理的参考

| 指标 | S11.1 | S12 | 变化 |
|---|---:|---:|---:|
| FC1 init producer | **5.910528 us** | 6.029664 us | +2.016%，局部负收益 |
| FC2 fused endpoint T1 | 6.392832 us | **4.976992 us** | 1.284477x |
| block 11 ordinary FC2 T1 | 5.574656 us | **4.341760 us** | 1.283962x |
| T1 端到端 | 0.388246 ms | **0.377124 ms** | -2.865% |

FC1 negative plane 每层少写 98304 B，12 层合计约 1.125 MiB logical global store；但 producer 自身因
寄存器 live range/instruction scheduling 变化略慢，不能隐藏这项负收益。最终采用 S12 是因为 12 个 FC2
consumer 的收益超过 producer 回退。原平台 100 张 ImageNet、T1 至 T8 的 logits 逐元素完全一致。

Jetson 上只能把这些数字用于发现数量级异常，不能把它们作为通过阈值；Jetson 必须重新测本机 S11.1
与 S12。

---

## 7. Jetson Orin Nano 的编译与部署要求

### 7.1 架构与 ABI

不要硬编码 8.9。读取 capability 后设置：

```bash
export TORCH_CUDA_ARCH_LIST=8.7
export MAX_JOBS=1
```

若手写 nvcc，使用：

```text
-gencode arch=compute_87,code=sm_87
```

同时检查：

- JetPack CUDA、driver 和 PyTorch wheel ABI 匹配；
- host compiler 版本受该 CUDA 支持；
- extension 名称或版本变化，避免加载旧缓存 cubin；
- 只构建目标 SM，避免小内存设备为多个架构并行编译；
- 权重 pack 在模型初始化完成，CUDA Graph capture 前 workspace 已分配。

若 RAM 较小，在 NVMe/SSD 准备足够 swap 和 build 目录并使用 `MAX_JOBS=1`。不要加入 silent CPU
fallback；native extension 失败应明确报错。

### 7.2 先复现 M32xN64，不先搬 S12.1/S12.2

RTX 4090 上 S12.1 用 M32xN32 把 84 CTA 增加为 168 CTA，以提高大量 SM 的并行度。Orin Nano 的 SM
远少于 4090，84 CTA 通常已足以覆盖设备；N32 可能增加调度、重复 activation load、epilogue 和边界
开销。

正确顺序：

1. 先用 M32xN64 复现 bit-exact S12；
2. 在 Orin Nano 分别 profile N64、N32；
3. 只有 N32 在 FC2 endpoint、端到端 T1 和正反 capture 顺序都稳定更快时才保留；
4. register-owner tail 和 3-stage weight pipeline 同样必须本机独立消融。

不能用 RTX 4090 的 registers/thread、CTA/SM 结论代替 Orin Nano 的 ptxas 和 Nsight 数据。

### 7.3 Jetson benchmark 稳态

性能实验至少记录 device/capability、JetPack/CUDA/driver/PyTorch、nvpmodel、GPU/EMC clocks、测量前后
温度、功耗模式和散热。若权限允许，固定 power mode 并运行 `jetson_clocks`；否则明确 clocks 未锁定。

每个候选做 AB 和 BA 两种 capture 顺序，预热到频率与温度稳定后再计时。使用 CUDA event 或 graph
replay，不能用未同步的 Python wall time。

---

## 8. 原版 Jetson Nano SM53 的等价 fallback

SM53 没有 Tensor Core，也不支持 b1 BMMA。它只能复现 **S12 的语义和 P/N 工作量减半思想**，不能
复现相同 Tensor Core kernel 或 RTX/Orin 加速比。

fallback 仍复用相同 packed P/W layout，核心点积为：

$$
\operatorname{dot}(P,W_b)=\sum_{word}\operatorname{popc}(P_{word}\land W_{b,word}).
$$

建议实现两个独立模板：

```cpp
template <bool POSITIVE_ONLY>
__global__ void w4a2_or_w4a1_popc_fc2(...);
```

当 `POSITIVE_ONLY=true`：

- 不传递或不解引用 negative plane；
- 每个输出只做四个 weight plane 的 `__popc(P & W_b)`；
- 用 `1,2,4,-8` 在 INT32 中合并；
- epilogue/state 逻辑与 baseline 相同。

SM53 上不应保留含 b1 `mma.sync` 的设备函数，即使 runtime 永远不调用也可能导致编译失败。使用编译期
架构分支：

```cpp
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // BMMA implementation
#else
  // __popc implementation
#endif
```

Python capability gate 区分 `bmma_sm80` 与 `popc_sm53` backend，报告必须写明实际使用哪一类。不得把
`popc_sm53` 结果标为 “S12 BMMA reproduced”。

---

## 9. 正确性测试：不通过则不能 benchmark

### 9.1 Producer 单测

构造包含正、零、负 accumulated input 的 FC1 init case，比较 S11.1 与 S12：

- positive packed plane 逐 `uint32` 完全相等；
- voltage/cumulative-input 逐元素完全相等；
- tracer 逐元素完全相等；
- 其他 endpoint 输出完全相等；
- S12 negative plane 运行前填入 `0xA5A5A5A5`，运行后整个 tensor 不变。

最后一项证明的是 “no store”，不是 “store zero”。

### 9.2 Consumer 单测

构造合法 `N=0` 的 PackedA2，比较：

```text
reference: original W4A2(P, N=0)
candidate: W4A1(P)
```

至少覆盖：

- 随机 `int8 [-8,7]` W4；
- `-8`、`-1`、`0`、`1`、`7` 边界 weight；
- 全零 P、稠密 P、随机 P；
- `M=197, K=3072, N=768`；
- 普通 FC2 输出和 fused endpoint 的 residual/state/packed P/N 输出。

INT32 accumulator 应 exact；FP16 epilogue、state 和 logits 也应 bit-exact。若只做到 tolerance close，
先查 plane 顺序、`-8` 符号、scale/bias dtype 或 state update，不能直接放宽验收标准。

### 9.3 运行时覆盖测试

一个完整 T1 forward 必须满足：

```text
FC1 positive-only producer calls = 12
fused FC2 endpoint W4A1 calls = 11
ordinary FC2 W4A1 calls = 1
FC2 W4A2 T1 calls for these 12 layers = 0
```

T2 及以后：

```text
S12 W4A1 calls = 0
all FC1/FC2 routes = original S11.1 W4A2 steady path
```

### 9.4 端到端测试

使用同一 checkpoint、同一图片顺序和 fixed horizon T1 至 T8，至少先测 100 张 ImageNet validation：

```text
maximum absolute logit error = 0
mean absolute logit error = 0
prediction agreement = 100%
top-1 correct count at every timestep unchanged
```

还要验证 CUDA Graph replay 多次后 state tensor identity 和 persistent workspace 地址不变。

---

## 10. 性能验收与报告格式

### 10.1 必测项目

| 层级 | baseline | candidate | 必须报告 |
|---|---|---|---|
| FC1 init producer | S11.1 P/N pack | S12 positive-only pack | median us、register、shared、negative sentinel |
| FC2 fused endpoint T1 | W4A2 | positive-only W4A1 | median us、BMMA 数、register、shared、CTA grid |
| block 11 ordinary FC2 T1 | W4A2 | positive-only W4A1 | median us、register、shared |
| 端到端 | S11.1 | S12 | T1、T2、T8 median，以及 AB/BA |

必须把 extension 编译、weight pack、warmup、输入校验和首次分配排除在 steady latency 外。Jetson 结果
只与同一台 Jetson 上的 S11.1 比较，不能把 RTX 4090 的 0.377124 ms 当作验收目标。

### 10.2 静态与 profile 证据

Orin Nano 至少检查：

- ptxas 的 registers/thread 与 spill；
- dynamic shared memory；
- active CTA/SM 与 achieved occupancy；
- global/shared load sectors；
- Tensor Core instruction 数或 SASS 中 BMMA 指令；
- T1 candidate 没有 negative activation global load；
- T2+ 的 kernel 与 baseline 一致。

理论上每个输出 fragment 的 BMMA 从 8 次降到 4 次，但端到端不会加速 2 倍，因为 weight load、tail、
residual/state/pack、launch 和其他网络算子都没有减半。

---

## 11. 最常见的错误实现

以下任何一项出现都判定复现失败：

1. T1 把 negative workspace 写 0，而不是完全不写；
2. 删除 negative tensor 或改变其地址，破坏 T2+/CUDA Graph ABI；
3. 把 W4A1 误解为 weight 也只有一个 bit-plane；
4. 使用 `1,2,4,+8`，破坏 W4 二进制补码；
5. 删除 T1 voltage/tracer 更新，使 T2 状态不一致；
6. 用 runtime branch 包住同一个大 kernel，没有独立 compile-time specialization；
7. block 0 至 10 使用 W4A1，却遗漏 block 11 的普通 FC2；
8. T2+ 仍携带 S12 flag，或读取只在 T1 有效的 positive-only buffer；
9. 在 hot path 调用 `.item()`、同步校验、动态分配或 weight pack；
10. 在原版 SM53 Jetson Nano 上声称执行了 `m16n8k256` BMMA；
11. 直接照搬 RTX 4090 的 N32、stage 数、launch bounds 或 occupancy 结论；
12. 只报告 FC2 microbenchmark，不报告 FC1 producer 回退和端到端 T1/T2/T8。

---

## 12. 当前参考源码快照

本规范基于工作区 commit：

```text
76c6e010128eb258baccb982db8727c281138249
```

S12 相关文件在该工作区包含未提交修改，因此 commit 本身不足以唯一恢复代码。移交时应同时携带文件并
核对 SHA-256：

```text
c2658c642f0d57e118a7fe659fdf3f49bcc0b14727dcb789f69a5d6b4b2f18e0  bgemm_bench/torch_extension/w5a1_bgemm_kernel.cu
4359ff5f55e1895d065a994ef42c13db3e5fa8a1b056a321e54ad0895b11298b  bgemm_bench/torch_extension/native_w4_bgemm.py
1d570b328f510119c074b018bb03d0f99275f0689ec7e1ad6e2467b25c87f4e4  bgemm_bench/torch_extension/native_bgemm.py
79018597e9aa8f52db2b2e27e2b32b7978782e6443f7f1ad105b11c67dab19fc  bgemm_bench/deploy_runtime.py
7bb73c1ad25e3c3dbb742df96d001a75d566e9baf7130fb58eea48afdd00dc8e  bgemm_bench/src/bmma.cuh
64da7011733dcadc09f518e9fafa2f3844a5ce6bb9898ee2193352024de7cab5  bgemm_bench/src/pack.cuh
5cebf63f335472bd0d05d33a7b268943748dd351d708bf6cb60d818bcdf6872f  bgemm_bench/scripts/benchmark_snn_s12.py
de9a37ed7f0721e43afe9ed7cb78e4cc17d24ac5b9d55176c1bd325e3f2206d4  bgemm_bench/scripts/benchmark_snn_s12_fc2_kernels.py
```

若另一台机器已有不同版本，Codex 应按本文的符号与合同进行语义合并，不能机械覆盖其他 Jetson 适配；
若 hash 不一致，最终报告必须列出差异。

---

## 13. 可直接交给另一台机器 Codex 的任务提示词

```text
请在当前 Jetson 上把 binary_neuron 的 S11.1 FC2 路径升级为 S12 T1
positive-only W4A1。开始前先读取并严格遵守：
bgemm_bench/docs/SNN_S12_JETSON_NANO_FC2_T1_W4A1_PORTING_SPEC_ZH.md

要求：
1. 先输出 GPU 名称、compute capability、JetPack/CUDA/PyTorch 版本。若 capability < 8.0，
   不得编译或声称使用 BMMA，改做文档第 8 节的 __popc fallback，并在结果中明确标注。
2. 先定位 PackedA2、PackedW4、FC1+ST-BIF init、FC2 fused endpoint、普通 FC2 和 runtime
   timestep dispatch；复用现有 fragment-major layout，不新建另一套 pack 格式。
3. 加入成对 gate：BGEMM_S12_FC1_T1_POSITIVE_ONLY 和 BGEMM_S12_FC2_T1_W4A1。
   只允许 0/1 且必须相等，否则立即报错。
4. 所有 12 个 block 的 FC1 T1 producer 只生成 positive plane；negative workspace 保留但完全
   不写，padded tail 也不写。voltage、tracer 和其他状态更新保持原语义。
5. block 0-10 的 FC2 T1 fused endpoint 只加载 positive activation plane，W4 四个 weight
   plane 用系数 1、2、4、-8 各做一次 m16n8k256 BMMA；不读取 negative pointer，不发出 negative
   BMMA。基础 geometry 先用 M32xN64/K256、INT32 accumulator，原 epilogue 不变。
6. block 11 的 FC2 T1 使用普通 positive w4a1_linear_packed；T2+ 必须清除 S12 flag 并完整复用
   S11.1 W4A2 steady kernel。禁止按图片、密度或 block 做动态策略。
7. 先完成 producer sentinel、consumer W4A2(N=0) 对 W4A1、12-block route counter、T1-T8
   logits bit-exact 测试。任一测试不通过先修复，不得 benchmark 或放宽误差。
8. 再测 FC1 producer、fused FC2、ordinary FC2 和端到端 T1/T2/T8，做 AB/BA 顺序，排除编译、
   weight pack、首次分配和 warmup。记录 registers、spill、shared bytes、CTA grid、温度和时钟。
9. Orin Nano 编译本机 SM（通常 8.7），MAX_JOBS=1。不要照搬 RTX 4090 的 8.9、M32xN32、
   register-owner 或 launch-bounds；后续几何必须作为独立消融。
10. 直接实施、测试并写中文报告；列出修改文件、关键符号、正确性、完整原始命令和失败尝试。
    不得静默 fallback，也不得覆盖与本任务无关的已有改动。
```

---

## 14. 完成定义

只有同时满足以下条件才可称为“复现 S12”：

- 设备支持 SM80+ BMMA，或报告明确标注为 SM53 `__popc` 语义 fallback；
- producer negative sentinel 完整保持不变；
- fused/ordinary FC2 的 W4A1 与 W4A2(`N=0`) bit-exact；
- 所有 12 个 block 的 T1 都覆盖，T2+ 完全回到 S11.1；
- T1 至 T8 logits bit-exact，top-1 不变；
- 单算子与端到端结果都来自同一台 Jetson 的本地 AB/BA；
- 报告没有把逻辑 BMMA 减半误写成端到端 2 倍加速。
