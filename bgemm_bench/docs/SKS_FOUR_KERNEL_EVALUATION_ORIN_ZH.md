# SpikeSprint Kernel Suite：Orin 四方 Kernel 实验报告

## 1. 结论

本次在 `Orin`（SM87）上完成了 80 个数据实例：8 个真实 GEMM shape × binary/ternary × 5 个随机重复。四方严格共同交集为 signed W4，所有实现均计算同一个 `A[M,K] @ W[K,N] -> C[M,N]`，且逐元素最大误差均为 0。

以 CUTLASS 为 1.0x，16 个 shape/encoding 聚合点的几何平均加速为：CUTLASS W4A4 `1.000x`，BitBLAS W4A4 `0.487x`，APNN-TC A1W4 `0.100x`，Ours W4A1/A2 `0.447x`。最快点计数为：CUTLASS W4A4 16/16，BitBLAS W4A4 0/16，APNN-TC A1W4 0/16，Ours W4A1/A2 0/16。

## 2. 实验合同与公平性边界

| 项目 | 设定 |
|---|---|
| 数据集 | SKS 1.0 |
| shape | ImageNet ViT-B 4 个 + COCO ViTDet 4 个 |
| spike | binary `{0,1}`；ternary `{-1,0,1}`；约 10% density |
| weight | signed W4，完整 `[-8,7]` 范围 |
| 重复 | 5 套独立矩阵 |
| 计时 | warmup 10；每批 50 次；5 批；批均值中位数 |
| DVFS 控制 | 每 backend/case 计时前额外 200 ms GPU 稳态预热；25W，未锁频 |
| 正确性门禁 | 每 backend/case 在计时前后各 5 次，逐元素 exact check |
| timed region | 仅预打包、algorithm-complete GEMM |
| 排除 | NPY I/O、H2D、packing、build/JIT、reference |
| 输出 | CUTLASS/BitBLAS/APNN 为 exact INT32；Ours W4A1 为 FP16、W4A2 为 FP32，scale=1 且本数据范围下 exact |
| 吞吐 | `2MNK / latency` 的 dense-equivalent logical TOPS |

四方的输入位宽并不相同：CUTLASS/BitBLAS 使用 signed W4A4 Tensor Core；APNN-TC 使用官方 v78 的 W1A4 bit-plane core（在 SKS 矩阵合同下对应 A1×W4）；Ours 使用 signed BMMA：ImageNet binary 走 positive-only W4A1 K256 consumer，COCO binary 和所有 ternary 走 dense W4A2。这正是待比较的 kernel 设计差异，但权重、数学结果、shape 与计时边界完全一致。
输出存储类型并非完全相同，因此主表是 algorithm-complete 生产路径比较，不是只隔离单条 MMA 指令的峰值比较；Ours 的 fused scale epilogue 保留在计时内。

APNN-TC v78 原生只计算无符号四 bit。适配器保存 `u=w+8`：binary 输出减 `8*row_sum(A)`；ternary 分解为 P/N 两次 W1A4，再做 `P@u-N@u-8*(sum(P)-sum(N))`。表中 APNN 延迟包含这些必需 launch 和校正，不会只报一个不完整的 core 数字。

BitBLAS 在此 JetPack/SM87 上不能直接采用 upstream 默认的 `64×64`、4-warp、`num_stages=2` 调度：同一 197×768×768 输入连续执行 1000 次时有 132 次整数结果不确定性失败。最终适配仍由 BitBLAS/TileLang 生成原生 `mma.sync ... s4.s4.s32`，但改用 `32×32×K64`、1-warp、`num_stages=0`；同一压力测试为 0/1000 失败。该调整和性能都属于本报告的 BitBLAS-Orin 结果，没有把错误的默认配置混入速度表。

Ours 路由在正式测试前做 exact route shootout：随机 10% 元素稀疏下，M16×K256 tile 几乎都非空，`sign_aware` 失去 dense kernel 的权重复用而没有获得整 tile 跳过收益。因此 M=1600 binary 使用 dense W4A2；M=197 binary 使用现有的单正极 W4A1 专用 consumer。路由选择本身不进入计时。

## 3. 全部 shape 结果

延迟单位为 us，括号内为相对 CUTLASS 加速。每格是 5 套矩阵的中位数。

| Suite | Shape M×K×N | spike | CUTLASS | BitBLAS | APNN-TC | Ours |
|---|---:|---|---:|---:|---:|---:|
| ImageNet | 197×768×768 | binary | 27.782 (1.000x) | 78.874 (0.352x) | 122.776 (0.226x) | 77.500 (0.358x) |
| ImageNet | 197×768×768 | ternary | 22.656 (1.000x) | 79.200 (0.286x) | 253.425 (0.089x) | 80.938 (0.280x) |
| ImageNet | 197×768×2304 | binary | 61.166 (1.000x) | 96.993 (0.631x) | 422.205 (0.145x) | 75.485 (0.810x) |
| ImageNet | 197×768×2304 | ternary | 60.785 (1.000x) | 96.974 (0.627x) | 709.060 (0.086x) | 124.612 (0.488x) |
| ImageNet | 197×768×3072 | binary | 76.950 (1.000x) | 124.052 (0.620x) | 695.439 (0.111x) | 90.228 (0.853x) |
| ImageNet | 197×768×3072 | ternary | 77.587 (1.000x) | 124.171 (0.625x) | 1267.419 (0.061x) | 162.634 (0.477x) |
| ImageNet | 197×3072×768 | binary | 45.811 (1.000x) | 134.395 (0.341x) | 421.701 (0.109x) | 76.242 (0.601x) |
| ImageNet | 197×3072×768 | ternary | 45.578 (1.000x) | 117.876 (0.387x) | 770.947 (0.059x) | 125.752 (0.362x) |
| COCO | 1600×768×768 | binary | 112.851 (1.000x) | 217.557 (0.519x) | 857.651 (0.132x) | 287.066 (0.393x) |
| COCO | 1600×768×768 | ternary | 112.799 (1.000x) | 217.758 (0.518x) | 1497.323 (0.075x) | 287.096 (0.393x) |
| COCO | 1600×768×2304 | binary | 319.437 (1.000x) | 625.291 (0.511x) | 2179.994 (0.147x) | 835.208 (0.382x) |
| COCO | 1600×768×2304 | ternary | 319.514 (1.000x) | 625.666 (0.511x) | 4138.596 (0.077x) | 835.141 (0.383x) |
| COCO | 1600×768×3072 | binary | 422.459 (1.000x) | 825.936 (0.511x) | 3734.248 (0.113x) | 1113.325 (0.379x) |
| COCO | 1600×768×3072 | ternary | 422.641 (1.000x) | 826.512 (0.511x) | 7513.383 (0.056x) | 1113.100 (0.380x) |
| COCO | 1600×3072×768 | binary | 377.297 (1.000x) | 733.579 (0.514x) | 2368.324 (0.159x) | 809.188 (0.466x) |
| COCO | 1600×3072×768 | ternary | 378.908 (1.000x) | 733.644 (0.516x) | 4489.976 (0.084x) | 809.247 (0.468x) |

## 4. Suite 级汇总

下表把每个 suite 的 projection/QKV/FC1/FC2 各执行一次后求和；它是 kernel suite aggregate，不等同于完整模型端到端延迟。

| Suite | spike | CUTLASS us | BitBLAS us | APNN-TC us | Ours us | BitBLAS/CUTLASS | APNN/CUTLASS | Ours/CUTLASS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ImageNet ViT-B | binary | 211.709 | 434.314 | 1662.121 | 319.455 | 0.487x | 0.127x | 0.663x |
| ImageNet ViT-B | ternary | 206.605 | 418.221 | 3000.850 | 493.936 | 0.494x | 0.069x | 0.418x |
| COCO ViTDet | binary | 1232.044 | 2402.363 | 9140.216 | 3044.787 | 0.513x | 0.135x | 0.405x |
| COCO ViTDet | ternary | 1233.862 | 2403.580 | 17639.278 | 3044.584 | 0.513x | 0.070x | 0.405x |

## 5. 性能解析

### 5.1 按 spike 类型的总体表现

| spike | CUTLASS | BitBLAS | APNN-TC | Ours |
|---|---:|---:|---:|---:|
| binary | 1.000x | 0.489x | 0.139x | 0.501x |
| ternary | 1.000x | 0.484x | 0.073x | 0.398x |

这些数值是相对 CUTLASS 的几何平均，`<1x` 表示比 CUTLASS 慢。峰值 dense-equivalent logical TOPS 分别为：CUTLASS W4A4 20.395，BitBLAS W4A4 10.292，APNN-TC A1W4 3.188，Ours W4A1/A2 12.192。

### 5.2 为什么 CUTLASS 最快

Orin SM87 原生支持 `mma.sync.m16n8k64.s4.s4.s32`。本次 CUTLASS 路径以 `64×128×128` CTA、`32×64×128` warp tile 和 3-stage pipeline 一次完成 signed W4A4 GEMM；它既不按 weight bit-plane 展开，也不需要 signed correction，因此在 16/16 个聚合点上最快。低于 4 bit 的输入存储量更小，但只有在执行次数、tile 利用率和 epilogue 开销也同步下降时，才会转化成低延迟。

### 5.3 BitBLAS：正确性优先的 Orin 调度代价

BitBLAS 的总体几何平均为 `0.487x`。它同样执行原生 s4 Tensor Core 指令，但为消除 upstream 4-warp/双缓冲调度在本机的非确定性错误，正式结果采用 `32×32×K64` 单 warp、无异步 pipeline 的稳定配置。这样减少了跨 warp 协作，却同时降低了 B tile 重用、每 CTA 工作量和 load/compute overlap。所以该数字是当前已验证正确的 BitBLAS-Orin 结果，不应解释为 BitBLAS 经完整硬件感知 autotune 后的性能上限。

### 5.4 APNN-TC：bit-plane 与 signed/ternary 完整语义的成本

APNN-TC ternary/binary 延迟比的 8-shape 几何平均为 `1.864x`。binary 已需要 W1A4 core 加一次 signed correction；ternary 需要 positive/negative 两次 core 再校正。此外 W4 在 bit-serial core 中按四个 plane 累加，不能等价为一次原生 s4 MMA。因此 ternary 的 3 个 CUDA launch 以及接近双倍 core 工作量主导了结果；只报单次 upstream core 会遗漏完成 signed SKS 合同所需的成本。

### 5.5 Ours：W4A1 有效，但随机元素稀疏没有 tile-skip 收益

Ours 在 binary 上的几何平均为 `0.501x`，ternary 为 `0.398x`。20 个 ImageNet binary case 使用 W4A1 positive-only consumer，其余 60 个 case 使用 dense W4A2。W4A1 避免 negative plane，使 ImageNet QKV/FC1 相比通用 W4A2 明显下降；ternary 则必须处理 P/N 两极。

SKS 当前 spike 是约 10% density 的独立随机元素。对一个 M16×K256 tile，其完全为空的概率约为 `0.9^4096 ≈ 3.8e-188`，所以几乎没有可跳过的整 tile。这解释了 sign-aware route 为何是负优化，也解释了 90% 元素为零却没有得到接近 10x kernel 加速。Ours 的优势依赖真实 SNN 的极性、时间步和块级聚集结构；仅保留真实 shape、但用独立随机值的 SKS 不能代表这些结构。

### 5.6 与端到端结果的关系

本表不与 S11.1/S12.1 的端到端加速矛盾：端到端版本还融合 spike producer、状态更新、量化/epilogue，并利用真实网络的逐层逐时间步分布；本实验刻意排除packing 和模型图，只比较预打包 GEMM。若要把 SKS 用于论文中的 sparsity 结论，下一版应增加从真实 checkpoint 抓取的 activation trace，而不只使用独立随机binary/ternary 矩阵。

## 6. 正确性、重复性与容量

| backend | 最大逐元素误差 | repeat 间 CV 中位数 | 计时批内 CV 中位数 |
|---|---:|---:|---:|
| CUTLASS W4A4 | 0 | 3.186% | 0.148% |
| BitBLAS W4A4 | 0 | 0.960% | 0.192% |
| APNN-TC A1W4 | 0 | 1.583% | 0.059% |
| Ours W4A1/A2 | 0 | 0.182% | 0.161% |

BitBLAS 独立准入压力测试：final adapter: 0 errors in 1000 consecutive launches on 197x768x768 repeat-3 binary; upstream default: 132/1000 launches failed the same exact check。正式 80-case 测试还对每个 backend/case 在计时前后重复 exact check；因此表中的最大误差不是单次抽查。

运行期间 Linux `MemAvailable` 最低为 3.15 GiB，PyTorch CUDA allocator 最大 reserved 为 336.0 MiB。评测逐实例加载、校验、释放，并且外部库与 CUDA 扩展串行编译；未并发驻留多个大 shape，因此没有用吞吐换容量，也没有触发模型级 OOM。

## 7. W3--W8 覆盖解释

SKS 同时保存 W3--W8，但当前四方主表只报告 W4，因为它是四个现有仓库能够在不改变数学问题的前提下共同执行的原生交集。把 W3 塞进 INT4、把 W5--W7 塞进 INT8 后再写成“原生 W3/W5/W6/W7”会误导结论。

| backend | 本次实测 | 仓库/生产代码的其他能力 | 未进入四方主表的原因 |
|---|---|---|---|
| CUTLASS | signed W4A4 | signed INT4、INT8 | W3/W5--W7 只能升格存储 |
| BitBLAS | signed W4A4 | 多种 low-bit/dequant 配置 | 不同 bit 配置并非都保留 spike A1/A2 合同 |
| APNN-TC | A1×W4 + exact signed correction（上游 v78 W1A4） | 若干离散 A/W bit-plane 版本 | 非连续通用 W3--W8，且原始语义无符号 |
| Ours | binary M=197 为 signed W4A1，其余为 signed W4A2 | 生产 W4A2、W5A2；部分 shape 有 W4A1 专用路由 | 不支持通用 W3/W6--W8 |

因此本报告回答的是最严格的四方 kernel 对比；W5 可另做 Ours/BitBLAS/APNN 的三方补充实验，W3/W6--W8 应单列为“原生”或“升格”组，不能并入本表。

## 8. 环境与可复现性

| 项目 | 值 |
|---|---|
| GPU | Orin |
| compute capability | [8, 7] |
| SM 数 | 8 |
| PyTorch / CUDA | 2.5.0a0+872d972e41.nv24.08 / 12.6 |
| CUTLASS revision | `f7b19de32c5d1f3cedfc735c2849f12b537522ee` |
| BitBLAS revision | `0c51e34ac52747aa3f41f8157a253c2d489d2b11` |
| APNN-TC revision | `e4c0541eb04355a5c885e93e89294f6e15b01e07` |
| 功耗/时钟 | 25W；`jetson_clocks` 未锁定（无 root），以逐项稳态预热抑制 DVFS 偏差 |

温度快照（摄氏度）：

```json
{
  "before": {
    "cpu-thermal": 51.343,
    "gpu-thermal": 50.968,
    "soc0-thermal": 51.75,
    "soc1-thermal": 52.5,
    "soc2-thermal": 50.156,
    "tj-thermal": 52.5
  },
  "after": {
    "cpu-thermal": 57.343,
    "gpu-thermal": 57.906,
    "soc0-thermal": 57.281,
    "soc1-thermal": 57.218,
    "soc2-thermal": 56.375,
    "tj-thermal": 57.531
  }
}
```

功耗模式查询：

```text
NV Power Mode: 25W
1
```

注意：当前 APNN-TC 上游仓库根目录没有声明许可证文件。本地研究评测使用其已锁定revision；如果后续要分发适配后的源码或二进制，需要先向上游确认授权。

复现命令：

```bash
cd /home/icrg/spikesprint_orin_20260815/bgemm_bench
export PATH=/home/icrg/spikesprint_orin_20260815/.venv/bin:/usr/local/cuda-12.6/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.6
export TORCH_CUDA_ARCH_LIST=8.7
export MAX_JOBS=1
python scripts/benchmark_sks_four_kernels.py
python scripts/report_sks_four_kernels.py
```

原始逐实例、逐 timing batch 数据保存在 `/home/icrg/spikesprint_orin_20260815/bgemm_bench/results/sks_four_kernel_w4_orin.json`；本报告不以四舍五入后的表格作为原始证据。

## 9. 结论边界

这是 prepacked kernel-level experiment，不包含在线 packing、网络其余算子、框架调度和数据搬运，因此不能直接替代此前 ImageNet 的 S11.1/S12.1 端到端结果。它适合回答“相同真实 GEMM shape 下各低比特 kernel 的计算效率”，端到端结论仍应使用完整模型CUDA Graph 与相同 checkpoint/样本协议。
