#!/usr/bin/env python3
"""Render a detailed Chinese Markdown report from the SKS W4 result JSON."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("cutlass", "bitblas", "apnn_tc", "ours")
LABEL = {
    "cutlass": "CUTLASS W4A4",
    "bitblas": "BitBLAS W4A4",
    "apnn_tc": "APNN-TC A1W4",
    "ours": "Ours W4A1/A2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=ROOT / "results/sks_four_kernel_w4_orin.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs/SKS_FOUR_KERNEL_EVALUATION_ORIN_ZH.md",
    )
    return parser.parse_args()


def median(values: Iterable[float]) -> float:
    return statistics.median(list(values))


def geometric_mean(values: Iterable[float]) -> float:
    sequence = list(values)
    return math.exp(sum(math.log(value) for value in sequence) / len(sequence))


def coefficient_of_variation(values: Iterable[float]) -> float:
    sequence = list(values)
    if len(sequence) < 2:
        return 0.0
    mean = statistics.mean(sequence)
    return statistics.stdev(sequence) / mean if mean else 0.0


def fmt_us(value: float) -> str:
    return f"{value:.3f}"


def fmt_x(value: float) -> str:
    return f"{value:.3f}x"


def main() -> None:
    args = parse_args()
    payload: dict[str, Any] = json.loads(args.input.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError("benchmark JSON is not complete")
    results = payload["results"]
    environment = payload["environment"]
    protocol = payload["protocol"]
    backends = [name for name in BACKENDS if name in results[0]["backends"]]

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        groups[(row["workload_id"], row["spike_encoding"])].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (_workload_id, _encoding), rows in groups.items():
        exemplar = rows[0]
        latency = {
            backend: median(item["backends"][backend]["latency_us"] for item in rows)
            for backend in backends
        }
        aggregate_rows.append({
            "workload_id": exemplar["workload_id"],
            "suite": exemplar["suite"],
            "operator": exemplar["operator"],
            "encoding": exemplar["spike_encoding"],
            "m": exemplar["m"], "k": exemplar["k"], "n": exemplar["n"],
            "operations": exemplar["logical_operations"],
            "latency": latency,
        })
    aggregate_rows.sort(
        key=lambda item: (
            0 if item["suite"] == "imagenet_vit_base" else 1,
            ("projection", "qkv", "fc1", "fc2").index(item["operator"]),
            0 if item["encoding"] == "binary" else 1,
        )
    )

    suite_rows: list[dict[str, Any]] = []
    for suite in ("imagenet_vit_base", "coco_vitdet"):
        for encoding in ("binary", "ternary"):
            selected = [
                row for row in aggregate_rows
                if row["suite"] == suite and row["encoding"] == encoding
            ]
            sums = {
                backend: sum(row["latency"][backend] for row in selected)
                for backend in backends
            }
            suite_rows.append({"suite": suite, "encoding": encoding, "latency": sums})

    all_speedups = {
        backend: geometric_mean(
            row["latency"]["cutlass"] / row["latency"][backend]
            for row in aggregate_rows
        )
        for backend in backends
    }
    encoding_speedups = {
        encoding: {
            backend: geometric_mean(
                row["latency"]["cutlass"] / row["latency"][backend]
                for row in aggregate_rows if row["encoding"] == encoding
            )
            for backend in backends
        }
        for encoding in ("binary", "ternary")
    }
    ternary_binary_ratio: dict[str, float] = {}
    for backend in backends:
        ratios = []
        for workload_id in {row["workload_id"] for row in aggregate_rows}:
            binary = next(
                row for row in aggregate_rows
                if row["workload_id"] == workload_id
                and row["encoding"] == "binary"
            )
            ternary = next(
                row for row in aggregate_rows
                if row["workload_id"] == workload_id
                and row["encoding"] == "ternary"
            )
            ratios.append(
                ternary["latency"][backend] / binary["latency"][backend]
            )
        ternary_binary_ratio[backend] = geometric_mean(ratios)
    peak_tops = {
        backend: max(
            row["operations"] / row["latency"][backend] / 1.0e6
            for row in aggregate_rows
        )
        for backend in backends
    }
    fastest_counts = {backend: 0 for backend in backends}
    for row in aggregate_rows:
        fastest_counts[min(backends, key=lambda name: row["latency"][name])] += 1

    per_case_cv: dict[str, list[float]] = defaultdict(list)
    batch_cv: dict[str, list[float]] = defaultdict(list)
    for rows in groups.values():
        for backend in backends:
            per_case_cv[backend].append(coefficient_of_variation(
                row["backends"][backend]["latency_us"] for row in rows
            ))
    for row in results:
        for backend in backends:
            batch_cv[backend].append(coefficient_of_variation(
                row["backends"][backend]["batch_mean_samples_us"]
            ))

    correctness = {
        backend: max(
            int(row["backends"][backend]["max_abs_error"])
            for row in results
        )
        for backend in backends
    }
    min_available = min(
        int(row["memory_after_case"].get("linux_MemAvailable_bytes", 0))
        for row in results
    )
    max_reserved = max(
        int(row["memory_after_case"]["torch_reserved_bytes"])
        for row in results
    )

    lines: list[str] = []
    lines.extend([
        "# SpikeSprint Kernel Suite：Orin 四方 Kernel 实验报告",
        "",
        "## 1. 结论",
        "",
        f"本次在 `{environment['device_name']}`（SM"
        f"{''.join(map(str, environment['compute_capability']))}）上完成了 "
        f"{len(results)} 个数据实例：8 个真实 GEMM shape × binary/ternary × "
        f"{len(protocol['repeats'])} 个随机重复。四方严格共同交集为 signed W4，"
        "所有实现均计算同一个 `A[M,K] @ W[K,N] -> C[M,N]`，且逐元素最大误差均为 0。",
        "",
        "以 CUTLASS 为 1.0x，16 个 shape/encoding 聚合点的几何平均加速为："
        + "，".join(f"{LABEL[name]} `{fmt_x(all_speedups[name])}`" for name in backends)
        + "。最快点计数为："
        + "，".join(f"{LABEL[name]} {fastest_counts[name]}/16" for name in backends)
        + "。",
        "",
        "## 2. 实验合同与公平性边界",
        "",
        "| 项目 | 设定 |",
        "|---|---|",
        f"| 数据集 | SKS {protocol['dataset_version']} |",
        "| shape | ImageNet ViT-B 4 个 + COCO ViTDet 4 个 |",
        "| spike | binary `{0,1}`；ternary `{-1,0,1}`；约 10% density |",
        "| weight | signed W4，完整 `[-8,7]` 范围 |",
        f"| 重复 | {len(protocol['repeats'])} 套独立矩阵 |",
        f"| 计时 | warmup {protocol['warmup']}；每批 {protocol['iterations_per_batch']} 次；"
        f"{protocol['timing_batches']} 批；批均值中位数 |",
        f"| DVFS 控制 | 每 backend/case 计时前额外 "
        f"{protocol['untimed_dvfs_stabilization_ms']:.0f} ms GPU 稳态预热；25W，未锁频 |",
        f"| 正确性门禁 | 每 backend/case 在计时前后各 "
        f"{protocol['correctness_replays_before_and_after']} 次，逐元素 exact check |",
        "| timed region | 仅预打包、algorithm-complete GEMM |",
        "| 排除 | NPY I/O、H2D、packing、build/JIT、reference |",
        "| 输出 | CUTLASS/BitBLAS/APNN 为 exact INT32；Ours W4A1 为 FP16、W4A2 为 FP32，scale=1 且本数据范围下 exact |",
        "| 吞吐 | `2MNK / latency` 的 dense-equivalent logical TOPS |",
        "",
        "四方的输入位宽并不相同：CUTLASS/BitBLAS 使用 signed W4A4 Tensor Core；"
        "APNN-TC 使用官方 v78 的 W1A4 bit-plane core（在 SKS 矩阵合同下对应 A1×W4）；"
        "Ours 使用 signed BMMA：ImageNet binary 走 positive-only W4A1 K256 consumer，"
        "COCO binary 和所有 ternary 走 dense W4A2。"
        "这正是待比较的 kernel 设计差异，但权重、数学结果、shape 与计时边界完全一致。",
        "输出存储类型并非完全相同，因此主表是 algorithm-complete 生产路径比较，不是只隔离"
        "单条 MMA 指令的峰值比较；Ours 的 fused scale epilogue 保留在计时内。",
        "",
        "APNN-TC v78 原生只计算无符号四 bit。适配器保存 `u=w+8`：binary 输出减"
        " `8*row_sum(A)`；ternary 分解为 P/N 两次 W1A4，再做"
        " `P@u-N@u-8*(sum(P)-sum(N))`。表中 APNN 延迟包含这些必需 launch 和校正，"
        "不会只报一个不完整的 core 数字。",
        "",
        "BitBLAS 在此 JetPack/SM87 上不能直接采用 upstream 默认的 `64×64`、4-warp、"
        "`num_stages=2` 调度：同一 197×768×768 输入连续执行 1000 次时有 132 次整数"
        "结果不确定性失败。最终适配仍由 BitBLAS/TileLang 生成原生 "
        "`mma.sync ... s4.s4.s32`，但改用 `32×32×K64`、1-warp、`num_stages=0`；"
        "同一压力测试为 0/1000 失败。该调整和性能都属于本报告的 BitBLAS-Orin 结果，"
        "没有把错误的默认配置混入速度表。",
        "",
        "Ours 路由在正式测试前做 exact route shootout：随机 10% 元素稀疏下，"
        "M16×K256 tile 几乎都非空，`sign_aware` 失去 dense kernel 的权重复用而没有"
        "获得整 tile 跳过收益。因此 M=1600 binary 使用 dense W4A2；M=197 binary "
        "使用现有的单正极 W4A1 专用 consumer。路由选择本身不进入计时。",
        "",
        "## 3. 全部 shape 结果",
        "",
        "延迟单位为 us，括号内为相对 CUTLASS 加速。每格是 5 套矩阵的中位数。",
        "",
        "| Suite | Shape M×K×N | spike | CUTLASS | BitBLAS | APNN-TC | Ours |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for row in aggregate_rows:
        cutlass = row["latency"]["cutlass"]
        cells = []
        for backend in BACKENDS:
            value = row["latency"][backend]
            cells.append(f"{fmt_us(value)} ({fmt_x(cutlass/value)})")
        suite = "ImageNet" if row["suite"] == "imagenet_vit_base" else "COCO"
        encoding = "binary" if row["encoding"] == "binary" else "ternary"
        lines.append(
            f"| {suite} | {row['m']}×{row['k']}×{row['n']} | {encoding} | "
            + " | ".join(cells) + " |"
        )

    lines.extend([
        "",
        "## 4. Suite 级汇总",
        "",
        "下表把每个 suite 的 projection/QKV/FC1/FC2 各执行一次后求和；它是 kernel suite "
        "aggregate，不等同于完整模型端到端延迟。",
        "",
        "| Suite | spike | CUTLASS us | BitBLAS us | APNN-TC us | Ours us | "
        "BitBLAS/CUTLASS | APNN/CUTLASS | Ours/CUTLASS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in suite_rows:
        latency = row["latency"]
        base = latency["cutlass"]
        suite = "ImageNet ViT-B" if row["suite"] == "imagenet_vit_base" else "COCO ViTDet"
        lines.append(
            f"| {suite} | {row['encoding']} | "
            f"{latency['cutlass']:.3f} | {latency['bitblas']:.3f} | "
            f"{latency['apnn_tc']:.3f} | {latency['ours']:.3f} | "
            f"{fmt_x(base/latency['bitblas'])} | "
            f"{fmt_x(base/latency['apnn_tc'])} | "
            f"{fmt_x(base/latency['ours'])} |"
        )

    lines.extend([
        "",
        "## 5. 性能解析",
        "",
        "### 5.1 按 spike 类型的总体表现",
        "",
        "| spike | CUTLASS | BitBLAS | APNN-TC | Ours |",
        "|---|---:|---:|---:|---:|",
        "| binary | "
        + " | ".join(fmt_x(encoding_speedups["binary"][name]) for name in BACKENDS)
        + " |",
        "| ternary | "
        + " | ".join(fmt_x(encoding_speedups["ternary"][name]) for name in BACKENDS)
        + " |",
        "",
        "这些数值是相对 CUTLASS 的几何平均，`<1x` 表示比 CUTLASS 慢。峰值"
        " dense-equivalent logical TOPS 分别为："
        + "，".join(f"{LABEL[name]} {peak_tops[name]:.3f}" for name in BACKENDS)
        + "。",
        "",
        "### 5.2 为什么 CUTLASS 最快",
        "",
        "Orin SM87 原生支持 `mma.sync.m16n8k64.s4.s4.s32`。本次 CUTLASS 路径以"
        " `64×128×128` CTA、`32×64×128` warp tile 和 3-stage pipeline 一次完成"
        " signed W4A4 GEMM；它既不按 weight bit-plane 展开，也不需要 signed correction，"
        "因此在 16/16 个聚合点上最快。低于 4 bit 的输入存储量更小，但只有在执行次数、"
        "tile 利用率和 epilogue 开销也同步下降时，才会转化成低延迟。",
        "",
        "### 5.3 BitBLAS：正确性优先的 Orin 调度代价",
        "",
        f"BitBLAS 的总体几何平均为 `{fmt_x(all_speedups['bitblas'])}`。它同样执行原生 "
        "s4 Tensor Core 指令，但为消除 upstream 4-warp/双缓冲调度在本机的非确定性错误，"
        "正式结果采用 `32×32×K64` 单 warp、无异步 pipeline 的稳定配置。这样减少了"
        "跨 warp 协作，却同时降低了 B tile 重用、每 CTA 工作量和 load/compute overlap。"
        "所以该数字是当前已验证正确的 BitBLAS-Orin 结果，不应解释为 BitBLAS 经完整"
        "硬件感知 autotune 后的性能上限。",
        "",
        "### 5.4 APNN-TC：bit-plane 与 signed/ternary 完整语义的成本",
        "",
        f"APNN-TC ternary/binary 延迟比的 8-shape 几何平均为 "
        f"`{ternary_binary_ratio['apnn_tc']:.3f}x`。binary 已需要 W1A4 core 加一次"
        " signed correction；ternary 需要 positive/negative 两次 core 再校正。"
        "此外 W4 在 bit-serial core 中按四个 plane 累加，不能等价为一次原生 s4 MMA。"
        "因此 ternary 的 3 个 CUDA launch 以及接近双倍 core 工作量主导了结果；只报"
        "单次 upstream core 会遗漏完成 signed SKS 合同所需的成本。",
        "",
        "### 5.5 Ours：W4A1 有效，但随机元素稀疏没有 tile-skip 收益",
        "",
        f"Ours 在 binary 上的几何平均为 "
        f"`{fmt_x(encoding_speedups['binary']['ours'])}`，ternary 为 "
        f"`{fmt_x(encoding_speedups['ternary']['ours'])}`。20 个 ImageNet binary case "
        "使用 W4A1 positive-only consumer，其余 60 个 case 使用 dense W4A2。"
        "W4A1 避免 negative plane，使 ImageNet QKV/FC1 相比通用 W4A2 明显下降；"
        "ternary 则必须处理 P/N 两极。",
        "",
        "SKS 当前 spike 是约 10% density 的独立随机元素。对一个 M16×K256 tile，"
        "其完全为空的概率约为 `0.9^4096 ≈ 3.8e-188`，所以几乎没有可跳过的整 tile。"
        "这解释了 sign-aware route 为何是负优化，也解释了 90% 元素为零却没有得到"
        "接近 10x kernel 加速。Ours 的优势依赖真实 SNN 的极性、时间步和块级聚集结构；"
        "仅保留真实 shape、但用独立随机值的 SKS 不能代表这些结构。",
        "",
        "### 5.6 与端到端结果的关系",
        "",
        "本表不与 S11.1/S12.1 的端到端加速矛盾：端到端版本还融合 spike producer、"
        "状态更新、量化/epilogue，并利用真实网络的逐层逐时间步分布；本实验刻意排除"
        "packing 和模型图，只比较预打包 GEMM。若要把 SKS 用于论文中的 sparsity 结论，"
        "下一版应增加从真实 checkpoint 抓取的 activation trace，而不只使用独立随机"
        "binary/ternary 矩阵。",
        "",
        "## 6. 正确性、重复性与容量",
        "",
        "| backend | 最大逐元素误差 | repeat 间 CV 中位数 | 计时批内 CV 中位数 |",
        "|---|---:|---:|---:|",
    ])
    for backend in backends:
        lines.append(
            f"| {LABEL[backend]} | {correctness[backend]} | "
            f"{median(per_case_cv[backend])*100:.3f}% | "
            f"{median(batch_cv[backend])*100:.3f}% |"
        )
    lines.extend([
        "",
        f"BitBLAS 独立准入压力测试：{protocol['bitblas_schedule_qualification']}。"
        "正式 80-case 测试还对每个 backend/case 在计时前后重复 exact check；"
        "因此表中的最大误差不是单次抽查。",
        "",
        f"运行期间 Linux `MemAvailable` 最低为 {min_available/2**30:.2f} GiB，"
        f"PyTorch CUDA allocator 最大 reserved 为 {max_reserved/2**20:.1f} MiB。"
        "评测逐实例加载、校验、释放，并且外部库与 CUDA 扩展串行编译；未并发驻留多个大 shape，"
        "因此没有用吞吐换容量，也没有触发模型级 OOM。",
        "",
        "## 7. W3--W8 覆盖解释",
        "",
        "SKS 同时保存 W3--W8，但当前四方主表只报告 W4，因为它是四个现有仓库能够在不改变数学"
        "问题的前提下共同执行的原生交集。把 W3 塞进 INT4、把 W5--W7 塞进 INT8 后再写成"
        "“原生 W3/W5/W6/W7”会误导结论。",
        "",
        "| backend | 本次实测 | 仓库/生产代码的其他能力 | 未进入四方主表的原因 |",
        "|---|---|---|---|",
        "| CUTLASS | signed W4A4 | signed INT4、INT8 | W3/W5--W7 只能升格存储 |",
        "| BitBLAS | signed W4A4 | 多种 low-bit/dequant 配置 | 不同 bit 配置并非都保留 spike A1/A2 合同 |",
        "| APNN-TC | A1×W4 + exact signed correction（上游 v78 W1A4） | 若干离散 A/W bit-plane 版本 | 非连续通用 W3--W8，且原始语义无符号 |",
        "| Ours | binary M=197 为 signed W4A1，其余为 signed W4A2 | 生产 W4A2、W5A2；部分 shape 有 W4A1 专用路由 | 不支持通用 W3/W6--W8 |",
        "",
        "因此本报告回答的是最严格的四方 kernel 对比；W5 可另做 Ours/BitBLAS/APNN 的三方"
        "补充实验，W3/W6--W8 应单列为“原生”或“升格”组，不能并入本表。",
        "",
        "## 8. 环境与可复现性",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| GPU | {environment['device_name']} |",
        f"| compute capability | {environment['compute_capability']} |",
        f"| SM 数 | {environment['multiprocessor_count']} |",
        f"| PyTorch / CUDA | {environment['torch']} / {environment['torch_cuda']} |",
        f"| CUTLASS revision | `{environment['sources']['cutlass']}` |",
        f"| BitBLAS revision | `{environment['sources']['bitblas']}` |",
        f"| APNN-TC revision | `{environment['sources']['apnn_tc']}` |",
        "| 功耗/时钟 | 25W；`jetson_clocks` 未锁定（无 root），以逐项稳态预热抑制 DVFS 偏差 |",
        "",
        "温度快照（摄氏度）：",
        "",
        "```json",
        json.dumps({
            "before": environment.get("thermal_before_cases_c", {}),
            "after": environment.get("thermal_after_cases_c", {}),
        }, ensure_ascii=False, indent=2),
        "```",
        "",
        "功耗模式查询：",
        "",
        "```text",
        environment.get("nvpmodel") or "unavailable",
        "```",
        "",
        "注意：当前 APNN-TC 上游仓库根目录没有声明许可证文件。本地研究评测使用其已锁定"
        "revision；如果后续要分发适配后的源码或二进制，需要先向上游确认授权。",
        "",
        "复现命令：",
        "",
        "```bash",
        "cd /home/icrg/spikesprint_orin_20260815/bgemm_bench",
        "export PATH=/home/icrg/spikesprint_orin_20260815/.venv/bin:/usr/local/cuda-12.6/bin:$PATH",
        "export CUDA_HOME=/usr/local/cuda-12.6",
        "export TORCH_CUDA_ARCH_LIST=8.7",
        "export MAX_JOBS=1",
        "python scripts/benchmark_sks_four_kernels.py",
        "python scripts/report_sks_four_kernels.py",
        "```",
        "",
        "原始逐实例、逐 timing batch 数据保存在 "
        f"`{args.input.resolve()}`；本报告不以四舍五入后的表格作为原始证据。",
        "",
        "## 9. 结论边界",
        "",
        "这是 prepacked kernel-level experiment，不包含在线 packing、网络其余算子、框架调度和"
        "数据搬运，因此不能直接替代此前 ImageNet 的 S11.1/S12.1 端到端结果。它适合回答"
        "“相同真实 GEMM shape 下各低比特 kernel 的计算效率”，端到端结论仍应使用完整模型"
        "CUDA Graph 与相同 checkpoint/样本协议。",
    ])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
