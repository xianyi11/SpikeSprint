#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


INK = "#18333A"
NAVY = "#254B6E"
ORANGE = "#E1673E"
TEAL = "#2F7D75"
GOLD = "#D9A441"
MUTED = "#68777A"
GRID = "#CCD5D2"
PAPER = "#F8F5EE"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            # Matplotlib indexes the first face of Debian's CJK TTC as "JP";
            # that face still contains the complete Simplified Chinese glyph set.
            "font.sans-serif": ["Noto Sans CJK JP", "Noto Sans", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _finish_axis(axis) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)


def _save(figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_dir / f"{stem}.{suffix}",
            dpi=240 if suffix == "png" else None,
            bbox_inches="tight",
            facecolor=PAPER,
        )
    plt.close(figure)


def plot_elastic_latency(result_root: Path, output_dir: Path) -> None:
    tasks = (
        ("Nexar 碰撞预警", result_root / "smoke/nexar_deployment_latency.json"),
        ("ViTFly 无人机避障", result_root / "smoke/vitfly_deployment_latency.json"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.1), sharex=True)
    timesteps = np.arange(1, 5)

    for axis, (title, path) in zip(axes, tasks, strict=True):
        data = _load(path)
        snn = [data["s11_1"][f"T{step}"] for step in timesteps]
        p50 = np.asarray([row["p50_ms"] for row in snn])
        p95 = np.asarray([row["p95_ms"] for row in snn])
        p99 = np.asarray([row["p99_ms"] for row in snn])
        qann = data["qann"]

        axis.fill_between(
            timesteps,
            p50,
            p95,
            color=ORANGE,
            alpha=0.18,
            linewidth=0,
            label="S11.1 p50–p95",
        )
        axis.plot(
            timesteps,
            p50,
            color=ORANGE,
            linewidth=2.8,
            marker="o",
            markersize=7,
            markeredgecolor=PAPER,
            markeredgewidth=1.2,
            label="S11.1 p50",
        )
        axis.scatter(
            timesteps,
            p99,
            color=ORANGE,
            marker="_",
            s=105,
            linewidths=2,
            label="S11.1 p99",
            zorder=4,
        )
        axis.axhspan(
            qann["p50_ms"], qann["p95_ms"], color=NAVY, alpha=0.12, linewidth=0
        )
        axis.axhline(
            qann["p50_ms"], color=NAVY, linewidth=2.3, linestyle="--", label="W4 QANN p50"
        )
        axis.axhline(
            qann["p99_ms"], color=NAVY, linewidth=1.2, linestyle=":", label="W4 QANN p99"
        )
        saving = qann["p50_ms"] - p50[0]
        axis.annotate(
            f"T1 提前 {saving:.3f} ms",
            xy=(1, p50[0]),
            xytext=(1.32, p50[0] + 0.62),
            arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.1},
            fontsize=10,
            fontweight="bold",
        )
        axis.set_title(title, loc="left", pad=12)
        axis.set_xlabel("SNN 内部 timestep（累计执行）")
        axis.set_ylabel("响应延迟（ms）")
        axis.set_xticks(timesteps, [f"T{step}" for step in timesteps])
        upper = max(float(p99.max()), qann["p99_ms"])
        axis.set_ylim(0, upper * 1.16)
        _finish_axis(axis)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055),
        fontsize=9.2,
    )
    figure.suptitle(
        "SpikeSprint Elastic Inference：首个可行动输出显著早于完整 QANN",
        fontsize=15,
        fontweight="bold",
        y=1.13,
    )
    figure.text(
        0.5,
        -0.015,
        "RTX 4090 · batch=1 · 20 次预热 + 200 个真实样本 · 阴影为 p50–p95，短横线为 p99\n"
        "注意：任务头仅完成单 batch smoke 训练；该图证明响应时序，不代表正式精度–延迟 Pareto。",
        ha="center",
        va="top",
        color=MUTED,
        fontsize=9.3,
    )
    figure.subplots_adjust(top=0.84, bottom=0.18, wspace=0.24)
    _save(figure, output_dir, "spikesprint_elastic_latency_smoke")


def _label_bars(axis, bars, *, percent: bool = False) -> None:
    for bar in bars:
        value = bar.get_height()
        label = f"{value * 100:.1f}%" if percent else f"{value:.3f}"
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def plot_published_references(result_root: Path, output_dir: Path) -> None:
    near = _load(result_root / "robot_collision/published_vgg_reference.json")
    vit = _load(result_root / "uav_obstacle/published_vit_reference.json")
    vitlstm = _load(result_root / "uav_obstacle/published_vitlstm_reference.json")

    figure, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))

    near_error = [near["metrics"]["mae_s"], near["metrics"]["rmse_s"]]
    bars = axes[0].bar(["MAE", "RMSE"], near_error, color=[TEAL, NAVY], width=0.58)
    _label_bars(axes[0], bars)
    axes[0].set_title("NearCollision：TTC 回归", loc="left")
    axes[0].set_ylabel("误差（秒，越低越好）")
    axes[0].set_ylim(0, max(near_error) * 1.22)
    axes[0].text(
        0.02,
        0.96,
        f"发布六帧 VGG · n={near['samples']:,}",
        transform=axes[0].transAxes,
        va="top",
        color=MUTED,
        fontsize=9.2,
    )
    _finish_axis(axes[0])

    boundaries = np.arange(2)
    recall = [
        near["metrics"]["recall_ttc_lt_1s"],
        near["metrics"]["recall_ttc_lt_2s"],
    ]
    fpr = [
        near["metrics"]["fpr_ttc_ge_1s"],
        near["metrics"]["fpr_ttc_ge_2s"],
    ]
    width = 0.34
    recall_bars = axes[1].bar(boundaries - width / 2, recall, width, color=TEAL, label="Recall")
    fpr_bars = axes[1].bar(boundaries + width / 2, fpr, width, color=GOLD, label="FPR")
    _label_bars(axes[1], recall_bars, percent=True)
    _label_bars(axes[1], fpr_bars, percent=True)
    axes[1].set_title("NearCollision：危险判定", loc="left")
    axes[1].set_ylabel("比例")
    axes[1].set_xticks(boundaries, ["TTC < 1 s", "TTC < 2 s"])
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="upper right")
    _finish_axis(axes[1])

    x = np.arange(2)
    width = 0.34
    mae = [vit["metrics"]["velocity_mae"], vitlstm["metrics"]["velocity_mae"]]
    rmse = [vit["metrics"]["velocity_rmse"], vitlstm["metrics"]["velocity_rmse"]]
    mae_bars = axes[2].bar(x - width / 2, mae, width, color=TEAL, label="MAE")
    rmse_bars = axes[2].bar(x + width / 2, rmse, width, color=NAVY, label="RMSE")
    _label_bars(axes[2], mae_bars)
    _label_bars(axes[2], rmse_bars)
    axes[2].set_title("ViTFly：发布策略质量", loc="left")
    axes[2].set_ylabel("归一化速度误差（越低越好）")
    axes[2].set_xticks(x, ["ViT", "ViT-LSTM"])
    axes[2].set_ylim(0, max(rmse) * 1.28)
    axes[2].legend(loc="upper right")
    axes[2].text(
        0.02,
        0.96,
        f"完整验证集 · n={vit['samples']:,}",
        transform=axes[2].transAxes,
        va="top",
        color=MUTED,
        fontsize=9.2,
    )
    _finish_axis(axes[2])

    figure.suptitle(
        "上游发布模型：完整数据集质量复现",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    figure.text(
        0.5,
        -0.025,
        "这些结果用于确认数据与任务定义；不同 benchmark 的指标不可横向比较，也不是 SpikeSprint 的收敛精度。",
        ha="center",
        color=MUTED,
        fontsize=9.3,
    )
    figure.subplots_adjust(top=0.84, bottom=0.17, wspace=0.28)
    _save(figure, output_dir, "published_reference_quality")


def plot_formal_accuracy_latency(result_root: Path, output_dir: Path) -> None:
    nexar_quality = _load(result_root / "formal/nexar_deployed_quality/summary.json")
    vitfly_quality = _load(result_root / "formal/vitfly_deployed_quality/summary.json")
    nexar_latency = _load(result_root / "formal/nexar_p3_s11_1_latency.json")
    vitfly_latency = _load(result_root / "formal/vitfly_p3_s11_1_latency.json")
    published_vitfly = _load(
        result_root / "uav_obstacle/published_vitlstm_reference.json"
    )

    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    methods = ["deployed-P3-W4A4-QANN"] + [
        f"deployed-S11.1-T{step}" for step in range(1, 5)
    ]
    colors = [NAVY] + [ORANGE] * 4
    markers = ["D"] + ["o"] * 4

    nexar_x = [nexar_latency["qann"]["p50_ms"]] + [
        nexar_latency["s11_1"][f"T{step}"]["p50_ms"] for step in range(1, 5)
    ]
    nexar_y = [
        nexar_quality["metrics"][method]["metrics_at_recall95"]["ap"]
        for method in methods
    ]
    for index, (x_value, y_value) in enumerate(zip(nexar_x, nexar_y, strict=True)):
        axes[0].scatter(
            x_value,
            y_value,
            color=colors[index],
            marker=markers[index],
            s=82,
            edgecolor=PAPER,
            linewidth=1.2,
            zorder=3,
        )
        axes[0].annotate(
            "P3" if index == 0 else f"T{index}",
            (x_value, y_value),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].plot(nexar_x[1:], nexar_y[1:], color=ORANGE, alpha=0.55)
    axes[0].set_title("Nexar：预警精度–响应延迟", loc="left")
    axes[0].set_xlabel("p50 GPU 延迟（ms）")
    axes[0].set_ylabel("Average Precision（越高越好）")
    _finish_axis(axes[0])

    vitfly_x = [vitfly_latency["qann"]["p50_ms"]] + [
        vitfly_latency["s11_1"][f"T{step}"]["p50_ms"] for step in range(1, 5)
    ]
    vitfly_y = [
        vitfly_quality["metrics"][method]["velocity_rmse"] for method in methods
    ]
    for index, (x_value, y_value) in enumerate(zip(vitfly_x, vitfly_y, strict=True)):
        axes[1].scatter(
            x_value,
            y_value,
            color=colors[index],
            marker=markers[index],
            s=82,
            edgecolor=PAPER,
            linewidth=1.2,
            zorder=3,
        )
        axes[1].annotate(
            "P3" if index == 0 else f"T{index}",
            (x_value, y_value),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].plot(vitfly_x[1:], vitfly_y[1:], color=ORANGE, alpha=0.55)
    reference_x = published_vitfly["latency_batch1"]["p50_ms"]
    reference_y = published_vitfly["metrics"]["velocity_rmse"]
    axes[1].scatter(reference_x, reference_y, color=TEAL, marker="*", s=145, zorder=3)
    axes[1].annotate(
        "发布 ViT-LSTM",
        (reference_x, reference_y),
        xytext=(7, -13),
        textcoords="offset points",
        fontsize=8.8,
        color=TEAL,
    )
    axes[1].set_title("ViTFly：控制精度–响应延迟", loc="left")
    axes[1].set_xlabel("p50 GPU 延迟（ms）")
    axes[1].set_ylabel("速度 RMSE（越低越好）")
    _finish_axis(axes[1])

    figure.suptitle(
        "SpikeSprint 正式全验证集 Accuracy–Latency",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    figure.text(
        0.5,
        -0.02,
        "P3 与 S11.1 使用同一任务头；SNN 的 T1–T4 为同一观测内的累计计算。",
        ha="center",
        color=MUTED,
        fontsize=9.3,
    )
    figure.subplots_adjust(top=0.84, bottom=0.16, wspace=0.28)
    _save(figure, output_dir, "spikesprint_formal_accuracy_latency")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize verified SpikeSprint benchmark results")
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--result-root", type=Path, default=project / "results")
    parser.add_argument("--output-dir", type=Path, default=project / "figures")
    args = parser.parse_args()
    _configure_plotting()
    plot_elastic_latency(args.result_root, args.output_dir)
    plot_published_references(args.result_root, args.output_dir)
    formal_inputs = (
        args.result_root / "formal/nexar_deployed_quality/summary.json",
        args.result_root / "formal/vitfly_deployed_quality/summary.json",
        args.result_root / "formal/nexar_p3_s11_1_latency.json",
        args.result_root / "formal/vitfly_p3_s11_1_latency.json",
    )
    if all(path.is_file() for path in formal_inputs):
        plot_formal_accuracy_latency(args.result_root, args.output_dir)
    for path in sorted(args.output_dir.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
