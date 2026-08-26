#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "results/720x1080"


def _metric(quality: dict, method: str, task: str) -> float:
    value = quality["metrics"][method]
    if task == "nexar":
        return value["metrics_at_recall95"]["ap"]
    return value["velocity_rmse"]


def main() -> None:
    summary = json.loads((RESULT_ROOT / "summary.json").read_text())
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK JP", "Noto Sans", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#F8F5EE",
            "axes.facecolor": "#F8F5EE",
            "pdf.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    methods = ["deployed-P3-W4A4-QANN"] + [
        f"deployed-S11.1-T{step}" for step in range(1, 5)
    ]
    colors = ["#254B6E"] + ["#E1673E"] * 4
    markers = ["s", "o", "o", "o", "o"]
    for axis, task, title, ylabel in (
        (axes[0], "nexar", "Nexar 720x1080", "Average Precision (higher is better)"),
        (axes[1], "vitfly", "ViTFly 720x1080", "Velocity RMSE (lower is better)"),
    ):
        quality = summary[task]["deployed_quality"]
        latency = summary[task]["latency"]
        xs = [latency["p3_w4a4_qann"]["p50_ms"]] + [
            latency["s11_1"][f"T{step}"]["p50_ms"] for step in range(1, 5)
        ]
        ys = [_metric(quality, method, task) for method in methods]
        axis.plot(xs[1:], ys[1:], color="#E1673E", alpha=0.55, linewidth=2)
        for index, (x_value, y_value) in enumerate(zip(xs, ys, strict=True)):
            axis.scatter(
                x_value,
                y_value,
                color=colors[index],
                marker=markers[index],
                s=82,
                edgecolor="#F8F5EE",
                linewidth=1.2,
                zorder=3,
            )
            axis.annotate(
                "P3" if index == 0 else f"T{index}",
                (x_value, y_value),
                xytext=(6, 6),
                textcoords="offset points",
                fontweight="bold",
            )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("p50 GPU latency (ms)")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#CCD5D2", alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "SpikeSprint native 720x1080 accuracy-latency",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        output = PROJECT_ROOT / f"figures/spikesprint_720x1080_accuracy_latency.{suffix}"
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=240 if suffix == "png" else None, bbox_inches="tight")
        print(output)
    plt.close(figure)


if __name__ == "__main__":
    main()
