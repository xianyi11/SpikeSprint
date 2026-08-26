#!/usr/bin/env python3
"""Plot the audited T4 bias-allocation checkpoint deployment frontier."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402


REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
S6_LATENCY = RESULTS / "biasalloc_t1_refine_s5_s6_latency_gpu0.json"
S0_LATENCY = RESULTS / "biasalloc_t1_refine_s0_s1_latency_gpu1.json"
S6_ACCURACY = (
    RESULTS
    / "biasalloc_t1_refine_s6_p2_imagenet50k_8gpu"
    / "summary.json"
)
S0_ACCURACY = (
    RESULTS
    / "biasalloc_t1_refine_s0_fp16_imagenet50k_8gpu"
    / "summary.json"
)
P2_LATENCY = RESULTS / "qann_p2/gpu0_20260805_m32n64_v1/p2_summary.json"
FP16_LATENCY = RESULTS / "qann_p1/gpu0_20260805_stable/a0.json"
FIGURE = (
    RESULTS
    / "figures"
    / "fig22_biasalloc_t1_refine_s6_p2_accuracy_latency_imagenet50k.png"
)
SUMMARY = RESULTS / "biasalloc_t1_refine_accuracy_latency_imagenet50k.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    s6_latency_source = load(S6_LATENCY)
    s0_latency_source = load(S0_LATENCY)
    s6_accuracy_source = load(S6_ACCURACY)
    s0_accuracy_source = load(S0_ACCURACY)
    p2_latency_source = load(P2_LATENCY)
    fp16_latency_source = load(FP16_LATENCY)

    timesteps = [1, 2, 3, 4]
    s6_latency = [
        float(row["timing"]["S6"]["median_ms"])
        for row in s6_latency_source["fixed_horizons"][:4]
    ]
    s0_latency = [
        float(row["timing"]["S0"]["median_ms"])
        for row in s0_latency_source["results"]
    ]
    s6_top1 = [
        float(row["top1"]) for row in s6_accuracy_source["s6"]["accuracy"]
    ]
    s0_top1 = [
        float(row["top1"]) for row in s0_accuracy_source["s0"]["accuracy"]
    ]
    p2_latency = float(
        p2_latency_source["paired_processes"]["p2_median_of_processes_ms"]
    )
    fp16_latency = float(fp16_latency_source["timing"]["median_ms"])
    p2_top1 = float(s6_accuracy_source["p2"]["accuracy"]["top1"])
    fp16_top1 = float(
        s0_accuracy_source["compiled_fp16"]["accuracy"]["top1"]
    )

    if (
        [int(row["timestep"]) for row in s6_accuracy_source["s6"]["accuracy"]]
        != timesteps
        or [int(row["timestep"]) for row in s0_accuracy_source["s0"]["accuracy"]]
        != timesteps
    ):
        raise RuntimeError("accuracy sources do not implement the audited T1-T4 contract")
    if s6_accuracy_source["snn_checkpoint"] != s0_accuracy_source["snn_checkpoint"]:
        raise RuntimeError("S0 and S6 use different AsyncT SNN checkpoints")
    if s6_accuracy_source["checkpoint"] != s0_accuracy_source["checkpoint"]:
        raise RuntimeError("S0 and S6 use different compact W4 checkpoints")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(15.5, 8.8), dpi=160)
    navy = "#355c8a"
    teal = "#007f73"
    orange = "#f57c00"
    red = "#c92f2f"

    ax.plot(
        s6_latency,
        s6_top1,
        color=teal,
        linewidth=3.2,
        marker="s",
        markersize=9,
        label="S6 SNN (allocator-aware Device-Tail, FP16/W4A2)",
    )
    ax.plot(
        s0_latency,
        s0_top1,
        color=navy,
        linewidth=2.7,
        linestyle="--",
        marker="o",
        markerfacecolor="white",
        markeredgewidth=2,
        markersize=8,
        label="S0 SNN (allocator-aware fixed graph, FP32 state/W4A2)",
    )
    ax.scatter(
        [p2_latency],
        [p2_top1],
        marker="D",
        s=220,
        color=orange,
        label="P2 QANN W4A4 (direct CUDA Graph)",
        zorder=5,
    )
    ax.scatter(
        [fp16_latency],
        [fp16_top1],
        marker="P",
        s=220,
        color=red,
        label="QANN compiled FP16 (torch.compile)",
        zorder=5,
    )

    for index, timestep in enumerate(timesteps):
        ax.annotate(
            f"T{timestep}",
            (s6_latency[index], s6_top1[index]),
            xytext=(7, 10 if index != 3 else -24),
            textcoords="offset points",
            color=teal,
            fontsize=12,
            fontweight="bold",
        )
        ax.annotate(
            f"S0 T{timestep}",
            (s0_latency[index], s0_top1[index]),
            xytext=(8, -22 if index < 3 else 8),
            textcoords="offset points",
            color=navy,
            fontsize=10.5,
            fontweight="bold",
        )

    ax.annotate(
        f"P2 QANN\n{p2_latency:.3f} ms / {p2_top1:.3f}%",
        (p2_latency, p2_top1),
        xytext=(45, -45),
        textcoords="offset points",
        color=orange,
        fontsize=12,
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": orange, "linewidth": 1.5},
    )
    ax.annotate(
        f"compiled FP16\n{fp16_latency:.3f} ms / {fp16_top1:.3f}%",
        (fp16_latency, fp16_top1),
        xytext=(45, 5),
        textcoords="offset points",
        color=red,
        fontsize=12,
        fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": red, "linewidth": 1.5},
    )

    ax.set_xscale("log")
    ticks = [0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0, 4.0]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
    ax.set_xlim(0.66, 4.3)
    ax.set_ylim(66.5, 78.2)
    ax.set_xlabel("Latency (ms / image, log scale)", fontsize=14)
    ax.set_ylabel("ImageNet Top-1 accuracy (%)", fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Bias-allocated T1-refined checkpoint: S0/S6 anytime frontiers vs QANN",
        fontsize=20,
        fontweight="bold",
        pad=26,
    )
    ax.text(
        0.5,
        1.015,
        "Audited T=4 contract and complete ImageNet validation set (N=50,000)",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12.5,
        color="#4d6673",
    )
    ax.legend(loc="lower right", fontsize=11, frameon=True)
    fig.text(
        0.5,
        0.018,
        "Latency contracts differ: S6 uses Device-Tail host wall time; S0 uses CUDA events around a fixed graph. "
        "P2/compiled-FP16 use resident-input-to-logits CUDA events.",
        ha="center",
        fontsize=9.5,
        color="#55717f",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "schema_version": 1,
        "experiment": "biasalloc_t1_refine_s0_s6_vs_qann_imagenet50k",
        "timesteps": timesteps,
        "snn_checkpoint": s6_accuracy_source["snn_checkpoint"],
        "compact_w4_checkpoint": s6_accuracy_source["checkpoint"],
        "metrics": {
            "s6": {"latency_ms": s6_latency, "top1": s6_top1},
            "s0": {"latency_ms": s0_latency, "top1": s0_top1},
            "p2": {"latency_ms": p2_latency, "top1": p2_top1},
            "compiled_fp16": {
                "latency_ms": fp16_latency,
                "top1": fp16_top1,
            },
        },
        "sources": [
            str(path.relative_to(REPO))
            for path in (
                S6_LATENCY,
                S0_LATENCY,
                S6_ACCURACY,
                S0_ACCURACY,
                P2_LATENCY,
                FP16_LATENCY,
            )
        ],
        "figure": str(FIGURE.relative_to(REPO)),
    }
    SUMMARY.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {FIGURE}")
    print(f"WROTE {SUMMARY}")


if __name__ == "__main__":
    main()
