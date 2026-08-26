#!/usr/bin/env python3
"""Draw protocol-correct QANN and true bit-serial W3A2 results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"


def graph_ms(payload: dict) -> list[float]:
    return [
        float(case["timing"]["graph_replay"]["wall"]["mean_ms"])
        for case in sorted(payload["cases"], key=lambda item: item["horizon"])
    ]


def main() -> None:
    qann = json.loads(
        (
            RESULTS
            / "qann_w4a4_fair_compiled_imagenet1k_seed1701_gpu3.json"
        ).read_text()
    )
    snn = json.loads(
        (RESULTS / "snn_final_optimized_gpu2_t1_t8.json").read_text()
    )
    s8 = json.loads(
        (RESULTS / "snn_s8aa_bitserial_ab_gpu2.json").read_text()
    )
    w3 = json.loads(
        (RESULTS / "snn_w3a2_bitserial_ab_gpu2.json").read_text()
    )
    compact = json.loads(
        (RESULTS / "snn_w3a2_bitserial_compact_ab_gpu2.json").read_text()
    )
    frontier_csv = (
        RESULTS
        / "deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final"
        / "frontier.csv"
    )
    snn_accuracy = [
        float(row["top1_accuracy"])
        for row in csv.DictReader(frontier_csv.open())
        if row["variant"] == "snn_sparse_bitpack"
    ]
    if len(snn_accuracy) != 8:
        raise RuntimeError("expected eight SNN accuracy points")

    latency = qann["latency"]
    accuracy = qann["accuracy"]
    fp16_acc = float(accuracy["w4_dequant_fp16_top1"])
    w4a4_acc = float(accuracy["w4a4_top1"])
    compile_fp16 = float(
        latency["compile_fp16_max_autotune"]["median_ms"]
    )
    compile_w4a4 = float(
        latency["compile_w4a4_max_autotune"]["median_ms"]
    )
    graph_fp16 = float(latency["graph_fp16"]["median_ms"])
    graph_w4a4 = float(latency["graph_w4a4"]["median_ms"])
    snn_ms = graph_ms(snn)

    teal, navy, orange, gray = "#00897b", "#172033", "#ef6c00", "#607d8b"
    fig, (qax, sax) = plt.subplots(1, 2, figsize=(13.2, 5.7))

    qax.plot(
        [compile_fp16, compile_w4a4],
        [fp16_acc, w4a4_acc],
        color=navy,
        lw=1.8,
        marker="o",
        ms=9,
        label="compile vs compile",
    )
    qax.plot(
        [graph_fp16, graph_w4a4],
        [fp16_acc, w4a4_acc],
        color=orange,
        lw=1.8,
        marker="s",
        ms=9,
        label="raw Graph vs raw Graph",
    )
    for x, y, text, color in (
        (compile_fp16, fp16_acc, "FP16 compile", navy),
        (compile_w4a4, w4a4_acc, "W4A4 compile", navy),
        (graph_fp16, fp16_acc, "FP16 Graph", orange),
        (graph_w4a4, w4a4_acc, "W4A4 Graph", orange),
    ):
        qax.annotate(
            text,
            (x, y),
            xytext=(5, 7 if "FP16" in text else -15),
            textcoords="offset points",
            color=color,
            fontsize=9,
        )
    qax.set(
        xlabel="Forward-only latency (ms / image)",
        ylabel="ImageNet Top-1 (%)",
        title="QANN: compare only equal optimization levels",
        xlim=(0.8, 2.3),
        ylim=(75.8, 78.8),
    )
    qax.grid(alpha=0.3)
    qax.legend(loc="lower right")

    sax.plot(
        snn_ms,
        snn_accuracy,
        color=teal,
        marker="s",
        ms=7,
        lw=2.2,
        label="optimized SNN graph",
    )
    for index, (x, y) in enumerate(zip(snn_ms, snn_accuracy), start=1):
        sax.annotate(
            f"T{index}",
            (x, y),
            xytext=(4, 7 if index in (6, 7) else -14),
            textcoords="offset points",
            color=teal,
            fontsize=9,
        )
    sax.set(
        xlabel="Validated SNN Graph latency (ms / image)",
        ylabel="ImageNet Top-1 (%)",
        title="SNN frontier (separate graph contract)",
        ylim=(30, 80),
    )
    sax.grid(alpha=0.3)
    sax.legend(loc="lower right")
    fig.suptitle(
        "Corrected benchmark view — no mixed QANN coordinates or protocols",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    frontier_out = RESULTS / "figures/fig19_w4a4_final_frontier.png"
    corrected_old_out = RESULTS / "figures/fig18_current_frontier.png"
    fig.savefig(frontier_out, dpi=180, facecolor="white")
    fig.savefig(corrected_old_out, dpi=180, facecolor="white")
    plt.close(fig)

    s8_ms = graph_ms(s8)
    w3_ms = graph_ms(w3)
    compact_ms = graph_ms(compact)
    timesteps = list(range(1, 9))
    fig, ax = plt.subplots(figsize=(9.4, 5.5))
    ax.plot(
        timesteps,
        s8_ms,
        marker="o",
        lw=2.2,
        color=teal,
        label="Current fused INT8 AA",
    )
    ax.plot(
        timesteps,
        w3_ms,
        marker="s",
        lw=2.2,
        color=orange,
        label="Bit-serial W3A2 BMMA (CTA-local)",
    )
    ax.plot(
        timesteps,
        compact_ms,
        marker="^",
        lw=1.7,
        ls="--",
        color=gray,
        label="Bit-serial W3A2 BMMA (compact producer-pack)",
    )
    ax.set(
        xlabel="SNN horizon",
        ylabel="Validated CUDA-Graph latency (ms / image)",
        title="True bit-serial W3A2 ablation — exact but slower on RTX 4090",
        xticks=timesteps,
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ablation_out = RESULTS / "figures/fig20_w3a2_attention_ablation.png"
    fig.savefig(ablation_out, dpi=180, facecolor="white")
    plt.close(fig)

    summary = {
        "schema_version": 2,
        "device": "NVIDIA GeForce RTX 4090",
        "qann": {
            "accuracy_seed1701_n1000": {
                "fp16_top1": fp16_acc,
                "w4a4_top1": w4a4_acc,
            },
            "compile_forward_only_ms": {
                "fp16": compile_fp16,
                "w4a4": compile_w4a4,
                "w4a4_speedup": compile_fp16 / compile_w4a4,
            },
            "raw_graph_forward_only_ms": {
                "fp16": graph_fp16,
                "w4a4": graph_w4a4,
                "w4a4_speedup": graph_fp16 / graph_w4a4,
            },
        },
        "snn": {
            "latency_ms": snn_ms,
            "top1_n1000": snn_accuracy,
            "note": (
                "Shown in a separate panel because its validated graph "
                "contract is not the QANN forward-only contract."
            ),
        },
        "w3a2_ablation": {
            "current_int8_aa_latency_ms": s8_ms,
            "bitserial_w3a2_local_latency_ms": w3_ms,
            "bitserial_w3a2_compact_latency_ms": compact_ms,
            "local_slowdown": [
                candidate / baseline
                for baseline, candidate in zip(s8_ms, w3_ms)
            ],
        },
    }
    summary_out = RESULTS / "final_w4a4_snn_frontier.json"
    summary_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {frontier_out}")
    print(f"wrote {corrected_old_out}")
    print(f"wrote {ablation_out}")
    print(f"wrote {summary_out}")


if __name__ == "__main__":
    main()
