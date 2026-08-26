#!/usr/bin/env python3
"""Plot S0/S6 SNN frontiers with compiled-FP16 and P2 QANN points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402


REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
S6_SOURCE = RESULTS / "snn_s5_s6_final_gpu0_20260807.json"
S0_SOURCE = RESULTS / "snn_s0_s1_same_process_t1_t8.json"
P2_SOURCE = (
    RESULTS / "qann_p2/gpu0_20260805_m32n64_v1/p2_summary.json"
)
COMPILED_FP16_SOURCE = RESULTS / "qann_p1/gpu0_20260805_stable/a0.json"
P2_ACCURACY_SOURCE = (
    RESULTS / "qann_p2/gpu0_20260805_m32n64_v1/p2_accuracy1000.json"
)
FIGURE_OUTPUT = RESULTS / "figures/fig21_s6_p2_accuracy_latency.png"
SUMMARY_OUTPUT = RESULTS / "s6_p2_accuracy_latency.json"
FULL_ACCURACY_SOURCE = RESULTS / "s6_p2_imagenet50k_8gpu/summary.json"
FULL_BASELINE_ACCURACY_SOURCE = (
    RESULTS / "s0_fp16_imagenet50k_8gpu/summary.json"
)
FULL_FIGURE_OUTPUT = (
    RESULTS / "figures/fig22_s6_p2_accuracy_latency_imagenet50k.png"
)
FULL_SUMMARY_OUTPUT = RESULTS / "s6_p2_accuracy_latency_imagenet50k.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-imagenet",
        action="store_true",
        help="Use the final-path 50,000-image accuracy summary.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def validate_sources(s6: dict, p2: dict, p2_accuracy: dict) -> None:
    s6_curve = s6["accuracy"]["curves"]["S6"]
    s6_horizons = s6["fixed_horizons"]
    expected_timesteps = list(range(1, 9))

    if [int(row["timestep"]) for row in s6_curve] != expected_timesteps:
        raise RuntimeError("S6 accuracy source does not contain T1-T8")
    if [int(row["horizon"]) for row in s6_horizons] != expected_timesteps:
        raise RuntimeError("S6 latency source does not contain T1-T8")
    if s6["checkpoint"] != p2_accuracy["checkpoint"]:
        raise RuntimeError("S6 and P2 checkpoints differ")
    if s6["source_indices"] != p2_accuracy["accuracy"]["selected_indices"]:
        raise RuntimeError("S6 and P2 ImageNet sample indices differ")

    sample_count = int(s6["accuracy"]["samples"])
    if sample_count != int(p2["correctness"]["imagenet_samples"]):
        raise RuntimeError("S6 and P2 accuracy sample counts differ")
    if sample_count != len(s6["source_indices"]):
        raise RuntimeError("S6 accuracy sample count is inconsistent")
    if not p2["correctness"]["full_model_candidate_vs_p1_bit_exact"]:
        raise RuntimeError("P2 release result is not bit-exact to P1")


def validate_full_accuracy(
    s6: dict,
    s0: dict,
    p2: dict,
    compiled_fp16: dict,
    full_accuracy: dict,
    full_baseline_accuracy: dict,
) -> None:
    s6_curve = full_accuracy["s6"]["accuracy"]
    s0_curve = full_baseline_accuracy["s0"]["accuracy"]
    expected_timesteps = list(range(1, 9))
    if [int(row["timestep"]) for row in s6_curve] != expected_timesteps:
        raise RuntimeError("full ImageNet S6 source does not contain T1-T8")
    if [int(row["timestep"]) for row in s0_curve] != expected_timesteps:
        raise RuntimeError("full ImageNet S0 source does not contain T1-T8")
    if Path(s6["checkpoint"]).resolve() != Path(
        full_accuracy["checkpoint"]["path"]
    ).resolve():
        raise RuntimeError("latency and full ImageNet checkpoints differ")
    checkpoint_paths = (
        s0["checkpoint"],
        compiled_fp16["checkpoint"],
        full_baseline_accuracy["checkpoint"]["path"],
    )
    if any(
        Path(path).resolve() != Path(s6["checkpoint"]).resolve()
        for path in checkpoint_paths
    ):
        raise RuntimeError("S0/S6/QANN checkpoint paths differ")
    if (
        full_accuracy["checkpoint"]["sha256"]
        != full_baseline_accuracy["checkpoint"]["sha256"]
    ):
        raise RuntimeError("full ImageNet checkpoint hashes differ")
    if int(full_accuracy["dataset"]["samples"]) != 50_000:
        raise RuntimeError("full ImageNet source does not contain 50,000 images")
    if int(full_baseline_accuracy["dataset"]["samples"]) != 50_000:
        raise RuntimeError("baseline source does not contain 50,000 images")
    if (
        full_accuracy["dataset"]["global_indices_sha256"]
        != full_baseline_accuracy["dataset"]["global_indices_sha256"]
    ):
        raise RuntimeError("full ImageNet sources use different sample indices")
    validation = full_accuracy["validation"]
    required_checks = (
        "shard_count_matches_manifest",
        "complete_disjoint_index_cover",
        "global_index_hash_matches",
        "s6_sample_count_complete",
        "p2_sample_count_complete",
        "all_s6_replay_invariants_passed",
        "all_p2_replay_invariants_passed",
    )
    if not all(bool(validation[name]) for name in required_checks):
        raise RuntimeError("full ImageNet source did not pass validation")
    baseline_validation = full_baseline_accuracy["validation"]
    baseline_checks = (
        "shard_count_matches_manifest",
        "complete_disjoint_index_cover",
        "global_index_hash_matches",
        "s0_sample_count_complete",
        "compiled_fp16_sample_count_complete",
        "all_s0_replay_invariants_passed",
        "all_compiled_fp16_invariants_passed",
    )
    if not all(bool(baseline_validation[name]) for name in baseline_checks):
        raise RuntimeError("full ImageNet baseline source did not pass validation")
    if compiled_fp16["stage"]["name"] != "a0":
        raise RuntimeError("compiled-FP16 latency source is not A0")
    if not p2["correctness"]["full_model_candidate_vs_p1_bit_exact"]:
        raise RuntimeError("P2 release result is not bit-exact to P1")


def main() -> None:
    args = parse_args()
    s6 = load_json(S6_SOURCE)
    p2 = load_json(P2_SOURCE)

    s6_rows = s6["fixed_horizons"]
    timesteps = [int(row["horizon"]) for row in s6_rows]
    s6_latency_ms = [
        float(row["timing"]["S6"]["median_ms"]) for row in s6_rows
    ]
    p2_latency_ms = float(
        p2["paired_processes"]["p2_median_of_processes_ms"]
    )

    if args.full_imagenet:
        s0 = load_json(S0_SOURCE)
        compiled_fp16 = load_json(COMPILED_FP16_SOURCE)
        full_accuracy = load_json(FULL_ACCURACY_SOURCE)
        full_baseline_accuracy = load_json(FULL_BASELINE_ACCURACY_SOURCE)
        validate_full_accuracy(
            s6,
            s0,
            p2,
            compiled_fp16,
            full_accuracy,
            full_baseline_accuracy,
        )
        s6_curve = full_accuracy["s6"]["accuracy"]
        s6_top1 = [float(row["top1"]) for row in s6_curve]
        p2_top1 = float(full_accuracy["p2"]["accuracy"]["top1"])
        s0_rows = s0["results"]
        s0_latency_ms = [
            float(row["timing"]["S0"]["median_ms"]) for row in s0_rows
        ]
        s0_top1 = [
            float(row["top1"])
            for row in full_baseline_accuracy["s0"]["accuracy"]
        ]
        compiled_fp16_latency_ms = float(compiled_fp16["timing"]["median_ms"])
        compiled_fp16_top1 = float(
            full_baseline_accuracy["compiled_fp16"]["accuracy"]["top1"]
        )
        figure_output = FULL_FIGURE_OUTPUT
        summary_output = FULL_SUMMARY_OUTPUT
        subtitle = (
            "Same checkpoint and complete ImageNet validation set (N=50,000)"
        )
        accuracy_contract = {
            "checkpoint": full_accuracy["checkpoint"],
            "samples": int(full_accuracy["dataset"]["samples"]),
            "selection": "full ImageNet validation set",
            "complete_disjoint_cover": bool(
                full_accuracy["dataset"]["complete_disjoint_cover"]
            ),
            "all_replay_invariants_passed": True,
            "sources": [
                str(FULL_ACCURACY_SOURCE.relative_to(REPO)),
                str(FULL_BASELINE_ACCURACY_SOURCE.relative_to(REPO)),
            ],
        }
        p2_accuracy_source = FULL_ACCURACY_SOURCE
    else:
        p2_accuracy = load_json(P2_ACCURACY_SOURCE)
        validate_sources(s6, p2, p2_accuracy)
        s6_curve = s6["accuracy"]["curves"]["S6"]
        s6_top1 = [float(row["top1"]) for row in s6_curve]
        p2_top1 = float(p2["correctness"]["top1_percent"])
        figure_output = FIGURE_OUTPUT
        summary_output = SUMMARY_OUTPUT
        subtitle = (
            "Same checkpoint and identical stratified N=1000 cohort "
            "(seed 1701)"
        )
        accuracy_contract = {
            "checkpoint": s6["checkpoint"],
            "seed": int(p2_accuracy["seed"]),
            "samples": int(s6["accuracy"]["samples"]),
            "identical_sample_indices": True,
        }
        p2_accuracy_source = P2_ACCURACY_SOURCE
        s0 = None
        compiled_fp16 = None
        s0_latency_ms = None
        s0_top1 = None
        compiled_fp16_latency_ms = None
        compiled_fp16_top1 = None

    teal = "#00796B"
    blue = "#3D5A80"
    orange = "#F57C00"
    red = "#C62828"
    ink = "#172033"
    grid = "#B0BEC5"

    fig, ax = plt.subplots(figsize=(12.4 if args.full_imagenet else 11.2, 6.9))
    ax.plot(
        s6_latency_ms,
        s6_top1,
        color=teal,
        lw=2.7,
        marker="s",
        ms=8,
        markeredgecolor="white",
        markeredgewidth=0.9,
        label="S6 SNN (Device-Tail graph)",
        zorder=3,
    )
    if args.full_imagenet:
        assert s0_latency_ms is not None and s0_top1 is not None
        ax.plot(
            s0_latency_ms,
            s0_top1,
            color=blue,
            lw=2.2,
            ls=(0, (5, 3)),
            marker="o",
            ms=7,
            markerfacecolor="white",
            markeredgecolor=blue,
            markeredgewidth=1.5,
            label="S0 SNN (initial CUDA Graph baseline)",
            zorder=2,
        )
    ax.scatter(
        [p2_latency_ms],
        [p2_top1],
        s=190,
        marker="D",
        color=orange,
        edgecolor="white",
        linewidth=1.4,
        label="P2 QANN W4A4 (direct CUDA Graph)",
        zorder=5,
    )
    if args.full_imagenet:
        assert compiled_fp16_latency_ms is not None
        assert compiled_fp16_top1 is not None
        ax.scatter(
            [compiled_fp16_latency_ms],
            [compiled_fp16_top1],
            s=210,
            marker="P",
            color=red,
            edgecolor="white",
            linewidth=1.2,
            label="QANN compiled FP16 (torch.compile)",
            zorder=6,
        )

    label_offsets = {
        1: (-4, -23),
        2: (6, -23),
        3: (6, -23),
        4: (4, -25),
        5: (-3, 9),
        6: (-3, -25),
        7: (-3, 9),
        8: (-4, -25),
    }
    for timestep, x, y in zip(timesteps, s6_latency_ms, s6_top1):
        ax.annotate(
            f"T{timestep}",
            (x, y),
            xytext=label_offsets[timestep],
            textcoords="offset points",
            color=teal,
            fontsize=10,
            fontweight="bold",
        )

    if args.full_imagenet:
        assert s0_latency_ms is not None and s0_top1 is not None
        s0_label_offsets = {1: (6, -24), 4: (5, -25), 8: (-50, 10)}
        for timestep in (1, 4, 8):
            index = timestep - 1
            ax.annotate(
                f"S0 T{timestep}",
                (s0_latency_ms[index], s0_top1[index]),
                xytext=s0_label_offsets[timestep],
                textcoords="offset points",
                color=blue,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.annotate(
        f"P2 QANN\n{p2_latency_ms:.3f} ms / {p2_top1:.1f}%",
        (p2_latency_ms, p2_top1),
        xytext=(28, -55),
        textcoords="offset points",
        color=orange,
        fontsize=11,
        fontweight="bold",
        arrowprops={
            "arrowstyle": "-",
            "color": orange,
            "lw": 1.3,
            "shrinkA": 0,
            "shrinkB": 8,
        },
    )
    if args.full_imagenet:
        assert compiled_fp16_latency_ms is not None
        assert compiled_fp16_top1 is not None
        ax.annotate(
            (
                "compiled FP16\n"
                f"{compiled_fp16_latency_ms:.3f} ms / "
                f"{compiled_fp16_top1:.1f}%"
            ),
            (compiled_fp16_latency_ms, compiled_fp16_top1),
            xytext=(40, -8),
            textcoords="offset points",
            color=red,
            fontsize=10.5,
            fontweight="bold",
            arrowprops={
                "arrowstyle": "-",
                "color": red,
                "lw": 1.2,
                "shrinkA": 0,
                "shrinkB": 8,
            },
        )
    else:
        ax.axhline(
            p2_top1,
            color=orange,
            lw=1.0,
            ls=(0, (4, 4)),
            alpha=0.5,
            zorder=1,
        )

    ax.set_xscale("log")
    x_ticks = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    if args.full_imagenet:
        x_ticks.extend((6.0, 7.0))
    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlim(0.42, 6.8 if args.full_imagenet else 5.2)
    ax.set_ylim(32.0, 81.5)
    ax.set_xlabel("Latency (ms / image, log scale)", fontsize=12)
    ax.set_ylabel("ImageNet Top-1 accuracy (%)", fontsize=12)
    title = (
        "S0/S6 SNN anytime frontiers vs P2 and compiled-FP16 QANN"
        if args.full_imagenet
        else "S6 SNN anytime accuracy-latency frontier vs P2 W4A4 QANN"
    )
    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        color=ink,
        pad=18,
    )
    ax.text(
        0.5,
        1.015,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.5,
        color="#455A64",
    )
    ax.grid(True, which="major", color=grid, alpha=0.38, linewidth=0.8)
    ax.legend(loc="lower right", frameon=True, fontsize=10.5)
    ax.tick_params(axis="both", labelsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    protocol_caption = (
        "Latency contracts differ: S6 uses Device-Tail wall time; S0 uses "
        "CUDA events around a graph including D2D/reset/readout.\n"
        "P2 and compiled-FP16 use resident-input-to-logits CUDA events and "
        "exclude ingress/argmax."
        if args.full_imagenet
        else (
            "Latency contracts differ: S6 uses Device-Tail wall time and "
            "includes captured ingress D2D.\n"
            "P2 uses CUDA events for a fixed-resident input-to-logits forward "
            "and excludes ingress/argmax."
        )
    )
    fig.text(
        0.5,
        0.018,
        protocol_caption,
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#546E7A",
    )
    fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.18)
    figure_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_output, dpi=200, facecolor="white")
    plt.close(fig)

    summary = {
        "schema_version": 1,
        "device": p2["device"],
        "accuracy_contract": accuracy_contract,
        "s6": {
            "source": str(S6_SOURCE.relative_to(REPO)),
            "latency_contract": s6["timing_contract"],
            "timesteps": timesteps,
            "median_latency_ms": s6_latency_ms,
            "top1_percent": s6_top1,
        },
        "p2": {
            "source": str(P2_SOURCE.relative_to(REPO)),
            "accuracy_source": str(p2_accuracy_source.relative_to(REPO)),
            "latency_contract": p2["timing_boundary"],
            "latency_statistic": "median of three paired-process medians",
            "median_latency_ms": p2_latency_ms,
            "top1_percent": p2_top1,
        },
        "protocol_note": (
            "Accuracy is directly comparable. Latency coordinates are shown "
            "together for visibility, but the S6 and P2 timing boundaries "
            "are not protocol-identical."
        ),
        "figure": str(figure_output.relative_to(REPO)),
    }
    if args.full_imagenet:
        assert s0 is not None and compiled_fp16 is not None
        assert s0_latency_ms is not None and s0_top1 is not None
        assert compiled_fp16_latency_ms is not None
        assert compiled_fp16_top1 is not None
        summary["s0"] = {
            "source": str(S0_SOURCE.relative_to(REPO)),
            "accuracy_source": str(
                FULL_BASELINE_ACCURACY_SOURCE.relative_to(REPO)
            ),
            "latency_contract": s0["timing_contract"],
            "timesteps": timesteps,
            "median_latency_ms": s0_latency_ms,
            "top1_percent": s0_top1,
        }
        summary["compiled_fp16"] = {
            "source": str(COMPILED_FP16_SOURCE.relative_to(REPO)),
            "accuracy_source": str(
                FULL_BASELINE_ACCURACY_SOURCE.relative_to(REPO)
            ),
            "latency_contract": compiled_fp16["timing_boundary"],
            "latency_statistic": "median of 100 CUDA-event rounds",
            "median_latency_ms": compiled_fp16_latency_ms,
            "top1_percent": compiled_fp16_top1,
        }
        summary["protocol_note"] = (
            "Accuracy is directly comparable across all four variants. "
            "Latency coordinates use three documented timing contracts: "
            "S6 Device-Tail wall time, S0 fixed-horizon CUDA events, and "
            "resident-input-to-logits CUDA events for both QANN points."
        )
    summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {figure_output}")
    print(f"wrote {summary_output}")


if __name__ == "__main__":
    main()
