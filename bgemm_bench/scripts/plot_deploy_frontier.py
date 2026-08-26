#!/usr/bin/env python3
"""Plot accuracy versus cumulative fixed-horizon wall time."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence


VARIANT_NAMES = (
    "snn_dense",
    "snn_sparse",
    "snn_bitpack",
    "snn_sparse_bitpack",
)
DISPLAY_NAMES = {
    "qann_dense": "QANN dense W5",
    "snn_dense": "SNN dense",
    "snn_sparse": "SNN + sparsity",
    "snn_bitpack": "SNN + bit pack",
    "snn_sparse_bitpack": "SNN + sparsity + bit pack",
}
COLORS = {
    "qann_dense": "#111827",
    "snn_dense": "#4b5563",
    "snn_sparse": "#00897b",
    "snn_bitpack": "#d55e00",
    "snn_sparse_bitpack": "#3366cc",
}
MARKERS = {
    "qann_dense": "D",
    "snn_dense": "o",
    "snn_sparse": "s",
    "snn_bitpack": "^",
    "snn_sparse_bitpack": "P",
}
NATIVE_PACKED_LABEL = "native W5A2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot W5 QANN/SNN top-1 accuracy against average fixed-horizon "
            "wall time"
        )
    )
    parser.add_argument("frontier_csv", type=Path)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANT_NAMES,
        default=list(VARIANT_NAMES),
        help="choose any three variants for a three-curve figure, or keep all four",
    )
    parser.add_argument(
        "--layout",
        choices=("single", "ablation"),
        default="ablation",
        help="ablation uses bit-pack-off and bit-pack-on panels",
    )
    parser.add_argument(
        "--metric",
        choices=("top1_accuracy", "top5_accuracy"),
        default="top1_accuracy",
    )
    parser.add_argument(
        "--xscale", choices=("linear", "log"), default="linear"
    )
    parser.add_argument(
        "--allow-proxy",
        "--allow-ineligible",
        dest="allow_proxy",
        action="store_true",
        help=(
            "allow rows that are not release eligible and visibly mark the plot; "
            "--allow-proxy remains as a compatibility alias"
        ),
    )
    parser.add_argument(
        "--no-ci", action="store_true", help="hide horizontal 95%% confidence intervals"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="default: <frontier directory>/deploy_frontier.png",
    )
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--title", default="W5 QANN and SNN Deployment Frontier"
    )
    return parser.parse_args()


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def load_frontier(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "variant",
        "point_kind",
        "timestep",
        "samples",
        "top1_accuracy",
        "top5_accuracy",
        "latency_samples",
        "avg_wall_time_ms",
        "ci95_low_ms",
        "ci95_high_ms",
        "release_eligible",
    }
    missing = required - set(rows[0] if rows else ())
    if missing:
        raise ValueError(
            f"frontier CSV is empty or missing columns: {sorted(missing)}"
        )
    numeric_fields = (
        "timestep",
        "samples",
        "top1_accuracy",
        "top5_accuracy",
        "latency_samples",
        "avg_wall_time_ms",
        "ci95_low_ms",
        "ci95_high_ms",
    )
    for row_index, row in enumerate(rows, start=2):
        for field in numeric_fields:
            try:
                row[field] = float(row[field])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid {field} at CSV row {row_index}: {row[field]!r}"
                ) from error
        if row["avg_wall_time_ms"] <= 0:
            raise ValueError(f"wall time must be positive at CSV row {row_index}")
        row["release_eligible"] = parse_bool(row["release_eligible"])
    return rows


def cohort_caption(rows: Sequence[dict]) -> str:
    accuracy_counts = {int(row["samples"]) for row in rows}
    latency_counts = {int(row["latency_samples"]) for row in rows}
    accuracy_text = (
        str(next(iter(accuracy_counts))) if len(accuracy_counts) == 1 else "mixed"
    )
    latency_text = (
        str(next(iter(latency_counts))) if len(latency_counts) == 1 else "mixed"
    )
    image_clusters = {
        int(float(row["latency_image_clusters"]))
        for row in rows
        if row.get("latency_image_clusters") not in (None, "")
    }
    cluster_text = (
        f", {next(iter(image_clusters))} images"
        if len(image_clusters) == 1
        else ""
    )
    return (
        f"Accuracy cohort N={accuracy_text}; latency {latency_text} "
        f"samples/point{cluster_text}"
    )


def selected_rows(rows: Sequence[dict], variants: Sequence[str]) -> list[dict]:
    selected_names = {"qann_dense", *variants}
    selected = [row for row in rows if row["variant"] in selected_names]
    qann_rows = [row for row in selected if row["variant"] == "qann_dense"]
    if len(qann_rows) != 1:
        raise ValueError(f"expected exactly one qann_dense point, found {len(qann_rows)}")
    for variant in variants:
        curve = [row for row in selected if row["variant"] == variant]
        if not curve:
            raise ValueError(f"frontier has no rows for selected variant {variant}")
        timesteps = [int(row["timestep"]) for row in curve]
        if len(timesteps) != len(set(timesteps)):
            raise ValueError(f"duplicate timestep rows for {variant}")
    return selected


def enforce_release_gate(rows: Sequence[dict], allow_proxy: bool) -> bool:
    ineligible = sorted(
        {
            row["variant"]
            for row in rows
            if not row["release_eligible"]
        }
    )
    if ineligible and not allow_proxy:
        raise RuntimeError(
            "selected data contains non-release/proxy backends: "
            + ", ".join(ineligible)
            + "; inspect checks.json and pass --allow-proxy only for an "
            "explicitly labeled exploratory figure"
        )
    return bool(ineligible)


def qann_point(rows: Sequence[dict]) -> dict:
    return next(row for row in rows if row["variant"] == "qann_dense")


def curve_rows(rows: Sequence[dict], variant: str) -> list[dict]:
    return sorted(
        (row for row in rows if row["variant"] == variant),
        key=lambda row: row["timestep"],
    )


def plot_qann(ax, row: dict, metric: str) -> None:
    ax.scatter(
        [row["avg_wall_time_ms"]],
        [row[metric]],
        marker=MARKERS["qann_dense"],
        s=72,
        color=COLORS["qann_dense"],
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label=row.get("display_name") or DISPLAY_NAMES["qann_dense"],
    )


def plot_curve(ax, rows: Sequence[dict], variant: str, metric: str, show_ci: bool) -> None:
    x_values = [row["avg_wall_time_ms"] for row in rows]
    y_values = [row[metric] for row in rows]
    color = COLORS[variant]
    if show_ci:
        left = [
            max(0.0, row["avg_wall_time_ms"] - row["ci95_low_ms"])
            for row in rows
        ]
        right = [
            max(0.0, row["ci95_high_ms"] - row["avg_wall_time_ms"])
            for row in rows
        ]
        ax.errorbar(
            x_values,
            y_values,
            xerr=[left, right],
            fmt="none",
            ecolor=color,
            elinewidth=0.8,
            capsize=2,
            alpha=0.45,
            zorder=1,
        )
    display_name = rows[0].get("display_name") if rows else None
    display_name = display_name or DISPLAY_NAMES[variant]
    if rows and parse_bool(rows[0].get("native_packed_compute", False)):
        match = re.search(r"native_w([45])a2", str(rows[0].get("backend", "")))
        native_label = f"native W{match.group(1)}A2" if match else NATIVE_PACKED_LABEL
        display_name += f" ({native_label})"
    ax.plot(
        x_values,
        y_values,
        color=color,
        marker=MARKERS[variant],
        markersize=5.5,
        linewidth=1.8,
        label=display_name,
        zorder=3,
    )
    label_indices = (
        set(range(len(rows)))
        if len(rows) <= 4
        else {0, max(0, len(rows) // 2 - 1), len(rows) - 1}
    )
    for index, row in enumerate(rows):
        timestep = int(row["timestep"])
        if index in label_indices:
            text_offset = {
                "snn_dense": (-18, 7),
                "snn_sparse": (4, -11),
                "snn_bitpack": (4, 9),
                "snn_sparse_bitpack": (4, -11),
            }[variant]
            ax.annotate(
                f"t{timestep}",
                (row["avg_wall_time_ms"], row[metric]),
                xytext=text_offset,
                textcoords="offset points",
                fontsize=7,
                color=color,
            )


def style_axis(ax, metric: str, xscale: str) -> None:
    ax.set_xscale(xscale)
    ax.set_xlabel("Average wall time (ms)")
    ylabel = "Top-1 accuracy (%)" if metric == "top1_accuracy" else "Top-5 accuracy (%)"
    ax.set_ylabel(ylabel)
    ax.grid(axis="both", color="#d1d5db", linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)


def plot_panel(
    ax,
    rows: Sequence[dict],
    variants: Iterable[str],
    metric: str,
    xscale: str,
    show_ci: bool,
    title: str | None = None,
) -> None:
    point = qann_point(rows)
    plot_qann(ax, point, metric)
    plotted = 0
    for variant in variants:
        curve = curve_rows(rows, variant)
        if curve:
            plot_curve(ax, curve, variant, metric, show_ci)
            plotted += 1
    if not plotted:
        ax.text(
            0.5,
            0.5,
            "No selected SNN curve in this panel",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#6b7280",
            fontsize=9,
        )
    if title:
        ax.set_title(title, fontsize=11, weight="semibold")
    style_axis(ax, metric, xscale)
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def main() -> None:
    args = parse_args()
    if args.dpi <= 0:
        raise ValueError("dpi must be positive")
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("variants must not contain duplicates")

    rows = selected_rows(load_frontier(args.frontier_csv.resolve()), args.variants)
    contains_ineligible = enforce_release_gate(rows, args.allow_proxy)
    contains_native_packed = any(
        parse_bool(row.get("native_packed_compute", False)) for row in rows
    )

    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#9ca3af",
            "axes.labelcolor": "#111827",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    if args.layout == "single":
        figure, axis = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
        axes = [axis]
        plot_panel(
            axis,
            rows,
            args.variants,
            args.metric,
            args.xscale,
            not args.no_ci,
        )
    else:
        figure, axes_array = plt.subplots(
            1,
            2,
            figsize=(12.0, 5.0),
            sharey=True,
            constrained_layout=True,
        )
        axes = list(axes_array)
        off_variants = [
            variant
            for variant in args.variants
            if variant in ("snn_dense", "snn_sparse")
        ]
        on_variants = [
            variant
            for variant in args.variants
            if variant in ("snn_bitpack", "snn_sparse_bitpack")
        ]
        plot_panel(
            axes[0],
            rows,
            off_variants,
            args.metric,
            args.xscale,
            not args.no_ci,
            "Bit pack off",
        )
        plot_panel(
            axes[1],
            rows,
            on_variants,
            args.metric,
            args.xscale,
            not args.no_ci,
            "Bit pack on",
        )
        axes[1].set_ylabel("")

    title_suffix = "\n" + cohort_caption(rows)
    if contains_ineligible:
        if contains_native_packed:
            status_text = (
                "Exploratory hybrid native/reference results; "
                "not release eligible"
            )
        else:
            status_text = (
                "Exploratory reference/proxy results; bit-pack compute is "
                "not native BGEMM"
            )
        title_suffix = "\n" + status_text + title_suffix
    figure.suptitle(args.title + title_suffix, fontsize=14, weight="semibold")
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else args.frontier_csv.resolve().parent / "deploy_frontier.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    extension = output.suffix.lower()
    if extension not in (".png", ".pdf", ".svg"):
        raise ValueError("output extension must be .png, .pdf, or .svg")
    figure.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)
    metadata = {
        "command": " ".join(sys.argv),
        "frontier_csv": str(args.frontier_csv.resolve()),
        "frontier_sha256": sha256_file(args.frontier_csv.resolve()),
        "plot_script_sha256": sha256_file(Path(__file__).resolve()),
        "output": str(output),
        "variants": list(args.variants),
        "layout": args.layout,
        "metric": args.metric,
        "xscale": args.xscale,
        "contains_proxy": contains_ineligible and not contains_native_packed,
        "contains_ineligible": contains_ineligible,
        "contains_native_packed": contains_native_packed,
        "selected_points": len(rows),
    }
    metadata_path = output.with_suffix(output.suffix + ".json")
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"PLOT {output}")
    print(f"PLOT_METADATA {metadata_path}")


if __name__ == "__main__":
    main()
