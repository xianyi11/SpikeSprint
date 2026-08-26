#!/usr/bin/env python3
"""Combine opposite Device-Tail capture orders for S7.5/S7.5.2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


VARIANTS = ("S7.5", "S7.5.2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--reverse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def require_clean_invariants(artifact: dict, label: str) -> None:
    for variant in VARIANTS:
        failed = [
            name
            for name, value in artifact["invariants"][variant].items()
            if isinstance(value, bool) and not value
        ]
        if failed:
            raise ValueError(
                f"{label} {variant} failed replay invariants: {failed}"
            )


def main() -> None:
    args = parse_args()
    forward = json.loads(args.forward.read_text())
    reverse = json.loads(args.reverse.read_text())
    orders = (
        forward["timing_contract"]["capture_order"],
        reverse["timing_contract"]["capture_order"],
    )
    expected = ([*VARIANTS], [*reversed(VARIANTS)])
    if orders != expected:
        raise ValueError(f"expected opposite capture orders {expected}, got {orders}")
    for key in (
        "checkpoint",
        "snn_checkpoint",
        "data",
        "source_indices",
        "candidate",
        "accuracy",
        "dtype_audit",
    ):
        if forward[key] != reverse[key]:
            raise ValueError(f"ABBA artifacts disagree on {key}")
    require_clean_invariants(forward, "forward")
    require_clean_invariants(reverse, "reverse")
    for variant in VARIANTS:
        if (
            forward["contracts"][variant]["graph_node_type_counts"]
            != reverse["contracts"][variant]["graph_node_type_counts"]
        ):
            raise ValueError(f"{variant} graph topology differs across ABBA")

    rows = []
    previous = {variant: 0.0 for variant in VARIANTS}
    for forward_row, reverse_row in zip(
        forward["fixed_horizons"], reverse["fixed_horizons"]
    ):
        horizon = forward_row["horizon"]
        if horizon != reverse_row["horizon"]:
            raise ValueError("ABBA horizon mismatch")
        for row in (forward_row, reverse_row):
            difference = row["numerical_difference"]
            if (
                difference["maximum_absolute_error"] != 0
                or difference["mean_absolute_error"] != 0
                or not difference["prediction_agrees"]
            ):
                raise ValueError(f"T{horizon} failed bit-exact validation")
        medians = {
            variant: 0.5
            * (
                forward_row["timing"][variant]["median_ms"]
                + reverse_row["timing"][variant]["median_ms"]
            )
            for variant in VARIANTS
        }
        increments = {
            variant: medians[variant] - previous[variant]
            for variant in VARIANTS
        }
        saved_us = 1000.0 * (medians["S7.5"] - medians["S7.5.2"])
        incremental_saved_us = 1000.0 * (
            increments["S7.5"] - increments["S7.5.2"]
        )
        rows.append(
            {
                "horizon": horizon,
                "order_balanced_median_ms": medians,
                "incremental_timestep_ms": increments,
                "candidate_saved_us": saved_us,
                "candidate_speedup": medians["S7.5"] / medians["S7.5.2"],
                "candidate_reduction_percent": (
                    100.0 * saved_us / (1000.0 * medians["S7.5"])
                ),
                "incremental_saved_us": incremental_saved_us,
                "maximum_absolute_logit_error": 0.0,
                "prediction_agreement": 1.0,
            }
        )
        previous = medians

    baseline_nodes = forward["contracts"]["S7.5"]["graph_node_type_counts"]
    candidate_nodes = forward["contracts"]["S7.5.2"][
        "graph_node_type_counts"
    ]
    node_delta = [
        candidate.get("kernel", 0) - baseline.get("kernel", 0)
        for baseline, candidate in zip(baseline_nodes, candidate_nodes)
    ]
    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_s7_5_2_capture_order_balanced_abba",
        "method": "arithmetic mean of opposite-order medians",
        "forward_artifact": str(args.forward.resolve()),
        "reverse_artifact": str(args.reverse.resolve()),
        "logical_versions": {
            "baseline": "S7.5 ordinary QKV plus standalone ST-BIF",
            "candidate": "S7.5.2 fused QKV plus ST-BIF",
            "runtime_family": "S7.5",
        },
        "samples": len(forward["source_indices"]),
        "checkpoint": forward["checkpoint"],
        "snn_checkpoint": forward["snn_checkpoint"],
        "accuracy": forward["accuracy"],
        "dtype_audit": forward["dtype_audit"],
        "runtime_counters": forward["runtime_counters"],
        "kernel_node_delta_per_timestep_graph": node_delta,
        "expected_elided_qkv_state_launches_per_timestep": 12,
        "logical_qkv_handoff_bytes_elided_per_timestep": (
            12 * 2 * 197 * 2304 * 2
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for row in rows:
        print(
            f"T{row['horizon']} saved={row['candidate_saved_us']:+.3f} us "
            f"speedup={row['candidate_speedup']:.6f}x "
            f"incremental={row['incremental_saved_us']:+.3f} us"
        )


if __name__ == "__main__":
    main()
