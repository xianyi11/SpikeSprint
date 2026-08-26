#!/usr/bin/env python3
"""Average capacity-safe S11.1/S11.2 medians from A-B-B-A process order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--reverse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    forward = json.loads(args.forward.read_text(encoding="utf-8"))
    reverse = json.loads(args.reverse.read_text(encoding="utf-8"))
    for key in (
        "device_name",
        "checkpoint_sha256",
        "snn_checkpoint_sha256",
        "dataset",
        "accuracy",
        "all_logits_bit_exact",
        "maximum_absolute_logit_error",
        "mean_absolute_logit_error",
    ):
        if forward[key] != reverse[key]:
            raise ValueError(f"forward/reverse contract differs for {key}")
    if not forward["all_logits_bit_exact"]:
        raise ValueError("S11.1/S11.2 logits are not bit-exact")

    variants = ("S11.1", "S11.2")
    rows = []
    for forward_row, reverse_row in zip(
        forward["fixed_horizon"], reverse["fixed_horizon"]
    ):
        if forward_row["horizon"] != reverse_row["horizon"]:
            raise ValueError("forward/reverse horizons differ")
        medians = {
            variant: (
                float(forward_row["timing"][variant]["median_ms"])
                + float(reverse_row["timing"][variant]["median_ms"])
            )
            / 2.0
            for variant in variants
        }
        saved_ms = medians["S11.1"] - medians["S11.2"]
        rows.append(
            {
                "horizon": forward_row["horizon"],
                "order_balanced_median_ms": medians,
                "S11.2_vs_S11.1": {
                    "median_saved_us": saved_ms * 1000.0,
                    "median_speedup": medians["S11.1"] / medians["S11.2"],
                    "median_reduction_percent": (
                        saved_ms / medians["S11.1"] * 100.0
                    ),
                },
                "raw_process_order_medians_ms": {
                    "forward_A_then_B": {
                        variant: forward_row["timing"][variant]["median_ms"]
                        for variant in variants
                    },
                    "reverse_B_then_A": {
                        variant: reverse_row["timing"][variant]["median_ms"]
                        for variant in variants
                    },
                },
            }
        )

    payload = {
        "schema_version": 1,
        "experiment": "snn_s11_1_vs_s11_2_orin_capacity_safe_abba",
        "baseline_variant": "S11.1",
        "candidate_variant": "S11.2",
        "protocol": "four_fresh_processes_single_resident_model_A_B_B_A",
        "protocol_note": (
            "A=S11.1 and B=S11.2. Each process held one model; reported "
            "latency is the mean of the two per-process medians."
        ),
        "device_name": forward["device_name"],
        "checkpoint_sha256": forward["checkpoint_sha256"],
        "snn_checkpoint_sha256": forward["snn_checkpoint_sha256"],
        "dataset": forward["dataset"],
        "fixed_horizon": rows,
        "accuracy": forward["accuracy"],
        "all_logits_bit_exact": True,
        "maximum_absolute_logit_error": 0.0,
        "mean_absolute_logit_error": 0.0,
        "orders": {
            "forward_A_then_B": {
                "path": str(args.forward.resolve()),
                "sha256": sha256_file(args.forward),
                "runs": forward["runs"],
            },
            "reverse_B_then_A": {
                "path": str(args.reverse.resolve()),
                "sha256": sha256_file(args.reverse),
                "runs": reverse["runs"],
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
