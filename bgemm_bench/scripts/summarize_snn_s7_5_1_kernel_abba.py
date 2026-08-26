#!/usr/bin/env python3
"""Combine opposite capture orders for the S7.5.1 FC1 decomposition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--reverse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forward = json.loads(args.forward.read_text())
    reverse = json.loads(args.reverse.read_text())
    forward_order = forward["timing_protocol"]["capture_order"]
    reverse_order = reverse["timing_protocol"]["capture_order"]
    if forward_order != list(reversed(reverse_order)):
        raise ValueError("kernel artifacts do not use opposite capture orders")
    for key in (
        "logical_versions",
        "shape_mkn",
        "state_contract",
        "traffic_bytes_per_block_step",
        "launches_per_block_step",
        "config",
        "exactness",
    ):
        if forward[key] != reverse[key]:
            raise ValueError(f"kernel artifacts disagree on {key}")
    if not forward["exactness"]["all_exact"]:
        raise ValueError("S7.5.1 failed the T1-T8 exactness gate")
    if set(forward["timing_us"]) != set(reverse["timing_us"]):
        raise ValueError("kernel artifacts contain different timing rows")

    timing = {
        name: {
            "order_balanced_median_us": 0.5
            * (
                values["median_us"]
                + reverse["timing_us"][name]["median_us"]
            )
        }
        for name, values in forward["timing_us"].items()
    }
    phases = {}
    ordinary_us = timing["ordinary_fc1_linear"][
        "order_balanced_median_us"
    ]
    for phase in ("init", "steady"):
        fused_us = timing[f"S7.5_fused_{phase}"][
            "order_balanced_median_us"
        ]
        unfused_us = timing[f"S7.5.1_unfused_{phase}"][
            "order_balanced_median_us"
        ]
        pack_us = timing[f"standalone_stbif_pack_{phase}"][
            "order_balanced_median_us"
        ]
        phases[phase] = {
            "S7.5_fused_us": fused_us,
            "S7.5.1_unfused_us": unfused_us,
            "ordinary_fc1_linear_us": ordinary_us,
            "standalone_stbif_pack_us": pack_us,
            "component_sum_us": ordinary_us + pack_us,
            "component_sum_minus_composite_us": (
                ordinary_us + pack_us - unfused_us
            ),
            "candidate_delta_us": unfused_us - fused_us,
            "candidate_slowdown": unfused_us / fused_us,
            "candidate_speed_ratio": fused_us / unfused_us,
        }

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_s7_5_1_fc1_decomposition_abba",
        "method": "arithmetic mean of opposite-order medians",
        "forward_artifact": str(args.forward.resolve()),
        "reverse_artifact": str(args.reverse.resolve()),
        "logical_versions": forward["logical_versions"],
        "shape_mkn": forward["shape_mkn"],
        "state_contract": forward["state_contract"],
        "traffic_bytes_per_block_step": forward[
            "traffic_bytes_per_block_step"
        ],
        "launches_per_block_step": forward["launches_per_block_step"],
        "exactness": forward["exactness"],
        "timing_us": timing,
        "phases": phases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for phase, row in phases.items():
        print(
            f"{phase}: fused={row['S7.5_fused_us']:.6f} us "
            f"unfused={row['S7.5.1_unfused_us']:.6f} us "
            f"delta={row['candidate_delta_us']:+.6f} us "
            f"slowdown={row['candidate_slowdown']:.6f}x"
        )


if __name__ == "__main__":
    main()
