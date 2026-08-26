#!/usr/bin/env python3
"""Combine opposite capture orders for the S7.5.2 QKV fusion benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward", type=Path)
    parser.add_argument("reverse", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forward = json.loads(args.forward.read_text())
    reverse = json.loads(args.reverse.read_text())
    for key in ("experiment", "device_name", "checkpoint", "shape_mkn"):
        if forward[key] != reverse[key]:
            raise ValueError(f"kernel artifacts disagree on {key}")
    if not forward["exactness"]["all_exact"]:
        raise ValueError("forward artifact failed exactness")
    if not reverse["exactness"]["all_exact"]:
        raise ValueError("reverse artifact failed exactness")
    phases = {}
    for phase in ("init", "steady"):
        rows = {}
        for operation in (
            "ordinary_qkv_linear",
            "standalone_qkv_stbif",
            "S7.5_pair",
            "S7.5.2_fused_pair",
        ):
            values = [
                artifact["timing_us"][phase][operation]["median_us"]
                for artifact in (forward, reverse)
            ]
            rows[operation] = sum(values) / len(values)
        baseline = rows["S7.5_pair"]
        candidate = rows["S7.5.2_fused_pair"]
        rows.update(
            {
                "component_sum_us": (
                    rows["ordinary_qkv_linear"]
                    + rows["standalone_qkv_stbif"]
                ),
                "saved_us": baseline - candidate,
                "speedup": baseline / candidate,
                "reduction_percent": 100.0 * (baseline - candidate) / baseline,
            }
        )
        phases[phase] = rows
    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_2_qkv_stbif_fusion_abba",
        "forward_artifact": str(args.forward.resolve()),
        "reverse_artifact": str(args.reverse.resolve()),
        "device_name": forward["device_name"],
        "checkpoint": forward["checkpoint"],
        "shape_mkn": forward["shape_mkn"],
        "exactness": forward["exactness"],
        "static_accounting": forward["static_accounting"],
        "timing_protocol": forward["timing_protocol"],
        "order_balanced_timing_us": phases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for phase, row in phases.items():
        print(
            f"{phase}: S7.5={row['S7.5_pair']:.6f} us "
            f"S7.5.2={row['S7.5.2_fused_pair']:.6f} us "
            f"saved={row['saved_us']:+.6f} us "
            f"speedup={row['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
