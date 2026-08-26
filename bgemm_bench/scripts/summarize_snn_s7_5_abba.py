#!/usr/bin/env python3
"""Combine opposite S7.4/S7.5 capture orders into one balanced result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


VARIANTS = ("S7.4", "S7.5")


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
    expected_orders = ([*VARIANTS], [*reversed(VARIANTS)])
    observed_orders = (
        forward["timing_contract"]["capture_order"],
        reverse["timing_contract"]["capture_order"],
    )
    if observed_orders != expected_orders:
        raise ValueError(
            f"expected opposite capture orders {expected_orders}, got {observed_orders}"
        )
    if forward["source_indices"] != reverse["source_indices"]:
        raise ValueError("ABBA artifacts use different ImageNet samples")

    rows = []
    for forward_row, reverse_row in zip(
        forward["fixed_horizons"], reverse["fixed_horizons"]
    ):
        if forward_row["horizon"] != reverse_row["horizon"]:
            raise ValueError("ABBA horizon mismatch")
        medians = {
            variant: 0.5
            * (
                forward_row["timing"][variant]["median_ms"]
                + reverse_row["timing"][variant]["median_ms"]
            )
            for variant in VARIANTS
        }
        rows.append(
            {
                "horizon": forward_row["horizon"],
                "order_balanced_median_ms": medians,
                "s75_saved_us": 1000.0 * (medians["S7.4"] - medians["S7.5"]),
                "s75_speedup": medians["S7.4"] / medians["S7.5"],
                "maximum_absolute_logit_error": max(
                    forward_row["numerical_difference"]["maximum_absolute_error"],
                    reverse_row["numerical_difference"]["maximum_absolute_error"],
                ),
            }
        )
    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_4_s7_5_capture_order_balanced_abba",
        "method": "arithmetic mean of per-order medians",
        "forward_artifact": str(args.forward.resolve()),
        "reverse_artifact": str(args.reverse.resolve()),
        "samples": len(forward["source_indices"]),
        "accuracy": forward["accuracy"],
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for row in rows:
        print(
            f"T{row['horizon']} saved={row['s75_saved_us']:+.3f} us "
            f"speedup={row['s75_speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
