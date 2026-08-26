#!/usr/bin/env python3
"""Combine opposite-order S7.5 single-kernel A/B artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


BASELINE = "S7.4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--reverse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def average_timing(forward: dict, reverse: dict) -> dict[str, dict[str, float]]:
    if set(forward) != set(reverse):
        raise ValueError("kernel A/B artifacts contain different variants")
    medians = {
        name: 0.5 * (forward[name]["median_us"] + reverse[name]["median_us"])
        for name in forward
    }
    baseline = medians[BASELINE]
    return {
        name: {
            "order_balanced_median_us": value,
            "saved_us_vs_s74": baseline - value,
            "speedup_vs_s74": baseline / value,
        }
        for name, value in medians.items()
    }


def main() -> None:
    args = parse_args()
    forward = json.loads(args.forward.read_text())
    reverse = json.loads(args.reverse.read_text())
    forward_order = forward["timing"]["capture_order"]
    reverse_order = reverse["timing"]["capture_order"]
    if forward_order != list(reversed(reverse_order)):
        raise ValueError(
            f"capture orders are not reversed: {forward_order}, {reverse_order}"
        )
    if forward["configs"] != reverse["configs"]:
        raise ValueError("kernel A/B artifacts use different configurations")

    operators = {}
    for name, forward_row in forward["operators"].items():
        reverse_row = reverse["operators"][name]
        if name == "fused_fc1_stbif_pack":
            timing = {
                phase: average_timing(
                    forward_row["timing_us"][phase],
                    reverse_row["timing_us"][phase],
                )
                for phase in ("init", "steady")
            }
            exact = forward_row["four_step_exact_vs_s74"]
        else:
            timing = average_timing(
                forward_row["timing_us"], reverse_row["timing_us"]
            )
            exact = forward_row["exact_vs_s74"]
        operators[name] = {
            "shape_mkn": forward_row["shape_mkn"],
            "exact_vs_s74": exact,
            "timing_us": timing,
        }

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_4_s7_5_single_kernel_order_balanced_abba",
        "method": "arithmetic mean of forward/reverse-order medians",
        "forward_artifact": str(args.forward.resolve()),
        "reverse_artifact": str(args.reverse.resolve()),
        "configs": forward["configs"],
        "operators": operators,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for name, row in operators.items():
        timing = row["timing_us"]
        if name == "fused_fc1_stbif_pack":
            timing = timing["init"]
        final = timing["S7.5"]
        print(
            f"{name} saved={final['saved_us_vs_s74']:+.4f} us "
            f"speedup={final['speedup_vs_s74']:.6f}x"
        )


if __name__ == "__main__":
    main()
