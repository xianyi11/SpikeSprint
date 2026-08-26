#!/usr/bin/env python3
"""Validate and merge stabilized Orin P3/P5 ABBA results with S11.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p3", type=Path, action="append", required=True)
    parser.add_argument("--p5", type=Path, action="append", required=True)
    parser.add_argument("--snn-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_variant(
    name: str, paths: list[Path], expected_mode: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if len(paths) != 2:
        raise ValueError(f"{name} requires exactly two fresh-process files")
    rows = [load_json(path.resolve()) for path in paths]
    for path, row in zip(paths, rows):
        if row["variant"] != expected_mode:
            raise ValueError(f"unexpected variant in {path}: {row['variant']}")
        if row.get("stabilize_ms") != 1500:
            raise ValueError(f"{path} is not the stabilized protocol")
    medians = [float(row["timing"]["median_ms"]) for row in rows]
    accuracy = rows[0]["accuracy"]
    if any(row["accuracy"] != accuracy for row in rows[1:]):
        raise ValueError(f"{name} fresh-process accuracy mismatch")
    return (
        {
            "fresh_process_medians_ms": medians,
            "mean_of_process_medians_ms": statistics.fmean(medians),
            "accuracy": accuracy,
            "captured_system_mem_available_mib": [
                row["resources"]["captured"]["system_mem_available_mib"]
                for row in rows
            ],
        },
        rows,
    )


def main() -> None:
    args = parse_args()
    p3, p3_rows = summarize_variant("P3", args.p3, "P3-W4A4-QANN")
    p5, p5_rows = summarize_variant("P5", args.p5, "P5-W4A4-QANN")
    all_rows = [*p3_rows, *p5_rows]
    indices = all_rows[0]["source_indices"]
    if any(row["source_indices"] != indices for row in all_rows[1:]):
        raise ValueError("P3/P5 sample indices differ")

    logits_payloads = [
        torch.load(
            Path(row["logits_artifact"]),
            map_location="cpu",
            weights_only=False,
        )
        for row in all_rows
    ]
    targets = logits_payloads[0]["targets"]
    logits = logits_payloads[0]["logits"]
    targets_exact = all(
        torch.equal(payload["targets"], targets)
        for payload in logits_payloads[1:]
    )
    logits_exact = all(
        torch.equal(payload["logits"], logits)
        for payload in logits_payloads[1:]
    )
    if not targets_exact or not logits_exact:
        raise ValueError("P3/P5 ABBA outputs are not bit-exact")

    p3_ms = float(p3["mean_of_process_medians_ms"])
    p5_ms = float(p5["mean_of_process_medians_ms"])
    p5_vs_p3 = {
        "speedup": p3_ms / p5_ms,
        "latency_reduction_percent": 100.0 * (1.0 - p5_ms / p3_ms),
        "saved_ms": p3_ms - p5_ms,
    }

    snn_summary = load_json(args.snn_summary.resolve())
    comparisons = []
    for point in snn_summary["comparison"]:
        snn_ms = float(point["s11_1_median_ms"])
        comparisons.append(
            {
                "horizon": int(point["horizon"]),
                "p5_median_ms": p5_ms,
                "s11_1_median_ms": snn_ms,
                "s11_1_latency_ratio_vs_p5": snn_ms / p5_ms,
                "s11_1_speedup_over_p5": p5_ms / snn_ms,
                "s11_1_top1": float(point["s11_1_top1"]),
                "s11_1_top5": float(point["s11_1_top5"]),
                "p5_top1": float(p5["accuracy"]["top1"]),
                "p5_top5": float(p5["accuracy"]["top5"]),
            }
        )

    artifact_paths = [*args.p3, *args.p5, args.snn_summary]
    payload = {
        "schema_version": 1,
        "experiment": "qann_p5_orin_stabilized_abba_n100",
        "protocol": "P3-P5-P5-P3, separate process, one resident model, 1500 ms stabilization",
        "device_name": all_rows[0]["device_name"],
        "samples": len(indices),
        "seed": all_rows[0]["seed"],
        "source_indices": indices,
        "source_indices_sha256": all_rows[0]["source_indices_sha256"],
        "p3": p3,
        "p5": p5,
        "p5_vs_p3": p5_vs_p3,
        "p5_configuration": {
            "qkv_fc1": "P3 M32xN64 K128 mode 5",
            "projection": "P1 M8xN32 selected; P5 large-tile candidates rejected by Orin timing",
            "fc2": "P5 M32xN64 K128 mode 3",
            "fc2_grid_ctas": 84,
            "fc2_mode3_registers_per_thread": 63,
            "fc2_mode3_dynamic_shared_bytes_per_cta": 14336,
            "fc2_mode3_register_cta_limit_per_sm": 4,
            "rejected_fc2_mode5_registers_per_thread": 90,
            "rejected_fc2_mode5_dynamic_shared_bytes_per_cta": 20480,
            "rejected_fc2_mode5_register_cta_limit_per_sm": 2,
        },
        "correctness": {
            "all_sample_indices_equal": True,
            "all_targets_bit_exact": targets_exact,
            "all_logits_bit_exact": logits_exact,
        },
        "s11_1_comparison": comparisons,
        "artifacts": [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path.resolve()),
            }
            for path in artifact_paths
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")
    print(
        f"P3={p3_ms:.6f} ms P5={p5_ms:.6f} ms "
        f"speedup={p5_vs_p3['speedup']:.6f}x"
    )


if __name__ == "__main__":
    main()
