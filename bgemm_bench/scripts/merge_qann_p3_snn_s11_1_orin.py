#!/usr/bin/env python3
"""Merge two serial Orin P3 runs with the accepted S11.1 ABBA result."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p3-run", type=Path, action="append", required=True)
    parser.add_argument("--snn-summary", type=Path, required=True)
    parser.add_argument("--snn-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_logits(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"source_indices", "targets", "logits"}
    if not required.issubset(payload):
        raise ValueError(f"{path} lacks {sorted(required - set(payload))}")
    return payload


def topk_curve(logits: torch.Tensor, targets: torch.Tensor) -> list[dict[str, Any]]:
    if logits.ndim != 3:
        raise ValueError(f"expected [samples,timesteps,classes], got {tuple(logits.shape)}")
    rows = []
    for timestep in range(logits.shape[1]):
        top5 = logits[:, timestep].topk(5, dim=1).indices
        top1_correct = int((top5[:, 0] == targets).sum().item())
        top5_correct = int((top5 == targets[:, None]).any(dim=1).sum().item())
        rows.append(
            {
                "timestep": timestep + 1,
                "top1_correct": top1_correct,
                "top5_correct": top5_correct,
                "top1": 100.0 * top1_correct / len(targets),
                "top5": 100.0 * top5_correct / len(targets),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if len(args.p3_run) != 2:
        raise ValueError("exactly two --p3-run files are required")
    p3_runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.p3_run]
    snn = json.loads(args.snn_summary.read_text(encoding="utf-8"))

    contract_keys = (
        "variant",
        "device_name",
        "checkpoint_sha256",
        "source_qann_checkpoint",
        "data",
        "samples",
        "seed",
        "source_indices",
        "source_indices_sha256",
        "accuracy",
        "p3_environment",
        "inventory",
    )
    for key in contract_keys:
        if p3_runs[0][key] != p3_runs[1][key]:
            raise ValueError(f"P3 run contract differs for {key}")
    for run in p3_runs:
        if not run["correctness"]["eager_vs_graph"]["bit_exact"]:
            raise ValueError("P3 eager/graph correctness gate failed")
    if p3_runs[0]["source_indices_sha256"] != snn["dataset"]["source_indices_sha256"]:
        raise ValueError("P3 and S11.1 use different ImageNet source indices")
    if p3_runs[0]["samples"] != snn["dataset"]["samples"]:
        raise ValueError("P3 and S11.1 sample counts differ")
    if p3_runs[0]["seed"] != snn["dataset"]["seed"]:
        raise ValueError("P3 and S11.1 seeds differ")
    if p3_runs[0]["device_name"] != snn["device_name"]:
        raise ValueError("P3 and S11.1 device names differ")

    p3_logits = [load_logits(Path(run["logits_artifact"])) for run in p3_runs]
    if p3_logits[0]["source_indices"] != p3_logits[1]["source_indices"]:
        raise ValueError("P3 logits source indices differ")
    if not torch.equal(p3_logits[0]["targets"], p3_logits[1]["targets"]):
        raise ValueError("P3 logits targets differ")
    if not torch.equal(p3_logits[0]["logits"], p3_logits[1]["logits"]):
        raise ValueError("P3 logits differ across fresh processes")

    snn_logits = load_logits(args.snn_logits)
    if p3_logits[0]["source_indices"] != snn_logits["source_indices"]:
        raise ValueError("P3 and S11.1 logits source indices differ")
    if not torch.equal(p3_logits[0]["targets"], snn_logits["targets"]):
        raise ValueError("P3 and S11.1 targets differ")
    snn_curve = topk_curve(snn_logits["logits"], snn_logits["targets"])
    published_snn_top1 = [
        float(row["top1"]) for row in snn["accuracy"]["curves"]["S11.1"]
    ]
    if published_snn_top1 != [float(row["top1"]) for row in snn_curve]:
        raise ValueError("derived S11.1 top-1 curve differs from published summary")

    p3_medians = [float(run["timing"]["median_ms"]) for run in p3_runs]
    p3_median = sum(p3_medians) / len(p3_medians)
    p3_accuracy = p3_runs[0]["accuracy"]
    comparison = []
    for snn_row, accuracy_row in zip(snn["fixed_horizon"], snn_curve):
        horizon = int(snn_row["horizon"])
        snn_median = float(snn_row["order_balanced_median_ms"]["S11.1"])
        delta_ms = snn_median - p3_median
        comparison.append(
            {
                "horizon": horizon,
                "p3_median_ms": p3_median,
                "s11_1_median_ms": snn_median,
                "s11_1_minus_p3_ms": delta_ms,
                "s11_1_latency_ratio_vs_p3": snn_median / p3_median,
                "s11_1_speedup_over_p3": p3_median / snn_median,
                "s11_1_latency_reduction_vs_p3_percent": (
                    (p3_median - snn_median) / p3_median * 100.0
                ),
                "p3_top1": float(p3_accuracy["top1"]),
                "p3_top5": float(p3_accuracy["top5"]),
                "s11_1_top1": float(accuracy_row["top1"]),
                "s11_1_top5": float(accuracy_row["top5"]),
                "s11_1_minus_p3_top1_points": (
                    float(accuracy_row["top1"]) - float(p3_accuracy["top1"])
                ),
                "s11_1_minus_p3_top5_points": (
                    float(accuracy_row["top5"]) - float(p3_accuracy["top5"])
                ),
            }
        )

    payload = {
        "schema_version": 1,
        "experiment": "qann_p3_vs_snn_s11_1_orin_imagenet_capacity_safe",
        "protocol": (
            "P3 uses two fresh single-model processes; S11.1 uses the accepted "
            "two-process order-balanced medians from the prior A-B-B-A run. "
            "All runs use aligned resident-input request boundaries and fixed "
            "ImageNet samples. S11.1 additionally includes the required "
            "device-tail exit-status readback."
        ),
        "device_name": p3_runs[0]["device_name"],
        "dataset": {
            "path": p3_runs[0]["data"],
            "samples": p3_runs[0]["samples"],
            "seed": p3_runs[0]["seed"],
            "source_indices_sha256": p3_runs[0]["source_indices_sha256"],
        },
        "checkpoints": {
            "p3_compact_w4": p3_runs[0]["checkpoint_sha256"],
            "source_qann": p3_runs[0]["source_qann_checkpoint"],
            "snn_bias_allocation": snn["snn_checkpoint_sha256"],
        },
        "p3": {
            "fresh_process_medians_ms": p3_medians,
            "mean_of_process_medians_ms": p3_median,
            "accuracy": p3_accuracy,
            "all_fresh_process_logits_bit_exact": True,
        },
        "s11_1": {
            "accuracy_curve": snn_curve,
            "source_summary": str(args.snn_summary.resolve()),
            "source_summary_sha256": sha256_file(args.snn_summary),
        },
        "comparison": comparison,
        "artifacts": {
            "p3_runs": [
                {
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                    "logits": run["logits_artifact"],
                    "logits_sha256": run["logits_artifact_sha256"],
                    "resources": run["resources"],
                }
                for path, run in zip(args.p3_run, p3_runs)
            ],
            "s11_1_logits": {
                "path": str(args.snn_logits.resolve()),
                "sha256": sha256_file(args.snn_logits),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
