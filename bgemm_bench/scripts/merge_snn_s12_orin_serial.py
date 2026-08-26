#!/usr/bin/env python3
"""Merge capacity-safe, separate-process Orin S11.1 and S12 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s11-1", type=Path, required=True)
    parser.add_argument("--s11-1-logits", type=Path, required=True)
    parser.add_argument("--s12", type=Path, required=True)
    parser.add_argument("--s12-logits", type=Path, required=True)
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
    baseline = json.loads(args.s11_1.read_text(encoding="utf-8"))
    candidate = json.loads(args.s12.read_text(encoding="utf-8"))
    if baseline["variant"] != "S11.1" or candidate["variant"] != "S12":
        raise ValueError("input variants must be S11.1 and S12")
    for key in (
        "device_name",
        "checkpoint_sha256",
        "snn_checkpoint_sha256",
        "data",
        "samples",
        "seed",
        "source_indices_sha256",
        "warmup",
        "rounds",
        "capture_warmup",
    ):
        if baseline[key] != candidate[key]:
            raise ValueError(f"run contract differs for {key}")

    a = torch.load(args.s11_1_logits, map_location="cpu", weights_only=True)
    b = torch.load(args.s12_logits, map_location="cpu", weights_only=True)
    if a["source_indices"] != b["source_indices"]:
        raise ValueError("source indices differ")
    if not torch.equal(a["targets"], b["targets"]):
        raise ValueError("targets differ")
    if a["logits"].shape != b["logits"].shape:
        raise ValueError("logit shapes differ")
    baseline_logits = a["logits"].float()
    candidate_logits = b["logits"].float()
    delta = (candidate_logits - baseline_logits).abs()
    samples = baseline_logits.shape[0]

    exactness = []
    for timestep in range(8):
        baseline_prediction = baseline_logits[:, timestep].argmax(dim=1)
        candidate_prediction = candidate_logits[:, timestep].argmax(dim=1)
        exactness.append(
            {
                "timestep": timestep + 1,
                "maximum_absolute_logit_error": float(delta[:, timestep].max()),
                "mean_absolute_logit_error": float(delta[:, timestep].mean()),
                "prediction_agreement": float(
                    (baseline_prediction == candidate_prediction).float().mean()
                ),
                "bit_exact_samples": int(
                    (delta[:, timestep].amax(dim=1) == 0).sum().item()
                ),
                "samples": samples,
            }
        )

    fixed = []
    for baseline_row, candidate_row in zip(
        baseline["fixed_horizon"], candidate["fixed_horizon"]
    ):
        if baseline_row["horizon"] != candidate_row["horizon"]:
            raise ValueError("horizon rows differ")
        baseline_median = float(baseline_row["timing"]["median_ms"])
        candidate_median = float(candidate_row["timing"]["median_ms"])
        saved = baseline_median - candidate_median
        fixed.append(
            {
                "horizon": baseline_row["horizon"],
                "timing": {
                    "S11.1": baseline_row["timing"],
                    "S12": candidate_row["timing"],
                },
                "S12_vs_S11.1": {
                    "median_saved_us": saved * 1000.0,
                    "median_speedup": baseline_median / candidate_median,
                    "median_reduction_percent": saved / baseline_median * 100.0,
                    "paired_delta_unavailable": True,
                },
            }
        )

    payload = {
        "schema_version": 1,
        "experiment": "snn_s11_1_vs_s12_orin_capacity_safe",
        "baseline_variant": "S11.1",
        "candidate_variant": "S12",
        "protocol": "separate_process_single_resident_model_unpaired_timing",
        "device_name": baseline["device_name"],
        "dataset": {
            "path": baseline["data"],
            "samples": baseline["samples"],
            "seed": baseline["seed"],
            "source_indices_sha256": baseline["source_indices_sha256"],
        },
        "fixed_horizon": fixed,
        "accuracy": {
            "samples": samples,
            "curves": {
                "S11.1": baseline["accuracy"]["curve"],
                "S12": candidate["accuracy"]["curve"],
            },
            "S12_vs_S11.1": exactness,
        },
        "all_logits_bit_exact": bool(delta.max().item() == 0),
        "maximum_absolute_logit_error": float(delta.max()),
        "mean_absolute_logit_error": float(delta.mean()),
        "runs": {
            "S11.1": {
                "json": str(args.s11_1.resolve()),
                "json_sha256": sha256_file(args.s11_1),
                "logits": str(args.s11_1_logits.resolve()),
                "logits_sha256": sha256_file(args.s11_1_logits),
                "resources": baseline["resources"],
            },
            "S12": {
                "json": str(args.s12.resolve()),
                "json_sha256": sha256_file(args.s12),
                "logits": str(args.s12_logits.resolve()),
                "logits_sha256": sha256_file(args.s12_logits),
                "resources": candidate["resources"],
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
