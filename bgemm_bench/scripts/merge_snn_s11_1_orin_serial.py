#!/usr/bin/env python3
"""Merge capacity-safe, separate-process Orin S11 and S11.1 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s11", type=Path, required=True)
    parser.add_argument("--s11-logits", type=Path, required=True)
    parser.add_argument("--s11-1", type=Path, required=True)
    parser.add_argument("--s11-1-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    s11 = load_json(args.s11)
    s111 = load_json(args.s11_1)
    if s11["variant"] != "S11" or s111["variant"] != "S11.1":
        raise ValueError("input variants must be S11 and S11.1")
    contract_keys = (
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
    )
    for key in contract_keys:
        if s11[key] != s111[key]:
            raise ValueError(f"run contract differs for {key}")

    a = torch.load(args.s11_logits, map_location="cpu", weights_only=True)
    b = torch.load(args.s11_1_logits, map_location="cpu", weights_only=True)
    for key in ("source_indices",):
        if a[key] != b[key]:
            raise ValueError(f"logit artifact differs for {key}")
    if not torch.equal(a["targets"], b["targets"]):
        raise ValueError("logit artifact targets differ")
    if a["logits"].shape != b["logits"].shape:
        raise ValueError("logit tensor shapes differ")

    baseline_logits = a["logits"].float()
    candidate_logits = b["logits"].float()
    delta = (candidate_logits - baseline_logits).abs()
    samples = baseline_logits.shape[0]
    exactness = []
    for timestep in range(8):
        per_sample_mean = delta[:, timestep].mean(dim=1)
        baseline_predictions = baseline_logits[:, timestep].argmax(dim=1)
        candidate_predictions = candidate_logits[:, timestep].argmax(dim=1)
        exactness.append(
            {
                "timestep": timestep + 1,
                "maximum_absolute_logit_error": float(delta[:, timestep].max()),
                "mean_absolute_logit_error": float(per_sample_mean.mean()),
                "prediction_agreement": float(
                    (baseline_predictions == candidate_predictions).float().mean()
                ),
                "bit_exact_samples": int(
                    (delta[:, timestep].amax(dim=1) == 0).sum().item()
                ),
                "samples": samples,
            }
        )

    fixed = []
    for baseline_row, candidate_row in zip(
        s11["fixed_horizon"], s111["fixed_horizon"]
    ):
        if baseline_row["horizon"] != candidate_row["horizon"]:
            raise ValueError("horizon rows differ")
        baseline = baseline_row["timing"]
        candidate = candidate_row["timing"]
        baseline_median = float(baseline["median_ms"])
        candidate_median = float(candidate["median_ms"])
        fixed.append(
            {
                "horizon": baseline_row["horizon"],
                "timing": {"S11": baseline, "S11.1": candidate},
                "S11.1_vs_S11": {
                    "median_saved_us": (baseline_median - candidate_median) * 1000,
                    "median_speedup": baseline_median / candidate_median,
                    "median_reduction_percent": (
                        (baseline_median - candidate_median)
                        / baseline_median
                        * 100
                    ),
                    "paired_delta_unavailable": True,
                },
            }
        )

    accuracy = {
        "samples": samples,
        "curves": {
            "S11": s11["accuracy"]["curve"],
            "S11.1": s111["accuracy"]["curve"],
        },
        "S11.1_vs_S11": exactness,
    }
    payload = {
        "schema_version": 1,
        "experiment": "snn_s11_vs_s11_1_orin_capacity_safe",
        "baseline_variant": "S11",
        "candidate_variant": "S11.1",
        "protocol": "separate_process_single_resident_model_unpaired_timing",
        "protocol_note": (
            "Each variant was measured in a fresh process to stay within Orin "
            "unified-memory capacity. Medians are comparable but not paired "
            "round-by-round or same-process ABBA measurements."
        ),
        "device_name": s11["device_name"],
        "checkpoint_sha256": s11["checkpoint_sha256"],
        "snn_checkpoint_sha256": s11["snn_checkpoint_sha256"],
        "dataset": {
            "path": s11["data"],
            "samples": s11["samples"],
            "seed": s11["seed"],
            "source_indices_sha256": s11["source_indices_sha256"],
            "partial_imagenet": (
                Path(s11["data"]) / ".allow_empty_imagenet_classes"
            ).is_file(),
        },
        "fixed_horizon": fixed,
        "accuracy": accuracy,
        "all_logits_bit_exact": bool(delta.max().item() == 0),
        "maximum_absolute_logit_error": float(delta.max()),
        "mean_absolute_logit_error": float(delta.mean()),
        "runs": {
            "S11": {
                "json": str(args.s11.resolve()),
                "json_sha256": sha256_file(args.s11),
                "logits": str(args.s11_logits.resolve()),
                "logits_sha256": sha256_file(args.s11_logits),
                "resources": s11["resources"],
            },
            "S11.1": {
                "json": str(args.s11_1.resolve()),
                "json_sha256": sha256_file(args.s11_1),
                "logits": str(args.s11_1_logits.resolve()),
                "logits_sha256": sha256_file(args.s11_1_logits),
                "resources": s111["resources"],
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
