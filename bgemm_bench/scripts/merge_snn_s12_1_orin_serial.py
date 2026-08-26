#!/usr/bin/env python3
"""Merge capacity-safe, separate-process Orin S12 and S12.1 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s12", type=Path, required=True)
    parser.add_argument("--s12-logits", type=Path, required=True)
    parser.add_argument("--s12-1", type=Path, required=True)
    parser.add_argument("--s12-1-logits", type=Path, required=True)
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
    runs = {
        "S12": json.loads(args.s12.read_text(encoding="utf-8")),
        "S12.1": json.loads(args.s12_1.read_text(encoding="utf-8")),
    }
    if any(runs[name]["variant"] != name for name in runs):
        raise ValueError("input variants must be S12 and S12.1")
    for key in (
        "device_name", "checkpoint_sha256", "snn_checkpoint_sha256", "data",
        "samples", "seed", "source_indices_sha256", "warmup", "rounds",
        "capture_warmup",
    ):
        if runs["S12"][key] != runs["S12.1"][key]:
            raise ValueError(f"run contract differs for {key}")

    artifacts = {
        "S12": torch.load(args.s12_logits, map_location="cpu", weights_only=True),
        "S12.1": torch.load(
            args.s12_1_logits, map_location="cpu", weights_only=True
        ),
    }
    if artifacts["S12"]["source_indices"] != artifacts["S12.1"]["source_indices"]:
        raise ValueError("source indices differ")
    if not torch.equal(artifacts["S12"]["targets"], artifacts["S12.1"]["targets"]):
        raise ValueError("targets differ")
    a = artifacts["S12"]["logits"].float()
    b = artifacts["S12.1"]["logits"].float()
    delta = (b - a).abs()
    samples = int(a.shape[0])

    exactness = []
    for timestep in range(8):
        exactness.append(
            {
                "timestep": timestep + 1,
                "maximum_absolute_logit_error": float(delta[:, timestep].max()),
                "mean_absolute_logit_error": float(delta[:, timestep].mean()),
                "prediction_agreement": float(
                    (a[:, timestep].argmax(1) == b[:, timestep].argmax(1))
                    .float()
                    .mean()
                ),
                "bit_exact_samples": int(
                    (delta[:, timestep].amax(1) == 0).sum().item()
                ),
                "samples": samples,
            }
        )

    fixed = []
    for base, candidate in zip(
        runs["S12"]["fixed_horizon"], runs["S12.1"]["fixed_horizon"]
    ):
        if base["horizon"] != candidate["horizon"]:
            raise ValueError("horizon rows differ")
        base_ms = float(base["timing"]["median_ms"])
        candidate_ms = float(candidate["timing"]["median_ms"])
        saved_ms = base_ms - candidate_ms
        fixed.append(
            {
                "horizon": base["horizon"],
                "timing": {"S12": base["timing"], "S12.1": candidate["timing"]},
                "S12.1_vs_S12": {
                    "median_saved_us": saved_ms * 1000.0,
                    "median_speedup": base_ms / candidate_ms,
                    "median_reduction_percent": 100.0 * saved_ms / base_ms,
                    "paired_delta_unavailable": True,
                },
            }
        )

    payload = {
        "schema_version": 1,
        "experiment": "snn_s12_vs_s12_1_orin_capacity_safe",
        "baseline_variant": "S12",
        "candidate_variant": "S12.1",
        "protocol": "separate_process_single_resident_model_unpaired_timing",
        "device_name": runs["S12"]["device_name"],
        "dataset": {
            key: runs["S12"][key]
            for key in ("data", "samples", "seed", "source_indices_sha256")
        },
        "fixed_horizon": fixed,
        "accuracy": {
            "samples": samples,
            "curves": {
                name: runs[name]["accuracy"]["curve"] for name in runs
            },
            "S12.1_vs_S12": exactness,
        },
        "all_logits_bit_exact": bool(delta.max().item() == 0),
        "maximum_absolute_logit_error": float(delta.max()),
        "mean_absolute_logit_error": float(delta.mean()),
        "runs": {
            "S12": {
                "json": str(args.s12.resolve()),
                "json_sha256": sha256_file(args.s12),
                "logits": str(args.s12_logits.resolve()),
                "logits_sha256": sha256_file(args.s12_logits),
                "resources": runs["S12"]["resources"],
            },
            "S12.1": {
                "json": str(args.s12_1.resolve()),
                "json_sha256": sha256_file(args.s12_1),
                "logits": str(args.s12_1_logits.resolve()),
                "logits_sha256": sha256_file(args.s12_1_logits),
                "resources": runs["S12.1"]["resources"],
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
