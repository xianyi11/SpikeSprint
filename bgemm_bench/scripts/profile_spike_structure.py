#!/usr/bin/env python
"""Measure the per-timestep STRUCTURE of the A2 spike tensors, not just their density.

Density alone does not buy anything on a tensor core -- the repo has already shown that
unstructured spike sparsity is unusable at 128x512 and 16x256 tile granularity. What
decides whether the remaining hardware levers apply is the *shape* of the nonzeros:

  row quiescence   fraction of tokens whose entire spike row is zero. Such a token
                   contributes zero delta to every downstream linear, so it can be
                   gathered out exactly (no charge is lost, nothing is approximated).
                   This is the lever that reduces state traffic, which the roofline
                   says dominates a timestep.

  4-group histogram  nonzeros per group of 4 consecutive K elements. Ada's `mma.sp`
                   consumes a 2:4 pattern and retires 2x the logical K per issue
                   (measured 2623 TOPS for s4 vs 1314 dense, see src/mma_sp_rate.cu).
                   Groups holding >=3 nonzeros violate the pattern. For a dense ANN
                   the only fix is to drop values, which is lossy pruning. An SNN may
                   instead DEFER the surplus spikes to the next timestep: charge is
                   conserved, so the terminal state is provably unchanged. This script
                   measures how much charge that deferral would actually move, which is
                   what decides whether the anytime curve is disturbed at all.

Usage:
  CUDA_VISIBLE_DEVICES=4 python scripts/profile_spike_structure.py --images 4 --timesteps 8
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


class SpikeStructureRecorder:
    """Accumulates structure statistics for every DeltaLinear input."""

    def __init__(self) -> None:
        self.stats: dict[tuple[str, int], dict] = defaultdict(
            lambda: {
                "elements": 0,
                "nonzero": 0,
                "positive": 0,
                "negative": 0,
                "rows": 0,
                "rows_all_zero": 0,
                "groups4": 0,
                "hist4": [0, 0, 0, 0, 0],
                "excess_over_2of4": 0,
                "excess_over_1of4": 0,
                "calls": 0,
            }
        )

    def observe(self, name: str, timestep: int, x: torch.Tensor) -> None:
        entry = self.stats[(name, timestep)]
        flat = x.reshape(-1, x.shape[-1])
        nz = flat != 0
        entry["elements"] += flat.numel()
        entry["nonzero"] += int(nz.sum())
        entry["positive"] += int((flat > 0).sum())
        entry["negative"] += int((flat < 0).sum())
        entry["rows"] += flat.shape[0]
        entry["rows_all_zero"] += int((~nz.any(dim=1)).sum())
        entry["calls"] += 1

        k = flat.shape[1]
        if k % 4 == 0:
            counts = nz.reshape(flat.shape[0], k // 4, 4).sum(dim=2)
            entry["groups4"] += counts.numel()
            binned = torch.bincount(counts.reshape(-1), minlength=5)
            for index in range(5):
                entry["hist4"][index] += int(binned[index])
            entry["excess_over_2of4"] += int((counts - 2).clamp_min(0).sum())
            entry["excess_over_1of4"] += int((counts - 1).clamp_min(0).sum())

    def rows(self) -> list[dict]:
        out = []
        for (name, timestep), entry in sorted(self.stats.items()):
            elements = entry["elements"] or 1
            nonzero = entry["nonzero"] or 1
            groups = entry["groups4"] or 1
            out.append(
                {
                    "layer": name,
                    "timestep": timestep,
                    "density": entry["nonzero"] / elements,
                    "zero_fraction": 1.0 - entry["nonzero"] / elements,
                    "positive_fraction": entry["positive"] / elements,
                    "negative_fraction": entry["negative"] / elements,
                    "row_quiescent_fraction": entry["rows_all_zero"]
                    / (entry["rows"] or 1),
                    "hist4_fraction": [h / groups for h in entry["hist4"]],
                    "groups_violating_2of4": (entry["hist4"][3] + entry["hist4"][4])
                    / groups,
                    "spikes_deferred_for_2of4": entry["excess_over_2of4"] / nonzero,
                    "spikes_deferred_for_1of4": entry["excess_over_1of4"] / nonzero,
                    "elements": entry["elements"],
                    "rows": entry["rows"],
                }
            )
        return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/spike_structure.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    # runtime=None keeps every tensor in plain torch form, which is what we need in
    # order to inspect the spike frames; the packed backends hand bit-planes straight
    # to CUDA and never materialize an A2 tensor we could measure.
    snn = (
        evaluation.SNNQViT(
            qann,
            timesteps=args.timesteps,
            realization_steps=2,
            encoding="analog",
            runtime=None,
            name="",
        )
        .to(device)
        .eval()
    )

    recorder = SpikeStructureRecorder()
    original_forward = evaluation.DeltaLinear.forward

    def instrumented(self, x_delta: torch.Tensor, timestep: int):
        recorder.observe(self.name, timestep, x_delta)
        return original_forward(self, x_delta, timestep)

    evaluation.DeltaLinear.forward = instrumented
    try:
        samples, source_indices = graph_benchmark.load_samples(
            args.data, args.images, args.seed, device
        )
        with torch.inference_mode():
            for sample in samples:
                snn.reset()
                images = sample["images"]
                zero_images = torch.zeros_like(images)
                for timestep in range(args.timesteps):
                    snn.forward_step(images, zero_images, timestep)
    finally:
        evaluation.DeltaLinear.forward = original_forward

    rows = recorder.rows()

    # Aggregate per timestep across all block linears, weighting by element count.
    per_timestep: dict[int, dict] = {}
    for row in rows:
        if not row["layer"].startswith("blocks."):
            continue
        bucket = per_timestep.setdefault(
            row["timestep"],
            {"elements": 0, "nonzero": 0.0, "rows": 0, "quiescent": 0.0,
             "deferred2": 0.0, "violating": 0.0, "groups": 0.0},
        )
        bucket["elements"] += row["elements"]
        bucket["nonzero"] += row["density"] * row["elements"]
        bucket["rows"] += row["rows"]
        bucket["quiescent"] += row["row_quiescent_fraction"] * row["rows"]
        bucket["deferred2"] += row["spikes_deferred_for_2of4"] * row["density"] * row["elements"]
        bucket["violating"] += row["groups_violating_2of4"] * row["elements"] / 4
        bucket["groups"] += row["elements"] / 4

    print(f"\nsamples: {source_indices}  timesteps: {args.timesteps}\n")
    print(
        f"{'t':>3} {'density':>9} {'row-quiescent':>14} {'groups>2of4':>12} "
        f"{'spikes deferred for 2:4':>24}"
    )
    summary = []
    for timestep in sorted(per_timestep):
        b = per_timestep[timestep]
        density = b["nonzero"] / b["elements"]
        quiescent = b["quiescent"] / b["rows"]
        violating = b["violating"] / b["groups"]
        deferred = b["deferred2"] / (b["nonzero"] or 1)
        summary.append(
            {
                "timestep": timestep,
                "density": density,
                "row_quiescent_fraction": quiescent,
                "groups_violating_2of4": violating,
                "spike_fraction_deferred_for_2of4": deferred,
            }
        )
        print(
            f"{timestep:3d} {density:9.4f} {quiescent:14.4f} {violating:12.5f} "
            f"{deferred:24.5f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "a2_spike_structure",
                "images": args.images,
                "source_indices": source_indices,
                "timesteps": args.timesteps,
                "per_timestep": summary,
                "per_layer_timestep": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
