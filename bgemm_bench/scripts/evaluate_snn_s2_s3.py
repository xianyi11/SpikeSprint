#!/usr/bin/env python3
"""Evaluate two SNN optimization variants on the same ImageNet cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import benchmark_snn_s0_s1 as ab_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument(
        "--variants",
        nargs=2,
        choices=("S1", "S2", "S3", "S4"),
        default=("S3", "S4"),
        metavar=("REFERENCE", "CANDIDATE"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/snn_s3_s4_accuracy1000_t1_t8.json",
    )
    return parser.parse_args()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.samples <= 0:
        raise ValueError("samples must be positive")
    if args.horizon <= 0 or args.horizon > args.model_timesteps:
        raise ValueError("horizon must be within model-timesteps")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("SNN variant evaluation requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    first_images = samples[0]["images"]
    runner_args = SimpleNamespace(
        model_timesteps=args.model_timesteps,
        realization_steps=args.realization_steps,
    )
    reference_variant, candidate_variant = args.variants
    runners = {
        variant: ab_benchmark.make_runner(
            qann, first_images, runner_args, args.horizon, variant
        )
        for variant in (reference_variant, candidate_variant)
    }

    correct = {
        variant: [0 for _ in range(args.horizon)]
        for variant in runners
    }
    agreement = [0 for _ in range(args.horizon)]
    max_abs_diff = [0.0 for _ in range(args.horizon)]
    predictions = {
        variant: [[] for _ in range(args.horizon)]
        for variant in runners
    }
    targets: list[int] = []

    for sample_index, sample in enumerate(samples):
        target = int(sample["target"])
        targets.append(target)
        series = {}
        for variant, runner in runners.items():
            runner.stage_input_(sample["images"], horizon=args.horizon)
            runner.replay(horizon=args.horizon)
            series[variant] = runner.logit_series.detach().clone()

        for timestep in range(args.horizon):
            prediction_reference = int(
                series[reference_variant][timestep].argmax(dim=1).item()
            )
            prediction_candidate = int(
                series[candidate_variant][timestep].argmax(dim=1).item()
            )
            predictions[reference_variant][timestep].append(
                prediction_reference
            )
            predictions[candidate_variant][timestep].append(
                prediction_candidate
            )
            correct[reference_variant][timestep] += int(
                prediction_reference == target
            )
            correct[candidate_variant][timestep] += int(
                prediction_candidate == target
            )
            agreement[timestep] += int(
                prediction_reference == prediction_candidate
            )
            max_abs_diff[timestep] = max(
                max_abs_diff[timestep],
                float(
                    (
                        series[reference_variant][timestep]
                        - series[candidate_variant][timestep]
                    )
                    .abs()
                    .max()
                    .item()
                ),
            )
        if (sample_index + 1) % 100 == 0:
            print(
                f"evaluated {sample_index + 1}/{len(samples)}",
                flush=True,
            )

    rows = []
    for timestep in range(args.horizon):
        rows.append(
            {
                "timestep": timestep + 1,
                "samples": len(samples),
                f"{reference_variant}_correct1": correct[reference_variant][
                    timestep
                ],
                f"{reference_variant}_top1": 100.0
                * correct[reference_variant][timestep]
                / len(samples),
                f"{candidate_variant}_correct1": correct[candidate_variant][
                    timestep
                ],
                f"{candidate_variant}_top1": 100.0
                * correct[candidate_variant][timestep]
                / len(samples),
                f"{candidate_variant}_minus_{reference_variant}_top1_pp": 100.0
                * (
                    correct[candidate_variant][timestep]
                    - correct[reference_variant][timestep]
                )
                / len(samples),
                "prediction_agreement": 100.0
                * agreement[timestep]
                / len(samples),
                "maximum_absolute_logit_difference": max_abs_diff[timestep],
            }
        )

    artifact = {
        "schema_version": 1,
        "experiment": "snn_variant_same_cohort_accuracy",
        "variants": [reference_variant, candidate_variant],
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "samples": len(samples),
        "seed": args.seed,
        "source_indices": source_indices,
        "rows": rows,
        "predictions": predictions,
        "targets": targets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    for row in rows:
        print(
            f"T{row['timestep']}: "
            f"{reference_variant}={row[f'{reference_variant}_top1']:.2f}% "
            f"{candidate_variant}={row[f'{candidate_variant}_top1']:.2f}% "
            "delta="
            f"{row[f'{candidate_variant}_minus_{reference_variant}_top1_pp']:+.2f} pp "
            f"agreement={row['prediction_agreement']:.2f}%"
        )
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
