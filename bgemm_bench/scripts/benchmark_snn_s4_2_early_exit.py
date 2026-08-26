#!/usr/bin/env python3
"""Benchmark S4.2 device-tail early exit against S4 and S4.1."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import benchmark_snn_s4_early_exit as early_exit  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import (  # noqa: E402
    DeviceTailEarlyExitCUDAGraph,
    FixedHorizonCUDAGraph,
    StepwiseEarlyExitCUDAGraph,
)


DEFAULT_POLICY = (
    REPO_DIR / "results/snn_s4_s4_1_early_exit_gpu0_20260806.json"
)
DEFAULT_OUTPUT = (
    REPO_DIR / "results/snn_s4_s4_1_s4_2_early_exit_gpu0_20260806.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-artifact", type=Path, default=DEFAULT_POLICY)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=early_exit.DEFAULT_CHECKPOINT,
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def time_s4_1(
    runner: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
    threshold: float,
) -> tuple[float, tuple[torch.Tensor, torch.Tensor, int, list[list[float]]]]:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    result = runner.replay_until(thresholds=threshold)
    return (time.perf_counter_ns() - started) / 1e6, result


def time_s4_2(
    runner: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    threshold: float,
) -> tuple[float, tuple[torch.Tensor, torch.Tensor, int, list[list[float]]]]:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    result = runner.replay_until(thresholds=threshold)
    return (time.perf_counter_ns() - started) / 1e6, result


def policy_split(
    count: int, seed: int, calibration_fraction: float
) -> tuple[set[int], list[int]]:
    positions = list(range(count))
    random.Random(seed ^ 0x541).shuffle(positions)
    calibration_count = round(count * calibration_fraction)
    calibration = set(positions[:calibration_count])
    validation = [
        position for position in range(count) if position not in calibration
    ]
    return calibration, validation


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    for path in (args.policy_artifact, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.warmup <= 0:
        raise ValueError("warmup must be positive")

    policy_artifact = json.loads(args.policy_artifact.read_text())
    threshold = float(
        policy_artifact["calibration"]["selected"]["threshold"]
    )
    calibration_fraction = float(
        policy_artifact["calibration_split"]["fraction"]
    )
    expected_source_indices = policy_artifact["source_indices"]

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S4.2 early-exit benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data, len(expected_source_indices), args.seed, device
    )
    if source_indices != expected_source_indices:
        raise RuntimeError(
            "sample order differs from the S4.1 calibration artifact"
        )
    _calibration_positions, validation_positions = policy_split(
        len(samples), args.seed, calibration_fraction
    )
    validation_samples = [samples[position] for position in validation_positions]
    images = validation_samples[0]["images"]

    fixed_model = early_exit.make_s4(qann, images, args, "s4_fixed_dynamic")
    step_model = early_exit.make_s4(qann, images, args, "s4_1_dynamic")
    tail_model = early_exit.make_s4(qann, images, args, "s4_2_dynamic")
    fixed = FixedHorizonCUDAGraph.capture(
        fixed_model, images, args.horizon, warmup_requests=5
    )
    stepwise = StepwiseEarlyExitCUDAGraph.capture(
        step_model, images, args.horizon, warmup_requests=5
    )
    tail = DeviceTailEarlyExitCUDAGraph.capture(
        tail_model, images, args.horizon, warmup_requests=5
    )

    fixed.stage_input_(images, horizon=args.horizon)
    fixed.replay(horizon=args.horizon)
    stepwise.stage_input_(images)
    stepwise.replay_until(
        thresholds=float("inf"), max_timestep=args.horizon
    )
    tail.stage_input_(images)
    tail.replay_until(thresholds=float("inf"), max_timestep=args.horizon)
    torch.cuda.synchronize(device)
    exact_by_timestep = {
        "S4.1": [
            bool(
                torch.equal(
                    fixed.logit_series[timestep],
                    stepwise.logit_series[timestep],
                )
            )
            for timestep in range(args.horizon)
        ],
        "S4.2": [
            bool(
                torch.equal(
                    fixed.logit_series[timestep],
                    tail.logit_series[timestep],
                )
            )
            for timestep in range(args.horizon)
        ],
    }
    if not all(exact_by_timestep["S4.1"]) or not all(
        exact_by_timestep["S4.2"]
    ):
        raise RuntimeError("S4.1 or S4.2 cumulative logits differ from S4")

    for index in range(args.warmup):
        sample = validation_samples[index % len(validation_samples)]
        early_exit.time_fixed(fixed, sample["images"], args.horizon)
        time_s4_1(stepwise, sample["images"], threshold)
        time_s4_2(tail, sample["images"], threshold)

    variants = ("S4", "S4.1", "S4.2")
    timings = {variant: [] for variant in variants}
    histograms = {
        "S4.1": {timestep: 0 for timestep in range(1, args.horizon + 1)},
        "S4.2": {timestep: 0 for timestep in range(1, args.horizon + 1)},
    }
    correct = {"S4": 0, "S4.1": 0, "S4.2": 0}
    agreements = {
        "exit_timestep": 0,
        "prediction": 0,
        "margins": 0,
    }
    records: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(validation_samples):
        order = variants[sample_index % 3 :] + variants[: sample_index % 3]
        results: dict[str, Any] = {}
        for variant in order:
            if variant == "S4":
                elapsed_ms = early_exit.time_fixed(
                    fixed, sample["images"], args.horizon
                )
                results[variant] = {
                    "prediction": int(fixed.prediction[0].item()),
                    "exit_timestep": args.horizon,
                    "margins": None,
                }
            elif variant == "S4.1":
                elapsed_ms, result = time_s4_1(
                    stepwise, sample["images"], threshold
                )
                results[variant] = {
                    "prediction": int(result[1][0].item()),
                    "exit_timestep": int(result[2]),
                    "margins": result[3],
                }
            else:
                elapsed_ms, result = time_s4_2(
                    tail, sample["images"], threshold
                )
                results[variant] = {
                    "prediction": int(result[1][0].item()),
                    "exit_timestep": int(result[2]),
                    "margins": result[3],
                }
            timings[variant].append(elapsed_ms)
            results[variant]["wall_ms"] = elapsed_ms

        target = int(sample["target"])
        for variant in variants:
            correct[variant] += int(results[variant]["prediction"] == target)
        for variant in ("S4.1", "S4.2"):
            histograms[variant][results[variant]["exit_timestep"]] += 1
        agreements["exit_timestep"] += int(
            results["S4.1"]["exit_timestep"]
            == results["S4.2"]["exit_timestep"]
        )
        agreements["prediction"] += int(
            results["S4.1"]["prediction"] == results["S4.2"]["prediction"]
        )
        agreements["margins"] += int(
            results["S4.1"]["margins"] == results["S4.2"]["margins"]
        )
        records.append(
            {
                "source_index": int(sample["source_index"]),
                "target": target,
                **results,
            }
        )
        if (sample_index + 1) % 100 == 0:
            print(
                f"benchmarked S4.2 dynamic "
                f"{sample_index + 1}/{len(validation_samples)}",
                flush=True,
            )

    count = len(validation_samples)
    summaries = {
        variant: early_exit.summarize(values)
        for variant, values in timings.items()
    }
    mean_s4 = float(summaries["S4"]["mean_ms"])
    mean_s4_1 = float(summaries["S4.1"]["mean_ms"])
    mean_s4_2 = float(summaries["S4.2"]["mean_ms"])
    artifact = {
        "schema_version": 1,
        "experiment": "snn_s4_2_device_tail_early_exit",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "policy_artifact": str(args.policy_artifact.resolve()),
        "threshold": threshold,
        "samples": count,
        "semantic_equivalence": {
            "cumulative_logits_bitwise_exact_by_timestep": exact_by_timestep,
            "S4_1_vs_S4_2_exit_timestep_agreement": agreements[
                "exit_timestep"
            ]
            / count,
            "S4_1_vs_S4_2_prediction_agreement": agreements["prediction"]
            / count,
            "S4_1_vs_S4_2_margin_trace_agreement": agreements["margins"]
            / count,
        },
        "accuracy": {
            variant: {
                "correct": correct[variant],
                "top1": 100.0 * correct[variant] / count,
            }
            for variant in variants
        },
        "exit_histograms": {
            variant: {
                str(timestep): exits
                for timestep, exits in histogram.items()
            }
            for variant, histogram in histograms.items()
        },
        "average_exit_timestep": {
            variant: sum(
                timestep * exits
                for timestep, exits in histograms[variant].items()
            )
            / count
            for variant in ("S4.1", "S4.2")
        },
        "wall_timing": summaries,
        "speedup": {
            "S4_over_S4.1_mean": mean_s4 / mean_s4_1,
            "S4_over_S4.2_mean": mean_s4 / mean_s4_2,
            "S4.1_over_S4.2_mean": mean_s4_1 / mean_s4_2,
            "S4.2_saved_vs_S4.1_mean_ms": mean_s4_1 - mean_s4_2,
            "S4.2_reduction_vs_fixed_S4_percent": 100.0
            * (1.0 - mean_s4_2 / mean_s4),
        },
        "contracts": {
            "S4": fixed.contract.to_dict(),
            "S4.1": stepwise.contract.to_dict(),
            "S4.2": tail.contract.to_dict(),
        },
        "invariants": {
            "S4": fixed.validate_replay_invariants(),
            "S4.1": stepwise.validate_replay_invariants(),
            "S4.2": tail.validate_replay_invariants(),
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(
        "S4={:.6f} ms S4.1={:.6f} ms S4.2={:.6f} ms "
        "S4/S4.2={:.4f}x".format(
            mean_s4, mean_s4_1, mean_s4_2, mean_s4 / mean_s4_2
        ),
        flush=True,
    )
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
