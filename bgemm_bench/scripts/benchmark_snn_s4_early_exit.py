#!/usr/bin/env python3
"""Benchmark S4.1 stateful per-step CUDA Graph early exit."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import (  # noqa: E402
    FixedHorizonCUDAGraph,
    StepwiseEarlyExitCUDAGraph,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
DEFAULT_OUTPUT = (
    REPO_DIR / "results/snn_s4_s4_1_early_exit_gpu0_20260806.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--step-timing-rounds", type=int, default=100)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument("--max-top1-drop-pp", type=float, default=0.2)
    parser.add_argument("--min-final-agreement", type=float, default=0.99)
    parser.add_argument("--threshold-grid", type=int, default=401)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty sample")
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = fraction * (len(ordered) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "samples": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p10_ms": percentile(0.10),
        "p90_ms": percentile(0.90),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "stdev_ms": statistics.pstdev(values),
    }


def make_s4(
    qann: torch.nn.Module,
    images: torch.Tensor,
    args: argparse.Namespace,
    role: str,
) -> torch.nn.Module:
    os.environ["BGEMM_SNN_STATE_VARIANT"] = "S1"
    os.environ["BGEMM_SNN_OPT_VARIANT"] = "S4"
    os.environ["BGEMM_SNN_FUSED_W4_QKV_STBIF"] = "0"
    runtime_args = SimpleNamespace(
        bitpack_backend="native_w4a2",
        model_timesteps=args.model_timesteps,
        realization_steps=args.realization_steps,
        native_dyht_stbif=True,
        native_aa_output_pack=True,
        native_w4_fc1_stbif=True,
        native_w4_proj_residual_dyht_stbif=False,
        native_fc2_exact_sparse_t4=False,
    )
    _runtime, snn = graph_benchmark.make_snn(
        qann,
        "snn_sparse_bitpack",
        runtime_args,
        images.device,
        role=role,
    )
    return snn


def time_fixed(
    runner: FixedHorizonCUDAGraph,
    images: torch.Tensor,
    horizon: int,
) -> float:
    runner.stage_input_(images, horizon=horizon)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    runner.replay(horizon=horizon)
    torch.cuda.synchronize(images.device)
    return (time.perf_counter_ns() - started) / 1e6


def time_checked_full(
    runner: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
) -> float:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    _logits, _prediction, exit_timestep, _margins = runner.replay_until(
        thresholds=float("inf")
    )
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    if exit_timestep != runner.contract.horizon:
        raise RuntimeError("forced-full S4.1 request exited before the horizon")
    return elapsed_ms


def benchmark_full_overhead(
    fixed: FixedHorizonCUDAGraph,
    stepwise: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    for index in range(args.warmup):
        if index % 2 == 0:
            time_fixed(fixed, images, args.horizon)
            time_checked_full(stepwise, images)
        else:
            time_checked_full(stepwise, images)
            time_fixed(fixed, images, args.horizon)

    timings = {"S4": [], "S4.1_full_check": []}
    raw: list[dict[str, Any]] = []
    for pair in range(args.pairs):
        order = (
            ("S4", "S4.1_full_check")
            if pair % 2 == 0
            else ("S4.1_full_check", "S4")
        )
        for order_position, variant in enumerate(order):
            elapsed = (
                time_fixed(fixed, images, args.horizon)
                if variant == "S4"
                else time_checked_full(stepwise, images)
            )
            timings[variant].append(elapsed)
            raw.append(
                {
                    "pair": pair,
                    "order_position": order_position,
                    "variant": variant,
                    "wall_ms": elapsed,
                }
            )

    s4 = summarize(timings["S4"])
    s4_1 = summarize(timings["S4.1_full_check"])
    return {
        "timing_contract": {
            "timer": "perf_counter_ns plus CUDA synchronize",
            "same_process": True,
            "same_gpu": True,
            "alternating_order_each_pair": True,
            "resident_input": True,
            "external_ingress_population_excluded": True,
            "captured_ingress_d2d_included": True,
            "S4_1_top2_margin_and_eight_host_syncs_included": True,
        },
        "timing": {"S4": s4, "S4.1_full_check": s4_1},
        "S4_1_vs_S4": {
            "median_extra_us": 1000.0
            * (s4_1["median_ms"] - s4["median_ms"]),
            "median_regression_percent": 100.0
            * (s4_1["median_ms"] / s4["median_ms"] - 1.0),
            "S4_over_S4_1": s4["median_ms"] / s4_1["median_ms"],
        },
        "raw_interleaved": raw,
    }


def benchmark_step_times(
    runner: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
    rounds: int,
) -> list[dict[str, Any]]:
    per_step = [[] for _ in range(runner.contract.horizon)]
    for _ in range(rounds):
        runner.stage_input_(images)
        torch.cuda.synchronize(images.device)
        for timestep in range(1, runner.contract.horizon + 1):
            started = time.perf_counter_ns()
            runner.replay_step(timestep)
            per_step[timestep - 1].append(
                (time.perf_counter_ns() - started) / 1e6
            )
    return [
        {"timestep": timestep + 1, **summarize(values)}
        for timestep, values in enumerate(per_step)
    ]


def collect_full_records(
    runner: StepwiseEarlyExitCUDAGraph,
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    accuracy = [
        {"timestep": timestep + 1, "correct": 0, "samples": len(samples)}
        for timestep in range(runner.contract.horizon)
    ]
    for sample_index, sample in enumerate(samples):
        runner.stage_input_(sample["images"])
        predictions: list[int] = []
        margins: list[float] = []
        for timestep in range(1, runner.contract.horizon + 1):
            _logits, prediction, host_margins = runner.replay_step(timestep)
            predicted = int(prediction[0].item())
            predictions.append(predicted)
            margins.append(host_margins[0])
            accuracy[timestep - 1]["correct"] += int(
                predicted == sample["target"]
            )
        records.append(
            {
                "position": int(sample["position"]),
                "source_index": int(sample["source_index"]),
                "target": int(sample["target"]),
                "predictions": predictions,
                "margins": margins,
            }
        )
        if (sample_index + 1) % 100 == 0:
            print(
                f"collected full S4.1 decisions "
                f"{sample_index + 1}/{len(samples)}",
                flush=True,
            )
    for row in accuracy:
        row["top1"] = 100.0 * row["correct"] / row["samples"]
    return records, accuracy


def simulate_policy(
    records: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    correct = 0
    final_agreement = 0
    exit_sum = 0
    histogram: dict[int, int] = {}
    for record in records:
        horizon = len(record["predictions"])
        exit_timestep = horizon
        for timestep in range(1, horizon):
            if record["margins"][timestep - 1] >= threshold:
                exit_timestep = timestep
                break
        prediction = record["predictions"][exit_timestep - 1]
        correct += int(prediction == record["target"])
        final_agreement += int(
            prediction == record["predictions"][horizon - 1]
        )
        exit_sum += exit_timestep
        histogram[exit_timestep] = histogram.get(exit_timestep, 0) + 1
    count = len(records)
    return {
        "threshold": threshold,
        "samples": count,
        "correct": correct,
        "top1": 100.0 * correct / count,
        "final_prediction_agreement": 100.0 * final_agreement / count,
        "average_exit_timestep": exit_sum / count,
        "exit_histogram": {
            str(timestep): histogram.get(timestep, 0)
            for timestep in range(1, len(records[0]["predictions"]) + 1)
        },
    }


def calibrate_threshold(
    records: list[dict[str, Any]],
    *,
    max_top1_drop_pp: float,
    min_final_agreement: float,
    grid_size: int,
) -> dict[str, Any]:
    if not records:
        raise ValueError("calibration records cannot be empty")
    values = sorted(
        record["margins"][timestep]
        for record in records
        for timestep in range(len(record["margins"]) - 1)
    )
    candidate_indices = {
        round(index * (len(values) - 1) / (grid_size - 1))
        for index in range(grid_size)
    }
    candidates = sorted({values[index] for index in candidate_indices})
    candidates.append(float("inf"))

    final_correct = sum(
        int(record["predictions"][-1] == record["target"])
        for record in records
    )
    allowed_drop = max_top1_drop_pp * len(records) / 100.0
    minimum_correct = math.ceil(final_correct - allowed_drop)
    minimum_agreement_count = math.ceil(
        min_final_agreement * len(records)
    )
    valid: list[dict[str, Any]] = []
    for threshold in candidates:
        result = simulate_policy(records, threshold)
        agreement_count = round(
            result["final_prediction_agreement"] * len(records) / 100.0
        )
        if (
            result["correct"] >= minimum_correct
            and agreement_count >= minimum_agreement_count
        ):
            valid.append(result)
    if not valid:
        raise RuntimeError("no threshold satisfies the calibration constraints")
    selected = min(
        valid,
        key=lambda row: (
            row["average_exit_timestep"],
            -row["correct"],
            -row["final_prediction_agreement"],
            -row["threshold"],
        ),
    )
    return {
        "metric": "cumulative_logit_top1_minus_top2",
        "search": "global_threshold_quantile_grid",
        "grid_size": grid_size,
        "constraints": {
            "max_top1_drop_pp_vs_T8": max_top1_drop_pp,
            "min_final_prediction_agreement": 100.0
            * min_final_agreement,
            "T8_correct": final_correct,
            "minimum_correct": minimum_correct,
            "minimum_agreement_count": minimum_agreement_count,
        },
        "selected": selected,
    }


def benchmark_dynamic_policy(
    fixed: FixedHorizonCUDAGraph,
    runner: StepwiseEarlyExitCUDAGraph,
    samples: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    fixed_timings: list[float] = []
    dynamic_timings: list[float] = []
    correct = 0
    final_records: list[dict[str, Any]] = []
    histogram = {
        timestep: 0 for timestep in range(1, runner.contract.horizon + 1)
    }
    for sample_index, sample in enumerate(samples):
        dynamic_result: tuple[
            torch.Tensor,
            torch.Tensor,
            int,
            list[list[float]],
        ] | None = None
        dynamic_elapsed_ms = 0.0
        fixed_elapsed_ms = 0.0
        order = (
            ("S4.1_dynamic", "S4")
            if sample_index % 2 == 0
            else ("S4", "S4.1_dynamic")
        )
        for variant in order:
            if variant == "S4":
                fixed_elapsed_ms = time_fixed(
                    fixed,
                    sample["images"],
                    fixed.contract.horizon,
                )
            else:
                runner.stage_input_(sample["images"])
                torch.cuda.synchronize(sample["images"].device)
                started = time.perf_counter_ns()
                dynamic_result = runner.replay_until(thresholds=threshold)
                dynamic_elapsed_ms = (
                    time.perf_counter_ns() - started
                ) / 1e6
        if dynamic_result is None:
            raise AssertionError("dynamic replay did not execute")
        _logits, prediction, exit_timestep, margins = dynamic_result
        predicted = int(prediction[0].item())
        fixed_timings.append(fixed_elapsed_ms)
        dynamic_timings.append(dynamic_elapsed_ms)
        correct += int(predicted == sample["target"])
        histogram[exit_timestep] += 1
        final_records.append(
            {
                "source_index": int(sample["source_index"]),
                "target": int(sample["target"]),
                "prediction": predicted,
                "exit_timestep": exit_timestep,
                "exit_margin": margins[-1][0],
                "S4_wall_ms": fixed_elapsed_ms,
                "S4_1_dynamic_wall_ms": dynamic_elapsed_ms,
            }
        )
        if (sample_index + 1) % 100 == 0:
            print(
                f"benchmarked dynamic S4.1 "
                f"{sample_index + 1}/{len(samples)}",
                flush=True,
            )
    count = len(samples)
    return {
        "threshold": threshold,
        "samples": count,
        "correct": correct,
        "top1": 100.0 * correct / count,
        "average_exit_timestep": sum(
            timestep * exits for timestep, exits in histogram.items()
        )
        / count,
        "exit_histogram": {
            str(timestep): exits for timestep, exits in histogram.items()
        },
        "wall_timing": {
            "S4": summarize(fixed_timings),
            "S4.1_dynamic": summarize(dynamic_timings),
        },
        "S4_1_dynamic_vs_S4": {
            "mean_speedup": (
                statistics.mean(fixed_timings)
                / statistics.mean(dynamic_timings)
            ),
            "mean_saved_ms": (
                statistics.mean(fixed_timings)
                - statistics.mean(dynamic_timings)
            ),
            "mean_reduction_percent": 100.0
            * (
                1.0
                - statistics.mean(dynamic_timings)
                / statistics.mean(fixed_timings)
            ),
            "median_speedup": (
                statistics.median(fixed_timings)
                / statistics.median(dynamic_timings)
            ),
        },
        "records": final_records,
    }


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if not 1 <= args.horizon <= args.model_timesteps:
        raise ValueError("horizon must be within model-timesteps")
    if args.horizon < 2:
        raise ValueError("early-exit benchmark requires horizon >= 2")
    if (
        args.warmup <= 0
        or args.pairs <= 0
        or args.step_timing_rounds <= 0
        or args.eval_samples < 2
        or args.threshold_grid < 2
    ):
        raise ValueError("benchmark counts must be positive")
    if not 0.0 < args.calibration_fraction < 1.0:
        raise ValueError("calibration-fraction must be in (0, 1)")
    if args.max_top1_drop_pp < 0.0:
        raise ValueError("max-top1-drop-pp cannot be negative")
    if not 0.0 <= args.min_final_agreement <= 1.0:
        raise ValueError("min-final-agreement must be in [0, 1]")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S4.1 benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.eval_samples, args.seed, device
    )
    images = samples[0]["images"]

    fixed_model = make_s4(qann, images, args, "s4_fixed_t8")
    step_model = make_s4(qann, images, args, "s4_1_stepwise_t8")
    fixed = FixedHorizonCUDAGraph.capture(
        fixed_model, images, args.horizon, warmup_requests=5
    )
    stepwise = StepwiseEarlyExitCUDAGraph.capture(
        step_model, images, args.horizon, warmup_requests=5
    )

    fixed.stage_input_(images, horizon=args.horizon)
    fixed.replay(horizon=args.horizon)
    stepwise.stage_input_(images)
    for timestep in range(1, args.horizon + 1):
        stepwise.replay_step(timestep)
    torch.cuda.synchronize(device)
    exact_by_timestep = [
        bool(
            torch.equal(
                fixed.logit_series[timestep],
                stepwise.logit_series[timestep],
            )
        )
        for timestep in range(args.horizon)
    ]
    maximum_absolute_error = float(
        (fixed.logit_series - stepwise.logit_series).abs().max().item()
    )
    if not all(exact_by_timestep):
        raise RuntimeError(
            "S4.1 stepwise logits do not match the fixed S4 graph: "
            f"max_abs={maximum_absolute_error}"
        )

    overhead = benchmark_full_overhead(
        fixed, stepwise, images, args
    )
    per_step_timing = benchmark_step_times(
        stepwise, images, args.step_timing_rounds
    )
    records, accuracy_curve = collect_full_records(stepwise, samples)

    positions = list(range(len(records)))
    random.Random(args.seed ^ 0x541).shuffle(positions)
    calibration_count = round(
        len(positions) * args.calibration_fraction
    )
    calibration_positions = set(positions[:calibration_count])
    calibration_records = [
        record
        for position, record in enumerate(records)
        if position in calibration_positions
    ]
    validation_records = [
        record
        for position, record in enumerate(records)
        if position not in calibration_positions
    ]
    validation_samples = [
        sample
        for position, sample in enumerate(samples)
        if position not in calibration_positions
    ]

    calibration = calibrate_threshold(
        calibration_records,
        max_top1_drop_pp=args.max_top1_drop_pp,
        min_final_agreement=args.min_final_agreement,
        grid_size=args.threshold_grid,
    )
    threshold = float(calibration["selected"]["threshold"])
    validation_simulation = simulate_policy(
        validation_records, threshold
    )
    full_cohort_simulation = simulate_policy(records, threshold)
    dynamic = benchmark_dynamic_policy(
        fixed, stepwise, validation_samples, threshold
    )
    if (
        dynamic["exit_histogram"]
        != validation_simulation["exit_histogram"]
        or dynamic["correct"] != validation_simulation["correct"]
    ):
        raise RuntimeError(
            "actual dynamic replay disagrees with offline policy simulation"
        )

    fixed_invariants = fixed.validate_replay_invariants()
    stepwise_invariants = stepwise.validate_replay_invariants()
    artifact = {
        "schema_version": 1,
        "experiment": "snn_s4_1_every_timestep_early_exit",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "data": str(args.data.resolve()),
        "seed": args.seed,
        "source_indices": source_indices,
        "variants": {
            "S4": "one fixed unrolled T8 CUDA Graph",
            "S4.1": (
                "T1 reset/ingress graph plus seven stateful continuation "
                "graphs; top1-top2 margin copied to host after every step"
            ),
        },
        "semantic_equivalence": {
            "all_timestep_logits_bitwise_exact": all(exact_by_timestep),
            "bitwise_exact_by_timestep": exact_by_timestep,
            "maximum_absolute_error": maximum_absolute_error,
        },
        "forced_full_horizon_overhead": overhead,
        "S4_1_per_step_wall_timing": per_step_timing,
        "full_horizon_accuracy_curve": accuracy_curve,
        "calibration_split": {
            "samples": len(calibration_records),
            "fraction": args.calibration_fraction,
        },
        "validation_split": {"samples": len(validation_records)},
        "calibration": calibration,
        "validation_offline_simulation": validation_simulation,
        "full_cohort_offline_simulation": full_cohort_simulation,
        "validation_actual_dynamic_replay": dynamic,
        "contracts": {
            "S4": fixed.contract.to_dict(),
            "S4.1": stepwise.contract.to_dict(),
        },
        "invariants": {
            "S4": fixed_invariants,
            "S4.1": stepwise_invariants,
        },
        "full_records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"WROTE {args.output}")
    print(
        "S4={:.6f} ms S4.1-full={:.6f} ms regression={:.2f}%".format(
            overhead["timing"]["S4"]["median_ms"],
            overhead["timing"]["S4.1_full_check"]["median_ms"],
            overhead["S4_1_vs_S4"]["median_regression_percent"],
        )
    )
    print(
        "threshold={:.6f} validation_top1={:.2f}% avg_exit={:.3f} "
        "median={:.6f} ms".format(
            threshold,
            dynamic["top1"],
            dynamic["average_exit_timestep"],
            dynamic["wall_timing"]["S4.1_dynamic"]["median_ms"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
