#!/usr/bin/env python3
"""Compare fixed S4 and checked S4.1 at every fixed T1--T8 horizon."""

from __future__ import annotations

import argparse
import gc
import json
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
    FixedHorizonCUDAGraph,
    StepwiseEarlyExitCUDAGraph,
)


DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/snn_s4_s4_1_fixed_horizons_gpu0_20260806.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=early_exit.DEFAULT_CHECKPOINT,
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=list(range(1, 9))
    )
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def time_s4_1_checked(
    runner: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
    horizon: int,
) -> float:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    _logits, _prediction, exit_timestep, _margins = runner.replay_until(
        thresholds=float("inf"),
        max_timestep=horizon,
    )
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    if exit_timestep != horizon:
        raise RuntimeError(
            f"S4.1 stopped at T{exit_timestep}, expected fixed T{horizon}"
        )
    return elapsed_ms


def benchmark_horizon(
    fixed: FixedHorizonCUDAGraph,
    stepwise: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
    horizon: int,
    warmup: int,
    pairs: int,
) -> dict[str, Any]:
    fixed.stage_input_(images, horizon=horizon)
    fixed.replay(horizon=horizon)
    stepwise.stage_input_(images)
    for timestep in range(1, horizon + 1):
        stepwise.replay_step(timestep)
    torch.cuda.synchronize(images.device)
    fixed_logits = fixed.logits.detach().clone()
    stepwise_logits = stepwise.logit_series[horizon - 1].detach().clone()
    bitwise_exact = bool(torch.equal(fixed_logits, stepwise_logits))
    maximum_absolute_error = float(
        (fixed_logits - stepwise_logits).abs().max().item()
    )
    if not bitwise_exact:
        raise RuntimeError(
            f"S4.1 T{horizon} does not match fixed S4: "
            f"max_abs={maximum_absolute_error}"
        )

    for index in range(warmup):
        if index % 2 == 0:
            early_exit.time_fixed(fixed, images, horizon)
            time_s4_1_checked(stepwise, images, horizon)
        else:
            time_s4_1_checked(stepwise, images, horizon)
            early_exit.time_fixed(fixed, images, horizon)

    timings = {"S4_fixed": [], "S4.1_checked": []}
    raw: list[dict[str, Any]] = []
    for pair in range(pairs):
        order = (
            ("S4_fixed", "S4.1_checked")
            if pair % 2 == 0
            else ("S4.1_checked", "S4_fixed")
        )
        for order_position, variant in enumerate(order):
            elapsed_ms = (
                early_exit.time_fixed(fixed, images, horizon)
                if variant == "S4_fixed"
                else time_s4_1_checked(stepwise, images, horizon)
            )
            timings[variant].append(elapsed_ms)
            raw.append(
                {
                    "pair": pair,
                    "order_position": order_position,
                    "variant": variant,
                    "wall_ms": elapsed_ms,
                }
            )

    fixed_summary = early_exit.summarize(timings["S4_fixed"])
    checked_summary = early_exit.summarize(timings["S4.1_checked"])
    fixed_median = float(fixed_summary["median_ms"])
    checked_median = float(checked_summary["median_ms"])
    return {
        "horizon": horizon,
        "semantic_equivalence": {
            "bitwise_exact": bitwise_exact,
            "maximum_absolute_error": maximum_absolute_error,
        },
        "timing": {
            "S4_fixed": fixed_summary,
            "S4.1_checked": checked_summary,
        },
        "S4_1_vs_S4": {
            "median_extra_us": 1000.0
            * (checked_median - fixed_median),
            "median_regression_percent": 100.0
            * (checked_median / fixed_median - 1.0),
            "S4_over_S4_1": fixed_median / checked_median,
            "average_extra_us_per_executed_check": 1000.0
            * (checked_median - fixed_median)
            / horizon,
        },
        "raw_interleaved": raw,
    }


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if (
        not args.horizons
        or min(args.horizons) <= 0
        or max(args.horizons) > args.model_timesteps
    ):
        raise ValueError("horizons must be within model-timesteps")
    if args.warmup <= 0 or args.pairs <= 0:
        raise ValueError("warmup and pairs must be positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("fixed-horizon S4.1 benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data, 1, args.seed, device
    )
    images = samples[0]["images"]

    step_model = early_exit.make_s4(
        qann, images, args, "s4_1_fixed_horizons"
    )
    stepwise = StepwiseEarlyExitCUDAGraph.capture(
        step_model,
        images,
        max(args.horizons),
        warmup_requests=5,
    )

    results: list[dict[str, Any]] = []
    previous_extra_us = 0.0
    for horizon in args.horizons:
        fixed_model = early_exit.make_s4(
            qann, images, args, f"s4_fixed_t{horizon}"
        )
        fixed = FixedHorizonCUDAGraph.capture(
            fixed_model,
            images,
            horizon,
            warmup_requests=5,
        )
        result = benchmark_horizon(
            fixed,
            stepwise,
            images,
            horizon,
            args.warmup,
            args.pairs,
        )
        current_extra_us = float(
            result["S4_1_vs_S4"]["median_extra_us"]
        )
        result["S4_1_vs_S4"][
            "incremental_extra_us_vs_previous_horizon"
        ] = current_extra_us - previous_extra_us
        previous_extra_us = current_extra_us
        results.append(result)
        print(
            "T{}: S4={:.6f} ms S4.1={:.6f} ms extra={:.3f} us "
            "regression={:.2f}%".format(
                horizon,
                result["timing"]["S4_fixed"]["median_ms"],
                result["timing"]["S4.1_checked"]["median_ms"],
                result["S4_1_vs_S4"]["median_extra_us"],
                result["S4_1_vs_S4"]["median_regression_percent"],
            ),
            flush=True,
        )
        del fixed
        del fixed_model
        gc.collect()

    artifact = {
        "schema_version": 1,
        "experiment": "snn_s4_1_checked_fixed_horizon_t1_t8",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "sample_source_index": source_indices[0],
        "timing_contract": {
            "timer": "perf_counter_ns plus CUDA synchronize",
            "same_process": True,
            "same_gpu": True,
            "alternating_order_each_pair": True,
            "pairs_per_horizon": args.pairs,
            "resident_input": True,
            "external_ingress_population_excluded": True,
            "captured_ingress_d2d_included": True,
            "S4_fixed": (
                "one graph unrolled exactly to the compared horizon"
            ),
            "S4.1_checked": (
                "stateful step graphs from T1 through the compared horizon; "
                "top2 margin D2H and host sync at every executed timestep"
            ),
        },
        "semantic_contract": (
            "S4 and S4.1 execute identical S4 kernels and cumulative logits; "
            "S4.1 adds only graph boundaries and confidence checks"
        ),
        "stepwise_contract": stepwise.contract.to_dict(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
