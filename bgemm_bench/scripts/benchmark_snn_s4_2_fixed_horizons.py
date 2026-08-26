#!/usr/bin/env python3
"""Compare fixed S4, host-checked S4.1, and device-tail S4.2 at T1--T8."""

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
    DeviceTailEarlyExitCUDAGraph,
    FixedHorizonCUDAGraph,
    StepwiseEarlyExitCUDAGraph,
)


DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/snn_s4_s4_1_s4_2_fixed_horizons_gpu0_20260806.json"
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
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def time_s4_1(
    runner: StepwiseEarlyExitCUDAGraph,
    images: torch.Tensor,
    horizon: int,
) -> float:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    result = runner.replay_until(
        thresholds=float("inf"), max_timestep=horizon
    )
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    if result[2] != horizon:
        raise RuntimeError(f"S4.1 exited at T{result[2]}, expected T{horizon}")
    return elapsed_ms


def time_s4_2(
    runner: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    horizon: int,
) -> float:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    result = runner.replay_until(
        thresholds=float("inf"), max_timestep=horizon
    )
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    if result[2] != horizon:
        raise RuntimeError(f"S4.2 exited at T{result[2]}, expected T{horizon}")
    return elapsed_ms


def benchmark_horizon(
    fixed: FixedHorizonCUDAGraph,
    stepwise: StepwiseEarlyExitCUDAGraph,
    tail: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    horizon: int,
    warmup: int,
    rounds: int,
) -> dict[str, Any]:
    fixed.stage_input_(images, horizon=horizon)
    fixed.replay(horizon=horizon)
    stepwise.stage_input_(images)
    stepwise_result = stepwise.replay_until(
        thresholds=float("inf"), max_timestep=horizon
    )
    tail.stage_input_(images)
    tail_result = tail.replay_until(
        thresholds=float("inf"), max_timestep=horizon
    )
    torch.cuda.synchronize(images.device)
    fixed_logits = fixed.logits.detach().clone()
    stepwise_logits = stepwise_result[0].detach().clone()
    tail_logits = tail_result[0].detach().clone()
    semantic = {
        "S4_1_bitwise_exact": bool(torch.equal(fixed_logits, stepwise_logits)),
        "S4_2_bitwise_exact": bool(torch.equal(fixed_logits, tail_logits)),
        "S4_1_maximum_absolute_error": float(
            (fixed_logits - stepwise_logits).abs().max().item()
        ),
        "S4_2_maximum_absolute_error": float(
            (fixed_logits - tail_logits).abs().max().item()
        ),
    }
    if not semantic["S4_1_bitwise_exact"] or not semantic[
        "S4_2_bitwise_exact"
    ]:
        raise RuntimeError(
            f"T{horizon} semantic mismatch: {semantic}"
        )

    def run(variant: str) -> float:
        if variant == "S4_fixed":
            return early_exit.time_fixed(fixed, images, horizon)
        if variant == "S4.1_host":
            return time_s4_1(stepwise, images, horizon)
        return time_s4_2(tail, images, horizon)

    variants = ("S4_fixed", "S4.1_host", "S4.2_device_tail")
    for round_index in range(warmup):
        order = variants[round_index % 3 :] + variants[: round_index % 3]
        for variant in order:
            run(variant)

    timings = {variant: [] for variant in variants}
    raw: list[dict[str, Any]] = []
    for round_index in range(rounds):
        order = variants[round_index % 3 :] + variants[: round_index % 3]
        for order_position, variant in enumerate(order):
            elapsed_ms = run(variant)
            timings[variant].append(elapsed_ms)
            raw.append(
                {
                    "round": round_index,
                    "order_position": order_position,
                    "variant": variant,
                    "wall_ms": elapsed_ms,
                }
            )

    summaries = {
        variant: early_exit.summarize(values)
        for variant, values in timings.items()
    }
    fixed_median = float(summaries["S4_fixed"]["median_ms"])
    host_median = float(summaries["S4.1_host"]["median_ms"])
    tail_median = float(summaries["S4.2_device_tail"]["median_ms"])
    return {
        "horizon": horizon,
        "semantic_equivalence": semantic,
        "timing": summaries,
        "S4_1_vs_S4": {
            "median_extra_us": 1000.0 * (host_median - fixed_median),
            "median_regression_percent": 100.0
            * (host_median / fixed_median - 1.0),
        },
        "S4_2_vs_S4": {
            "median_extra_us": 1000.0 * (tail_median - fixed_median),
            "median_regression_percent": 100.0
            * (tail_median / fixed_median - 1.0),
        },
        "S4_2_vs_S4_1": {
            "median_saved_us": 1000.0 * (host_median - tail_median),
            "median_speedup": host_median / tail_median,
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
    if args.warmup <= 0 or args.rounds <= 0:
        raise ValueError("warmup and rounds must be positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S4.2 fixed-horizon benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data, 1, args.seed, device
    )
    images = samples[0]["images"]
    max_horizon = max(args.horizons)
    step_model = early_exit.make_s4(qann, images, args, "s4_1_fixed")
    tail_model = early_exit.make_s4(qann, images, args, "s4_2_fixed")
    stepwise = StepwiseEarlyExitCUDAGraph.capture(
        step_model, images, max_horizon, warmup_requests=5
    )
    tail = DeviceTailEarlyExitCUDAGraph.capture(
        tail_model, images, max_horizon, warmup_requests=5
    )

    results: list[dict[str, Any]] = []
    for horizon in args.horizons:
        fixed_model = early_exit.make_s4(
            qann, images, args, f"s4_fixed_t{horizon}"
        )
        fixed = FixedHorizonCUDAGraph.capture(
            fixed_model, images, horizon, warmup_requests=5
        )
        result = benchmark_horizon(
            fixed,
            stepwise,
            tail,
            images,
            horizon,
            args.warmup,
            args.rounds,
        )
        results.append(result)
        print(
            "T{}: S4={:.6f} ms S4.1={:.6f} ms S4.2={:.6f} ms "
            "S4.2-vs-S4={:+.3f} us".format(
                horizon,
                result["timing"]["S4_fixed"]["median_ms"],
                result["timing"]["S4.1_host"]["median_ms"],
                result["timing"]["S4.2_device_tail"]["median_ms"],
                result["S4_2_vs_S4"]["median_extra_us"],
            ),
            flush=True,
        )
        del fixed
        del fixed_model
        gc.collect()

    artifact = {
        "schema_version": 1,
        "experiment": "snn_s4_2_device_tail_fixed_horizon_t1_t8",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "sample_source_index": source_indices[0],
        "timing_contract": {
            "timer": "perf_counter_ns around replay plus required sync",
            "same_process": True,
            "same_gpu": True,
            "cyclic_three_way_order": True,
            "rounds_per_horizon": args.rounds,
            "resident_input": True,
            "external_ingress_population_excluded": True,
            "captured_ingress_d2d_included": True,
            "S4_fixed": "one graph unrolled to the compared horizon",
            "S4.1_host": "one host replay and decision sync per timestep",
            "S4.2_device_tail": (
                "one host T1 launch; later timestep graphs are tail-launched "
                "from the fused GPU confidence kernel"
            ),
        },
        "semantic_contract": (
            "all variants execute identical S4 model kernels and cumulative "
            "logits; S4.1 and S4.2 add confidence reductions only"
        ),
        "contracts": {
            "S4.1": stepwise.contract.to_dict(),
            "S4.2": tail.contract.to_dict(),
        },
        "invariants": {
            "S4.1": stepwise.validate_replay_invariants(),
            "S4.2": tail.validate_replay_invariants(),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
