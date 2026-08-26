#!/usr/bin/env python3
"""Benchmark S4.2 before and after reusing the realized fused-FC1 bias."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import types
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
from cuda_graph_inference import DeviceTailEarlyExitCUDAGraph  # noqa: E402


DEFAULT_POLICY = (
    REPO_DIR / "results/snn_s4_s4_1_early_exit_gpu0_20260806.json"
)
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/snn_s4_2_bias_reuse_ab_gpu0_20260806.json"
)
LEGACY = "S4.2_legacy_bias_recompute"
REUSE = "S4.2_bias_reuse"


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
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=list(range(1, 9))
    )
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--fixed-warmup", type=int, default=20)
    parser.add_argument("--fixed-rounds", type=int, default=100)
    parser.add_argument("--dynamic-warmup", type=int, default=20)
    parser.add_argument("--dynamic-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _legacy_s4_mlp_forward(
    self: evaluation.SNNMlp,
    x_delta: torch.Tensor,
    timestep: int,
) -> torch.Tensor:
    """Reproduce the pre-fix S4 bias division for a controlled A/B baseline."""

    fused = self.runtime is not None and bool(
        getattr(
            self.runtime,
            "native_w4_fc1_stbif_should_fuse",
            lambda _linear, _producer: False,
        )(self.fc1.name, self.activation_quant.name)
    )
    if fused:
        bias = None
        if timestep < self.fc1.realization_steps:
            if self.fc1.linear.bias is not None:
                bias = self.fc1.linear.bias / self.fc1.realization_steps
        hidden_delta = self.runtime.native_w4_fc1_stbif_step(
            self.fc1.name,
            self.fc1.linear,
            x_delta,
            bias,
            timestep=timestep,
            output_name=self.activation_quant.name,
            threshold=self.activation_quant.threshold_value,
            qmin=self.activation_quant.qmin,
            qmax=self.activation_quant.qmax,
        )
        return self.fc2(hidden_delta, timestep)
    hidden_delta = self.fc1(x_delta, timestep)
    hidden_delta = self.activation_quant(hidden_delta)
    return self.fc2(hidden_delta, timestep)


def install_legacy_bias_recompute_(snn: torch.nn.Module) -> int:
    count = 0
    for module in snn.modules():
        if isinstance(module, evaluation.SNNMlp):
            module.forward = types.MethodType(
                _legacy_s4_mlp_forward,
                module,
            )
            count += 1
    if count != len(snn.blocks):
        raise RuntimeError(
            f"patched {count} legacy MLPs, expected {len(snn.blocks)}"
        )
    return count


def policy_split(
    count: int,
    seed: int,
    calibration_fraction: float,
) -> list[int]:
    positions = list(range(count))
    random.Random(seed ^ 0x541).shuffle(positions)
    calibration_count = round(count * calibration_fraction)
    calibration = set(positions[:calibration_count])
    return [
        position for position in range(count) if position not in calibration
    ]


def time_tail(
    runner: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    thresholds: float,
    max_timestep: int,
) -> tuple[
    float,
    tuple[torch.Tensor, torch.Tensor, int, list[list[float]]],
]:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    result = runner.replay_until(
        thresholds=thresholds,
        max_timestep=max_timestep,
    )
    return (time.perf_counter_ns() - started) / 1e6, result


def fixed_horizon_ab(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    images: torch.Tensor,
    horizons: list[int],
    warmup: int,
    rounds: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    variants = (LEGACY, REUSE)
    for horizon in horizons:
        semantic_logits: dict[str, torch.Tensor] = {}
        for variant in variants:
            _elapsed, result = time_tail(
                runners[variant],
                images,
                float("inf"),
                horizon,
            )
            if result[2] != horizon:
                raise RuntimeError(
                    f"{variant} exited at T{result[2]}, expected T{horizon}"
                )
            semantic_logits[variant] = result[0].detach().clone()
        exact = torch.equal(semantic_logits[LEGACY], semantic_logits[REUSE])
        maximum_error = float(
            (semantic_logits[LEGACY] - semantic_logits[REUSE])
            .abs()
            .max()
            .item()
        )
        if not exact:
            raise RuntimeError(
                f"T{horizon} bias reuse changed logits by {maximum_error}"
            )

        for index in range(warmup):
            order = variants[index % 2 :] + variants[: index % 2]
            for variant in order:
                time_tail(
                    runners[variant],
                    images,
                    float("inf"),
                    horizon,
                )

        timings = {variant: [] for variant in variants}
        raw: list[dict[str, Any]] = []
        for index in range(rounds):
            order = variants[index % 2 :] + variants[: index % 2]
            for order_position, variant in enumerate(order):
                elapsed_ms, result = time_tail(
                    runners[variant],
                    images,
                    float("inf"),
                    horizon,
                )
                if result[2] != horizon:
                    raise RuntimeError(
                        f"{variant} exited at T{result[2]}, expected T{horizon}"
                    )
                timings[variant].append(elapsed_ms)
                raw.append(
                    {
                        "round": index,
                        "order_position": order_position,
                        "variant": variant,
                        "wall_ms": elapsed_ms,
                    }
                )
        summaries = {
            variant: early_exit.summarize(values)
            for variant, values in timings.items()
        }
        paired_deltas = [
            timings[LEGACY][index] - timings[REUSE][index]
            for index in range(rounds)
        ]
        legacy_median = float(summaries[LEGACY]["median_ms"])
        reuse_median = float(summaries[REUSE]["median_ms"])
        output.append(
            {
                "horizon": horizon,
                "semantic_equivalence": {
                    "logits_bitwise_exact": exact,
                    "maximum_absolute_error": maximum_error,
                },
                "timing": summaries,
                "reuse_vs_legacy": {
                    "median_saved_us": 1000.0
                    * (legacy_median - reuse_median),
                    "median_speedup": legacy_median / reuse_median,
                    "median_reduction_percent": 100.0
                    * (1.0 - reuse_median / legacy_median),
                    "paired_delta_ms": early_exit.summarize(paired_deltas),
                },
                "raw_interleaved": raw,
            }
        )
        print(
            "T{} legacy={:.6f} ms reuse={:.6f} ms saved={:.3f} us".format(
                horizon,
                legacy_median,
                reuse_median,
                1000.0 * (legacy_median - reuse_median),
            ),
            flush=True,
        )
    return output


def dynamic_ab(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    samples: list[dict[str, Any]],
    threshold: float,
    horizon: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    variants = (LEGACY, REUSE)
    for index in range(warmup):
        sample = samples[index % len(samples)]
        order = variants[index % 2 :] + variants[: index % 2]
        for variant in order:
            time_tail(
                runners[variant],
                sample["images"],
                threshold,
                horizon,
            )

    timings = {variant: [] for variant in variants}
    histograms = {
        variant: {step: 0 for step in range(1, horizon + 1)}
        for variant in variants
    }
    correct = {variant: 0 for variant in variants}
    agreements = {"exit_timestep": 0, "prediction": 0, "margins": 0}
    records: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        raw_wall = {variant: [] for variant in variants}
        observed: dict[str, dict[str, Any]] = {}
        for repeat in range(repeats):
            order_index = (sample_index + repeat) % 2
            order = variants[order_index:] + variants[:order_index]
            for variant in order:
                elapsed_ms, result = time_tail(
                    runners[variant],
                    sample["images"],
                    threshold,
                    horizon,
                )
                prediction = int(result[1][0].item())
                exit_timestep = int(result[2])
                current = {
                    "prediction": prediction,
                    "exit_timestep": exit_timestep,
                    "margins": result[3],
                }
                previous = observed.get(variant)
                if previous is not None and current != previous:
                    raise RuntimeError(
                        f"{variant} changed semantics across repeats"
                    )
                observed[variant] = current
                raw_wall[variant].append(elapsed_ms)

        for variant in variants:
            elapsed_ms = statistics.median(raw_wall[variant])
            observed[variant]["wall_ms"] = elapsed_ms
            observed[variant]["raw_wall_ms"] = raw_wall[variant]
            timings[variant].append(elapsed_ms)
            histograms[variant][observed[variant]["exit_timestep"]] += 1
            correct[variant] += int(
                observed[variant]["prediction"] == int(sample["target"])
            )

        agreements["exit_timestep"] += int(
            observed[LEGACY]["exit_timestep"]
            == observed[REUSE]["exit_timestep"]
        )
        agreements["prediction"] += int(
            observed[LEGACY]["prediction"] == observed[REUSE]["prediction"]
        )
        agreements["margins"] += int(
            observed[LEGACY]["margins"] == observed[REUSE]["margins"]
        )
        records.append(
            {
                "source_index": int(sample["source_index"]),
                "target": int(sample["target"]),
                **observed,
            }
        )
        if (sample_index + 1) % 100 == 0:
            print(
                f"benchmarked bias reuse {sample_index + 1}/{len(samples)}",
                flush=True,
            )

    count = len(samples)
    summaries = {
        variant: early_exit.summarize(values)
        for variant, values in timings.items()
    }
    legacy_mean = float(summaries[LEGACY]["mean_ms"])
    reuse_mean = float(summaries[REUSE]["mean_ms"])
    paired_deltas = [
        timings[LEGACY][index] - timings[REUSE][index]
        for index in range(count)
    ]
    return {
        "samples": count,
        "repeats_per_sample": repeats,
        "threshold": threshold,
        "semantic_equivalence": {
            name: value / count for name, value in agreements.items()
        },
        "accuracy": {
            variant: {
                "correct": correct[variant],
                "top1": 100.0 * correct[variant] / count,
            }
            for variant in variants
        },
        "exit_histograms": {
            variant: {str(step): exits for step, exits in histogram.items()}
            for variant, histogram in histograms.items()
        },
        "average_exit_timestep": {
            variant: sum(
                step * exits for step, exits in histograms[variant].items()
            )
            / count
            for variant in variants
        },
        "wall_timing": summaries,
        "reuse_vs_legacy": {
            "mean_saved_us": 1000.0 * (legacy_mean - reuse_mean),
            "mean_speedup": legacy_mean / reuse_mean,
            "mean_reduction_percent": 100.0
            * (1.0 - reuse_mean / legacy_mean),
            "paired_delta_ms": early_exit.summarize(paired_deltas),
        },
        "records": records,
    }


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    for path in (args.policy_artifact, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if (
        not args.horizons
        or min(args.horizons) <= 0
        or max(args.horizons) > args.model_timesteps
    ):
        raise ValueError("horizons must be within model-timesteps")
    if min(
        args.fixed_warmup,
        args.fixed_rounds,
        args.dynamic_warmup,
        args.dynamic_repeats,
    ) <= 0:
        raise ValueError("warmup and round counts must be positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S4.2 bias-reuse benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    policy = json.loads(args.policy_artifact.read_text())
    threshold = float(policy["calibration"]["selected"]["threshold"])
    calibration_fraction = float(
        policy["calibration_split"]["fraction"]
    )
    expected_source_indices = policy["source_indices"]
    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data,
        len(expected_source_indices),
        args.seed,
        device,
    )
    if source_indices != expected_source_indices:
        raise RuntimeError(
            "sample order differs from the S4.1 calibration artifact"
        )
    validation_positions = policy_split(
        len(samples),
        args.seed,
        calibration_fraction,
    )
    validation_samples = [samples[index] for index in validation_positions]
    images = validation_samples[0]["images"]

    models = {
        LEGACY: early_exit.make_s4(qann, images, args, "s4_2_legacy_bias"),
        REUSE: early_exit.make_s4(qann, images, args, "s4_2_bias_reuse"),
    }
    legacy_mlp_count = install_legacy_bias_recompute_(models[LEGACY])
    horizon = max(args.horizons)
    runners = {
        variant: DeviceTailEarlyExitCUDAGraph.capture(
            model,
            images,
            horizon,
            warmup_requests=5,
        )
        for variant, model in models.items()
    }

    fixed = fixed_horizon_ab(
        runners,
        images,
        args.horizons,
        args.fixed_warmup,
        args.fixed_rounds,
    )
    dynamic = dynamic_ab(
        runners,
        validation_samples,
        threshold,
        horizon,
        args.dynamic_warmup,
        args.dynamic_repeats,
    )
    artifact = {
        "schema_version": 1,
        "experiment": "snn_s4_2_realized_bias_reuse_ab",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "policy_artifact": str(args.policy_artifact.resolve()),
        "implementation": {
            "optimized": "S4 reuses DeltaLinear._realized_bias",
            "legacy_baseline": (
                "benchmark-only instance patch recomputes "
                "linear.bias / realization_steps"
            ),
            "legacy_mlp_count": legacy_mlp_count,
        },
        "timing_contract": {
            "same_process": True,
            "same_gpu": True,
            "alternating_order": True,
            "external_ingress_population_excluded": True,
            "captured_ingress_d2d_included": True,
            "timer": "perf_counter_ns around device-tail replay and final sync",
        },
        "fixed_horizons": fixed,
        "dynamic_early_exit": dynamic,
        "contracts": {
            variant: runner.contract.to_dict()
            for variant, runner in runners.items()
        },
        "invariants": {
            variant: runner.validate_replay_invariants()
            for variant, runner in runners.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    result = dynamic["reuse_vs_legacy"]
    print(
        "dynamic legacy={:.6f} ms reuse={:.6f} ms saved={:.3f} us".format(
            dynamic["wall_timing"][LEGACY]["mean_ms"],
            dynamic["wall_timing"][REUSE]["mean_ms"],
            result["mean_saved_us"],
        ),
        flush=True,
    )
    print(f"WROTE {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
