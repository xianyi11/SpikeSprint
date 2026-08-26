#!/usr/bin/env python3
"""Benchmark the all-FP16 S4.3 SNN against the production S4.2 path."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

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


S4_2 = "S4.2"
S4_3 = "S4.3"
DEFAULT_OUTPUT = REPO_DIR / "results/snn_s4_2_s4_3_gpu0_20260806.json"
DEFAULT_POLICY = (
    REPO_DIR / "results/snn_s4_s4_1_early_exit_gpu0_20260806.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=early_exit.DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--policy-artifact", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--early-exit-repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "samples": len(values),
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p10_ms": percentile(0.1),
        "p90_ms": percentile(0.9),
        "minimum_ms": ordered[0],
        "maximum_ms": ordered[-1],
        "stdev_ms": statistics.pstdev(values),
    }


def make_variant(
    checkpoint: Path,
    device: torch.device,
    variant: str,
    *,
    native_w4_fc1_stbif: bool = True,
    native_w4_qkv_stbif: bool = False,
    native_w4_s753_endpoints: bool = False,
) -> tuple[Any, torch.nn.Module]:
    os.environ["BGEMM_SNN_STATE_VARIANT"] = "S1"
    os.environ["BGEMM_SNN_OPT_VARIANT"] = variant
    os.environ["BGEMM_SNN_FUSED_W4_QKV_STBIF"] = "0"
    os.environ["BGEMM_S7_5_2_FUSED_QKV_STBIF"] = (
        "1" if variant == "S7.5" and native_w4_qkv_stbif else "0"
    )
    os.environ["BGEMM_S7_5_1_UNFUSED_FC1"] = (
        "1" if variant == "S7.5" and not native_w4_fc1_stbif else "0"
    )
    os.environ["BGEMM_S7_5_3_FUSED_ENDPOINTS"] = (
        "1" if variant == "S7.5" and native_w4_s753_endpoints else "0"
    )
    qann = evaluation.load_quantized_checkpoint(checkpoint).to(device).eval()
    runtime_args = SimpleNamespace(
        bitpack_backend="native_w4a2",
        model_timesteps=8,
        realization_steps=2,
        native_dyht_stbif=True,
        native_aa_output_pack=True,
        native_w4_fc1_stbif=native_w4_fc1_stbif,
        native_w4_proj_residual_dyht_stbif=native_w4_s753_endpoints,
        native_fc2_exact_sparse_t4=False,
    )
    runtime, snn = graph_benchmark.make_snn(
        qann,
        "snn_sparse_bitpack",
        runtime_args,
        device,
        role=variant.lower().replace(".", "_"),
    )
    return runtime, snn


def variant_input(images: torch.Tensor, variant: str) -> torch.Tensor:
    return images if variant == S4_2 else images.to(dtype=torch.float16)


def time_request(
    runner: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    horizon: int,
) -> tuple[float, torch.Tensor]:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    logits, _prediction, exit_timestep, _margins = runner.replay_until(
        thresholds=float("inf"),
        max_timestep=horizon,
    )
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    if exit_timestep != horizon:
        raise RuntimeError(f"forced horizon T{horizon} exited at T{exit_timestep}")
    return elapsed_ms, logits.detach().clone()


def fixed_horizon_benchmark(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    images: dict[str, torch.Tensor],
    warmup: int,
    rounds: int,
) -> list[dict[str, Any]]:
    output = []
    variants = (S4_2, S4_3)
    for horizon in range(1, 9):
        reference_logits = {}
        for variant in variants:
            _elapsed, logits = time_request(
                runners[variant], images[variant], horizon
            )
            reference_logits[variant] = logits
            for _ in range(warmup):
                time_request(runners[variant], images[variant], horizon)

        timings = {variant: [] for variant in variants}
        paired = []
        for round_index in range(rounds):
            order = variants if round_index % 2 == 0 else variants[::-1]
            observed = {}
            for variant in order:
                elapsed, _logits = time_request(
                    runners[variant], images[variant], horizon
                )
                timings[variant].append(elapsed)
                observed[variant] = elapsed
            paired.append(observed[S4_2] - observed[S4_3])

        baseline = summarize(timings[S4_2])
        optimized = summarize(timings[S4_3])
        baseline_median = float(baseline["median_ms"])
        optimized_median = float(optimized["median_ms"])
        difference = (
            reference_logits[S4_3].float() - reference_logits[S4_2].float()
        ).abs()
        output.append(
            {
                "horizon": horizon,
                "timing": {S4_2: baseline, S4_3: optimized},
                "S4.3_vs_S4.2": {
                    "median_saved_us": (
                        baseline_median - optimized_median
                    )
                    * 1000.0,
                    "median_speedup": baseline_median / optimized_median,
                    "median_reduction_percent": (
                        baseline_median - optimized_median
                    )
                    / baseline_median
                    * 100.0,
                    "paired_delta_ms": summarize(paired),
                },
                "numerical_difference": {
                    "maximum_absolute_error": float(difference.max().item()),
                    "mean_absolute_error": float(difference.mean().item()),
                    "prediction_agrees": bool(
                        reference_logits[S4_2].argmax(dim=1).item()
                        == reference_logits[S4_3].argmax(dim=1).item()
                    ),
                },
            }
        )
    return output


def accuracy_benchmark(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    correct = {variant: [0] * 8 for variant in (S4_2, S4_3)}
    agreement = [0] * 8
    maximum_error = [0.0] * 8
    mean_error_sum = [0.0] * 8
    for sample_index, sample in enumerate(samples):
        logits_by_variant = {}
        for variant in (S4_2, S4_3):
            images = variant_input(sample["images"], variant)
            _elapsed, _logits = time_request(runners[variant], images, 8)
            logits_by_variant[variant] = [
                runners[variant].logit_series[timestep].detach().clone()
                for timestep in range(8)
            ]
            for timestep, logits in enumerate(logits_by_variant[variant]):
                correct[variant][timestep] += int(
                    logits.argmax(dim=1).item() == sample["target"]
                )
        for timestep in range(8):
            baseline = logits_by_variant[S4_2][timestep].float()
            optimized = logits_by_variant[S4_3][timestep].float()
            delta = (optimized - baseline).abs()
            agreement[timestep] += int(
                baseline.argmax(dim=1).item()
                == optimized.argmax(dim=1).item()
            )
            maximum_error[timestep] = max(
                maximum_error[timestep], float(delta.max().item())
            )
            mean_error_sum[timestep] += float(delta.mean().item())
        if (sample_index + 1) % 100 == 0:
            print(
                f"accuracy {sample_index + 1}/{len(samples)}",
                flush=True,
            )

    count = len(samples)
    return {
        "samples": count,
        "curves": {
            variant: [
                {
                    "timestep": timestep + 1,
                    "correct": correct[variant][timestep],
                    "top1": 100.0 * correct[variant][timestep] / count,
                }
                for timestep in range(8)
            ]
            for variant in (S4_2, S4_3)
        },
        "S4.3_vs_S4.2": [
            {
                "timestep": timestep + 1,
                "top1_change_pp": (
                    100.0
                    * (
                        correct[S4_3][timestep]
                        - correct[S4_2][timestep]
                    )
                    / count
                ),
                "prediction_agreement": agreement[timestep] / count,
                "maximum_absolute_logit_error": maximum_error[timestep],
                "mean_absolute_logit_error": mean_error_sum[timestep] / count,
            }
            for timestep in range(8)
        ],
    }


def time_early_exit(
    runner: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    threshold: float,
) -> tuple[float, tuple[torch.Tensor, torch.Tensor, int, list[list[float]]]]:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    result = runner.replay_until(thresholds=threshold)
    return (time.perf_counter_ns() - started) / 1e6, result


def early_exit_benchmark(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    samples: list[dict[str, Any]],
    threshold: float,
    repeats: int,
    warmup: int,
) -> dict[str, Any]:
    variants = (S4_2, S4_3)
    for warmup_index in range(warmup):
        sample = samples[warmup_index % len(samples)]
        for variant in variants:
            time_early_exit(
                runners[variant],
                variant_input(sample["images"], variant),
                threshold,
            )

    timings = {variant: [] for variant in variants}
    histograms = {
        variant: {timestep: 0 for timestep in range(1, 9)}
        for variant in variants
    }
    correct = {variant: 0 for variant in variants}
    exit_sum = {variant: 0 for variant in variants}
    agreement = {"exit_timestep": 0, "prediction": 0}
    paired_saved_ms = []
    for sample_index, sample in enumerate(samples):
        sample_timings = {variant: [] for variant in variants}
        sample_results: dict[str, tuple[int, int]] = {}
        for repeat in range(repeats):
            order = (
                variants
                if (sample_index + repeat) % 2 == 0
                else variants[::-1]
            )
            for variant in order:
                elapsed_ms, result = time_early_exit(
                    runners[variant],
                    variant_input(sample["images"], variant),
                    threshold,
                )
                sample_timings[variant].append(elapsed_ms)
                observed = (int(result[1][0].item()), int(result[2]))
                previous = sample_results.setdefault(variant, observed)
                if previous != observed:
                    raise RuntimeError(
                        f"{variant} early-exit result changed across repeats"
                    )

        target = int(sample["target"])
        for variant in variants:
            prediction, exit_timestep = sample_results[variant]
            timings[variant].append(statistics.median(sample_timings[variant]))
            histograms[variant][exit_timestep] += 1
            correct[variant] += int(prediction == target)
            exit_sum[variant] += exit_timestep
        agreement["prediction"] += int(
            sample_results[S4_2][0] == sample_results[S4_3][0]
        )
        agreement["exit_timestep"] += int(
            sample_results[S4_2][1] == sample_results[S4_3][1]
        )
        paired_saved_ms.append(
            timings[S4_2][-1] - timings[S4_3][-1]
        )
        if (sample_index + 1) % 100 == 0:
            print(
                f"early exit {sample_index + 1}/{len(samples)}",
                flush=True,
            )

    count = len(samples)
    summaries = {
        variant: summarize(timings[variant]) for variant in variants
    }
    return {
        "threshold": threshold,
        "threshold_recalibrated_for_S4.3": False,
        "samples": count,
        "per_sample_repeats": repeats,
        "timing": summaries,
        "top1": {
            variant: 100.0 * correct[variant] / count
            for variant in variants
        },
        "correct": correct,
        "average_exit_timestep": {
            variant: exit_sum[variant] / count for variant in variants
        },
        "exit_histogram": histograms,
        "agreement": {
            key: value / count for key, value in agreement.items()
        },
        "S4.3_vs_S4.2": {
            "mean_saved_us": (
                float(summaries[S4_2]["mean_ms"])
                - float(summaries[S4_3]["mean_ms"])
            )
            * 1000.0,
            "mean_speedup": (
                float(summaries[S4_2]["mean_ms"])
                / float(summaries[S4_3]["mean_ms"])
            ),
            "paired_saved_ms": summarize(paired_saved_ms),
        },
    }


def iter_tensors(value: Any, seen: set[int]) -> Iterable[torch.Tensor]:
    identity = id(value)
    if identity in seen:
        return
    seen.add(identity)
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_tensors(item, seen)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from iter_tensors(item, seen)
    elif not isinstance(value, type) and hasattr(value, "__dataclass_fields__"):
        for field in value.__dataclass_fields__:
            yield from iter_tensors(getattr(value, field), seen)


def dtype_audit(
    runtime: Any,
    snn: torch.nn.Module,
    runner: DeviceTailEarlyExitCUDAGraph,
) -> dict[str, Any]:
    # Inspect every module attribute as well as registered parameters/buffers.
    # Several CUDA-graph state tensors intentionally live in plain Python
    # caches, so parameters()+buffers() alone is not a complete dtype proof.
    model_seen: set[int] = set()
    model_tensors = [
        tensor
        for module in snn.modules()
        for tensor in iter_tensors(vars(module), model_seen)
    ]
    runtime_tensors = list(iter_tensors(vars(runtime), set()))

    def floating_summary(tensors: list[torch.Tensor]) -> dict[str, int]:
        output: dict[str, int] = {}
        for tensor in tensors:
            if tensor.is_floating_point():
                key = str(tensor.dtype)
                output[key] = output.get(key, 0) + tensor.numel()
        return output

    graph_floating = [
        runner.ingress_images,
        runner.static_images,
        runner.static_zero_images,
        runner.logit_series,
        runner.margins,
    ]
    control_floating = [runner.thresholds, runner.host_thresholds]
    return {
        "model_floating_elements": floating_summary(model_tensors),
        "runtime_floating_elements": floating_summary(runtime_tensors),
        "graph_network_floating_elements": floating_summary(graph_floating),
        "device_tail_control_floating_elements": floating_summary(
            control_floating
        ),
        "network_fp32_elements": sum(
            tensor.numel()
            for tensor in model_tensors + runtime_tensors + graph_floating
            if tensor.dtype == torch.float32
        ),
        "control_fp32_elements": sum(
            tensor.numel()
            for tensor in control_floating
            if tensor.dtype == torch.float32
        ),
    }


def main() -> None:
    args = parse_args()
    if (
        args.samples <= 0
        or args.warmup < 0
        or args.rounds <= 0
        or args.early_exit_repeats <= 0
    ):
        raise ValueError("samples/rounds must be positive and warmup nonnegative")
    if args.model_timesteps != 8 or args.realization_steps != 2:
        raise ValueError("the S4.3 benchmark requires T=8 and R=2")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S4.3 benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if not args.policy_artifact.is_file():
        raise FileNotFoundError(args.policy_artifact)
    policy_artifact = json.loads(
        args.policy_artifact.read_text(encoding="utf-8")
    )
    expected_source_indices = policy_artifact["source_indices"]
    if args.samples != len(expected_source_indices):
        raise ValueError(
            "sample count must match the early-exit policy artifact"
        )
    threshold = float(
        policy_artifact["calibration"]["selected"]["threshold"]
    )
    calibration_fraction = float(
        policy_artifact["calibration_split"]["fraction"]
    )

    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    if source_indices != expected_source_indices:
        raise RuntimeError(
            "sample order differs from the early-exit policy artifact"
        )
    fp32_images = samples[0]["images"]
    fp16_images = fp32_images.to(dtype=torch.float16)

    runtimes = {}
    models = {}
    runners = {}
    for variant, capture_input in (
        (S4_2, fp32_images),
        (S4_3, fp16_images),
    ):
        env_variant = "S4" if variant == S4_2 else "S4.3"
        runtime, model = make_variant(args.checkpoint, device, env_variant)
        runner = DeviceTailEarlyExitCUDAGraph.capture(
            model,
            capture_input,
            args.model_timesteps,
            warmup_requests=5,
        )
        runtimes[variant] = runtime
        models[variant] = model
        runners[variant] = runner

    fixed = fixed_horizon_benchmark(
        runners,
        {S4_2: fp32_images, S4_3: fp16_images},
        args.warmup,
        args.rounds,
    )
    accuracy = accuracy_benchmark(runners, samples)
    positions = list(range(len(samples)))
    random.Random(args.seed ^ 0x541).shuffle(positions)
    calibration_count = round(len(positions) * calibration_fraction)
    calibration_positions = set(positions[:calibration_count])
    validation_samples = [
        sample
        for position, sample in enumerate(samples)
        if position not in calibration_positions
    ]
    early_exit_result = early_exit_benchmark(
        runners,
        validation_samples,
        threshold,
        args.early_exit_repeats,
        args.warmup,
    )
    invariants = {
        variant: runner.validate_replay_invariants()
        for variant, runner in runners.items()
    }
    payload = {
        "schema_version": 1,
        "experiment": "snn_s4_2_vs_s4_3_all_fp16",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "data": str(args.data.resolve()),
        "source_indices": source_indices,
        "timing_contract": {
            "runner": "DeviceTailEarlyExitCUDAGraph",
            "same_process": True,
            "same_gpu": True,
            "alternating_order": True,
            "external_input_conversion_and_staging_excluded": True,
            "captured_ingress_d2d_included": True,
            "timer": "perf_counter_ns around replay_until and final sync",
        },
        "fixed_horizons": fixed,
        "accuracy": accuracy,
        "early_exit": early_exit_result,
        "policy_artifact": str(args.policy_artifact.resolve()),
        "dtype_audit": {
            variant: dtype_audit(
                runtimes[variant], models[variant], runners[variant]
            )
            for variant in (S4_2, S4_3)
        },
        "contracts": {
            variant: runners[variant].contract.to_dict()
            for variant in (S4_2, S4_3)
        },
        "invariants": invariants,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    for row in fixed:
        comparison = row["S4.3_vs_S4.2"]
        print(
            "T{} S4.2={:.6f} ms S4.3={:.6f} ms saved={:.3f} us".format(
                row["horizon"],
                row["timing"][S4_2]["median_ms"],
                row["timing"][S4_3]["median_ms"],
                comparison["median_saved_us"],
            )
        )
    final_accuracy = {
        variant: accuracy["curves"][variant][-1]["top1"]
        for variant in (S4_2, S4_3)
    }
    print(
        "T8 accuracy S4.2={:.3f}% S4.3={:.3f}% change={:+.3f} pp".format(
            final_accuracy[S4_2],
            final_accuracy[S4_3],
            final_accuracy[S4_3] - final_accuracy[S4_2],
        )
    )
    print(
        "early-exit mean S4.2={:.6f} ms S4.3={:.6f} ms "
        "saved={:.3f} us".format(
            early_exit_result["timing"][S4_2]["mean_ms"],
            early_exit_result["timing"][S4_3]["mean_ms"],
            early_exit_result["S4.3_vs_S4.2"]["mean_saved_us"],
        )
    )
    print("S4.3 dtype audit", payload["dtype_audit"][S4_3])


if __name__ == "__main__":
    main()
