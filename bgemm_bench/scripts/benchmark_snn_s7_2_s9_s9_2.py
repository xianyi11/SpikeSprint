#!/usr/bin/env python3
"""Benchmark S7.2, strict-rollback S9, and no-rollback S9.2 fairly."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

import benchmark_cuda_graph_inference as graph_benchmark
import benchmark_snn_s4_3 as benchmark
import benchmark_snn_s4_early_exit as early_exit
import eval_snn_timesteps as evaluation
from cuda_graph_inference import DeviceTailEarlyExitCUDAGraph


VARIANTS = ("S7.2", "S9", "S9.2")
FC2_BLOCK_SCOPE = "*"
TIMESTEP_SCOPE = "*"
EXPERIMENT = "snn_s7_2_s9_s9_2_uniform_all_fc2"
S92_LAZY_RETAINED_COMMIT = False
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s9_s9_2_triplet_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=early_exit.DEFAULT_CHECKPOINT
    )
    parser.add_argument("--snn-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=240)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def configure_variant(variant: str) -> None:
    enabled = variant != "S7.2"
    os.environ["BGEMM_S9_ENABLE"] = "1" if enabled else "0"
    os.environ["BGEMM_S9_LOCAL_CONSUMER"] = "0"
    os.environ["BGEMM_S9_PROFILE"] = "aggressive"
    os.environ["BGEMM_S9_VERSION"] = variant
    os.environ["BGEMM_S9_FC2_BLOCKS"] = FC2_BLOCK_SCOPE
    os.environ["BGEMM_S9_TIMESTEPS"] = TIMESTEP_SCOPE
    os.environ["BGEMM_S9_DEFER_STATE_COMMIT"] = (
        "1" if variant == "S9.2" else "0"
    )
    os.environ["BGEMM_S9_LAZY_RETAINED_COMMIT"] = (
        "1" if variant == "S9.2" and S92_LAZY_RETAINED_COMMIT else "0"
    )
    os.environ["BGEMM_S9_BATCHED_RETAINED_COMMIT"] = "0"
    os.environ["BGEMM_S9_FC1_GATED_COMMIT"] = (
        "1" if variant == "S9.2" else "0"
    )


def make_runner(
    checkpoint: Path,
    snn_checkpoint: Path,
    device: torch.device,
    variant: str,
    capture_input: torch.Tensor,
) -> tuple[Any, DeviceTailEarlyExitCUDAGraph]:
    configure_variant(variant)
    runtime, snn = benchmark.make_variant(checkpoint, device, "S7.2")
    evaluation.load_asynct_bias_allocation_(snn, snn_checkpoint)
    runner = DeviceTailEarlyExitCUDAGraph.capture(
        snn, capture_input, 8, warmup_requests=5
    )
    return runtime, runner


def compare_logits(
    candidate: torch.Tensor, baseline: torch.Tensor
) -> dict[str, float]:
    delta = (candidate.float() - baseline.float()).abs()
    return {
        "maximum_absolute_error": float(delta.max().item()),
        "mean_absolute_error": float(delta.mean().item()),
    }


def fixed_horizon_benchmark(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    image: torch.Tensor,
    warmup: int,
    rounds: int,
) -> list[dict[str, Any]]:
    output = []
    for horizon in range(1, 9):
        reference_logits = {}
        for variant in VARIANTS:
            _, logits = benchmark.time_request(runners[variant], image, horizon)
            reference_logits[variant] = logits
            for _ in range(warmup):
                benchmark.time_request(runners[variant], image, horizon)

        timings = {variant: [] for variant in VARIANTS}
        for round_index in range(rounds):
            offset = round_index % len(VARIANTS)
            order = VARIANTS[offset:] + VARIANTS[:offset]
            for variant in order:
                elapsed, _ = benchmark.time_request(
                    runners[variant], image, horizon
                )
                timings[variant].append(elapsed)

        summaries = {
            variant: benchmark.summarize(values)
            for variant, values in timings.items()
        }
        baseline_ms = float(summaries["S7.2"]["median_ms"])
        comparisons = {}
        for candidate in ("S9", "S9.2"):
            candidate_ms = float(summaries[candidate]["median_ms"])
            comparisons[f"{candidate}_vs_S7.2"] = {
                "median_saved_us": (baseline_ms - candidate_ms) * 1000.0,
                "median_speedup": baseline_ms / candidate_ms,
                "median_reduction_percent": (
                    (baseline_ms - candidate_ms) / baseline_ms * 100.0
                ),
                "numerical_difference": compare_logits(
                    reference_logits[candidate], reference_logits["S7.2"]
                ),
            }
        s9_ms = float(summaries["S9"]["median_ms"])
        s92_ms = float(summaries["S9.2"]["median_ms"])
        comparisons["S9.2_vs_S9"] = {
            "median_saved_us": (s9_ms - s92_ms) * 1000.0,
            "median_speedup": s9_ms / s92_ms,
            "median_reduction_percent": (s9_ms - s92_ms) / s9_ms * 100.0,
            "numerical_difference": compare_logits(
                reference_logits["S9.2"], reference_logits["S9"]
            ),
        }
        output.append(
            {
                "horizon": horizon,
                "timing": summaries,
                "comparisons": comparisons,
            }
        )
    return output


def accuracy_benchmark(
    runners: dict[str, DeviceTailEarlyExitCUDAGraph],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    correct = {variant: [0] * 8 for variant in VARIANTS}
    agreement = {
        pair: [0] * 8
        for pair in ("S9_vs_S7.2", "S9.2_vs_S7.2", "S9.2_vs_S9")
    }
    max_error = {pair: [0.0] * 8 for pair in agreement}
    mean_error_sum = {pair: [0.0] * 8 for pair in agreement}
    pair_variants = {
        "S9_vs_S7.2": ("S9", "S7.2"),
        "S9.2_vs_S7.2": ("S9.2", "S7.2"),
        "S9.2_vs_S9": ("S9.2", "S9"),
    }

    for sample_index, sample in enumerate(samples):
        logits_by_variant = {}
        for variant in VARIANTS:
            benchmark.time_request(
                runners[variant], sample["images"].to(torch.float16), 8
            )
            logits_by_variant[variant] = [
                runners[variant].logit_series[t].detach().clone()
                for t in range(8)
            ]
            for timestep, logits in enumerate(logits_by_variant[variant]):
                correct[variant][timestep] += int(
                    logits.argmax(dim=1).item() == sample["target"]
                )

        for pair, (candidate, baseline) in pair_variants.items():
            for timestep in range(8):
                candidate_logits = logits_by_variant[candidate][timestep].float()
                baseline_logits = logits_by_variant[baseline][timestep].float()
                delta = (candidate_logits - baseline_logits).abs()
                agreement[pair][timestep] += int(
                    candidate_logits.argmax(dim=1).item()
                    == baseline_logits.argmax(dim=1).item()
                )
                max_error[pair][timestep] = max(
                    max_error[pair][timestep], float(delta.max().item())
                )
                mean_error_sum[pair][timestep] += float(delta.mean().item())
        if (sample_index + 1) % 100 == 0:
            print(f"accuracy {sample_index + 1}/{len(samples)}", flush=True)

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
            for variant in VARIANTS
        },
        "comparisons": {
            pair: [
                {
                    "timestep": timestep + 1,
                    "top1_change_pp": 100.0
                    * (
                        correct[candidate][timestep]
                        - correct[baseline][timestep]
                    )
                    / count,
                    "prediction_agreement": agreement[pair][timestep] / count,
                    "maximum_absolute_logit_error": max_error[pair][timestep],
                    "mean_absolute_logit_error": (
                        mean_error_sum[pair][timestep] / count
                    ),
                }
                for timestep in range(8)
            ]
            for pair, (candidate, baseline) in pair_variants.items()
        },
    }


def collect_s9_tag_snapshot(
    runtime: Any,
    runner: DeviceTailEarlyExitCUDAGraph,
    image: torch.Tensor,
    variant: str,
) -> dict[str, Any]:
    by_timestep = []
    slot_maps = (
        runtime._native_dyht_endpoint_stbif_slots,
        runtime._native_dyht_stbif_slots,
        runtime._native_stbif_slots,
        runtime._native_w4_proj_residual_dyht_stbif_slots,
    )
    for horizon in range(1, 9):
        runner.replay_until(
            images=image,
            thresholds=float("inf"),
            min_timestep=horizon,
            max_timestep=horizon,
        )
        histogram = {str(tag): 0 for tag in range(4)}
        layers = []
        for producer, (_key, captured_tags) in sorted(
            runtime._s9_tag_slots.items()
        ):
            producer_slot = next(
                (slots[producer] for slots in slot_maps if producer in slots),
                None,
            )
            if producer_slot is None:
                raise RuntimeError(f"cannot resolve S9 producer {producer!r}")
            workspace = producer_slot["workspace"]
            del captured_tags
            # Both S9 variants ping-pong their tag buffers during graph
            # capture; select the buffer written by this fixed horizon.
            tag_words = (
                workspace.s9_density_tags
                if horizon % 2 == 0
                else workspace.s9_previous_density_tags
            )
            packed_shape = getattr(workspace, "packed_shape", None)
            if packed_shape is None:
                packed_shape = getattr(workspace, "input_shape", None)
            if packed_shape is None:
                packed_shape = getattr(workspace, "output_shape", None)
            if packed_shape is None:
                raise RuntimeError(f"S9 workspace {producer!r} has no shape")
            rows = 1
            for dimension in packed_shape[:-1]:
                rows *= int(dimension)
            columns = int(packed_shape[-1])
            logical_m16 = (rows + 15) // 16
            logical_k256 = (columns + 255) // 256
            words = tag_words[:logical_m16].detach().cpu().tolist()
            byte_tags = tag_words.ndim == 2
            layer_histogram = {str(tag): 0 for tag in range(4)}
            for word in words:
                for k256 in range(logical_k256):
                    tag = (
                        int(word[k256]) & 3
                        if byte_tags
                        else (int(word) >> (2 * k256)) & 3
                    )
                    layer_histogram[str(tag)] += 1
                    histogram[str(tag)] += 1
            layers.append(
                {
                    "producer": producer,
                    "rows": rows,
                    "columns": columns,
                    "blocks": logical_m16 * logical_k256,
                    "tag_histogram": layer_histogram,
                }
            )
        total = sum(histogram.values())
        by_timestep.append(
            {
                "timestep": horizon,
                "blocks": total,
                "tag_histogram": histogram,
                "tag_fraction": {
                    tag: count / total if total else 0.0
                    for tag, count in histogram.items()
                },
                "layers": layers,
            }
        )
    return {
        "contract": "post_benchmark capture-input snapshot; not in timing",
        "profile": "aggressive tau_binary=512",
        "by_timestep": by_timestep,
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.samples <= 0 or args.warmup < 0 or args.rounds <= 0:
        raise ValueError("samples/rounds must be positive and warmup nonnegative")
    for path in (args.checkpoint, args.snn_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("triplet benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    capture_input = samples[0]["images"].to(torch.float16)
    runtimes = {}
    runners = {}
    for variant in VARIANTS:
        runtime, runner = make_runner(
            args.checkpoint,
            args.snn_checkpoint,
            device,
            variant,
            capture_input,
        )
        runtimes[variant] = runtime
        runners[variant] = runner

    fixed = fixed_horizon_benchmark(
        runners, capture_input, args.warmup, args.rounds
    )
    accuracy = accuracy_benchmark(runners, samples)
    tag_snapshots = {
        variant: collect_s9_tag_snapshot(
            runtimes[variant], runners[variant], capture_input, variant
        )
        for variant in ("S9", "S9.2")
    }
    s9_blocks = runtimes["S9"].s9_fc2_blocks
    s92_blocks = runtimes["S9.2"].s9_fc2_blocks
    s9_timesteps = runtimes["S9"].s9_timesteps
    s92_timesteps = runtimes["S9.2"].s9_timesteps
    if s9_blocks != s92_blocks or s9_timesteps != s92_timesteps:
        raise RuntimeError("S9 and S9.2 scheduling scopes differ")
    block_scope = "*" if s9_blocks is None else sorted(s9_blocks)
    timestep_scope = "*" if s9_timesteps is None else sorted(s9_timesteps)
    payload = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "snn_checkpoint": str(args.snn_checkpoint.resolve()),
        "data": str(args.data.resolve()),
        "source_indices": source_indices,
        "configuration": {
            "S7.2": "dense W4A2 FC2, dynamic tags disabled",
            "S9": "uniform aggressive FC2 tags, strict FP16 rollback",
            "S9.2": (
                "uniform aggressive FC2 tags, retained-only lazy commit"
                if S92_LAZY_RETAINED_COMMIT
                else "uniform aggressive FC2 tags, immediate gated state commit"
            ),
            "fc2_block_scope": block_scope,
            "timestep_scope_zero_based": timestep_scope,
            "linear_scope": "FC2 only",
            "uniform_tag_rule": "nonzero=0 -> 00; nonzero<512 -> majority 01/10; otherwise 11",
        },
        "timing_contract": {
            "runner": "DeviceTailEarlyExitCUDAGraph",
            "same_process": True,
            "same_gpu": True,
            "cyclic_interleaved_order": True,
            "external_input_conversion_and_staging_excluded": True,
            "captured_ingress_d2d_included": True,
            "timer": "perf_counter_ns around replay_until and final sync",
            "warmup": args.warmup,
            "rounds": args.rounds,
        },
        "fixed_horizons": fixed,
        "accuracy": accuracy,
        "tag_snapshots": tag_snapshots,
        "contracts": {
            variant: runners[variant].contract.to_dict()
            for variant in VARIANTS
        },
        "invariants": {
            variant: runners[variant].validate_replay_invariants()
            for variant in VARIANTS
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {args.output}")
    for row in fixed:
        timing = row["timing"]
        comparison = row["comparisons"]
        print(
            "T{} S7.2={:.6f} S9={:.6f} S9.2={:.6f} ms | "
            "S9={:+.3f} us S9.2={:+.3f} us S9.2-vs-S9={:+.3f} us".format(
                row["horizon"],
                timing["S7.2"]["median_ms"],
                timing["S9"]["median_ms"],
                timing["S9.2"]["median_ms"],
                comparison["S9_vs_S7.2"]["median_saved_us"],
                comparison["S9.2_vs_S7.2"]["median_saved_us"],
                comparison["S9.2_vs_S9"]["median_saved_us"],
            )
        )
    print(
        "accuracy curves",
        {
            variant: [row["top1"] for row in accuracy["curves"][variant]]
            for variant in VARIANTS
        },
    )


if __name__ == "__main__":
    main()
