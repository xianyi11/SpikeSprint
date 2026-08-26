#!/usr/bin/env python3
"""Same-process, same-GPU SNN CUDA Graph A/B benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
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
from cuda_graph_inference import FixedHorizonCUDAGraph  # noqa: E402


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
DEFAULT_OUTPUT = REPO_DIR / "results/snn_s0_s1_same_process_t1_t8.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--snn-checkpoint",
        type=Path,
        help="Optional AsyncT SNN checkpoint supplying audited bias allocation.",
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
    parser.add_argument(
        "--comparison",
        choices=("S0-S1", "S1-S2", "S2-S2Q", "S2-S3", "S3-S4"),
        default="S0-S1",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "stdev_ms": statistics.pstdev(values),
    }


def make_runner(
    qann: torch.nn.Module,
    images: torch.Tensor,
    args: argparse.Namespace,
    horizon: int,
    variant: str,
    snn_checkpoint: Path | None = None,
) -> FixedHorizonCUDAGraph:
    os.environ["BGEMM_SNN_STATE_VARIANT"] = (
        "S0" if variant == "S0" else "S1"
    )
    os.environ["BGEMM_SNN_OPT_VARIANT"] = (
        variant if variant in {"S2", "S3", "S4"} else (
            "S2" if variant == "S2Q" else "S1"
        )
    )
    os.environ["BGEMM_SNN_FUSED_W4_QKV_STBIF"] = (
        "1" if variant == "S2Q" else "0"
    )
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
        role=f"{variant.lower()}_t{horizon}",
    )
    if snn_checkpoint is not None:
        evaluation.load_asynct_bias_allocation_(snn, snn_checkpoint)
    return FixedHorizonCUDAGraph.capture(
        snn, images, horizon, warmup_requests=5
    )


def time_replay(
    runner: FixedHorizonCUDAGraph, horizon: int
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    runner.replay(horizon=horizon)
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.snn_checkpoint is not None and not args.snn_checkpoint.is_file():
        raise FileNotFoundError(args.snn_checkpoint)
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
        raise RuntimeError("SNN A/B benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    samples, source_indices = graph_benchmark.load_samples(
        args.data, 1, args.seed, device
    )
    images = samples[0]["images"]
    variant_a, variant_b = args.comparison.split("-")

    results: list[dict[str, Any]] = []
    for horizon in args.horizons:
        runner_a = make_runner(
            qann,
            images,
            args,
            horizon,
            variant_a,
            snn_checkpoint=args.snn_checkpoint,
        )
        runner_b = make_runner(
            qann,
            images,
            args,
            horizon,
            variant_b,
            snn_checkpoint=args.snn_checkpoint,
        )
        runner_a.stage_input_(images, horizon=horizon)
        runner_b.stage_input_(images, horizon=horizon)
        for index in range(args.warmup):
            (runner_a if index % 2 == 0 else runner_b).replay(horizon=horizon)
            (runner_b if index % 2 == 0 else runner_a).replay(horizon=horizon)
        torch.cuda.synchronize(device)

        runner_a.replay(horizon=horizon)
        runner_b.replay(horizon=horizon)
        torch.cuda.synchronize(device)
        series_a = runner_a.logit_series.detach().cpu().clone()
        series_b = runner_b.logit_series.detach().cpu().clone()
        exact_by_timestep = [
            bool(torch.equal(series_a[timestep], series_b[timestep]))
            for timestep in range(horizon)
        ]
        maximum_absolute_error = float(
            (series_a - series_b).abs().max().item()
        )

        raw: list[dict[str, float | int | str]] = []
        timings = {variant_a: [], variant_b: []}
        for pair in range(args.pairs):
            order = (
                (variant_a, variant_b)
                if pair % 2 == 0
                else (variant_b, variant_a)
            )
            for variant in order:
                elapsed = time_replay(
                    runner_a if variant == variant_a else runner_b, horizon
                )
                timings[variant].append(elapsed)
                raw.append(
                    {
                        "pair": pair,
                        "order_position": order.index(variant),
                        "variant": variant,
                        "cuda_event_ms": elapsed,
                    }
                )

        summary_a = summarize(timings[variant_a])
        summary_b = summarize(timings[variant_b])
        median_speedup = summary_a["median_ms"] / summary_b["median_ms"]
        result = {
            "horizon": horizon,
            "semantic_equivalence": {
                "all_timestep_logits_bitwise_exact": all(exact_by_timestep),
                "bitwise_exact_by_timestep": exact_by_timestep,
                "maximum_absolute_error": maximum_absolute_error,
            },
            "timing": {variant_a: summary_a, variant_b: summary_b},
            f"{variant_b}_vs_{variant_a}": {
                "median_speedup": median_speedup,
                "median_saved_us": 1000.0
                * (summary_a["median_ms"] - summary_b["median_ms"]),
                "median_reduction_percent": 100.0
                * (1.0 - 1.0 / median_speedup),
            },
            "raw_interleaved": raw,
        }
        results.append(result)
        print(
            f"T{horizon}: {variant_a}={summary_a['median_ms']:.6f} ms "
            f"{variant_b}={summary_b['median_ms']:.6f} ms "
            f"speedup={median_speedup:.4f}x "
            f"exact={all(exact_by_timestep)}",
            flush=True,
        )

        del runner_a, runner_b, series_a, series_b
        gc.collect()
        torch.cuda.empty_cache()

    artifact = {
        "schema_version": 1,
        "experiment": "snn_same_process_same_gpu_interleaved_ab",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "sample_source_index": source_indices[0],
        "timing_contract": {
            "timer": "CUDA Event",
            "same_process": True,
            "same_extension_binary": True,
            "same_gpu": True,
            "alternating_order_each_pair": True,
            "pairs_per_horizon": args.pairs,
            "captured_d2d_reset_timesteps_logits_argmax_included": True,
            "external_ingress_population_excluded": True,
        },
        "variants": {
            "S0": "frozen flat-index scalar QKV ST-BIF state kernel",
            "S1": "ViT-B float4/char4 QKV ST-BIF producer-consumer kernel",
            "S2": (
                "S1 plus precomputed FC1 bias and int8 FC1 tracer; the "
                "regressive W4A2 QKV/ST-BIF candidate is disabled"
            ),
            "S2Q": "S2 plus experimental fused W4A2 QKV/ST-BIF",
            "S3": (
                "S2 plus FP16 scale/bias/voltage, precomputed reciprocal, "
                "a 4 KiB FP16 shared transpose, coalesced FP16 ST-BIF, "
                "and warp ballot packing"
            ),
            "S4": (
                "S3 plus non-fused dense W4A2 FP16 scale/bias/output for "
                "QKV/proj/FC2, FP16 QKV state, and an end-to-end FP16 "
                "transformer residual/DyHT state stream"
            ),
        },
        "comparison": [variant_a, variant_b],
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
