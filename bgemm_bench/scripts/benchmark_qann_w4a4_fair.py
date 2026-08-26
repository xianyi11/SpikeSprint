#!/usr/bin/env python3
"""Compare QANN backends without mixing timing boundaries.

The historical frontier used a forward-only torch.compile(FP16) latency but
paired it with an accuracy measured by a different dense-W4 execution path.
This script keeps every latency comparison on the same fixed-input,
forward-only boundary and reports accuracy separately for the exact models
whose latency is measured.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

import eval_snn_timesteps as evaluation  # noqa: E402
from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    convert_qann_to_w4a4_,
    load_qann_w4a4_extension,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results"
    / "snn_eval"
    / "w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def timed(fn, rounds: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.fmean(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "rounds": rounds,
        "samples_ms": samples,
    }


def capture_forward_graph(model, images):
    """Capture model(images), with no ingress copy and no argmax."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(images)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(images)
    return graph, output


@torch.inference_mode()
def paired_accuracy(fp16_model, w4a4_model, loader, device) -> dict:
    fp16_correct1 = fp16_correct5 = 0
    w4a4_correct1 = w4a4_correct5 = 0
    prediction_equal = samples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        fp16_logits = fp16_model(images.half()).float()
        w4a4_logits = w4a4_model(images.half()).float()
        f1, f5 = evaluation.correct_counts(fp16_logits, targets)
        w1, w5 = evaluation.correct_counts(w4a4_logits, targets)
        fp16_correct1 += f1
        fp16_correct5 += f5
        w4a4_correct1 += w1
        w4a4_correct5 += w5
        prediction_equal += int(
            (fp16_logits.argmax(1) == w4a4_logits.argmax(1)).sum().item()
        )
        samples += targets.numel()
        print(
            f"\raccuracy {samples}/{len(loader.dataset)} "
            f"fp16={100 * fp16_correct1 / samples:.2f}% "
            f"w4a4={100 * w4a4_correct1 / samples:.2f}%",
            end="",
            flush=True,
        )
    print()
    return {
        "samples": samples,
        "w4_dequant_fp16_top1": 100.0 * fp16_correct1 / samples,
        "w4_dequant_fp16_top5": 100.0 * fp16_correct5 / samples,
        "w4a4_top1": 100.0 * w4a4_correct1 / samples,
        "w4a4_top5": 100.0 * w4a4_correct5 / samples,
        "top1_prediction_agreement": 100.0 * prediction_equal / samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--accuracy-limit", type=int, default=0)
    parser.add_argument("--accuracy-batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results" / "qann_w4a4_fair.json",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    checkpoint = args.checkpoint.resolve()
    load_qann_w4a4_extension()

    # As in the historical baseline, compile before entering inference_mode.
    fp16_model = (
        evaluation.load_quantized_checkpoint(checkpoint).eval().to(device).half()
    )
    images_fp32 = torch.randn(1, 3, 224, 224, device=device)
    images_fp16 = images_fp32.half().clone()
    with torch.no_grad():
        compiled_fp16 = torch.compile(fp16_model, mode="max-autotune")
        compile_fp16_timing = timed(
            lambda: compiled_fp16(images_fp16),
            args.rounds,
            max(args.warmup, 8),
        )

    # Strict A/B contract: both models have the same blanket-FP16 outer graph.
    # Only the 48 block Linear implementations differ.
    w4a4_model = (
        evaluation.load_quantized_checkpoint(checkpoint)
        .eval()
        .to(device)
        .half()
    )
    convert_qann_to_w4a4_(w4a4_model)
    with torch.no_grad():
        # Materialize the fixed per-linear workspaces before tracing. The
        # compiler-visible custom op then keeps all 48 W4A4 calls inside one
        # graph while Inductor fuses the surrounding quantizer/residual chain.
        eager_w4a4_output = w4a4_model(images_fp16).clone()
        compiled_w4a4 = torch.compile(
            w4a4_model, mode="max-autotune"
        )
        compiled_w4a4_output = compiled_w4a4(images_fp16).clone()
        compile_w4a4_timing = timed(
            lambda: compiled_w4a4(images_fp16),
            args.rounds,
            max(args.warmup, 8),
        )
        compiled_difference = (
            eager_w4a4_output.float() - compiled_w4a4_output.float()
        ).abs()
        compiled_correctness = {
            "finite": bool(
                torch.isfinite(compiled_w4a4_output).all().item()
            ),
            "max_abs_logit_difference": float(
                compiled_difference.max().item()
            ),
            "mean_abs_logit_difference": float(
                compiled_difference.mean().item()
            ),
            "top1_equal": bool(
                torch.equal(
                    eager_w4a4_output.argmax(1),
                    compiled_w4a4_output.argmax(1),
                )
            ),
        }
    with torch.inference_mode():
        fp16_graph, fp16_output = capture_forward_graph(fp16_model, images_fp16)
        w4a4_graph, w4a4_output = capture_forward_graph(
            w4a4_model, images_fp16
        )
        fp16_graph_timing = timed(
            fp16_graph.replay, args.rounds, args.warmup
        )
        w4a4_graph_timing = timed(
            w4a4_graph.replay, args.rounds, args.warmup
        )
        fp16_graph.replay()
        w4a4_graph.replay()
        torch.cuda.synchronize()
        difference = (fp16_output.float() - w4a4_output.float()).abs()
        correctness = {
            "finite": bool(torch.isfinite(w4a4_output).all().item()),
            "max_abs_logit_difference": float(difference.max().item()),
            "mean_abs_logit_difference": float(difference.mean().item()),
            "top1_equal": bool(
                torch.equal(fp16_output.argmax(1), w4a4_output.argmax(1))
            ),
        }

    accuracy = None
    selected_indices = None
    if args.accuracy_limit:
        dataset, selected_indices = evaluation.build_dataset(
            args.data, args.accuracy_limit, args.seed
        )
        loader = evaluation.make_loader(
            dataset, args.accuracy_batch_size, args.workers, device
        )
        accuracy = paired_accuracy(fp16_model, w4a4_model, loader, device)

    graph_speedup = (
        fp16_graph_timing["median_ms"] / w4a4_graph_timing["median_ms"]
    )
    compile_speedup = (
        compile_fp16_timing["median_ms"]
        / compile_w4a4_timing["median_ms"]
    )
    payload = {
        "schema_version": 2,
        "experiment": "paired_qann_w4a4_fair_boundaries",
        "device": torch.cuda.get_device_name(device),
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "timing_boundary": (
            "fixed resident input -> model forward output; CUDA events; "
            "no ingress copy; no argmax"
        ),
        "fairness_contract": (
            "identical blanket-FP16 outer graph, attention, residual, "
            "DyHT, fusion mode, scheduler, input and output dtype; only "
            "the 48 block Linear implementations differ"
        ),
        "latency": {
            "compile_fp16_max_autotune": compile_fp16_timing,
            "compile_w4a4_max_autotune": compile_w4a4_timing,
            "graph_fp16": fp16_graph_timing,
            "graph_w4a4": w4a4_graph_timing,
        },
        "valid_matched_comparisons": {
            "compile_w4a4_speedup_over_compile_fp16": compile_speedup,
            "compile_w4a4_reduction_percent": 100.0 * (
                1.0
                - compile_w4a4_timing["median_ms"]
                / compile_fp16_timing["median_ms"]
            ),
            "graph_w4a4_speedup_over_graph_fp16": graph_speedup,
            "graph_w4a4_reduction_percent": 100.0 * (
                1.0
                - w4a4_graph_timing["median_ms"]
                / fp16_graph_timing["median_ms"]
            ),
        },
        "comparison_note": (
            "compile is compared only with compile; raw CUDA Graph is "
            "compared only with raw CUDA Graph"
        ),
        "correctness": {
            "graph_fp16_vs_graph_w4a4": correctness,
            "eager_w4a4_vs_compiled_w4a4": compiled_correctness,
        },
        "accuracy": accuracy,
        "selected_indices": selected_indices,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"compile FP16 forward-only: {compile_fp16_timing['median_ms']:.4f} ms\n"
        f"compile W4A4 forward-only: {compile_w4a4_timing['median_ms']:.4f} ms\n"
        f"graph FP16 forward-only:   {fp16_graph_timing['median_ms']:.4f} ms\n"
        f"graph W4A4 forward-only:   {w4a4_graph_timing['median_ms']:.4f} ms\n"
        f"matched compile speedup:   {compile_speedup:.3f}x\n"
        f"matched graph speedup:     {graph_speedup:.3f}x\n"
        f"wrote {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
