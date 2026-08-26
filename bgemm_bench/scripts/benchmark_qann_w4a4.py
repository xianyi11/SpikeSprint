#!/usr/bin/env python
"""Correctness, accuracy, graph latency, and kernel profile for W4A4 QANN."""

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
from bgemm_bench.cuda_graph_inference import QANNCUDAGraph  # noqa: E402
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


@torch.inference_mode()
def timed_replay(graph: QANNCUDAGraph, rounds: int, warmup: int) -> dict:
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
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


def graph_correctness(
    reference: torch.nn.Module,
    candidate: torch.nn.Module,
    reference_images: torch.Tensor,
    candidate_images: torch.Tensor,
) -> dict:
    with torch.inference_mode():
        reference_logits = reference(reference_images).float()
        candidate_logits = candidate(candidate_images).float()
    difference = (reference_logits - candidate_logits).abs()
    return {
        "finite": bool(torch.isfinite(candidate_logits).all().item()),
        "max_abs_logit_difference": float(difference.max().item()),
        "mean_abs_logit_difference": float(difference.mean().item()),
        "top1_equal": bool(
            torch.equal(
                reference_logits.argmax(dim=1),
                candidate_logits.argmax(dim=1),
            )
        ),
        "reference_top1": reference_logits.argmax(dim=1).tolist(),
        "candidate_top1": candidate_logits.argmax(dim=1).tolist(),
    }


@torch.inference_mode()
def paired_accuracy(
    fp16_baseline: torch.nn.Module,
    candidate: torch.nn.Module,
    loader,
    device: torch.device,
) -> dict:
    fp16_correct1 = 0
    fp16_correct5 = 0
    candidate_correct1 = 0
    candidate_correct5 = 0
    prediction_equal = 0
    samples = 0
    max_abs = 0.0
    mean_abs_sum = 0.0
    logit_elements = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        fp16_logits = fp16_baseline(images.half()).float()
        candidate_logits = candidate(images).float()
        r1, r5 = evaluation.correct_counts(fp16_logits, targets)
        c1, c5 = evaluation.correct_counts(candidate_logits, targets)
        fp16_correct1 += r1
        fp16_correct5 += r5
        candidate_correct1 += c1
        candidate_correct5 += c5
        prediction_equal += int(
            (
                fp16_logits.argmax(dim=1)
                == candidate_logits.argmax(dim=1)
            )
            .sum()
            .item()
        )
        difference = (fp16_logits - candidate_logits).abs()
        max_abs = max(max_abs, float(difference.max().item()))
        mean_abs_sum += float(difference.sum().item())
        logit_elements += difference.numel()
        samples += targets.numel()
        print(
            f"\raccuracy {samples}/{len(loader.dataset)} "
            f"fp16={100 * fp16_correct1 / samples:.2f}% "
            f"w4a4={100 * candidate_correct1 / samples:.2f}% "
            f"agree={100 * prediction_equal / samples:.2f}%",
            end="",
            flush=True,
        )
    print()
    return {
        "samples": samples,
        "w4_dequant_fp16_top1": 100.0 * fp16_correct1 / samples,
        "w4_dequant_fp16_top5": 100.0 * fp16_correct5 / samples,
        "w4a4_top1": 100.0 * candidate_correct1 / samples,
        "w4a4_top5": 100.0 * candidate_correct5 / samples,
        "top1_prediction_agreement": 100.0 * prediction_equal / samples,
        "max_abs_logit_difference": max_abs,
        "mean_abs_logit_difference": mean_abs_sum / logit_elements,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--accuracy-limit", type=int, default=0)
    parser.add_argument("--accuracy-batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results" / "qann_w4a4_baseline.json",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    load_qann_w4a4_extension()

    checkpoint = args.checkpoint.resolve()
    fp32_oracle = (
        evaluation.load_quantized_checkpoint(checkpoint).eval().to(device)
    )
    fp16_baseline = (
        evaluation.load_quantized_checkpoint(checkpoint)
        .eval()
        .to(device)
        .half()
    )
    candidate = (
        evaluation.load_quantized_checkpoint(checkpoint).eval().to(device)
    )
    convert_qann_to_w4a4_(candidate)
    images_fp32 = torch.randn(1, 3, 224, 224, device=device)
    images_fp16 = images_fp32.half()

    fp32_oracle_check = graph_correctness(
        fp32_oracle, candidate, images_fp32, images_fp32
    )
    fp16_baseline_check = graph_correctness(
        fp16_baseline, candidate, images_fp16, images_fp32
    )
    if not fp32_oracle_check["finite"] or not fp16_baseline_check["finite"]:
        raise RuntimeError("W4A4 QANN produced non-finite logits")
    del fp32_oracle
    torch.cuda.empty_cache()

    fp16_graph = QANNCUDAGraph.capture(fp16_baseline, images_fp16)
    candidate_graph = QANNCUDAGraph.capture(candidate, images_fp32)
    fp16_timing = timed_replay(
        fp16_graph, args.rounds, args.warmup
    )
    candidate_timing = timed_replay(
        candidate_graph, args.rounds, args.warmup
    )
    speedup = (
        fp16_timing["median_ms"] / candidate_timing["median_ms"]
    )
    reduction = 100.0 * (
        1.0
        - candidate_timing["median_ms"] / fp16_timing["median_ms"]
    )
    print(
        f"graph W4-dequant FP16: {fp16_timing['median_ms']:.4f} ms\n"
        f"graph W4A4:            {candidate_timing['median_ms']:.4f} ms\n"
        f"speedup: {speedup:.3f}x, latency reduction: {reduction:.2f}%"
    )

    accuracy = None
    selected_indices = None
    if args.accuracy_limit != 0:
        dataset, selected_indices = evaluation.build_dataset(
            args.data, args.accuracy_limit, args.seed
        )
        loader = evaluation.make_loader(
            dataset, args.accuracy_batch_size, args.workers, device
        )
        accuracy = paired_accuracy(
            fp16_baseline, candidate, loader, device
        )

    payload = {
        "schema_version": 1,
        "experiment": "qann_signed_w4a4_tensor_core_baseline",
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "checkpoint": str(checkpoint),
        "contract": {
            "weights": "signed W4, per-output-channel scale",
            "activations": "signed-s4 container, logical [-2,2] or [0,2]",
            "quantization": "floor(x / scale + 0.5), then clamp",
            "gemm": "integer W4A4 Tensor Core",
            "epilogue": "int32 * activation_scale * weight_scale + bias",
            "fused_quantizer_boundaries": 48,
            "remaining_fp32": "patch/head, QK/AV, residual and DyHT",
        },
        "correctness": {
            "fp32_w4_dequant_oracle_vs_w4a4": fp32_oracle_check,
            "fp16_w4_dequant_baseline_vs_w4a4": fp16_baseline_check,
            "canonical_integer_layer_tests":
                "bgemm_bench/tests/test_qann_w4a4.py",
        },
        "w4_dequant_fp16_graph": fp16_timing,
        "w4a4_graph": candidate_timing,
        "speedup_over_w4_dequant_fp16_graph": speedup,
        "latency_reduction_percent": reduction,
        "accuracy": accuracy,
        "selected_indices": selected_indices,
        "w4_dequant_fp16_graph_contract": fp16_graph.contract.to_dict(),
        "w4a4_graph_contract": candidate_graph.contract.to_dict(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
