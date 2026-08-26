#!/usr/bin/env python3
"""Build and validate the QANN P1 baseline and P2 large-tile candidate."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.profiler import ProfilerActivity, profile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
ROOT_DIR = REPO_DIR.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import eval_snn_timesteps as evaluation  # noqa: E402
from bgemm_bench.cuda_graph_inference import QANNCUDAGraph  # noqa: E402
from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    W4A4Attention,
    W4A4Linear,
    convert_qann_to_w4a4_,
    load_qann_w4a4_extension,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
DEFAULT_OUTPUT_DIR = REPO_DIR / "results/qann_p1"


@dataclass(frozen=True)
class Stage:
    name: str
    description: str
    runtime: str
    outer_fusion: bool = False
    pipeline_pack: bool = False
    native_int4_attention: bool = False
    attention_output_pack: bool = False
    single_kernel: bool = False
    p2_m32n64: bool = False
    p3_mode: int = 0
    p5_orin_m32n64: bool = False
    p5_proj_mode: int = 0
    p5_fc2_mode: int = 0
    p4_backend: str = ""
    p4_p3_aligned: bool = False


STAGES = {
    "a0": Stage(
        "a0",
        "W4-dequant FP16 torch.compile(max-autotune)",
        "torch_compile",
    ),
    "a1": Stage(
        "a1",
        "W4A4 linear only",
        "eager_callable",
    ),
    "a2": Stage(
        "a2",
        "A1 + outer DyHT/residual fusion",
        "eager_callable",
        outer_fusion=True,
    ),
    "a3": Stage(
        "a3",
        "A2 + producer-consumer A4 pipeline",
        "eager_callable",
        outer_fusion=True,
        pipeline_pack=True,
    ),
    "a4": Stage(
        "a4",
        "A3 + direct forward-only CUDA Graph",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
    ),
    "a5": Stage(
        "a5",
        "A4 + native INT4 Tensor Core QK/AV attention",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
    ),
    "a6": Stage(
        "a6",
        "A5 + attention-output A4 producer fusion",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
    ),
    "p2": Stage(
        "p2",
        "A6 + M32xN64 shared-staged W4A4 QKV/FC1",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
    ),
    "p3": Stage(
        "p3",
        (
            "P2 + vectorized/unrolled K128 staging, shared swizzle, "
            "register prefetch, fixed-shape indexing, and double buffering"
        ),
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
    ),
    "p5": Stage(
        "p5",
        (
            "P3 + Orin-specialized M32xN64 Projection/FC2 with "
            "independently tuned K128 pipeline modes"
        ),
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p5_orin_m32n64=True,
        p5_proj_mode=0,
        p5_fc2_mode=3,
    ),
    "p4-cutlass": Stage(
        "p4-cutlass",
        "P3 graph with all QKV/proj/FC1/FC2/QK/AV GEMMs on CUTLASS W4A4",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p4_backend="cutlass",
    ),
    "p4-atom": Stage(
        "p4-atom",
        "P3 graph with all GEMMs on pure-W4A4 Atom-derived scheduling",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p4_backend="atom",
    ),
    "p4-bitblas": Stage(
        "p4-bitblas",
        "P3 graph with all GEMMs on BitBLAS native signed W4A4",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p4_backend="bitblas",
    ),
    "p4-cutlass-p3": Stage(
        "p4-cutlass-p3",
        "P3 graph/tails/pack with only GEMM mainloops replaced by CUTLASS",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p4_backend="cutlass",
        p4_p3_aligned=True,
    ),
    "p4-atom-p3": Stage(
        "p4-atom-p3",
        "P3 graph/tails/pack with only GEMM mainloops replaced by Atom",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p4_backend="atom",
        p4_p3_aligned=True,
    ),
    "p4-bitblas-p3": Stage(
        "p4-bitblas-p3",
        "P3 graph/tails/pack with only GEMM mainloops replaced by BitBLAS",
        "direct_cuda_graph",
        outer_fusion=True,
        pipeline_pack=True,
        native_int4_attention=True,
        attention_output_pack=True,
        p2_m32n64=True,
        p3_mode=5,
        p4_backend="bitblas",
        p4_p3_aligned=True,
    ),
}


class ForwardCUDAGraph:
    """Fixed-address forward-only graph matching the A0 timing boundary."""

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        output: torch.Tensor,
        capture_wall_ms: float,
        allocated_bytes_delta: int,
    ):
        self.graph = graph
        self.output = output
        self.capture_wall_ms = capture_wall_ms
        self.allocated_bytes_delta = allocated_bytes_delta

    @classmethod
    @torch.inference_mode()
    def capture(
        cls,
        model: torch.nn.Module,
        image: torch.Tensor,
        warmup: int,
    ) -> "ForwardCUDAGraph":
        current = torch.cuda.current_stream(image.device)
        warmup_stream = torch.cuda.Stream(device=image.device)
        warmup_stream.wait_stream(current)
        with torch.cuda.stream(warmup_stream):
            for _ in range(warmup):
                model(image)
        current.wait_stream(warmup_stream)
        torch.cuda.synchronize(image.device)

        before = torch.cuda.memory_allocated(image.device)
        graph = torch.cuda.CUDAGraph()
        started = time.perf_counter_ns()
        with torch.cuda.graph(graph):
            output = model(image)
        torch.cuda.synchronize(image.device)
        capture_wall_ms = (time.perf_counter_ns() - started) / 1e6
        allocated_delta = torch.cuda.memory_allocated(image.device) - before
        graph.replay()
        torch.cuda.synchronize(image.device)
        return cls(graph, output, capture_wall_ms, allocated_delta)

    def replay(self) -> None:
        self.graph.replay()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--stage", choices=tuple(STAGES) + ("a7",))
    parser.add_argument("--a7-source", choices=("a4", "a5", "a6"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--p1-rounds", type=int, default=300)
    parser.add_argument("--release-processes", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--stabilize-ms",
        type=int,
        default=1000,
        help="Minimum synchronized GPU warmup time before each timing series.",
    )
    parser.add_argument("--profile-replays", type=int, default=20)
    parser.add_argument("--correctness-cases", type=int, default=3)
    parser.add_argument("--accuracy-limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--p3-mode",
        type=int,
        choices=range(0, 6),
        help="Override the cumulative P3 optimization mode for ablation.",
    )
    parser.add_argument(
        "--p5-proj-mode",
        type=int,
        choices=(0, *range(2, 8)),
        help="Override P5 Projection mode (0 keeps the faster P1 path).",
    )
    parser.add_argument(
        "--p5-fc2-mode",
        type=int,
        choices=range(2, 6),
        help="Override the P5 FC2 K128 pipeline mode.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed A0-A6 stage JSON files in --all mode.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def apply_stage_environment(stage: Stage) -> None:
    values = {
        "BGEMM_QANN_W4A4_FUSE_OUTER": stage.outer_fusion,
        "BGEMM_QANN_W4A4_PIPELINE_PACK": stage.pipeline_pack,
        "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN": stage.native_int4_attention,
        "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK": stage.attention_output_pack,
        "BGEMM_QANN_W4A4_SINGLE_KERNEL": stage.single_kernel,
        "BGEMM_QANN_W4A4_P2_M32N64": stage.p2_m32n64,
        "BGEMM_QANN_W4A4_P5_ORIN_M32N64": stage.p5_orin_m32n64,
    }
    for name, enabled in values.items():
        os.environ[name] = "1" if enabled else "0"
    os.environ["BGEMM_QANN_W4A4_P3_MODE"] = str(stage.p3_mode)
    os.environ["BGEMM_QANN_W4A4_P5_PROJ_MODE"] = str(
        stage.p5_proj_mode
    )
    os.environ["BGEMM_QANN_W4A4_P5_FC2_MODE"] = str(stage.p5_fc2_mode)
    os.environ["BGEMM_QANN_P4_P3_ALIGNED"] = (
        "1" if stage.p4_p3_aligned else "0"
    )
    if stage.p4_backend:
        os.environ["BGEMM_QANN_P4_BACKEND"] = stage.p4_backend
    else:
        os.environ.pop("BGEMM_QANN_P4_BACKEND", None)


def load_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    return (
        evaluation.load_quantized_checkpoint(checkpoint)
        .eval()
        .to(device)
        .half()
    )


def build_w4a4(
    checkpoint: Path,
    device: torch.device,
    stage: Stage,
) -> torch.nn.Module:
    apply_stage_environment(stage)
    model = load_model(checkpoint, device)
    convert_qann_to_w4a4_(model)
    return model


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(samples: list[float]) -> dict[str, object]:
    return {
        "rounds": len(samples),
        "median_ms": statistics.median(samples),
        "p10_ms": percentile(samples, 0.10),
        "p90_ms": percentile(samples, 0.90),
        "minimum_ms": min(samples),
        "maximum_ms": max(samples),
        "mean_ms": statistics.fmean(samples),
        "stdev_ms": statistics.pstdev(samples),
        "cv_percent": (
            100.0 * statistics.pstdev(samples) / statistics.fmean(samples)
        ),
        "samples_ms": samples,
    }


def timed_calls(
    function: Callable[[], object],
    rounds: int,
    warmup: int,
    stabilize_ms: int,
) -> dict[str, object]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    stabilize_started = time.perf_counter()
    while (time.perf_counter() - stabilize_started) * 1000.0 < stabilize_ms:
        for _ in range(100):
            function()
        torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return summarize(samples)


def compare_outputs(
    reference: torch.Tensor,
    candidate: torch.Tensor,
) -> dict[str, object]:
    difference = (reference.float() - candidate.float()).abs()
    return {
        "finite": bool(torch.isfinite(candidate).all().item()),
        "bit_exact": bool(torch.equal(reference, candidate)),
        "max_abs_logit_difference": float(difference.max().item()),
        "mean_abs_logit_difference": float(difference.mean().item()),
        "top1_equal": bool(
            torch.equal(reference.argmax(1), candidate.argmax(1))
        ),
        "reference_top1": reference.argmax(1).tolist(),
        "candidate_top1": candidate.argmax(1).tolist(),
    }


@torch.inference_mode()
def validate_w4a4_stage(
    candidate: torch.nn.Module,
    checkpoint: Path,
    device: torch.device,
    cases: int,
    seed: int,
) -> dict[str, object]:
    reference_stage = replace(
        STAGES["a1"],
        description="canonical unfused W4A4 semantic reference",
    )
    candidate_backend = os.environ.get("BGEMM_QANN_P4_BACKEND")
    candidate_p3_aligned = os.environ.get(
        "BGEMM_QANN_P4_P3_ALIGNED", "0"
    )
    os.environ.pop("BGEMM_QANN_P4_BACKEND", None)
    reference = build_w4a4(checkpoint, device, reference_stage)
    generator = torch.Generator().manual_seed(seed + 991)
    results = []
    for _ in range(cases):
        image = torch.randn(
            (1, 3, 224, 224),
            generator=generator,
            dtype=torch.float16,
        ).to(device)
        os.environ.pop("BGEMM_QANN_P4_BACKEND", None)
        expected = reference(image).clone()
        if candidate_backend is not None:
            os.environ["BGEMM_QANN_P4_BACKEND"] = candidate_backend
            os.environ["BGEMM_QANN_P4_P3_ALIGNED"] = candidate_p3_aligned
        actual = candidate(image).clone()
        results.append(compare_outputs(expected, actual))
    del reference
    if candidate_backend is not None:
        os.environ["BGEMM_QANN_P4_BACKEND"] = candidate_backend
        os.environ["BGEMM_QANN_P4_P3_ALIGNED"] = candidate_p3_aligned
    torch.cuda.empty_cache()
    return {
        "cases": results,
        "all_finite": all(bool(row["finite"]) for row in results),
        "all_bit_exact": all(bool(row["bit_exact"]) for row in results),
        "all_top1_equal": all(bool(row["top1_equal"]) for row in results),
    }


def w4a4_inventory(model: torch.nn.Module) -> dict[str, object]:
    linears = [
        module for module in model.modules() if isinstance(module, W4A4Linear)
    ]
    attentions = [
        module
        for module in model.modules()
        if isinstance(module, W4A4Attention)
    ]
    pipeline_producers = sum(
        module._next_linear is not None for module in linears
    )
    prepacked_consumers = sum(
        bool(module._consume_prepacked) for module in linears
    )
    return {
        "w4a4_linears": len(linears),
        "pipeline_producers": pipeline_producers,
        "prepacked_consumers": prepacked_consumers,
        "standalone_linear_input_packs_expected": (
            len(linears) - prepacked_consumers
        ),
        "native_int4_attention_layers": sum(
            bool(module.native_int4) for module in attentions
        ),
        "attention_output_pack_layers": sum(
            bool(module.attention_output_pack) for module in attentions
        ),
    }


def kernel_category(name: str) -> str:
    lower = name.lower()
    if "cutlass" in lower and "gemm" in lower:
        return "p4_cutlass_w4a4_gemm"
    if "atom_s4_gemm" in lower:
        return "p4_atom_w4a4_gemm"
    if lower.startswith("matmul_m") and "i4xi4" in lower:
        return "p4_bitblas_w4a4_gemm"
    if "attention_qk_epilogue" in lower or "attention_av_epilogue" in lower:
        return "p4_attention_epilogue"
    if "pack_fp16" in lower or "attention_pack_qkv" in lower:
        return "p4_pack"
    if "qann_fp16_epilogue" in lower:
        return "p4_linear_epilogue"
    if "qann_fp16_pipeline_epilogue" in lower:
        return "p4_linear_pipeline_tail"
    if "w4a4_linear_p3_m32n64" in lower:
        return "p3_m32n64_linear"
    if "w4a4_linear_p2_m32n64" in lower:
        return "p2_m32n64_linear"
    if "w4a4_linear_pipeline" in lower:
        return "w4a4_pipeline_linear"
    if "w4a4_linear_kernel" in lower or "w4a4_pack_linear" in lower:
        return "w4a4_other_linear"
    if "quantize_pack_s4" in lower:
        return "w4a4_standalone_pack"
    if "qann_int4_attention" in lower or "qann_pack_qkv" in lower:
        return "native_int4_attention"
    if "bmm" in lower:
        return "dense_attention"
    if "convol" in lower or "fprop" in lower:
        return "patch_embedding"
    if "gemv" in lower or "addmm" in lower:
        return "classifier"
    return "pointwise_or_other"


def is_kernel_event(name: str) -> bool:
    return not (
        name == "Torch-Compiled Region"
        or name.startswith("aten::")
        or name.startswith("cuda")
    )


def profile_calls(
    function: Callable[[], object],
    replays: int,
) -> dict[str, object]:
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        for _ in range(replays):
            function()
        torch.cuda.synchronize()
    rows = []
    for event in profiler.key_averages():
        device_us = float(
            getattr(
                event,
                "self_device_time_total",
                getattr(event, "self_cuda_time_total", 0.0),
            )
        )
        if device_us <= 0.0 or not is_kernel_event(event.key):
            continue
        rows.append(
            {
                "kernel": event.key,
                "calls_per_replay": event.count / replays,
                "device_us_per_replay": device_us / replays,
                "category": kernel_category(event.key),
            }
        )
    rows.sort(key=lambda row: row["device_us_per_replay"], reverse=True)
    categories: dict[str, dict[str, float]] = {}
    for row in rows:
        category = categories.setdefault(
            str(row["category"]),
            {"device_us_per_replay": 0.0, "calls_per_replay": 0.0},
        )
        category["device_us_per_replay"] += float(
            row["device_us_per_replay"]
        )
        category["calls_per_replay"] += float(row["calls_per_replay"])
    return {
        "replays": replays,
        "kernel_device_us_per_replay": sum(
            float(row["device_us_per_replay"]) for row in rows
        ),
        "kernel_calls_per_replay": sum(
            float(row["calls_per_replay"]) for row in rows
        ),
        "categories": categories,
        "kernels": rows,
    }


@torch.inference_mode()
def evaluate_p1_accuracy(
    candidate: torch.nn.Module,
    checkpoint: Path,
    data: Path,
    limit: int,
    workers: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    reference = build_w4a4(checkpoint, device, STAGES["a1"])
    dataset, indices = evaluation.build_dataset(data, limit, seed)
    loader = evaluation.make_loader(dataset, 1, workers, device)
    example = torch.zeros(
        (1, 3, 224, 224), dtype=torch.float16, device=device
    )
    candidate_graph = QANNCUDAGraph.capture(
        candidate, example, warmup_requests=20
    )
    reference_limit = min(1000, len(dataset))
    totals = {
        "p1_top1": 0,
        "p1_top5": 0,
        "reference_p1_prediction_equal": 0,
        "reference_p1_bit_exact": 0,
        "reference_checked_images": 0,
        "samples": 0,
    }
    for images, targets in loader:
        images = images.to(device, non_blocking=True).half()
        targets = targets.to(device, non_blocking=True)
        candidate_logits, _ = candidate_graph.replay(images)
        top1, top5 = evaluation.correct_counts(
            candidate_logits.float(), targets
        )
        totals["p1_top1"] += top1
        totals["p1_top5"] += top5
        if totals["samples"] < reference_limit:
            reference_logits = reference(images)
            totals["reference_p1_prediction_equal"] += int(
                (
                    reference_logits.argmax(1)
                    == candidate_logits.argmax(1)
                ).sum().item()
            )
            totals["reference_p1_bit_exact"] += int(
                torch.equal(reference_logits, candidate_logits)
            )
            totals["reference_checked_images"] += targets.numel()
        totals["samples"] += targets.numel()
        if totals["samples"] % 1000 == 0:
            print(
                f"accuracy {totals['samples']}/{len(dataset)} "
                f"P1={100 * totals['p1_top1'] / totals['samples']:.2f}%",
                flush=True,
            )
    samples = totals["samples"]
    return {
        "samples": samples,
        "selected_indices": indices,
        "p1_top1": 100.0 * totals["p1_top1"] / samples,
        "p1_top5": 100.0 * totals["p1_top5"] / samples,
        "reference_checked_images": totals["reference_checked_images"],
        "reference_p1_prediction_agreement_percent": (
            100.0
            * totals["reference_p1_prediction_equal"]
            / totals["reference_checked_images"]
        ),
        "reference_p1_bit_exact_images": totals[
            "reference_p1_bit_exact"
        ],
        "reference_p1_all_checked_images_bit_exact": (
            totals["reference_p1_bit_exact"]
            == totals["reference_checked_images"]
        ),
        "execution": "fixed-batch-1 QANNCUDAGraph",
    }


def environment(device: torch.device) -> dict[str, object]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
    }


def stage_from_args(args: argparse.Namespace) -> Stage:
    if args.stage != "a7":
        assert args.stage is not None
        stage = STAGES[args.stage]
        if args.p3_mode is not None:
            if stage.name not in ("p2", "p3", "p5"):
                raise ValueError("--p3-mode requires --stage p2, p3, or p5")
            stage = replace(stage, p3_mode=args.p3_mode)
        if args.p5_proj_mode is not None or args.p5_fc2_mode is not None:
            if stage.name != "p5":
                raise ValueError("P5 mode overrides require --stage p5")
            stage = replace(
                stage,
                p5_proj_mode=(
                    args.p5_proj_mode
                    if args.p5_proj_mode is not None
                    else stage.p5_proj_mode
                ),
                p5_fc2_mode=(
                    args.p5_fc2_mode
                    if args.p5_fc2_mode is not None
                    else stage.p5_fc2_mode
                ),
            )
        return stage
    if args.a7_source is None:
        raise ValueError("--stage a7 requires --a7-source")
    source = STAGES[args.a7_source]
    return replace(
        source,
        name="a7",
        description=f"best validated combination selected from {args.a7_source}",
    )


def run_stage(args: argparse.Namespace) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.rounds <= 0 or args.warmup <= 0 or args.profile_replays <= 0:
        raise ValueError("rounds, warmup, and profile-replays must be positive")
    if args.stabilize_ms < 0:
        raise ValueError("stabilize-ms must be non-negative")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    stage = stage_from_args(args)
    apply_stage_environment(stage)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    image = torch.randn(
        (1, 3, 224, 224), device=device, dtype=torch.float16
    )

    graph: Optional[ForwardCUDAGraph] = None
    inventory = None
    if stage.runtime == "torch_compile":
        model = load_model(checkpoint, device)
        eager_output = model(image).clone()
        callable_model = torch.compile(model, mode="max-autotune")
        with torch.no_grad():
            compiled_output = callable_model(image).clone()
        correctness = {
            "compile_vs_eager": compare_outputs(
                eager_output, compiled_output
            )
        }
        function = lambda: callable_model(image)
        output = compiled_output
    else:
        load_qann_w4a4_extension()
        model = build_w4a4(checkpoint, device, stage)
        with torch.inference_mode():
            output = model(image).clone()
        correctness = {
            "candidate_vs_canonical_w4a4": validate_w4a4_stage(
                model,
                checkpoint,
                device,
                args.correctness_cases,
                args.seed,
            )
        }
        # Validation builds an A1 reference and therefore changes the
        # process-wide ablation environment. Restore the candidate before
        # warmup/capture so dynamic CUDA dispatch selects the intended stage.
        apply_stage_environment(stage)
        inventory = w4a4_inventory(model)
        if stage.runtime == "direct_cuda_graph":
            graph = ForwardCUDAGraph.capture(model, image, args.warmup)
            graph_output = graph.output.clone()
            correctness["direct_graph_vs_eager_candidate"] = (
                compare_outputs(output, graph_output)
            )
            function = graph.replay
            output = graph_output
        else:
            function = lambda: model(image)

    timing_rounds = args.p1_rounds if stage.name == "a7" else args.rounds
    execution_context = (
        torch.no_grad
        if stage.runtime == "torch_compile"
        else torch.inference_mode
    )
    with execution_context():
        timing = timed_calls(
            function, timing_rounds, args.warmup, args.stabilize_ms
        )
        allocated_before = torch.cuda.memory_allocated(device)
        function()
        torch.cuda.synchronize(device)
        replay_allocation_delta = (
            torch.cuda.memory_allocated(device) - allocated_before
        )
        kernel_profile = profile_calls(function, args.profile_replays)

    deploy_graph = None
    deploy_timing = None
    deploy_correctness = None
    if stage.name == "a7":
        deploy_graph = QANNCUDAGraph.capture(
            model, image, warmup_requests=args.warmup
        )
        with torch.inference_mode():
            deploy_graph.replay()
            torch.cuda.synchronize(device)
        deploy_correctness = compare_outputs(output, deploy_graph.logits)
        with torch.inference_mode():
            deploy_timing = timed_calls(
                deploy_graph.replay,
                timing_rounds,
                args.warmup,
                args.stabilize_ms,
            )

    accuracy = None
    if args.accuracy_limit:
        accuracy = evaluate_p1_accuracy(
            model,
            checkpoint,
            args.data,
            args.accuracy_limit,
            args.workers,
            device,
            args.seed,
        )

    payload = {
        "schema_version": 1,
        "experiment": "qann_a0_a7_p1_ablation",
        "stage": asdict(stage),
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "timing_boundary": (
            "fixed resident GPU input -> logits; CUDA events; "
            "no ingress copy; no argmax"
        ),
        "timing": timing,
        "replay_allocation_bytes_delta": replay_allocation_delta,
        "output_finite": bool(torch.isfinite(output).all().item()),
        "correctness": correctness,
        "inventory": inventory,
        "profile": kernel_profile,
        "forward_graph": (
            {
                "capture_wall_ms": graph.capture_wall_ms,
                "graph_pool_allocated_bytes": graph.allocated_bytes_delta,
            }
            if graph is not None
            else None
        ),
        "deploy_boundary": (
            {
                "timing_boundary": (
                    "graph-contained D2D ingress -> model -> logits -> argmax"
                ),
                "timing": deploy_timing,
                "correctness": deploy_correctness,
                "contract": deploy_graph.contract.to_dict(),
            }
            if deploy_graph is not None
            else None
        ),
        "accuracy": accuracy,
        "environment": environment(device),
    }
    output_path = args.output
    if output_path is None:
        output_path = args.output_dir / f"{stage.name}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"{stage.name}: median={timing['median_ms']:.6f} ms "
        f"kernels={kernel_profile['kernel_calls_per_replay']:.0f} "
        f"alloc_delta={replay_allocation_delta} -> {output_path}",
        flush=True,
    )
    return payload


def child_command(
    args: argparse.Namespace,
    stage: str,
    output: Path,
    *,
    a7_source: Optional[str] = None,
    accuracy_limit: int = 0,
    rounds_override: Optional[int] = None,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--checkpoint",
        str(args.checkpoint),
        "--data",
        str(args.data),
        "--device",
        args.device,
        "--rounds",
        str(args.rounds if rounds_override is None else rounds_override),
        "--p1-rounds",
        str(args.p1_rounds),
        "--warmup",
        str(args.warmup),
        "--stabilize-ms",
        str(args.stabilize_ms),
        "--profile-replays",
        str(args.profile_replays),
        "--correctness-cases",
        str(args.correctness_cases),
        "--accuracy-limit",
        str(accuracy_limit),
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
        "--output",
        str(output),
    ]
    if a7_source is not None:
        command.extend(["--a7-source", a7_source])
    return command


def stage_is_exact(payload: dict[str, object]) -> bool:
    correctness = payload["correctness"]
    candidate = correctness.get("candidate_vs_canonical_w4a4")
    graph = correctness.get("direct_graph_vs_eager_candidate")
    return bool(
        candidate
        and candidate["all_bit_exact"]
        and (graph is None or graph["bit_exact"])
        and payload["output_finite"]
    )


def run_all(args: argparse.Namespace) -> dict[str, object]:
    if args.release_processes <= 0:
        raise ValueError("--release-processes must be positive")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for stage in ("a0", "a1", "a2", "a3", "a4", "a5", "a6"):
        output = output_dir / f"{stage}.json"
        if not (args.resume and output.is_file()):
            subprocess.run(
                child_command(args, stage, output),
                check=True,
                cwd=ROOT_DIR,
            )
        payloads[stage] = json.loads(output.read_text())

    candidates = [
        stage
        for stage in ("a4", "a5", "a6")
        if stage_is_exact(payloads[stage])
    ]
    if not candidates:
        raise RuntimeError("no exact direct-Graph candidate passed A4-A6")
    selected = min(
        candidates,
        key=lambda name: payloads[name]["timing"]["median_ms"],
    )
    release_a0 = []
    release_a7 = []
    for process_index in range(1, args.release_processes + 1):
        a0_output = output_dir / f"release_a0_run{process_index}.json"
        a7_output = output_dir / f"release_a7_run{process_index}.json"
        if not (args.resume and a0_output.is_file()):
            subprocess.run(
                child_command(
                    args,
                    "a0",
                    a0_output,
                    rounds_override=args.p1_rounds,
                ),
                check=True,
                cwd=ROOT_DIR,
            )
        if not (args.resume and a7_output.is_file()):
            subprocess.run(
                child_command(
                    args,
                    "a7",
                    a7_output,
                    a7_source=selected,
                    accuracy_limit=(
                        args.accuracy_limit if process_index == 1 else 0
                    ),
                ),
                check=True,
                cwd=ROOT_DIR,
            )
        release_a0.append(json.loads(a0_output.read_text()))
        release_a7.append(json.loads(a7_output.read_text()))
    payloads["a7"] = min(
        release_a7,
        key=lambda payload: abs(
            float(payload["timing"]["median_ms"])
            - statistics.median(
                float(run["timing"]["median_ms"]) for run in release_a7
            )
        ),
    )

    a0_medians = [
        float(payload["timing"]["median_ms"]) for payload in release_a0
    ]
    p1_medians = [
        float(payload["timing"]["median_ms"]) for payload in release_a7
    ]
    a0_ms = statistics.median(a0_medians)
    p1_ms = statistics.median(p1_medians)
    paired_speedups = [
        a0_value / p1_value
        for a0_value, p1_value in zip(a0_medians, p1_medians)
    ]
    paired_speedup_median = statistics.median(paired_speedups)
    paired_speedup_cv_percent = (
        100.0
        * statistics.pstdev(paired_speedups)
        / statistics.fmean(paired_speedups)
    )
    p1_faster = p1_ms < a0_ms
    all_p1_exact = all(stage_is_exact(payload) for payload in release_a7)
    release_runs_path = output_dir / "p1_release_runs.json"
    release_runs_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "selected_source": selected,
                "processes": args.release_processes,
                "a0_medians_ms": a0_medians,
                "p1_medians_ms": p1_medians,
                "a0_median_of_process_medians_ms": a0_ms,
                "p1_median_of_process_medians_ms": p1_ms,
                "paired_speedups": paired_speedups,
                "paired_speedup_median": paired_speedup_median,
                "paired_speedup_cv_percent": paired_speedup_cv_percent,
                "all_p1_runs_exact": all_p1_exact,
            },
            indent=2,
        )
        + "\n"
    )
    summary = {
        "schema_version": 1,
        "experiment": "qann_p1_release_summary",
        "selected_source": selected,
        "a0_fp16_compile_median_ms": a0_ms,
        "p1_forward_median_ms": p1_ms,
        "p1_speedup_over_a0": a0_ms / p1_ms,
        "paired_speedups": paired_speedups,
        "paired_speedup_median": paired_speedup_median,
        "paired_speedup_cv_percent": paired_speedup_cv_percent,
        "p1_latency_reduction_percent": 100.0 * (1.0 - p1_ms / a0_ms),
        "p1_faster_than_fp16_compile": p1_faster,
        "p1_release_pass": bool(p1_faster and all_p1_exact),
        "stage_results": {
            name: {
                "description": payload["stage"]["description"],
                "runtime": payload["stage"]["runtime"],
                "median_ms": (
                    p1_ms
                    if name == "a7"
                    else payload["timing"]["median_ms"]
                ),
                "kernel_calls_per_replay": payload["profile"][
                    "kernel_calls_per_replay"
                ],
                "exact": (
                    None if name == "a0" else stage_is_exact(payload)
                ),
            }
            for name, payload in payloads.items()
        },
        "artifacts": {
            name: str(
                release_runs_path
                if name == "a7"
                else output_dir / f"{name}.json"
            )
            for name in payloads
        },
        "release_validation": {
            "processes": args.release_processes,
            "a0_medians_ms": a0_medians,
            "p1_medians_ms": p1_medians,
            "paired_speedups": paired_speedups,
            "paired_speedup_median": paired_speedup_median,
            "paired_speedup_cv_percent": paired_speedup_cv_percent,
            "all_p1_runs_exact": all_p1_exact,
            "artifact": str(release_runs_path),
            "a0_run_artifacts": [
                str(output_dir / f"release_a0_run{index}.json")
                for index in range(1, args.release_processes + 1)
            ],
            "p1_run_artifacts": [
                str(output_dir / f"release_a7_run{index}.json")
                for index in range(1, args.release_processes + 1)
            ],
        },
    }
    summary_path = output_dir / "p1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"P1 selected={selected} median={p1_ms:.6f} ms "
        f"A0={a0_ms:.6f} ms speedup={a0_ms / p1_ms:.3f}x "
        f"release_pass={summary['p1_release_pass']} -> {summary_path}",
        flush=True,
    )
    return summary


def main() -> int:
    args = parse_args()
    if args.stage is not None:
        run_stage(args)
    else:
        run_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
