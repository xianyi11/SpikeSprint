#!/usr/bin/env python3
"""Benchmark dense QANN and fixed-horizon SNN with matched CUDA Graph bounds.

Every timed replay contains exactly one CUDA-device ingress copy, model
execution, and device argmax. SNN replay additionally contains all recurrent
resets, T statically unrolled steps, and cumulative logits. Dataset loading,
fixed-ingress population, and graph capture are excluded from request latency.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import (  # noqa: E402
    FixedHorizonCUDAGraph,
    QANNCUDAGraph,
    fixed_horizon_forward,
    install_capture_safe_stbif_,
    qann_forward,
)
from deploy_runtime import DeployRuntime  # noqa: E402


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w5-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
)
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/cuda_graph_inference/w5-qann-snn-t1-t4-cuda-graph.json"
)
BACKENDS = ("snn_bitpack", "snn_sparse_bitpack")
VALIDATION_SEQUENCE = (0, 1, 0, 2, 1)
SOURCE_SUFFIXES = {".py", ".cpp", ".cu", ".cuh", ".h", ".hpp"}
SOURCE_EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "build",
    "results",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--weight-bits",
        type=int,
        choices=(0, 4, 5),
        default=0,
        help="0 infers W4/W5 from the compact checkpoint",
    )
    parser.add_argument(
        "--bitpack-backend",
        choices=("auto", "native_w4a2", "native_w5a2"),
        default="auto",
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS)
    )
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument(
        "--native-dyht-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-aa-output-pack",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-w4-fc1-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-w4-proj-residual-dyht-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-fc2-exact-sparse-t4",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("CUDA Graph benchmark requires a CUDA --device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA Graph benchmark requires CUDA")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.samples < 3:
        raise ValueError("the A/B/A/C/B validation requires at least 3 samples")
    if args.warmup <= 0:
        raise ValueError("warmup must be positive")
    if args.repeats < 5:
        raise ValueError("formal graph evidence requires at least 5 repeats")
    if args.realization_steps <= 0:
        raise ValueError("realization-steps must be positive")
    if len(set(args.backends)) != len(args.backends):
        raise ValueError("backends must not contain duplicates")
    if not args.horizons or any(value <= 0 for value in args.horizons):
        raise ValueError("horizons must contain positive integers")
    if max(args.horizons) > args.model_timesteps:
        raise ValueError("every horizon must be <= model-timesteps")
    if args.model_timesteps < args.realization_steps:
        raise ValueError("model-timesteps must be >= realization-steps")


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_snapshot() -> dict[str, Any]:
    sources = []
    for path in sorted(REPO_DIR.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        relative = path.relative_to(REPO_DIR)
        if any(part in SOURCE_EXCLUDED_PARTS for part in relative.parts):
            continue
        sources.append((str(relative), sha256_file(path)))
    combined = hashlib.sha256()
    for relative, digest in sources:
        combined.update(relative.encode())
        combined.update(b"\0")
        combined.update(digest.encode())
        combined.update(b"\n")
    return {
        "algorithm": "sha256",
        "scope": "all_repo_py_cpp_cuda_headers_excluding_build_results_caches",
        "file_count": len(sources),
        "combined_sha256": combined.hexdigest(),
        "files": {relative: digest for relative, digest in sources},
    }


def source_snapshots_match(start: dict[str, Any], end: dict[str, Any]) -> bool:
    return (
        start.get("combined_sha256") == end.get("combined_sha256")
        and start.get("file_count") == end.get("file_count")
        and start.get("files") == end.get("files")
    )


def cross_backend_checks_pass(checks: dict[str, dict[str, Any]]) -> bool:
    return all(bool(check.get("bitwise_exact")) for check in checks.values())


def git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_DIR,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot summarize an empty sample")
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "samples": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p10_ms": percentile(values, 0.10),
        "p90_ms": percentile(values, 0.90),
        "min_ms": min(values),
        "max_ms": max(values),
        "stdev_ms": statistics.pstdev(values),
    }


def load_samples(
    data_path: Path, count: int, seed: int, device: torch.device
) -> tuple[list[dict[str, Any]], list[int]]:
    dataset, source_indices = evaluation.build_dataset(data_path, count, seed)
    samples = []
    for position in range(len(dataset)):
        image, target = dataset[position]
        images = image.unsqueeze(0).contiguous().to(device)
        samples.append(
            {
                "position": position,
                "source_index": int(source_indices[position]),
                "target": int(target),
                "images": images,
            }
        )
    torch.cuda.synchronize(device)
    return samples, [int(value) for value in source_indices]


def make_snn(
    qann: torch.nn.Module,
    backend: str,
    args: argparse.Namespace,
    device: torch.device,
    *,
    role: str,
) -> tuple[DeployRuntime, torch.nn.Module]:
    requested_native_dyht_stbif = getattr(
        args, "native_dyht_stbif", None
    )
    requested_native_aa_output_pack = getattr(
        args, "native_aa_output_pack", False
    )
    requested_native_w4_fc1_stbif = getattr(
        args, "native_w4_fc1_stbif", False
    )
    requested_native_w4_proj_residual_dyht_stbif = getattr(
        args, "native_w4_proj_residual_dyht_stbif", False
    )
    requested_native_fc2_exact_sparse_t4 = bool(
        getattr(args, "native_fc2_exact_sparse_t4", False)
    ) and backend == "snn_sparse_bitpack"
    runtime = DeployRuntime(
        backend,
        bitpack_backend=args.bitpack_backend,
        validate_native_inputs=False,
        collect_native_sparse_stats=False,
        # "never" is the measured default (env-flip A/B/A/B 2026-07-24): the
        # sign-aware fine FC2 path only pays when (M16,K256) fragments are
        # actually empty, and on the ImageNet reset contract they are 98.6%
        # occupied at 2.14% element density, so the fine kernel forfeits the
        # dense kernel's 8-way M16 weight reuse for skips that never fire.
        # Dense FC2 + no fine-flag emission won -80 us/T4 and -120 us/T8;
        # sign_aware stays reachable via BGEMM_AW_SPARSE_POLICY for streaming
        # DiffEncode inputs, where 53% of fragments do go empty.
        native_aw_sparse_policy=os.environ.get(
            "BGEMM_AW_SPARSE_POLICY", "never"
        ),
        native_aa_mode="imma",
        native_stbif_pack=True,
        native_dyht_stbif=requested_native_dyht_stbif,
        native_aa_output_pack=bool(requested_native_aa_output_pack),
        native_w4_fc1_stbif=bool(requested_native_w4_fc1_stbif),
        native_w4_proj_residual_dyht_stbif=bool(
            requested_native_w4_proj_residual_dyht_stbif
        ),
        native_fc2_exact_sparse_t4=requested_native_fc2_exact_sparse_t4,
        native_qkv_stbif=True,
    )
    snn = evaluation.SNNQViT(
        qann,
        timesteps=args.model_timesteps,
        realization_steps=args.realization_steps,
        encoding="analog",
        runtime=runtime,
        name=f"cuda_graph_{backend}_{role}",
    ).to(device).eval()
    validate_final_backend(
        runtime,
        backend,
        args.bitpack_backend,
        expected_native_dyht_stbif=(
            False
            if requested_native_dyht_stbif is None
            else bool(requested_native_dyht_stbif)
        ),
        expected_native_aa_output_pack=bool(
            requested_native_aa_output_pack
        ),
        expected_native_w4_fc1_stbif=bool(
            requested_native_w4_fc1_stbif
        ),
        expected_native_w4_proj_residual_dyht_stbif=bool(
            requested_native_w4_proj_residual_dyht_stbif
        ),
        expected_native_fc2_exact_sparse_t4=(
            requested_native_fc2_exact_sparse_t4
        ),
    )
    return runtime, snn


def validate_final_backend(
    runtime: DeployRuntime,
    backend: str,
    bitpack_backend: str,
    *,
    expected_native_dyht_stbif: bool = False,
    expected_native_aa_output_pack: bool = False,
    expected_native_w4_fc1_stbif: bool = False,
    expected_native_w4_proj_residual_dyht_stbif: bool = False,
    expected_native_fc2_exact_sparse_t4: bool = False,
) -> None:
    expected_sparse = backend == "snn_sparse_bitpack"
    checks = {
        "variant": runtime.variant_name == backend,
        "bitpack": bool(runtime.spec.bitpack),
        "sparsity": bool(runtime.spec.sparsity) == expected_sparse,
        "native_wna2": runtime.bitpack_backend == bitpack_backend,
        "native_stbif_pack": bool(runtime.native_stbif_pack),
        "native_dyht_stbif": (
            bool(runtime.native_dyht_stbif)
            == expected_native_dyht_stbif
        ),
        "native_aa_output_pack": (
            bool(runtime.native_aa_output_pack)
            == expected_native_aa_output_pack
        ),
        "native_w4_fc1_stbif": (
            bool(runtime.native_w4_fc1_stbif)
            == expected_native_w4_fc1_stbif
        ),
        "native_w4_proj_residual_dyht_stbif": (
            bool(runtime.native_w4_proj_residual_dyht_stbif)
            == expected_native_w4_proj_residual_dyht_stbif
        ),
        "native_fc2_exact_sparse_t4": (
            bool(runtime.native_fc2_exact_sparse_t4)
            == expected_native_fc2_exact_sparse_t4
        ),
        "native_qkv_stbif": bool(runtime.native_qkv_stbif),
        "native_aa_imma": runtime.native_aa_mode == "imma",
        "no_sync_sparse_stats": not runtime.collect_native_sparse_stats,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"invalid final backend {backend}: {failed}")


@torch.inference_mode()
def collect_eager_outputs(
    snn: torch.nn.Module,
    samples: list[dict[str, Any]],
    horizon: int,
) -> list[torch.Tensor]:
    outputs = []
    for sample in samples:
        images = sample["images"]
        logits, _prediction = fixed_horizon_forward(
            snn, images, torch.zeros_like(images), horizon
        )
        outputs.append(logits.detach().cpu())
    torch.cuda.synchronize(samples[0]["images"].device)
    return outputs


@torch.inference_mode()
def collect_qann_eager_outputs(
    qann: torch.nn.Module,
    samples: list[dict[str, Any]],
) -> list[torch.Tensor]:
    outputs = []
    for sample in samples:
        logits, _prediction = qann_forward(qann, sample["images"])
        outputs.append(logits.detach().cpu())
    torch.cuda.synchronize(samples[0]["images"].device)
    return outputs


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def bitwise_compare(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {
            "bitwise_exact": False,
            "shape_dtype_match": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "actual_dtype": str(actual.dtype),
            "expected_dtype": str(expected.dtype),
        }
    actual_cpu = actual.detach().cpu().contiguous()
    expected_cpu = expected.detach().cpu().contiguous()
    actual_bytes = actual_cpu.view(torch.uint8).reshape(-1)
    expected_bytes = expected_cpu.view(torch.uint8).reshape(-1)
    byte_difference = actual_bytes.ne(expected_bytes)
    mismatched_bytes = int(byte_difference.count_nonzero().item())
    mismatched_elements = 0
    max_abs = 0.0
    if actual_cpu.is_floating_point():
        element_difference = actual_cpu.view(torch.int32).ne(
            expected_cpu.view(torch.int32)
        )
        mismatched_elements = int(element_difference.count_nonzero().item())
        max_abs = float((actual_cpu - expected_cpu).abs().max().item())
    else:
        mismatched_elements = int(actual_cpu.ne(expected_cpu).count_nonzero().item())
        if actual_cpu.numel():
            max_abs = float(
                (actual_cpu.to(torch.int64) - expected_cpu.to(torch.int64))
                .abs()
                .max()
                .item()
            )
    return {
        "bitwise_exact": mismatched_bytes == 0,
        "shape_dtype_match": True,
        "elements": actual_cpu.numel(),
        "bytes": actual_bytes.numel(),
        "mismatched_elements": mismatched_elements,
        "mismatched_bytes": mismatched_bytes,
        "max_abs_diff": max_abs,
        "actual_sha256": tensor_sha256(actual_cpu),
        "expected_sha256": tensor_sha256(expected_cpu),
    }


def compare_output_lists(
    actual: list[torch.Tensor], expected: list[torch.Tensor]
) -> dict[str, Any]:
    if len(actual) != len(expected):
        raise ValueError("output cohorts have different lengths")
    records = [
        bitwise_compare(observed, reference)
        for observed, reference in zip(actual, expected)
    ]
    return {
        "samples": len(records),
        "bitwise_exact": bool(records)
        and all(record["bitwise_exact"] for record in records),
        "mismatched_elements": sum(
            int(record.get("mismatched_elements", 0)) for record in records
        ),
        "mismatched_bytes": sum(
            int(record.get("mismatched_bytes", 0)) for record in records
        ),
        "max_abs_diff": max(
            (float(record.get("max_abs_diff", 0.0)) for record in records),
            default=0.0,
        ),
        "records": records,
    }


def accuracy(
    outputs: list[torch.Tensor], samples: list[dict[str, Any]]
) -> dict[str, Any]:
    predictions = [int(logits.argmax(dim=1).item()) for logits in outputs]
    correct = sum(
        int(prediction == sample["target"])
        for prediction, sample in zip(predictions, samples)
    )
    return {
        "samples": len(samples),
        "correct1": correct,
        "top1": 100.0 * correct / len(samples),
        "predictions": predictions,
        "targets": [sample["target"] for sample in samples],
    }


def timed_call(
    function: Callable[[], Any], device: torch.device
) -> tuple[float, float]:
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    wall_started = time.perf_counter_ns()
    start_event.record()
    function()
    end_event.record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
    return wall_ms, start_event.elapsed_time(end_event)


@torch.inference_mode()
def benchmark_eager(
    snn: torch.nn.Module,
    samples: list[dict[str, Any]],
    horizon: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, Any]:
    zero_images = torch.zeros_like(samples[0]["images"])
    for index in range(warmup):
        images = samples[index % len(samples)]["images"]
        fixed_horizon_forward(snn, images, zero_images, horizon)
    torch.cuda.synchronize(device)

    wall_values = []
    cuda_values = []
    raw = []
    for repeat in range(repeats):
        for sample in samples:
            images = sample["images"]
            wall_ms, cuda_ms = timed_call(
                lambda: fixed_horizon_forward(
                    snn, images, zero_images, horizon
                ),
                device,
            )
            wall_values.append(wall_ms)
            cuda_values.append(cuda_ms)
            raw.append(
                {
                    "repeat": repeat,
                    "position": sample["position"],
                    "wall_ms": wall_ms,
                    "cuda_ms": cuda_ms,
                }
            )
    return {
        "wall": summarize(wall_values),
        "cuda_event": summarize(cuda_values),
        "raw": raw,
    }


@torch.inference_mode()
def benchmark_qann_eager(
    qann: torch.nn.Module,
    samples: list[dict[str, Any]],
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, Any]:
    for index in range(warmup):
        qann_forward(qann, samples[index % len(samples)]["images"])
    torch.cuda.synchronize(device)

    wall_values = []
    cuda_values = []
    raw = []
    for repeat in range(repeats):
        for sample in samples:
            wall_ms, cuda_ms = timed_call(
                lambda sample=sample: qann_forward(qann, sample["images"]),
                device,
            )
            wall_values.append(wall_ms)
            cuda_values.append(cuda_ms)
            raw.append(
                {
                    "repeat": repeat,
                    "position": sample["position"],
                    "wall_ms": wall_ms,
                    "cuda_ms": cuda_ms,
                }
            )
    return {
        "wall": summarize(wall_values),
        "cuda_event": summarize(cuda_values),
        "raw": raw,
        "external_ingress_population_excluded": True,
        "device_argmax_included": True,
    }


@torch.inference_mode()
def validate_graph_sequence(
    runner: FixedHorizonCUDAGraph,
    samples: list[dict[str, Any]],
    eager_outputs: list[torch.Tensor],
    horizon: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    reference_hashes = {tensor_sha256(output) for output in eager_outputs}
    if len(reference_hashes) < 2:
        raise RuntimeError("selected inputs do not produce distinct eager logits")

    allocated_before = torch.cuda.memory_allocated(device)
    records = []
    unique_graph_outputs: dict[int, torch.Tensor] = {}
    for sequence_position, sample_index in enumerate(VALIDATION_SEQUENCE):
        sample = samples[sample_index]
        images = sample["images"]
        runner.stage_input_(images, horizon=horizon)
        runner.poison_execution_input_()
        runner.poison_recurrent_state_()
        torch.cuda.synchronize(device)
        pre_copy_is_poisoned = not bitwise_compare(
            runner.static_images, runner.ingress_images
        )["bitwise_exact"]
        logits, prediction = runner.replay(horizon=horizon)
        torch.cuda.synchronize(device)
        observed = logits.detach().cpu()
        observed_prediction = prediction.detach().cpu()
        reference = eager_outputs[sample_index]
        expected_prediction = reference.argmax(dim=1)
        logits_check = bitwise_compare(observed, reference)
        prediction_check = bitwise_compare(
            observed_prediction, expected_prediction
        )
        captured_copy_check = bitwise_compare(
            runner.static_images, runner.ingress_images
        )
        unique_graph_outputs.setdefault(sample_index, observed.clone())
        records.append(
            {
                "sequence_position": sequence_position,
                "symbol": "ABC"[sample_index],
                "sample_position": sample_index,
                "source_index": sample["source_index"],
                "pre_replay_execution_buffer_poisoned": pre_copy_is_poisoned,
                "captured_d2d_copy_bitwise_exact": captured_copy_check[
                    "bitwise_exact"
                ],
                "logits_vs_own_backend_eager": logits_check,
                "prediction_vs_own_backend_eager": prediction_check,
            }
        )

    invariants = runner.validate_replay_invariants()
    allocated_after = torch.cuda.memory_allocated(device)
    allocation_delta = allocated_after - allocated_before
    if allocation_delta != 0:
        raise RuntimeError(
            "validation replay changed allocated tensor bytes by "
            f"{allocation_delta}"
        )
    passed = all(
        record["pre_replay_execution_buffer_poisoned"]
        and record["captured_d2d_copy_bitwise_exact"]
        and record["logits_vs_own_backend_eager"]["bitwise_exact"]
        and record["prediction_vs_own_backend_eager"]["bitwise_exact"]
        for record in records
    )
    ordered_outputs = [unique_graph_outputs[index] for index in range(3)]
    return (
        {
            "sequence": "A/B/A/C/B",
            "sequence_indices": list(VALIDATION_SEQUENCE),
            "input_poisoning": True,
            "recurrent_state_poisoning": True,
            "reference_distinct_logit_hashes": len(reference_hashes),
            "records": records,
            "all_replays_bitwise_exact": passed,
            "post_replay_invariants": invariants,
            "cuda_allocated_bytes_delta": allocation_delta,
        },
        ordered_outputs,
    )


@torch.inference_mode()
def validate_qann_graph_sequence(
    runner: QANNCUDAGraph,
    samples: list[dict[str, Any]],
    eager_outputs: list[torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    reference_hashes = {tensor_sha256(output) for output in eager_outputs}
    if len(reference_hashes) < 2:
        raise RuntimeError("selected inputs do not produce distinct QANN eager logits")

    allocated_before = torch.cuda.memory_allocated(device)
    records = []
    unique_graph_outputs: dict[int, torch.Tensor] = {}
    for sequence_position, sample_index in enumerate(VALIDATION_SEQUENCE):
        sample = samples[sample_index]
        runner.stage_input_(sample["images"])
        runner.poison_execution_input_()
        runner.poison_outputs_()
        torch.cuda.synchronize(device)
        pre_copy_is_poisoned = not bitwise_compare(
            runner.static_images, runner.ingress_images
        )["bitwise_exact"]
        poisoned_logits = runner.logits.detach().cpu()
        poisoned_prediction = runner.prediction.detach().cpu()
        pre_outputs_are_poisoned = bool(
            torch.isnan(poisoned_logits).all().item()
            and poisoned_prediction.eq(-1).all().item()
        )
        logits, prediction = runner.replay()
        torch.cuda.synchronize(device)
        observed = logits.detach().cpu()
        observed_prediction = prediction.detach().cpu()
        reference = eager_outputs[sample_index]
        expected_prediction = reference.argmax(dim=1)
        logits_check = bitwise_compare(observed, reference)
        prediction_check = bitwise_compare(
            observed_prediction, expected_prediction
        )
        captured_copy_check = bitwise_compare(
            runner.static_images, runner.ingress_images
        )
        unique_graph_outputs.setdefault(sample_index, observed.clone())
        records.append(
            {
                "sequence_position": sequence_position,
                "symbol": "ABC"[sample_index],
                "sample_position": sample_index,
                "source_index": sample["source_index"],
                "pre_replay_execution_buffer_poisoned": pre_copy_is_poisoned,
                "pre_replay_outputs_poisoned": pre_outputs_are_poisoned,
                "captured_d2d_copy_bitwise_exact": captured_copy_check[
                    "bitwise_exact"
                ],
                "logits_vs_own_backend_eager": logits_check,
                "prediction_vs_own_backend_eager": prediction_check,
            }
        )

    invariants = runner.validate_replay_invariants()
    allocated_after = torch.cuda.memory_allocated(device)
    allocation_delta = allocated_after - allocated_before
    if allocation_delta != 0:
        raise RuntimeError(
            "QANN validation replay changed allocated tensor bytes by "
            f"{allocation_delta}"
        )
    passed = all(
        record["pre_replay_execution_buffer_poisoned"]
        and record["pre_replay_outputs_poisoned"]
        and record["captured_d2d_copy_bitwise_exact"]
        and record["logits_vs_own_backend_eager"]["bitwise_exact"]
        and record["prediction_vs_own_backend_eager"]["bitwise_exact"]
        for record in records
    )
    ordered_outputs = [unique_graph_outputs[index] for index in range(3)]
    return (
        {
            "sequence": "A/B/A/C/B",
            "sequence_indices": list(VALIDATION_SEQUENCE),
            "input_poisoning": True,
            "output_poisoning": True,
            "reference_distinct_logit_hashes": len(reference_hashes),
            "records": records,
            "all_replays_bitwise_exact": passed,
            "post_replay_invariants": invariants,
            "cuda_allocated_bytes_delta": allocation_delta,
        },
        ordered_outputs,
    )


@torch.inference_mode()
def benchmark_graph(
    runner: FixedHorizonCUDAGraph,
    samples: list[dict[str, Any]],
    horizon: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, Any]:
    for index in range(warmup):
        images = samples[index % len(samples)]["images"]
        runner.stage_input_(images, horizon=horizon)
        torch.cuda.synchronize(device)
        runner.replay(horizon=horizon)
    torch.cuda.synchronize(device)
    runner.validate_replay_invariants()

    allocated_before = torch.cuda.memory_allocated(device)
    wall_values = []
    cuda_values = []
    raw = []
    for repeat in range(repeats):
        for sample in samples:
            # Populating ingress is data preparation. The captured ingress to
            # execution D2D copy is the request staging operation being timed.
            runner.stage_input_(sample["images"], horizon=horizon)
            torch.cuda.synchronize(device)
            wall_ms, cuda_ms = timed_call(
                lambda: runner.replay(horizon=horizon), device
            )
            wall_values.append(wall_ms)
            cuda_values.append(cuda_ms)
            raw.append(
                {
                    "repeat": repeat,
                    "position": sample["position"],
                    "wall_ms": wall_ms,
                    "cuda_ms": cuda_ms,
                }
            )
    invariants = runner.validate_replay_invariants()
    allocated_after = torch.cuda.memory_allocated(device)
    allocation_delta = allocated_after - allocated_before
    if allocation_delta != 0:
        raise RuntimeError(
            f"timed graph replay allocated {allocation_delta} tensor bytes"
        )
    return {
        "wall": summarize(wall_values),
        "cuda_event": summarize(cuda_values),
        "raw": raw,
        "cuda_allocated_bytes_delta": allocation_delta,
        "post_timing_invariants": invariants,
        "graph_capture_excluded": True,
        "external_ingress_population_excluded": True,
        "captured_d2d_staging_included": True,
        "request_reset_included": True,
        "timesteps_included": True,
        "cumulative_logit_readout_included": True,
        "device_argmax_included": True,
    }


@torch.inference_mode()
def benchmark_qann_graph(
    runner: QANNCUDAGraph,
    samples: list[dict[str, Any]],
    warmup: int,
    repeats: int,
    device: torch.device,
) -> dict[str, Any]:
    for index in range(warmup):
        runner.stage_input_(samples[index % len(samples)]["images"])
        torch.cuda.synchronize(device)
        runner.replay()
    torch.cuda.synchronize(device)
    runner.validate_replay_invariants()

    allocated_before = torch.cuda.memory_allocated(device)
    wall_values = []
    cuda_values = []
    raw = []
    for repeat in range(repeats):
        for sample in samples:
            runner.stage_input_(sample["images"])
            torch.cuda.synchronize(device)
            wall_ms, cuda_ms = timed_call(runner.replay, device)
            wall_values.append(wall_ms)
            cuda_values.append(cuda_ms)
            raw.append(
                {
                    "repeat": repeat,
                    "position": sample["position"],
                    "wall_ms": wall_ms,
                    "cuda_ms": cuda_ms,
                }
            )
    invariants = runner.validate_replay_invariants()
    allocated_after = torch.cuda.memory_allocated(device)
    allocation_delta = allocated_after - allocated_before
    if allocation_delta != 0:
        raise RuntimeError(
            f"timed QANN graph replay allocated {allocation_delta} tensor bytes"
        )
    return {
        "wall": summarize(wall_values),
        "cuda_event": summarize(cuda_values),
        "raw": raw,
        "cuda_allocated_bytes_delta": allocation_delta,
        "post_timing_invariants": invariants,
        "graph_capture_excluded": True,
        "external_ingress_population_excluded": True,
        "captured_d2d_staging_included": True,
        "request_reset_included": False,
        "qann_forward_included": True,
        "device_argmax_included": True,
    }


def validate_capture_evidence(
    runner: FixedHorizonCUDAGraph,
    snn: torch.nn.Module,
    backend: str,
    horizon: int,
) -> dict[str, Any]:
    blocks = len(getattr(snn, "blocks"))
    delta = runner.contract.capture_counter_delta
    sparse = backend == "snn_sparse_bitpack"
    runtime = getattr(snn, "runtime")
    native_dyht_stbif = bool(runtime.native_dyht_stbif)
    native_aa_output_pack = bool(runtime.native_aa_output_pack)
    native_w4_fc1_stbif = bool(runtime.native_w4_fc1_stbif)
    native_w4_proj_residual_dyht_stbif = bool(
        runtime.native_w4_proj_residual_dyht_stbif
    )
    native_fc2_exact_sparse_t4 = bool(
        runtime.native_fc2_exact_sparse_t4
    )
    exact_sparse_calls = (
        len(runtime.metadata["native_fc2_exact_sparse_t4_allowlist"])
        if native_fc2_exact_sparse_t4 and horizon >= 4
        else 0
    )
    dyht_native_producers_per_block = (
        1 if native_dyht_stbif and native_w4_proj_residual_dyht_stbif
        else (2 if native_dyht_stbif else 0)
    )
    expected = {
        "native_stbif_calls": 4 * blocks * horizon,
        "native_stbif_producer_launches": 4 * blocks * horizon,
        "native_stbif_state_reset_calls": (
            4 * blocks + (1 if native_dyht_stbif else 0)
        ),
        "native_dyht_stbif_calls": (
            dyht_native_producers_per_block * blocks * horizon
        ),
        "native_dyht_baseline_launches_subsumed": (
            dyht_native_producers_per_block
            * blocks
            * (5 + 7 * (horizon - 1))
        ),
        "native_aw_linear_calls": 4 * blocks * horizon,
        "native_qkv_stbif_calls": blocks * horizon,
        "native_qkv_stbif_producer_launches": blocks * horizon,
        "native_qkv_stbif_python_neuron_bypasses": 3 * blocks * horizon,
        "native_qkv_stbif_state_reset_calls": blocks,
        "native_aa_calls": blocks * horizon,
        "native_aa_imma_calls": blocks * horizon,
        "native_aa_code_input_calls": blocks * horizon,
        "native_aa_fused_scale_restore_calls": blocks * horizon,
        "native_aa_output_pack_calls": (
            blocks * horizon if native_aa_output_pack else 0
        ),
        "native_aa_output_pack_generic_launches_elided": (
            blocks * horizon if native_aa_output_pack else 0
        ),
        "native_w4_fc1_stbif_calls": (
            blocks * horizon if native_w4_fc1_stbif else 0
        ),
        "native_w4_fc1_stbif_generic_launches_elided": (
            blocks * horizon if native_w4_fc1_stbif else 0
        ),
        "native_w4_proj_residual_dyht_stbif_calls": (
            blocks * horizon
            if native_w4_proj_residual_dyht_stbif
            else 0
        ),
        "native_w4_proj_residual_dyht_stbif_baseline_launches_subsumed": (
            blocks * (7 + 9 * (horizon - 1))
            if native_w4_proj_residual_dyht_stbif
            else 0
        ),
        "native_w4_proj_residual_dyht_stbif_generic_launches_elided": (
            blocks * (6 + 8 * (horizon - 1))
            if native_w4_proj_residual_dyht_stbif
            else 0
        ),
        "native_fc2_exact_sparse_t4_calls": exact_sparse_calls,
        "native_fc2_exact_sparse_t4_dense_aw_launches_elided": (
            exact_sparse_calls
        ),
        "native_fc2_exact_sparse_t4_policy_skips": (
            blocks * horizon - exact_sparse_calls
            if native_fc2_exact_sparse_t4
            else 0
        ),
        "native_aa_state_reset_calls": blocks,
        "native_dense_fallback_calls": horizon,
        "native_sparse_aw_linear_calls": blocks * horizon if sparse else 0,
        "native_dense_aw_linear_calls": (
            3 * blocks * horizon if sparse else 4 * blocks * horizon
        ),
    }
    observed = {name: int(delta.get(name, 0)) for name in expected}
    mismatches = {
        name: {"expected": value, "observed": observed[name]}
        for name, value in expected.items()
        if observed[name] != value
    }
    forbidden = runner.contract.capture_forbidden_counter_delta
    forbidden_nonzero = {
        name: value for name, value in forbidden.items() if value != 0
    }
    additional_checks = {
        "native_aa_frame_cast_elements_zero": int(
            delta.get("native_aa_frame_cast_elements", 0)
        )
        == 0,
        "native_dense_spike_writes_zero": int(
            delta.get("native_stbif_dense_writes", 0)
        )
        == 0,
        "native_caches_sealed": runner.contract.native_caches_sealed,
        "native_aa_reset_tensor_count": (
            runner.contract.native_aa_state_tensors_reset_per_request
            == 0
        ),
        "native_qkv_reset_tensor_count": (
            runner.contract.native_qkv_state_tensors_reset_per_request
            == 0
        ),
        "native_aa_t0_state_tensor_count": (
            runner.contract.native_aa_state_tensors_initialized_at_t0
            == 6 * blocks
        ),
        "native_qkv_t0_state_tensor_count": (
            runner.contract.native_qkv_state_tensors_initialized_at_t0
            == 2 * blocks
        ),
        "native_stbif_t0_state_tensor_count": (
            runner.contract.native_stbif_state_tensors_initialized_at_t0
            == (
                (10 if native_dyht_stbif else 8) * blocks
                # The native head transition owns three non-block state
                # tensors and is captured only with the native DyHT path.
                + (3 if native_dyht_stbif else 0)
            )
        ),
        "one_captured_d2d": runner.contract.captured_d2d_copies_per_request == 1,
        "setup_replay_zero_allocation": (
            runner.contract.setup_replay_allocated_bytes_delta == 0
        ),
    }
    return {
        "passed": not mismatches
        and not forbidden_nonzero
        and all(additional_checks.values()),
        "blocks": blocks,
        "expected_capture_only_delta": expected,
        "observed_capture_only_delta": observed,
        "mismatches": mismatches,
        "forbidden_capture_counter_delta": forbidden,
        "forbidden_nonzero": forbidden_nonzero,
        "additional_checks": additional_checks,
        "counter_semantics": runner.contract.runtime_counter_semantics,
    }


@torch.inference_mode()
def run_qann_case(
    qann: torch.nn.Module,
    samples: list[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    eager_outputs = collect_qann_eager_outputs(qann, samples)
    eager_timing = benchmark_qann_eager(
        qann, samples, args.warmup, args.repeats, device
    )

    runner = QANNCUDAGraph.capture(
        qann,
        samples[0]["images"],
        warmup_requests=args.warmup,
    )
    replay_validation, graph_outputs = validate_qann_graph_sequence(
        runner, samples, eager_outputs, device
    )
    graph_timing = benchmark_qann_graph(
        runner, samples, args.warmup, args.repeats, device
    )
    graph_exactness = compare_output_lists(graph_outputs, eager_outputs)
    capture_contract = runner.contract
    capture_checks = {
        "one_captured_d2d": capture_contract.captured_d2d_copies_per_request == 1,
        "one_qann_forward": capture_contract.qann_forward_ops_per_request == 1,
        "one_device_argmax": capture_contract.device_argmax_ops_per_request == 1,
        "setup_replay_zero_allocation": (
            capture_contract.setup_replay_allocated_bytes_delta == 0
        ),
        "model_eval_mode": not qann.training,
    }

    eager_wall = float(eager_timing["wall"]["mean_ms"])
    graph_wall = float(graph_timing["wall"]["mean_ms"])
    passed = (
        graph_exactness["bitwise_exact"]
        and replay_validation["all_replays_bitwise_exact"]
        and replay_validation["cuda_allocated_bytes_delta"] == 0
        and graph_timing["cuda_allocated_bytes_delta"] == 0
        and all(capture_checks.values())
    )
    result = {
        "backend": "qann_dense",
        "point_kind": "qann_reference_point",
        "horizon": None,
        "passed": passed,
        "runtime_configuration": {
            "variant": "qann_dense",
            "weight_storage_during_forward": "dense_fp32_dequantized_checkpoint",
            "bitpack": False,
            "sparsity": False,
        },
        "graph_capture_contract": capture_contract.to_dict(),
        "capture_backend_evidence": {
            "passed": all(capture_checks.values()),
            "checks": capture_checks,
        },
        "semantic_checks": {
            "graph_unique_outputs_vs_own_backend_eager": graph_exactness,
            "graph_each_replay_vs_own_backend_eager": replay_validation,
        },
        "accuracy": {
            "own_backend_eager": accuracy(eager_outputs, samples),
            "graph_replay": accuracy(graph_outputs, samples),
        },
        "timing": {
            "own_backend_eager": eager_timing,
            "graph_replay": graph_timing,
        },
        "speedup": {
            "graph_vs_own_backend_eager_wall_mean": eager_wall / graph_wall,
            "graph_vs_own_backend_eager_wall_median": (
                float(eager_timing["wall"]["median_ms"])
                / float(graph_timing["wall"]["median_ms"])
            ),
        },
    }
    print(
        "CASE backend=qann_dense "
        f"eager_mean={eager_wall:.3f}ms graph_mean={graph_wall:.3f}ms "
        f"speedup={eager_wall / graph_wall:.3f}x passed={passed}",
        flush=True,
    )
    return result, eager_outputs


@torch.inference_mode()
def run_case(
    qann: torch.nn.Module,
    backend: str,
    horizon: int,
    samples: list[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    eager_runtime, eager_snn = make_snn(
        qann, backend, args, device, role=f"eager_t{horizon}"
    )
    graph_runtime, graph_snn = make_snn(
        qann, backend, args, device, role=f"graph_t{horizon}"
    )

    eager_outputs = collect_eager_outputs(eager_snn, samples, horizon)
    eager_timing = benchmark_eager(
        eager_snn, samples, horizon, args.warmup, args.repeats, device
    )

    first_images = samples[0]["images"]
    fixed_horizon_forward(
        graph_snn, first_images, torch.zeros_like(first_images), horizon
    )
    torch.cuda.synchronize(device)
    adapter_contract = install_capture_safe_stbif_(graph_snn)
    adapter_outputs = collect_eager_outputs(graph_snn, samples, horizon)
    adapter_exactness = compare_output_lists(adapter_outputs, eager_outputs)

    runner = FixedHorizonCUDAGraph.capture(
        graph_snn,
        first_images,
        horizon,
        warmup_requests=args.warmup,
    )
    capture_evidence = validate_capture_evidence(
        runner, graph_snn, backend, horizon
    )
    replay_validation, graph_outputs = validate_graph_sequence(
        runner, samples, eager_outputs, horizon, device
    )
    graph_timing = benchmark_graph(
        runner,
        samples,
        horizon,
        args.warmup,
        args.repeats,
        device,
    )
    graph_exactness = compare_output_lists(graph_outputs, eager_outputs)

    eager_wall = float(eager_timing["wall"]["mean_ms"])
    graph_wall = float(graph_timing["wall"]["mean_ms"])
    passed = (
        adapter_exactness["bitwise_exact"]
        and graph_exactness["bitwise_exact"]
        and replay_validation["all_replays_bitwise_exact"]
        and capture_evidence["passed"]
        and graph_timing["cuda_allocated_bytes_delta"] == 0
    )
    result = {
        "backend": backend,
        "horizon": horizon,
        "passed": passed,
        "runtime_metadata": graph_runtime.metadata,
        "runtime_configuration": {
            "variant": backend,
            "bitpack_backend": args.bitpack_backend,
            "native_stbif_pack": True,
            "native_dyht_stbif": bool(graph_runtime.native_dyht_stbif),
            "native_aa_output_pack": bool(
                graph_runtime.native_aa_output_pack
            ),
            "native_w4_fc1_stbif": bool(
                graph_runtime.native_w4_fc1_stbif
            ),
            "native_w4_proj_residual_dyht_stbif": bool(
                graph_runtime.native_w4_proj_residual_dyht_stbif
            ),
            "native_fc2_exact_sparse_t4": bool(
                graph_runtime.native_fc2_exact_sparse_t4
            ),
            "native_qkv_stbif": True,
            "native_aa_mode": "imma",
            "native_aw_sparse_policy": graph_runtime.native_aw_sparse_policy,
        },
        "adapter_contract_before_capture": adapter_contract.to_dict(),
        "graph_capture_contract": runner.contract.to_dict(),
        "capture_backend_evidence": capture_evidence,
        "semantic_checks": {
            "capture_safe_eager_vs_own_backend_eager": adapter_exactness,
            "graph_unique_outputs_vs_own_backend_eager": graph_exactness,
            "graph_each_replay_vs_own_backend_eager": replay_validation,
        },
        "accuracy": {
            "own_backend_eager": accuracy(eager_outputs, samples),
            "capture_safe_eager": accuracy(adapter_outputs, samples),
            "graph_replay": accuracy(graph_outputs, samples),
        },
        "timing": {
            "own_backend_eager": eager_timing,
            "graph_replay": graph_timing,
        },
        "speedup": {
            "graph_vs_own_backend_eager_wall_mean": eager_wall / graph_wall,
            "graph_vs_own_backend_eager_wall_median": (
                float(eager_timing["wall"]["median_ms"])
                / float(graph_timing["wall"]["median_ms"])
            ),
        },
        "eager_runtime_metadata": eager_runtime.metadata,
    }
    print(
        f"CASE backend={backend} T={horizon} "
        f"eager_mean={eager_wall:.3f}ms graph_mean={graph_wall:.3f}ms "
        f"speedup={eager_wall / graph_wall:.3f}x passed={passed}",
        flush=True,
    )
    return result, eager_outputs


def environment(device: torch.device) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": properties.name,
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "total_memory_bytes": properties.total_memory,
        "tf32_matmul_allowed": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32_allowed": torch.backends.cudnn.allow_tf32,
    }


def build_headline(
    cases: list[dict[str, Any]],
    qann_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = []
    qann_wall = None
    if qann_baseline is not None:
        qann_wall = float(
            qann_baseline["timing"]["graph_replay"]["wall"]["mean_ms"]
        )
        rows.append(
            {
                "backend": "qann_dense",
                "point_kind": "qann_reference_point",
                "horizon": None,
                "avg_wall_ms": qann_wall,
                "median_wall_ms": qann_baseline["timing"]["graph_replay"]["wall"][
                    "median_ms"
                ],
                "accuracy_top1": qann_baseline["accuracy"]["graph_replay"]["top1"],
                "faster_than_qann_dense": False,
                "speedup_vs_qann_dense": 1.0,
            }
        )
    for case in cases:
        case_wall = float(case["timing"]["graph_replay"]["wall"]["mean_ms"])
        rows.append(
            {
                "backend": case["backend"],
                "point_kind": "snn_timestep_point",
                "horizon": case["horizon"],
                "avg_wall_ms": case_wall,
                "median_wall_ms": case["timing"]["graph_replay"]["wall"][
                    "median_ms"
                ],
                "accuracy_top1": case["accuracy"]["graph_replay"]["top1"],
                "speedup_vs_own_backend_eager_mean": case["speedup"][
                    "graph_vs_own_backend_eager_wall_mean"
                ],
                "faster_than_qann_dense": (
                    case_wall < qann_wall if qann_wall is not None else None
                ),
                "speedup_vs_qann_dense": (
                    qann_wall / case_wall if qann_wall is not None else None
                ),
            }
        )
    return {
        "primary_backend": "snn_bitpack",
        "qann_reference_backend": (
            "qann_dense" if qann_baseline is not None else None
        ),
        "combined_sparse_bitpack_is_comparison_not_primary": True,
        "x_axis": "avg_wall_ms",
        "y_axis": "accuracy_top1",
        "rows": rows,
    }


def main() -> None:
    args = parse_args()
    validate_args(args)
    start_source_snapshot = source_snapshot()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint)
    quantization = getattr(qann, "_deploy_checkpoint_metadata", None)
    if not isinstance(quantization, dict) or quantization.get("bits") not in (4, 5):
        raise RuntimeError("compact checkpoint did not expose a W4/W5 contract")
    checkpoint_bits = int(quantization["bits"])
    if args.weight_bits == 0:
        args.weight_bits = checkpoint_bits
    elif args.weight_bits != checkpoint_bits:
        raise ValueError(
            f"requested W{args.weight_bits}, but checkpoint is W{checkpoint_bits}"
        )
    expected_backend = f"native_w{checkpoint_bits}a2"
    if args.bitpack_backend == "auto":
        args.bitpack_backend = expected_backend
    elif args.bitpack_backend != expected_backend:
        raise ValueError(
            f"{args.bitpack_backend} cannot consume a W{checkpoint_bits} checkpoint"
        )
    qann = qann.to(device).eval()
    samples, source_indices = load_samples(
        args.data, args.samples, args.seed, device
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial_output = args.output.with_name(
        f"{args.output.stem}.partial{args.output.suffix}"
    )

    qann_baseline, _qann_eager_outputs = run_qann_case(
        qann, samples, args, device
    )
    del _qann_eager_outputs
    partial_output.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "status": "running",
                "completed_cases": 1,
                "expected_cases": 1
                + len(args.backends) * len(set(args.horizons)),
                "checkpoint_sha256": sha256_file(args.checkpoint),
                "qann_baseline": qann_baseline,
                "cases": [],
            },
            indent=2,
        )
        + "\n"
    )
    gc.collect()
    torch.cuda.empty_cache()

    cases = []
    eager_by_case: dict[tuple[str, int], list[torch.Tensor]] = {}
    qann_graph_wall = float(
        qann_baseline["timing"]["graph_replay"]["wall"]["mean_ms"]
    )
    for backend in args.backends:
        for horizon in sorted(set(args.horizons)):
            result, eager_outputs = run_case(
                qann, backend, horizon, samples, args, device
            )
            snn_graph_wall = float(
                result["timing"]["graph_replay"]["wall"]["mean_ms"]
            )
            result["speedup"][
                "snn_graph_vs_qann_dense_graph_wall_mean"
            ] = qann_graph_wall / snn_graph_wall
            result["comparison_to_qann_dense_graph"] = {
                "qann_avg_wall_ms": qann_graph_wall,
                "snn_avg_wall_ms": snn_graph_wall,
                "snn_faster": snn_graph_wall < qann_graph_wall,
                "speedup": qann_graph_wall / snn_graph_wall,
            }
            cases.append(result)
            eager_by_case[(backend, horizon)] = eager_outputs
            partial_output.write_text(
                json.dumps(
                    {
                        "schema_version": 3,
                        "status": "running",
                        "completed_cases": 1 + len(cases),
                        "expected_cases": 1
                        + len(args.backends)
                        * len(set(args.horizons)),
                        "checkpoint_sha256": sha256_file(args.checkpoint),
                        "qann_baseline": qann_baseline,
                        "cases": cases,
                    },
                    indent=2,
                )
                + "\n"
            )
            gc.collect()
            torch.cuda.empty_cache()

    cross_backend = {}
    if set(BACKENDS).issubset(args.backends):
        for horizon in sorted(set(args.horizons)):
            cross_backend[f"T{horizon}"] = compare_output_lists(
                eager_by_case[("snn_sparse_bitpack", horizon)],
                eager_by_case[("snn_bitpack", horizon)],
            )

    end_source_snapshot = source_snapshot()
    source_stable = source_snapshots_match(
        start_source_snapshot, end_source_snapshot
    )
    cross_backend_passed = cross_backend_checks_pass(cross_backend)
    all_passed = (
        qann_baseline["passed"]
        and all(case["passed"] for case in cases)
        and cross_backend_passed
        and source_stable
    )
    artifact = {
        "schema_version": 3,
        "experiment": "fixed_horizon_snn_vs_dense_qann_cuda_graph",
        "status": "complete",
        "passed": all_passed,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "quantization": quantization,
        },
        "dataset": {
            "path": str(args.data.resolve()),
            "selection": "stratified",
            "samples": len(samples),
            "seed": args.seed,
            "source_indices": source_indices,
        },
        "protocol": {
            "backends": args.backends,
            "qann_reference_backend": "qann_dense",
            "horizons": sorted(set(args.horizons)),
            "model_timesteps": args.model_timesteps,
            "realization_steps": args.realization_steps,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "timed_samples_per_case": args.repeats * len(samples),
            "batch_size": 1,
            "validation_sequence": "A/B/A/C/B",
            "input_residency": "CUDA",
            "capture_cost": "reported separately and excluded from replay timing",
            "common_wall_time_contract": (
                "one graph-contained D2D ingress copy, model execution, and "
                "device argmax"
            ),
            "snn_additional_wall_time_contract": (
                "all recurrent resets, fixed T steps, and cumulative logits"
            ),
            "qann_wall_time_contract": "one complete dense QANN forward",
            "runtime_counter_semantics": (
                "Python counters execute once during capture and remain frozen "
                "for every replay"
            ),
        },
        "headline": build_headline(cases, qann_baseline),
        "qann_baseline": qann_baseline,
        "cases": cases,
        "cross_backend_own_eager": cross_backend,
        "cross_backend_own_eager_passed": cross_backend_passed,
        "environment": environment(device),
        "provenance": {
            "git_revision": git_revision(),
            "source_snapshot": start_source_snapshot,
            "end_source_snapshot": end_source_snapshot,
            "source_stable_during_run": source_stable,
        },
    }
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    partial_output.unlink(missing_ok=True)
    print(f"WROTE {args.output}", flush=True)
    if not all_passed:
        raise SystemExit("final CUDA Graph validation failed")


if __name__ == "__main__":
    main()
