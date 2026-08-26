#!/usr/bin/env python3
"""Capacity-safe P3/P5 W4A4 QANN ImageNet benchmark for Jetson Orin.

This entry point keeps exactly one QANN model resident.  It uses the same
stratified ImageNet sample selection and the same request boundary as the
capacity-safe S11.1 benchmark: input population is outside timing, while the
captured request contains a D2D ingress copy, the complete model, and device
argmax.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_qann_p1 as p3_benchmark  # noqa: E402
import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
from cuda_graph_inference import QANNCUDAGraph  # noqa: E402


MIB = 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-qann-checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", choices=("p3", "p5"), default="p3")
    parser.add_argument(
        "--p5-proj-mode", type=int, choices=(0, *range(2, 8)), default=0
    )
    parser.add_argument(
        "--p5-fc2-mode", type=int, choices=range(2, 6), default=3
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--stabilize-ms",
        type=int,
        default=0,
        help="Minimum synchronized GPU warmup time before timed rounds.",
    )
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--capture-warmup", type=int, default=5)
    parser.add_argument(
        "--min-system-available-mib",
        type=int,
        default=2600,
        help="Abort at guarded stages when MemAvailable is below this value.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logits-output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_indices(indices: list[int]) -> str:
    return hashlib.sha256(
        ",".join(str(value) for value in indices).encode("ascii")
    ).hexdigest()


def meminfo_mib() -> dict[str, float]:
    values: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        name, raw = line.split(":", 1)
        values[name] = int(raw.strip().split()[0]) / 1024.0
    return values


def resource_snapshot(device: torch.device) -> dict[str, Any]:
    memory = meminfo_mib()
    return {
        "wall_time_unix_ns": time.time_ns(),
        "system_mem_available_mib": memory["MemAvailable"],
        "system_mem_free_mib": memory["MemFree"],
        "swap_free_mib": memory["SwapFree"],
        "cuda_allocated_mib": torch.cuda.memory_allocated(device) / MIB,
        "cuda_reserved_mib": torch.cuda.memory_reserved(device) / MIB,
        "cuda_max_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
        "cuda_max_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
    }


def require_available(
    stage: str, minimum_mib: int, device: torch.device
) -> dict[str, Any]:
    snapshot = resource_snapshot(device)
    available = float(snapshot["system_mem_available_mib"])
    print(
        f"resource {stage}: available={available:.1f} MiB "
        f"cuda_reserved={snapshot['cuda_reserved_mib']:.1f} MiB",
        flush=True,
    )
    if available < minimum_mib:
        raise RuntimeError(
            f"capacity guard stopped at {stage}: MemAvailable {available:.1f} MiB "
            f"is below {minimum_mib} MiB"
        )
    return snapshot


def snapshot_qann_environment() -> dict[str, str]:
    keys = (
        "BGEMM_QANN_W4A4_FUSE_OUTER",
        "BGEMM_QANN_W4A4_PIPELINE_PACK",
        "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN",
        "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK",
        "BGEMM_QANN_W4A4_SINGLE_KERNEL",
        "BGEMM_QANN_W4A4_P2_M32N64",
        "BGEMM_QANN_W4A4_P3_MODE",
        "BGEMM_QANN_W4A4_P5_ORIN_M32N64",
        "BGEMM_QANN_W4A4_P5_PROJ_MODE",
        "BGEMM_QANN_W4A4_P5_FC2_MODE",
        "BGEMM_QANN_P4_P3_ALIGNED",
    )
    import os

    return {name: os.environ.get(name, "") for name in keys}


def time_request(
    runner: QANNCUDAGraph, images: torch.Tensor
) -> float:
    runner.stage_input_(images)
    torch.cuda.synchronize(images.device)
    started = time.perf_counter_ns()
    runner.replay()
    torch.cuda.synchronize(images.device)
    return (time.perf_counter_ns() - started) / 1e6


def benchmark_latency(
    runner: QANNCUDAGraph,
    images: torch.Tensor,
    warmup: int,
    rounds: int,
    stage_name: str,
    stabilize_ms: int,
) -> dict[str, Any]:
    time_request(runner, images)
    for _ in range(warmup):
        time_request(runner, images)
    stabilize_started = time.perf_counter()
    while (time.perf_counter() - stabilize_started) * 1000.0 < stabilize_ms:
        for _ in range(20):
            time_request(runner, images)
    timings = [time_request(runner, images) for _ in range(rounds)]
    summary = graph_benchmark.summarize(timings)
    print(
        f"{stage_name.upper()}: median={summary['median_ms']:.6f} ms "
        f"p10={summary['p10_ms']:.6f} p90={summary['p90_ms']:.6f}",
        flush=True,
    )
    return summary


@torch.inference_mode()
def benchmark_accuracy(
    runner: QANNCUDAGraph,
    samples: list[dict[str, Any]],
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    correct1 = 0
    correct5 = 0
    targets = torch.empty(len(samples), dtype=torch.int64)
    all_logits = torch.empty(
        (len(samples), runner.logits.shape[-1]), dtype=runner.logits.dtype
    )
    for sample_index, sample in enumerate(samples):
        images = sample["images"].to(dtype=torch.float16)
        logits, _ = runner.replay(images)
        logits_cpu = logits.detach().cpu()
        all_logits[sample_index].copy_(logits_cpu[0])
        target = int(sample["target"])
        targets[sample_index] = target
        top5 = logits_cpu[0].topk(5).indices
        correct1 += int(top5[0].item() == target)
        correct5 += int(bool((top5 == target).any().item()))
        if (sample_index + 1) % 25 == 0:
            print(f"accuracy {sample_index + 1}/{len(samples)}", flush=True)
    count = len(samples)
    return (
        {
            "samples": count,
            "top1_correct": correct1,
            "top5_correct": correct5,
            "top1": 100.0 * correct1 / count,
            "top5": 100.0 * correct5 / count,
        },
        all_logits,
        targets,
    )


def dtype_inventory(model: torch.nn.Module) -> dict[str, Any]:
    parameters: dict[str, int] = {}
    buffers: dict[str, int] = {}
    for tensor in model.parameters():
        name = str(tensor.dtype)
        parameters[name] = parameters.get(name, 0) + tensor.numel()
    for tensor in model.buffers():
        name = str(tensor.dtype)
        buffers[name] = buffers.get(name, 0) + tensor.numel()
    return {"parameter_elements": parameters, "buffer_elements": buffers}


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if (
        args.samples <= 0
        or args.rounds <= 0
        or args.warmup < 0
        or args.stabilize_ms < 0
    ):
        raise ValueError("samples/rounds must be positive and warmup nonnegative")
    if args.capture_warmup <= 0:
        raise ValueError("capture-warmup must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.source_qann_checkpoint is not None and not args.source_qann_checkpoint.is_file():
        raise FileNotFoundError(args.source_qann_checkpoint)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.output.resolve() == args.logits_output.resolve():
        raise ValueError("--output and --logits-output must differ")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the Orin P3 serial benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(device)

    resources: dict[str, Any] = {}
    resources["startup"] = require_available(
        "startup", args.min_system_available_mib, device
    )
    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    resources["samples_loaded"] = require_available(
        "samples_loaded", args.min_system_available_mib, device
    )
    capture_input = samples[0]["images"].to(dtype=torch.float16)

    stage = p3_benchmark.STAGES[args.stage]
    if args.stage == "p5":
        stage = replace(
            stage,
            p5_proj_mode=args.p5_proj_mode,
            p5_fc2_mode=args.p5_fc2_mode,
        )
    variant = f"{args.stage.upper()}-W4A4-QANN"

    print("loading native QANN W4A4 extension", flush=True)
    p3_benchmark.load_qann_w4a4_extension()
    print(f"building {variant}", flush=True)
    model = p3_benchmark.build_w4a4(args.checkpoint, device, stage)
    p3_benchmark.apply_stage_environment(stage)
    resources["model_ready"] = require_available(
        "model_ready", args.min_system_available_mib, device
    )
    eager_logits = model(capture_input).detach().clone()

    print(f"capturing {variant} CUDA graph", flush=True)
    runner = QANNCUDAGraph.capture(
        model, capture_input, warmup_requests=args.capture_warmup
    )
    resources["captured"] = require_available(
        "captured", args.min_system_available_mib, device
    )
    runner.stage_input_(capture_input)
    runner.replay()
    torch.cuda.synchronize(device)
    graph_logits = runner.logits.detach().clone()
    graph_correctness = p3_benchmark.compare_outputs(eager_logits, graph_logits)
    if not graph_correctness["bit_exact"]:
        raise RuntimeError(
            f"{stage.name} eager and CUDA Graph logits are not bit-exact"
        )

    timing = benchmark_latency(
        runner,
        capture_input,
        args.warmup,
        args.rounds,
        stage.name,
        args.stabilize_ms,
    )
    accuracy, logits, targets = benchmark_accuracy(runner, samples)
    replay_invariants = runner.validate_replay_invariants()
    resources["completed"] = resource_snapshot(device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.logits_output.parent.mkdir(parents=True, exist_ok=True)
    logits_payload = {
        "schema_version": 1,
        "variant": variant,
        "source_indices": source_indices,
        "targets": targets,
        "logits": logits,
    }
    torch.save(logits_payload, args.logits_output)

    source_qann = None
    if args.source_qann_checkpoint is not None:
        source_qann = {
            "path": str(args.source_qann_checkpoint.resolve()),
            "sha256": sha256_file(args.source_qann_checkpoint),
        }
    payload = {
        "schema_version": 1,
        "experiment": f"qann_{stage.name}_orin_capacity_safe_single_variant",
        "protocol": "separate_process_single_resident_model",
        "variant": variant,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "source_qann_checkpoint": source_qann,
        "data": str(args.data.resolve()),
        "samples": args.samples,
        "seed": args.seed,
        "source_indices": source_indices,
        "source_indices_sha256": sha256_indices(source_indices),
        "warmup": args.warmup,
        "stabilize_ms": args.stabilize_ms,
        "rounds": args.rounds,
        "capture_warmup": args.capture_warmup,
        "timing_boundary": (
            "resident GPU input population outside timing; graph-contained D2D "
            f"ingress copy -> complete {stage.name.upper()} QANN -> device "
            "argmax; synchronized "
            "request wall time"
        ),
        "timing": timing,
        "accuracy": accuracy,
        "correctness": {"eager_vs_graph": graph_correctness},
        "inventory": p3_benchmark.w4a4_inventory(model),
        "dtype_inventory": dtype_inventory(model),
        "qann_environment": snapshot_qann_environment(),
        "capture_contract": runner.contract.to_dict(),
        "replay_invariants": replay_invariants,
        "logits_artifact": str(args.logits_output.resolve()),
        "logits_artifact_sha256": sha256_file(args.logits_output),
        "resources": resources,
        "capacity_guard": {
            "minimum_system_available_mib": args.min_system_available_mib,
            "one_model_per_process": True,
        },
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)
    print(f"wrote {args.logits_output}", flush=True)


if __name__ == "__main__":
    main()
