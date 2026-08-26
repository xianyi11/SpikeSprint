#!/usr/bin/env python3
"""Capacity-safe single-variant SNN benchmark for Jetson Orin.

Run this entry point once per logical variant in separate processes, then use
the matching merge script to compare timing and logits. Keeping only one
captured model resident avoids exhausting Orin unified memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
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

import benchmark_snn_s11_1 as experiment  # noqa: E402
from cuda_graph_inference import DeviceTailEarlyExitCUDAGraph  # noqa: E402


harness = experiment.harness
benchmark = harness.benchmark
graph_benchmark = harness.graph_benchmark

LOGICAL_TO_INTERNAL = {"S11": harness.BASELINE, "S11.1": harness.CANDIDATE}
MIB = 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(LOGICAL_TO_INTERNAL), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snn-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--capture-warmup", type=int, default=5)
    parser.add_argument("--candidate-mode", type=int, choices=range(11), default=8)
    parser.add_argument(
        "--candidate-elide-auxiliary",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--min-system-available-mib",
        type=int,
        default=1800,
        help="Abort before graph capture when MemAvailable is below this value.",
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


def require_available(stage: str, minimum_mib: int) -> dict[str, Any]:
    snapshot = resource_snapshot(torch.device("cuda:0"))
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


def jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if torch.is_tensor(value):
        if value.numel() <= 32:
            return value.detach().cpu().tolist()
        return {
            "tensor_shape": list(value.shape),
            "tensor_dtype": str(value.dtype),
            "tensor_device": str(value.device),
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def benchmark_fixed_horizons(
    runner: DeviceTailEarlyExitCUDAGraph,
    images: torch.Tensor,
    warmup: int,
    rounds: int,
) -> list[dict[str, Any]]:
    rows = []
    for horizon in range(1, 9):
        benchmark.time_request(runner, images, horizon)
        for _ in range(warmup):
            benchmark.time_request(runner, images, horizon)
        timings = [
            benchmark.time_request(runner, images, horizon)[0]
            for _ in range(rounds)
        ]
        summary = benchmark.summarize(timings)
        rows.append({"horizon": horizon, "timing": summary})
        print(
            f"T{horizon}: median={summary['median_ms']:.6f} ms "
            f"p10={summary['p10_ms']:.6f} p90={summary['p90_ms']:.6f}",
            flush=True,
        )
    return rows


def benchmark_accuracy(
    runner: DeviceTailEarlyExitCUDAGraph,
    samples: list[dict[str, Any]],
    variant: str,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    correct = [0] * 8
    targets = torch.empty(len(samples), dtype=torch.int64)
    all_logits = torch.empty(
        (len(samples), 8, runner.logit_series.shape[-1]),
        dtype=runner.logit_series.dtype,
    )
    for sample_index, sample in enumerate(samples):
        images = sample["images"].to(dtype=torch.float16)
        benchmark.time_request(runner, images, 8)
        logits = runner.logit_series[:, 0].detach().cpu()
        all_logits[sample_index].copy_(logits)
        target = int(sample["target"])
        targets[sample_index] = target
        for timestep in range(8):
            correct[timestep] += int(logits[timestep].argmax().item() == target)
        if (sample_index + 1) % 25 == 0:
            print(f"accuracy {sample_index + 1}/{len(samples)}", flush=True)
    count = len(samples)
    return (
        {
            "samples": count,
            "curve": [
                {
                    "timestep": timestep + 1,
                    "correct": correct[timestep],
                    "top1": 100.0 * correct[timestep] / count,
                }
                for timestep in range(8)
            ],
        },
        all_logits,
        targets,
    )


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.samples <= 0 or args.rounds <= 0 or args.warmup < 0:
        raise ValueError("samples/rounds must be positive and warmup nonnegative")
    for path in (args.checkpoint, args.snn_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.output.resolve() == args.logits_output.resolve():
        raise ValueError("--output and --logits-output must differ")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("the Orin serial benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    os.environ.update(experiment.PRODUCTION_ENVIRONMENT)

    internal_variant = LOGICAL_TO_INTERNAL[args.variant]
    resources: dict[str, Any] = {}
    resources["startup"] = require_available(
        "startup", args.min_system_available_mib
    )

    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    resources["samples_loaded"] = require_available(
        "samples_loaded", args.min_system_available_mib
    )
    capture_input = samples[0]["images"].to(dtype=torch.float16)

    print(f"building {args.variant} ({internal_variant})", flush=True)
    with harness.variant_environment(
        internal_variant,
        args.candidate_mode,
        args.candidate_elide_auxiliary,
    ):
        runtime, model = harness.make_variant(
            args.checkpoint,
            device,
            internal_variant,
            args.candidate_mode,
            args.candidate_elide_auxiliary,
            args.snn_checkpoint,
        )
        resources["model_ready"] = require_available(
            "model_ready", args.min_system_available_mib
        )
        print(f"capturing {args.variant} CUDA graphs", flush=True)
        runner = DeviceTailEarlyExitCUDAGraph.capture(
            model,
            capture_input,
            8,
            warmup_requests=args.capture_warmup,
        )
        variant_environment = harness.snapshot_variant_environment()

    resources["captured"] = require_available(
        "captured", args.min_system_available_mib
    )
    fixed = benchmark_fixed_horizons(
        runner, capture_input, args.warmup, args.rounds
    )
    accuracy, logits, targets = benchmark_accuracy(
        runner, samples, internal_variant
    )
    replay_invariants = runner.validate_replay_invariants()
    resources["completed"] = resource_snapshot(device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.logits_output.parent.mkdir(parents=True, exist_ok=True)
    logits_payload = {
        "schema_version": 1,
        "variant": args.variant,
        "source_indices": source_indices,
        "targets": targets,
        "logits": logits,
    }
    torch.save(logits_payload, args.logits_output)

    payload = {
        "schema_version": 1,
        "experiment": "snn_orin_capacity_safe_single_variant",
        "protocol": "separate_process_single_resident_model_unpaired_timing",
        "variant": args.variant,
        "internal_variant": internal_variant,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "snn_checkpoint": str(args.snn_checkpoint.resolve()),
        "snn_checkpoint_sha256": sha256_file(args.snn_checkpoint),
        "data": str(args.data.resolve()),
        "samples": args.samples,
        "seed": args.seed,
        "source_indices": source_indices,
        "source_indices_sha256": sha256_indices(source_indices),
        "warmup": args.warmup,
        "rounds": args.rounds,
        "capture_warmup": args.capture_warmup,
        "fixed_horizon": fixed,
        "accuracy": accuracy,
        "logits_artifact": str(args.logits_output.resolve()),
        "logits_artifact_sha256": sha256_file(args.logits_output),
        "variant_environment": variant_environment,
        "runtime_metadata": jsonable(runtime.metadata),
        "runtime_counters_after_capture": jsonable(runtime.counters),
        "capture_contract": jsonable(runner.contract),
        "dtype_audit": benchmark.dtype_audit(runtime, model, runner),
        "replay_invariants": replay_invariants,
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
