#!/usr/bin/env python3
"""Formal Orin ABBA benchmark for ternary ImageNet Projection."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch_extension import native_bgemm as native_module  # noqa: E402
from torch_extension import native_w4_bgemm as native_w4_module  # noqa: E402
from torch_extension.native_bgemm import pack_a2  # noqa: E402
from torch_extension.native_w4_bgemm import pack_w4  # noqa: E402
from torch_extension.projection_w4a2 import VARIANTS  # noqa: E402


WORKLOAD_ID = "imagenet_vit_base_projection"
NATIVE_NAME = "binary_neuron_w5a1_bgemm_v7"
P4_NAME = "binary_neuron_p4_w4a4_v7"
TERNARY_NAME = "binary_neuron_projection_w4a2_orin_v1"
GLOBAL_A_NAME = "binary_neuron_projection_w4a2_orin_global_a_v1"
GLOBAL_A_VARIANT = "t5_complement_global_a_m4n2"
GLOBAL_A_VARIANT_ID = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/sks_v1")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/projection_orin_ternary_horner_abba_v1.json",
    )
    parser.add_argument(
        "--prebuilt-extension-root",
        type=Path,
        default=Path("/home/icrg/.cache/torch_extensions/py310_cu126"),
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--stabilization-ms", type=float, default=1000.0)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--abba-rounds", type=int, default=9)
    parser.add_argument("--stress-replays", type=int, default=1000)
    parser.add_argument("--repeats", type=int, nargs="*", default=None)
    return parser.parse_args()


def load_binary(root: Path, name: str):
    path = root / name / f"{name}.so"
    if not path.is_file():
        raise FileNotFoundError(f"prebuilt extension is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = (completed.stdout + completed.stderr).strip()
    return value or None


def memory_snapshot() -> dict[str, int]:
    free_cuda, total_cuda = torch.cuda.mem_get_info()
    values = {
        "cuda_free_bytes": int(free_cuda),
        "cuda_total_bytes": int(total_cuda),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemAvailable", "SwapFree", "SwapTotal"}:
                values[f"linux_{key}_bytes"] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return values


def thermal_snapshot() -> dict[str, float]:
    values: dict[str, float] = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            name = (zone / "type").read_text().strip()
            raw = float((zone / "temp").read_text().strip())
        except (OSError, TypeError, ValueError):
            continue
        values[name] = raw / 1000.0 if raw > 1000.0 else raw
    return values


def pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    encoded = torch.bitwise_and(values.to(torch.int16), 0xF).to(torch.uint8)
    return torch.bitwise_or(
        encoded[:, 0::2], encoded[:, 1::2] << 4
    ).contiguous()


def timed_block(operation: Callable[[], Any], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / iterations


def stabilize(
    operations: tuple[Callable[[], Any], ...], warmup: int, duration_ms: float
) -> None:
    for _ in range(warmup):
        for operation in operations:
            operation()
    torch.cuda.synchronize()
    deadline = time.monotonic() + duration_ms / 1000.0
    while time.monotonic() < deadline:
        for _ in range(10):
            for operation in operations:
                operation()
        torch.cuda.synchronize()


def abba_latency(
    cutlass: Callable[[], Any],
    candidate: Callable[[], Any],
    *,
    warmup: int,
    stabilization_ms: float,
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    stabilize((cutlass, candidate), warmup, stabilization_ms)
    cutlass_samples: list[float] = []
    candidate_samples: list[float] = []
    quartet_speedups: list[float] = []
    for _ in range(rounds):
        a1 = timed_block(cutlass, iterations)
        b1 = timed_block(candidate, iterations)
        b2 = timed_block(candidate, iterations)
        a2 = timed_block(cutlass, iterations)
        cutlass_samples.extend((a1, a2))
        candidate_samples.extend((b1, b2))
        quartet_speedups.append(((a1 + a2) / 2.0) / ((b1 + b2) / 2.0))
    return {
        "cutlass_samples_us": cutlass_samples,
        "candidate_samples_us": candidate_samples,
        "quartet_speedups": quartet_speedups,
        "cutlass_median_us": statistics.median(cutlass_samples),
        "candidate_median_us": statistics.median(candidate_samples),
        "speedup_vs_cutlass": statistics.median(quartet_speedups),
        "candidate_cv": statistics.pstdev(candidate_samples)
        / statistics.mean(candidate_samples),
    }


def standalone_latency(
    operation: Callable[[], Any],
    *,
    warmup: int,
    stabilization_ms: float,
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    stabilize((operation,), warmup, stabilization_ms)
    samples = [timed_block(operation, iterations) for _ in range(2 * rounds)]
    return {
        "samples_us": samples,
        "median_us": statistics.median(samples),
        "cv": statistics.pstdev(samples) / statistics.mean(samples),
    }


def matrix_index(manifest: dict[str, Any]) -> dict[tuple[Any, ...], Path]:
    return {
        (
            item["workload_id"],
            item["repeat"],
            item["role"],
            item["encoding"],
            item.get("bit_width"),
        ): Path(item["path"])
        for item in manifest["matrices"]
    }


def save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if min(args.iterations, args.abba_rounds, args.stress_replays) < 1:
        raise ValueError("timing and stress counts must be positive")
    available = memory_snapshot().get("linux_MemAvailable_bytes", 0)
    if available and available < 3 * 1024**3:
        raise RuntimeError("MemAvailable is below the 3 GiB safety gate")

    native = load_binary(args.prebuilt_extension_root, NATIVE_NAME)
    p4 = load_binary(args.prebuilt_extension_root, P4_NAME)
    ternary = load_binary(args.prebuilt_extension_root, TERNARY_NAME)
    global_a = load_binary(args.prebuilt_extension_root, GLOBAL_A_NAME)
    native_module.load_native_extension = lambda **_kwargs: native
    native_w4_module.load_native_extension = lambda **_kwargs: native

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    index = matrix_index(manifest)
    all_repeats = sorted(
        item["repeat"]
        for item in manifest["matrices"]
        if item["workload_id"] == WORKLOAD_ID
        and item["role"] == "spike"
        and item["encoding"] == "ternary"
    )
    repeats = all_repeats if args.repeats is None else sorted(set(args.repeats))
    variant, variant_id = next(iter(VARIANTS.items()))
    resource_keys = (
        "variant_id",
        "threads",
        "dynamic_smem_bytes",
        "registers_per_thread",
        "local_bytes_per_thread",
        "active_ctas_per_sm",
        "grid_x",
        "grid_y",
        "cta_m",
        "cta_n",
        "stages",
        "complement_identity",
        "cache_activation",
        "binary_version",
        "ptx_version",
    )
    resource = dict(zip(resource_keys, map(int, ternary.resources(variant_id))))
    resource["variant"] = variant
    global_a_resource = dict(
        zip(resource_keys, map(int, global_a.resources(GLOBAL_A_VARIANT_ID)))
    )
    global_a_resource["variant"] = GLOBAL_A_VARIANT

    properties = torch.cuda.get_device_properties(0)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "ImageNet Projection ternary W4A2 Orin complement Horner",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "shape": [197, 768, 768],
            "core_input": "prepacked ternary P/N A2 and signed W4",
            "core_output": "preallocated INT32 [197,768]",
            "packing_timed": False,
            "negative_row_count_producer_timed": False,
            "allocation_timed": False,
            "timing": "same-process CUDA Events, CUTLASS/Ours ABBA quartets",
            "legacy_note": (
                "legacy W4A2 is separately timed with its production FP16 "
                "epilogue and returned output allocation; it is not the "
                "same core-only contract"
            ),
            "warmup": args.warmup,
            "stabilization_ms": args.stabilization_ms,
            "iterations_per_block": args.iterations,
            "abba_rounds": args.abba_rounds,
        },
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "sm_count": properties.multi_processor_count,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nvpmodel": command_output(["nvpmodel", "-q"]),
            "jetson_clocks": command_output(["jetson_clocks", "--show"]),
            "memory_before": memory_snapshot(),
            "thermal_before_c": thermal_snapshot(),
        },
        "resources": {
            variant: resource,
            GLOBAL_A_VARIANT: global_a_resource,
        },
        "results": [],
    }
    save(args.output, payload)

    retained: dict[str, Any] | None = None
    for repeat in repeats:
        spike_path = index[(WORKLOAD_ID, repeat, "spike", "ternary", 2)]
        weight_path = index[
            (
                WORKLOAD_ID,
                repeat,
                "weight",
                "signed_int4_twos_complement_range",
                4,
            )
        ]
        activation_np = np.load(args.dataset / spike_path, allow_pickle=False)
        weight_np = np.load(args.dataset / weight_path, allow_pickle=False)
        activation_i8 = torch.from_numpy(activation_np).cuda()
        weight_i8 = torch.from_numpy(weight_np).cuda()
        reference_i32 = (
            activation_i8.float() @ weight_i8.float()
        ).to(torch.int32)
        reference_fp16 = reference_i32.to(torch.float16)
        packed_activation = pack_a2(
            activation_i8.float(), 1.0, validate=False
        )
        packed_weight = pack_w4(
            weight_i8.T.contiguous(), validate=False
        )
        row_counts = torch.sum(
            activation_i8 < 0, dim=1, dtype=torch.int32
        ).contiguous()
        packed_a4 = pack_signed_int4(activation_i8)
        packed_b4 = pack_signed_int4(weight_i8.T.contiguous())
        cutlass_output = torch.empty_like(reference_i32)
        candidate_output = torch.empty_like(reference_i32)
        global_a_output = torch.empty_like(reference_i32)
        legacy_scale = torch.ones(
            768, dtype=torch.float16, device="cuda"
        )

        cutlass = lambda: p4.gemm_out(
            packed_a4, packed_b4, cutlass_output, 0
        )
        candidate = lambda: ternary.gemm_out(
            packed_activation.positive,
            packed_activation.negative,
            packed_weight.data,
            row_counts,
            candidate_output,
            variant_id,
        )
        global_a_candidate = lambda: global_a.gemm_out(
            packed_activation.positive,
            packed_activation.negative,
            packed_weight.data,
            row_counts,
            global_a_output,
            GLOBAL_A_VARIANT_ID,
        )
        legacy = lambda: native.w4a2_linear_packed(
            packed_activation.positive,
            packed_activation.negative,
            packed_weight.data,
            legacy_scale,
            None,
            1.0,
            197,
            768,
            768,
            0,
            packed_activation.tile_list,
            packed_activation.tile_count,
            packed_activation.fine_flags,
            packed_activation.positive_fine_flags,
            packed_activation.negative_fine_flags,
        )

        candidate()
        global_a_candidate()
        cutlass()
        legacy_output = legacy()
        torch.cuda.synchronize()
        candidate_error = int((candidate_output - reference_i32).abs().max())
        cutlass_error = int((cutlass_output - reference_i32).abs().max())
        global_a_error = int((global_a_output - reference_i32).abs().max())
        legacy_error = float((legacy_output - reference_fp16).abs().max())
        if candidate_error or global_a_error or cutlass_error or legacy_error:
            raise RuntimeError(
                f"correctness failed for repeat {repeat}: "
                f"candidate={candidate_error}, cutlass={cutlass_error}, "
                f"global_a={global_a_error}, legacy={legacy_error}"
            )

        paired = abba_latency(
            cutlass,
            candidate,
            warmup=args.warmup,
            stabilization_ms=args.stabilization_ms,
            iterations=args.iterations,
            rounds=args.abba_rounds,
        )
        global_a_paired_raw = abba_latency(
            candidate,
            global_a_candidate,
            warmup=args.warmup,
            stabilization_ms=args.stabilization_ms,
            iterations=args.iterations,
            rounds=args.abba_rounds,
        )
        global_a_paired = {
            "cached_samples_us": global_a_paired_raw["cutlass_samples_us"],
            "global_a_samples_us": global_a_paired_raw["candidate_samples_us"],
            "quartet_cached_over_global_a": global_a_paired_raw[
                "quartet_speedups"
            ],
            "cached_median_us": global_a_paired_raw["cutlass_median_us"],
            "global_a_median_us": global_a_paired_raw[
                "candidate_median_us"
            ],
            "cached_over_global_a": global_a_paired_raw[
                "speedup_vs_cutlass"
            ],
            "global_a_cv": global_a_paired_raw["candidate_cv"],
        }
        legacy_timing = standalone_latency(
            legacy,
            warmup=args.warmup,
            stabilization_ms=args.stabilization_ms,
            iterations=args.iterations,
            rounds=args.abba_rounds,
        )
        candidate()
        global_a_candidate()
        legacy_output = legacy()
        torch.cuda.synchronize()
        candidate_error_after = int(
            (candidate_output - reference_i32).abs().max()
        )
        legacy_error_after = float(
            (legacy_output - reference_fp16).abs().max()
        )
        global_a_error_after = int(
            (global_a_output - reference_i32).abs().max()
        )
        if candidate_error_after or global_a_error_after or legacy_error_after:
            raise RuntimeError(f"post-timing correctness failed for repeat {repeat}")

        payload["results"].append(
            {
                "repeat": repeat,
                "spike_density": float(np.count_nonzero(activation_np))
                / activation_np.size,
                "negative_density": float(np.count_nonzero(activation_np < 0))
                / activation_np.size,
                "negative_row_count_min": int(row_counts.min()),
                "negative_row_count_max": int(row_counts.max()),
                "candidate_max_abs_error": candidate_error_after,
                "global_a_max_abs_error": global_a_error_after,
                "cutlass_max_abs_error": cutlass_error,
                "legacy_fp16_max_abs_error": legacy_error_after,
                "legacy_fp16": legacy_timing,
                "global_a_abba_vs_cached": global_a_paired,
                **paired,
            }
        )
        save(args.output, payload)
        retained = {
            "activation": packed_activation,
            "weight": packed_weight,
            "row_counts": row_counts,
            "output": candidate_output,
            "reference": reference_i32,
        }
        torch.cuda.empty_cache()

    rows = payload["results"]
    payload["summary"] = {
        "variant": variant,
        "median_candidate_us": statistics.median(
            row["candidate_median_us"] for row in rows
        ),
        "median_cutlass_us": statistics.median(
            row["cutlass_median_us"] for row in rows
        ),
        "median_paired_speedup_vs_cutlass": statistics.median(
            row["speedup_vs_cutlass"] for row in rows
        ),
        "median_legacy_fp16_us": statistics.median(
            row["legacy_fp16"]["median_us"] for row in rows
        ),
        "median_global_a_us": statistics.median(
            row["global_a_abba_vs_cached"]["global_a_median_us"]
            for row in rows
        ),
        "median_cached_over_global_a": statistics.median(
            row["global_a_abba_vs_cached"]["cached_over_global_a"]
            for row in rows
        ),
    }

    assert retained is not None
    maximum = 0
    for _ in range(args.stress_replays):
        ternary.gemm_out(
            retained["activation"].positive,
            retained["activation"].negative,
            retained["weight"].data,
            retained["row_counts"],
            retained["output"],
            variant_id,
        )
    torch.cuda.synchronize()
    maximum = int((retained["output"] - retained["reference"]).abs().max())
    if maximum:
        raise RuntimeError(f"stress replay mismatch: {maximum}")
    payload["stress"] = {
        "repeat": rows[-1]["repeat"],
        "synchronized_replays": args.stress_replays,
        "max_abs_error": maximum,
    }
    payload["environment"]["memory_after"] = memory_snapshot()
    payload["environment"]["thermal_after_c"] = thermal_snapshot()
    save(args.output, payload)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
