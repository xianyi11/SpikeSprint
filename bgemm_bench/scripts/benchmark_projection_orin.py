#!/usr/bin/env python3
"""ABBA evaluation for Orin-specific ImageNet Projection W4A1 kernels."""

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

from torch_extension import p4_w4a4  # noqa: E402
from torch_extension.native_bgemm import pack_a2  # noqa: E402
from torch_extension.native_w4_bgemm import (  # noqa: E402
    pack_w4,
    w4a1_linear_packed,
)
from torch_extension.projection_w4a1 import (  # noqa: E402
    VARIANTS,
    gemm_out,
    linear_out,
    load_projection_extension,
    resources,
)


WORKLOAD_ID = "imagenet_vit_base_projection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/sks_v1")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/projection_orin_ablation.json",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--stabilization-ms", type=float, default=500.0)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--abba-rounds", type=int, default=7)
    parser.add_argument("--repeats", type=int, nargs="*", default=None)
    parser.add_argument(
        "--variants", nargs="*", choices=tuple(VARIANTS), default=None
    )
    parser.add_argument(
        "--contracts",
        nargs="+",
        choices=("core_int32", "layer_fp16"),
        default=("core_int32", "layer_fp16"),
    )
    parser.add_argument(
        "--stress-replays",
        type=int,
        default=1000,
        help="Exact synchronized winner replays after the ablation.",
    )
    parser.add_argument(
        "--prebuilt-extension-root",
        type=Path,
        default=None,
        help=(
            "Load already-built PyTorch extension binaries from this root. "
            "This avoids memory-heavy nvcc rebuilds on constrained Jetson devices."
        ),
    )
    return parser.parse_args()


def install_prebuilt_extensions(root: Path) -> None:
    """Bind known extension binaries without invoking the JIT build system."""

    def load_binary(name: str):
        path = root / name / f"{name}.so"
        if not path.is_file():
            raise FileNotFoundError(f"prebuilt extension is missing: {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot create import spec for {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    native = load_binary("binary_neuron_w5a1_bgemm_v7")
    projection = load_binary("binary_neuron_projection_w4a1_orin_v2")
    p4 = load_binary("binary_neuron_p4_w4a4_v7")

    from torch_extension import native_bgemm as native_module
    from torch_extension import native_w4_bgemm as native_w4_module
    from torch_extension import projection_w4a1 as projection_module

    native_module.load_native_extension = lambda **_kwargs: native
    native_w4_module.load_native_extension = lambda **_kwargs: native
    projection_module.load_projection_extension = lambda **_kwargs: projection
    p4_w4a4.load_p4_w4a4_extension = lambda **_kwargs: p4

    # main() calls the function imported into this module as well.
    global load_projection_extension
    load_projection_extension = projection_module.load_projection_extension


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
            value = float((zone / "temp").read_text().strip())
        except (OSError, TypeError, ValueError):
            continue
        values[name] = value / 1000.0 if value > 1000.0 else value
    return values


def pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    encoded = torch.bitwise_and(values.to(torch.int16), 0xF).to(torch.uint8)
    return torch.bitwise_or(
        encoded[:, 0::2], encoded[:, 1::2] << 4
    ).contiguous()


def timed_block(operation: Callable[[], torch.Tensor], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / iterations


def abba_latency(
    cutlass: Callable[[], torch.Tensor],
    candidate: Callable[[], torch.Tensor],
    *,
    warmup: int,
    stabilization_ms: float,
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        cutlass()
        candidate()
    torch.cuda.synchronize()
    deadline = time.monotonic() + stabilization_ms / 1000.0
    while time.monotonic() < deadline:
        for _ in range(10):
            cutlass()
            candidate()
        torch.cuda.synchronize()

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
        "candidate_cv": (
            statistics.pstdev(candidate_samples)
            / statistics.mean(candidate_samples)
        ),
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


def exact_error(output: torch.Tensor, reference: torch.Tensor) -> float:
    return float((output - reference).abs().max().item())


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if min(args.iterations, args.abba_rounds, args.stress_replays) < 1:
        raise ValueError("iterations, abba-rounds and stress-replays must be positive")
    if args.prebuilt_extension_root is not None:
        install_prebuilt_extensions(args.prebuilt_extension_root)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    index = matrix_index(manifest)
    all_repeats = sorted(
        item["repeat"]
        for item in manifest["matrices"]
        if item["workload_id"] == WORKLOAD_ID
        and item["role"] == "spike"
        and item["encoding"] == "binary"
    )
    repeats = all_repeats if args.repeats is None else sorted(set(args.repeats))
    variants = list(VARIANTS) if args.variants is None else list(args.variants)
    core_variants = [name for name in variants if name != "legacy_transpose"]

    available = memory_snapshot().get("linux_MemAvailable_bytes", 0)
    if available and available < 3 * 1024**3:
        raise RuntimeError("MemAvailable is below the 3 GiB safety gate")

    build_start = time.monotonic()
    projection_extension = load_projection_extension()
    p4_extension = p4_w4a4.load_p4_w4a4_extension()
    build_seconds = time.monotonic() - build_start

    properties = torch.cuda.get_device_properties(0)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "ImageNet Projection W4A1 Orin ablation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "shape": [197, 768, 768],
            "input": "prepacked binary A1 and signed W4",
            "packing_timed": False,
            "allocation_timed": False,
            "core_entrypoint": (
                "direct bound C++/CUDA functions; Python wrapper validation excluded"
            ),
            "timing": "same-process CUDA Events, ABBA quartets",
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
            "build_load_seconds": build_seconds,
            "memory_before": memory_snapshot(),
            "thermal_before_c": thermal_snapshot(),
        },
        "resources": {
            contract: {
                name: resources(name, fp16_output=contract == "layer_fp16")
                for name in (
                    variants if contract == "layer_fp16" else core_variants
                )
            }
            for contract in args.contracts
        },
        "results": [],
    }
    save(args.output, payload)

    retained_cases: dict[int, dict[str, Any]] = {}
    for repeat in repeats:
        spike_path = index[(WORKLOAD_ID, repeat, "spike", "binary", 1)]
        weight_path = index[
            (WORKLOAD_ID, repeat, "weight", "signed_int4_twos_complement_range", 4)
        ]
        activation_np = np.load(args.dataset / spike_path, allow_pickle=False)
        weight_np = np.load(args.dataset / weight_path, allow_pickle=False)
        activation_i8 = torch.from_numpy(activation_np).cuda()
        weight_i8 = torch.from_numpy(weight_np).cuda()
        activation_f32 = activation_i8.float()
        reference_i32 = (activation_f32 @ weight_i8.float()).to(torch.int32)
        reference_fp16 = reference_i32.to(torch.float16)
        packed_activation = pack_a2(activation_f32, 1.0, validate=False)
        packed_weight = pack_w4(weight_i8.T.contiguous(), validate=False)
        packed_a4 = pack_signed_int4(activation_i8)
        packed_b4 = pack_signed_int4(weight_i8.T.contiguous())
        cutlass_accumulator = torch.empty(
            (197, 768), dtype=torch.int32, device="cuda"
        )
        candidate_int32 = torch.empty_like(cutlass_accumulator)
        candidate_fp16 = torch.empty(
            (197, 768), dtype=torch.float16, device="cuda"
        )
        cutlass_fp16 = torch.empty_like(candidate_fp16)
        ours_scale = torch.ones(768, dtype=torch.float16, device="cuda")
        ours_bias = torch.zeros_like(ours_scale)
        cutlass_scale = ours_scale.float()
        cutlass_bias = ours_bias.float()

        operations: dict[str, dict[str, Callable[[], torch.Tensor]]] = {
            "core_int32": {
                # Use the bound C++ entry points directly for the kernel-only
                # contract.  Python dataclass validation otherwise becomes a
                # material fraction of these 10--20 us kernels on Jetson.
                "cutlass": lambda: p4_extension.gemm_out(
                    packed_a4, packed_b4, cutlass_accumulator, 0
                ),
                **{
                    name: (
                        lambda selected=name: projection_extension.gemm_out(
                            packed_activation.positive,
                            packed_weight.data,
                            candidate_int32,
                            VARIANTS[selected],
                        )
                    )
                    for name in core_variants
                },
            },
            "layer_fp16": {
                "cutlass": lambda: p4_w4a4.linear_out(
                    packed_a4,
                    packed_b4,
                    cutlass_scale,
                    cutlass_bias,
                    None,
                    cutlass_accumulator,
                    cutlass_fp16,
                    activation_scale=1.0,
                    backend="cutlass",
                ),
                **{
                    name: (
                        lambda selected=name: linear_out(
                            packed_activation,
                            packed_weight,
                            ours_scale,
                            ours_bias,
                            candidate_fp16,
                            variant=selected,
                        )
                    )
                    for name in variants
                },
            },
        }

        for contract in args.contracts:
            reference = reference_i32 if contract == "core_int32" else reference_fp16
            candidate_output = (
                candidate_int32 if contract == "core_int32" else candidate_fp16
            )
            selected_variants = core_variants if contract == "core_int32" else variants
            for variant in selected_variants:
                operations[contract][variant]()
                operations[contract]["cutlass"]()
                torch.cuda.synchronize()
                candidate_error_before = exact_error(candidate_output, reference)
                cutlass_output = (
                    cutlass_accumulator if contract == "core_int32" else cutlass_fp16
                )
                cutlass_error_before = exact_error(cutlass_output, reference)
                if candidate_error_before != 0 or cutlass_error_before != 0:
                    raise RuntimeError(
                        f"correctness failed before timing: {repeat}/{contract}/"
                        f"{variant}: candidate={candidate_error_before}, "
                        f"cutlass={cutlass_error_before}"
                    )
                timing = abba_latency(
                    operations[contract]["cutlass"],
                    operations[contract][variant],
                    warmup=args.warmup,
                    stabilization_ms=args.stabilization_ms,
                    iterations=args.iterations,
                    rounds=args.abba_rounds,
                )
                operations[contract][variant]()
                torch.cuda.synchronize()
                candidate_error_after = exact_error(candidate_output, reference)
                if candidate_error_after != 0:
                    raise RuntimeError(
                        f"correctness failed after timing: {repeat}/{contract}/"
                        f"{variant}: {candidate_error_after}"
                    )
                payload["results"].append(
                    {
                        "repeat": repeat,
                        "contract": contract,
                        "variant": variant,
                        "candidate_max_abs_error": candidate_error_after,
                        "cutlass_max_abs_error": cutlass_error_before,
                        **timing,
                    }
                )
                save(args.output, payload)

        retained_cases[repeat] = {
            "activation": packed_activation,
            "weight": packed_weight,
            "scale": ours_scale,
            "bias": ours_bias,
            "reference_i32": reference_i32,
            "reference_fp16": reference_fp16,
            "out_i32": candidate_int32,
            "out_fp16": candidate_fp16,
        }
        # Only the last case remains live; earlier tensors become reclaimable.
        if len(retained_cases) > 1:
            retained_cases.pop(next(iter(retained_cases)))
        torch.cuda.empty_cache()

    payload["environment"]["memory_after_ablation"] = memory_snapshot()
    payload["environment"]["thermal_after_ablation_c"] = thermal_snapshot()

    summary: dict[str, Any] = {}
    stress: dict[str, Any] = {}
    last_repeat, case = next(iter(retained_cases.items()))
    for contract in args.contracts:
        contract_rows = [
            row for row in payload["results"] if row["contract"] == contract
        ]
        medians: dict[str, float] = {}
        normalized_speedups: dict[str, float] = {}
        for variant in {
            row["variant"] for row in contract_rows
        }:
            medians[variant] = statistics.median(
                row["candidate_median_us"]
                for row in contract_rows
                if row["variant"] == variant
            )
            normalized_speedups[variant] = statistics.median(
                row["speedup_vs_cutlass"]
                for row in contract_rows
                if row["variant"] == variant
            )
        winner = max(normalized_speedups, key=normalized_speedups.get)
        summary[contract] = {
            "winner": winner,
            "winner_median_speedup_vs_cutlass": normalized_speedups[winner],
            "variants": {
                variant: {
                    "median_candidate_us": medians[variant],
                    "median_speedup_vs_paired_cutlass": normalized_speedups[variant],
                }
                for variant in sorted(normalized_speedups)
            },
        }
        reference = (
            case["reference_i32"]
            if contract == "core_int32"
            else case["reference_fp16"]
        )
        output = case["out_i32"] if contract == "core_int32" else case["out_fp16"]
        maximum = 0.0
        for _ in range(args.stress_replays):
            if contract == "core_int32":
                projection_extension.gemm_out(
                    case["activation"].positive,
                    case["weight"].data,
                    output,
                    VARIANTS[winner],
                )
            else:
                linear_out(
                    case["activation"],
                    case["weight"],
                    case["scale"],
                    case["bias"],
                    output,
                    variant=winner,
                )
            torch.cuda.synchronize()
            maximum = max(maximum, exact_error(output, reference))
            if maximum != 0:
                raise RuntimeError(
                    f"stress failure: {contract}/{winner}: {maximum}"
                )
        stress[contract] = {
            "repeat": last_repeat,
            "winner": winner,
            "replays": args.stress_replays,
            "maximum_abs_error": maximum,
        }
    payload["summary"] = summary
    payload["stress"] = stress

    # Record the allocating production route as context, never as the fair
    # preallocated candidate used to select a winner.
    if "layer_fp16" in args.contracts:
        current = lambda: w4a1_linear_packed(
            case["activation"],
            case["weight"],
            case["scale"],
            case["bias"],
            polarity="positive",
            validate_packed=False,
            validate_binary=False,
        )
        for _ in range(args.warmup):
            current()
        torch.cuda.synchronize()
        payload["production_allocating_context"] = {
            "repeat": last_repeat,
            "latency_us": statistics.median(
                timed_block(current, args.iterations) for _ in range(args.abba_rounds)
            ),
            "allocation_is_timed": True,
        }

    payload["environment"]["memory_final"] = memory_snapshot()
    payload["environment"]["thermal_final_c"] = thermal_snapshot()
    save(args.output, payload)
    print(json.dumps({
        "output": str(args.output),
        "stress": stress,
        "memory_final": payload["environment"]["memory_final"],
    }, indent=2))


if __name__ == "__main__":
    main()
