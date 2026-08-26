#!/usr/bin/env python3
"""Formal multiway benchmark for production-derived ternary Projection cores."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import benchmark_projection_ternary_orin as common  # noqa: E402
from torch_extension import native_bgemm as native_module  # noqa: E402
from torch_extension import native_w4_bgemm as native_w4_module  # noqa: E402
from torch_extension.native_bgemm import pack_a2  # noqa: E402
from torch_extension.native_w4_bgemm import pack_w4  # noqa: E402


EXTENSIONS = {
    "cutlass_w4a4": (common.P4_NAME, 0),
    "t1_m128n64_complement": (common.TERNARY_NAME, 1),
    "t11_production_m32n64_dual": (
        "binary_neuron_projection_w4a2_orin_production_core_v1",
        11,
    ),
    "t12_balanced_m64n64_dual": (
        "binary_neuron_projection_w4a2_orin_balanced_m64n64_v1",
        12,
    ),
    "t14_balanced_m64n64_complement": (
        "binary_neuron_projection_w4a2_orin_complement_m64n64_v1",
        14,
    ),
}
PRIMARY = "t14_balanced_m64n64_complement"
PREVIOUS = "t1_m128n64_complement"
PRODUCTION_DUAL = "t11_production_m32n64_dual"
CUTLASS = "cutlass_w4a4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/sks_v1")
    parser.add_argument(
        "--prebuilt-extension-root",
        type=Path,
        default=Path("/home/icrg/.cache/torch_extensions/py310_cu126"),
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--stabilization-ms", type=float, default=1000.0)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--stress-replays", type=int, default=1000)
    parser.add_argument("--repeats", type=int, nargs="*", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "results/projection_orin_ternary_production_core_abba_v2.json",
    )
    return parser.parse_args()


def resources(module: Any, variant_id: int) -> dict[str, Any]:
    keys = (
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
    values = dict(zip(keys, map(int, module.resources(variant_id))))
    values["complement_identity"] = bool(values["complement_identity"])
    values["cache_activation"] = bool(values["cache_activation"])
    return values


def stabilize(
    operations: dict[str, Callable[[], Any]], warmup: int, duration_ms: float
) -> None:
    names = tuple(operations)
    for _ in range(warmup):
        for name in names:
            operations[name]()
    torch.cuda.synchronize()
    deadline = time.monotonic() + duration_ms / 1000.0
    reverse = False
    while time.monotonic() < deadline:
        order = tuple(reversed(names)) if reverse else names
        for _ in range(5):
            for name in order:
                operations[name]()
        torch.cuda.synchronize()
        reverse = not reverse


def symmetric_multiway(
    operations: dict[str, Callable[[], Any]],
    *,
    warmup: int,
    stabilization_ms: float,
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    stabilize(operations, warmup, stabilization_ms)
    names = tuple(operations)
    samples = {name: [] for name in names}
    round_means = {name: [] for name in names}
    for _ in range(rounds):
        forward = {
            name: common.timed_block(operations[name], iterations)
            for name in names
        }
        reverse = {
            name: common.timed_block(operations[name], iterations)
            for name in reversed(names)
        }
        for name in names:
            samples[name].extend((forward[name], reverse[name]))
            round_means[name].append((forward[name] + reverse[name]) / 2.0)
    rows = {}
    for name in names:
        values = samples[name]
        rows[name] = {
            "samples_us": values,
            "median_us": statistics.median(values),
            "cv": statistics.pstdev(values) / statistics.mean(values),
        }
    paired = {}
    for name in names:
        if name == CUTLASS:
            continue
        paired[name] = {
            "cutlass_over_candidate": [
                reference / candidate
                for reference, candidate in zip(
                    round_means[CUTLASS], round_means[name]
                )
            ],
            "median_speedup_vs_cutlass": statistics.median(
                reference / candidate
                for reference, candidate in zip(
                    round_means[CUTLASS], round_means[name]
                )
            ),
        }
    paired["primary_vs_previous"] = {
        "previous_over_primary": [
            previous / primary
            for previous, primary in zip(
                round_means[PREVIOUS], round_means[PRIMARY]
            )
        ],
        "median_speedup": statistics.median(
            previous / primary
            for previous, primary in zip(
                round_means[PREVIOUS], round_means[PRIMARY]
            )
        ),
    }
    paired["primary_vs_production_dual"] = {
        "production_dual_over_primary": [
            baseline / primary
            for baseline, primary in zip(
                round_means[PRODUCTION_DUAL], round_means[PRIMARY]
            )
        ],
        "median_speedup": statistics.median(
            baseline / primary
            for baseline, primary in zip(
                round_means[PRODUCTION_DUAL], round_means[PRIMARY]
            )
        ),
    }
    return {"implementations": rows, "paired": paired}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    implementations = {}
    for name in EXTENSIONS:
        implementations[name] = {
            "median_us": statistics.median(
                row["timing"]["implementations"][name]["median_us"]
                for row in results
            )
        }
    comparisons = {}
    for name in EXTENSIONS:
        if name == CUTLASS:
            continue
        comparisons[f"{name}_vs_cutlass"] = statistics.median(
            row["timing"]["paired"][name]["median_speedup_vs_cutlass"]
            for row in results
        )
    comparisons["primary_vs_previous"] = statistics.median(
        row["timing"]["paired"]["primary_vs_previous"]["median_speedup"]
        for row in results
    )
    comparisons["primary_vs_production_dual"] = statistics.median(
        row["timing"]["paired"]["primary_vs_production_dual"]["median_speedup"]
        for row in results
    )
    return {"implementations": implementations, "comparisons": comparisons}


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(args.warmup, args.iterations, args.rounds, args.stress_replays) < 1:
        raise ValueError("benchmark counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    available = common.memory_snapshot().get("linux_MemAvailable_bytes", 0)
    if available and available < 3 * 1024**3:
        raise RuntimeError("MemAvailable is below the 3 GiB safety gate")

    native = common.load_binary(
        args.prebuilt_extension_root, common.NATIVE_NAME
    )
    modules = {
        name: common.load_binary(args.prebuilt_extension_root, extension)
        for name, (extension, _variant) in EXTENSIONS.items()
    }
    native_module.load_native_extension = lambda **_kwargs: native
    native_w4_module.load_native_extension = lambda **_kwargs: native

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    index = common.matrix_index(manifest)
    all_repeats = sorted(
        item["repeat"]
        for item in manifest["matrices"]
        if item["workload_id"] == common.WORKLOAD_ID
        and item["role"] == "spike"
        and item["encoding"] == "ternary"
    )
    repeats = all_repeats if args.repeats is None else sorted(set(args.repeats))
    properties = torch.cuda.get_device_properties(0)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "production-derived ternary Projection core-only Orin",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "shape_mkn": [197, 768, 768],
            "input": "prepacked ternary P/N and signed W4",
            "output": "preallocated INT32 [197,768]",
            "packing_timed": False,
            "allocation_timed": False,
            "timing": "same-process symmetric forward/reverse CUDA Events",
            "warmup": args.warmup,
            "stabilization_ms": args.stabilization_ms,
            "iterations_per_block": args.iterations,
            "rounds": args.rounds,
        },
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "sm_count": properties.multi_processor_count,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nvpmodel": common.command_output(["nvpmodel", "-q"]),
            "memory_before": common.memory_snapshot(),
            "thermal_before_c": common.thermal_snapshot(),
        },
        "resources": {
            name: resources(modules[name], variant)
            for name, (_extension, variant) in EXTENSIONS.items()
            if name != CUTLASS
        },
        "results": [],
    }
    common.save(args.output, payload)

    retained = None
    for repeat in repeats:
        spike_path = index[(common.WORKLOAD_ID, repeat, "spike", "ternary", 2)]
        weight_path = index[
            (
                common.WORKLOAD_ID,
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
        reference = (activation_i8.float() @ weight_i8.float()).to(torch.int32)
        activation = pack_a2(activation_i8.float(), 1.0, validate=False)
        weight = pack_w4(weight_i8.T.contiguous(), validate=False)
        row_counts = torch.sum(
            activation_i8 < 0, dim=1, dtype=torch.int32
        ).contiguous()
        packed_a4 = common.pack_signed_int4(activation_i8)
        packed_b4 = common.pack_signed_int4(weight_i8.T.contiguous())
        outputs = {name: torch.empty_like(reference) for name in EXTENSIONS}
        operations = {
            CUTLASS: lambda: modules[CUTLASS].gemm_out(
                packed_a4, packed_b4, outputs[CUTLASS], 0
            ),
            PREVIOUS: lambda: modules[PREVIOUS].gemm_out(
                activation.positive,
                activation.negative,
                weight.data,
                row_counts,
                outputs[PREVIOUS],
                1,
            ),
            PRODUCTION_DUAL: lambda: modules[PRODUCTION_DUAL].gemm_out(
                activation.positive,
                activation.negative,
                weight.data,
                outputs[PRODUCTION_DUAL].view(-1)[:197],
                outputs[PRODUCTION_DUAL],
                11,
            ),
            "t12_balanced_m64n64_dual": lambda: modules[
                "t12_balanced_m64n64_dual"
            ].gemm_out(
                activation.positive,
                activation.negative,
                weight.data,
                outputs["t12_balanced_m64n64_dual"].view(-1)[:197],
                outputs["t12_balanced_m64n64_dual"],
                12,
            ),
            PRIMARY: lambda: modules[PRIMARY].gemm_out(
                activation.positive,
                activation.negative,
                weight.data,
                row_counts,
                outputs[PRIMARY],
                14,
            ),
        }
        for operation in operations.values():
            operation()
        torch.cuda.synchronize()
        errors = {
            name: int((output - reference).abs().max())
            for name, output in outputs.items()
        }
        if any(errors.values()):
            raise RuntimeError(f"repeat {repeat} correctness failed: {errors}")
        timing = symmetric_multiway(
            operations,
            warmup=args.warmup,
            stabilization_ms=args.stabilization_ms,
            iterations=args.iterations,
            rounds=args.rounds,
        )
        for operation in operations.values():
            operation()
        torch.cuda.synchronize()
        post_errors = {
            name: int((output - reference).abs().max())
            for name, output in outputs.items()
        }
        if any(post_errors.values()):
            raise RuntimeError(
                f"repeat {repeat} post-timing correctness failed: {post_errors}"
            )
        payload["results"].append(
            {
                "repeat": repeat,
                "spike_density": float(np.count_nonzero(activation_np))
                / activation_np.size,
                "max_abs_errors": post_errors,
                "timing": timing,
            }
        )
        common.save(args.output, payload)
        retained = (operations[PRIMARY], outputs[PRIMARY], reference)
        print(
            f"repeat={repeat} exact=True "
            + " ".join(
                f"{name}={row['median_us']:.3f}us"
                for name, row in timing["implementations"].items()
            ),
            flush=True,
        )

    payload["summary"] = summarize(payload["results"])
    assert retained is not None
    primary_operation, primary_output, reference = retained
    for _ in range(args.stress_replays):
        primary_operation()
    torch.cuda.synchronize()
    stress_error = int((primary_output - reference).abs().max())
    if stress_error:
        raise RuntimeError(f"primary stress replay mismatch: {stress_error}")
    payload["stress"] = {
        "synchronized_replays": args.stress_replays,
        "max_abs_error": stress_error,
    }
    payload["environment"]["memory_after"] = common.memory_snapshot()
    payload["environment"]["thermal_after_c"] = common.thermal_snapshot()
    common.save(args.output, payload)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
