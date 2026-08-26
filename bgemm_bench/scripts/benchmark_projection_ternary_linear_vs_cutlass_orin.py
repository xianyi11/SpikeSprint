#!/usr/bin/env python3
"""Compare the actual production ternary linear directly with CUTLASS."""

from __future__ import annotations

import argparse
import json
import os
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
from benchmark_projection_ternary_endpoint_orin import (  # noqa: E402
    production_config,
)
from torch_extension import native_bgemm as native_module  # noqa: E402
from torch_extension import native_w4_bgemm as native_w4_module  # noqa: E402
from torch_extension.native_bgemm import pack_a2  # noqa: E402
from torch_extension.native_w4_bgemm import pack_w4  # noqa: E402


CUTLASS = "cutlass_w4a4_fp16_linear"
PRODUCTION = "production_w4a2_fp16_linear"
T14 = "t14_w4a2_core_plus_fp16_epilogue"
NAMES = (CUTLASS, PRODUCTION, T14)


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
    parser.add_argument("--repeats", type=int, nargs="*", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "results/projection_orin_ternary_linear_vs_cutlass_abba_v1.json",
    )
    return parser.parse_args()


def stabilize(
    operations: dict[str, Callable[[], Any]], warmup: int, duration_ms: float
) -> None:
    for _ in range(warmup):
        for name in NAMES:
            operations[name]()
    torch.cuda.synchronize()
    deadline = time.monotonic() + duration_ms / 1000.0
    reverse = False
    while time.monotonic() < deadline:
        order = tuple(reversed(NAMES)) if reverse else NAMES
        for _ in range(5):
            for name in order:
                operations[name]()
        torch.cuda.synchronize()
        reverse = not reverse


def measure(
    operations: dict[str, Callable[[], Any]],
    *,
    warmup: int,
    stabilization_ms: float,
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    stabilize(operations, warmup, stabilization_ms)
    samples = {name: [] for name in NAMES}
    means = {name: [] for name in NAMES}
    for _ in range(rounds):
        forward = {
            name: common.timed_block(operations[name], iterations)
            for name in NAMES
        }
        reverse = {
            name: common.timed_block(operations[name], iterations)
            for name in reversed(NAMES)
        }
        for name in NAMES:
            samples[name].extend((forward[name], reverse[name]))
            means[name].append((forward[name] + reverse[name]) / 2.0)
    implementations = {
        name: {
            "samples_us": values,
            "median_us": statistics.median(values),
            "cv": statistics.pstdev(values) / statistics.mean(values),
        }
        for name, values in samples.items()
    }
    comparisons = {}
    for candidate in (PRODUCTION, T14):
        comparisons[f"{candidate}_vs_cutlass"] = {
            "cutlass_over_candidate": [
                cutlass / value
                for cutlass, value in zip(means[CUTLASS], means[candidate])
            ],
            "median_speedup": statistics.median(
                cutlass / value
                for cutlass, value in zip(means[CUTLASS], means[candidate])
            ),
        }
    comparisons["t14_vs_production"] = {
        "production_over_t14": [
            production / t14
            for production, t14 in zip(means[PRODUCTION], means[T14])
        ],
        "median_speedup": statistics.median(
            production / t14
            for production, t14 in zip(means[PRODUCTION], means[T14])
        ),
    }
    return {"implementations": implementations, "comparisons": comparisons}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    implementations = {
        name: {
            "median_us": statistics.median(
                row["timing"]["implementations"][name]["median_us"]
                for row in results
            )
        }
        for name in NAMES
    }
    comparisons = {}
    for key in (
        f"{PRODUCTION}_vs_cutlass",
        f"{T14}_vs_cutlass",
        "t14_vs_production",
    ):
        comparisons[key] = statistics.median(
            row["timing"]["comparisons"][key]["median_speedup"]
            for row in results
        )
    return {"implementations": implementations, "comparisons": comparisons}


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(args.warmup, args.iterations, args.rounds) < 1:
        raise ValueError("benchmark counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    available = common.memory_snapshot().get("linux_MemAvailable_bytes", 0)
    if available and available < 3 * 1024**3:
        raise RuntimeError("MemAvailable is below the 3 GiB safety gate")
    os.environ.update(production_config())

    native = common.load_binary(
        args.prebuilt_extension_root, common.NATIVE_NAME
    )
    p4 = common.load_binary(args.prebuilt_extension_root, common.P4_NAME)
    t14 = common.load_binary(
        args.prebuilt_extension_root,
        "binary_neuron_projection_w4a2_orin_complement_m64n64_v1",
    )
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
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "actual ternary production linear vs CUTLASS on Orin",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "shape_mkn": [197, 768, 768],
            "output": "FP16 linear output [197,768]",
            "packing_timed": False,
            "allocation_timed": False,
            "cutlass_path": "CUTLASS INT32 GEMM + required FP16 epilogue",
            "production_path": "actual native W4A2 fused-scale FP16 linear",
            "t14_path": "T14 INT32 core + the same required FP16 epilogue",
            "timing": "same-process symmetric forward/reverse CUDA Events",
            "warmup": args.warmup,
            "stabilization_ms": args.stabilization_ms,
            "iterations_per_block": args.iterations,
            "rounds": args.rounds,
        },
        "production_config": production_config(),
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nvpmodel": common.command_output(["nvpmodel", "-q"]),
            "memory_before": common.memory_snapshot(),
            "thermal_before_c": common.thermal_snapshot(),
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
        reference = (
            activation_i8.float() @ weight_i8.float()
        ).to(torch.float16)
        activation = pack_a2(activation_i8.float(), 1.0, validate=False)
        weight = pack_w4(weight_i8.T.contiguous(), validate=False)
        row_counts = torch.sum(
            activation_i8 < 0, dim=1, dtype=torch.int32
        ).contiguous()
        packed_a4 = common.pack_signed_int4(activation_i8)
        packed_b4 = common.pack_signed_int4(weight_i8.T.contiguous())
        scale_fp16 = torch.ones(768, device="cuda", dtype=torch.float16)
        scale_fp32 = torch.ones(768, device="cuda", dtype=torch.float32)
        cutlass_accumulator = torch.empty(
            (197, 768), device="cuda", dtype=torch.int32
        )
        cutlass_output = torch.empty_like(reference)
        t14_accumulator = torch.empty_like(cutlass_accumulator)
        t14_output = torch.empty_like(reference)
        production_output: torch.Tensor | None = None

        def cutlass_linear() -> None:
            p4.linear_out(
                packed_a4,
                packed_b4,
                scale_fp32,
                None,
                None,
                cutlass_accumulator,
                cutlass_output,
                1.0,
                0,
            )

        def production_linear() -> torch.Tensor:
            return native.w4a2_linear_packed(
                activation.positive,
                activation.negative,
                weight.data,
                scale_fp16,
                None,
                1.0,
                197,
                768,
                768,
                0,
                activation.tile_list,
                activation.tile_count,
                activation.fine_flags,
                activation.positive_fine_flags,
                activation.negative_fine_flags,
            )

        def t14_linear() -> None:
            t14.gemm_out(
                activation.positive,
                activation.negative,
                weight.data,
                row_counts,
                t14_accumulator,
                14,
            )
            p4.epilogue_out_fp16(
                t14_accumulator,
                scale_fp32,
                None,
                None,
                t14_output,
                1.0,
            )

        operations = {
            CUTLASS: cutlass_linear,
            PRODUCTION: production_linear,
            T14: t14_linear,
        }
        cutlass_linear()
        production_output = production_linear()
        t14_linear()
        torch.cuda.synchronize()
        errors = {
            CUTLASS: float((cutlass_output - reference).abs().max()),
            PRODUCTION: float((production_output - reference).abs().max()),
            T14: float((t14_output - reference).abs().max()),
        }
        if any(errors.values()):
            raise RuntimeError(f"repeat {repeat} correctness failed: {errors}")
        timing = measure(
            operations,
            warmup=args.warmup,
            stabilization_ms=args.stabilization_ms,
            iterations=args.iterations,
            rounds=args.rounds,
        )
        cutlass_linear()
        production_output = production_linear()
        t14_linear()
        torch.cuda.synchronize()
        post_errors = {
            CUTLASS: float((cutlass_output - reference).abs().max()),
            PRODUCTION: float((production_output - reference).abs().max()),
            T14: float((t14_output - reference).abs().max()),
        }
        if any(post_errors.values()):
            raise RuntimeError(
                f"repeat {repeat} post-timing correctness failed: {post_errors}"
            )
        payload["results"].append(
            {"repeat": repeat, "max_abs_errors": post_errors, "timing": timing}
        )
        common.save(args.output, payload)
        retained = (
            activation,
            weight,
            row_counts,
            cutlass_accumulator,
            cutlass_output,
            t14_accumulator,
            t14_output,
            production_output,
        )
        print(
            f"repeat={repeat} exact=True "
            + " ".join(
                f"{name}={row['median_us']:.3f}us"
                for name, row in timing["implementations"].items()
            ),
            flush=True,
        )

    _ = retained
    payload["summary"] = summarize(payload["results"])
    payload["environment"]["memory_after"] = common.memory_snapshot()
    payload["environment"]["thermal_after_c"] = common.thermal_snapshot()
    common.save(args.output, payload)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
