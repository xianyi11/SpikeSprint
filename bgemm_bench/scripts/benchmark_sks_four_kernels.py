#!/usr/bin/env python3
"""Evaluate CUTLASS, BitBLAS, APNN-TC and SpikeSprint on SKS signed W4.

The timed region contains only the prepacked GEMM (plus the mandatory APNN
signed/ternary correction).  NPY loading, H2D copies, packing, JIT compilation
and correctness reference construction are setup costs and are reported but
never charged to kernel latency.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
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
from torch_extension.native_bgemm import pack_a2, load_native_extension  # noqa: E402
from torch_extension.native_w4_bgemm import (  # noqa: E402
    pack_w4,
    w4a1_linear_packed,
    w4a2_linear_packed,
)
from torch_extension.sks_apnn_w4 import (  # noqa: E402
    APNNWorkspace,
    gemm_complete_out,
    load_sks_apnn_extension,
    pack_sks_apnn_w4,
)
from torch_extension.projection_w4a1 import (  # noqa: E402
    PRODUCTION_LAYER_VARIANT,
    VARIANTS as PROJECTION_VARIANTS,
    linear_out as projection_linear_out,
)


BACKENDS = ("cutlass", "bitblas", "apnn_tc", "ours")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/sks_v1")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/sks_four_kernel_w4_orin.json",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--stabilization-ms", type=float, default=200.0,
        help="Untimed per-backend GPU warmup used to settle Jetson DVFS.",
    )
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument(
        "--correctness-replays", type=int, default=5,
        help="Exact checks before and after timing for every backend/case.",
    )
    parser.add_argument(
        "--repeats", type=int, nargs="*", default=None,
        help="Dataset repeat IDs; default evaluates every generated repeat.",
    )
    parser.add_argument(
        "--workloads", nargs="*", default=None,
        help="Optional workload IDs; default evaluates all eight real shapes.",
    )
    parser.add_argument(
        "--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS),
    )
    return parser.parse_args()


def check_args(args: argparse.Namespace) -> None:
    if (args.warmup < 0 or args.stabilization_ms < 0
            or args.iterations <= 0 or args.batches <= 0
            or args.correctness_replays <= 0):
        raise ValueError(
            "warmup/stabilization-ms must be nonnegative; iterations/batches/"
            "correctness-replays positive"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("SKS four-kernel evaluation requires CUDA")
    manifest = args.dataset / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"SKS manifest is missing: {manifest}")


def git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command, check=False, text=True, capture_output=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (completed.stdout + completed.stderr).strip()
    return output or None


def thermal_snapshot() -> dict[str, float]:
    values: dict[str, float] = {}
    thermal_root = Path("/sys/class/thermal")
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        try:
            name = (zone / "type").read_text().strip()
            temperature = float((zone / "temp").read_text().strip())
        except (OSError, TypeError, ValueError):
            continue
        if temperature > 1000.0:
            temperature /= 1000.0
        values[name] = temperature
    return values


def memory_snapshot(device: torch.device) -> dict[str, int]:
    free_gpu, total_gpu = torch.cuda.mem_get_info(device)
    meminfo: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemAvailable", "SwapFree", "SwapTotal"}:
                meminfo[key] = int(value.strip().split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return {
        "cuda_free_bytes": int(free_gpu),
        "cuda_total_bytes": int(total_gpu),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved(device)),
        **{f"linux_{key}_bytes": value for key, value in meminfo.items()},
    }


def pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    if values.dtype != torch.int8 or values.dim() != 2:
        raise TypeError("signed INT4 pack input must be 2-D INT8")
    if values.size(1) % 2:
        raise ValueError("signed INT4 K must be even")
    encoded = torch.bitwise_and(values.to(torch.int16), 0xF).to(torch.uint8)
    return torch.bitwise_or(encoded[:, 0::2], encoded[:, 1::2] << 4).contiguous()


def event_latency_us(
    operation: Callable[[], torch.Tensor], *, warmup: int, iterations: int,
    batches: int, stabilization_ms: float,
) -> tuple[float, list[float]]:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    stabilization_deadline = time.monotonic() + stabilization_ms / 1000.0
    stabilization_chunk = max(warmup, 10)
    while time.monotonic() < stabilization_deadline:
        for _ in range(stabilization_chunk):
            operation()
        torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(batches):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)) * 1000.0 / iterations)
    return statistics.median(samples), samples


def save_incremental(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_index(manifest: dict[str, Any]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {
        (record["workload_id"], record["repeat"], record["role"],
         record["encoding"], record.get("bit_width")): record
        for record in manifest["matrices"]
    }


def matrix_record(
    index: dict[tuple[Any, ...], dict[str, Any]], workload_id: str,
    repeat: int, role: str, encoding: str, bit_width: int,
) -> dict[str, Any]:
    return index[(workload_id, repeat, role, encoding, bit_width)]


def maximum_error(output: torch.Tensor, reference: torch.Tensor) -> int:
    if output.dtype.is_floating_point:
        difference = output.float() - reference.float()
        return int(torch.max(torch.abs(difference)).item())
    difference = output.to(torch.int64) - reference.to(torch.int64)
    return int(torch.max(torch.abs(difference)).item())


def main() -> None:
    args = parse_args()
    check_args(args)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if manifest.get("gemm_contract") != "A[M,K] @ W[K,N] -> C[M,N]":
        raise ValueError("unexpected SKS GEMM contract")
    index = build_index(manifest)
    repeats = (
        sorted(set(args.repeats)) if args.repeats is not None
        else list(range(int(manifest["generation"]["repeats"])))
    )
    selected_ids = set(args.workloads) if args.workloads else None
    workloads = [
        item for item in manifest["workloads"]
        if selected_ids is None or item["id"] in selected_ids
    ]
    if selected_ids is not None and {item["id"] for item in workloads} != selected_ids:
        raise ValueError("--workloads contains an unknown workload ID")

    # Compile/load each extension before allocating the first case.  The
    # external BitBLAS operators are shape-JITed during setup on first use.
    build_start = time.monotonic()
    if "cutlass" in args.backends:
        p4_w4a4.load_p4_w4a4_extension()
    if "ours" in args.backends:
        load_native_extension()
    if "apnn_tc" in args.backends:
        load_sks_apnn_extension()
    torch.cuda.synchronize()
    build_seconds = time.monotonic() - build_start

    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "sks_four_kernel_signed_w4",
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "dataset": str(args.dataset.resolve()),
            "dataset_version": manifest["version"],
            "gemm_contract": manifest["gemm_contract"],
            "common_weight_bit_width": 4,
            "spike_encodings": ["binary", "ternary"],
            "repeats": repeats,
            "warmup": args.warmup,
            "untimed_dvfs_stabilization_ms": args.stabilization_ms,
            "iterations_per_batch": args.iterations,
            "timing_batches": args.batches,
            "correctness_replays_before_and_after": args.correctness_replays,
            "statistic": "median of per-batch CUDA-event means",
            "timed_region": "prepacked algorithm-complete GEMM",
            "excluded": ["NPY I/O", "H2D", "packing", "JIT/build", "reference"],
            "logical_tops": "2*M*N*K/latency; dense-equivalent operation count",
            "apnn_semantics": (
                "official v78 unsigned W1A4 core; u=w+8 correction; ternary "
                "uses P and N core launches plus fused signed correction"
            ),
            "ours_semantics": (
                "production signed BMMA routing selected by an exact route "
                "shootout: binary M=197 uses the positive-only W4A1 K256 "
                "consumer; binary M=1600 and all ternary cases use dense "
                "W4A2; random 10% element sparsity did not create skippable "
                "fine tiles, so sign-aware was rejected"
            ),
            "bitblas_orin_schedule": (
                "native s4.s4.s32 MMA; CTA 32x32xK64; one warp; "
                "num_stages=0; upstream 64x64 four-warp num_stages=2 was "
                "rejected after nondeterministic exact-integer failures"
            ),
            "bitblas_schedule_qualification": (
                "final adapter: 0 errors in 1000 consecutive launches on "
                "197x768x768 repeat-3 binary; upstream default: 132/1000 "
                "launches failed the same exact check"
            ),
            "backend_order": "rotated by repeat and spike encoding",
        },
        "environment": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "multiprocessor_count": torch.cuda.get_device_properties(device).multi_processor_count,
            "build_load_seconds": build_seconds,
            "sources": {
                "cutlass": git_revision(ROOT / "third_party/p4/cutlass"),
                "bitblas": git_revision(ROOT / "third_party/p4/BitBLAS"),
                "apnn_tc": git_revision(ROOT / "third_party/p4/APNN-TC"),
            },
            "nvpmodel": command_output(["nvpmodel", "-q"]),
            "jetson_clocks": command_output(["jetson_clocks", "--show"]),
            "l4t_release": command_output(["head", "-n", "1", "/etc/nv_tegra_release"]),
            "thermal_before_cases_c": thermal_snapshot(),
            "memory_before_cases": memory_snapshot(device),
        },
        "results": [],
    }
    save_incremental(args.output, payload)

    total_cases = len(workloads) * len(repeats) * 2
    case_number = 0
    for workload in workloads:
        workload_id = workload["id"]
        m, k, n = (int(workload[name]) for name in ("m", "k", "n"))
        logical_operations = 2 * m * n * k
        for repeat in repeats:
            weight_meta = matrix_record(
                index, workload_id, repeat, "weight",
                "signed_int4_twos_complement_range", 4,
            )
            weight_np = np.load(args.dataset / weight_meta["path"], allow_pickle=False)
            for encoding_index, encoding in enumerate(("binary", "ternary")):
                case_number += 1
                spike_meta = matrix_record(
                    index, workload_id, repeat, "spike", encoding,
                    1 if encoding == "binary" else 2,
                )
                activation_np = np.load(
                    args.dataset / spike_meta["path"], allow_pickle=False
                )
                setup_start = time.monotonic()
                activation_i8 = torch.from_numpy(activation_np).to(device=device)
                weight_i8 = torch.from_numpy(weight_np).to(device=device)
                activation_f32 = activation_i8.float()
                weight_f32 = weight_i8.float()
                reference = torch.matmul(activation_f32, weight_f32)
                torch.cuda.synchronize()

                packed_a4 = pack_signed_int4(activation_i8)
                packed_b4 = pack_signed_int4(weight_i8.T.contiguous())
                external_outputs = {
                    name: torch.empty((m, n), dtype=torch.int32, device=device)
                    for name in ("cutlass", "bitblas") if name in args.backends
                }

                ours_activation = ours_weight = ours_scale = None
                ours_projection_output = None
                ours_route = None
                if "ours" in args.backends:
                    ours_activation = pack_a2(activation_f32, 1.0, validate=False)
                    ours_weight = pack_w4(weight_i8.T.contiguous(), validate=False)
                    if encoding == "binary" and m == 197:
                        ours_scale = torch.ones(
                            n, dtype=torch.float16, device=device
                        )
                        ours_route = "w4a1_positive_k256_m197"
                        requested_projection = os.environ.get(
                            "BGEMM_PROJECTION_W4A1_VARIANT", ""
                        ).strip()
                        if (
                            k == 768
                            and n == 768
                            and requested_projection.upper()
                            not in {"", "0", "OFF"}
                        ):
                            selected_projection = (
                                PRODUCTION_LAYER_VARIANT
                                if requested_projection.upper() == "AUTO"
                                else requested_projection.lower()
                            )
                            if selected_projection not in PROJECTION_VARIANTS:
                                raise ValueError(
                                    "invalid BGEMM_PROJECTION_W4A1_VARIANT: "
                                    f"{requested_projection!r}"
                                )
                            ours_route = (
                                "projection_orin_" + selected_projection
                            )
                            ours_projection_output = torch.empty(
                                (m, n), dtype=torch.float16, device=device
                            )
                    else:
                        ours_scale = torch.ones(
                            n, dtype=torch.float32, device=device
                        )
                        ours_route = "w4a2_dense"

                apnn_packed = apnn_workspace = None
                if "apnn_tc" in args.backends:
                    apnn_packed = pack_sks_apnn_w4(
                        activation_np, weight_np, device=device
                    )
                    apnn_workspace = APNNWorkspace.create(apnn_packed)
                torch.cuda.synchronize()
                setup_seconds = time.monotonic() - setup_start

                operations: dict[str, Callable[[], torch.Tensor]] = {}
                if "cutlass" in args.backends:
                    operations["cutlass"] = lambda: p4_w4a4.gemm_out(
                        packed_a4, packed_b4, external_outputs["cutlass"],
                        backend="cutlass",
                    )
                if "bitblas" in args.backends:
                    operations["bitblas"] = lambda: p4_w4a4.gemm_out(
                        packed_a4, packed_b4, external_outputs["bitblas"],
                        backend="bitblas",
                    )
                if "apnn_tc" in args.backends:
                    assert apnn_packed is not None and apnn_workspace is not None
                    operations["apnn_tc"] = lambda: gemm_complete_out(
                        apnn_packed, apnn_workspace
                    )
                if "ours" in args.backends:
                    assert ours_activation is not None
                    assert ours_weight is not None and ours_scale is not None
                    if ours_route == "w4a1_positive_k256_m197":
                        operations["ours"] = lambda: w4a1_linear_packed(
                            ours_activation, ours_weight, ours_scale,
                            polarity="positive", validate_packed=False,
                            validate_binary=False,
                        )
                    elif ours_route.startswith("projection_orin_"):
                        assert ours_projection_output is not None
                        projection_variant = ours_route.removeprefix(
                            "projection_orin_"
                        )
                        operations["ours"] = lambda: projection_linear_out(
                            ours_activation,
                            ours_weight,
                            ours_scale,
                            None,
                            ours_projection_output,
                            variant=projection_variant,
                        )
                    else:
                        operations["ours"] = lambda: w4a2_linear_packed(
                            ours_activation, ours_weight, ours_scale,
                            sparsity="dense", validate_packed=False,
                        )

                names = list(args.backends)
                offset = (repeat + encoding_index) % len(names)
                names = names[offset:] + names[:offset]
                backend_results: dict[str, Any] = {}
                for backend in names:
                    error = 0
                    for phase in ("before", "after"):
                        if phase == "after":
                            latency_us, samples_us = event_latency_us(
                                operations[backend], warmup=args.warmup,
                                iterations=args.iterations, batches=args.batches,
                                stabilization_ms=args.stabilization_ms,
                            )
                        for replay in range(args.correctness_replays):
                            output = operations[backend]()
                            torch.cuda.synchronize()
                            replay_error = maximum_error(output, reference)
                            error = max(error, replay_error)
                            if replay_error != 0:
                                raise RuntimeError(
                                    f"{backend} mismatch {phase} timing for "
                                    f"{workload_id}/{repeat}/{encoding} replay "
                                    f"{replay}: max_abs_error={replay_error}"
                                )
                    backend_results[backend] = {
                        "latency_us": latency_us,
                        "batch_mean_samples_us": samples_us,
                        "logical_tops": logical_operations / latency_us / 1.0e6,
                        "max_abs_error": error,
                        "core_gemm_launches": (
                            2 if backend == "apnn_tc" and encoding == "ternary"
                            else 1
                        ),
                        "total_cuda_kernel_launches": (
                            (3 if encoding == "ternary" else 2)
                            if backend == "apnn_tc" else 1
                        ),
                        "includes_correction_epilogue": backend == "apnn_tc",
                        "route": ours_route if backend == "ours" else None,
                    }

                cutlass_us = backend_results.get("cutlass", {}).get("latency_us")
                for values in backend_results.values():
                    values["speedup_vs_cutlass"] = (
                        cutlass_us / values["latency_us"]
                        if cutlass_us is not None else None
                    )
                case = {
                    "workload_id": workload_id,
                    "suite": workload["suite"],
                    "operator": workload["operator"],
                    "m": m, "k": k, "n": n,
                    "repeat": repeat,
                    "spike_encoding": encoding,
                    "spike_density": spike_meta["density"],
                    "weight_bit_width": 4,
                    "logical_operations": logical_operations,
                    "setup_seconds": setup_seconds,
                    "backend_order": names,
                    "backends": backend_results,
                    "memory_after_case": memory_snapshot(device),
                }
                payload["results"].append(case)
                save_incremental(args.output, payload)
                concise = ", ".join(
                    f"{name}={backend_results[name]['latency_us']:.2f}us"
                    for name in BACKENDS if name in backend_results
                )
                print(
                    f"[{case_number}/{total_cases}] {workload_id} r{repeat} "
                    f"{encoding}: {concise}", flush=True,
                )

                del operations, reference, activation_i8, weight_i8
                del activation_f32, weight_f32, packed_a4, packed_b4
                del external_outputs, ours_activation, ours_weight, ours_scale
                del apnn_packed, apnn_workspace
                gc.collect()
                torch.cuda.empty_cache()

    payload["status"] = "complete"
    payload["completed_utc"] = datetime.now(timezone.utc).isoformat()
    payload["environment"]["thermal_after_cases_c"] = thermal_snapshot()
    payload["environment"]["memory_after_cases"] = memory_snapshot(device)
    save_incremental(args.output, payload)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
