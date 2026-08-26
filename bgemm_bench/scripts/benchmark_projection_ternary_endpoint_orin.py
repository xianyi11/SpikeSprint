#!/usr/bin/env python3
"""Benchmark the production ternary Projection endpoint on Jetson Orin.

The fused candidate is one CUDA kernel with the following boundary:

    packed ternary P/N + packed signed W4 + residual/state
      -> residual output + updated endpoint state + packed ternary P/N

The reference executes the same mature W4A2 linear followed by the standalone
endpoint producer.  Packing, allocation, and Python validation are outside the
timed CUDA-event interval.  A same-process ABBA protocol compares the two
semantically equivalent paths.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch_extension import native_bgemm as native_module  # noqa: E402
from torch_extension import native_w4_bgemm as native_w4_module  # noqa: E402
from torch_extension import dyht_stbif_pack as dyht_module  # noqa: E402
from torch_extension.dyht_stbif_pack import (  # noqa: E402
    DyHTEndpointSTBIFPackState,
    dyht_endpoint_stbif_pack_step,
)
from torch_extension.native_bgemm import PackedA2, pack_a2  # noqa: E402
from torch_extension.native_w4_bgemm import (  # noqa: E402
    PackedW4,
    pack_w4,
    w4a2_linear_packed,
    w4a2_linear_packed_endpoint_stbif,
)
from torch_extension.stbif_pack import STBIFPackWorkspace  # noqa: E402


NATIVE_NAME = "binary_neuron_w5a1_bgemm_v7"
ENDPOINT_NAME = "binary_neuron_dyht_stbif_pack_producer_v3"
PHASES = {
    "t1_init": (0, True),
    "t2_early_steady": (1, True),
    "t3_late_steady": (2, False),
}


@dataclass(frozen=True)
class ProjectionCase:
    activation: PackedA2
    packed_weight: PackedW4
    weight_scale: torch.Tensor
    bias_half: torch.Tensor
    residual: torch.Tensor
    scale_over_threshold: torch.Tensor
    endpoint_bias: torch.Tensor
    threshold: float
    qmin: int
    qmax: int
    keepalive: tuple[torch.Tensor, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--prebuilt-extension-root",
        type=Path,
        default=Path("/home/icrg/.cache/torch_extensions/py310_cu126"),
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--stabilization-ms", type=float, default=250.0)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--abba-rounds", type=int, default=9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "results/projection_orin_ternary_endpoint_abba_v1.json",
    )
    return parser.parse_args()


def production_config() -> dict[str, str]:
    """Return the accepted S11.1 Projection configuration used by S12.x."""

    return {
        "BGEMM_SNN_OPT_VARIANT": "S7.5",
        "BGEMM_W4A2_M_TILE": "32",
        "BGEMM_W4A2_FC1_M_TILE": "32",
        "BGEMM_S6_FC2_M_TILE": "32",
        "BGEMM_S6_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FIXED_K_TILES": "1",
        "BGEMM_S7_2_K256_PIPELINE": "1",
        "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
        "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
        "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
        "BGEMM_S7_5_FC2_A_REUSE": "1",
        "BGEMM_S7_5_FC1_A_REUSE": "1",
        "BGEMM_S7_5_FC1_STEADY_A_REUSE": "1",
        "BGEMM_S7_5_3_FUSED_ENDPOINTS": "1",
        "BGEMM_S7_5_3_FUSE_PROJECTION": "1",
        "BGEMM_S10_FUSED_STBIF_VEC4": "1",
        "BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1",
        "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "1",
        "BGEMM_S10_6_TRACE_STORE_SKIP": "1",
        "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
        "BGEMM_S10_7_ENDPOINT_HALF4_IO": "0",
        "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH": "0",
        "BGEMM_S10_7_REGISTER_OWNER": "1",
        "BGEMM_S11_CUSTOM_OWNER": "1",
        "BGEMM_S11_PROJECTION_OWNER": "1",
        "BGEMM_S11_1_FC2_PLANE_SEED": "1",
        "BGEMM_S11_1_ENDPOINT_HALF2": "0",
        "BGEMM_S11_1_ADDRESS32": "0",
        "BGEMM_S11_1_DYNAMIC_M_PADDING": "0",
        # S12/S12.1 specialize only FC1/FC2 at T1.  Explicitly keep K768
        # Projection on the full ternary P/N contract.
        "BGEMM_S12_FC1_T1_POSITIVE_ONLY": "0",
        "BGEMM_S12_FC2_T1_W4A1": "0",
        "BGEMM_S12_1_FC2_TILE": "0",
    }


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command, capture_output=True, check=False, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = (result.stdout + result.stderr).strip()
    return value or None


def memory_snapshot() -> dict[str, int]:
    free_cuda, total_cuda = torch.cuda.mem_get_info()
    values = {
        "cuda_free_bytes": int(free_cuda),
        "cuda_total_bytes": int(total_cuda),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemAvailable", "SwapFree", "SwapTotal"}:
            values[f"linux_{key}_bytes"] = int(value.split()[0]) * 1024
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


def make_case(device: torch.device, repeat: int) -> ProjectionCase:
    generator = torch.Generator().manual_seed(12100 + repeat)
    rows, in_features, out_features = 197, 768, 768
    threshold = 0.25
    activation_scale = 0.125
    input_codes = torch.randint(
        -1, 2, (1, rows, in_features), generator=generator, dtype=torch.int8
    ).to(device)
    weight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    residual = (
        torch.randn(
            (1, rows, out_features),
            generator=generator,
            dtype=torch.float16,
        ).to(device)
        * 0.0625
    ).contiguous()
    weight_scale = torch.linspace(
        0.001953125,
        0.015625,
        out_features,
        device=device,
        dtype=torch.float16,
    ).contiguous()
    bias_half = (
        torch.linspace(
            -0.0625,
            0.0625,
            out_features,
            device=device,
            dtype=torch.float16,
        )
        / 2
    ).contiguous()
    scale_over_threshold = torch.linspace(
        0.25,
        1.0,
        out_features,
        device=device,
        dtype=torch.float16,
    ).contiguous()
    endpoint_bias = (
        0.5
        + torch.randn(
            (4, out_features), generator=generator, dtype=torch.float16
        ).to(device)
        * 0.015625
    ).contiguous()
    activation_dense = input_codes.float() * activation_scale
    activation = pack_a2(
        activation_dense, activation_scale, validate=False
    )
    packed_weight = pack_w4(weight, validate=False)
    return ProjectionCase(
        activation=activation,
        packed_weight=packed_weight,
        weight_scale=weight_scale,
        bias_half=bias_half,
        residual=residual,
        scale_over_threshold=scale_over_threshold,
        endpoint_bias=endpoint_bias,
        threshold=threshold,
        qmin=-2,
        qmax=2,
        keepalive=(input_codes, activation_dense, weight),
    )


def new_state_and_workspace(case: ProjectionCase):
    state = DyHTEndpointSTBIFPackState.create(case.residual)
    workspace = STBIFPackWorkspace.create(
        case.residual, output_layout="identity"
    )
    return state, workspace


def baseline_step(
    case: ProjectionCase,
    state: DyHTEndpointSTBIFPackState,
    workspace: STBIFPackWorkspace,
    residual_output: torch.Tensor,
    *,
    bias: torch.Tensor | None,
) -> None:
    dense = w4a2_linear_packed(
        case.activation,
        case.packed_weight,
        case.weight_scale,
        bias,
        validate_packed=False,
    )
    dyht_endpoint_stbif_pack_step(
        dense,
        case.scale_over_threshold,
        case.endpoint_bias,
        state,
        threshold=case.threshold,
        qmin=case.qmin,
        qmax=case.qmax,
        workspace=workspace,
        emit_dense=False,
        emit_fine=False,
        build_coarse=False,
        residual_in=case.residual,
        residual_out=residual_output,
    )


def fused_step(
    case: ProjectionCase,
    state: DyHTEndpointSTBIFPackState,
    workspace: STBIFPackWorkspace,
    *,
    bias: torch.Tensor | None,
) -> None:
    w4a2_linear_packed_endpoint_stbif(
        case.activation,
        case.packed_weight,
        case.weight_scale,
        case.residual,
        workspace.spike,
        case.scale_over_threshold,
        case.endpoint_bias,
        state,
        workspace,
        bias,
        threshold=case.threshold,
        qmin=case.qmin,
        qmax=case.qmax,
        validate_packed=False,
    )


def compare_tensor(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    exact = bool(torch.equal(actual, reference))
    max_error = 0.0
    if not exact:
        max_error = float((actual.float() - reference.float()).abs().max())
    return {
        "exact": exact,
        "maximum_absolute_error": max_error,
        "dtype": str(reference.dtype),
        "shape": list(reference.shape),
    }


def exactness(case: ProjectionCase) -> dict[str, Any]:
    baseline_state, baseline_workspace = new_state_and_workspace(case)
    fused_state, fused_workspace = new_state_and_workspace(case)
    baseline_residual = torch.empty_like(case.residual)
    rows = []
    for step in range(4):
        bias = case.bias_half if step < 2 else None
        for workspace in (baseline_workspace, fused_workspace):
            workspace.positive.zero_()
            workspace.negative.zero_()
        baseline_step(
            case,
            baseline_state,
            baseline_workspace,
            baseline_residual,
            bias=bias,
        )
        fused_step(case, fused_state, fused_workspace, bias=bias)
        torch.cuda.synchronize(case.residual.device)
        fields = {
            "residual_output": compare_tensor(
                fused_workspace.spike, baseline_residual
            ),
            "cumulative_input": compare_tensor(
                fused_state.cumulative_input, baseline_state.cumulative_input
            ),
            "tracer": compare_tensor(
                fused_state.tracer, baseline_state.tracer
            ),
            "positive": compare_tensor(
                fused_workspace.positive, baseline_workspace.positive
            ),
            "negative": compare_tensor(
                fused_workspace.negative, baseline_workspace.negative
            ),
        }
        rows.append(
            {
                "timestep": step + 1,
                "bias_present": bias is not None,
                "fields": fields,
                "all_exact": all(item["exact"] for item in fields.values()),
            }
        )
    return {"timesteps": rows, "all_exact": all(row["all_exact"] for row in rows)}


def make_timed_operations(
    case: ProjectionCase, phase_step: int, has_bias: bool
) -> tuple[Callable[[], None], Callable[[], None], dict[str, Any]]:
    baseline_state, baseline_workspace = new_state_and_workspace(case)
    fused_state, fused_workspace = new_state_and_workspace(case)
    baseline_residual = torch.empty_like(case.residual)

    # Prime the persistent buffers with semantically valid earlier timesteps.
    for step in range(phase_step):
        previous_bias = case.bias_half if step < 2 else None
        baseline_step(
            case,
            baseline_state,
            baseline_workspace,
            baseline_residual,
            bias=previous_bias,
        )
        fused_step(
            case, fused_state, fused_workspace, bias=previous_bias
        )
    torch.cuda.synchronize(case.residual.device)
    bias = case.bias_half if has_bias else None

    def baseline() -> None:
        baseline_state.current_step = phase_step
        baseline_step(
            case,
            baseline_state,
            baseline_workspace,
            baseline_residual,
            bias=bias,
        )

    def fused() -> None:
        fused_state.current_step = phase_step
        fused_step(case, fused_state, fused_workspace, bias=bias)

    keepalive = {
        "baseline_state": baseline_state,
        "baseline_workspace": baseline_workspace,
        "baseline_residual": baseline_residual,
        "fused_state": fused_state,
        "fused_workspace": fused_workspace,
    }
    return baseline, fused, keepalive


def timed_block(operation: Callable[[], None], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / iterations


def stabilize(
    operations: tuple[Callable[[], None], ...], warmup: int, duration_ms: float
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


def abba(
    baseline: Callable[[], None],
    fused: Callable[[], None],
    *,
    warmup: int,
    stabilization_ms: float,
    iterations: int,
    rounds: int,
) -> dict[str, Any]:
    stabilize((baseline, fused), warmup, stabilization_ms)
    baseline_samples: list[float] = []
    fused_samples: list[float] = []
    speedups: list[float] = []
    for _ in range(rounds):
        a1 = timed_block(baseline, iterations)
        b1 = timed_block(fused, iterations)
        b2 = timed_block(fused, iterations)
        a2 = timed_block(baseline, iterations)
        baseline_samples.extend((a1, a2))
        fused_samples.extend((b1, b2))
        speedups.append(((a1 + a2) / 2.0) / ((b1 + b2) / 2.0))
    return {
        "unfused_samples_us": baseline_samples,
        "fused_samples_us": fused_samples,
        "quartet_speedups": speedups,
        "unfused_median_us": statistics.median(baseline_samples),
        "fused_median_us": statistics.median(fused_samples),
        "speedup": statistics.median(speedups),
        "saved_us": statistics.median(baseline_samples)
        - statistics.median(fused_samples),
        "fused_cv": statistics.pstdev(fused_samples)
        / statistics.mean(fused_samples),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for phase in PHASES:
        rows = [repeat["phases"][phase] for repeat in results]
        summary[phase] = {
            "unfused_median_us": statistics.median(
                row["unfused_median_us"] for row in rows
            ),
            "fused_median_us": statistics.median(
                row["fused_median_us"] for row in rows
            ),
            "paired_speedup": statistics.median(
                row["speedup"] for row in rows
            ),
            "saved_us": statistics.median(row["saved_us"] for row in rows),
        }
    return summary


def save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(args.repeats, args.warmup, args.iterations, args.abba_rounds) < 1:
        raise ValueError("all benchmark counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    available = memory_snapshot().get("linux_MemAvailable_bytes", 0)
    if available and available < 3 * 1024**3:
        raise RuntimeError("MemAvailable is below the 3 GiB safety gate")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must select CUDA")
    torch.cuda.set_device(device)
    config = production_config()
    os.environ.update(config)

    native_path = (
        args.prebuilt_extension_root / NATIVE_NAME / f"{NATIVE_NAME}.so"
    )
    endpoint_path = (
        args.prebuilt_extension_root / ENDPOINT_NAME / f"{ENDPOINT_NAME}.so"
    )
    native = load_binary(args.prebuilt_extension_root, NATIVE_NAME)
    endpoint = load_binary(args.prebuilt_extension_root, ENDPOINT_NAME)
    native_module.load_native_extension = lambda **_kwargs: native
    native_w4_module.load_native_extension = lambda **_kwargs: native
    dyht_module.load_dyht_stbif_pack_extension = lambda **_kwargs: endpoint

    properties = torch.cuda.get_device_properties(device)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "Orin ternary Projection fused endpoint baseline",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "shape_mkn": [197, 768, 768],
            "activation": "prepacked signed ternary P/N",
            "weight": "prepacked signed W4",
            "unfused": "W4A2 linear + standalone endpoint producer (2 kernels)",
            "fused": (
                "dual-accumulator W4A2 Projection + FP16 scale/bias + "
                "residual + endpoint state + packed P/N (1 kernel)"
            ),
            "packing_timed": False,
            "allocation_timed": False,
            "timing": "same-process CUDA Events, unfused/fused ABBA quartets",
            "repeats": args.repeats,
            "warmup": args.warmup,
            "stabilization_ms": args.stabilization_ms,
            "iterations_per_block": args.iterations,
            "abba_rounds": args.abba_rounds,
        },
        "implementation": {
            "mainloop": "P/N independent dual accumulators",
            "tile": "M32xN64, K256 pipeline, fixed K768",
            "weight_planes": 4,
            "bmma_per_output_m16n8k256": 8,
            "activation_reuse_across_weight_planes": True,
            "projection_dense_intermediate": "elided",
            "kernel_source": "torch_extension/w5a1_bgemm_kernel.cu",
            "python_api": (
                "torch_extension.native_w4_bgemm."
                "w4a2_linear_packed_endpoint_stbif"
            ),
        },
        "config": config,
        "environment": {
            "device": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
            "sm_count": properties.multi_processor_count,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nvpmodel": command_output(["nvpmodel", "-q"]),
            "jetson_clocks": command_output(["jetson_clocks", "--show"]),
            "memory_before": memory_snapshot(),
            "thermal_before_c": thermal_snapshot(),
        },
        "provenance": {
            "native_extension": str(native_path),
            "native_extension_sha256": sha256_file(native_path),
            "endpoint_extension": str(endpoint_path),
            "endpoint_extension_sha256": sha256_file(endpoint_path),
        },
        "results": [],
    }
    save(args.output, payload)

    retained: Any = None
    for repeat in range(args.repeats):
        case = make_case(device, repeat)
        exact = exactness(case)
        if not exact["all_exact"]:
            raise RuntimeError(f"repeat {repeat} failed endpoint exactness")
        phases = {}
        keepalive = {}
        for phase, (phase_step, has_bias) in PHASES.items():
            baseline, fused, phase_keepalive = make_timed_operations(
                case, phase_step, has_bias
            )
            phases[phase] = abba(
                baseline,
                fused,
                warmup=args.warmup,
                stabilization_ms=args.stabilization_ms,
                iterations=args.iterations,
                rounds=args.abba_rounds,
            )
            keepalive[phase] = phase_keepalive
        payload["results"].append(
            {"repeat": repeat, "exactness": exact, "phases": phases}
        )
        retained = (case, keepalive)
        save(args.output, payload)
        print(
            f"repeat={repeat} exact=True "
            + " ".join(
                f"{phase}={row['fused_median_us']:.3f}us/"
                f"{row['speedup']:.3f}x"
                for phase, row in phases.items()
            ),
            flush=True,
        )

    payload["summary"] = summarize(payload["results"])
    payload["environment"]["memory_after"] = memory_snapshot()
    payload["environment"]["thermal_after_c"] = thermal_snapshot()
    save(args.output, payload)
    _ = retained
    print(f"WROTE {args.output}")
    for phase, row in payload["summary"].items():
        print(
            f"{phase}: unfused={row['unfused_median_us']:.6f} us "
            f"fused={row['fused_median_us']:.6f} us "
            f"saved={row['saved_us']:+.6f} us "
            f"speedup={row['paired_speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
