#!/usr/bin/env python3
"""Same-process S7.5.3 versus S10 fused-QKV tail microbenchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_snn_s6_linears as bench  # noqa: E402
import benchmark_snn_s7_5_2_kernels as qkv_bench  # noqa: E402
from bgemm_bench.torch_extension import load_native_extension  # noqa: E402
from bgemm_bench.torch_extension.native_qkv_stbif import (  # noqa: E402
    load_native_qkv_stbif_extension,
    w4a2_qkv_stbif_step_,
)


DEFAULT_OUTPUT = (
    REPO_DIR / "results/profiles/snn_s7_5_3_s10_qkv_tail_gpu0.json"
)
IMPLEMENTATIONS = ("S7.5.3", "S10")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=qkv_bench.DEFAULT_CHECKPOINT
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument(
        "--emit-aux",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Benchmark the compatibility path that writes code/tracer.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def implementation_config(enabled: bool) -> dict[str, str]:
    return {
        **qkv_bench.config(),
        "BGEMM_S7_5_2_FUSED_QKV_STBIF": "1",
        "BGEMM_S10_QKV_TAIL": "1" if enabled else "0",
    }


def poison_state(state) -> tuple[int, int, int, int]:
    state.voltage.fill_(13.0)
    state.cumulative_bundle.fill_(73)
    state.tracer.fill_(-17)
    state.code_bundle.fill_(91)
    state.timestep = 0
    return (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        state.code_bundle.data_ptr(),
        state.cumulative_bundle.data_ptr(),
    )


def exactness_for_aux(
    case: dict[str, object], *, emit_aux: bool
) -> dict[str, object]:
    states = {name: qkv_bench.new_state(case) for name in IMPLEMENTATIONS}
    pointers = {name: poison_state(state) for name, state in states.items()}
    half_bias = (case["bias"] / 2).contiguous()
    rows = []

    for timestep, activation in enumerate(case["activations"]):
        bias = half_bias if timestep < 2 else None
        results = {}
        for name, enabled in (("S7.5.3", False), ("S10", True)):
            os.environ.update(implementation_config(enabled))
            results[name] = w4a2_qkv_stbif_step_(
                activation,
                case["packed_weight"],
                case["weight_scale"],
                states[name],
                bias,
                validate_packed=False,
                emit_aux=emit_aux,
            )

        baseline = states["S7.5.3"]
        candidate = states["S10"]
        voltage_exact = bool(torch.equal(candidate.voltage, baseline.voltage))
        cumulative_exact = bool(
            torch.equal(
                candidate.cumulative_bundle, baseline.cumulative_bundle
            )
        )
        if emit_aux:
            tracer_exact = bool(torch.equal(candidate.tracer, baseline.tracer))
            code_exact = bool(
                torch.equal(
                    results["S10"].code_bundle,
                    results["S7.5.3"].code_bundle,
                )
            )
        else:
            tracer_exact = all(
                bool(torch.all(state.tracer == -17).item())
                for state in states.values()
            )
            code_exact = all(
                bool(torch.all(state.code_bundle == 91).item())
                for state in states.values()
            )
        padding_zero = not bool(
            candidate.cumulative_bundle[:, :, 197:].count_nonzero().item()
        )
        rows.append(
            {
                "timestep": timestep + 1,
                "phase": "init" if timestep == 0 else "steady",
                "voltage_exact": voltage_exact,
                "cumulative_exact": cumulative_exact,
                "tracer_exact_or_preserved": tracer_exact,
                "code_exact_or_preserved": code_exact,
                "padding_zero": padding_zero,
            }
        )

    pointer_identity = all(
        pointers[name]
        == (
            state.voltage.data_ptr(),
            state.tracer.data_ptr(),
            state.code_bundle.data_ptr(),
            state.cumulative_bundle.data_ptr(),
        )
        for name, state in states.items()
    )
    return {
        "emit_aux": emit_aux,
        "rows": rows,
        "pointer_identity": pointer_identity,
        "all_exact": pointer_identity
        and all(
            row["voltage_exact"]
            and row["cumulative_exact"]
            and row["tracer_exact_or_preserved"]
            and row["code_exact_or_preserved"]
            and row["padding_zero"]
            for row in rows
        ),
    }


def make_operations(
    case: dict[str, object], *, initialize: bool, emit_aux: bool
) -> tuple[
    dict[str, Callable[[], object]],
    dict[str, dict[str, str]],
    dict[str, object],
]:
    states = {name: qkv_bench.new_state(case) for name in IMPLEMENTATIONS}
    for state in states.values():
        state.voltage.fill_(0.5)
        state.cumulative_bundle.zero_()
        state.tracer.zero_()
        state.code_bundle.zero_()
    activation = case["activations"][0]
    bias = (case["bias"] / 2).contiguous()
    phase_timestep = 0 if initialize else 1

    operations: dict[str, Callable[[], object]] = {}
    configs: dict[str, dict[str, str]] = {}
    for name, enabled in (("S7.5.3", False), ("S10", True)):
        state = states[name]

        def operation(state=state):
            state.timestep = phase_timestep
            return w4a2_qkv_stbif_step_(
                activation,
                case["packed_weight"],
                case["weight_scale"],
                state,
                bias,
                validate_packed=False,
                emit_aux=emit_aux,
            )

        operations[name] = operation
        configs[name] = implementation_config(enabled)
    return operations, configs, states


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    counts = (
        args.warmup,
        args.rounds,
        args.operations_per_graph,
        args.replays_per_round,
    )
    if min(counts) <= 0:
        raise ValueError("all timing counts must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S10 QKV microbenchmark requires CUDA")
    torch.cuda.set_device(device)
    os.environ.update(implementation_config(False))
    extension = load_native_extension()
    load_native_qkv_stbif_extension()
    case = qkv_bench.load_case(args.checkpoint, device)

    exactness = {
        "emit_aux_false": exactness_for_aux(case, emit_aux=False),
        "emit_aux_true": exactness_for_aux(case, emit_aux=True),
    }
    if not all(row["all_exact"] for row in exactness.values()):
        raise RuntimeError("S10 QKV tail failed T1-T8 bit-exactness")

    timing = {}
    capture_orders = {}
    for phase, initialize in (("init", True), ("steady", False)):
        operations, configs, keepalive = make_operations(
            case, initialize=initialize, emit_aux=args.emit_aux
        )
        names = list(IMPLEMENTATIONS)
        if args.reverse_config_order:
            names.reverse()
        capture_orders[phase] = names
        graphs = {
            name: bench.capture_batched_graph(
                operations[name],
                configs[name],
                warmup=args.warmup,
                kernels_per_graph=args.operations_per_graph,
            )
            for name in names
        }
        timing[phase] = bench.measure_graphs(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.operations_per_graph,
            replays_per_round=args.replays_per_round,
        )
        baseline_us = timing[phase]["S7.5.3"]["median_us"]
        candidate_us = timing[phase]["S10"]["median_us"]
        timing[phase]["comparison"] = {
            "saved_us": baseline_us - candidate_us,
            "speedup": baseline_us / candidate_us,
            "latency_change_pct": 100.0
            * (candidate_us - baseline_us)
            / baseline_us,
        }
        if not keepalive:
            raise AssertionError("state keepalive unexpectedly empty")

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_3_vs_s10_qkv_tail_abba",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "shape_mkn": [197, 768, 2304],
        "state_shape": [3, 12, 197, 64],
        "feature": "BGEMM_S10_QKV_TAIL=0|1",
        "provenance": {
            "sources": {
                str(path.relative_to(REPO_DIR)): sha256_file(path)
                for path in (
                    REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
                    REPO_DIR / "torch_extension/w5a1_bgemm.cpp",
                    REPO_DIR / "torch_extension/native_qkv_stbif.py",
                    REPO_DIR / "deploy_runtime.py",
                )
            },
            "extension_binary": str(Path(extension.__file__).resolve()),
            "extension_sha256": sha256_file(
                Path(extension.__file__).resolve()
            ),
        },
        "emit_aux_timed": bool(args.emit_aux),
        "configs": {
            "S7.5.3": implementation_config(False),
            "S10": implementation_config(True),
        },
        "capture_order": capture_orders,
        "timing_protocol": {
            "same_process": True,
            "same_gpu": True,
            "measurement_order": "forward/reverse alternating per round",
            "warmup": args.warmup,
            "rounds": args.rounds,
            "operations_per_graph": args.operations_per_graph,
            "replays_per_round": args.replays_per_round,
            "reported_latency": (
                "CUDA-event graph elapsed / operations / replays"
            ),
            "path_selection": (
                "environment applied immediately before each graph warmup "
                "and capture; replay is environment-independent"
            ),
        },
        "exactness": exactness,
        "timing_us": timing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for phase in ("init", "steady"):
        row = timing[phase]
        comparison = row["comparison"]
        print(
            f"{phase}: S7.5.3={row['S7.5.3']['median_us']:.6f} us "
            f"S10={row['S10']['median_us']:.6f} us "
            f"saved={comparison['saved_us']:+.6f} us "
            f"speedup={comparison['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
