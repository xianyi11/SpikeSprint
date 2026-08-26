#!/usr/bin/env python3
"""Bit-exact S10 versus S10.3 fused-QKV producer microbenchmark.

S10.3 writes the AA-ready signed-INT4 Q/K/V persistent state directly from
the fused QKV+ST-BIF kernel.  This harness measures that additional producer
work separately from the AA consumer so end-to-end accounting cannot hide a
packing cost outside the timed region.
"""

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

import benchmark_snn_s10_3_aa as aa_bench  # noqa: E402
import benchmark_snn_s10_qkv as s10_bench  # noqa: E402
import benchmark_snn_s6_linears as bench  # noqa: E402
from bgemm_bench.torch_extension import load_native_extension  # noqa: E402
from bgemm_bench.torch_extension.native_qkv_stbif import (  # noqa: E402
    empty_qkv_stbif_state,
    load_native_qkv_stbif_extension,
    w4a2_qkv_stbif_step_,
)


BASELINE = "S10"
CANDIDATE = "S10.3"
IMPLEMENTATIONS = (BASELINE, CANDIDATE)
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s10_s10_3_qkv_s4_producer_gpu0.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=s10_bench.qkv_bench.DEFAULT_CHECKPOINT
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def implementation_config(s10_3: bool) -> dict[str, str]:
    return {
        **s10_bench.implementation_config(True),
        "BGEMM_S10_3_AA_INT4": "1" if s10_3 else "0",
    }


def new_state(case: dict[str, object], *, s10_3: bool):
    activation = case["activations"][0]
    return empty_qkv_stbif_state(
        1,
        12,
        197,
        64,
        case["config"],
        device=activation.device,
        allocate_s4=s10_3,
    )


def run_step(case: dict[str, object], state, activation, bias, *, s10_3: bool):
    return w4a2_qkv_stbif_step_(
        activation,
        case["packed_weight"],
        case["weight_scale"],
        state,
        bias,
        validate_packed=False,
        emit_aux=False,
        s10_qkv_tail=True,
        s10_3_aa_int4=s10_3,
    )


def exactness(case: dict[str, object]) -> dict[str, object]:
    states = {
        BASELINE: new_state(case, s10_3=False),
        CANDIDATE: new_state(case, s10_3=True),
    }
    pointers = {
        name: (
            state.voltage.data_ptr(),
            state.cumulative_bundle.data_ptr(),
            *(
                (
                    state.cumulative_qk_s4.data_ptr(),
                    state.cumulative_v_s4_t.data_ptr(),
                )
                if name == CANDIDATE
                else ()
            ),
        )
        for name, state in states.items()
    }
    half_bias = (case["bias"] / 2).contiguous()
    rows = []
    for timestep, activation in enumerate(case["activations"]):
        bias = half_bias if timestep < 2 else None
        run_step(
            case, states[BASELINE], activation, bias, s10_3=False
        )
        run_step(
            case, states[CANDIDATE], activation, bias, s10_3=True
        )
        baseline = states[BASELINE]
        candidate = states[CANDIDATE]
        qk_oracle, v_oracle = aa_bench.pack_cumulative_qkv_s4(
            baseline.cumulative_bundle
        )
        rows.append(
            {
                "timestep": timestep + 1,
                "voltage_exact": bool(
                    torch.equal(candidate.voltage, baseline.voltage)
                ),
                "cumulative_exact": bool(
                    torch.equal(
                        candidate.cumulative_bundle,
                        baseline.cumulative_bundle,
                    )
                ),
                "qk_s4_exact": bool(
                    torch.equal(candidate.cumulative_qk_s4, qk_oracle)
                ),
                "v_s4_exact": bool(
                    torch.equal(candidate.cumulative_v_s4_t, v_oracle)
                ),
                "padding_zero": not bool(
                    candidate.cumulative_bundle[:, :, 197:]
                    .count_nonzero()
                    .item()
                ),
            }
        )
    pointer_identity = all(
        pointers[name]
        == (
            state.voltage.data_ptr(),
            state.cumulative_bundle.data_ptr(),
            *(
                (
                    state.cumulative_qk_s4.data_ptr(),
                    state.cumulative_v_s4_t.data_ptr(),
                )
                if name == CANDIDATE
                else ()
            ),
        )
        for name, state in states.items()
    )
    return {
        "rows": rows,
        "pointer_identity": pointer_identity,
        "all_exact": pointer_identity
        and all(
            all(value for key, value in row.items() if key != "timestep")
            for row in rows
        ),
    }


def make_operations(
    case: dict[str, object], *, initialize: bool
) -> tuple[
    dict[str, Callable[[], object]],
    dict[str, dict[str, str]],
    dict[str, object],
]:
    states = {
        BASELINE: new_state(case, s10_3=False),
        CANDIDATE: new_state(case, s10_3=True),
    }
    for state in states.values():
        state.voltage.fill_(0.5)
        state.cumulative_bundle.zero_()
    activation = case["activations"][0]
    bias = (case["bias"] / 2).contiguous()
    phase_timestep = 0 if initialize else 1

    operations: dict[str, Callable[[], object]] = {}
    configs: dict[str, dict[str, str]] = {}
    for name, enabled in ((BASELINE, False), (CANDIDATE, True)):
        state = states[name]

        def operation(state=state, enabled=enabled):
            state.timestep = phase_timestep
            return run_step(
                case, state, activation, bias, s10_3=enabled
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
        raise RuntimeError("S10.3 QKV producer microbenchmark requires CUDA")
    torch.cuda.set_device(device)
    os.environ.update(implementation_config(False))
    extension = load_native_extension()
    load_native_qkv_stbif_extension()
    case = s10_bench.qkv_bench.load_case(args.checkpoint, device)

    correctness = exactness(case)
    if not correctness["all_exact"]:
        raise RuntimeError("S10.3 QKV producer failed T1-T8 bit-exactness")

    timing = {}
    capture_orders = {}
    for phase, initialize in (("init", True), ("steady", False)):
        operations, configs, keepalive = make_operations(
            case, initialize=initialize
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
        baseline_us = timing[phase][BASELINE]["median_us"]
        candidate_us = timing[phase][CANDIDATE]["median_us"]
        timing[phase]["comparison"] = {
            "saved_us": baseline_us - candidate_us,
            "speedup": baseline_us / candidate_us,
            "latency_change_pct": 100.0
            * (candidate_us - baseline_us)
            / baseline_us,
        }
        if not keepalive:
            raise AssertionError("state keepalive unexpectedly empty")

    source_paths = (
        REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
        REPO_DIR / "torch_extension/w5a1_bgemm.cpp",
        REPO_DIR / "torch_extension/native_qkv_stbif.py",
    )
    payload = {
        "schema_version": 1,
        "experiment": "snn_s10_vs_s10_3_qkv_s4_producer_abba",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "shape_mkn": [197, 768, 2304],
        "feature": "fused QKV+ST-BIF direct fragment-major signed-INT4 state",
        "provenance": {
            "sources": {
                str(path.relative_to(REPO_DIR)): sha256_file(path)
                for path in source_paths
            },
            "extension_binary": str(Path(extension.__file__).resolve()),
            "extension_sha256": sha256_file(Path(extension.__file__).resolve()),
        },
        "configs": {
            BASELINE: implementation_config(False),
            CANDIDATE: implementation_config(True),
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
            "reported_latency": "CUDA-event graph elapsed / operations / replays",
        },
        "correctness": correctness,
        "timing_us": timing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for phase in ("init", "steady"):
        row = timing[phase]
        comparison = row["comparison"]
        print(
            f"{phase}: S10={row[BASELINE]['median_us']:.6f} us "
            f"S10.3={row[CANDIDATE]['median_us']:.6f} us "
            f"saved={comparison['saved_us']:+.6f} us "
            f"speedup={comparison['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
