#!/usr/bin/env python3
"""Same-process S7.5 QKV+state versus S7.5.2 fused QKV microbenchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_snn_s6_linears as bench  # noqa: E402
from bgemm_bench.torch_extension import (  # noqa: E402
    load_native_extension,
    pack_a2,
    pack_w4,
    w4a2_linear_packed,
)
from bgemm_bench.torch_extension.native_qkv_stbif import (  # noqa: E402
    empty_qkv_stbif_state,
    load_native_qkv_stbif_extension,
    make_qkv_stbif_config,
    qkv_stbif_step_,
    w4a2_qkv_stbif_step_,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s7_5_s7_5_2_qkv_fusion_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def config() -> dict[str, str]:
    return {
        "BGEMM_SNN_OPT_VARIANT": "S7.5",
        "BGEMM_W4A2_M_TILE": "32",
        "BGEMM_S6_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FIXED_K_TILES": "1",
        "BGEMM_S7_2_K256_PIPELINE": "1",
        "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
        "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
        "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
        "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
    }


def load_case(checkpoint: Path, device: torch.device) -> dict[str, object]:
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    quantized = bundle["weights"]["blocks.0.attn.qkv"]
    routes = tuple(
        bundle["activation_quantizers"][f"blocks.0.attn.quan_{route}"]
        for route in "qkv"
    )
    qkv_config = make_qkv_stbif_config(
        tuple(float(route["threshold"]) for route in routes),
        maxima=tuple(int(route["qmax"]) for route in routes),
        minima=tuple(int(route["qmin"]) for route in routes),
    )
    input_scale = float(
        bundle["activation_quantizers"]["blocks.0.norm1.1"]["threshold"]
    )
    generator = torch.Generator().manual_seed(7522)
    inputs = [
        torch.randint(
            -1, 2, (1, 197, 768), generator=generator, dtype=torch.int8
        ).to(device=device, dtype=torch.float32)
        * input_scale
        for _ in range(8)
    ]
    return {
        "config": qkv_config,
        "input_scale": input_scale,
        "activations": [
            pack_a2(value, input_scale, validate=False) for value in inputs
        ],
        "packed_weight": pack_w4(
            quantized["qweight"].to(device), validate=False
        ),
        "weight_scale": quantized["scale"].to(
            device=device, dtype=torch.float16
        ),
        "bias": bundle["float_state"]["blocks.0.attn.qkv.bias"].to(
            device=device, dtype=torch.float16
        ),
    }


def new_state(case: dict[str, object]):
    activation = case["activations"][0]
    return empty_qkv_stbif_state(
        1, 12, 197, 64, case["config"], device=activation.device
    )


def exactness(case: dict[str, object]) -> dict[str, object]:
    reference = new_state(case)
    fused = new_state(case)
    rows = []
    for timestep, activation in enumerate(case["activations"]):
        bias = case["bias"] / 2 if timestep < 2 else None
        dense = w4a2_linear_packed(
            activation,
            case["packed_weight"],
            case["weight_scale"],
            bias,
            validate_packed=False,
        )
        qkv_stbif_step_(dense, reference, emit_aux=False)
        w4a2_qkv_stbif_step_(
            activation,
            case["packed_weight"],
            case["weight_scale"],
            fused,
            bias,
            validate_packed=False,
            emit_aux=False,
        )
        rows.append(
            {
                "timestep": timestep + 1,
                "voltage_exact": bool(
                    torch.equal(reference.voltage, fused.voltage)
                ),
                "cumulative_exact": bool(
                    torch.equal(
                        reference.cumulative_bundle,
                        fused.cumulative_bundle,
                    )
                ),
                "padding_zero": not bool(
                    fused.cumulative_bundle[:, :, 197:]
                    .count_nonzero()
                    .item()
                ),
            }
        )
    return {
        "rows": rows,
        "all_exact": all(
            row["voltage_exact"]
            and row["cumulative_exact"]
            and row["padding_zero"]
            for row in rows
        ),
    }


def operations(case: dict[str, object], *, initialize: bool):
    activation = case["activations"][0]
    bias = case["bias"] / 2
    dense = w4a2_linear_packed(
        activation,
        case["packed_weight"],
        case["weight_scale"],
        bias,
        validate_packed=False,
    )
    states = {name: new_state(case) for name in ("baseline", "state", "fused")}
    phase_timestep = 0 if initialize else 1

    def ordinary_linear():
        return w4a2_linear_packed(
            activation,
            case["packed_weight"],
            case["weight_scale"],
            bias,
            validate_packed=False,
        )

    def standalone_state():
        states["state"].timestep = phase_timestep
        return qkv_stbif_step_(dense, states["state"], emit_aux=False)

    def baseline_pair():
        states["baseline"].timestep = phase_timestep
        qkv = ordinary_linear()
        return qkv_stbif_step_(qkv, states["baseline"], emit_aux=False)

    def fused_pair():
        states["fused"].timestep = phase_timestep
        return w4a2_qkv_stbif_step_(
            activation,
            case["packed_weight"],
            case["weight_scale"],
            states["fused"],
            bias,
            validate_packed=False,
            emit_aux=False,
        )

    return {
        "ordinary_qkv_linear": ordinary_linear,
        "standalone_qkv_stbif": standalone_state,
        "S7.5_pair": baseline_pair,
        "S7.5.2_fused_pair": fused_pair,
    }, {"states": states, "dense": dense}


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
        raise RuntimeError("S7.5.2 QKV benchmark requires CUDA")
    torch.cuda.set_device(device)
    os.environ.update(config())
    load_native_extension()
    load_native_qkv_stbif_extension()
    case = load_case(args.checkpoint, device)
    exact = exactness(case)
    if not exact["all_exact"]:
        raise RuntimeError("S7.5.2 failed T1-T8 bit-exactness")

    timing = {}
    keepalive = {}
    for phase, initialize in (("init", True), ("steady", False)):
        phase_operations, phase_keepalive = operations(
            case, initialize=initialize
        )
        if args.reverse_config_order:
            phase_operations = dict(reversed(tuple(phase_operations.items())))
        graphs = {
            name: bench.capture_batched_graph(
                operation,
                config(),
                warmup=args.warmup,
                kernels_per_graph=args.operations_per_graph,
            )
            for name, operation in phase_operations.items()
        }
        timing[phase] = bench.measure_graphs(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.operations_per_graph,
            replays_per_round=args.replays_per_round,
        )
        baseline_us = timing[phase]["S7.5_pair"]["median_us"]
        fused_us = timing[phase]["S7.5.2_fused_pair"]["median_us"]
        timing[phase]["comparison"] = {
            "saved_us": baseline_us - fused_us,
            "speedup": baseline_us / fused_us,
        }
        keepalive[phase] = phase_keepalive

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_2_qkv_stbif_fusion",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "shape_mkn": [197, 768, 2304],
        "state_shape": [3, 12, 197, 64],
        "config": config(),
        "capture_order": list(phase_operations),
        "timing_protocol": {
            "warmup": args.warmup,
            "rounds": args.rounds,
            "operations_per_graph": args.operations_per_graph,
            "replays_per_round": args.replays_per_round,
        },
        "exactness": exact,
        "static_accounting": {
            "baseline_nodes_per_block_step": 2,
            "candidate_nodes_per_block_step": 1,
            "dense_qkv_elements": 197 * 2304,
            "dense_qkv_handoff_bytes_per_block_step": 2 * 197 * 2304 * 2,
            "dense_qkv_handoff_bytes_per_network_step": (
                12 * 2 * 197 * 2304 * 2
            ),
            "qkv_bmma_executed": 96768,
        },
        "timing_us": timing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for phase in ("init", "steady"):
        row = timing[phase]
        print(
            f"{phase}: S7.5={row['S7.5_pair']['median_us']:.6f} us "
            f"S7.5.2={row['S7.5.2_fused_pair']['median_us']:.6f} us "
            f"saved={row['comparison']['saved_us']:+.6f} us "
            f"speedup={row['comparison']['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
