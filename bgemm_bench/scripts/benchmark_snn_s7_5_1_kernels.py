#!/usr/bin/env python3
"""Profile S7.5 fused FC1 against the S7.5.1 two-kernel decomposition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import benchmark_snn_s6_linears as bench
from torch_extension.stbif_pack import (
    STBIFPackWorkspace,
    STBIFState,
    load_stbif_pack_extension,
    stbif_pack_step,
)


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s7_5_s7_5_1_fc1_decomposition_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-capture-order", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def s75_config() -> dict[str, str]:
    return {
        "BGEMM_SNN_OPT_VARIANT": "S7.5",
        "BGEMM_S7_5_1_UNFUSED_FC1": "0",
        "BGEMM_W4A2_M_TILE": "32",
        "BGEMM_W4A2_FC1_M_TILE": "32",
        "BGEMM_S6_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FIXED_K_TILES": "1",
        "BGEMM_S7_2_K256_PIPELINE": "1",
        "BGEMM_S6_FC1_STATE_PREFETCH": "0",
        "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
        "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
        "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
        "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
        "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
        "BGEMM_S7_5_FC2_A_REUSE": "1",
        "BGEMM_S7_5_FC1_A_REUSE": "1",
        "BGEMM_S7_5_FC1_STEADY_A_REUSE": "1",
    }


def make_unfused_operation(
    tensors: dict[str, object], *, initialize_state: bool
) -> tuple[object, STBIFState, STBIFPackWorkspace]:
    output_like = torch.empty(
        (1, 197, 3072), device=tensors["weight_scale"].device,
        dtype=torch.float16,
    )
    state = STBIFState.create(output_like, tracer_dtype=torch.int8)
    workspace = STBIFPackWorkspace.create(output_like)
    extension = load_stbif_pack_extension()

    def operation() -> object:
        dense = bench.w4a2_linear_packed(
            tensors["activation"],
            tensors["packed_weight"],
            tensors["weight_scale"],
            tensors["bias"],
            sparsity="dense",
            validate_packed=False,
        )
        return extension.step_out(
            dense,
            state.voltage,
            state.tracer,
            workspace.spike,
            workspace.positive,
            workspace.negative,
            workspace.coarse_flags,
            workspace.fine_flags,
            workspace.positive_fine_flags,
            workspace.negative_fine_flags,
            workspace.tile_list,
            workspace.tile_count,
            0.25,
            0,
            2,
            0,
            initialize_state,
            False,
            False,
            False,
        )

    return operation, state, workspace


def make_pack_operation(
    input_delta: torch.Tensor, *, initialize_state: bool
) -> tuple[object, STBIFState, STBIFPackWorkspace]:
    state = STBIFState.create(input_delta, tracer_dtype=torch.int8)
    workspace = STBIFPackWorkspace.create(input_delta)
    extension = load_stbif_pack_extension()

    def operation() -> object:
        return extension.step_out(
            input_delta,
            state.voltage,
            state.tracer,
            workspace.spike,
            workspace.positive,
            workspace.negative,
            workspace.coarse_flags,
            workspace.fine_flags,
            workspace.positive_fine_flags,
            workspace.negative_fine_flags,
            workspace.tile_list,
            workspace.tile_count,
            0.25,
            0,
            2,
            0,
            initialize_state,
            False,
            False,
            False,
        )

    return operation, state, workspace


def check_exact_t1_t8(tensors: dict[str, object]) -> dict[str, object]:
    activation = tensors["activation"]
    fused_state = bench.W4A2STBIFState.create(activation, 3072)
    fused_workspace = bench.W4A2STBIFPackWorkspace.create(activation, 3072)
    output_like = torch.empty(
        (1, 197, 3072), device=tensors["weight_scale"].device,
        dtype=torch.float16,
    )
    unfused_state = STBIFState.create(output_like, tracer_dtype=torch.int8)
    unfused_workspace = STBIFPackWorkspace.create(output_like)
    per_timestep = []
    for timestep in range(8):
        dense = bench.w4a2_linear_packed(
            activation,
            tensors["packed_weight"],
            tensors["weight_scale"],
            tensors["bias"],
            sparsity="dense",
            validate_packed=False,
        )
        unfused = stbif_pack_step(
            dense,
            unfused_state,
            threshold=0.25,
            qmin=0,
            qmax=2,
            workspace=unfused_workspace,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
        fused = bench.w4a2_linear_packed_stbif(
            activation,
            tensors["packed_weight"],
            tensors["weight_scale"],
            fused_state,
            fused_workspace,
            bias=tensors["bias"],
            threshold=0.25,
            schedule_s9=False,
            validate_packed=False,
        )
        per_timestep.append(
            {
                "timestep": timestep + 1,
                "positive_exact": bool(
                    torch.equal(unfused.packed.positive, fused.positive)
                ),
                "negative_exact": bool(
                    torch.equal(unfused.packed.negative, fused.negative)
                ),
                "voltage_exact": bool(
                    torch.equal(unfused_state.voltage, fused_state.voltage)
                ),
                "tracer_exact": bool(
                    torch.equal(unfused_state.tracer, fused_state.tracer)
                ),
            }
        )
    return {
        "per_timestep": per_timestep,
        "all_exact": all(
            all(value for key, value in row.items() if key != "timestep")
            for row in per_timestep
        ),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(
        args.warmup,
        args.rounds,
        args.operations_per_graph,
        args.replays_per_round,
    ) <= 0:
        raise ValueError("all timing counts must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S7.5.1 FC1 benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = s75_config()
    bench.apply_config(config)
    tensors = bench.make_fc1_case(device)
    dense_reference = bench.w4a2_linear_packed(
        tensors["activation"],
        tensors["packed_weight"],
        tensors["weight_scale"],
        tensors["bias"],
        sparsity="dense",
        validate_packed=False,
    )

    operations = {}
    keepalive = {"tensors": tensors, "dense_reference": dense_reference}
    for phase, initialize_state in (("init", True), ("steady", False)):
        fused = bench.fc1_direct_operation(
            tensors, initialize_state=initialize_state
        )
        unfused = make_unfused_operation(
            tensors, initialize_state=initialize_state
        )
        pack = make_pack_operation(
            dense_reference, initialize_state=initialize_state
        )
        operations[f"S7.5_fused_{phase}"] = fused[0]
        operations[f"S7.5.1_unfused_{phase}"] = unfused[0]
        operations[f"standalone_stbif_pack_{phase}"] = pack[0]
        keepalive[f"fused_{phase}"] = fused[1:]
        keepalive[f"unfused_{phase}"] = unfused[1:]
        keepalive[f"pack_{phase}"] = pack[1:]

    def ordinary_fc1() -> torch.Tensor:
        return bench.w4a2_linear_packed(
            tensors["activation"],
            tensors["packed_weight"],
            tensors["weight_scale"],
            tensors["bias"],
            sparsity="dense",
            validate_packed=False,
        )

    operations["ordinary_fc1_linear"] = ordinary_fc1
    capture_names = list(operations)
    if args.reverse_capture_order:
        capture_names.reverse()
    graphs = {
        name: bench.capture_batched_graph(
            operations[name],
            config,
            warmup=args.warmup,
            kernels_per_graph=args.operations_per_graph,
        )
        for name in capture_names
    }
    timing = bench.measure_graphs(
        graphs,
        warmup=args.warmup,
        rounds=args.rounds,
        kernels_per_graph=args.operations_per_graph,
        replays_per_round=args.replays_per_round,
    )
    for phase in ("init", "steady"):
        fused_us = timing[f"S7.5_fused_{phase}"]["median_us"]
        unfused_us = timing[f"S7.5.1_unfused_{phase}"]["median_us"]
        timing[f"S7.5.1_unfused_{phase}"]["slowdown_vs_fused"] = (
            unfused_us / fused_us
        )
        timing[f"S7.5.1_unfused_{phase}"]["delta_vs_fused_us"] = (
            unfused_us - fused_us
        )

    exactness = check_exact_t1_t8(tensors)
    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_1_unfused_fc1_decomposition",
        "logical_versions": {
            "baseline": "S7.5",
            "candidate": "S7.5.1",
            "runtime_family": "S7.5",
            "candidate_feature": "BGEMM_S7_5_1_UNFUSED_FC1=1",
        },
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "shape_mkn": [197, 768, 3072],
        "state_contract": {
            "voltage": "float16",
            "tracer": "int8",
            "qrange": [0, 2],
            "initial_voltage": 0.5,
            "packed_output": "fragment-major P/N",
        },
        "traffic_bytes_per_block_step": {
            "dense_fc1_output_write": 197 * 3072 * 2,
            "standalone_fc1_output_read": 197 * 3072 * 2,
            "extra_dense_handoff_total": 2 * 197 * 3072 * 2,
        },
        "launches_per_block_step": {"S7.5": 1, "S7.5.1": 2},
        "timing_protocol": {
            "warmup": args.warmup,
            "rounds": args.rounds,
            "operations_per_graph": args.operations_per_graph,
            "replays_per_round": args.replays_per_round,
            "capture_order": capture_names,
            "timer": "CUDA events around batched graph replay",
        },
        "config": config,
        "exactness": exactness,
        "timing_us": timing,
    }
    del keepalive
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for name, values in timing.items():
        print(f"{name}: {values['median_us']:.6f} us")


if __name__ == "__main__":
    main()
