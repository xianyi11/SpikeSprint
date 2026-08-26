#!/usr/bin/env python3
"""Same-process S7.4/S7.5 A/B for four-plane A-fragment reuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import benchmark_snn_s6_linears as bench


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_DIR / "results/profiles/snn_s7_4_s7_5_kernel_ab_gpu0.json"
BASELINE = "S7.4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--kernels-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Benchmark only the final S7.4/S7.5 pair (omit isolation controls).",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def configs() -> dict[str, dict[str, str]]:
    common = {
        "BGEMM_W4A2_M_TILE": "32",
        "BGEMM_W4A2_FC1_M_TILE": "32",
        "BGEMM_S6_FC2_M_TILE": "32",
        "BGEMM_S6_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FIXED_K_TILES": "1",
        "BGEMM_S7_2_K256_PIPELINE": "1",
        "BGEMM_S6_FC1_STATE_PREFETCH": "0",
        "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
        "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
        "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
    }

    def variant(
        name: str,
        *,
        master: bool,
        ordinary: bool,
        fc2: bool,
        fc1: bool,
        fc1_steady: bool = False,
    ) -> dict[str, str]:
        return {
            **common,
            "BGEMM_SNN_OPT_VARIANT": name,
            "BGEMM_S7_5_FOUR_PLANE_A_REUSE": str(int(master)),
            "BGEMM_S7_5_ORDINARY_A_REUSE": str(int(ordinary)),
            "BGEMM_S7_5_FC2_A_REUSE": str(int(fc2)),
            "BGEMM_S7_5_FC1_A_REUSE": str(int(fc1)),
            "BGEMM_S7_5_FC1_STEADY_A_REUSE": str(int(fc1_steady)),
        }

    return {
        BASELINE: variant(
            BASELINE, master=False, ordinary=False, fc2=False, fc1=False
        ),
        "S7.5_ordinary_only": variant(
            "S7.5", master=True, ordinary=True, fc2=False, fc1=False
        ),
        "S7.5_fc1_init_only": variant(
            "S7.5", master=True, ordinary=False, fc2=False, fc1=True
        ),
        "S7.5_fc1_all_steps": variant(
            "S7.5",
            master=True,
            ordinary=False,
            fc2=False,
            fc1=True,
            fc1_steady=True,
        ),
        "S7.5_fc2_only": variant(
            "S7.5", master=True, ordinary=False, fc2=True, fc1=False
        ),
        "S7.5_selective": variant(
            "S7.5",
            master=True,
            ordinary=True,
            fc2=False,
            fc1=True,
            fc1_steady=False,
        ),
        "S7.5": variant(
            "S7.5",
            master=True,
            ordinary=True,
            fc2=True,
            fc1=True,
            fc1_steady=True,
        ),
    }


def exact_outputs(operation, variants: dict[str, dict[str, str]]) -> dict[str, bool]:
    outputs = {}
    for name, config in variants.items():
        bench.apply_config(config)
        outputs[name] = operation().detach().clone()
    torch.cuda.synchronize()
    return {
        name: bool(torch.equal(outputs[BASELINE], output))
        for name, output in outputs.items()
        if name != BASELINE
    }


def benchmark_operation(operation, variants, args) -> dict[str, object]:
    graphs = {
        name: bench.capture_batched_graph(
            operation,
            config,
            warmup=args.warmup,
            kernels_per_graph=args.kernels_per_graph,
        )
        for name, config in variants.items()
    }
    timing = bench.measure_graphs(
        graphs,
        warmup=args.warmup,
        rounds=args.rounds,
        kernels_per_graph=args.kernels_per_graph,
        replays_per_round=args.replays_per_round,
    )
    baseline = timing[BASELINE]["median_us"]
    for row in timing.values():
        row["speedup_vs_s74"] = baseline / row["median_us"]
    return timing


def exact_fc1(tensors, variants) -> dict[str, bool]:
    results = {}
    for name, config in variants.items():
        bench.apply_config(config)
        activation = tensors["activation"]
        state = bench.W4A2STBIFState.create(activation, 3072)
        workspace = bench.W4A2STBIFPackWorkspace.create(activation, 3072)
        for _ in range(4):
            frame = bench.w4a2_linear_packed_stbif(
                activation,
                tensors["packed_weight"],
                tensors["weight_scale"],
                state,
                workspace,
                bias=tensors["bias"],
                threshold=0.25,
                validate_packed=False,
            )
        results[name] = (
            frame.positive.clone(),
            frame.negative.clone(),
            state.voltage.clone(),
            state.tracer.clone(),
        )
    torch.cuda.synchronize()
    return {
        name: all(
            torch.equal(reference, candidate)
            for reference, candidate in zip(results[BASELINE], value)
        )
        for name, value in results.items()
        if name != BASELINE
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(
        args.warmup,
        args.rounds,
        args.kernels_per_graph,
        args.replays_per_round,
    ) <= 0:
        raise ValueError("all timing counts must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S7.5 kernel benchmark requires CUDA")
    torch.cuda.set_device(device)
    variants = configs()
    if args.final_only:
        variants = {
            name: variants[name]
            for name in (BASELINE, "S7.5")
        }
    if args.reverse_config_order:
        variants = dict(reversed(tuple(variants.items())))

    payload: dict[str, object] = {
        "schema_version": 1,
        "experiment": "snn_s7_4_s7_5_four_plane_a_reuse_same_process_ab",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "timing": {
            "warmup": args.warmup,
            "rounds": args.rounds,
            "kernels_per_graph": args.kernels_per_graph,
            "replays_per_round": args.replays_per_round,
            "capture_order": list(variants),
        },
        "configs": variants,
        "operators": {},
    }
    operators = payload["operators"]
    assert isinstance(operators, dict)
    for name, shape in {
        "qkv": (768, 2304),
        "projection": (768, 768),
        "fc2": (3072, 768),
    }.items():
        operation, keepalive = bench.make_linear_case(name, *shape, device)
        operators[name] = {
            "shape_mkn": [197, shape[0], shape[1]],
            "exact_vs_s74": exact_outputs(operation, variants),
            "timing_us": benchmark_operation(operation, variants, args),
        }
        del keepalive

    fc1_tensors = bench.make_fc1_case(device)
    fc1_timing = {}
    for phase, initialize_state in (("init", True), ("steady", False)):
        operations = {}
        for name, config in variants.items():
            bench.apply_config(config)
            operation, state, workspace = bench.fc1_direct_operation(
                fc1_tensors, initialize_state=initialize_state
            )
            operations[name] = (operation, state, workspace)
        graphs = {
            name: bench.capture_batched_graph(
                values[0],
                variants[name],
                warmup=args.warmup,
                kernels_per_graph=args.kernels_per_graph,
            )
            for name, values in operations.items()
        }
        timing = bench.measure_graphs(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.kernels_per_graph,
            replays_per_round=args.replays_per_round,
        )
        baseline = timing[BASELINE]["median_us"]
        for row in timing.values():
            row["speedup_vs_s74"] = baseline / row["median_us"]
        fc1_timing[phase] = timing
    operators["fused_fc1_stbif_pack"] = {
        "shape_mkn": [197, 768, 3072],
        "four_step_exact_vs_s74": exact_fc1(fc1_tensors, variants),
        "timing_us": fc1_timing,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for name, row in operators.items():
        timing = row["timing_us"]
        if name == "fused_fc1_stbif_pack":
            timing = timing["init"]
        print(
            name,
            " ".join(
                f"{variant}={values['median_us']:.4f}us"
                for variant, values in timing.items()
            ),
        )


if __name__ == "__main__":
    main()
