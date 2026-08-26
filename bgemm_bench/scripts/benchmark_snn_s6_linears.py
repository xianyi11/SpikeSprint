#!/usr/bin/env python3
"""Profile every S6 W4A2 linear candidate with batched CUDA Graphs."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from torch_extension.native_bgemm import pack_a2  # noqa: E402
from torch_extension.native_w4_bgemm import (  # noqa: E402
    W4A2STBIFPackWorkspace,
    W4A2STBIFState,
    load_native_extension,
    pack_w4,
    w4a2_linear_packed,
    w4a2_linear_packed_stbif,
)


DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s6_linear_ablation_gpu0_20260807.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--kernels-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def apply_config(config: dict[str, str]) -> None:
    for name, value in config.items():
        os.environ[name] = value


def capture_batched_graph(
    operation: Callable[[], object],
    config: dict[str, str],
    *,
    warmup: int,
    kernels_per_graph: int,
) -> torch.cuda.CUDAGraph:
    apply_config(config)
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(kernels_per_graph):
            operation()
    return graph


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(values),
        "mean_us": statistics.mean(values),
        "minimum_us": min(values),
        "maximum_us": max(values),
        "stdev_us": statistics.pstdev(values),
    }


def measure_graphs(
    graphs: dict[str, torch.cuda.CUDAGraph],
    *,
    warmup: int,
    rounds: int,
    kernels_per_graph: int,
    replays_per_round: int,
) -> dict[str, dict[str, float]]:
    for graph in graphs.values():
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in graphs}
    names = tuple(graphs)
    for round_index in range(rounds):
        order = names if round_index % 2 == 0 else names[::-1]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays_per_round):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(
                1000.0
                * float(start.elapsed_time(end))
                / (kernels_per_graph * replays_per_round)
            )
    return {name: summarize(values) for name, values in samples.items()}


def ordinary_configs(*, include_m16: bool) -> dict[str, dict[str, str]]:
    common = {
        "BGEMM_W4A2_M_TILE": "32",
        "BGEMM_S6_FC2_M_TILE": "32",
    }
    configs = {
        "S5_serial": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S5",
            "BGEMM_S6_DUAL_A2_ACCUM": "0",
            "BGEMM_S6_FIXED_K_TILES": "0",
        },
        "S6_serial_control": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_DUAL_A2_ACCUM": "0",
            "BGEMM_S6_FIXED_K_TILES": "0",
        },
        "S6_dual_PN_weight_unroll": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "0",
        },
        "S6_final_fixed_K": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
        },
        "S7_2_K256_pipeline": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S7.2",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S7_2_K256_PIPELINE": "1",
        },
    }
    if include_m16:
        configs["S6_FC2_M16_negative"] = {
            **configs["S6_final_fixed_K"],
            "BGEMM_S6_FC2_M_TILE": "16",
        }
    return configs


def make_linear_case(
    name: str,
    in_features: int,
    out_features: int,
    device: torch.device,
) -> tuple[Callable[[], torch.Tensor], dict[str, object]]:
    generator = torch.Generator().manual_seed(
        {"qkv": 6121, "projection": 6123, "fc2": 6125}[name]
    )
    input_codes = torch.randint(
        -1,
        2,
        (1, 197, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device=device, dtype=torch.float32)
    weight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    activation = pack_a2(input_codes, 1.0, validate=False)
    packed_weight = pack_w4(weight, validate=False)
    weight_scale = torch.linspace(
        0.01, 0.03, out_features, device=device, dtype=torch.float16
    )
    bias = torch.linspace(
        -0.01, 0.01, out_features, device=device, dtype=torch.float16
    )

    def operation() -> torch.Tensor:
        return w4a2_linear_packed(
            activation,
            packed_weight,
            weight_scale,
            bias,
            sparsity="dense",
            validate_packed=False,
        )

    keepalive = {
        "input_codes": input_codes,
        "activation": activation,
        "weight": weight,
        "packed_weight": packed_weight,
        "weight_scale": weight_scale,
        "bias": bias,
    }
    return operation, keepalive


def check_ordinary_outputs(
    operation: Callable[[], torch.Tensor],
    configs: dict[str, dict[str, str]],
) -> dict[str, object]:
    outputs = {}
    for name, config in configs.items():
        apply_config(config)
        outputs[name] = operation().detach().clone()
    torch.cuda.synchronize()
    baseline = outputs["S5_serial"]
    return {
        name: {
            "exact": bool(torch.equal(baseline, output)),
            "maximum_absolute_error": float(
                (baseline.float() - output.float()).abs().max().item()
            ),
        }
        for name, output in outputs.items()
        if name != "S5_serial"
    }


def make_fc1_case(device: torch.device) -> dict[str, object]:
    generator = torch.Generator().manual_seed(6131)
    input_codes = torch.randint(
        -1, 2, (1, 197, 768), generator=generator, dtype=torch.int8
    ).to(device=device, dtype=torch.float32)
    weight = torch.randint(
        -8, 8, (3072, 768), generator=generator, dtype=torch.int8
    ).to(device)
    activation = pack_a2(input_codes, 1.0, validate=False)
    packed_weight = pack_w4(weight, validate=False)
    weight_scale = torch.linspace(
        0.01, 0.03, 3072, device=device, dtype=torch.float16
    )
    bias = torch.linspace(
        -0.01, 0.01, 3072, device=device, dtype=torch.float16
    )
    return {
        "input_codes": input_codes,
        "weight": weight,
        "activation": activation,
        "packed_weight": packed_weight,
        "weight_scale": weight_scale,
        "bias": bias,
    }


def fc1_configs() -> dict[str, dict[str, str]]:
    common = {
        "BGEMM_W4A2_FC1_M_TILE": "32",
        "BGEMM_S6_FC1_STATE_PREFETCH": "0",
    }
    return {
        "S5_runtime_state_serial": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S5",
            "BGEMM_S6_FC1_DUAL_A2_ACCUM": "0",
        },
        "S6_state_template_only": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_FC1_DUAL_A2_ACCUM": "0",
        },
        "S6_early_state_prefetch_negative": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_FC1_DUAL_A2_ACCUM": "0",
            "BGEMM_S6_FC1_STATE_PREFETCH": "1",
        },
        "S6_final_dual_PN_fixed_K": {
            **common,
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
        },
    }


def fc1_direct_operation(
    tensors: dict[str, object],
    *,
    initialize_state: bool,
) -> tuple[Callable[[], object], W4A2STBIFState, W4A2STBIFPackWorkspace]:
    activation = tensors["activation"]
    packed_weight = tensors["packed_weight"]
    state = W4A2STBIFState.create(activation, 3072)
    workspace = W4A2STBIFPackWorkspace.create(activation, 3072)
    extension = load_native_extension()
    arguments = (
        activation.positive,
        activation.negative,
        packed_weight.data,
        tensors["weight_scale"],
        tensors["bias"],
        1.0,
        activation.rows,
        activation.in_features,
        packed_weight.out_features,
        state.voltage,
        state.tracer,
        workspace.positive,
        workspace.negative,
        0.25,
        initialize_state,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )

    def operation() -> object:
        return extension.w4a2_linear_packed_stbif_out(*arguments)

    return operation, state, workspace


def check_fc1_outputs(tensors: dict[str, object]) -> dict[str, object]:
    outputs = {}
    states = {}
    for name in ("S5_runtime_state_serial", "S6_final_dual_PN_fixed_K"):
        apply_config(fc1_configs()[name])
        activation = tensors["activation"]
        state = W4A2STBIFState.create(activation, 3072)
        workspace = W4A2STBIFPackWorkspace.create(activation, 3072)
        for _ in range(4):
            output = w4a2_linear_packed_stbif(
                activation,
                tensors["packed_weight"],
                tensors["weight_scale"],
                state,
                workspace,
                bias=tensors["bias"],
                threshold=0.25,
                validate_packed=False,
            )
        outputs[name] = (
            output.positive.detach().clone(),
            output.negative.detach().clone(),
        )
        states[name] = (
            state.voltage.detach().clone(),
            state.tracer.detach().clone(),
        )
    torch.cuda.synchronize()
    baseline_output = outputs["S5_runtime_state_serial"]
    candidate_output = outputs["S6_final_dual_PN_fixed_K"]
    baseline_state = states["S5_runtime_state_serial"]
    candidate_state = states["S6_final_dual_PN_fixed_K"]
    return {
        "timesteps": 4,
        "positive_exact": bool(
            torch.equal(baseline_output[0], candidate_output[0])
        ),
        "negative_exact": bool(
            torch.equal(baseline_output[1], candidate_output[1])
        ),
        "voltage_exact": bool(
            torch.equal(baseline_state[0], candidate_state[0])
        ),
        "tracer_exact": bool(
            torch.equal(baseline_state[1], candidate_state[1])
        ),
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
        raise RuntimeError("S6 linear benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ordinary_results = {}
    ordinary_shapes = {
        "qkv": (768, 2304),
        "projection": (768, 768),
        "fc2": (3072, 768),
    }
    for name, (in_features, out_features) in ordinary_shapes.items():
        operation, keepalive = make_linear_case(
            name, in_features, out_features, device
        )
        configs = ordinary_configs(include_m16=name == "fc2")
        correctness = check_ordinary_outputs(operation, configs)
        graphs = {
            config_name: capture_batched_graph(
                operation,
                config,
                warmup=args.warmup,
                kernels_per_graph=args.kernels_per_graph,
            )
            for config_name, config in configs.items()
        }
        timing = measure_graphs(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.kernels_per_graph,
            replays_per_round=args.replays_per_round,
        )
        ordinary_results[name] = {
            "shape": [197, in_features, out_features],
            "timing": timing,
            "correctness_vs_S5": correctness,
        }
        del graphs, keepalive

    fc1_tensors = make_fc1_case(device)
    fc1_correctness = check_fc1_outputs(fc1_tensors)
    fc1_results = {}
    for initialize_state in (True, False):
        graphs = {}
        keepalive = []
        for name, config in fc1_configs().items():
            apply_config(config)
            operation, state, workspace = fc1_direct_operation(
                fc1_tensors, initialize_state=initialize_state
            )
            graphs[name] = capture_batched_graph(
                operation,
                config,
                warmup=args.warmup,
                kernels_per_graph=args.kernels_per_graph,
            )
            keepalive.extend((operation, state, workspace))
        fc1_results["initialize" if initialize_state else "steady"] = (
            measure_graphs(
                graphs,
                warmup=args.warmup,
                rounds=args.rounds,
                kernels_per_graph=args.kernels_per_graph,
                replays_per_round=args.replays_per_round,
            )
        )

    ordinary_saved = sum(
        result["timing"]["S5_serial"]["median_us"]
        - result["timing"]["S6_final_fixed_K"]["median_us"]
        for result in ordinary_results.values()
    )
    fc1_steady_saved = (
        fc1_results["steady"]["S5_runtime_state_serial"]["median_us"]
        - fc1_results["steady"]["S6_final_dual_PN_fixed_K"]["median_us"]
    )
    fc1_init_saved = (
        fc1_results["initialize"]["S5_runtime_state_serial"]["median_us"]
        - fc1_results["initialize"]["S6_final_dual_PN_fixed_K"]["median_us"]
    )
    payload = {
        "schema_version": 1,
        "experiment": "snn_s6_w4a2_linear_ablation",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "measurement": {
            "timer": "CUDA Event",
            "capture": "batched identical kernels in one CUDA Graph",
            "kernels_per_graph": args.kernels_per_graph,
            "replays_per_round": args.replays_per_round,
            "warmup": args.warmup,
            "rounds": args.rounds,
        },
        "ordinary": ordinary_results,
        "fused_fc1": {
            "shape": [197, 768, 3072],
            "timing": fc1_results,
            "four_step_correctness": fc1_correctness,
        },
        "predicted_kernel_savings": {
            "ordinary_per_block_timestep_us": ordinary_saved,
            "fc1_steady_per_block_timestep_us": fc1_steady_saved,
            "fc1_initialize_per_block_timestep_us": fc1_init_saved,
            "network_12_blocks_steady_timestep_us": 12.0
            * (ordinary_saved + fc1_steady_saved),
            "network_12_blocks_initialize_timestep_us": 12.0
            * (ordinary_saved + fc1_init_saved),
        },
        "final_defaults": {
            "dual_PN_accumulator": True,
            "weight_plane_unroll": True,
            "fixed_K_tiles": {"K768": 2, "K3072": 6},
            "FC1_initialize_template": True,
            "FC1_steady_state_prefetch": False,
            "FC2_CTA": "M32xN64",
        },
    }
    apply_config(
        {
            "BGEMM_SNN_OPT_VARIANT": "S6",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FC1_STATE_PREFETCH": "0",
            "BGEMM_S6_FC2_M_TILE": "32",
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    print(json.dumps(payload["predicted_kernel_savings"], indent=2))


if __name__ == "__main__":
    main()
