#!/usr/bin/env python3
"""Benchmark the isolated production linear kernels used by S7.5.3.

Each CUDA Graph contains repeated launches of exactly one compiled kernel
specialization.  Stateful factories pin the init/steady selector before every
capture-time invocation, so one graph never mixes the two phases.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Callable

import torch

import profile_snn_s7_5_3_kernel as profile_driver


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s7_5_3_linear_kernel_latency_gpu0.json"
)

CASE_SPECS = {
    "qkv_init": ("qkv", "init", [197, 768, 2304], 252),
    "qkv_steady": ("qkv", "steady", [197, 768, 2304], 252),
    "projection_endpoint_init": (
        "projection_endpoint",
        "init",
        [197, 768, 768],
        84,
    ),
    "projection_endpoint_steady": (
        "projection_endpoint",
        "steady",
        [197, 768, 768],
        84,
    ),
    "fc1_init": ("fused_fc1", "init", [197, 768, 3072], 384),
    "fc1_steady": ("fused_fc1", "steady", [197, 768, 3072], 384),
    "fc2_endpoint_init": (
        "fc2_endpoint",
        "init",
        [197, 3072, 768],
        84,
    ),
    "fc2_endpoint_steady": (
        "fc2_endpoint",
        "steady",
        [197, 3072, 768],
        84,
    ),
    "fc2_tail": ("fc2_tail", "init", [197, 3072, 768], 84),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--kernels-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-capture-order", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def capture_repeated_kernel(
    operation: Callable[[], object],
    *,
    warmup: int,
    kernels_per_graph: int,
) -> torch.cuda.CUDAGraph:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(kernels_per_graph):
            operation()
    return graph


def summarize(samples_us: list[float]) -> dict[str, float | int]:
    ordered = sorted(samples_us)
    return {
        "sample_count": len(samples_us),
        "median_us": statistics.median(samples_us),
        "mean_us": statistics.mean(samples_us),
        "minimum_us": ordered[0],
        "maximum_us": ordered[-1],
        "stdev_us": statistics.pstdev(samples_us),
        "p25_us": ordered[(len(ordered) - 1) // 4],
        "p75_us": ordered[(3 * (len(ordered) - 1)) // 4],
    }


def measure_balanced(
    graphs: dict[str, torch.cuda.CUDAGraph],
    *,
    warmup: int,
    rounds: int,
    kernels_per_graph: int,
    replays_per_round: int,
) -> dict[str, dict[str, object]]:
    for graph in graphs.values():
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()

    names = tuple(graphs)
    samples: dict[str, list[float]] = {name: [] for name in names}
    for round_index in range(rounds):
        # Forward/reverse ordering balances clock and temperature drift across
        # the nine differently sized production specializations.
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

    return {
        name: {
            **summarize(values),
            "samples_us": values,
        }
        for name, values in samples.items()
    }


def aggregate_block_latency(
    timings: dict[str, dict[str, object]], phase: str
) -> dict[str, float | str]:
    qkv = float(timings[f"qkv_{phase}"]["median_us"])
    projection = float(
        timings[f"projection_endpoint_{phase}"]["median_us"]
    )
    fc1 = float(timings[f"fc1_{phase}"]["median_us"])
    fc2_endpoint = float(
        timings[f"fc2_endpoint_{phase}"]["median_us"]
    )
    fc2_tail = float(timings["fc2_tail"]["median_us"])
    fc2_weighted = (11.0 * fc2_endpoint + fc2_tail) / 12.0
    per_block = qkv + projection + fc1 + fc2_weighted
    return {
        "qkv_us": qkv,
        "projection_endpoint_us": projection,
        "fc1_us": fc1,
        "fc2_endpoint_us": fc2_endpoint,
        "fc2_tail_us": fc2_tail,
        "fc2_weighted_mean_us": fc2_weighted,
        "fc2_weighted_formula": "(11 * endpoint + 1 * tail) / 12",
        "per_transformer_block_us": per_block,
        "network_12_blocks_linear_pool_us": 12.0 * per_block,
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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for S7.5.3 kernel timing")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must select a CUDA device")

    profile_driver.configure_s753()
    torch.cuda.set_device(device)
    case_names = tuple(CASE_SPECS)
    if args.reverse_capture_order:
        case_names = case_names[::-1]

    profiles = {}
    graphs = {}
    with torch.cuda.device(device):
        for case_name in case_names:
            profile = profile_driver.make_case(case_name, device)
            profiles[case_name] = profile
            graphs[case_name] = capture_repeated_kernel(
                profile.operation,
                warmup=args.warmup,
                kernels_per_graph=args.kernels_per_graph,
            )
        timings = measure_balanced(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.kernels_per_graph,
            replays_per_round=args.replays_per_round,
        )

    operators = {}
    for case_name in CASE_SPECS:
        _, phase, shape_mkn, grid_ctas = CASE_SPECS[case_name]
        operators[case_name] = {
            "phase": "stateless" if case_name == "fc2_tail" else phase,
            "shape_mkn": shape_mkn,
            "grid_ctas": grid_ctas,
            "expected_kernel": profiles[case_name].expected_kernel,
            "timing_us": timings[case_name],
        }

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_3_isolated_production_linear_kernel_latency",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "timing_contract": {
            "timer": "CUDA Event",
            "capture": "one specialization repeated in one CUDA Graph",
            "warmup": args.warmup,
            "rounds": args.rounds,
            "kernels_per_graph": args.kernels_per_graph,
            "replays_per_round": args.replays_per_round,
            "measurement_order": "forward/reverse alternating each round",
            "capture_order": list(case_names),
            "reported_operator_latency": (
                "graph elapsed / kernels_per_graph / replays_per_round"
            ),
            "stateful_phase_contract": (
                "init/steady selector is fixed before every capture-time "
                "operation; no graph mixes phase specializations"
            ),
        },
        "operators": operators,
        "per_transformer_block": {
            "T1": aggregate_block_latency(timings, "init"),
            "steady": aggregate_block_latency(timings, "steady"),
        },
        "network_call_multiplicity_per_timestep": {
            "qkv": 12,
            "projection_endpoint": 12,
            "fc1": 12,
            "fc2_endpoint": 11,
            "fc2_tail": 1,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"WROTE {args.output}")
    for case_name, row in operators.items():
        timing = row["timing_us"]
        print(f"{case_name}: {timing['median_us']:.6f} us")
    for phase, row in payload["per_transformer_block"].items():
        print(
            f"{phase}: block={row['per_transformer_block_us']:.6f} us "
            f"network12={row['network_12_blocks_linear_pool_us']:.6f} us"
        )


if __name__ == "__main__":
    main()
