#!/usr/bin/env python3
"""Benchmark the S9 single-plane W4A1 consumer against S7.2 W4A2."""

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

from torch_extension import (  # noqa: E402
    pack_a2,
    pack_w4,
    w4a1_linear_packed,
    w4a1_linear_packed_adaptive,
    w4a1_linear_packed_dynamic,
    w4a2_linear_packed,
)


DEFAULT_OUTPUT = REPO_DIR / "results/profiles/s9_w4a1_consumer.json"
CASES = {
    "qkv": (2304, 768),
    "projection": (768, 768),
    "fc2": (768, 3072),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--kernels-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument(
        "--tag-profile",
        choices=("all01", "all10", "all11", "aggressive", "binary_mixed"),
        default="all01",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def capture(operation: Callable[[], torch.Tensor], repeats: int) -> torch.cuda.CUDAGraph:
    for _ in range(20):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            operation()
    return graph


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "minimum_us": min(samples),
        "maximum_us": max(samples),
        "stdev_us": statistics.pstdev(samples),
    }


def measure(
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


def make_case(
    name: str,
    out_features: int,
    in_features: int,
    device: torch.device,
    tag_profile: str,
) -> tuple[dict[str, Callable[[], torch.Tensor]], dict[str, object]]:
    generator = torch.Generator().manual_seed(9100 + out_features + in_features)
    logical_m16 = (197 + 15) // 16
    k256_tiles = (in_features + 255) // 256
    density_tags_cpu = torch.zeros(16, k256_tiles, dtype=torch.uint8)
    logical_tags = density_tags_cpu[:logical_m16]
    if tag_profile == "all01":
        logical_tags.fill_(1)
    elif tag_profile == "all10":
        logical_tags.fill_(2)
    elif tag_profile == "all11":
        logical_tags.fill_(3)
    elif tag_profile == "aggressive":
        total = logical_tags.numel()
        binary = round(total * 0.61255)
        positive = binary // 2
        order = torch.randperm(total, generator=generator)
        flat = logical_tags.view(-1)
        flat[order[:positive]] = 1
        flat[order[positive:binary]] = 2
        flat[order[binary:]] = 3
    else:
        order = torch.randperm(logical_tags.numel(), generator=generator)
        flat = logical_tags.view(-1)
        midpoint = logical_tags.numel() // 2
        flat[order[:midpoint]] = 1
        flat[order[midpoint:]] = 2

    codes_cpu = torch.zeros(197, in_features, dtype=torch.int8)
    for m16 in range(logical_m16):
        row_start = m16 * 16
        row_end = min(row_start + 16, 197)
        for k256 in range(k256_tiles):
            column_start = k256 * 256
            column_end = min(column_start + 256, in_features)
            shape = (row_end - row_start, column_end - column_start)
            tag = int(density_tags_cpu[m16, k256])
            if tag == 1:
                values = torch.randint(0, 2, shape, generator=generator, dtype=torch.int8)
            elif tag == 2:
                values = -torch.randint(
                    0, 2, shape, generator=generator, dtype=torch.int8
                )
            else:
                values = torch.randint(
                    -1, 2, shape, generator=generator, dtype=torch.int8
                )
            codes_cpu[row_start:row_end, column_start:column_end] = values
    codes = codes_cpu.unsqueeze(0).to(device=device, dtype=torch.float32)
    weight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    activation = pack_a2(codes, 1.0, validate=False)
    packed_weight = pack_w4(weight, validate=False)
    scale = torch.linspace(
        0.001, 0.01, out_features, device=device, dtype=torch.float16
    )
    bias = torch.linspace(
        -0.01, 0.01, out_features, device=device, dtype=torch.float16
    )

    def w4a2() -> torch.Tensor:
        return w4a2_linear_packed(
            activation,
            packed_weight,
            scale,
            bias,
            validate_packed=False,
        )

    density_tags_u8 = density_tags_cpu.to(device)
    shifts = torch.arange(
        0, 2 * k256_tiles, 2, device=device, dtype=torch.int32
    )
    density_tags = torch.sum(
        density_tags_u8.to(torch.int32) << shifts, dim=1
    ).to(torch.int32)

    def w4a1_dynamic() -> torch.Tensor:
        return w4a1_linear_packed_dynamic(
            activation,
            density_tags,
            packed_weight,
            scale,
            bias,
            validate_packed=False,
            validate_tags=False,
        )

    def w4a1_dynamic_binary() -> torch.Tensor:
        return w4a1_linear_packed_dynamic(
            activation,
            density_tags,
            packed_weight,
            scale,
            bias,
            binary_only=True,
            validate_packed=False,
            validate_tags=False,
        )

    dynamic = w4a1_dynamic()
    expected = w4a2()
    torch.cuda.synchronize()
    dynamic_error = (dynamic.float() - expected.float()).abs()
    correctness = {
        "dynamic_exact": bool(torch.equal(dynamic, expected)),
        "dynamic_maximum_absolute_error": float(dynamic_error.max().item()),
    }
    operations = {
        "S7.2_W4A2": w4a2,
        "S9_W4A1_dynamic": w4a1_dynamic,
    }
    if tag_profile in {"all01", "all10", "binary_mixed"}:
        binary_dynamic = w4a1_dynamic_binary()
        binary_error = (binary_dynamic.float() - expected.float()).abs()
        correctness.update(
            {
                "binary_dynamic_exact": bool(torch.equal(binary_dynamic, expected)),
                "binary_dynamic_maximum_absolute_error": float(
                    binary_error.max().item()
                ),
            }
        )
        operations["S9_W4A1_dynamic_binary"] = w4a1_dynamic_binary
    if tag_profile == "aggressive":

        def w4a1_adaptive() -> torch.Tensor:
            return w4a1_linear_packed_adaptive(
                activation,
                density_tags,
                packed_weight,
                scale,
                bias,
                validate_packed=False,
                validate_tags=False,
            )

        adaptive = w4a1_adaptive()
        adaptive_error = (adaptive.float() - expected.float()).abs()
        correctness.update(
            {
                "adaptive_exact": bool(torch.equal(adaptive, expected)),
                "adaptive_maximum_absolute_error": float(
                    adaptive_error.max().item()
                ),
            }
        )
        operations["S9_W4A1_adaptive"] = w4a1_adaptive
    if tag_profile in {"all01", "all10"}:
        polarity = "positive" if tag_profile == "all01" else "negative"

        def w4a1() -> torch.Tensor:
            return w4a1_linear_packed(
                activation,
                packed_weight,
                scale,
                bias,
                polarity=polarity,
                validate_packed=False,
                validate_binary=False,
            )

        specialized = w4a1()
        specialized_error = (specialized.float() - expected.float()).abs()
        correctness.update(
            {
                "specialized_exact": bool(torch.equal(specialized, expected)),
                "specialized_maximum_absolute_error": float(
                    specialized_error.max().item()
                ),
            }
        )
        operations["S9_W4A1_specialized"] = w4a1
    keepalive = {
        "name": name,
        "codes": codes,
        "weight": weight,
        "activation": activation,
        "packed_weight": packed_weight,
        "scale": scale,
        "bias": bias,
        "density_tags": density_tags,
        "tag_histogram": {
            str(tag): int((density_tags_cpu[:logical_m16] == tag).sum().item())
            for tag in range(4)
        },
        "correctness": correctness,
    }
    return operations, keepalive


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    os.environ.update(
        {
            "BGEMM_SNN_OPT_VARIANT": "S7.2",
            "BGEMM_W4A2_M_TILE": "32",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S7_2_K256_PIPELINE": "1",
        }
    )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    records: dict[str, object] = {}
    keepalive = []
    for name, (out_features, in_features) in CASES.items():
        print(f"preparing {name} ({args.tag_profile})", flush=True)
        operations, state = make_case(
            name, out_features, in_features, device, args.tag_profile
        )
        keepalive.append(state)
        graphs = {}
        for operation_name, operation in operations.items():
            print(f"capturing {name} {operation_name}", flush=True)
            graphs[operation_name] = capture(operation, args.kernels_per_graph)
        timings = measure(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.kernels_per_graph,
            replays_per_round=args.replays_per_round,
        )
        baseline = timings["S7.2_W4A2"]["median_us"]
        optimized = timings["S9_W4A1_dynamic"]["median_us"]
        records[name] = {
            "shape": {"M": 197, "N": out_features, "K": in_features},
            "tag_histogram": state["tag_histogram"],
            "correctness": state["correctness"],
            "timings": timings,
            "dynamic_speedup": baseline / optimized,
            "dynamic_latency_reduction_percent": 100.0
            * (baseline - optimized)
            / baseline,
        }
        message = (
            f"{name}: W4A2={baseline:.3f} us, "
            f"dynamic={optimized:.3f} us ({baseline / optimized:.3f}x)"
        )
        if "S9_W4A1_specialized" in timings:
            specialized = timings["S9_W4A1_specialized"]["median_us"]
            records[name]["specialized_speedup"] = baseline / specialized
            message += (
                f", specialized={specialized:.3f} us "
                f"({baseline / specialized:.3f}x)"
            )
        print(message)

    aggregate = {}
    if args.tag_profile == "aggressive":
        baseline_sum = sum(
            case["timings"]["S7.2_W4A2"]["median_us"]
            for case in records.values()
        )
        adaptive_sum = sum(
            case["timings"]["S9_W4A1_adaptive"]["median_us"]
            for case in records.values()
        )
        aggregate = {
            "ordinary_linear_baseline_sum_us": baseline_sum,
            "ordinary_linear_adaptive_sum_us": adaptive_sum,
            "ordinary_linear_adaptive_speedup": baseline_sum / adaptive_sum,
        }
        print(
            f"aggregate ordinary linears: baseline={baseline_sum:.3f} us, "
            f"adaptive={adaptive_sum:.3f} us ({baseline_sum / adaptive_sum:.3f}x)"
        )

    payload = {
        "protocol": {
            "device": str(device),
            "warmup": args.warmup,
            "rounds": args.rounds,
            "kernels_per_graph": args.kernels_per_graph,
            "replays_per_round": args.replays_per_round,
            "activation_generation": "values follow each synthetic tag",
            "tag_profile": args.tag_profile,
            "timing": "CUDA events around batched CUDA Graph replay",
        },
        "cases": records,
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
