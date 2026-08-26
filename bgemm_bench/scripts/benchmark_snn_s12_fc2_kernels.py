#!/usr/bin/env python3
"""S12 FC1 sentinel, FC2 exactness, and Orin microbenchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_snn_s10_fused_kernels as fused  # noqa: E402
import benchmark_snn_s11_1_fused_kernels as s111  # noqa: E402
import profile_snn_s7_5_3_kernel as fixtures  # noqa: E402
from torch_extension import (  # noqa: E402
    load_native_extension,
    w4a1_linear_packed,
    w4a2_linear_packed,
)


BASELINE = "S11.1"
CANDIDATE = "S12"
S12_KEYS = (
    "BGEMM_S12_FC1_T1_POSITIVE_ONLY",
    "BGEMM_S12_FC2_T1_W4A1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--operations-per-graph", type=int, default=20)
    parser.add_argument("--replays-per-round", type=int, default=3)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s12_fc2_orin.json",
    )
    return parser.parse_args()


def configs() -> dict[str, dict[str, str]]:
    base = s111.production_s11_config()
    base.update(
        {
            "BGEMM_S11_1_FC2_PLANE_SEED": "1",
            "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "1",
            "BGEMM_S11_1_FC1_LATE_VOLTAGE": "1",
            **{name: "0" for name in S12_KEYS},
        }
    )
    candidate = dict(base)
    candidate.update({name: "1" for name in S12_KEYS})
    return {BASELINE: base, CANDIDATE: candidate}


def positive_endpoint_profile(device: torch.device):
    profile = fixtures.make_case("fc2_endpoint_init", device)
    activation = profile.keepalive["activation"]
    activation.negative.zero_()
    activation.negative_fine_flags.zero_()
    return profile


def snapshot(
    profile, config: dict[str, str]
) -> dict[str, torch.Tensor]:
    fused.bench.apply_config(config)
    observed = fused.observed_tensors("fc2_endpoint_init", profile)
    for name in ("positive", "negative"):
        observed[name].zero_()
    profile.operation()
    torch.cuda.synchronize()
    return {name: tensor.clone() for name, tensor in observed.items()}


def endpoint_exactness(
    device: torch.device, config: dict[str, dict[str, str]]
) -> dict[str, Any]:
    baseline = snapshot(positive_endpoint_profile(device), config[BASELINE])
    candidate = snapshot(positive_endpoint_profile(device), config[CANDIDATE])
    return fused.compare_snapshots(baseline, candidate)


def fc1_sentinel(
    device: torch.device, candidate_config: dict[str, str]
) -> dict[str, Any]:
    tensors = fused.bench.make_fc1_case(device)
    operation, _state, workspace = fused.bench.fc1_direct_operation(
        tensors, initialize_state=True
    )
    sentinel = -1515870811
    workspace.negative.fill_(sentinel)
    fused.bench.apply_config(candidate_config)
    operation()
    torch.cuda.synchronize()
    unchanged = bool(torch.all(workspace.negative == sentinel).item())
    return {
        "all_negative_words_unchanged": unchanged,
        "sentinel": sentinel,
        "negative_words": workspace.negative.numel(),
        "positive_nonzero_words": int(torch.count_nonzero(workspace.positive).item()),
    }


def ordinary_pair(device: torch.device):
    profile = positive_endpoint_profile(device)
    keepalive = profile.keepalive
    activation = keepalive["activation"]
    packed_weight = keepalive["packed_weight"]
    weight_scale = keepalive["weight_scale"]
    bias = keepalive["bias"]

    def baseline() -> torch.Tensor:
        return w4a2_linear_packed(
            activation,
            packed_weight,
            weight_scale,
            bias,
            validate_packed=False,
        )

    def candidate() -> torch.Tensor:
        return w4a1_linear_packed(
            activation,
            packed_weight,
            weight_scale,
            bias,
            polarity="positive",
            validate_packed=False,
            validate_binary=False,
        )

    return {BASELINE: baseline, CANDIDATE: candidate}, keepalive


def time_operations(
    operations: dict[str, Callable[[], object]],
    config: dict[str, dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    order = [BASELINE, CANDIDATE]
    if args.reverse_config_order:
        order.reverse()
    graphs = {
        name: fused.bench.capture_batched_graph(
            operations[name],
            config[name],
            warmup=args.warmup,
            kernels_per_graph=args.operations_per_graph,
        )
        for name in order
    }
    rows = fused.bench.measure_graphs(
        graphs,
        warmup=args.warmup,
        rounds=args.rounds,
        kernels_per_graph=args.operations_per_graph,
        replays_per_round=args.replays_per_round,
    )
    baseline = float(rows[BASELINE]["median_us"])
    candidate = float(rows[CANDIDATE]["median_us"])
    rows["comparison"] = {
        "saved_us": baseline - candidate,
        "speedup": baseline / candidate,
        "latency_change_pct": 100.0 * (candidate - baseline) / baseline,
    }
    rows["capture_order"] = order
    return rows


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
        raise RuntimeError("S12 microbenchmark requires CUDA")
    torch.cuda.set_device(device)
    load_native_extension()
    config = configs()

    sentinel = fc1_sentinel(device, config[CANDIDATE])
    endpoint = endpoint_exactness(device, config)
    ordinary_ops, ordinary_keepalive = ordinary_pair(device)
    fused.bench.apply_config(config[BASELINE])
    ordinary_baseline = ordinary_ops[BASELINE]().clone()
    fused.bench.apply_config(config[CANDIDATE])
    ordinary_candidate = ordinary_ops[CANDIDATE]().clone()
    torch.cuda.synchronize()
    ordinary_exact = bool(torch.equal(ordinary_baseline, ordinary_candidate))

    fc1_profiles = {
        name: fixtures.make_case("fc1_init", device)
        for name in (BASELINE, CANDIDATE)
    }
    endpoint_profiles = {
        name: positive_endpoint_profile(device)
        for name in (BASELINE, CANDIDATE)
    }
    timings = {
        "fc1_init_producer": time_operations(
            {name: row.operation for name, row in fc1_profiles.items()},
            config,
            args,
        ),
        "fc2_fused_endpoint_init": time_operations(
            {name: row.operation for name, row in endpoint_profiles.items()},
            config,
            args,
        ),
        "fc2_ordinary_init": time_operations(ordinary_ops, config, args),
    }
    del ordinary_keepalive

    steady_config = {
        BASELINE: config[BASELINE],
        CANDIDATE: config[CANDIDATE],
    }
    fused.BASELINE, fused.CANDIDATE = BASELINE, CANDIDATE
    fused.IMPLEMENTATIONS = (BASELINE, CANDIDATE)
    steady = {
        case: fused.exactness_case(case, device, steady_config)
        for case in ("fc1_steady", "fc2_endpoint_steady")
    }
    all_exact = bool(
        sentinel["all_negative_words_unchanged"]
        and endpoint["all_exact"]
        and ordinary_exact
        and all(row["all_exact"] for row in steady.values())
    )
    payload = {
        "schema_version": 1,
        "experiment": "snn_s12_fc1_fc2_orin",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "configs": config,
        "checks": {
            "fc1_negative_sentinel": sentinel,
            "fc2_fused_endpoint_t1": endpoint,
            "fc2_ordinary_t1_exact": ordinary_exact,
            "t2_plus_s11_1_exact": steady,
            "all_exact": all_exact,
        },
        "timing_protocol": {
            "warmup": args.warmup,
            "rounds": args.rounds,
            "operations_per_graph": args.operations_per_graph,
            "replays_per_round": args.replays_per_round,
            "same_process_abba": True,
            "reverse_config_order": args.reverse_config_order,
        },
        "timing_us": timings,
        "network_t1_route_multiplicity": {
            "fc1_positive_only": 12,
            "fc2_fused_w4a1": 11,
            "fc2_ordinary_w4a1": 1,
        },
        "resource_contract": {
            "geometry": "M32xN64_K256",
            "baseline_shared_bytes": 20 * 1024,
            "s12_fc2_shared_bytes": 18 * 1024,
        },
    }
    if not all_exact:
        raise RuntimeError("S12 exactness/sentinel validation failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")
    print("all_exact=True")
    for name, row in timings.items():
        comparison = row["comparison"]
        print(
            f"{name}: {row[BASELINE]['median_us']:.6f} -> "
            f"{row[CANDIDATE]['median_us']:.6f} us, "
            f"{comparison['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
