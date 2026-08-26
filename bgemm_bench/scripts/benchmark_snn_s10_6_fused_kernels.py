#!/usr/bin/env python3
"""Ablate S10.6 fusion-tail candidates with exactness and CUDA-graph timing."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

import benchmark_snn_s10_fused_kernels as bench
from bgemm_bench.torch_extension import load_native_extension


BASELINE = bench.BASELINE
CANDIDATE = bench.CANDIDATE
FEATURE_KEYS = (
    "BGEMM_S10_6_ENDPOINT_PARAM_HOIST",
    "BGEMM_S10_6_ENDPOINT_DIRECT_PACK",
    "BGEMM_S10_6_TRACE_STORE_SKIP",
    "BGEMM_S10_6_FC1_PREFETCH",
    "BGEMM_S10_6_FC1_PAIR_BARRIER",
    "BGEMM_S10_6_QKV_V_DIRECT_PACK",
    "BGEMM_S10_6_FC1_INIT_STATE_ELIDE",
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/profiles/snn_s10_6_fused_kernel_ablation_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument(
        "--stage",
        choices=tuple(STAGES),
        help="run one named ablation stage instead of the complete suite",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def base_config() -> dict[str, str]:
    # S10.6 is based on the production S10 path.  Do not accidentally revive
    # the measured-negative FC1/endpoint vec4 candidates in ablation timings.
    config = bench.implementation_config(True, accepted_only=True)
    config["BGEMM_S10_3_AA_INT4"] = "1"
    config["BGEMM_S10_4_AA_COMPACT"] = "1"
    config["BGEMM_S6_FC1_STATE_PREFETCH"] = "1"
    config.update({name: "0" for name in FEATURE_KEYS})
    config["BGEMM_S10_6_FC1_PREFETCH"] = "FULL"
    return config


STAGES = {
    "A_endpoint_hoist": (
        ("projection_endpoint_init", "projection_endpoint_steady", "fc2_endpoint_init", "fc2_endpoint_steady"),
        {"BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1"},
    ),
    "AB_endpoint_direct_pack": (
        ("projection_endpoint_init", "projection_endpoint_steady", "fc2_endpoint_init", "fc2_endpoint_steady"),
        {"BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1", "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "1"},
    ),
    "C_trace_store_skip": (
        ("qkv_steady", "fc1_steady", "projection_endpoint_steady", "fc2_endpoint_steady"),
        {"BGEMM_S10_6_TRACE_STORE_SKIP": "1"},
    ),
    "D_chunked_prefetch": (
        ("fc1_steady",),
        {"BGEMM_S10_6_FC1_PREFETCH": "CHUNKED"},
    ),
    "D_late_prefetch": (
        ("fc1_steady",),
        {"BGEMM_S10_6_FC1_PREFETCH": "LATE"},
    ),
    "E_pair_barrier": (
        ("fc1_steady",),
        {"BGEMM_S10_6_FC1_PAIR_BARRIER": "1"},
    ),
    "F_qkv_v_local_barrier": (
        ("qkv_init", "qkv_steady"),
        {"BGEMM_S10_6_QKV_V_DIRECT_PACK": "1"},
    ),
    "G_fc1_init_state_elide": (
        ("fc1_init",),
        {"BGEMM_S10_6_FC1_INIT_STATE_ELIDE": "1"},
    ),
    "accepted_combination": (
        tuple(bench.CASE_SPECS),
        {
            "BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1",
            "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "1",
            "BGEMM_S10_6_TRACE_STORE_SKIP": "1",
            "BGEMM_S10_6_FC1_PREFETCH": "CHUNKED",
            "BGEMM_S10_6_QKV_V_DIRECT_PACK": "0",
            # G is bit-exact but a measured regression; keep it reproducible
            # without enabling it in the accepted S10.6 combination.
            "BGEMM_S10_6_FC1_INIT_STATE_ELIDE": "0",
        },
    ),
}


def config_for_case(config: dict[str, str], case_name: str) -> dict[str, str]:
    result = dict(config)
    if not case_name.startswith(("projection_endpoint_", "fc2_endpoint_")):
        result["BGEMM_S10_6_ENDPOINT_PARAM_HOIST"] = "0"
        result["BGEMM_S10_6_ENDPOINT_DIRECT_PACK"] = "0"
    if not case_name.startswith("fc1_"):
        result["BGEMM_S10_6_FC1_PREFETCH"] = "FULL"
        result["BGEMM_S10_6_FC1_PAIR_BARRIER"] = "0"
        result["BGEMM_S10_6_FC1_INIT_STATE_ELIDE"] = "0"
    elif case_name.endswith("_init"):
        result["BGEMM_S10_6_TRACE_STORE_SKIP"] = "0"
        result["BGEMM_S10_6_FC1_PREFETCH"] = "FULL"
        result["BGEMM_S10_6_FC1_PAIR_BARRIER"] = "0"
    else:
        result["BGEMM_S10_6_FC1_INIT_STATE_ELIDE"] = "0"
    if not case_name.startswith("qkv_"):
        result["BGEMM_S10_6_QKV_V_DIRECT_PACK"] = "0"
    return result


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    load_native_extension()
    baseline = base_config()
    output = {}
    selected_stages = (
        {args.stage: STAGES[args.stage]} if args.stage is not None else STAGES
    )
    for stage, (case_names, overrides) in selected_stages.items():
        candidate = dict(baseline, **overrides)
        configs = {BASELINE: baseline, CANDIDATE: candidate}
        rows = {}
        for case_name in case_names:
            case_configs = {
                name: config_for_case(config, case_name)
                for name, config in configs.items()
            }
            exactness = bench.exactness_case(case_name, device, case_configs)
            if not exactness["all_exact"]:
                raise RuntimeError(f"{stage}/{case_name} exactness failed")
            timing, capture_order, kernel = bench.timing_case(
                case_name,
                device,
                case_configs,
                warmup=args.warmup,
                rounds=args.rounds,
                operations_per_graph=args.operations_per_graph,
                replays_per_round=args.replays_per_round,
                reverse_config_order=args.reverse_config_order,
            )
            rows[case_name] = {
                "exactness": exactness,
                "timing_us": timing,
                "capture_order": capture_order,
                "kernel": kernel,
            }
        output[stage] = {"overrides": overrides, "cases": rows}
    payload = {
        "schema_version": 1,
        "experiment": "snn_s10_6_fused_kernel_ablation",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "reverse_config_order": args.reverse_config_order,
        "baseline": baseline,
        "stages": output,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for stage, stage_row in output.items():
        print(stage)
        for case_name, row in stage_row["cases"].items():
            timing = row["timing_us"]
            print(
                f"  {case_name}: {timing[BASELINE]['median_us']:.6f} -> "
                f"{timing[CANDIDATE]['median_us']:.6f} us, "
                f"{timing['comparison']['speedup']:.6f}x"
            )


if __name__ == "__main__":
    main()
