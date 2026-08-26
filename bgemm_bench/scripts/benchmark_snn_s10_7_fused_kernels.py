#!/usr/bin/env python3
"""Ablate S10.7 endpoint address, half4 IO, and state-prefetch candidates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

import benchmark_snn_s10_6_fused_kernels as s106
import benchmark_snn_s10_fused_kernels as bench
from bgemm_bench.torch_extension import load_native_extension


BASELINE = bench.BASELINE
CANDIDATE = bench.CANDIDATE
FEATURE_KEYS = (
    "BGEMM_S10_7_FIXED_SHAPE_BASES",
    "BGEMM_S10_7_ENDPOINT_HALF4_IO",
    "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH",
    "BGEMM_S10_7_REGISTER_OWNER",
    "BGEMM_S10_7_FC1_REGISTER_OWNER",
)
ENDPOINT_CASES = (
    "projection_endpoint_init",
    "projection_endpoint_steady",
    "fc2_endpoint_init",
    "fc2_endpoint_steady",
)
STAGES = {
    "A_fixed_shape_bases": {"BGEMM_S10_7_FIXED_SHAPE_BASES": "1"},
    "B_endpoint_half4_io": {"BGEMM_S10_7_ENDPOINT_HALF4_IO": "1"},
    "C_endpoint_state_prefetch": {
        "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH": "1"
    },
    "D_register_owner": {"BGEMM_S10_7_REGISTER_OWNER": "1"},
    "E_fc1_register_owner": {"BGEMM_S10_7_FC1_REGISTER_OWNER": "1"},
    "AB_fixed_half4": {
        "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
        "BGEMM_S10_7_ENDPOINT_HALF4_IO": "1",
    },
    "ABC_all": {name: "1" for name in FEATURE_KEYS[:3]},
    "AD_register_owner": {
        "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
        "BGEMM_S10_7_REGISTER_OWNER": "1",
    },
    "AE_fc1_register_owner": {
        "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
        "BGEMM_S10_7_FC1_REGISTER_OWNER": "1",
    },
    "ADE_production": {
        "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
        "BGEMM_S10_7_REGISTER_OWNER": "1",
        "BGEMM_S10_7_FC1_REGISTER_OWNER": "1",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=5)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument("--stage", choices=tuple(STAGES))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "results/profiles/snn_s10_7_fused_kernel_ablation_gpu0.json",
    )
    return parser.parse_args()


def production_s106_config() -> dict[str, str]:
    config = s106.base_config()
    config.update(s106.STAGES["accepted_combination"][1])
    config.update({name: "0" for name in FEATURE_KEYS})
    return config


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    load_native_extension()
    baseline = production_s106_config()
    # Fixtures allocate QKV state before per-case apply_config(). Keep the
    # inherited S10.3/S10.4 consumer contract visible during construction.
    for name in (
        "BGEMM_S10_3_AA_INT4",
        "BGEMM_S10_4_AA_COMPACT",
        "BGEMM_S10_QKV_TAIL",
    ):
        if name in baseline:
            os.environ[name] = baseline[name]
    stages = {args.stage: STAGES[args.stage]} if args.stage else STAGES
    output = {}
    for stage, overrides in stages.items():
        candidate = dict(baseline, **overrides)
        configs = {BASELINE: baseline, CANDIDATE: candidate}
        rows = {}
        case_names = tuple(bench.CASE_SPECS)
        for case_name in case_names:
            exactness = bench.exactness_case(case_name, device, configs)
            if not exactness["all_exact"]:
                raise RuntimeError(f"{stage}/{case_name} exactness failed")
            timing, capture_order, kernel = bench.timing_case(
                case_name,
                device,
                configs,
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
        "experiment": "snn_s10_7_fused_kernel_ablation",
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
