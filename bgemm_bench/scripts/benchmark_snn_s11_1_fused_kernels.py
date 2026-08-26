#!/usr/bin/env python3
"""Isolate S11.1 P0-P5 fused-linear candidates against production S11."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

import benchmark_snn_s10_fused_kernels as bench
import benchmark_snn_s11_fused_kernels as s11
from bgemm_bench.torch_extension import load_native_extension


BASELINE = "S11"
CANDIDATE = "S11.1"
# The S10 harness is intentionally reused for fixtures and graph timing.  Give
# its module-level helpers the logical S11 labels so result files cannot be
# mistaken for an old S7.5.3-versus-S10 experiment.
bench.BASELINE = BASELINE
bench.CANDIDATE = CANDIDATE
bench.IMPLEMENTATIONS = (BASELINE, CANDIDATE)
S111_KEYS = (
    "BGEMM_S11_1_FC2_PLANE_SEED",
    "BGEMM_S11_1_FC1_INIT_VECTOR_STORE",
    "BGEMM_S11_1_FC1_LATE_VOLTAGE",
    "BGEMM_S11_1_QKV_WORD_SCRATCH",
    "BGEMM_S11_1_ENDPOINT_HALF2",
    "BGEMM_S11_1_ADDRESS32",
)
STAGES = {
    "P0_fc2_plane_seed": (
        {"BGEMM_S11_1_FC2_PLANE_SEED": "1"},
        ("fc2_endpoint_init", "fc2_endpoint_steady"),
    ),
    "P1_fc1_init_vector_store": (
        {"BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "1"},
        ("fc1_init",),
    ),
    "P2_fc1_late_voltage": (
        {"BGEMM_S11_1_FC1_LATE_VOLTAGE": "1"},
        ("fc1_steady",),
    ),
    "P3_qkv_word_scratch": (
        {"BGEMM_S11_1_QKV_WORD_SCRATCH": "1"},
        ("qkv_init", "qkv_steady"),
    ),
    "P4_projection_half2": (
        {"BGEMM_S11_1_ENDPOINT_HALF2": "1"},
        ("projection_endpoint_init", "projection_endpoint_steady"),
    ),
    "P5_fixed_32bit_address": (
        {"BGEMM_S11_1_ADDRESS32": "1"},
        tuple(bench.CASE_SPECS),
    ),
    "P0P1P2_accepted": (
        {
            "BGEMM_S11_1_FC2_PLANE_SEED": "1",
            "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "1",
            "BGEMM_S11_1_FC1_LATE_VOLTAGE": "1",
        },
        tuple(bench.CASE_SPECS),
    ),
    "P0P1P2P4_accuracy_rejected": (
        {
            "BGEMM_S11_1_FC2_PLANE_SEED": "1",
            "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "1",
            "BGEMM_S11_1_FC1_LATE_VOLTAGE": "1",
            "BGEMM_S11_1_ENDPOINT_HALF2": "1",
        },
        tuple(bench.CASE_SPECS),
    ),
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
        / "results/profiles/snn_s11_1_p0_p5_ablation_gpu0.json",
    )
    return parser.parse_args()


def production_s11_config() -> dict[str, str]:
    config = s11.production_s107_config()
    config.update(
        {
            "BGEMM_S11_CUSTOM_OWNER": "1",
            "BGEMM_S11_FC1_INIT_OWNER": "0",
            "BGEMM_S11_PROJECTION_OWNER": "1",
            "BGEMM_S11_QKV_OWNER": "0",
        }
    )
    config.update({name: "0" for name in S111_KEYS})
    return config


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    load_native_extension()
    baseline = production_s11_config()
    for name in (
        "BGEMM_S10_3_AA_INT4",
        "BGEMM_S10_4_AA_COMPACT",
        "BGEMM_S10_QKV_TAIL",
    ):
        if name in baseline:
            os.environ[name] = baseline[name]
    stages = {args.stage: STAGES[args.stage]} if args.stage else STAGES
    output = {}
    for stage, (overrides, case_names) in stages.items():
        stage_baseline = dict(baseline)
        candidate = dict(stage_baseline, **overrides)
        configs = {BASELINE: stage_baseline, CANDIDATE: candidate}
        rows = {}
        for case_name in case_names:
            exactness = bench.exactness_case(case_name, device, configs)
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
        output[stage] = {
            "overrides": overrides,
            "all_exact": all(row["exactness"]["all_exact"] for row in rows.values()),
            "cases": rows,
        }
    payload = {
        "schema_version": 1,
        "experiment": "snn_s11_1_p0_p5_ablation",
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
        print(f"{stage} exact={stage_row['all_exact']}")
        for case_name, row in stage_row["cases"].items():
            timing = row["timing_us"]
            print(
                f"  {case_name}: {timing[BASELINE]['median_us']:.6f} -> "
                f"{timing[CANDIDATE]['median_us']:.6f} us, "
                f"{timing['comparison']['speedup']:.6f}x"
            )


if __name__ == "__main__":
    main()
