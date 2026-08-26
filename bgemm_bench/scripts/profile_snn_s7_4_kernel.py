#!/usr/bin/env python3
"""Launch one S7.3/S7.4 kernel inside CUDA profiler markers for NCU."""

from __future__ import annotations

import argparse
import os

import torch

import benchmark_snn_s6_linears as bench


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("qkv", "projection", "fc2", "fused_fc1"), required=True
    )
    parser.add_argument("--variant", choices=("S7.3", "S7.4"), required=True)
    parser.add_argument("--transpose-alias", choices=(0, 1), type=int, default=1)
    parser.add_argument("--fc2-weight-3-stage", choices=(0, 1), type=int, default=0)
    parser.add_argument(
        "--qkv-transpose-mode",
        choices=("direct", "2cta", "3cta"),
        default="direct",
    )
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    config = {
        "BGEMM_SNN_OPT_VARIANT": args.variant,
        "BGEMM_W4A2_M_TILE": "32",
        "BGEMM_W4A2_FC1_M_TILE": "32",
        "BGEMM_S6_FC2_M_TILE": "32",
        "BGEMM_S6_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
        "BGEMM_S6_FIXED_K_TILES": "1",
        "BGEMM_S7_2_K256_PIPELINE": "1",
        "BGEMM_S6_FC1_STATE_PREFETCH": "0",
        "BGEMM_S7_4_TRANSPOSE_ALIAS": str(args.transpose_alias),
        "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": str(args.fc2_weight_3_stage),
        "BGEMM_S7_4_QKV_TRANSPOSE_MODE": args.qkv_transpose_mode,
    }
    os.environ.update(config)
    device = torch.device("cuda:0")
    if args.case == "fused_fc1":
        tensors = bench.make_fc1_case(device)
        operation, state, workspace = bench.fc1_direct_operation(
            tensors, initialize_state=True
        )
        keepalive = (tensors, state, workspace)
    else:
        shapes = {
            "qkv": (768, 2304),
            "projection": (768, 768),
            "fc2": (3072, 768),
        }
        operation, keepalive = bench.make_linear_case(
            args.case, *shapes[args.case], device
        )
    for _ in range(20):
        operation()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    output = operation()
    torch.cuda.cudart().cudaProfilerStop()
    torch.cuda.synchronize()
    print(args.case, args.variant, type(output).__name__, bool(keepalive))


if __name__ == "__main__":
    main()
