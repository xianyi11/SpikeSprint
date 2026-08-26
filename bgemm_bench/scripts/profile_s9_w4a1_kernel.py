#!/usr/bin/env python3
"""Launch one selected S7.2/S9 linear kernel for Nsight Compute."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from torch_extension import (  # noqa: E402
    pack_a2,
    pack_w4,
    w4a1_linear_packed,
    w4a1_linear_packed_dynamic,
    w4a2_linear_packed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("qkv", "projection", "fc2"), required=True)
    parser.add_argument(
        "--mode",
        choices=(
            "w4a2",
            "specialized",
            "dynamic",
            "dynamic_byte_rollback",
            "sign_aware",
        ),
        required=True,
    )
    parser.add_argument(
        "--raw-tag",
        type=int,
        choices=range(7),
        default=1,
        help="Direct uint8 S9 tag for dynamic_byte_rollback mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.update(
        {
            "BGEMM_SNN_OPT_VARIANT": "S7.2",
            "BGEMM_W4A2_M_TILE": "32",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S7_2_K256_PIPELINE": "1",
        }
    )
    shapes = {
        "qkv": (2304, 768),
        "projection": (768, 768),
        "fc2": (768, 3072),
    }
    n, k = shapes[args.case]
    device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(9200 + n + k)
    codes = torch.randint(
        0, 2, (1, 197, k), generator=generator, dtype=torch.int8
    ).to(device=device, dtype=torch.float32)
    weight = torch.randint(
        -8, 8, (n, k), generator=generator, dtype=torch.int8
    ).to(device)
    activation = pack_a2(codes, 1.0, validate=False)
    packed_weight = pack_w4(weight, validate=False)
    scale = torch.ones(n, device=device, dtype=torch.float16)
    bias = torch.zeros(n, device=device, dtype=torch.float16)
    tags_u8 = torch.full(
        (activation.padded_rows // 16, (k + 255) // 256),
        args.raw_tag if args.mode == "dynamic_byte_rollback" else 1,
        device=device,
        dtype=torch.uint8,
    )
    shifts = torch.arange(
        0, 2 * tags_u8.shape[1], 2, device=device, dtype=torch.int32
    )
    tags = torch.sum(tags_u8.to(torch.int32) << shifts, dim=1).to(torch.int32)

    if args.mode == "sign_aware":
        scale = scale.float()
        bias = bias.float()
        operation = lambda: w4a2_linear_packed(  # noqa: E731
            activation,
            packed_weight,
            scale,
            bias,
            sparsity="sign_aware",
            validate_packed=False,
        )
    elif args.mode == "w4a2":
        operation = lambda: w4a2_linear_packed(  # noqa: E731
            activation,
            packed_weight,
            scale,
            bias,
            validate_packed=False,
        )
    elif args.mode == "specialized":
        operation = lambda: w4a1_linear_packed(  # noqa: E731
            activation,
            packed_weight,
            scale,
            bias,
            polarity="positive",
            validate_packed=False,
            validate_binary=False,
        )
    elif args.mode == "dynamic":
        operation = lambda: w4a1_linear_packed_dynamic(  # noqa: E731
            activation,
            tags,
            packed_weight,
            scale,
            bias,
            validate_packed=False,
            validate_tags=False,
        )
    else:
        voltage = torch.full(
            (197, k), 0.5, device=device, dtype=torch.float16
        )
        tracer = torch.zeros((197, k), device=device, dtype=torch.int8)
        operation = lambda: w4a1_linear_packed_dynamic(  # noqa: E731
            activation,
            tags_u8,
            packed_weight,
            scale,
            bias,
            binary_only=True,
            byte_tags=True,
            rollback_voltage=voltage,
            rollback_tracer=tracer,
            validate_packed=False,
            validate_tags=False,
        )

    for _ in range(20):
        operation()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    output = operation()
    torch.cuda.cudart().cudaProfilerStop()
    torch.cuda.synchronize()
    print(args.case, args.mode, tuple(output.shape), output.dtype)


if __name__ == "__main__":
    main()
