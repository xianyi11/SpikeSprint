#!/usr/bin/env python3
"""Correctness and latency sweep for experimental S10.5 W4A2 linears."""

from __future__ import annotations

import json
import os
import statistics
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from bgemm_bench.torch_extension.native_bgemm import pack_a2
from bgemm_bench.torch_extension.native_w4_bgemm import (
    pack_w4,
    w4a2_linear_packed,
)


VARIANT_ENV = "BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT"
VARIANTS = (
    "BASELINE",
    "M32N32",
    "SPLITK2",
    "M32N32_SPLITK2",
    "SPLITK4",
)


@contextmanager
def selected_variant(variant: str):
    previous = os.environ.get(VARIANT_ENV)
    try:
        if variant == "BASELINE":
            os.environ.pop(VARIANT_ENV, None)
        else:
            os.environ[VARIANT_ENV] = variant
        yield
    finally:
        if previous is None:
            os.environ.pop(VARIANT_ENV, None)
        else:
            os.environ[VARIANT_ENV] = previous


def measure(callable_, *, warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        callable_()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        callable_()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end)) * 1000.0)
    return values


def run_shape(
    M: int,
    N: int,
    K: int,
    *,
    warmup: int,
    repeats: int,
    variants: tuple[str, ...] = VARIANTS,
) -> dict:
    torch.manual_seed(105)
    device = torch.device("cuda")
    dense = torch.randint(-1, 2, (M, K), dtype=torch.int8, device=device)
    activation = pack_a2(dense.float(), 1.0, validate=False)
    weight = torch.randint(-8, 8, (N, K), dtype=torch.int8, device=device)
    packed_weight = pack_w4(weight, validate=False)
    scale = torch.rand(N, dtype=torch.float16, device=device) * 0.04 + 0.001
    bias = torch.randn(N, dtype=torch.float16, device=device) * 0.02

    outputs: dict[str, torch.Tensor] = {}
    rows = []
    for variant in variants:
        with selected_variant(variant):
            output = w4a2_linear_packed(
                activation,
                packed_weight,
                scale,
                bias,
                validate_packed=False,
            )
            torch.cuda.synchronize()
            timings = measure(
                lambda: w4a2_linear_packed(
                    activation,
                    packed_weight,
                    scale,
                    bias,
                    validate_packed=False,
                ),
                warmup=warmup,
                repeats=repeats,
            )
        outputs[variant] = output.detach().clone()
        reference = outputs["BASELINE"]
        difference = (output.float() - reference.float()).abs()
        rows.append(
            {
                "variant": variant,
                "mean_us": statistics.fmean(timings),
                "median_us": statistics.median(timings),
                "min_us": min(timings),
                "max_us": max(timings),
                "max_abs_error": float(difference.max().item()),
                "mean_abs_error": float(difference.mean().item()),
                "allclose": bool(torch.equal(output, reference)),
                "nan": bool(torch.isnan(output).any().item()),
                "inf": bool(torch.isinf(output).any().item()),
            }
        )
    baseline = rows[0]["median_us"]
    for row in rows:
        row["speedup_vs_baseline"] = baseline / row["median_us"]
    return {"M": M, "N": N, "K": K, "results": rows}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="Comma-separated subset of BASELINE,M32N32,SPLITK2,SPLITK4,M32N32_SPLITK2",
    )
    parser.add_argument(
        "--shapes",
        choices=("both", "projection", "fc2"),
        default="both",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bgemm_bench/results/snn_s10_5_linear_sweep.json"),
    )
    args = parser.parse_args()
    variants = tuple(item.strip().upper() for item in args.variants.split(","))
    if not variants or variants[0] != "BASELINE" or any(
        item not in VARIANTS for item in variants
    ):
        raise ValueError(
            "--variants must be a comma-separated subset starting with BASELINE"
        )
    torch.cuda.set_device(args.device)
    os.environ.update(
        {
            "BGEMM_SNN_OPT_VARIANT": "S7.5",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S7_2_K256_PIPELINE": "1",
            "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
            "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
            "BGEMM_S7_5_FC2_A_REUSE": "1",
            "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
            "BGEMM_S10_1_INDEX_OPT": "0",
        }
    )
    shapes = {
        "both": ((197, 768, 768), (197, 768, 3072)),
        "projection": ((197, 768, 768),),
        "fc2": ((197, 768, 3072),),
    }[args.shapes]
    payload = {
        "device": torch.cuda.get_device_name(args.device),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "shapes": [
            run_shape(
                *shape,
                warmup=args.warmup,
                repeats=args.repeats,
                variants=variants,
            )
            for shape in shapes
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
