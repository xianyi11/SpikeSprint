#!/usr/bin/env python3
"""Profile S8.3 M32-union FC2 consumer variants in isolation."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import torch

from bgemm_bench import torch_extension as native


PHASES = (
    "metadata",
    "weight_gather",
    "activation_fragment",
    "weight_fragment",
    "mma",
    "epilogue",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=197)
    parser.add_argument("--in-features", type=int, default=3072)
    parser.add_argument("--out-features", type=int, default=768)
    parser.add_argument("--density", type=float, default=0.03)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=8320)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def measure_us(
    operation: Callable[[], object],
    *,
    prepare: Optional[Callable[[], object]],
    warmup: int,
    rounds: int,
) -> dict[str, float]:
    for _ in range(warmup):
        if prepare is not None:
            prepare()
        operation()
    torch.cuda.synchronize()
    starts = []
    ends = []
    for _ in range(rounds):
        if prepare is not None:
            prepare()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        starts.append(start)
        ends.append(end)
    torch.cuda.synchronize()
    values = [
        float(start.elapsed_time(end)) * 1000.0
        for start, end in zip(starts, ends)
    ]
    return {
        "median_us": statistics.median(values),
        "mean_us": statistics.fmean(values),
        "minimum_us": min(values),
        "maximum_us": max(values),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.in_features % 512 or args.out_features % 64:
        raise ValueError("S8.3 requires K divisible by 512 and N by 64")
    if not 0.0 <= args.density <= 1.0:
        raise ValueError("density must be in [0,1]")
    if args.warmup < 0 or args.rounds <= 0:
        raise ValueError("warmup must be nonnegative and rounds positive")

    os.environ["BGEMM_SNN_OPT_VARIANT"] = "S8.3"
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    generator = torch.Generator().manual_seed(args.seed)
    active = torch.rand(
        (args.rows, args.in_features), generator=generator
    ) < args.density
    signs = (
        torch.randint(
            0,
            2,
            (args.rows, args.in_features),
            generator=generator,
            dtype=torch.int8,
        )
        * 2
        - 1
    )
    codes = torch.zeros((args.rows, args.in_features), dtype=torch.int8)
    codes[active] = signs[active]
    activation = native.pack_a2(
        codes.to(device=device, dtype=torch.float32) * 0.125,
        0.125,
        validate=False,
    )
    qweight = torch.randint(
        -8,
        8,
        (args.out_features, args.in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    packed_weight = native.pack_w4(qweight, validate=False)
    scale = torch.linspace(
        0.00390625,
        0.03125,
        args.out_features,
        device=device,
        dtype=torch.float16,
    )
    bias = torch.linspace(
        -0.0625,
        0.0625,
        args.out_features,
        device=device,
        dtype=torch.float16,
    )
    groups = (args.rows + 31) // 32
    headers = torch.zeros(groups, device=device, dtype=torch.int32)
    k_indices = torch.empty(
        (groups, args.in_features), device=device, dtype=torch.int16
    )
    masks = torch.empty(
        (groups, args.in_features), device=device, dtype=torch.int64
    )
    output = torch.empty(
        (args.rows, args.out_features), device=device, dtype=torch.float16
    )
    partial = torch.empty(
        (2, groups * 32, args.out_features),
        device=device,
        dtype=torch.int32,
    )
    extension = native.load_native_extension()

    def encode() -> None:
        extension.encode_a2_s83_out(
            activation.positive,
            activation.negative,
            headers,
            k_indices,
            masks,
            args.rows,
            args.in_features,
        )

    encode()
    torch.cuda.synchronize()
    counts = (headers & 0xFFFF).clone()

    def restore_headers() -> None:
        headers.copy_(counts)

    def normal() -> torch.Tensor:
        return native.w4a2_linear_packed_s83_rowslab_out(
            activation,
            packed_weight,
            scale,
            headers,
            k_indices,
            masks,
            output,
            bias,
            validate_packed=False,
        )

    def split_k() -> torch.Tensor:
        return native.w4a2_linear_packed_s83_splitk_out(
            activation,
            packed_weight,
            scale,
            headers,
            k_indices,
            masks,
            partial,
            output,
            bias,
            validate_packed=False,
        )

    def dense() -> torch.Tensor:
        return native.w4a2_linear_packed(
            activation,
            packed_weight,
            scale,
            bias,
            sparsity="dense",
            validate_packed=False,
        )

    dense_output = dense()
    results: dict[str, object] = {}
    for label, n_tile, consumer_warps, operation in (
        ("m32n64", "64", "8", normal),
        ("m32n64_four_warp_ablation", "64", "4", normal),
        ("m32n32_ablation", "32", "8", normal),
        ("m32n64_split_k2_ablation", "64", "8", split_k),
    ):
        os.environ["BGEMM_S83_CTA_N"] = n_tile
        os.environ["BGEMM_S83_CONSUMER_WARPS"] = consumer_warps
        restore_headers()
        operation()
        torch.cuda.synchronize()
        mismatch = int(torch.count_nonzero(output != dense_output).item())
        timing = measure_us(
            operation,
            prepare=restore_headers,
            warmup=args.warmup,
            rounds=args.rounds,
        )
        result: dict[str, object] = {
            "timing": timing,
            "bit_exact": mismatch == 0,
            "mismatch_elements": mismatch,
        }
        if operation is normal:
            restore_headers()
            cycles = extension.profile_w4a2_linear_packed_s83_rowslab_out(
                headers,
                k_indices,
                masks,
                packed_weight.s8_int4_data,
                scale,
                bias,
                activation.activation_scale,
                args.rows,
                args.in_features,
                args.out_features,
                output,
            )
            torch.cuda.synchronize()
            phase_cycles = cycles.to(torch.float64).mean(dim=(0, 1, 2)).cpu()
            cycle_sum = float(phase_cycles.sum().item())
            result["phase_mean_warp_cycles"] = {
                name: float(value)
                for name, value in zip(PHASES, phase_cycles.tolist())
            }
            result["phase_fraction"] = {
                name: float(value) / cycle_sum
                for name, value in zip(PHASES, phase_cycles.tolist())
            }
        results[label] = result

    dense_timing = measure_us(
        dense, prepare=None, warmup=args.warmup, rounds=args.rounds
    )
    payload = {
        "schema_version": 1,
        "experiment": "snn_s8_3_m32_four_m8_union_fc2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "shape": {
            "rows": args.rows,
            "in_features": args.in_features,
            "out_features": args.out_features,
        },
        "element_density": args.density,
        "m32_group_counts": counts.cpu().tolist(),
        "union_slots": int(counts.sum().item()),
        "union_capacity_fraction": float(counts.sum().item())
        / (groups * args.in_features),
        "dense": {"timing": dense_timing},
        "variants": results,
    }
    print(json.dumps(payload, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
