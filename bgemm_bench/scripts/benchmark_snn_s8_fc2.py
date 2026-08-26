#!/usr/bin/env python3
"""Benchmark the S8 8x1 encoder and transposed sparse FC2 in isolation."""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from bgemm_bench import torch_extension as native


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=197)
    parser.add_argument("--in-features", type=int, default=3072)
    parser.add_argument("--out-features", type=int, default=768)
    parser.add_argument(
        "--densities", type=float, nargs="+", default=[0.01, 0.03, 0.06]
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--seed", type=int, default=8101)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/snn_s8_fc2_microbenchmark.json"),
    )
    return parser.parse_args()


def measure_us(
    fn: Callable[[], object], warmup: int, rounds: int
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rounds)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rounds)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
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
    if (
        args.rows <= 0
        or args.in_features <= 0
        or args.out_features <= 0
        or args.warmup < 0
        or args.rounds <= 0
    ):
        raise ValueError("invalid benchmark dimensions or repetition counts")
    if args.in_features % 512 != 0 or args.out_features % 64 != 0:
        raise ValueError("S8 requires K divisible by 512 and N divisible by 64")
    if any(density < 0.0 or density > 1.0 for density in args.densities):
        raise ValueError("densities must be in [0,1]")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    generator = torch.Generator().manual_seed(args.seed)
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
    groups = (args.rows + 7) // 8
    extension = native.load_native_extension()
    rows = []

    for density_index, density in enumerate(args.densities):
        local_generator = torch.Generator().manual_seed(
            args.seed + density_index + 1
        )
        active = (
            torch.rand(
                (args.rows, args.in_features),
                generator=local_generator,
            )
            < density
        )
        signs = torch.randint(
            0,
            2,
            (args.rows, args.in_features),
            generator=local_generator,
            dtype=torch.int8,
        )
        codes = torch.zeros(
            (args.rows, args.in_features), dtype=torch.int8
        )
        codes[active] = signs[active] * 2 - 1
        activation = native.pack_a2(
            codes.to(device=device, dtype=torch.float32) * 0.125,
            0.125,
            validate=False,
        )
        counts = torch.empty(
            (groups,), device=device, dtype=torch.int32
        )
        entries = torch.empty(
            (groups, args.in_features),
            device=device,
            dtype=torch.int32,
        )
        segments = args.in_features // 32
        segment_counts = torch.empty(
            (groups, segments), device=device, dtype=torch.int32
        )
        segment_entries = torch.empty(
            (groups, segments, 32),
            device=device,
            dtype=torch.int32,
        )
        output = torch.empty(
            (args.rows, args.out_features),
            device=device,
            dtype=torch.float16,
        )

        def encode() -> None:
            extension.encode_a2_s8_segmented_out(
                activation.positive,
                activation.negative,
                segment_counts,
                segment_entries,
                counts,
                entries,
                args.rows,
                args.in_features,
            )

        def sparse_fc2() -> None:
            native.w4a2_linear_packed_s8_segments_out(
                activation,
                packed_weight,
                scale,
                segment_counts,
                segment_entries,
                output,
                bias,
                validate_packed=False,
            )

        def encode_and_sparse_fc2() -> None:
            encode()
            sparse_fc2()

        def dense_fc2() -> torch.Tensor:
            return native.w4a2_linear_packed(
                activation,
                packed_weight,
                scale,
                bias,
                sparsity="dense",
                validate_packed=False,
            )

        encode()
        sparse_fc2()
        expected = dense_fc2()
        if not torch.equal(output, expected):
            mismatch = int(torch.count_nonzero(output != expected).item())
            raise RuntimeError(
                f"S8 output differs from dense FC2 at {mismatch} elements"
            )
        counts_host = counts.cpu()
        active_slots = int(counts_host.sum().item())
        padded_slots = int(
            (((counts_host + 255) // 256) * 256).sum().item()
        )
        encode_timing = measure_us(encode, args.warmup, args.rounds)
        sparse_timing = measure_us(
            sparse_fc2, args.warmup, args.rounds
        )
        combined_timing = measure_us(
            encode_and_sparse_fc2, args.warmup, args.rounds
        )
        dense_timing = measure_us(dense_fc2, args.warmup, args.rounds)
        rows.append(
            {
                "element_density": density,
                "active_slots": active_slots,
                "active_slot_fraction": active_slots
                / (groups * args.in_features),
                "padded_slots": padded_slots,
                "bmma_k256_tiles": padded_slots // 256,
                "encode": encode_timing,
                "sparse_fc2": sparse_timing,
                "encode_plus_sparse_fc2": combined_timing,
                "dense_fc2": dense_timing,
                "fc2_speedup_consumer_only": dense_timing["median_us"]
                / sparse_timing["median_us"],
                "fc2_speedup_including_encode": dense_timing["median_us"]
                / combined_timing["median_us"],
                "bit_exact": True,
            }
        )

    payload = {
        "schema_version": 1,
        "experiment": "snn_s8_transposed_8x1_sparse_fc2_microbenchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "shape": {
            "rows": args.rows,
            "in_features": args.in_features,
            "out_features": args.out_features,
        },
        "timing": {
            "timer": "per-call CUDA events",
            "warmup": args.warmup,
            "rounds": args.rounds,
            "units": "microseconds",
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
