#!/usr/bin/env python3
"""Profile warmed torch.compile QANN variants at CUDA-kernel granularity."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

import eval_snn_timesteps as evaluation  # noqa: E402
from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    convert_qann_to_w4a4_,
    load_qann_w4a4_extension,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", choices=("fp16", "w4a4"), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--timing-rounds", type=int, default=100)
    parser.add_argument("--profile-replays", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "rounds": len(values),
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "stdev_ms": statistics.pstdev(values),
    }


def timed_cuda_calls(
    function: torch.nn.Module, image: torch.Tensor, rounds: int
) -> list[float]:
    values = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function(image)
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end)))
    return values


def environment(device: torch.device) -> dict[str, object]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
    }


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.warmup <= 0 or args.timing_rounds <= 0 or args.profile_replays <= 0:
        raise ValueError("warmup, timing-rounds, and profile-replays must be positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA profiling requires a CUDA device")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    model = (
        evaluation.load_quantized_checkpoint(args.checkpoint)
        .eval()
        .to(device)
        .half()
    )
    image = torch.randn(1, 3, 224, 224, device=device).half()
    if args.variant == "w4a4":
        load_qann_w4a4_extension()
        convert_qann_to_w4a4_(model)
        with torch.no_grad():
            model(image)

    # Match benchmark_qann_w4a4_fair.py: compile outside inference_mode and
    # execute the already-compiled callable under no_grad.
    compiled = torch.compile(model, mode="max-autotune")
    with torch.no_grad():
        compiled(image)
        for _ in range(args.warmup):
            compiled(image)
        torch.cuda.synchronize(device)

        timing = summarize(timed_cuda_calls(compiled, image, args.timing_rounds))

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(args.profile_replays):
                compiled(image)
            torch.cuda.synchronize(device)

        output = compiled(image)
        torch.cuda.synchronize(device)

    rows = []
    for event in prof.key_averages():
        device_us = float(
            getattr(
                event,
                "self_device_time_total",
                getattr(event, "self_cuda_time_total", 0.0),
            )
        )
        if device_us <= 0.0:
            continue
        rows.append(
            {
                "kernel": event.key,
                "calls": int(event.count),
                "self_device_total_us": device_us,
                "self_device_us_per_replay": device_us / args.profile_replays,
            }
        )
    rows.sort(key=lambda row: row["self_device_total_us"], reverse=True)

    payload = {
        "schema_version": 1,
        "experiment": "compiled_qann_kernel_profile",
        "variant": args.variant,
        "compile_mode": "max-autotune",
        "input_shape": list(image.shape),
        "input_dtype": str(image.dtype),
        "timing": timing,
        "profile_replays": args.profile_replays,
        "profile_device_time_sum_us_per_replay": sum(
            row["self_device_us_per_replay"] for row in rows
        ),
        "output_finite": bool(torch.isfinite(output).all().item()),
        "environment": environment(device),
        "kernels": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    print(
        f"{args.variant} median={timing['median_ms']:.6f} ms "
        f"profile_device_sum={payload['profile_device_time_sum_us_per_replay']:.3f} us"
    )
    for row in rows[:24]:
        print(
            f"{row['self_device_us_per_replay']:9.3f} us/replay "
            f"{row['calls']:5d} calls {row['kernel']}"
        )


if __name__ == "__main__":
    main()
