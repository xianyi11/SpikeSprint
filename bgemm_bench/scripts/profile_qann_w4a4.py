#!/usr/bin/env python3
"""Profile matched CUDA-Graph QANN baselines at kernel granularity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

import eval_snn_timesteps as evaluation  # noqa: E402
from bgemm_bench.cuda_graph_inference import QANNCUDAGraph  # noqa: E402
from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    convert_qann_to_w4a4_,
    load_qann_w4a4_extension,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", choices=("fp16", "w4a4"), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup <= 0 or args.replays <= 0:
        raise ValueError("warmup and replays must be positive")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)

    model = evaluation.load_quantized_checkpoint(args.checkpoint).eval().to(device)
    image = torch.randn(1, 3, 224, 224, device=device)
    if args.variant == "fp16":
        model.half()
        image = image.half()
    else:
        load_qann_w4a4_extension()
        convert_qann_to_w4a4_(model)

    graph = QANNCUDAGraph.capture(model, image)
    for _ in range(args.warmup):
        graph.replay()
    torch.cuda.synchronize(device)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.replays):
            graph.replay()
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
                "self_device_us_per_replay": device_us / args.replays,
            }
        )
    rows.sort(key=lambda row: row["self_device_total_us"], reverse=True)
    payload = {
        "schema_version": 1,
        "experiment": "matched_qann_cuda_graph_kernel_profile",
        "variant": args.variant,
        "replays": args.replays,
        "cuda_graph_contract": graph.contract.to_dict(),
        "kernels": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for row in rows[:24]:
        print(
            f"{row['self_device_us_per_replay']:9.3f} us/replay "
            f"{row['calls']:5d} calls {row['kernel']}"
        )


if __name__ == "__main__":
    main()
