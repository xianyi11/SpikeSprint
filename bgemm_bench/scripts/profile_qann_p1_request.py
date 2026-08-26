#!/usr/bin/env python3
"""Emit one NVTX-delimited native-INT4 P1 direct CUDA Graph request."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (REPO_DIR.parent, SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_qann_p1 as p1  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=p1.DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1701)
    return parser.parse_args()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.warmup <= 0:
        raise ValueError("warmup must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("P1 request profiling requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    model = p1.build_w4a4(
        args.checkpoint.resolve(), device, p1.STAGES["a6"]
    )
    image = torch.randn(
        (1, 3, 224, 224), dtype=torch.float16, device=device
    )
    graph = p1.ForwardCUDAGraph.capture(model, image, args.warmup)
    for _ in range(args.warmup):
        graph.replay()
    torch.cuda.synchronize(device)

    torch.cuda.nvtx.range_push("profile")
    graph.replay()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
