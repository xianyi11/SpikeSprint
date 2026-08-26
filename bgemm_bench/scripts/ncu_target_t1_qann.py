#!/usr/bin/env python3
"""Run one NVTX-delimited SNN T1 or compiled-QANN request for Nsight Compute."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (REPO_DIR.parent, SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
from bgemm_bench.cuda_graph_inference import (  # noqa: E402
    FixedHorizonCUDAGraph,
    fixed_horizon_forward,
)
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
    parser.add_argument(
        "--path", choices=("snn_t1", "qann_fp16", "qann_w4a4"), required=True
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--compiled-qann", action="store_true")
    parser.add_argument("--snn-cuda-graph", action="store_true")
    return parser.parse_args()


def make_qann_callable(
    args: argparse.Namespace, device: torch.device
) -> tuple[torch.nn.Module, torch.Tensor]:
    model = (
        evaluation.load_quantized_checkpoint(args.checkpoint)
        .eval()
        .to(device)
        .half()
    )
    image = torch.randn(1, 3, 224, 224, device=device).half()
    if args.path == "qann_w4a4":
        load_qann_w4a4_extension()
        convert_qann_to_w4a4_(model)
        with torch.no_grad():
            model(image)
    if args.compiled_qann:
        compiled = torch.compile(model, mode="max-autotune")
        with torch.no_grad():
            compiled(image)
            for _ in range(args.warmup):
                compiled(image)
        torch.cuda.synchronize(device)
        return compiled, image
    with torch.no_grad():
        model(image)
        for _ in range(args.warmup):
            model(image)
    torch.cuda.synchronize(device)
    return model, image


def make_snn_callable(
    args: argparse.Namespace, device: torch.device
) -> Callable[[], object]:
    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    runtime_args = SimpleNamespace(
        bitpack_backend="native_w4a2",
        model_timesteps=8,
        realization_steps=2,
        native_dyht_stbif=True,
        native_aa_output_pack=True,
        native_w4_fc1_stbif=True,
        native_w4_proj_residual_dyht_stbif=False,
        native_fc2_exact_sparse_t4=False,
    )
    _runtime, snn = graph_benchmark.make_snn(
        qann, "snn_sparse_bitpack", runtime_args, device, role="ncu_t1"
    )
    samples, _indices = graph_benchmark.load_samples(
        args.data, 1, args.seed, device
    )
    image = samples[0]["images"]
    zero_image = torch.zeros_like(image)
    if args.snn_cuda_graph:
        runner = FixedHorizonCUDAGraph.capture(
            snn, image, 1, warmup_requests=args.warmup
        )
        for _ in range(args.warmup):
            runner.replay(horizon=1)
        torch.cuda.synchronize(device)
        return lambda: runner.replay(horizon=1)
    for _ in range(args.warmup):
        fixed_horizon_forward(snn, image, zero_image, 1)
    torch.cuda.synchronize(device)
    return lambda: fixed_horizon_forward(snn, image, zero_image, 1)


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.path == "snn_t1" and not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.warmup <= 0:
        raise ValueError("warmup must be positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA profiling requires a CUDA device")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    if args.path == "snn_t1":
        with torch.inference_mode():
            callable_model = make_snn_callable(args, device)
            torch.cuda.nvtx.range_push("profile")
            callable_model()
            torch.cuda.nvtx.range_pop()
    else:
        callable_model, image = make_qann_callable(args, device)
        with torch.no_grad():
            torch.cuda.nvtx.range_push("profile")
            callable_model(image)
            torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
