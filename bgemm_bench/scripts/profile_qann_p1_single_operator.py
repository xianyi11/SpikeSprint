#!/usr/bin/env python3
"""Run and time one representative P1 or FP16 operator for Nsight Compute."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (REPO_DIR.parent, SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_qann_p1 as p1  # noqa: E402
from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    W4A4Attention,
    W4A4Linear,
    load_qann_w4a4_extension,
)


@dataclass(frozen=True)
class OperatorTarget:
    name: str
    family: str
    shape: str
    description: str


TARGETS = {
    target.name: target
    for target in (
        OperatorTarget(
            "p1_qkv0_standalone",
            "p1",
            "M197_N2304_K768",
            "block 0 QKV including its only standalone A4 input pack",
        ),
        OperatorTarget(
            "p1_qkv_prepacked",
            "p1",
            "M197_N2304_K768",
            "block 1 QKV consuming the A4 pack produced by block 0 FC2",
        ),
        OperatorTarget(
            "p1_proj_pipeline",
            "p1",
            "M197_N768_K768",
            "attention projection producing FC1 packed A4",
        ),
        OperatorTarget(
            "p1_fc1_pipeline",
            "p1",
            "M197_N3072_K768",
            "MLP FC1 producing FC2 packed A4",
        ),
        OperatorTarget(
            "p1_fc2_pipeline",
            "p1",
            "M197_N768_K3072",
            "MLP FC2 producing the next block QKV packed A4",
        ),
        OperatorTarget(
            "p1_fc2_terminal",
            "p1",
            "M197_N768_K3072",
            "last-block MLP FC2 with prepacked input and no next A4 output",
        ),
        OperatorTarget(
            "p1_attention",
            "p1",
            "H12_T197_D64",
            "native signed-INT4 QK/AV plus projection A4 producer pack",
        ),
        OperatorTarget(
            "p2_qkv_prepacked",
            "p2",
            "M197_N2304_K768",
            "P2 M32xN64 shared-staged QKV consuming packed A4",
        ),
        OperatorTarget(
            "p2_fc1_pipeline",
            "p2",
            "M197_N3072_K768",
            "P2 M32xN64 shared-staged FC1 producing FC2 packed A4",
        ),
        OperatorTarget(
            "p3_qkv_prepacked",
            "p3",
            "M197_N2304_K768",
            "P3 K128 double-buffered M32xN64 QKV consuming packed A4",
        ),
        OperatorTarget(
            "p3_fc1_pipeline",
            "p3",
            "M197_N3072_K768",
            "P3 K128 double-buffered M32xN64 FC1 producing FC2 packed A4",
        ),
        OperatorTarget(
            "p5_proj_pipeline",
            "p5",
            "M197_N768_K768",
            "P5 Orin M32xN64 Projection producing FC1 packed A4",
        ),
        OperatorTarget(
            "p5_fc2_pipeline",
            "p5",
            "M197_N768_K3072",
            "P5 Orin M32xN64 FC2 producing the next-block packed A4",
        ),
        OperatorTarget(
            "p5_fc2_terminal",
            "p5",
            "M197_N768_K3072",
            "P5 Orin M32xN64 terminal FC2 without a next packed output",
        ),
        OperatorTarget(
            "fp16_qkv",
            "fp16",
            "M197_N2304_K768",
            "matched FP16 QKV linear",
        ),
        OperatorTarget(
            "fp16_proj",
            "fp16",
            "M197_N768_K768",
            "matched FP16 attention projection linear",
        ),
        OperatorTarget(
            "fp16_fc1",
            "fp16",
            "M197_N3072_K768",
            "matched FP16 MLP FC1 linear",
        ),
        OperatorTarget(
            "fp16_fc2",
            "fp16",
            "M197_N768_K3072",
            "matched FP16 MLP FC2 linear",
        ),
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=tuple(TARGETS), required=True)
    parser.add_argument("--checkpoint", type=Path, default=p1.DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--stabilize-ms", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--p3-mode",
        type=int,
        choices=range(0, 6),
        help="Override BGEMM_QANN_W4A4_P3_MODE after model construction.",
    )
    parser.add_argument(
        "--p5-mode",
        type=int,
        choices=range(2, 8),
        help="Override the relevant P5 Projection/FC2 pipeline mode.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def time_operator(
    function: Callable[[], object],
    warmup: int,
    rounds: int,
    stabilize_ms: int,
) -> dict[str, object]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    started = time.perf_counter()
    while (time.perf_counter() - started) * 1000.0 < stabilize_ms:
        for _ in range(100):
            function()
        torch.cuda.synchronize()

    samples = []
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rounds)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rounds)]
    for start, end in zip(starts, ends):
        start.record()
        function()
        end.record()
    torch.cuda.synchronize()
    for start, end in zip(starts, ends):
        samples.append(float(start.elapsed_time(end)) * 1000.0)
    return {
        "rounds": rounds,
        "median_us": statistics.median(samples),
        "p10_us": percentile(samples, 0.10),
        "p90_us": percentile(samples, 0.90),
        "minimum_us": min(samples),
        "maximum_us": max(samples),
        "mean_us": statistics.fmean(samples),
        "cv_percent": (
            100.0
            * statistics.pstdev(samples)
            / statistics.fmean(samples)
        ),
        "samples_us": samples,
    }


def require_linear(module: torch.nn.Module, name: str) -> W4A4Linear:
    if not isinstance(module, W4A4Linear):
        raise TypeError(f"{name} is not W4A4Linear")
    return module


def require_attention(
    module: torch.nn.Module, name: str
) -> W4A4Attention:
    if not isinstance(module, W4A4Attention):
        raise TypeError(f"{name} is not W4A4Attention")
    return module


@torch.inference_mode()
def build_p1_target(
    target_name: str,
    checkpoint: Path,
    device: torch.device,
) -> tuple[Callable[[], object], list[torch.Tensor]]:
    if target_name.startswith("p5_"):
        stage = p1.STAGES["p5"]
    elif target_name.startswith("p3_"):
        stage = p1.STAGES["p3"]
    elif target_name.startswith("p2_"):
        stage = p1.STAGES["p2"]
    else:
        stage = p1.STAGES["a6"]
    model = p1.build_w4a4(checkpoint, device, stage)
    image = torch.randn(
        (1, 3, 224, 224),
        dtype=torch.float16,
        device=device,
    )
    model(image)
    blocks = model.blocks
    keepalive: list[torch.Tensor] = [image]

    if target_name == "p1_attention":
        attention = require_attention(blocks[0].attn, "blocks.0.attn")
        qkv = torch.randn(
            (1, 197, 2304),
            dtype=torch.float16,
            device=device,
        )
        attention._ensure_attention_workspace(qkv)
        attention.proj._ensure_workspace(attention._attention_output)
        extension = load_qann_w4a4_extension()
        tensors = (
            attention.q_thresholds,
            attention.k_thresholds,
            attention.v_thresholds,
            attention.attention_code_table,
            attention.av_value_table,
            attention.av_code_table,
            attention._packed_q,
            attention._packed_k,
            attention._packed_v,
            attention._attention_output,
            attention.proj._packed_activation,
        )
        if any(tensor is None for tensor in tensors):
            raise RuntimeError(
                "native INT4 attention workspace is incomplete"
            )
        keepalive.extend([qkv, *(tensor for tensor in tensors if tensor is not None)])

        def run_attention() -> None:
            extension.attention_out_fp16(
                qkv,
                attention.q_thresholds,
                attention.k_thresholds,
                attention.v_thresholds,
                attention.attention_code_table,
                attention.av_value_table,
                attention.av_code_table,
                attention._packed_q,
                attention._packed_k,
                attention._packed_v,
                attention._attention_output,
                attention.proj._packed_activation,
                True,
            )

        return run_attention, keepalive

    if target_name == "p1_qkv0_standalone":
        linear = require_linear(blocks[0].attn.qkv, "blocks.0.attn.qkv")
        input_tensor = torch.randn(
            (1, 197, 768), dtype=torch.float16, device=device
        )
        function = lambda: linear(input_tensor)
    elif target_name in (
        "p1_qkv_prepacked",
        "p2_qkv_prepacked",
        "p3_qkv_prepacked",
    ):
        linear = require_linear(blocks[1].attn.qkv, "blocks.1.attn.qkv")
        input_tensor = torch.randn(
            (1, 197, 768), dtype=torch.float16, device=device
        )
        function = lambda: linear(input_tensor)
    elif target_name in ("p1_proj_pipeline", "p5_proj_pipeline"):
        linear = require_linear(blocks[0].attn.proj, "blocks.0.attn.proj")
        input_tensor = torch.randn(
            (1, 197, 768), dtype=torch.float16, device=device
        )
        residual = torch.randn_like(input_tensor)
        keepalive.append(residual)
        function = lambda: linear(input_tensor, residual=residual)
    elif target_name in (
        "p1_fc1_pipeline",
        "p2_fc1_pipeline",
        "p3_fc1_pipeline",
    ):
        linear = require_linear(blocks[0].mlp.fc1, "blocks.0.mlp.fc1")
        input_tensor = torch.randn(
            (1, 197, 768), dtype=torch.float16, device=device
        )
        function = lambda: linear(input_tensor)
    elif target_name in ("p1_fc2_pipeline", "p5_fc2_pipeline"):
        linear = require_linear(blocks[0].mlp.fc2, "blocks.0.mlp.fc2")
        input_tensor = torch.randn(
            (1, 197, 3072), dtype=torch.float16, device=device
        )
        residual = torch.randn(
            (1, 197, 768), dtype=torch.float16, device=device
        )
        keepalive.append(residual)
        function = lambda: linear(input_tensor, residual=residual)
    elif target_name in ("p1_fc2_terminal", "p5_fc2_terminal"):
        linear = require_linear(blocks[-1].mlp.fc2, "blocks.11.mlp.fc2")
        input_tensor = torch.randn(
            (1, 197, 3072), dtype=torch.float16, device=device
        )
        residual = torch.randn(
            (1, 197, 768), dtype=torch.float16, device=device
        )
        keepalive.append(residual)
        function = lambda: linear(input_tensor, residual=residual)
    else:
        raise ValueError(f"unsupported P1 target: {target_name}")

    keepalive.append(input_tensor)
    function()
    return function, keepalive


@torch.inference_mode()
def build_fp16_target(
    target_name: str,
    checkpoint: Path,
    device: torch.device,
) -> tuple[Callable[[], object], list[torch.Tensor]]:
    model = p1.load_model(checkpoint, device)
    block = model.blocks[0]
    if target_name == "fp16_qkv":
        linear = block.attn.qkv
        shape = (1, 197, 768)
    elif target_name == "fp16_proj":
        linear = block.attn.proj
        shape = (1, 197, 768)
    elif target_name == "fp16_fc1":
        linear = block.mlp.fc1
        shape = (1, 197, 768)
    elif target_name == "fp16_fc2":
        linear = block.mlp.fc2[0]
        shape = (1, 197, 3072)
    else:
        raise ValueError(f"unsupported FP16 target: {target_name}")
    input_tensor = torch.randn(shape, dtype=torch.float16, device=device)
    function = lambda: linear(input_tensor)
    function()
    return function, [input_tensor]


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.warmup <= 0 or args.rounds <= 0 or args.stabilize_ms < 0:
        raise ValueError("warmup/rounds must be positive and stabilize-ms nonnegative")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("single-operator profiling requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    target = TARGETS[args.target]
    if target.family in ("p1", "p2", "p3", "p5"):
        function, keepalive = build_p1_target(
            target.name, args.checkpoint.resolve(), device
        )
    else:
        function, keepalive = build_fp16_target(
            target.name, args.checkpoint.resolve(), device
        )
    if args.p3_mode is not None:
        os.environ["BGEMM_QANN_W4A4_P3_MODE"] = str(args.p3_mode)
    if args.p5_mode is not None:
        if "fc2" in target.name and args.p5_mode > 5:
            raise ValueError("P5 FC2 only supports modes 2 through 5")
        mode_name = (
            "BGEMM_QANN_W4A4_P5_PROJ_MODE"
            if "proj" in target.name
            else "BGEMM_QANN_W4A4_P5_FC2_MODE"
        )
        os.environ[mode_name] = str(args.p5_mode)
    timing = time_operator(
        function, args.warmup, args.rounds, args.stabilize_ms
    )

    torch.cuda.nvtx.range_push("profile")
    function()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(device)

    payload = {
        "schema_version": 1,
        "experiment": "qann_p1_single_operator_profile",
        "target": target.name,
        "family": target.family,
        "shape": target.shape,
        "description": target.description,
        "p3_mode": args.p3_mode,
        "p5_mode": args.p5_mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "environment": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "compute_capability": list(
                torch.cuda.get_device_capability(device)
            ),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
        "timing": timing,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"WROTE {args.output}")
    print(
        f"{target.name}: median={timing['median_us']:.3f} us "
        f"p10={timing['p10_us']:.3f} us p90={timing['p90_us']:.3f} us"
    )
    del keepalive
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
