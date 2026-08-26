#!/usr/bin/env python3
"""Measure the isolated S3/S4 kernels used by one ViT-B timestep."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from torch_extension.dyht_stbif_pack import (  # noqa: E402
    DyHTSTBIFPackState,
    dyht_stbif_pack_step,
)
from torch_extension.native_bgemm import pack_a2  # noqa: E402
from torch_extension.native_qkv_stbif import (  # noqa: E402
    empty_qkv_stbif_state,
    make_qkv_stbif_config,
    qkv_stbif_step_,
)
from torch_extension.native_w4_bgemm import (  # noqa: E402
    pack_w4,
    w4a2_linear_packed,
)
from torch_extension.stbif_pack import STBIFPackWorkspace  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s4_component_ab.json",
    )
    return parser.parse_args()


def measure(
    operation: Callable[[], object],
    *,
    warmup: int,
    rounds: int,
    repeats: int,
) -> dict[str, float]:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    values = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            operation()
        end.record()
        end.synchronize()
        values.append(1000.0 * float(start.elapsed_time(end)) / repeats)
    return {
        "median_us": statistics.median(values),
        "mean_us": statistics.mean(values),
        "minimum_us": min(values),
        "maximum_us": max(values),
        "stdev_us": statistics.pstdev(values),
    }


def measure_pair(
    baseline: Callable[[], object],
    candidate: Callable[[], object],
    *,
    warmup: int,
    rounds: int,
    repeats: int,
    operations_per_call: int = 1,
) -> tuple[dict[str, float], dict[str, float]]:
    for index in range(warmup):
        (baseline if index % 2 == 0 else candidate)()
        (candidate if index % 2 == 0 else baseline)()
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    operations = {"baseline": baseline, "candidate": candidate}
    for pair in range(rounds):
        order = (
            ("baseline", "candidate")
            if pair % 2 == 0
            else ("candidate", "baseline")
        )
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                operations[name]()
            end.record()
            end.synchronize()
            samples[name].append(
                1000.0
                * float(start.elapsed_time(end))
                / (repeats * operations_per_call)
            )

    def summarize(values: list[float]) -> dict[str, float]:
        return {
            "median_us": statistics.median(values),
            "mean_us": statistics.mean(values),
            "minimum_us": min(values),
            "maximum_us": max(values),
            "stdev_us": statistics.pstdev(values),
        }

    return summarize(samples["baseline"]), summarize(samples["candidate"])


def linear_case(
    *,
    rows: int,
    in_features: int,
    out_features: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Callable[[], object]:
    generator = torch.Generator().manual_seed(seed)
    activation = torch.randint(
        -1,
        2,
        (1, rows, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device=device, dtype=torch.float32)
    weight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    packed_activation = pack_a2(activation, 1.0)
    packed_weight = pack_w4(weight)
    scale = torch.linspace(
        0.01, 0.03, out_features, device=device, dtype=dtype
    )
    bias = torch.linspace(
        -0.01, 0.01, out_features, device=device, dtype=dtype
    )

    def operation():
        return w4a2_linear_packed(
            packed_activation,
            packed_weight,
            scale,
            bias,
            sparsity="dense",
            validate_packed=False,
        )

    return operation


def qkv_state_case(
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Callable[[], object]:
    os.environ["BGEMM_SNN_OPT_VARIANT"] = (
        "S4" if dtype == torch.float16 else "S3"
    )
    config = make_qkv_stbif_config((0.25, 0.25, 0.25))
    state = empty_qkv_stbif_state(
        1, 12, 197, 64, config, device=device
    )
    qkv = torch.randn(
        1, 197, 2304, device=device, dtype=dtype
    )

    def operation():
        return qkv_stbif_step_(qkv, state, emit_aux=False)

    return operation


def dyht_case(
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Callable[[], object]:
    input_delta = torch.randn(1, 197, 768, device=device, dtype=dtype)
    alpha = torch.full((768,), 0.25, device=device, dtype=dtype)
    beta = torch.zeros(768, device=device, dtype=dtype)
    gamma = torch.ones(1, device=device, dtype=dtype)
    state = DyHTSTBIFPackState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)

    def operation():
        return dyht_stbif_pack_step(
            input_delta,
            alpha,
            beta,
            gamma,
            state,
            threshold=0.25,
            qmin=-2,
            qmax=2,
            workspace=workspace,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )

    return operation


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(args.warmup, args.rounds, args.repeats) <= 0:
        raise ValueError("warmup, rounds, and repeats must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("component benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["BGEMM_W4A2_M_TILE"] = "32"
    os.environ["BGEMM_SNN_STATE_VARIANT"] = "S1"

    cases = {
        "qkv_linear": (197, 768, 2304, 4101),
        "projection_linear": (197, 768, 768, 4103),
        "fc2_linear": (197, 3072, 768, 4105),
    }
    results: dict[str, dict[str, object]] = {}
    for name, (rows, in_features, out_features, seed) in cases.items():
        baseline_operation = linear_case(
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            seed=seed,
            dtype=torch.float32,
            device=device,
        )
        candidate_operation = linear_case(
            rows=rows,
            in_features=in_features,
            out_features=out_features,
            seed=seed,
            dtype=torch.float16,
            device=device,
        )
        baseline, candidate = measure_pair(
            baseline_operation,
            candidate_operation,
            warmup=args.warmup,
            rounds=args.rounds,
            repeats=args.repeats,
        )
        variants = {
            "S3_fp32_epilogue": baseline,
            "S4_fp16_epilogue": candidate,
        }
        results[name] = variants

    for name, maker in (
        ("qkv_stbif_state", qkv_state_case),
        ("block_dyht_stbif_pack", dyht_case),
    ):
        baseline_operation = maker(dtype=torch.float32, device=device)
        candidate_operation = maker(dtype=torch.float16, device=device)
        baseline, candidate = measure_pair(
            baseline_operation,
            candidate_operation,
            warmup=args.warmup,
            rounds=args.rounds,
            repeats=args.repeats,
        )
        variants = {"S3_fp32": baseline, "S4_fp16": candidate}
        results[name] = variants

    for variants in results.values():
        baseline, candidate = variants.values()
        variants["S4_vs_S3"] = {
            "speedup": baseline["median_us"] / candidate["median_us"],
            "saved_us": baseline["median_us"] - candidate["median_us"],
        }
    artifact = {
        "schema_version": 1,
        "experiment": "snn_s4_isolated_component_ab",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "warmup": args.warmup,
        "rounds": args.rounds,
        "repeats_per_round": args.repeats,
        "measurement": "interleaved direct-launch CUDA Event batches",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    for name, variants in results.items():
        comparison = variants["S4_vs_S3"]
        print(
            f"{name}: speedup={comparison['speedup']:.4f}x "
            f"saved={comparison['saved_us']:.3f} us"
        )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
