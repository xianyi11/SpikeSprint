#!/usr/bin/env python3
"""Evaluate final S6 and P2 CUDA-Graph paths on a sharded ImageNet cohort."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
ROOT_DIR = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR, ROOT_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_qann_p1 as qann_benchmark  # noqa: E402
import benchmark_snn_s5 as snn_harness  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import (  # noqa: E402
    DeviceTailEarlyExitCUDAGraph,
    QANNCUDAGraph,
)


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--snn-checkpoint",
        type=Path,
        help="Optional AsyncT SNN checkpoint supplying audited bias allocation.",
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 evaluates the complete dataset; positive values are stratified.",
    )
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--aggregate-dir",
        type=Path,
        help="Aggregate shard-*.json files instead of running inference.",
    )
    return parser.parse_args()


def sha256_indices(indices: list[int]) -> str:
    encoded = ",".join(str(index) for index in indices).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def correct_counts(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[int, int]:
    top5 = logits.float().topk(5, dim=1).indices
    matches = top5.eq(targets.reshape(-1, 1))
    return (
        int(matches[:, :1].any(dim=1).sum().item()),
        int(matches.any(dim=1).sum().item()),
    )


def accuracy_row(
    *,
    timestep: int,
    samples: int,
    correct1: int,
    correct5: int,
) -> dict[str, int | float]:
    return {
        "timestep": timestep,
        "samples": samples,
        "correct1": correct1,
        "correct5": correct5,
        "top1": 100.0 * correct1 / samples,
        "top5": 100.0 * correct5 / samples,
    }


def make_loader(
    dataset: torch.utils.data.Dataset,
    workers: int,
    device: torch.device,
) -> torch.utils.data.DataLoader:
    return evaluation.make_loader(dataset, 1, workers, device)


@torch.inference_mode()
def evaluate_s6(
    checkpoint: Path,
    snn_checkpoint: Path | None,
    dataset: torch.utils.data.Dataset,
    workers: int,
    device: torch.device,
    progress_every: int,
    horizon: int,
    variant: str = "S6",
) -> dict[str, Any]:
    if variant not in {
        "S6",
        "S7",
        "S7.1",
        "S7.2",
        "S7.3",
        "S7.4",
        "S7.5",
        "S7.5.2",
        "S7.5.3",
        "S10",
    }:
        raise ValueError(f"unsupported accelerated SNN variant {variant!r}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    capture_image, _target = dataset[0]
    capture_input = (
        capture_image.unsqueeze(0).contiguous().to(device).to(torch.float16)
    )
    with snn_harness.variant_environment(
        variant, candidate_mode=8, candidate_elide_auxiliary=True
    ):
        runtime, model = snn_harness.make_variant(
            checkpoint,
            device,
            variant,
            candidate_mode=8,
            candidate_elide_auxiliary=True,
            snn_checkpoint=snn_checkpoint,
        )
        runner = DeviceTailEarlyExitCUDAGraph.capture(
            model,
            capture_input,
            horizon,
            warmup_requests=5,
        )
        variant_environment_snapshot = (
            snn_harness.snapshot_variant_environment()
        )
    loader = make_loader(dataset, workers, device)
    correct1 = [0] * horizon
    correct5 = [0] * horizon
    samples = 0
    started = time.perf_counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True).to(torch.float16)
        targets = targets.to(device, non_blocking=True)
        _logits, _prediction, exit_timestep, _margins = runner.replay_until(
            images=images,
            thresholds=float("inf"),
            max_timestep=horizon,
        )
        if exit_timestep != horizon:
            raise RuntimeError(
                f"{variant} forced T{horizon} request exited at T{exit_timestep}"
            )
        for timestep in range(horizon):
            top1, top5 = correct_counts(
                runner.logit_series[timestep],
                targets,
            )
            correct1[timestep] += top1
            correct5[timestep] += top5
        samples += targets.numel()
        if progress_every > 0 and samples % progress_every == 0:
            print(
                f"{variant} {samples}/{len(dataset)} "
                f"T{horizon}={100.0 * correct1[-1] / samples:.3f}%",
                flush=True,
            )

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = {
        "variant": variant,
        "execution": (
            f"DeviceTailEarlyExitCUDAGraph forced to T{horizon}"
        ),
        "horizon": horizon,
        "samples": samples,
        "accuracy": [
            accuracy_row(
                timestep=timestep + 1,
                samples=samples,
                correct1=correct1[timestep],
                correct5=correct5[timestep],
            )
            for timestep in range(horizon)
        ],
        "elapsed_s": elapsed,
        "images_per_s": samples / elapsed,
        "graph_contract": runner.contract.to_dict(),
        "replay_invariants": runner.validate_replay_invariants(),
        "configuration": variant_environment_snapshot,
    }
    del loader, runner, model, runtime, capture_input
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.inference_mode()
def evaluate_p2(
    checkpoint: Path,
    dataset: torch.utils.data.Dataset,
    workers: int,
    device: torch.device,
    progress_every: int,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    stage = qann_benchmark.STAGES["p2"]
    model = qann_benchmark.build_w4a4(checkpoint, device, stage)
    capture_image, _target = dataset[0]
    capture_input = (
        capture_image.unsqueeze(0).contiguous().to(device).to(torch.float16)
    )
    runner = QANNCUDAGraph.capture(
        model,
        capture_input,
        warmup_requests=20,
    )
    loader = make_loader(dataset, workers, device)
    correct1 = 0
    correct5 = 0
    samples = 0
    started = time.perf_counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True).to(torch.float16)
        targets = targets.to(device, non_blocking=True)
        logits, _prediction = runner.replay(images)
        top1, top5 = correct_counts(logits, targets)
        correct1 += top1
        correct5 += top5
        samples += targets.numel()
        if progress_every > 0 and samples % progress_every == 0:
            print(
                f"P2 {samples}/{len(dataset)} "
                f"Top1={100.0 * correct1 / samples:.3f}%",
                flush=True,
            )

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = {
        "variant": "P2",
        "execution": "fixed-batch-1 QANNCUDAGraph",
        "samples": samples,
        "accuracy": accuracy_row(
            timestep=0,
            samples=samples,
            correct1=correct1,
            correct5=correct5,
        ),
        "elapsed_s": elapsed,
        "images_per_s": samples / elapsed,
        "graph_contract": runner.contract.to_dict(),
        "replay_invariants": runner.validate_replay_invariants(),
        "configuration": {
            "BGEMM_QANN_W4A4_FUSE_OUTER": os.environ.get(
                "BGEMM_QANN_W4A4_FUSE_OUTER"
            ),
            "BGEMM_QANN_W4A4_PIPELINE_PACK": os.environ.get(
                "BGEMM_QANN_W4A4_PIPELINE_PACK"
            ),
            "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN": os.environ.get(
                "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"
            ),
            "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK": os.environ.get(
                "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"
            ),
            "BGEMM_QANN_W4A4_P2_M32N64": os.environ.get(
                "BGEMM_QANN_W4A4_P2_M32N64"
            ),
        },
    }
    del loader, runner, model, capture_input
    gc.collect()
    torch.cuda.empty_cache()
    return result


def environment(device: torch.device) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu": properties.name,
        "compute_capability": [
            properties.major,
            properties.minor,
        ],
    }


def run_shard(args: argparse.Namespace) -> None:
    if args.output is None:
        raise ValueError("--output is required for shard evaluation")
    if args.limit < 0:
        raise ValueError("--limit cannot be negative")
    if args.horizon <= 0 or args.horizon > 8:
        raise ValueError("--horizon must be in [1,8]")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, num-shards)")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative")
    checkpoint = args.checkpoint.resolve()
    snn_checkpoint = (
        None if args.snn_checkpoint is None else args.snn_checkpoint.resolve()
    )
    data = args.data.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if snn_checkpoint is not None and not snn_checkpoint.is_file():
        raise FileNotFoundError(snn_checkpoint)
    if not data.is_dir():
        raise FileNotFoundError(data)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S6/P2 final-path evaluation requires CUDA")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)

    global_dataset, global_indices = evaluation.build_dataset(
        data,
        args.limit,
        args.seed,
    )
    global_samples = len(global_dataset)
    dataset, selected_indices = evaluation.shard_dataset(
        global_dataset,
        global_indices,
        args.num_shards,
        args.shard_index,
    )
    if not dataset:
        raise RuntimeError("selected shard is empty")

    payload = {
        "schema_version": 1,
        "experiment": "s6_p2_final_path_imagenet_accuracy",
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": evaluation.sha256_file(checkpoint),
        },
        "snn_checkpoint": (
            None
            if snn_checkpoint is None
            else {
                "path": str(snn_checkpoint),
                "sha256": evaluation.sha256_file(snn_checkpoint),
            }
        ),
        "dataset": {
            "path": str(data),
            "global_samples": global_samples,
            "selection": "full" if args.limit <= 0 else "stratified",
            "seed": args.seed,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "samples": len(dataset),
            "global_indices_sha256": sha256_indices(global_indices),
            "selected_indices_sha256": sha256_indices(selected_indices),
            "selected_indices": selected_indices,
            "transform": (
                "Resize(248,bicubic)->CenterCrop(224)->Normalize(0.5,0.5)"
            ),
        },
        "environment": environment(device),
        "s6": evaluate_s6(
            checkpoint,
            snn_checkpoint,
            dataset,
            args.workers,
            device,
            args.progress_every,
            args.horizon,
        ),
        "p2": evaluate_p2(
            checkpoint,
            dataset,
            args.workers,
            device,
            args.progress_every,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}", flush=True)


def require_same(values: list[Any], field: str) -> Any:
    first = values[0]
    if any(value != first for value in values[1:]):
        raise RuntimeError(f"shards disagree on {field}")
    return first


def aggregate_shards(input_dir: Path, output: Path) -> None:
    paths = sorted(input_dir.glob("shard-*.json"))
    if not paths:
        raise FileNotFoundError(f"no shard-*.json files in {input_dir}")
    shards = [json.loads(path.read_text()) for path in paths]
    expected_num_shards = int(
        require_same(
            [row["dataset"]["num_shards"] for row in shards],
            "dataset.num_shards",
        )
    )
    if len(shards) != expected_num_shards:
        raise RuntimeError(
            f"expected {expected_num_shards} shards, found {len(shards)}"
        )
    shard_indices = sorted(
        int(row["dataset"]["shard_index"]) for row in shards
    )
    if shard_indices != list(range(expected_num_shards)):
        raise RuntimeError(f"invalid shard indices: {shard_indices}")

    checkpoint_sha256 = require_same(
        [row["checkpoint"]["sha256"] for row in shards],
        "checkpoint.sha256",
    )
    checkpoint_path = require_same(
        [row["checkpoint"]["path"] for row in shards],
        "checkpoint.path",
    )
    snn_checkpoint = require_same(
        [row.get("snn_checkpoint") for row in shards],
        "snn_checkpoint",
    )
    data_path = require_same(
        [row["dataset"]["path"] for row in shards],
        "dataset.path",
    )
    global_samples = int(
        require_same(
            [row["dataset"]["global_samples"] for row in shards],
            "dataset.global_samples",
        )
    )
    global_hash = require_same(
        [row["dataset"]["global_indices_sha256"] for row in shards],
        "dataset.global_indices_sha256",
    )

    all_indices = [
        int(index)
        for row in shards
        for index in row["dataset"]["selected_indices"]
    ]
    if len(all_indices) != global_samples:
        raise RuntimeError(
            f"shards cover {len(all_indices)} images, expected {global_samples}"
        )
    if sorted(all_indices) != list(range(global_samples)):
        raise RuntimeError("full-dataset shards are not a disjoint complete cover")
    if sha256_indices(sorted(all_indices)) != global_hash:
        raise RuntimeError("aggregate global index hash differs from shard manifest")

    s6_samples = sum(int(row["s6"]["samples"]) for row in shards)
    p2_samples = sum(int(row["p2"]["samples"]) for row in shards)
    horizon = int(
        require_same(
            [row["s6"].get("horizon", 8) for row in shards],
            "s6.horizon",
        )
    )
    if s6_samples != global_samples or p2_samples != global_samples:
        raise RuntimeError("S6/P2 aggregate sample count is incomplete")

    for shard in shards:
        samples = int(shard["dataset"]["samples"])
        s6_invariants = shard["s6"]["replay_invariants"]
        p2_invariants = shard["p2"]["replay_invariants"]
        s6_valid = (
            bool(s6_invariants["runtime_counters_unchanged"])
            and bool(s6_invariants["state_tensor_identity_unchanged"])
            and bool(s6_invariants["native_pending_cache_empty"])
            and bool(s6_invariants["native_caches_sealed"])
            and int(s6_invariants["requests_observed_by_harness"]) == samples
            and int(s6_invariants["steps_observed_by_harness"])
            == horizon * samples
        )
        p2_valid = (
            bool(p2_invariants["model_tensor_identity_unchanged"])
            and int(p2_invariants["replays_observed_by_harness"]) == samples
            and not bool(p2_invariants["model_training"])
        )
        if not s6_valid or not p2_valid:
            shard_index = int(shard["dataset"]["shard_index"])
            raise RuntimeError(
                f"replay invariant failed for shard {shard_index}: "
                f"S6={s6_valid}, P2={p2_valid}"
            )

    s6_accuracy = []
    for timestep in range(1, horizon + 1):
        rows = [
            shard["s6"]["accuracy"][timestep - 1] for shard in shards
        ]
        s6_accuracy.append(
            accuracy_row(
                timestep=timestep,
                samples=s6_samples,
                correct1=sum(int(row["correct1"]) for row in rows),
                correct5=sum(int(row["correct5"]) for row in rows),
            )
        )
    p2_accuracy_rows = [row["p2"]["accuracy"] for row in shards]
    p2_accuracy = accuracy_row(
        timestep=0,
        samples=p2_samples,
        correct1=sum(int(row["correct1"]) for row in p2_accuracy_rows),
        correct5=sum(int(row["correct5"]) for row in p2_accuracy_rows),
    )

    payload = {
        "schema_version": 1,
        "experiment": "s6_p2_final_path_imagenet50k_accuracy",
        "checkpoint": {
            "path": checkpoint_path,
            "sha256": checkpoint_sha256,
        },
        "snn_checkpoint": snn_checkpoint,
        "dataset": {
            "path": data_path,
            "samples": global_samples,
            "selection": "full",
            "num_shards": expected_num_shards,
            "global_indices_sha256": global_hash,
            "complete_disjoint_cover": True,
        },
        "validation": {
            "shard_indices": shard_indices,
            "shard_count_matches_manifest": True,
            "complete_disjoint_index_cover": True,
            "global_index_hash_matches": True,
            "s6_sample_count_complete": True,
            "p2_sample_count_complete": True,
            "all_s6_replay_invariants_passed": True,
            "all_p2_replay_invariants_passed": True,
        },
        "s6": {
            "horizon": horizon,
            "execution": require_same(
                [row["s6"]["execution"] for row in shards],
                "s6.execution",
            ),
            "accuracy": s6_accuracy,
            "sum_shard_elapsed_s": sum(
                float(row["s6"]["elapsed_s"]) for row in shards
            ),
            "max_shard_elapsed_s": max(
                float(row["s6"]["elapsed_s"]) for row in shards
            ),
        },
        "p2": {
            "execution": require_same(
                [row["p2"]["execution"] for row in shards],
                "p2.execution",
            ),
            "accuracy": p2_accuracy,
            "sum_shard_elapsed_s": sum(
                float(row["p2"]["elapsed_s"]) for row in shards
            ),
            "max_shard_elapsed_s": max(
                float(row["p2"]["elapsed_s"]) for row in shards
            ),
        },
        "source_shards": [str(path.resolve()) for path in paths],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")

    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "variant",
                "timestep",
                "samples",
                "correct1",
                "correct5",
                "top1",
                "top5",
            ),
        )
        writer.writeheader()
        writer.writerow({"variant": "P2", **p2_accuracy})
        for row in s6_accuracy:
            writer.writerow({"variant": "S6", **row})
    print(f"WROTE {output}")
    print(f"WROTE {csv_path}")


def main() -> None:
    args = parse_args()
    if args.aggregate_dir is not None:
        if args.output is None:
            raise ValueError("--output is required with --aggregate-dir")
        aggregate_shards(args.aggregate_dir.resolve(), args.output.resolve())
        return
    run_shard(args)


if __name__ == "__main__":
    main()
