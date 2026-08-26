#!/usr/bin/env python3
"""Evaluate S0 and compiled-FP16 QANN on a sharded ImageNet cohort."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
ROOT_DIR = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR, ROOT_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_qann_p1 as qann_benchmark  # noqa: E402
import benchmark_snn_s0_s1 as s0_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
import evaluate_s6_p2_imagenet as common  # noqa: E402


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


@torch.inference_mode()
def evaluate_s0(
    checkpoint: Path,
    snn_checkpoint: Path | None,
    dataset: torch.utils.data.Dataset,
    workers: int,
    device: torch.device,
    progress_every: int,
    horizon: int,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    capture_image, _target = dataset[0]
    capture_input = capture_image.unsqueeze(0).contiguous().to(device)
    qann = evaluation.load_quantized_checkpoint(checkpoint).to(device).eval()
    runner_args = SimpleNamespace(
        model_timesteps=horizon, realization_steps=2
    )
    runner = s0_benchmark.make_runner(
        qann,
        capture_input,
        runner_args,
        horizon,
        "S0",
        snn_checkpoint=snn_checkpoint,
    )
    loader = common.make_loader(dataset, workers, device)
    correct1 = [0] * horizon
    correct5 = [0] * horizon
    samples = 0
    started = time.perf_counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        runner.replay(images, horizon=horizon)
        for timestep in range(horizon):
            top1, top5 = common.correct_counts(
                runner.logit_series[timestep],
                targets,
            )
            correct1[timestep] += top1
            correct5[timestep] += top5
        samples += targets.numel()
        if progress_every > 0 and samples % progress_every == 0:
            print(
                f"S0 {samples}/{len(dataset)} "
                f"T{horizon}={100.0 * correct1[-1] / samples:.3f}%",
                flush=True,
            )

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = {
        "variant": "S0",
        "execution": f"FixedHorizonCUDAGraph at T{horizon}",
        "horizon": horizon,
        "samples": samples,
        "accuracy": [
            common.accuracy_row(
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
    }
    del loader, runner, qann, capture_input
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def evaluate_compiled_fp16(
    checkpoint: Path,
    dataset: torch.utils.data.Dataset,
    workers: int,
    device: torch.device,
    progress_every: int,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    model = qann_benchmark.load_model(checkpoint, device)
    compiled_model = torch.compile(model, mode="max-autotune")
    capture_image, _target = dataset[0]
    capture_input = (
        capture_image.unsqueeze(0).contiguous().to(device).to(torch.float16)
    )
    for _ in range(5):
        compiled_model(capture_input)
    torch.cuda.synchronize(device)

    loader = common.make_loader(dataset, workers, device)
    correct1 = 0
    correct5 = 0
    samples = 0
    started = time.perf_counter()
    for images, targets in loader:
        images = images.to(device, non_blocking=True).to(torch.float16)
        targets = targets.to(device, non_blocking=True)
        logits = compiled_model(images)
        top1, top5 = common.correct_counts(logits, targets)
        correct1 += top1
        correct5 += top5
        samples += targets.numel()
        if progress_every > 0 and samples % progress_every == 0:
            print(
                f"FP16 {samples}/{len(dataset)} "
                f"Top1={100.0 * correct1 / samples:.3f}%",
                flush=True,
            )

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = {
        "variant": "compiled-FP16",
        "execution": "torch.compile(max-autotune), fixed batch 1",
        "samples": samples,
        "accuracy": common.accuracy_row(
            timestep=0,
            samples=samples,
            correct1=correct1,
            correct5=correct5,
        ),
        "elapsed_s": elapsed,
        "images_per_s": samples / elapsed,
        "replay_invariants": {
            "model_training": bool(model.training),
            "calls_observed_by_harness": samples,
        },
    }
    del loader, compiled_model, model, capture_input
    gc.collect()
    torch.cuda.empty_cache()
    return result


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
        raise RuntimeError("S0/compiled-FP16 evaluation requires CUDA")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)

    global_dataset, global_indices = evaluation.build_dataset(
        data,
        args.limit,
        args.seed,
    )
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
        "experiment": "s0_compiled_fp16_imagenet_accuracy",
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
            "global_samples": len(global_dataset),
            "selection": "full" if args.limit <= 0 else "stratified",
            "seed": args.seed,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "samples": len(dataset),
            "global_indices_sha256": common.sha256_indices(global_indices),
            "selected_indices_sha256": common.sha256_indices(selected_indices),
            "selected_indices": selected_indices,
            "transform": (
                "Resize(248,bicubic)->CenterCrop(224)->Normalize(0.5,0.5)"
            ),
        },
        "environment": common.environment(device),
        "s0": evaluate_s0(
            checkpoint,
            snn_checkpoint,
            dataset,
            args.workers,
            device,
            args.progress_every,
            args.horizon,
        ),
        "compiled_fp16": evaluate_compiled_fp16(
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


def aggregate_shards(input_dir: Path, output: Path) -> None:
    paths = sorted(input_dir.glob("shard-*.json"))
    if not paths:
        raise FileNotFoundError(f"no shard-*.json files in {input_dir}")
    shards = [json.loads(path.read_text()) for path in paths]
    expected_num_shards = int(
        common.require_same(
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

    checkpoint_sha256 = common.require_same(
        [row["checkpoint"]["sha256"] for row in shards],
        "checkpoint.sha256",
    )
    checkpoint_path = common.require_same(
        [row["checkpoint"]["path"] for row in shards],
        "checkpoint.path",
    )
    snn_checkpoint = common.require_same(
        [row.get("snn_checkpoint") for row in shards],
        "snn_checkpoint",
    )
    data_path = common.require_same(
        [row["dataset"]["path"] for row in shards],
        "dataset.path",
    )
    global_samples = int(
        common.require_same(
            [row["dataset"]["global_samples"] for row in shards],
            "dataset.global_samples",
        )
    )
    global_hash = common.require_same(
        [row["dataset"]["global_indices_sha256"] for row in shards],
        "dataset.global_indices_sha256",
    )
    all_indices = [
        int(index)
        for row in shards
        for index in row["dataset"]["selected_indices"]
    ]
    if sorted(all_indices) != list(range(global_samples)):
        raise RuntimeError("shards are not a disjoint complete dataset cover")
    if common.sha256_indices(sorted(all_indices)) != global_hash:
        raise RuntimeError("aggregate global index hash differs from manifest")

    s0_samples = sum(int(row["s0"]["samples"]) for row in shards)
    fp16_samples = sum(int(row["compiled_fp16"]["samples"]) for row in shards)
    horizon = int(
        common.require_same(
            [row["s0"].get("horizon", 8) for row in shards],
            "s0.horizon",
        )
    )
    if s0_samples != global_samples or fp16_samples != global_samples:
        raise RuntimeError("S0/compiled-FP16 sample count is incomplete")
    for shard in shards:
        samples = int(shard["dataset"]["samples"])
        s0_invariants = shard["s0"]["replay_invariants"]
        fp16_invariants = shard["compiled_fp16"]["replay_invariants"]
        if (
            not bool(s0_invariants["runtime_counters_unchanged"])
            or not bool(s0_invariants["state_tensor_identity_unchanged"])
            or not bool(s0_invariants["native_pending_cache_empty"])
            or not bool(s0_invariants["native_caches_sealed"])
            or int(s0_invariants["replays_observed_by_harness"]) != samples
        ):
            raise RuntimeError("S0 replay invariant failed")
        if (
            bool(fp16_invariants["model_training"])
            or int(fp16_invariants["calls_observed_by_harness"]) != samples
        ):
            raise RuntimeError("compiled-FP16 replay invariant failed")

    s0_accuracy = []
    for timestep in range(1, horizon + 1):
        rows = [shard["s0"]["accuracy"][timestep - 1] for shard in shards]
        s0_accuracy.append(
            common.accuracy_row(
                timestep=timestep,
                samples=s0_samples,
                correct1=sum(int(row["correct1"]) for row in rows),
                correct5=sum(int(row["correct5"]) for row in rows),
            )
        )
    fp16_rows = [row["compiled_fp16"]["accuracy"] for row in shards]
    fp16_accuracy = common.accuracy_row(
        timestep=0,
        samples=fp16_samples,
        correct1=sum(int(row["correct1"]) for row in fp16_rows),
        correct5=sum(int(row["correct5"]) for row in fp16_rows),
    )
    payload = {
        "schema_version": 1,
        "experiment": "s0_compiled_fp16_imagenet50k_accuracy",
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
            "s0_sample_count_complete": True,
            "compiled_fp16_sample_count_complete": True,
            "all_s0_replay_invariants_passed": True,
            "all_compiled_fp16_invariants_passed": True,
        },
        "s0": {
            "horizon": horizon,
            "execution": common.require_same(
                [row["s0"]["execution"] for row in shards],
                "s0.execution",
            ),
            "accuracy": s0_accuracy,
        },
        "compiled_fp16": {
            "execution": common.require_same(
                [row["compiled_fp16"]["execution"] for row in shards],
                "compiled_fp16.execution",
            ),
            "accuracy": fp16_accuracy,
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
        writer.writerow({"variant": "compiled-FP16", **fp16_accuracy})
        for row in s0_accuracy:
            writer.writerow({"variant": "S0", **row})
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
