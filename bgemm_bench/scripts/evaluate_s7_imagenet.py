#!/usr/bin/env python3
"""Evaluate the S7 endpoint path on disjoint ImageNet shards."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import eval_snn_timesteps as evaluation  # noqa: E402
import evaluate_s6_p2_imagenet as base  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=base.DEFAULT_CHECKPOINT
    )
    parser.add_argument(
        "--snn-checkpoint",
        type=Path,
        help="Optional AsyncT checkpoint supplying audited bias allocation.",
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--variant",
        choices=(
            "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S7.5.2", "S7.5.3", "S10"
        ),
        default="S7",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--aggregate-dir",
        type=Path,
        help="Aggregate shard-*.json files instead of running inference.",
    )
    return parser.parse_args()


def _require_same(values: list[Any], field: str) -> Any:
    first = values[0]
    if any(value != first for value in values[1:]):
        raise RuntimeError(f"shards disagree on {field}")
    return first


def _s10_provenance() -> dict[str, Any]:
    from torch_extension.native_bgemm import load_native_extension

    extension = load_native_extension()
    extension_path = Path(extension.__file__).resolve()
    sources = (
        REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
        REPO_DIR / "torch_extension/stbif_vec4.cuh",
        REPO_DIR / "torch_extension/imma_aa_kernel.cu",
        REPO_DIR / "torch_extension/imma_aa.py",
        REPO_DIR / "torch_extension/w5a1_bgemm.cpp",
        REPO_DIR / "torch_extension/native_qkv_stbif.py",
        REPO_DIR / "deploy_runtime.py",
        REPO_DIR / "scripts/benchmark_snn_s5.py",
        REPO_DIR / "scripts/evaluate_s7_imagenet.py",
    )
    return {
        "sources": {
            str(path.relative_to(REPO_DIR)): evaluation.sha256_file(path)
            for path in sources
        },
        "extension_binary": str(extension_path),
        "extension_sha256": evaluation.sha256_file(extension_path),
    }


def run_shard(args: argparse.Namespace) -> None:
    if args.limit < 0:
        raise ValueError("--limit cannot be negative")
    if args.horizon <= 0 or args.horizon > 8:
        raise ValueError("--horizon must be in [1,8]")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0,num-shards)")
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
        raise RuntimeError(f"{args.variant} ImageNet evaluation requires CUDA")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)

    global_dataset, global_indices = evaluation.build_dataset(
        data, args.limit, args.seed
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

    result = base.evaluate_s6(
        checkpoint,
        snn_checkpoint,
        dataset,
        args.workers,
        device,
        args.progress_every,
        args.horizon,
        variant=args.variant,
    )
    payload = {
        "schema_version": 1,
        "experiment": (
            f"{args.variant.lower().replace('.', '_')}_imagenet_accuracy_shard"
        ),
        "variant": args.variant,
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
            "global_indices_sha256": base.sha256_indices(global_indices),
            "selected_indices_sha256": base.sha256_indices(selected_indices),
            "selected_indices": selected_indices,
            "transform": (
                "Resize(248,bicubic)->CenterCrop(224)->Normalize(0.5,0.5)"
            ),
        },
        "environment": base.environment(device),
        "s10_provenance": (
            _s10_provenance() if args.variant == "S10" else None
        ),
        "s7": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}", flush=True)


def aggregate_shards(input_dir: Path, output: Path) -> None:
    paths = sorted(input_dir.glob("shard-*.json"))
    if not paths:
        raise FileNotFoundError(f"no shard-*.json files in {input_dir}")
    shards = [json.loads(path.read_text()) for path in paths]
    expected_shards = int(
        _require_same(
            [row["dataset"]["num_shards"] for row in shards],
            "dataset.num_shards",
        )
    )
    if len(shards) != expected_shards:
        raise RuntimeError(
            f"expected {expected_shards} shards, found {len(shards)}"
        )
    shard_indices = sorted(
        int(row["dataset"]["shard_index"]) for row in shards
    )
    if shard_indices != list(range(expected_shards)):
        raise RuntimeError(f"invalid shard indices: {shard_indices}")

    checkpoint = _require_same(
        [row["checkpoint"] for row in shards], "checkpoint"
    )
    variant = _require_same(
        [row.get("variant", "S7") for row in shards], "variant"
    )
    snn_checkpoint = _require_same(
        [row.get("snn_checkpoint") for row in shards], "snn_checkpoint"
    )
    s10_provenance = _require_same(
        [row.get("s10_provenance") for row in shards], "s10_provenance"
    )
    data_path = _require_same(
        [row["dataset"]["path"] for row in shards], "dataset.path"
    )
    global_samples = int(
        _require_same(
            [row["dataset"]["global_samples"] for row in shards],
            "dataset.global_samples",
        )
    )
    global_hash = _require_same(
        [row["dataset"]["global_indices_sha256"] for row in shards],
        "dataset.global_indices_sha256",
    )
    horizon = int(
        _require_same([row["s7"]["horizon"] for row in shards], "s7.horizon")
    )
    selected = [
        int(index)
        for shard in shards
        for index in shard["dataset"]["selected_indices"]
    ]
    if (
        len(selected) != global_samples
        or sorted(selected) != list(range(global_samples))
        or base.sha256_indices(sorted(selected)) != global_hash
    ):
        raise RuntimeError("shards are not a complete disjoint dataset cover")

    samples = sum(int(row["s7"]["samples"]) for row in shards)
    if samples != global_samples:
        raise RuntimeError("S7 aggregate sample count is incomplete")
    for shard in shards:
        local_samples = int(shard["dataset"]["samples"])
        invariants = shard["s7"]["replay_invariants"]
        valid = (
            bool(invariants["runtime_counters_unchanged"])
            and bool(invariants["state_tensor_identity_unchanged"])
            and bool(invariants["native_pending_cache_empty"])
            and bool(invariants["native_caches_sealed"])
            and int(invariants["requests_observed_by_harness"]) == local_samples
            and int(invariants["steps_observed_by_harness"])
            == horizon * local_samples
        )
        if not valid:
            raise RuntimeError(
                "S7 replay invariant failed for shard "
                f"{shard['dataset']['shard_index']}"
            )

    accuracy = []
    for timestep in range(1, horizon + 1):
        rows = [shard["s7"]["accuracy"][timestep - 1] for shard in shards]
        accuracy.append(
            base.accuracy_row(
                timestep=timestep,
                samples=samples,
                correct1=sum(int(row["correct1"]) for row in rows),
                correct5=sum(int(row["correct5"]) for row in rows),
            )
        )

    payload = {
        "schema_version": 1,
        "experiment": (
            f"{variant.lower().replace('.', '_')}_imagenet50k_accuracy"
        ),
        "variant": variant,
        "checkpoint": checkpoint,
        "snn_checkpoint": snn_checkpoint,
        "s10_provenance": s10_provenance,
        "dataset": {
            "path": data_path,
            "samples": global_samples,
            "selection": "full",
            "num_shards": expected_shards,
            "global_indices_sha256": global_hash,
            "complete_disjoint_cover": True,
        },
        "validation": {
            "shard_indices": shard_indices,
            "complete_disjoint_index_cover": True,
            "sample_count_complete": True,
            "all_replay_invariants_passed": True,
        },
        "s7": {
            "horizon": horizon,
            "execution": _require_same(
                [row["s7"]["execution"] for row in shards], "s7.execution"
            ),
            "configuration": _require_same(
                [row["s7"]["configuration"] for row in shards],
                "s7.configuration",
            ),
            "accuracy": accuracy,
            "sum_shard_elapsed_s": sum(
                float(row["s7"]["elapsed_s"]) for row in shards
            ),
            "max_shard_elapsed_s": max(
                float(row["s7"]["elapsed_s"]) for row in shards
            ),
        },
        "source_shards": [str(path.resolve()) for path in paths],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=accuracy[0].keys())
        writer.writeheader()
        writer.writerows(accuracy)
    print(f"WROTE {output}")
    print(f"WROTE {csv_path}")


def main() -> None:
    args = parse_args()
    if args.aggregate_dir is not None:
        aggregate_shards(args.aggregate_dir.resolve(), args.output.resolve())
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
