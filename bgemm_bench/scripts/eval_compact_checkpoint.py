#!/usr/bin/env python3
"""Evaluate a compact PTQ checkpoint with the QANN/SNN PyTorch references."""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_snn_timesteps import (  # noqa: E402
    SNNQViT,
    build_dataset,
    csv_dump,
    environment_manifest,
    evaluate_qann,
    evaluate_snn,
    json_dump,
    load_quantized_checkpoint,
    make_loader,
    sha256_file,
    shard_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a compact signed-WN PTQ checkpoint"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="/data/ImageNet/val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--encoding", choices=("analog", "rate"), default="analog")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--qann-batch-size", type=int, default=64)
    parser.add_argument("--snn-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--equivalence-batches", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        default="",
        help="default: results/snn_eval/<checkpoint-stem>-reference-n<limit>",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.timesteps <= 0 or args.realization_steps <= 0:
        raise ValueError("timesteps and realization-steps must be positive")
    if args.timesteps < args.realization_steps:
        raise ValueError("timesteps must be >= realization-steps")
    if args.limit < 0:
        raise ValueError("limit cannot be negative")
    if args.qann_batch_size <= 0 or args.snn_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if args.equivalence_batches < 0:
        raise ValueError("equivalence-batches cannot be negative")
    if args.num_shards <= 0:
        raise ValueError("num-shards must be positive")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")

    checkpoint_path = Path(args.checkpoint).resolve()
    data_path = Path(args.data).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not data_path.is_dir():
        raise FileNotFoundError(data_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    compact = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    bits = compact.get("bits")
    granularity = compact.get("granularity")
    scope = compact.get("scope")
    weight_quantization = compact.get("weight_quantization", {})
    source_sha256 = compact.get("source_checkpoint_sha256")
    del compact
    checkpoint_sha256 = sha256_file(checkpoint_path)
    model = load_quantized_checkpoint(checkpoint_path).to(device).eval()

    dataset, global_selected_indices = build_dataset(
        data_path, args.limit, args.seed
    )
    global_samples = len(dataset)
    if args.num_shards > 1:
        dataset, selected_indices = shard_dataset(
            dataset,
            global_selected_indices,
            args.num_shards,
            args.shard_index,
        )
    else:
        selected_indices = global_selected_indices
    qann_loader = make_loader(
        dataset, args.qann_batch_size, args.workers, device
    )
    snn_loader = make_loader(
        dataset, args.snn_batch_size, args.workers, device
    )
    shard_suffix = (
        f"-shard-{args.shard_index}-of-{args.num_shards}"
        if args.num_shards > 1
        else ""
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (
            REPO_DIR
            / "results"
            / "snn_eval"
            / (
                f"{checkpoint_path.stem}-reference-n{global_samples}"
                f"{shard_suffix}"
            )
        ).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha256,
            "source_checkpoint_sha256": source_sha256,
            "format": "binary_neuron_quantized_qann_v2",
        },
        "weight_quantization": {
            "bits": bits,
            "granularity": granularity,
            "scope": scope,
            **weight_quantization,
        },
        "conversion": {
            "timesteps": args.timesteps,
            "realization_steps": args.realization_steps,
            "encoding": args.encoding,
            "activation_semantics": "A2 signed/unsigned ST-BIF with P/N deltas",
            "readout": "cumulative_delta_logits",
            "backend": "dense PyTorch QANN/SNN correctness reference",
        },
        "dataset": {
            "path": str(data_path),
            "global_samples": global_samples,
            "samples": len(dataset),
            "selection": "full" if args.limit <= 0 else "stratified",
            "seed": args.seed,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "global_selected_indices_sha256": hashlib.sha256(
                ",".join(str(index) for index in global_selected_indices).encode(
                    "ascii"
                )
            ).hexdigest(),
            "selected_indices_sha256": hashlib.sha256(
                ",".join(str(index) for index in selected_indices).encode("ascii")
            ).hexdigest(),
            "transform": "Resize(248,bicubic)->CenterCrop(224)->Normalize(0.5,0.5)",
        },
        "environment": environment_manifest(device),
    }
    json_dump(output_dir / "manifest.json", manifest)

    qann_result = evaluate_qann(
        model,
        qann_loader,
        device,
        f"QANN-W{bits}-{scope}-{granularity}",
    )
    snn = SNNQViT(
        model,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding=args.encoding,
    ).to(device).eval()
    accuracy_rows, equivalence = evaluate_snn(
        snn,
        model,
        snn_loader,
        device,
        args.equivalence_batches,
    )
    csv_dump(
        output_dir / "accuracy_per_timestep.csv",
        accuracy_rows,
        ("timestep", "samples", "correct1", "correct5", "top1", "top5"),
    )
    summary = {
        "manifest": manifest,
        "weight_quantization": manifest["weight_quantization"],
        "results": {
            "qann_quantized": qann_result,
            "snn_accuracy": accuracy_rows,
            "equivalence": equivalence,
        },
    }
    json_dump(output_dir / "summary.json", summary)
    print(f"ARTIFACT_DIR {output_dir}", flush=True)


if __name__ == "__main__":
    main()
