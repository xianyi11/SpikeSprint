#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from applications.autonomous_driving.dataset import NexarWindowDataset
from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.models.binary_adapter import (
    _imports,
    convert_qann_to_p3_,
    load_binary_qann_from_application,
)
from spikesprint.resolution import image_size_from_config


def _dataset(task: str, config: dict, split: str):
    image_size = image_size_from_config(config)
    if task == "nexar":
        return NexarWindowDataset(
            config["data_root"],
            Path(config["split_root"]) / f"{split}.json",
            target_fps=float(config["target_fps"]),
            history=int(config["history"]),
            windows_per_video=int(config["windows_per_video"]),
            image_size=image_size,
        )
    return ViTFlyFrameDataset(
        config["data_root"], config["split_file"], split, image_size=image_size
    )


def _trajectory_lengths(dataset: ViTFlyFrameDataset) -> torch.Tensor:
    lengths = []
    previous = None
    count = 0
    for trajectory, _, _ in dataset.samples:
        if previous is not None and trajectory != previous:
            lengths.append(count)
            count = 0
        previous = trajectory
        count += 1
    if count:
        lengths.append(count)
    return torch.tensor(lengths, dtype=torch.int64)


@torch.inference_mode()
def _extract(task: str, dataset, runner, device, workers: int):
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    features = []
    targets = []
    desired = []
    quaternions = []
    started = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        images = batch["frames"][0] if task == "nexar" else batch["depth_rgb"]
        sample_features = []
        for image in images:
            runner.stage_input_(
                image[None].contiguous().to(device, dtype=torch.float16, non_blocking=True)
            )
            feature, _ = runner.replay()
            sample_features.append(feature[0].clone().cpu())
        features.append(
            torch.stack(sample_features) if task == "nexar" else sample_features[0]
        )
        if task == "nexar":
            targets.append(batch["label"].to(torch.float32))
        else:
            targets.append(batch["velocity"].to(torch.float32))
            desired.append(batch["desired_velocity"].to(torch.float32))
            quaternions.append(batch["quaternion"].to(torch.float32))
        if step % 250 == 0 or step == len(loader):
            print(
                f"P3 cache {step}/{len(loader)} samples "
                f"({step / max(time.perf_counter() - started, 1e-6):.1f} samples/s)",
                flush=True,
            )
    payload = {
        "features": torch.stack(features).to(torch.float16),
        "targets": torch.cat(targets),
    }
    if task == "vitfly":
        payload["desired_velocity"] = torch.cat(desired)
        payload["quaternion"] = torch.cat(quaternions)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache exact deployed P3 W4A4 features")
    parser.add_argument("--task", choices=("nexar", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qann-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.num_shards < 1 or not 0 <= args.shard_rank < args.num_shards:
        raise ValueError("shard rank must be in [0, num_shards)")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    qann, _, weight_report = load_binary_qann_from_application(
        args.qann_checkpoint, device=device
    )
    p3_report = convert_qann_to_p3_(qann)
    _, QANNCUDAGraph, _, _ = _imports()
    first_dataset = _dataset(args.task, config, "train")
    first = first_dataset[0]
    image = first["frames"][0] if args.task == "nexar" else first["depth_rgb"]
    runner = QANNCUDAGraph.capture(
        qann,
        image[None].contiguous().to(device, dtype=torch.float16),
        warmup_requests=20,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": args.task,
        "qann_checkpoint": str(args.qann_checkpoint.resolve()),
        "feature_source": "exact_deployed_P3_W4A4_CUDA_graph",
        "p3": p3_report,
        "weight_quantization": {
            key: value for key, value in weight_report.items() if key != "modules"
        },
    }
    splits = (
        ("train", first_dataset),
        ("val", _dataset(args.task, config, "val")),
    )
    for split, dataset in splits:
        if args.split not in (split, "both"):
            continue
        indices = list(range(args.shard_rank, len(dataset), args.num_shards))
        payload = _extract(
            args.task, Subset(dataset, indices), runner, device, args.workers
        )
        payload["indices"] = torch.tensor(indices, dtype=torch.int64)
        payload["dataset_size"] = len(dataset)
        if args.num_shards == 1:
            if args.task == "vitfly":
                payload["trajectory_lengths"] = _trajectory_lengths(dataset)
            output = args.output_dir / f"{args.task}_{split}_fp16.pt"
        else:
            output = args.output_dir / (
                f"{args.task}_{split}_shard{args.shard_rank:02d}-of-"
                f"{args.num_shards:02d}.pt"
            )
        torch.save(payload, output)
    if args.shard_rank == 0:
        (args.output_dir / f"{args.task}_metadata.json").write_text(
            json.dumps(metadata, indent=2, default=str) + "\n"
        )


if __name__ == "__main__":
    main()
