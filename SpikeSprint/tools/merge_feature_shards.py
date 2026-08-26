#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.resolution import image_size_from_config


def _trajectory_lengths(dataset: ViTFlyFrameDataset) -> torch.Tensor:
    lengths: list[int] = []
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge exact-P3 feature-cache shards")
    parser.add_argument("--task", choices=("nexar", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    if args.num_shards < 2:
        raise ValueError("merge requires at least two shards")
    config = yaml.safe_load(args.config.read_text())

    for split in ("train", "val"):
        paths = [
            args.input_dir
            / f"{args.task}_{split}_shard{rank:02d}-of-{args.num_shards:02d}.pt"
            for rank in range(args.num_shards)
        ]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing cache shards: {missing}")
        shards = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
        dataset_size = int(shards[0]["dataset_size"])
        indices = torch.cat([shard["indices"] for shard in shards])
        order = torch.argsort(indices)
        if not torch.equal(indices[order], torch.arange(dataset_size)):
            raise ValueError(f"{split} shards do not cover each dataset item exactly once")
        keys = ["features", "targets"]
        if args.task == "vitfly":
            keys += ["desired_velocity", "quaternion"]
        payload = {
            key: torch.cat([shard[key] for shard in shards], dim=0)[order]
            for key in keys
        }
        if args.task == "vitfly":
            dataset = ViTFlyFrameDataset(
                config["data_root"],
                config["split_file"],
                split,
                image_size=image_size_from_config(config),
            )
            payload["trajectory_lengths"] = _trajectory_lengths(dataset)
        output = args.input_dir / f"{args.task}_{split}_fp16.pt"
        torch.save(payload, output)
        print(f"merged {len(paths)} shards -> {output} ({dataset_size} samples)")


if __name__ == "__main__":
    main()
