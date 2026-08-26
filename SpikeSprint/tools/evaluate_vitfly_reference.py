#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VITFLY_ROOT = PROJECT_ROOT / "third_party/vitfly"
VITFLY_MODELS = VITFLY_ROOT / "models"
for root in (PROJECT_ROOT, VITFLY_MODELS):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from applications.uav_obstacle.dataset import discover_trajectories
from model import LSTMNetVIT, ViT
from spikesprint.runtime.latency import measure_cuda


class OfficialViTFlyDataset(Dataset):
    """The released ViTFly ViT's native 1x60x90 input and velocity target."""

    def __init__(self, root: Path, split_file: Path, split: str) -> None:
        split_data = json.loads(split_file.read_text())
        selected = set(split_data[split])
        self.samples: list[tuple[str, Path, np.ndarray]] = []
        for trajectory in discover_trajectories(root):
            if trajectory.name not in selected:
                continue
            images = sorted(trajectory.glob("*.png"))
            metadata = np.genfromtxt(
                trajectory / "data.csv", delimiter=",", dtype=np.float64, skip_header=1
            )
            if metadata.ndim == 1:
                metadata = metadata[None, :]
            for index in range(1, min(len(images), len(metadata))):
                self.samples.append((trajectory.name, images[index], metadata[index]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        trajectory, path, metadata = self.samples[index]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"failed to read {path}")
        image = cv2.resize(image, (90, 60), interpolation=cv2.INTER_LINEAR)
        desired = float(metadata[2])
        if abs(desired) < 1e-6:
            raise ValueError(f"zero desired velocity in {path}")
        return {
            "trajectory": trajectory,
            "image": torch.from_numpy(image.copy()).float().unsqueeze(0) / 255.0,
            "desired_velocity": torch.tensor([desired], dtype=torch.float32),
            "quaternion": torch.tensor(metadata[3:7], dtype=torch.float32),
            "target": torch.tensor(metadata[13:16] / desired, dtype=torch.float32),
        }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a released ViTFly ViT or ViT-LSTM reference"
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-type", choices=("vit", "vitlstm"), default="vit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-repeats", type=int, default=200)
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset = OfficialViTFlyDataset(args.data_root, args.split_file, "val")
    model = ViT() if args.model_type == "vit" else LSTMNetVIT()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("released ViTFly checkpoint did not load strictly")
    model.to(device).eval()
    if args.model_type == "vitlstm" and args.batch_size != 1:
        raise ValueError("ViT-LSTM reference requires --batch-size 1 to preserve trajectory state")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    squared_error = 0.0
    absolute_error = 0.0
    elements = 0
    samples = 0
    hidden = None
    previous_trajectory = None
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        desired = batch["desired_velocity"].to(device, non_blocking=True)
        quaternion = batch["quaternion"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        inputs = [image, desired, quaternion]
        if args.model_type == "vitlstm":
            trajectory = batch["trajectory"][0]
            if trajectory != previous_trajectory:
                hidden = None
                previous_trajectory = trajectory
            if hidden is not None:
                inputs.append(hidden)
            prediction, hidden = model(inputs)
            hidden = tuple(value.detach() for value in hidden)
        else:
            prediction, _ = model(inputs)
        if args.limit > 0:
            remaining = args.limit - samples
            prediction = prediction[:remaining]
            target = target[:remaining]
        error = prediction - target
        squared_error += float(error.square().sum())
        absolute_error += float(error.abs().sum())
        elements += error.numel()
        samples += len(error)
        if args.limit > 0 and samples >= args.limit:
            break

    example = dataset[0]
    latency_input = [
        example["image"].unsqueeze(0).to(device),
        example["desired_velocity"].unsqueeze(0).to(device),
        example["quaternion"].unsqueeze(0).to(device),
    ]
    if args.model_type == "vitlstm":
        _, latency_hidden = model(latency_input)
        latency_input.append(tuple(value.detach() for value in latency_hidden))
    _, latency = measure_cuda(
        lambda: model(latency_input)[0],
        warmup=args.latency_warmup,
        repeats=args.latency_repeats,
    )
    payload = {
        "reference": (
            "ViTFly released stateless ViT"
            if args.model_type == "vit"
            else "ViTFly released stateful ViT-LSTM"
        ),
        "model_type": args.model_type,
        "recurrent_state": (
            "carried within each trajectory and reset at trajectory boundary"
            if args.model_type == "vitlstm"
            else "none"
        ),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_loaded_strictly": True,
        "samples": samples,
        "target": "expert velocity command divided by desired velocity",
        "metrics": {
            "velocity_mae": absolute_error / max(1, elements),
            "velocity_rmse": (squared_error / max(1, elements)) ** 0.5,
        },
        "latency_batch1": latency.as_dict(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
