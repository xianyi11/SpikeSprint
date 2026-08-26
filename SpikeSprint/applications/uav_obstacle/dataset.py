from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2


def discover_trajectories(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and (path / "data.csv").is_file() and any(path.glob("*.png"))
    )


def create_trajectory_split(
    root: str | Path,
    output: str | Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 2027,
) -> dict[str, list[str]]:
    trajectories = [path.name for path in discover_trajectories(root)]
    if not trajectories:
        raise FileNotFoundError(f"no ViTFly trajectories under {root}")
    rng = random.Random(seed)
    rng.shuffle(trajectories)
    count = max(1, int(round(len(trajectories) * validation_fraction)))
    split = {"train": sorted(trajectories[count:]), "val": sorted(trajectories[:count])}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(split, indent=2) + "\n")
    return split


def _read_metadata(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",", dtype=np.float64, skip_header=1)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 16:
        raise ValueError(f"ViTFly metadata requires >=16 columns, got {data.shape}")
    return data


class ViTFlyFrameDataset(Dataset):
    """Offline expert-policy frames with the official metadata column mapping."""

    def __init__(
        self,
        root: str | Path,
        split_file: str | Path,
        split: str,
        *,
        image_size: int | tuple[int, int] = 224,
    ) -> None:
        root = Path(root)
        split_data = json.loads(Path(split_file).read_text())
        if split not in split_data:
            raise ValueError(f"unknown split {split!r}")
        self.samples: list[tuple[str, Path, np.ndarray]] = []
        for name in split_data[split]:
            trajectory = root / name
            images = sorted(trajectory.glob("*.png"))
            metadata = _read_metadata(trajectory / "data.csv")
            count = min(len(images), len(metadata))
            for index in range(1, count):
                self.samples.append((name, images[index], metadata[index]))
        resize_size = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.transform = v2.Compose(
            [
                v2.Resize(resize_size, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                # Match the SViT/QANN model contract rather than torchvision's
                # default ImageNet normalization.
                v2.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        trajectory, path, metadata = self.samples[index]
        depth = torch.from_numpy(np.asarray(Image.open(path).convert("L")).copy())
        rgb_depth = depth[None].repeat(3, 1, 1)
        desired_velocity = float(metadata[2])
        quaternion = torch.tensor(metadata[3:7], dtype=torch.float32)
        command = torch.tensor(metadata[13:16], dtype=torch.float32)
        normalized_command = command / max(abs(desired_velocity), 1e-6)
        return {
            "dataset_index": index,
            "sample_id": f"{trajectory}:{path.stem}",
            "depth_rgb": self.transform(rgb_depth),
            "desired_velocity": torch.tensor(desired_velocity, dtype=torch.float32),
            "quaternion": quaternion,
            "velocity": normalized_command,
        }
