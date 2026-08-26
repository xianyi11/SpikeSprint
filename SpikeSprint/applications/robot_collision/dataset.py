from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


class NearCollisionH5Dataset(Dataset):
    """Process-safe modern reader for the official six-frame HDF5 schema."""

    def __init__(
        self, path: str | Path, image_size: int | tuple[int, int] = 224
    ) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with h5py.File(self.path, "r") as handle:
            required = {"rgb", "labels", "Mean"}
            missing = required - set(handle.keys())
            if missing:
                raise ValueError(f"{self.path} lacks HDF5 keys {sorted(missing)}")
            self.length = len(handle["rgb"])
            self.mean_ttc = float(np.asarray(handle["Mean"]).reshape(-1)[0])
            self.variance_ttc = (
                float(np.asarray(handle["Variance"]).reshape(-1)[0])
                if "Variance" in handle
                else float("nan")
            )
        self._handle: h5py.File | None = None
        resize_size = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.transform = v2.Compose(
            [
                v2.Resize(resize_size, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handle"] = None
        return state

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r")
        return self._handle

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        handle = self._file()
        frames = torch.from_numpy(np.asarray(handle["rgb"][index]))
        if frames.ndim != 4:
            raise ValueError(f"rgb sample must be rank four, got {tuple(frames.shape)}")
        if frames.shape[-1] == 3:
            frames = frames.permute(0, 3, 1, 2)
        elif frames.shape[1] != 3:
            raise ValueError(f"cannot identify RGB channel in {tuple(frames.shape)}")
        frames = self.transform(frames)
        ttc = float(np.asarray(handle["labels"][index]).reshape(-1)[0])
        return {
            "sample_id": f"{self.path.stem}:{index}",
            "frames": frames,
            "ttc": torch.tensor(ttc, dtype=torch.float32),
        }
