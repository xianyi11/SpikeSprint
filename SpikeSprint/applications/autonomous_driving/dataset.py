from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import decord
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


@dataclass(frozen=True)
class NexarRecord:
    video_id: str
    path: Path
    label: int
    time_of_event: float | None
    time_of_alert: float | None


def _optional_float(value: str | None) -> float | None:
    return None if value in (None, "", "nan", "NaN") else float(value)


def discover_records(root: str | Path) -> list[NexarRecord]:
    root = Path(root)
    records: list[NexarRecord] = []
    for class_name, label in (("negative", 0), ("positive", 1)):
        metadata = root / "train" / class_name / "metadata.csv"
        if not metadata.is_file():
            raise FileNotFoundError(f"missing Nexar metadata: {metadata}")
        with metadata.open(newline="") as stream:
            for row in csv.DictReader(stream):
                path = metadata.parent / row["file_name"]
                if not path.is_file():
                    raise FileNotFoundError(f"metadata references missing video: {path}")
                records.append(
                    NexarRecord(
                        # Positive and negative folders reuse numeric filenames.
                        # Keep the class prefix so split IDs remain globally unique.
                        video_id=f"{class_name}/{path.stem}",
                        path=path,
                        label=label,
                        time_of_event=_optional_float(row.get("time_of_event")),
                        time_of_alert=_optional_float(row.get("time_of_alert")),
                    )
                )
    return records


def create_stratified_split(
    records: list[NexarRecord],
    output_dir: str | Path,
    *,
    train_fraction: float = 0.8,
    seed: int = 2027,
) -> tuple[list[str], list[str]]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must lie in (0,1)")
    grouped = {0: [], 1: []}
    for record in records:
        grouped[record.label].append(record.video_id)
    rng = random.Random(seed)
    train: list[str] = []
    validation: list[str] = []
    for label in (0, 1):
        values = sorted(grouped[label])
        rng.shuffle(values)
        boundary = int(round(len(values) * train_fraction))
        train.extend(values[:boundary])
        validation.extend(values[boundary:])
    train.sort()
    validation.sort()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.json").write_text(json.dumps(train, indent=2) + "\n")
    (output_dir / "val.json").write_text(json.dumps(validation, indent=2) + "\n")
    return train, validation


class NexarWindowDataset(Dataset):
    """Eight-FPS, 16-frame early-warning windows from immutable Nexar videos."""

    def __init__(
        self,
        root: str | Path,
        split_file: str | Path,
        *,
        target_fps: float = 8.0,
        history: int = 16,
        image_size: int | tuple[int, int] = 224,
        windows_per_video: int = 8,
    ) -> None:
        self.records = {r.video_id: r for r in discover_records(root)}
        selected = json.loads(Path(split_file).read_text())
        unknown = sorted(set(selected) - set(self.records))
        if unknown:
            raise ValueError(f"split contains unknown videos: {unknown[:5]}")
        self.selected = [self.records[video_id] for video_id in selected]
        self.target_fps = float(target_fps)
        self.history = int(history)
        self.windows_per_video = int(windows_per_video)
        resize_size = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.transform = v2.Compose(
            [
                v2.Resize(resize_size, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                # The deployed SViT checkpoint was trained and validated with
                # the symmetric [-1, 1] image contract.
                v2.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )
        if self.history < 1 or self.windows_per_video < 1:
            raise ValueError("history and windows_per_video must be positive")

    def __len__(self) -> int:
        return len(self.selected) * self.windows_per_video

    def balanced_indices(self, count: int) -> list[int]:
        """Return deterministic class-interleaved indices for bounded smoke runs."""

        count = min(max(0, int(count)), len(self))
        pools = {0: [], 1: []}
        for record_index, record in enumerate(self.selected):
            start = record_index * self.windows_per_video
            pools[record.label].extend(range(start, start + self.windows_per_video))
        result: list[int] = []
        offsets = {0: 0, 1: 0}
        while len(result) < count:
            progressed = False
            for label in (0, 1):
                if offsets[label] < len(pools[label]) and len(result) < count:
                    result.append(pools[label][offsets[label]])
                    offsets[label] += 1
                    progressed = True
            if not progressed:
                break
        return result

    def _window_end(self, record: NexarRecord, duration: float, slot: int) -> float:
        earliest = min(duration, (self.history - 1) / self.target_fps)
        latest = duration - 1.0 / self.target_fps
        if record.time_of_event is not None:
            latest = min(latest, record.time_of_event)
        if latest <= earliest:
            return max(0.0, latest)
        if (
            record.label == 1
            and record.time_of_alert is not None
            and record.time_of_event is not None
        ):
            safe_slots = max(1, self.windows_per_video // 2)
            hazard_slots = self.windows_per_video - safe_slots
            if slot < safe_slots or hazard_slots == 0:
                safe_end = min(latest, record.time_of_alert - 1.0 / self.target_fps)
                if safe_end <= earliest:
                    return earliest
                fraction = (slot + 0.5) / safe_slots
                return earliest + fraction * (safe_end - earliest)
            hazard_start = max(earliest, record.time_of_alert)
            if latest <= hazard_start:
                return latest
            hazard_slot = slot - safe_slots
            fraction = (hazard_slot + 0.5) / hazard_slots
            return hazard_start + fraction * (latest - hazard_start)
        fraction = (slot + 0.5) / self.windows_per_video
        return earliest + fraction * (latest - earliest)

    def __getitem__(self, index: int) -> dict:
        record = self.selected[index // self.windows_per_video]
        slot = index % self.windows_per_video
        reader = decord.VideoReader(str(record.path), ctx=decord.cpu(0), num_threads=1)
        source_fps = float(reader.get_avg_fps())
        duration = len(reader) / source_fps
        end_time = self._window_end(record, duration, slot)
        offsets = np.arange(self.history - 1, -1, -1) / self.target_fps
        timestamps = np.maximum(0.0, end_time - offsets)
        frame_indices = np.minimum(
            len(reader) - 1, np.rint(timestamps * source_fps).astype(np.int64)
        )
        frames = torch.from_numpy(reader.get_batch(frame_indices).asnumpy()).permute(0, 3, 1, 2)
        frames = self.transform(frames)
        hazard = int(
            record.label == 1
            and record.time_of_alert is not None
            and end_time >= record.time_of_alert
            and (record.time_of_event is None or end_time <= record.time_of_event)
        )
        return {
            "dataset_index": index,
            "sample_id": f"{record.video_id}@{slot}",
            "video_id": record.video_id,
            "frames": frames,
            "label": torch.tensor(hazard, dtype=torch.float32),
            "video_label": torch.tensor(record.label, dtype=torch.int64),
            "time_of_event": float("nan") if record.time_of_event is None else record.time_of_event,
            "time_of_alert": float("nan") if record.time_of_alert is None else record.time_of_alert,
            "video_timestamp_s": end_time,
            "fps": self.target_fps,
        }

    def current_observation(self, index: int) -> dict:
        """Decode only the current frame for latency-only benchmarking."""

        record = self.selected[index // self.windows_per_video]
        slot = index % self.windows_per_video
        reader = decord.VideoReader(str(record.path), ctx=decord.cpu(0), num_threads=1)
        source_fps = float(reader.get_avg_fps())
        duration = len(reader) / source_fps
        end_time = self._window_end(record, duration, slot)
        frame_index = min(len(reader) - 1, int(round(end_time * source_fps)))
        frame = torch.from_numpy(reader[frame_index].asnumpy()).permute(2, 0, 1)
        hazard = int(
            record.label == 1
            and record.time_of_alert is not None
            and end_time >= record.time_of_alert
            and (record.time_of_event is None or end_time <= record.time_of_event)
        )
        return {
            "dataset_index": index,
            "sample_id": f"{record.video_id}@{slot}",
            "frames": self.transform(frame)[None],
            "label": torch.tensor(hazard, dtype=torch.float32),
            "video_timestamp_s": end_time,
        }
