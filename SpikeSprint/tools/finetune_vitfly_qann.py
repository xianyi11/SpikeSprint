#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
for root in (PROJECT_ROOT, ASYNCT_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.models.application_factory import build_application_model, load_application_state
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.training import seed_everything


def _trajectory_ranges(dataset: ViTFlyFrameDataset) -> list[tuple[str, int, int]]:
    result = []
    previous = None
    start = 0
    for index, (trajectory, _, _) in enumerate(dataset.samples):
        if previous is not None and trajectory != previous:
            result.append((previous, start, index))
            start = index
        previous = trajectory
    if previous is not None:
        result.append((previous, start, len(dataset)))
    if sum(end - begin for _, begin, end in result) != len(dataset):
        raise RuntimeError("trajectory ranges do not cover ViTFly dataset")
    return result


class TrajectoryChunkSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset: ViTFlyFrameDataset,
        chunk_size: int,
        *,
        shuffle: bool,
        seed: int,
    ) -> None:
        self.ranges = _trajectory_ranges(dataset)
        self.chunk_size = chunk_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        ranges = list(self.ranges)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(ranges)
        for _, start, end in ranges:
            for offset in range(start, end, self.chunk_size):
                yield list(range(offset, min(offset + self.chunk_size, end)))

    def __len__(self) -> int:
        return sum(
            (end - start + self.chunk_size - 1) // self.chunk_size
            for _, start, end in self.ranges
        )


def _loader(dataset, sampler, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def _trajectory_name(batch: dict) -> str:
    values = batch["sample_id"]
    names = {value.split(":", 1)[0] for value in values}
    if len(names) != 1:
        raise RuntimeError("a training chunk crossed a trajectory boundary")
    return names.pop()


def _forward(application, batch: dict, device: torch.device, hidden):
    images = batch["depth_rgb"].to(device, non_blocking=True)
    desired = batch["desired_velocity"].to(device, non_blocking=True)[None]
    quaternion = batch["quaternion"].to(device, non_blocking=True)[None]
    target = batch["velocity"].to(device, non_blocking=True)
    features = application.backbone(images)[None]
    output, hidden = application.head(features, desired, quaternion, hidden)
    return output[0], target, hidden


@torch.inference_mode()
def _validate(application, loader, device: torch.device) -> dict[str, float]:
    application.eval()
    previous = None
    hidden = None
    predictions = []
    targets = []
    for batch in loader:
        trajectory = _trajectory_name(batch)
        if trajectory != previous:
            hidden = None
            previous = trajectory
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            prediction, target, hidden = _forward(application, batch, device, hidden)
        predictions.append(prediction.float().cpu())
        targets.append(target.float().cpu())
    prediction = torch.cat(predictions)
    target = torch.cat(targets)
    error = prediction - target
    return {
        "validation_loss": float(torch.square(error).mean()),
        "velocity_mae": float(error.abs().mean()),
        "velocity_rmse": float(torch.sqrt(torch.square(error).mean())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trajectory-aware ViTFly QANN fine-tuning of the final transformer blocks"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--last-blocks", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--backbone-learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.last_blocks <= 12:
        raise ValueError("last-blocks must lie in [1,12]")

    config = yaml.safe_load(args.config.read_text())
    seed = int(config.get("seed", 2027))
    seed_everything(seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    qann, load_report = load_asynct_qann_backbone(
        args.source_checkpoint, device=device, train=False
    )
    application = build_application_model("vitfly", QANNFeatureAdapter(qann), config)
    initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
    load_application_state(application, initial)
    application.to(device)

    for parameter in application.parameters():
        parameter.requires_grad_(False)
    backbone = application.backbone.backbone
    for block in backbone.blocks[-args.last_blocks :]:
        for parameter in block.parameters():
            parameter.requires_grad_(True)
    for parameter in backbone.fc_norm.parameters():
        parameter.requires_grad_(True)
    for parameter in application.head.parameters():
        parameter.requires_grad_(True)

    backbone_parameters = [
        parameter
        for parameter in backbone.parameters()
        if parameter.requires_grad
    ]
    head_parameters = list(application.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": args.backbone_learning_rate},
            {"params": head_parameters, "lr": args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda")

    train_set = ViTFlyFrameDataset(config["data_root"], config["split_file"], "train")
    validation_set = ViTFlyFrameDataset(
        config["data_root"], config["split_file"], "val"
    )
    train_sampler = TrajectoryChunkSampler(
        train_set, args.chunk_size, shuffle=True, seed=seed
    )
    validation_sampler = TrajectoryChunkSampler(
        validation_set, args.chunk_size, shuffle=False, seed=seed
    )
    train_loader = _loader(train_set, train_sampler, args.workers)
    validation_loader = _loader(validation_set, validation_sampler, args.workers)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_rmse = float("inf")
    best_state = copy.deepcopy(application.state_dict())
    stale = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        # Preserve the deployed fake-quantization and stochastic-depth path
        # while retaining gradients for the selected parameters.
        application.backbone.eval()
        application.head.train()
        previous = None
        hidden = None
        total_loss = 0.0
        total_count = 0
        for step, batch in enumerate(train_loader, 1):
            trajectory = _trajectory_name(batch)
            if trajectory != previous:
                hidden = None
                previous = trajectory
            elif hidden is not None:
                hidden = tuple(value.detach() for value in hidden)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction, target, hidden = _forward(
                    application, batch, device, hidden
                )
                loss = F.mse_loss(prediction, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(backbone_parameters + head_parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(target)
            total_count += len(target)
            if step % 500 == 0:
                print(
                    f"epoch={epoch} train_chunks={step}/{len(train_loader)} "
                    f"loss={total_loss / total_count:.6f}",
                    flush=True,
                )
        metrics = _validate(application, validation_loader, device)
        scheduler.step(metrics["velocity_rmse"])
        improved = metrics["velocity_rmse"] < best_rmse
        if improved:
            best_rmse = metrics["velocity_rmse"]
            best_state = copy.deepcopy(application.state_dict())
            stale = 0
        else:
            stale += 1
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total_count,
            **metrics,
            "backbone_learning_rate": optimizer.param_groups[0]["lr"],
            "head_learning_rate": optimizer.param_groups[1]["lr"],
            "best": improved,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if stale >= args.patience:
            break

    application.load_state_dict(best_state, strict=True)
    final_metrics = _validate(application, validation_loader, device)
    best_epoch = max(row["epoch"] for row in history if row["best"])
    metadata = {
        "task": "vitfly",
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "initial_checkpoint": str(args.initial_checkpoint.resolve()),
        "source_checkpoint_type": "six_level_fake_qann",
        "asynct_load_report": load_report,
        "config": config,
        "training_regime": "full_trajectory_truncated_bptt_last_blocks_qat",
        "train_samples": len(train_set),
        "validation_samples": len(validation_set),
        "train_trajectories": len(train_sampler.ranges),
        "validation_trajectories": len(validation_sampler.ranges),
        "last_blocks": args.last_blocks,
        "chunk_size": args.chunk_size,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_metrics": final_metrics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    payload = {
        "stage": "application_fake_qann_qat",
        "model": {key: value.cpu() for key, value in application.state_dict().items()},
        "epoch": best_epoch,
        "metrics": final_metrics,
        "metadata": metadata,
    }
    torch.save(payload, args.output_dir / "checkpoint-best.pth")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output_dir / "training-summary.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n"
    )
    print(json.dumps(metadata, indent=2, default=str))


if __name__ == "__main__":
    main()
