#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
for root in (PROJECT_ROOT, ASYNCT_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from applications.autonomous_driving.dataset import NexarWindowDataset
from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.metrics.hazard import classification_metrics
from spikesprint.models.application_factory import build_application_model
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.training import seed_everything
from spikesprint.resolution import image_size_from_config


def _datasets(task: str, config: dict):
    image_size = image_size_from_config(config)
    if task == "nexar":
        common = {
            "target_fps": float(config["target_fps"]),
            "history": int(config["history"]),
            "windows_per_video": int(config["windows_per_video"]),
        }
        root = Path(config["data_root"])
        split = Path(config["split_root"])
        return (
            NexarWindowDataset(root, split / "train.json", image_size=image_size, **common),
            NexarWindowDataset(root, split / "val.json", image_size=image_size, **common),
        )
    if task == "vitfly":
        return (
            ViTFlyFrameDataset(config["data_root"], config["split_file"], "train", image_size=image_size),
            ViTFlyFrameDataset(config["data_root"], config["split_file"], "val", image_size=image_size),
        )
    raise ValueError("cached full-data training currently supports nexar and vitfly")


def _loader(dataset, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


@torch.inference_mode()
def _extract_cache(
    task: str,
    backbone: torch.nn.Module,
    dataset,
    output: Path,
    device: torch.device,
    batch_size: int,
    workers: int,
) -> dict[str, torch.Tensor]:
    output.parent.mkdir(parents=True, exist_ok=True)
    features: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    desired: list[torch.Tensor] = []
    quaternions: list[torch.Tensor] = []
    started = time.perf_counter()
    loader = _loader(dataset, batch_size, workers)
    for step, batch in enumerate(loader, 1):
        if task == "nexar":
            images = batch["frames"].to(device, non_blocking=True)
            batch_count, history = images.shape[:2]
            images = images.flatten(0, 1)
        else:
            images = batch["depth_rgb"].to(device, non_blocking=True)
            batch_count, history = images.shape[0], 1
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            value = backbone(images)
        value = value.reshape(batch_count, history, 768)
        if task == "vitfly":
            value = value[:, 0]
            desired.append(batch["desired_velocity"].to(torch.float32))
            quaternions.append(batch["quaternion"].to(torch.float32))
            targets.append(batch["velocity"].to(torch.float32))
        else:
            targets.append(batch["label"].to(torch.float32))
        features.append(value.to(device="cpu", dtype=torch.float16))
        if step % 100 == 0 or step == len(loader):
            elapsed = time.perf_counter() - started
            print(
                f"cache {output.stem}: {step}/{len(loader)} batches, "
                f"{step * batch_size / max(elapsed, 1e-6):.1f} samples/s",
                flush=True,
            )
    payload = {
        "features": torch.cat(features),
        "targets": torch.cat(targets),
    }
    if task == "vitfly":
        payload["desired_velocity"] = torch.cat(desired)
        payload["quaternion"] = torch.cat(quaternions)
        payload["trajectory_lengths"] = _trajectory_lengths(dataset)
    torch.save(payload, output)
    return payload


def _load_or_extract(
    task: str,
    backbone: torch.nn.Module,
    dataset,
    path: Path,
    device: torch.device,
    batch_size: int,
    workers: int,
    rebuild: bool,
) -> dict[str, torch.Tensor]:
    if path.is_file() and not rebuild:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if len(payload["features"]) != len(dataset):
            raise ValueError(f"stale cache length in {path}")
        if task == "vitfly" and "trajectory_lengths" not in payload:
            payload["trajectory_lengths"] = _trajectory_lengths(dataset)
            torch.save(payload, path)
        return payload
    return _extract_cache(task, backbone, dataset, path, device, batch_size, workers)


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
    if sum(lengths) != len(dataset):
        raise RuntimeError("ViTFly trajectory lengths do not cover the dataset")
    return torch.tensor(lengths, dtype=torch.int64)


def _forward_head(task: str, head, cache: dict[str, torch.Tensor], indices: torch.Tensor):
    features = cache["features"][indices]
    if task == "nexar":
        return head(features).squeeze(-1)
    output, _ = head(
        features,
        cache["desired_velocity"][indices],
        cache["quaternion"][indices],
    )
    return output[:, -1]


def _metrics(task: str, target: torch.Tensor, prediction: torch.Tensor) -> dict[str, float]:
    target_np = target.float().cpu().numpy()
    prediction_np = prediction.float().cpu().numpy()
    if task == "nexar":
        values = classification_metrics(target_np, prediction_np, threshold=0.0)
        return {"ap": float(values["ap"]), "auc": float(values["auc"])}
    error = prediction_np - target_np
    return {
        "velocity_mae": float(np.abs(error).mean()),
        "velocity_rmse": float(np.sqrt(np.square(error).mean())),
    }


def _trajectory_ranges(lengths: torch.Tensor) -> list[tuple[int, int]]:
    ranges = []
    start = 0
    for length in lengths.cpu().tolist():
        ranges.append((start, start + int(length)))
        start += int(length)
    return ranges


def _vitfly_trajectory_forward(head, cache: dict[str, torch.Tensor], start: int, end: int):
    output, _ = head(
        cache["features"][None, start:end],
        cache["desired_velocity"][None, start:end],
        cache["quaternion"][None, start:end],
    )
    return output[0]


@torch.inference_mode()
def _validate_vitfly_trajectories(head, cache: dict[str, torch.Tensor]):
    predictions = []
    for start, end in _trajectory_ranges(cache["trajectory_lengths"]):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions.append(_vitfly_trajectory_forward(head, cache, start, end).float())
    prediction = torch.cat(predictions)
    target = cache["targets"]
    return float(F.mse_loss(prediction, target)), _metrics("vitfly", target, prediction)


@torch.inference_mode()
def _validate(task: str, head, cache: dict[str, torch.Tensor], batch_size: int):
    predictions = []
    for start in range(0, len(cache["targets"]), batch_size):
        indices = torch.arange(
            start,
            min(start + batch_size, len(cache["targets"])),
            device=cache["targets"].device,
        )
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions.append(_forward_head(task, head, cache, indices).float())
    prediction = torch.cat(predictions)
    target = cache["targets"]
    loss = (
        F.binary_cross_entropy_with_logits(prediction, target)
        if task == "nexar"
        else F.mse_loss(prediction, target)
    )
    return float(loss), _metrics(task, target, prediction)


def _to_device(cache: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in cache.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-data task-head training over cached frozen QANN features"
    )
    parser.add_argument("--task", choices=("nexar", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="Optional application checkpoint used to initialize the task head.",
    )
    parser.add_argument(
        "--teacher-cache-dir",
        type=Path,
        help="Optional full-precision/fake-QANN cache for prediction distillation.",
    )
    parser.add_argument("--distillation-weight", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    if min(args.cache_batch_size, args.train_batch_size, args.epochs) <= 0:
        raise ValueError("batch sizes and epochs must be positive")

    config = yaml.safe_load(args.config.read_text())
    seed = int(config.get("seed", 2027))
    seed_everything(seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    qann, load_report = load_asynct_qann_backbone(
        args.checkpoint,
        device=device,
        image_size=image_size_from_config(config),
        train=False,
    )
    application = build_application_model(args.task, QANNFeatureAdapter(qann), config)
    if args.initial_checkpoint is not None:
        initial = torch.load(
            args.initial_checkpoint, map_location="cpu", weights_only=False
        )
        task_state = {
            key[len("head."):]: value
            for key, value in initial["model"].items()
            if key.startswith("head.")
        }
        result = application.head.load_state_dict(task_state, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("strict task-head initialization failed")
    application.to(device).eval()
    train_set, validation_set = _datasets(args.task, config)
    train_cache_path = args.cache_dir / f"{args.task}_train_fp16.pt"
    validation_cache_path = args.cache_dir / f"{args.task}_val_fp16.pt"
    train_cache = _load_or_extract(
        args.task,
        application.backbone,
        train_set,
        train_cache_path,
        device,
        args.cache_batch_size,
        args.workers,
        args.rebuild_cache,
    )
    validation_cache = _load_or_extract(
        args.task,
        application.backbone,
        validation_set,
        validation_cache_path,
        device,
        args.cache_batch_size,
        args.workers,
        args.rebuild_cache,
    )
    teacher_train_cache = None
    teacher_head = None
    if args.teacher_cache_dir is not None:
        if args.initial_checkpoint is None:
            raise ValueError("distillation requires --initial-checkpoint as teacher")
        teacher_train_cache = torch.load(
            args.teacher_cache_dir / f"{args.task}_train_fp16.pt",
            map_location="cpu",
            weights_only=True,
        )
        if len(teacher_train_cache["features"]) != len(train_set):
            raise ValueError("teacher cache does not match the training split")
        teacher_head = copy.deepcopy(application.head).to(device).eval()
        for parameter in teacher_head.parameters():
            parameter.requires_grad_(False)

    application.backbone.to("cpu")
    head = application.head.to(device).train()
    train_cache = _to_device(train_cache, device)
    validation_cache = _to_device(validation_cache, device)
    if teacher_train_cache is not None:
        teacher_train_cache = _to_device(teacher_train_cache, device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if args.task == "nexar" else "min", factor=0.5, patience=5
    )
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    best_score = -float("inf") if args.task == "nexar" else float("inf")
    best_state = copy.deepcopy(head.state_dict())
    stale_epochs = 0
    started = time.perf_counter()

    for epoch in range(args.epochs):
        head.train()
        order = torch.randperm(len(train_cache["targets"]), generator=generator)
        total_loss = 0.0
        total_count = 0
        if args.task == "vitfly":
            ranges = _trajectory_ranges(train_cache["trajectory_lengths"])
            trajectory_order = torch.randperm(len(ranges), generator=generator).tolist()
            for trajectory_index in trajectory_order:
                start, end = ranges[trajectory_index]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = _vitfly_trajectory_forward(
                        head, train_cache, start, end
                    )
                    target = train_cache["targets"][start:end]
                    task_loss = F.mse_loss(prediction, target)
                    if teacher_train_cache is None:
                        loss = task_loss
                    else:
                        with torch.no_grad():
                            teacher_prediction = _vitfly_trajectory_forward(
                                teacher_head, teacher_train_cache, start, end
                            )
                        distillation_loss = F.mse_loss(
                            prediction, teacher_prediction
                        )
                        loss = (
                            (1.0 - args.distillation_weight) * task_loss
                            + args.distillation_weight * distillation_loss
                        )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach()) * (end - start)
                total_count += end - start
        else:
            for start in range(0, len(order), args.train_batch_size):
                indices = order[start : start + args.train_batch_size].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = _forward_head(args.task, head, train_cache, indices)
                    target = train_cache["targets"][indices]
                    task_loss = F.binary_cross_entropy_with_logits(prediction, target)
                    if teacher_train_cache is None:
                        loss = task_loss
                    else:
                        with torch.no_grad():
                            teacher_prediction = _forward_head(
                                args.task, teacher_head, teacher_train_cache, indices
                            )
                        distillation_loss = F.mse_loss(
                            prediction, teacher_prediction
                        )
                        loss = (
                            (1.0 - args.distillation_weight) * task_loss
                            + args.distillation_weight * distillation_loss
                        )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach()) * len(indices)
                total_count += len(indices)

        head.eval()
        validation_loss, metrics = (
            _validate_vitfly_trajectories(head, validation_cache)
            if args.task == "vitfly"
            else _validate(args.task, head, validation_cache, args.train_batch_size)
        )
        score = metrics["ap"] if args.task == "nexar" else metrics["velocity_rmse"]
        scheduler.step(score)
        improved = score > best_score if args.task == "nexar" else score < best_score
        if improved:
            best_score = score
            best_state = copy.deepcopy(head.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total_count,
            "validation_loss": validation_loss,
            **metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "best": improved,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if stale_epochs >= args.patience:
            break

    head.load_state_dict(best_state)
    head.eval()
    best_validation_loss, best_metrics = (
        _validate_vitfly_trajectories(head, validation_cache)
        if args.task == "vitfly"
        else _validate(args.task, head, validation_cache, args.train_batch_size)
    )
    application.head.load_state_dict(head.to("cpu").state_dict())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": args.task,
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_type": "six_level_fake_qann",
        "initial_checkpoint": (
            str(args.initial_checkpoint.resolve())
            if args.initial_checkpoint is not None
            else None
        ),
        "distillation": {
            "enabled": teacher_train_cache is not None,
            "teacher_cache_dir": (
                str(args.teacher_cache_dir.resolve())
                if args.teacher_cache_dir is not None
                else None
            ),
            "weight": args.distillation_weight,
        },
        "asynct_load_report": load_report,
        "config": config,
        "training_regime": (
            "frozen_backbone_full_trajectory_bptt_cached_features"
            if args.task == "vitfly"
            else "frozen_backbone_full_dataset_cached_features"
        ),
        "train_samples": len(train_set),
        "validation_samples": len(validation_set),
        "epochs_completed": len(history),
        "best_validation_loss": best_validation_loss,
        "best_validation_metrics": best_metrics,
        "elapsed_seconds": time.perf_counter() - started,
        "cache": {
            "train": str(train_cache_path.resolve()),
            "validation": str(validation_cache_path.resolve()),
            "feature_dtype": "float16",
        },
    }
    payload = {
        "stage": "application_fake_qann_qat",
        "model": application.state_dict(),
        "epoch": max(row["epoch"] for row in history if row["best"]),
        "metrics": {"validation_loss": best_validation_loss, **best_metrics},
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
