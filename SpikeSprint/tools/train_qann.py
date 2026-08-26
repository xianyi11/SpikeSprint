#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from applications.autonomous_driving.dataset import (
    NexarWindowDataset,
    create_stratified_split,
    discover_records,
)
from applications.autonomous_driving.model import CollisionAnticipationModel
from applications.robot_collision.dataset import NearCollisionH5Dataset
from applications.robot_collision.model import NearCollisionModel
from applications.uav_obstacle.dataset import (
    ViTFlyFrameDataset,
    create_trajectory_split,
)
from applications.uav_obstacle.model import SpikeSprintViTFlyPolicy
from spikesprint.models.application_factory import build_application_model
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.training import TrainConfig, train_model
from spikesprint.resolution import image_size_from_config


def _loader(dataset, config: dict, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 1)),
        shuffle=shuffle,
        num_workers=int(config.get("num_workers", 4)),
        pin_memory=True,
        persistent_workers=int(config.get("num_workers", 4)) > 0,
    )


def _nexar(config: dict, backbone):
    root = Path(config["data_root"])
    split_root = Path(config["split_root"])
    if not (split_root / "train.json").is_file():
        create_stratified_split(discover_records(root), split_root, seed=int(config["seed"]))
    common = dict(
        target_fps=float(config["target_fps"]),
        history=int(config["history"]),
        windows_per_video=int(config["windows_per_video"]),
    )
    image_size = image_size_from_config(config)
    train_set = NexarWindowDataset(root, split_root / "train.json", image_size=image_size, **common)
    validation_set = NexarWindowDataset(root, split_root / "val.json", image_size=image_size, **common)
    model = build_application_model("nexar", backbone, config)

    def forward(module, batch, device):
        prediction = module(batch["frames"].to(device, non_blocking=True))
        return prediction, batch["label"].to(device, non_blocking=True)

    return model, train_set, validation_set, forward, F.binary_cross_entropy_with_logits


def _near_collision(config: dict, backbone):
    image_size = image_size_from_config(config)
    train_set = NearCollisionH5Dataset(config["train_h5"], image_size=image_size)
    validation_set = NearCollisionH5Dataset(config["validation_h5"], image_size=image_size)
    model = build_application_model("nearcollision", backbone, config)

    def forward(module, batch, device):
        prediction = module(batch["frames"].to(device, non_blocking=True))
        return prediction, batch["ttc"].to(device, non_blocking=True)

    return model, train_set, validation_set, forward, F.mse_loss


def _vitfly(config: dict, backbone):
    data_root = Path(config["data_root"])
    split_file = Path(config["split_file"])
    if not split_file.is_file():
        create_trajectory_split(data_root, split_file, seed=int(config["seed"]))
    image_size = image_size_from_config(config)
    train_set = ViTFlyFrameDataset(data_root, split_file, "train", image_size=image_size)
    validation_set = ViTFlyFrameDataset(data_root, split_file, "val", image_size=image_size)
    model = build_application_model("vitfly", backbone, config)

    def forward(module, batch, device):
        prediction, _ = module(
            batch["depth_rgb"].to(device, non_blocking=True),
            batch["desired_velocity"].to(device, non_blocking=True),
            batch["quaternion"].to(device, non_blocking=True),
        )
        return prediction, batch["velocity"].to(device, non_blocking=True)

    return model, train_set, validation_set, forward, F.mse_loss


BUILDERS = {
    "nexar": _nexar,
    "nearcollision": _near_collision,
    "vitfly": _vitfly,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a controlled AsyncT QANN application")
    parser.add_argument("--task", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("/home/kang_you/AsyncT/QANN-dyht-6level-78.66.pth"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--epochs", type=int, help="Override config epochs (for controlled smoke runs)."
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-validation-batches", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device)
    qann, load_report = load_asynct_qann_backbone(
        args.checkpoint,
        device=device,
        image_size=image_size_from_config(config),
        train=True,
    )
    if hasattr(qann, "set_grad_checkpointing"):
        qann.set_grad_checkpointing(bool(config.get("gradient_checkpointing", True)))
    backbone = QANNFeatureAdapter(qann)
    model, train_set, validation_set, batch_forward, loss_fn = BUILDERS[args.task](
        config, backbone
    )
    model.to(device)
    training = TrainConfig(
        epochs=int(args.epochs if args.epochs is not None else config["epochs"]),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.05)),
        accumulation_steps=int(config.get("accumulation_steps", 1)),
        amp_dtype=str(config.get("amp_dtype", "float16")),
        seed=int(config.get("seed", 2027)),
        max_train_batches=args.max_train_batches,
        max_validation_batches=args.max_validation_batches,
    )
    checkpoint = train_model(
        model,
        _loader(train_set, config, True),
        _loader(validation_set, config, False),
        config=training,
        batch_forward=batch_forward,
        loss_fn=loss_fn,
        output_dir=args.output_dir,
        checkpoint_metadata={
            "task": args.task,
            "source_checkpoint": str(args.checkpoint.resolve()),
            "source_checkpoint_type": "six_level_fake_qann",
            "asynct_load_report": load_report,
            "config": config,
            "run_limits": {
                "epochs": args.epochs,
                "max_train_batches": args.max_train_batches,
                "max_validation_batches": args.max_validation_batches,
            },
        },
    )
    print(checkpoint)


if __name__ == "__main__":
    main()
