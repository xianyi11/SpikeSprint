#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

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
from spikesprint.metrics.hazard import classification_metrics
from spikesprint.models.application_factory import build_application_model, load_application_state
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.training import seed_everything


def _dataset(config: dict, split: str) -> NexarWindowDataset:
    return NexarWindowDataset(
        config["data_root"],
        Path(config["split_root"]) / f"{split}.json",
        target_fps=float(config["target_fps"]),
        history=int(config["history"]),
        windows_per_video=int(config["windows_per_video"]),
    )


def _loader(dataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
    )


def _forward(application, batch: dict, device: torch.device):
    frames = batch["frames"].to(device, non_blocking=True)
    target = batch["label"].to(device, non_blocking=True)
    return application(frames), target


@torch.inference_mode()
def _validate(application, loader, device: torch.device) -> dict[str, float]:
    application.eval()
    predictions = []
    targets = []
    total_loss = 0.0
    total_count = 0
    for batch in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            prediction, target = _forward(application, batch, device)
            loss = F.binary_cross_entropy_with_logits(prediction, target)
        predictions.append(prediction.float().cpu())
        targets.append(target.float().cpu())
        total_loss += float(loss) * len(target)
        total_count += len(target)
    prediction = torch.cat(predictions).numpy()
    target = torch.cat(targets).numpy()
    metrics = classification_metrics(target, prediction, threshold=0.0)
    return {
        "validation_loss": total_loss / total_count,
        "ap": float(metrics["ap"]),
        "auc": float(metrics["auc"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-data Nexar fine-tuning of the final QANN transformer blocks"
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
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.last_blocks <= 12:
        raise ValueError("last-blocks must lie in [1,12]")

    config = yaml.safe_load(args.config.read_text())
    seed = int(config.get("seed", 2027))
    seed_everything(seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True

    qann, load_report = load_asynct_qann_backbone(
        args.source_checkpoint, device=device, train=False
    )
    application = build_application_model("nexar", QANNFeatureAdapter(qann), config)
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
        parameter for parameter in backbone.parameters() if parameter.requires_grad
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
        optimizer, mode="max", factor=0.5, patience=1
    )
    scaler = torch.amp.GradScaler("cuda")
    train_set = _dataset(config, "train")
    validation_set = _dataset(config, "val")
    train_loader = _loader(train_set, args.batch_size, args.workers, True)
    validation_loader = _loader(
        validation_set, args.validation_batch_size, args.workers, False
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    initial_metrics = _validate(application, validation_loader, device)
    best_ap = initial_metrics["ap"]
    best_state = copy.deepcopy(application.state_dict())
    best_epoch = -1
    stale = 0
    started = time.perf_counter()
    print(json.dumps({"epoch": -1, **initial_metrics, "best": True}), flush=True)

    for epoch in range(args.epochs):
        # Keep every fake-quantizer and stochastic-depth module in its exact
        # deployment mode. eval() does not disable gradients on the selected
        # final blocks, but avoids a train/eval numerical contract shift.
        application.backbone.eval()
        application.head.train()
        total_loss = 0.0
        total_count = 0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction, target = _forward(application, batch, device)
                loss = F.binary_cross_entropy_with_logits(prediction, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(backbone_parameters + head_parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * len(target)
            total_count += len(target)
            if step % 200 == 0:
                print(
                    f"epoch={epoch} train_batches={step}/{len(train_loader)} "
                    f"loss={total_loss / total_count:.6f}",
                    flush=True,
                )
        metrics = _validate(application, validation_loader, device)
        scheduler.step(metrics["ap"])
        improved = metrics["ap"] > best_ap
        if improved:
            best_ap = metrics["ap"]
            best_state = copy.deepcopy(application.state_dict())
            best_epoch = epoch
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
    metadata = {
        "task": "nexar",
        "source_checkpoint": str(args.source_checkpoint.resolve()),
        "initial_checkpoint": str(args.initial_checkpoint.resolve()),
        "source_checkpoint_type": "six_level_fake_qann",
        "asynct_load_report": load_report,
        "config": config,
        "training_regime": "full_dataset_last_blocks_qat",
        "train_samples": len(train_set),
        "validation_samples": len(validation_set),
        "last_blocks": args.last_blocks,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "initial_validation_metrics": initial_metrics,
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
