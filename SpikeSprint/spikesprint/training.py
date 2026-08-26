from __future__ import annotations

import contextlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    learning_rate: float
    weight_decay: float = 0.05
    accumulation_steps: int = 1
    amp_dtype: str = "float16"
    seed: int = 2027
    max_train_batches: int = 0
    max_validation_batches: int = 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device, dtype: str):
    if device.type != "cuda":
        return contextlib.nullcontext()
    value = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    return torch.autocast(device_type="cuda", dtype=value)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: TrainConfig,
    batch_forward: Callable[[nn.Module, dict, torch.device], tuple[torch.Tensor, torch.Tensor]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    output_dir: str | Path,
    checkpoint_metadata: dict,
) -> Path:
    """Small explicit QAT loop; checkpoints retain provenance and task head."""

    device = next(model.parameters()).device
    seed_everything(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config.amp_dtype == "float16")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_loss = float("inf")
    best_path = output_dir / "checkpoint-best.pth"

    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_total = 0.0
        train_count = 0
        for step, batch in enumerate(train_loader):
            if config.max_train_batches > 0 and step >= config.max_train_batches:
                break
            with _autocast(device, config.amp_dtype):
                prediction, target = batch_forward(model, batch, device)
                loss = loss_fn(prediction, target) / config.accumulation_steps
            scaler.scale(loss).backward()
            reached_configured_end = (
                config.max_train_batches > 0
                and step + 1 == config.max_train_batches
            )
            if (
                (step + 1) % config.accumulation_steps == 0
                or step + 1 == len(train_loader)
                or reached_configured_end
            ):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_total += float(loss.detach()) * config.accumulation_steps
            train_count += 1

        model.eval()
        validation_total = 0.0
        validation_count = 0
        with torch.inference_mode():
            for step, batch in enumerate(validation_loader):
                if (
                    config.max_validation_batches > 0
                    and step >= config.max_validation_batches
                ):
                    break
                with _autocast(device, config.amp_dtype):
                    prediction, target = batch_forward(model, batch, device)
                    validation_total += float(loss_fn(prediction, target))
                    validation_count += 1
        row = {
            "epoch": epoch,
            "train_loss": train_total / max(1, train_count),
            "validation_loss": validation_total / max(1, validation_count),
            "train_batches": train_count,
            "validation_batches": validation_count,
        }
        history.append(row)
        payload = {
            "stage": "application_fake_qann_qat",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": row,
            "metadata": checkpoint_metadata,
        }
        torch.save(payload, output_dir / "checkpoint-last.pth")
        if row["validation_loss"] < best_loss:
            best_loss = row["validation_loss"]
            torch.save(payload, best_path)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return best_path
