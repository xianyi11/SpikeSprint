#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
for root in (PROJECT_ROOT, ASYNCT_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from spikesprint.models.application_factory import build_application_model
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.resolution import image_size_from_config, token_geometry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a rectangular-resolution fake-QANN checkpoint and retain a trained task head"
    )
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    image_size = image_size_from_config(config)
    backbone, load_report = load_asynct_qann_backbone(
        args.source_checkpoint,
        device=args.device,
        image_size=image_size,
        train=False,
    )
    application = build_application_model(
        args.task, QANNFeatureAdapter(backbone), config
    )
    initial = torch.load(
        args.initial_checkpoint, map_location="cpu", weights_only=False
    )
    task_state = {
        key[len("head."):]: value
        for key, value in initial["model"].items()
        if key.startswith("head.")
    }
    application.head.load_state_dict(task_state, strict=True)
    geometry = token_geometry(image_size)
    payload = {
        "stage": "application_fake_qann_qat",
        "model": application.state_dict(),
        "epoch": -1,
        "metrics": initial.get("metrics", {}),
        "metadata": {
            "task": args.task,
            "config": config,
            "resolution_geometry": geometry,
            "source_checkpoint": str(args.source_checkpoint.resolve()),
            "task_head_initial_checkpoint": str(args.initial_checkpoint.resolve()),
            "asynct_load_report": load_report,
            "training_regime": "resolution_seed_before_exact_P3_feature_training",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(json.dumps({"output": str(args.output.resolve()), **geometry}, indent=2))


if __name__ == "__main__":
    main()
