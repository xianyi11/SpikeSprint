#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from applications.robot_collision.dataset import NearCollisionH5Dataset
from applications.robot_collision.model import OriginalSixFrameVGG
from spikesprint.metrics.hazard import ttc_metrics
from spikesprint.runtime.latency import measure_cuda


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the released six-frame NearCollision VGG reference"
    )
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--latency-repeats", type=int, default=200)
    parser.add_argument("--image-height", type=int, default=224)
    parser.add_argument("--image-width", type=int, default=224)
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset = NearCollisionH5Dataset(
        args.h5, image_size=(args.image_height, args.image_width)
    )
    model = OriginalSixFrameVGG(pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("released NearCollision checkpoint did not load strictly")
    model.to(device).eval()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    targets: list[float] = []
    predictions: list[float] = []
    seen = 0
    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        prediction = model(frames) + dataset.mean_ttc
        remaining = len(prediction)
        if args.limit > 0:
            remaining = min(remaining, args.limit - seen)
        targets.extend(batch["ttc"][:remaining].tolist())
        predictions.extend(prediction[:remaining].cpu().tolist())
        seen += remaining
        if args.limit > 0 and seen >= args.limit:
            break

    latency_input = dataset[0]["frames"].unsqueeze(0).to(device)
    _, latency = measure_cuda(
        lambda: model(latency_input),
        warmup=args.latency_warmup,
        repeats=args.latency_repeats,
    )
    payload = {
        "reference": "NearCollision released six-frame VGG",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_loaded_strictly": True,
        "h5": str(args.h5.resolve()),
        "samples": len(targets),
        "target_unit": "seconds",
        "prediction_reconstruction": "released_output_plus_h5_mean",
        "h5_mean": dataset.mean_ttc,
        "h5_variance_field": dataset.variance_ttc,
        "metrics": ttc_metrics(np.asarray(targets), np.asarray(predictions)),
        "latency_batch1": latency.as_dict(),
        "input_resolution": [args.image_height, args.image_width],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
