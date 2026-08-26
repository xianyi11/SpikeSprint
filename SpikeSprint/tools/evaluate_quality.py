#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
for root in (PROJECT_ROOT, ASYNCT_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import spike_quan_layer as spike_quan_layer_module
from spike_quan_wrapper_ICML import SNNWrapper_MS

from applications.autonomous_driving.dataset import NexarWindowDataset
from applications.robot_collision.dataset import NearCollisionH5Dataset
from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.metrics.hazard import calibrate_threshold, classification_metrics, ttc_metrics
from spikesprint.models.application_factory import build_application_model, load_application_state
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.resolution import image_size_from_config


def _dataset(task: str, config: dict):
    image_size = image_size_from_config(config)
    if task == "nexar":
        return NexarWindowDataset(
            config["data_root"], Path(config["split_root"]) / "val.json",
            target_fps=config["target_fps"], history=config["history"],
            windows_per_video=config["windows_per_video"],
            image_size=image_size,
        )
    if task == "nearcollision":
        return NearCollisionH5Dataset(config["validation_h5"], image_size=image_size)
    return ViTFlyFrameDataset(
        config["data_root"], config["split_file"], "val", image_size=image_size
    )


def _images(task: str, batch: dict, device) -> torch.Tensor:
    images = batch["depth_rgb" if task == "vitfly" else "frames"].to(device)
    return images.flatten(0, 1) if images.ndim == 5 else images


def _predict_head(task: str, head, feature: torch.Tensor, batch: dict):
    if task in ("nexar", "nearcollision"):
        batch_size, history = batch["frames"].shape[:2]
        return head(feature.reshape(batch_size, history, 768)).squeeze(-1)
    output, _ = head(
        feature,
        batch["desired_velocity"].to(feature.device),
        batch["quaternion"].to(feature.device),
    )
    return output[:, -1]


def _target(task: str, batch: dict):
    if task == "nexar":
        return batch["label"]
    if task == "nearcollision":
        return batch["ttc"]
    return batch["velocity"]


def _identifier(task: str, batch: dict) -> str:
    key = "sample_id"
    value = batch[key]
    return str(value[0] if isinstance(value, (list, tuple)) else value)


def _nexar_metadata(task: str, batch: dict) -> dict:
    if task != "nexar":
        return {}
    event = float(batch["time_of_event"][0])
    alert = float(batch["time_of_alert"][0])
    return {
        "video_id": str(batch["video_id"][0]),
        "video_timestamp_s": float(batch["video_timestamp_s"][0]),
        "event_timestamp_s": event if np.isfinite(event) else None,
        "alert_timestamp_s": alert if np.isfinite(alert) else None,
        "video_label": int(batch["video_label"][0]),
    }


def _summarize(task: str, rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    summary = {}
    for method, values in grouped.items():
        if task == "nexar":
            labels = np.asarray([row["target"] for row in values])
            scores = np.asarray([row["prediction"] for row in values])
            recall = calibrate_threshold(labels, scores, target_recall=0.95)
            fpr = calibrate_threshold(labels, scores, target_fpr=0.01)
            summary[method] = {
                "recall95_operating_point": recall,
                "fpr1_operating_point": fpr,
                "metrics_at_recall95": classification_metrics(labels, scores, recall["threshold"]),
                "note": "threshold calibrated on internal validation; final test metrics require a held-out set",
            }
        elif task == "nearcollision":
            summary[method] = ttc_metrics(
                [row["target"] for row in values],
                [row["prediction"] for row in values],
            )
        else:
            target = np.asarray([row["target"] for row in values])
            prediction = np.asarray([row["prediction"] for row in values])
            error = prediction - target
            summary[method] = {
                "velocity_mae": float(np.abs(error).mean()),
                "velocity_rmse": float(np.sqrt(np.square(error).mean())),
            }
    return summary


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="QANN and per-timestep SNN task-quality evaluation")
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qann-checkpoint", type=Path, required=True)
    parser.add_argument("--bias-checkpoint", type=Path)
    parser.add_argument("--source-checkpoint", type=Path, default=ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device)
    payload = torch.load(args.qann_checkpoint, map_location="cpu", weights_only=False)
    qann, _ = load_asynct_qann_backbone(
        args.source_checkpoint,
        device=device,
        image_size=image_size_from_config(config),
        train=False,
    )
    application = build_application_model(args.task, QANNFeatureAdapter(qann), config)
    load_application_state(application, payload)
    application.to(device).eval()
    dataset = _dataset(args.task, config)
    if args.task == "nexar" and args.limit > 0:
        dataset = Subset(dataset, dataset.balanced_indices(args.limit))
        args.limit = 0
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    snn = None
    if args.bias_checkpoint:
        spike_quan_layer_module.apply_bias_allocation_forward = True
        spike_quan_layer_module.bias_type = "channel"
        snn = SNNWrapper_MS(
            ann_model=copy.deepcopy(application.backbone.backbone),
            cfg=SimpleNamespace(model="vit_base_patch16", dataset=args.task),
            time_step=args.timesteps,
            Encoding_type="rate",
            level=6,
            neuron_type="ST-BIF",
            model_name="vit_base_patch16",
            is_softmax=False,
            record_inout=False,
            suppress_over_fire=False,
            step=2,
        ).to(device).eval()
        bias = torch.load(args.bias_checkpoint, map_location="cpu", weights_only=False)
        if bias.get("stage") != "application_snn_bias_allocation":
            raise ValueError("invalid bias-allocation checkpoint stage")
        result = snn.model.load_state_dict(bias["model"], strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("bias-allocation checkpoint does not match converted SNN")
        application.head.load_state_dict(bias["task_head"], strict=True)

    rows: list[dict] = []
    for index, batch in enumerate(loader):
        if args.limit > 0 and index >= args.limit:
            break
        target = _target(args.task, batch)[0].tolist()
        metadata = _nexar_metadata(args.task, batch)
        qann_prediction = application(
            batch["frames"].to(device) if args.task != "vitfly" else batch["depth_rgb"].to(device),
            *(
                (batch["desired_velocity"].to(device), batch["quaternion"].to(device))
                if args.task == "vitfly" else ()
            ),
        )
        if isinstance(qann_prediction, tuple):
            qann_prediction = qann_prediction[0]
        rows.append({
            "sample_id": _identifier(args.task, batch),
            "method": "QANN",
            "target": target,
            "prediction": qann_prediction[0].tolist(),
            **metadata,
        })
        if snn is not None:
            _, _, _, cumulative = snn(_images(args.task, batch, device), verbose=True)
            for timestep in range(args.timesteps):
                prediction = _predict_head(args.task, application.head, cumulative[timestep], batch)
                rows.append({
                    "sample_id": _identifier(args.task, batch),
                    "method": f"SNN-T{timestep + 1}",
                    "target": target,
                    "prediction": prediction[0].tolist(),
                    **metadata,
                })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = _summarize(args.task, rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
