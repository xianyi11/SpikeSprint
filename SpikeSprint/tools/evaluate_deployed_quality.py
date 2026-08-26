#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from applications.autonomous_driving.dataset import NexarWindowDataset
from applications.robot_collision.dataset import NearCollisionH5Dataset
from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.metrics.hazard import calibrate_threshold, classification_metrics, ttc_metrics
from spikesprint.models.binary_adapter import build_s11_1_runners, load_binary_qann_from_application
from spikesprint.models.conversion_contract import validate_conversion_manifest
from spikesprint.models.heads import TemporalConvHead, VelocityHead
from spikesprint.resolution import image_size_from_config


def _dataset(task: str, config: dict):
    image_size = image_size_from_config(config)
    if task == "nexar":
        return NexarWindowDataset(
            config["data_root"],
            Path(config["split_root"]) / "val.json",
            target_fps=config["target_fps"],
            history=config["history"],
            windows_per_video=config["windows_per_video"],
            image_size=image_size,
        )
    if task == "nearcollision":
        return NearCollisionH5Dataset(config["validation_h5"], image_size=image_size)
    return ViTFlyFrameDataset(
        config["data_root"], config["split_file"], "val", image_size=image_size
    )


def _head(task: str, config: dict, state: dict, device: torch.device):
    if task == "nexar":
        head = TemporalConvHead(history=int(config["history"]), output_dim=1)
    elif task == "nearcollision":
        head = TemporalConvHead(history=6, output_dim=1)
    else:
        head = VelocityHead()
    head.load_state_dict(state, strict=True)
    return head.to(device).half().eval()


def _target(task: str, sample: dict):
    if task == "nexar":
        return float(sample["label"])
    if task == "nearcollision":
        return float(sample["ttc"])
    return sample["velocity"].tolist()


def _identifier(task: str, sample: dict) -> str:
    return str(sample["sample_id"])


def _nexar_metadata(task: str, sample: dict) -> dict:
    if task != "nexar":
        return {}
    event = float(sample["time_of_event"])
    alert = float(sample["time_of_alert"])
    return {
        "video_id": str(sample["video_id"]),
        "video_timestamp_s": float(sample["video_timestamp_s"]),
        "event_timestamp_s": event if np.isfinite(event) else None,
        "alert_timestamp_s": alert if np.isfinite(alert) else None,
        "video_label": int(sample["video_label"]),
    }


def _summarize(task: str, rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    result = {}
    for method, values in grouped.items():
        if task == "nexar":
            labels = np.asarray([row["target"] for row in values])
            scores = np.asarray([row["prediction"] for row in values])
            unique_labels = np.unique(labels)
            if len(unique_labels) < 2:
                result[method] = {
                    "status": "single_class_shard",
                    "sample_count": len(values),
                    "label": float(unique_labels[0]),
                }
                continue
            recall = calibrate_threshold(labels, scores, target_recall=0.95)
            fpr = calibrate_threshold(labels, scores, target_fpr=0.01)
            result[method] = {
                "recall95_operating_point": recall,
                "fpr1_operating_point": fpr,
                "metrics_at_recall95": classification_metrics(
                    labels, scores, recall["threshold"]
                ),
            }
        elif task == "nearcollision":
            result[method] = ttc_metrics(
                [row["target"] for row in values],
                [row["prediction"] for row in values],
            )
        else:
            target = np.asarray([row["target"] for row in values])
            prediction = np.asarray([row["prediction"] for row in values])
            error = prediction - target
            result[method] = {
                "velocity_mae": float(np.abs(error).mean()),
                "velocity_rmse": float(np.sqrt(np.square(error).mean())),
            }
    return result


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task quality from the actual W4 QANN and S11.1 CUDA graphs"
    )
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qann-checkpoint", type=Path, required=True)
    parser.add_argument("--bias-checkpoint", type=Path, required=True)
    parser.add_argument("--conversion-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-rank", type=int, default=0)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_rank < args.num_shards:
        raise ValueError("shard rank must be in [0, num_shards)")

    config = yaml.safe_load(args.config.read_text())
    validate_conversion_manifest(
        args.conversion_manifest, args.qann_checkpoint, args.task
    )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dataset = _dataset(args.task, config)
    sample0 = dataset[0]
    image0 = (
        sample0["depth_rgb"] if args.task == "vitfly" else sample0["frames"][-1]
    ).unsqueeze(0).contiguous().to(device)
    qann, task_state, _ = load_binary_qann_from_application(
        args.qann_checkpoint, device=device
    )
    qann_runner, snn_runner, runtime, bias_report = build_s11_1_runners(
        qann,
        image0,
        timesteps=args.timesteps,
        bias_checkpoint=args.bias_checkpoint,
    )
    head = _head(args.task, config, task_state, device)
    rows: list[dict] = []
    vitfly_trajectory = None
    vitfly_hidden: dict[str, tuple[torch.Tensor, torch.Tensor] | None] = {
        "qann": None,
        **{f"snn_t{step}": None for step in range(1, args.timesteps + 1)},
    }

    def qann_feature(image: torch.Tensor) -> torch.Tensor:
        qann_runner.stage_input_(
            image.unsqueeze(0).contiguous().to(device, dtype=torch.float16)
        )
        feature, _ = qann_runner.replay()
        return feature.clone().to(torch.float16)

    def snn_features(image: torch.Tensor) -> list[torch.Tensor]:
        value = image.unsqueeze(0).contiguous().to(device, dtype=torch.float16)
        snn_runner.stage_input_(value)
        outputs = []
        for timestep in range(1, args.timesteps + 1):
            feature, _, _ = snn_runner.replay_step(timestep)
            outputs.append(feature.clone())
        return outputs

    indices = (
        dataset.balanced_indices(args.limit)
        if args.task == "nexar" and args.limit > 0
        else range(min(len(dataset), args.limit) if args.limit > 0 else len(dataset))
    )
    indices = list(indices)
    if args.num_shards > 1:
        if args.task == "vitfly":
            trajectories: list[list[int]] = []
            previous = None
            for index in indices:
                trajectory = dataset.samples[index][0]
                if trajectory != previous:
                    trajectories.append([])
                    previous = trajectory
                trajectories[-1].append(index)
            indices = [
                index
                for trajectory_index, trajectory_indices in enumerate(trajectories)
                if trajectory_index % args.num_shards == args.shard_rank
                for index in trajectory_indices
            ]
        else:
            indices = indices[args.shard_rank :: args.num_shards]
    for position, index in enumerate(indices, 1):
        sample = dataset[index]
        target = _target(args.task, sample)
        sample_id = _identifier(args.task, sample)
        metadata = _nexar_metadata(args.task, sample)
        if args.task == "vitfly":
            image = sample["depth_rgb"]
            q_feature = qann_feature(image)
            s_features = snn_features(image)
            desired = sample["desired_velocity"].reshape(1).to(device, torch.float16)
            quaternion = sample["quaternion"].reshape(1, 4).to(device, torch.float16)
            trajectory = sample_id.split(":", 1)[0]
            if trajectory != vitfly_trajectory:
                vitfly_trajectory = trajectory
                vitfly_hidden = {key: None for key in vitfly_hidden}
            q_output, vitfly_hidden["qann"] = head(
                q_feature, desired, quaternion, vitfly_hidden["qann"]
            )
            q_prediction = q_output[:, -1]
            s_predictions = []
            for timestep, feature in enumerate(s_features, 1):
                key = f"snn_t{timestep}"
                output, vitfly_hidden[key] = head(
                    feature, desired, quaternion, vitfly_hidden[key]
                )
                s_predictions.append(output[:, -1])
        else:
            frames = sample["frames"]
            q_context = torch.cat([qann_feature(frame) for frame in frames], dim=0)[None]
            q_prediction = head(q_context).squeeze(-1)
            past = [snn_features(frame)[-1] for frame in frames[:-1]]
            current = snn_features(frames[-1])
            s_predictions = [
                head(torch.cat((*past, feature), dim=0)[None]).squeeze(-1)
                for feature in current
            ]
        rows.append(
            {
                "sample_id": sample_id,
                "method": "deployed-P3-W4A4-QANN",
                "target": target,
                "prediction": q_prediction[0].float().cpu().tolist(),
                **metadata,
            }
        )
        for timestep, prediction in enumerate(s_predictions, 1):
            rows.append(
                {
                    "sample_id": sample_id,
                    "method": f"deployed-S11.1-T{timestep}",
                    "target": target,
                    "prediction": prediction[0].float().cpu().tolist(),
                    **metadata,
                }
            )
        if position % 250 == 0 or position == len(indices):
            print(f"deployed quality {position}/{len(indices)} samples", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    summary = {
        "protocol": {
            "actual_deployment_graphs": True,
            "qann_baseline": runtime.metadata["qann_baseline"],
            "past_frame_features": "SNN-Tmax",
            "current_frame_features": "SNN-T1_to_Tmax",
            "state_reset_per_visual_frame": True,
            "task_head_temporal_state": (
                "carried_per_method_within_trajectory_and_reset_at_boundary"
                if args.task == "vitfly"
                else "not_applicable"
            ),
            "runtime_variant": runtime.metadata.get(
                "logical_snn_variant", runtime.metadata.get("snn_opt_variant")
            ),
            "runtime_variant_family": runtime.metadata.get("runtime_snn_variant_family"),
            "bias_allocation": bias_report,
            "sharding": {
                "num_shards": args.num_shards,
                "shard_rank": args.shard_rank,
                "sample_count": len(indices),
            },
        },
        "metrics": _summarize(args.task, rows),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
