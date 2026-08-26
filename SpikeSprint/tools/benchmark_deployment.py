#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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
from spikesprint.models.binary_adapter import (
    build_s11_1_runners,
    load_binary_qann_from_application,
)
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


def _head(task: str, config: dict, state: dict, device):
    if task == "nexar":
        head = TemporalConvHead(history=int(config["history"]), output_dim=1)
    elif task == "nearcollision":
        head = TemporalConvHead(history=6, output_dim=1)
    else:
        head = VelocityHead()
    head.load_state_dict(state, strict=True)
    return head.to(device).half().eval()


def _current_image(task: str, sample: dict) -> torch.Tensor:
    if task == "vitfly":
        return sample["depth_rgb"].unsqueeze(0)
    return sample["frames"][-1].unsqueeze(0)


def _sample_metadata(task: str, sample: dict, index: int) -> tuple[str, float | str]:
    if task == "nexar":
        return str(sample["sample_id"]), float(sample["video_timestamp_s"])
    return str(sample.get("sample_id", index)), ""


def _task_output(task: str, head, feature: torch.Tensor, sample: dict, history: int):
    if task in ("nexar", "nearcollision"):
        context = torch.zeros(
            1, history, 768, device=feature.device, dtype=feature.dtype
        )
        context[:, -1] = feature
        return head(context)
    desired = sample["desired_velocity"].reshape(1).to(feature.device, feature.dtype)
    quaternion = sample["quaternion"].reshape(1, 4).to(feature.device, feature.dtype)
    return head(feature, desired, quaternion)[0]


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values)
    return {
        "count": len(values),
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Real-data QANN versus S11.1 response latency")
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qann-checkpoint", type=Path, required=True)
    parser.add_argument("--conversion-manifest", type=Path, required=True)
    parser.add_argument(
        "--bias-checkpoint",
        type=Path,
        required=True,
        help="S11.1 mode14 requires the application bias-allocation checkpoint.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    conversion_manifest = validate_conversion_manifest(
        args.conversion_manifest, args.qann_checkpoint, args.task
    )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    qann, task_state, weight_report = load_binary_qann_from_application(
        args.qann_checkpoint, device=device
    )
    dataset = _dataset(args.task, config)
    if not dataset:
        raise ValueError("evaluation dataset is empty")
    first = dataset[0]
    example = _current_image(args.task, first).contiguous().to(device)
    qann_runner, snn_runner, runtime, bias_report = build_s11_1_runners(
        qann,
        example,
        timesteps=args.timesteps,
        bias_checkpoint=args.bias_checkpoint,
    )
    head = _head(args.task, config, task_state, device)
    history = int(config.get("history", 6 if args.task == "nearcollision" else 1))
    qann_latencies: list[float] = []
    snn_latencies = {step: [] for step in range(1, args.timesteps + 1)}
    latency_rows: list[dict] = []

    # Warm the replay graphs and task head without contaminating the measured set.
    for _ in range(args.warmup):
        qann_runner.stage_input_(example.to(torch.float16))
        feature, _ = qann_runner.replay()
        _task_output(args.task, head, feature.to(torch.float16), first, history)
        snn_runner.stage_input_(example.to(torch.float16))
        for timestep in range(1, args.timesteps + 1):
            feature, _, _ = snn_runner.replay_step(timestep)
            _task_output(args.task, head, feature, first, history)
    torch.cuda.synchronize(device)

    indices = list(
        dataset.balanced_indices(args.samples)
        if args.task == "nexar"
        else range(min(args.samples, len(dataset)))
    )
    requests = []
    for index in indices:
        sample = (
            dataset.current_observation(index)
            if args.task == "nexar"
            else dataset[index]
        )
        sample_id, video_timestamp = _sample_metadata(args.task, sample, index)
        image = _current_image(args.task, sample).contiguous().to(
            device, dtype=torch.float16
        )
        if args.task == "vitfly":
            sample = {
                "desired_velocity": sample["desired_velocity"].to(device),
                "quaternion": sample["quaternion"].to(device),
            }
        else:
            sample = {}
        requests.append((sample_id, video_timestamp, image, sample))
    torch.cuda.synchronize(device)

    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    for repeat in range(args.repeats):
        for sample_id, video_timestamp, image, sample in requests:
            qann_runner.stage_input_(image)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            feature, _ = qann_runner.replay()
            _task_output(args.task, head, feature.to(torch.float16), sample, history)
            end.record()
            end.synchronize()
            qann_latency = float(start.elapsed_time(end))
            qann_latencies.append(qann_latency)
            latency_rows.append(
                {
                    "repeat": repeat,
                    "sample_id": sample_id,
                    "video_timestamp_s": video_timestamp,
                    "method": "P3-W4A4-QANN",
                    "snn_timestep": "",
                    "gpu_latency_ms": qann_latency,
                }
            )

            snn_runner.stage_input_(image)
            request_start = torch.cuda.Event(enable_timing=True)
            request_start.record()
            for timestep in range(1, args.timesteps + 1):
                feature, _, _ = snn_runner.replay_step(timestep)
                _task_output(args.task, head, feature, sample, history)
                reached = torch.cuda.Event(enable_timing=True)
                reached.record()
                reached.synchronize()
                latency = float(request_start.elapsed_time(reached))
                snn_latencies[timestep].append(latency)
                latency_rows.append(
                    {
                        "repeat": repeat,
                        "sample_id": sample_id,
                        "video_timestamp_s": video_timestamp,
                        "method": "S11.1",
                        "snn_timestep": timestep,
                        "gpu_latency_ms": latency,
                    }
                )

    latency_csv = args.output.with_suffix(".csv")
    result = {
        "protocol": {
            "batch_size": 1,
            "warmup_requests": args.warmup,
            "input_staging_timed": False,
            "requests_preloaded_to_gpu": True,
            "preloaded_request_count": len(requests),
            "measurement_repeats": args.repeats,
            "gpu_scope": "backbone_graph_plus_identical_task_head",
            "snn_prefix_recomputed": False,
            "state_reset_per_visual_observation": True,
            "cached_history_scope": "zero-valued fixed-shape latency control",
            "per_sample_latency_csv": str(latency_csv.resolve()),
        },
        "task": args.task,
        "qann_baseline": runtime.metadata["qann_baseline"],
        "qann": _summary(qann_latencies),
        "s11_1": {f"T{step}": _summary(values) for step, values in snn_latencies.items()},
        "weight_quantization": {
            key: value for key, value in weight_report.items() if key != "modules"
        },
        "bias_allocation": bias_report,
        "integer_conversion": {
            "manifest": str(args.conversion_manifest.resolve()),
            "stage2_integer_qann": conversion_manifest["stage2_integer_qann"],
            "stage3_integer_snn": conversion_manifest["stage3_integer_snn"],
            "stage3_conversion_source": conversion_manifest["stage3_conversion_source"],
            "no_float_middle_fallback": conversion_manifest["no_float_middle_fallback"],
        },
        "runtime": runtime.metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    with latency_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "repeat",
                "sample_id",
                "video_timestamp_s",
                "method",
                "snn_timestep",
                "gpu_latency_ms",
            ),
        )
        writer.writeheader()
        writer.writerows(latency_rows)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
