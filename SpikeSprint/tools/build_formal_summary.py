#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"missing formal benchmark input: {path}")
    return json.loads(path.read_text())


def _checkpoint(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing formal checkpoint: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def _training_summary(root: Path, task: str, variant: str) -> dict:
    value = _load(root / "full" / task / variant / "training-summary.json")
    return {
        "regime": value["training_regime"],
        "train_samples": value["train_samples"],
        "validation_samples": value["validation_samples"],
        "epochs_completed": value["epochs_completed"],
        "best_validation_metrics": value["best_validation_metrics"],
        "elapsed_seconds": value["elapsed_seconds"],
    }


def _latency_summary(value: dict) -> dict:
    return {
        "protocol": value["protocol"],
        "p3_w4a4_qann": value["qann"],
        "s11_1": value["s11_1"],
        "t1_speedup_over_p3": value["qann"]["p50_ms"]
        / value["s11_1"]["T1"]["p50_ms"],
        "t1_response_reduction_ms": value["qann"]["p50_ms"]
        - value["s11_1"]["T1"]["p50_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate full-task P3 and SpikeSprint benchmark results"
    )
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--result-root", type=Path, default=project / "results")
    parser.add_argument(
        "--output", type=Path, default=project / "results/formal/summary.json"
    )
    args = parser.parse_args()
    root = args.result_root

    nexar_quality = _load(root / "formal/nexar_deployed_quality/summary.json")
    vitfly_quality = _load(root / "formal/vitfly_deployed_quality/summary.json")
    nexar_latency = _load(root / "formal/nexar_p3_s11_1_latency.json")
    vitfly_latency = _load(root / "formal/vitfly_p3_s11_1_latency.json")
    near_reference = _load(root / "robot_collision/published_vgg_reference.json")
    vit_reference = _load(root / "uav_obstacle/published_vit_reference.json")
    vitlstm_reference = _load(root / "uav_obstacle/published_vitlstm_reference.json")

    nexar_p3 = nexar_quality["metrics"]["deployed-P3-W4A4-QANN"]
    vitfly_p3 = vitfly_quality["metrics"]["deployed-P3-W4A4-QANN"]
    published_rmse = vitlstm_reference["metrics"]["velocity_rmse"]
    p3_rmse = vitfly_p3["velocity_rmse"]
    summary = {
        "benchmark_scope": {
            "hardware": "NVIDIA GeForce RTX 4090",
            "batch_size": 1,
            "qann_baseline": nexar_quality["protocol"]["qann_baseline"],
            "snn_runtime": "S11.1",
            "qann_and_snn_task_head_identical": True,
            "input_staging_timed": False,
        },
        "tasks": {
            "nexar_collision_anticipation": {
                "status": "full_controlled_deployment_complete",
                "dataset": {
                    "train_videos": 1200,
                    "validation_videos": 300,
                    "windows_per_video": 4,
                    "train_windows": 4800,
                    "validation_windows": 1200,
                },
                "training": {
                    "fake_qann_head": _training_summary(
                        root, "nexar", "qann_qat"
                    ),
                    "p3_feature_aware_head": _training_summary(
                        root, "nexar", "p3_qann_qat_distilled"
                    ),
                },
                "full_validation_quality": nexar_quality["metrics"],
                "p3_ap": nexar_p3["metrics_at_recall95"]["ap"],
                "p3_auc": nexar_p3["metrics_at_recall95"]["auc"],
                "latency": _latency_summary(nexar_latency),
                "external_reference": {
                    "name": "BADAS-Open/V-JEPA2",
                    "reported_ap": 0.86,
                    "reported_auc": 0.88,
                    "comparable_to_controlled_protocol": False,
                    "reason": (
                        "different ego-collision labels, split/test size, temporal "
                        "sampling, backbone, and unavailable gated checkpoint"
                    ),
                },
            },
            "vitfly_uav_obstacle_avoidance": {
                "status": "full_controlled_deployment_complete",
                "dataset": {
                    "train_trajectories": 464,
                    "validation_trajectories": 116,
                    "train_frames": 86764,
                    "validation_frames": 22489,
                },
                "training": {
                    "fake_qann_head": _training_summary(
                        root, "vitfly", "qann_qat"
                    ),
                    "p3_feature_aware_head": _training_summary(
                        root, "vitfly", "p3_qann_qat_distilled"
                    ),
                },
                "full_validation_quality": vitfly_quality["metrics"],
                "p3_rmse_relative_to_published_vitlstm": p3_rmse / published_rmse
                - 1.0,
                "published_references": {
                    "vit": vit_reference,
                    "vit_lstm": vitlstm_reference,
                },
                "latency": _latency_summary(vitfly_latency),
            },
            "nearcollision_ttc": {
                "status": "published_reference_complete_controlled_p3_blocked",
                "published_reference": near_reference,
                "blocking_input": "6ImageTraind2.h5",
                "reason": (
                    "the official release exposes the 1,038-sample test HDF5 and "
                    "trained VGG weights, but not the training HDF5 required for "
                    "leakage-free P3/SNN training"
                ),
                "test_set_used_for_training": False,
            },
        },
        "source_paths": {
            "nexar_quality": str(
                (root / "formal/nexar_deployed_quality/summary.json").resolve()
            ),
            "vitfly_quality": str(
                (root / "formal/vitfly_deployed_quality/summary.json").resolve()
            ),
            "nexar_latency": str(
                (root / "formal/nexar_p3_s11_1_latency.json").resolve()
            ),
            "vitfly_latency": str(
                (root / "formal/vitfly_p3_s11_1_latency.json").resolve()
            ),
        },
        "checkpoints": {
            "nexar_p3_qann": _checkpoint(
                root / "full/nexar/p3_qann_qat_distilled/checkpoint-best.pth"
            ),
            "nexar_snn_bias": _checkpoint(
                root / "full/nexar/bias_t1_w4_i4000/checkpoint-best.pth"
            ),
            "vitfly_p3_qann": _checkpoint(
                root / "full/vitfly/p3_qann_qat_distilled/checkpoint-best.pth"
            ),
            "vitfly_snn_bias": _checkpoint(
                root / "full/vitfly/bias_t1_w4/checkpoint-best.pth"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
