from __future__ import annotations

from torch import nn

from applications.autonomous_driving.model import CollisionAnticipationModel
from applications.robot_collision.model import NearCollisionModel
from applications.uav_obstacle.model import SpikeSprintViTFlyPolicy


def build_application_model(task: str, backbone: nn.Module, config: dict) -> nn.Module:
    if task == "nexar":
        return CollisionAnticipationModel(backbone, history=int(config.get("history", 16)))
    if task == "nearcollision":
        return NearCollisionModel(backbone, history=6)
    if task == "vitfly":
        return SpikeSprintViTFlyPolicy(backbone)
    raise ValueError(f"unknown application task {task!r}")


def load_application_state(model: nn.Module, checkpoint: dict) -> None:
    if checkpoint.get("stage") != "application_fake_qann_qat":
        raise ValueError(
            "expected a stage-1 application_fake_qann_qat checkpoint, got "
            f"{checkpoint.get('stage')!r}"
        )
    result = model.load_state_dict(checkpoint["model"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"application checkpoint mismatch: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )

