from __future__ import annotations

import torch
from torch import nn

from spikesprint.models.heads import VelocityHead


class SpikeSprintViTFlyPolicy(nn.Module):
    """SViT visual encoder with a head shared by QANN and elastic SNN modes."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = VelocityHead()

    def forward(
        self,
        depth_rgb: torch.Tensor,
        desired_velocity: torch.Tensor,
        quaternion: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        feature = self.backbone(depth_rgb)
        output, next_hidden = self.head(feature, desired_velocity, quaternion, hidden)
        return output[:, -1], next_hidden

