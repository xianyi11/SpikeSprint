from __future__ import annotations

import torch
from torch import nn

from spikesprint.models.heads import TemporalConvHead


class CollisionAnticipationModel(nn.Module):
    def __init__(self, backbone: nn.Module, history: int = 16) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = TemporalConvHead(history=history, output_dim=1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5:
            raise ValueError("frames must have shape [B,H,3,224,224]")
        batch, history = frames.shape[:2]
        features = self.backbone(frames.flatten(0, 1)).reshape(batch, history, 768)
        return self.head(features).squeeze(-1)

