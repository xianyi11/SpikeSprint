from __future__ import annotations

import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16

from spikesprint.models.heads import TemporalConvHead


class NearCollisionModel(nn.Module):
    def __init__(self, backbone: nn.Module, history: int = 6) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = TemporalConvHead(history=history, output_dim=1)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5:
            raise ValueError("frames must have shape [B,6,3,224,224]")
        batch, history = frames.shape[:2]
        features = self.backbone(frames.flatten(0, 1)).reshape(batch, history, 768)
        return self.head(features).squeeze(-1)


class OriginalSixFrameVGG(nn.Module):
    """Current-PyTorch port with the published checkpoint's exact key layout."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        # The released state dict uses ``rgb_net.0.*`` because the original
        # code wrapped VGG's feature and avg-pool children in a Sequential.
        self.rgb_net = nn.Sequential(*list(model.children())[:-1])
        self.conv_layer = nn.Conv2d(512, 16, kernel_size=3, padding=1)
        self.final_layer = nn.Sequential(
            nn.ReLU(),
            nn.Linear(6 * 16 * 7 * 7, 2048),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(2048, 1),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch, history = frames.shape[:2]
        if history != 6:
            raise ValueError("published VGG baseline requires six frames")
        encoded = self.conv_layer(self.rgb_net(frames.flatten(0, 1)))
        encoded = encoded.reshape(batch, history * 16 * 7 * 7)
        return self.final_layer(encoded).squeeze(-1)
