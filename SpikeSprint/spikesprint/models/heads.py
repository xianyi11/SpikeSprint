from __future__ import annotations

import torch
from torch import nn


class TemporalConvHead(nn.Module):
    """Small deterministic temporal head shared by QANN and SNN backbones."""

    def __init__(
        self,
        feature_dim: int = 768,
        history: int = 16,
        hidden_dim: int = 192,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.history = history
        self.net = nn.Sequential(
            nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected [B,H,{self.feature_dim}], got {tuple(features.shape)}"
            )
        if features.shape[1] != self.history:
            raise ValueError(
                f"expected history={self.history}, got {features.shape[1]}"
            )
        encoded = self.net(features.transpose(1, 2))
        return self.output(encoded[:, :, -1])


class VelocityHead(nn.Module):
    """ViTFly-compatible recurrent control head over a 768-D visual feature."""

    def __init__(self, feature_dim: int = 768, hidden_dim: int = 192) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.lstm = nn.LSTM(
            input_size=feature_dim + 5,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=0.1,
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 3),
        )

    def forward(
        self,
        features: torch.Tensor,
        desired_velocity: torch.Tensor,
        quaternion: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if features.ndim == 2:
            features = features[:, None, :]
        if desired_velocity.ndim == 1:
            desired_velocity = desired_velocity[:, None, None]
        elif desired_velocity.ndim == 2:
            desired_velocity = desired_velocity[:, :, None]
        else:
            raise ValueError("desired_velocity must have shape [B] or [B,T]")
        if quaternion.ndim == 2 and quaternion.shape[-1] == 4:
            quaternion = quaternion[:, None, :]
        elif quaternion.ndim != 3 or quaternion.shape[-1] != 4:
            raise ValueError("quaternion must have shape [B,4] or [B,T,4]")
        if desired_velocity.shape[1] not in (1, features.shape[1]):
            raise ValueError("desired_velocity time dimension does not match features")
        if quaternion.shape[1] not in (1, features.shape[1]):
            raise ValueError("quaternion time dimension does not match features")
        desired_velocity = desired_velocity.expand(-1, features.shape[1], -1)
        quaternion = quaternion.expand(-1, features.shape[1], -1)
        metadata = torch.cat((desired_velocity / 10.0, quaternion), dim=-1)
        encoded, next_hidden = self.lstm(
            torch.cat((features, metadata.to(features.dtype)), dim=-1), hidden
        )
        return self.output(encoded), next_hidden
