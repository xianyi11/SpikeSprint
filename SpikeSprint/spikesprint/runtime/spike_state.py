from __future__ import annotations

from collections import deque

import torch


class FeatureHistory:
    """Caches finalized environment-frame features, never internal prefixes."""

    def __init__(self, length: int, feature_dim: int = 768) -> None:
        if length < 2:
            raise ValueError("history length must be at least two")
        self.length = length
        self.feature_dim = feature_dim
        self._items: deque[torch.Tensor] = deque(maxlen=length - 1)

    def clear(self) -> None:
        self._items.clear()

    def context(self, current: torch.Tensor) -> torch.Tensor:
        if current.ndim != 2 or current.shape[-1] != self.feature_dim:
            raise ValueError("current feature must have shape [B,feature_dim]")
        missing = self.length - 1 - len(self._items)
        prefix = [torch.zeros_like(current) for _ in range(missing)]
        prefix.extend(self._items)
        return torch.stack((*prefix, current), dim=1)

    def commit(self, final_feature: torch.Tensor) -> None:
        self._items.append(final_feature.detach())

