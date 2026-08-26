from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator

import torch


@dataclass(frozen=True)
class ElasticOutput:
    """One physically available output in an incremental SNN request."""

    timestep: int
    latency_ms: float
    step_latency_ms: float
    feature: Any = None
    logits: Any = None
    score: Any = None
    action: Any = None

    def __post_init__(self) -> None:
        if self.timestep < 1:
            raise ValueError("timestep is one-based and must be positive")
        if self.latency_ms < 0 or self.step_latency_ms < 0:
            raise ValueError("latency values cannot be negative")


class ElasticVisionBackbone(ABC):
    """A visual encoder that exposes T1..Tmax without prefix recomputation."""

    @abstractmethod
    def reset(self) -> None:
        """Reset neuron state before a new visual observation."""

    @abstractmethod
    def forward_elastic(
        self, images: torch.Tensor, max_timestep: int
    ) -> Iterator[ElasticOutput]:
        """Yield incremental cumulative features in physical completion order."""


def elapsed_cuda_ms(
    start: torch.cuda.Event | None,
    end: torch.cuda.Event | None,
) -> float:
    if start is None or end is None:
        return 0.0
    end.synchronize()
    return float(start.elapsed_time(end))

