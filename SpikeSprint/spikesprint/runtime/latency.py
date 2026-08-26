from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TypeVar

import numpy as np
import torch

T = TypeVar("T")


@dataclass(frozen=True)
class LatencyDistribution:
    samples_ms: tuple[float, ...]

    def percentile(self, value: float) -> float:
        if not self.samples_ms:
            raise ValueError("latency distribution is empty")
        return float(np.percentile(self.samples_ms, value))

    def as_dict(self) -> dict[str, float | int]:
        return {
            "count": len(self.samples_ms),
            "p50_ms": self.percentile(50),
            "p95_ms": self.percentile(95),
            "p99_ms": self.percentile(99),
            "mean_ms": float(np.mean(self.samples_ms)),
        }


@torch.inference_mode()
def measure_cuda(
    operation: Callable[[], T], *, warmup: int = 20, repeats: int = 200
) -> tuple[T, LatencyDistribution]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA latency measurement requires a CUDA device")
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup and repeats must be positive")
    output: T
    for _ in range(warmup):
        output = operation()
    torch.cuda.synchronize()
    values: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = operation()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end)))
    return output, LatencyDistribution(tuple(values))

