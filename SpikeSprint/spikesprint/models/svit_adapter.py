from __future__ import annotations

import time
from collections.abc import Iterator

import torch

from .elastic_output import ElasticOutput, ElasticVisionBackbone


class NativeStepwiseSViTAdapter(ElasticVisionBackbone):
    """Adapter for binary_neuron.StepwiseEarlyExitCUDAGraph.

    The native model uses an identity 768-output head. Its graph runner therefore
    stores cumulative backbone features in the existing ``logit_series`` buffer.
    """

    def __init__(self, runner) -> None:
        self.runner = runner

    def reset(self) -> None:
        self.runner._next_timestep = 0

    @torch.inference_mode()
    def forward_elastic(
        self, images: torch.Tensor, max_timestep: int
    ) -> Iterator[ElasticOutput]:
        if max_timestep > self.runner.contract.horizon:
            raise ValueError("requested timestep exceeds captured horizon")
        self.runner.stage_input_(images.contiguous())
        cumulative_ms = 0.0
        for timestep in range(1, max_timestep + 1):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            feature, _, _ = self.runner.replay_step(timestep)
            end.record()
            end.synchronize()
            step_ms = float(start.elapsed_time(end))
            cumulative_ms += step_ms
            yield ElasticOutput(
                timestep=timestep,
                latency_ms=cumulative_ms,
                step_latency_ms=step_ms,
                feature=feature,
            )


class EagerStepSViTAdapter(ElasticVisionBackbone):
    """Correctness/reference adapter for any reset/forward_step SNN."""

    def __init__(self, snn: torch.nn.Module, feature_dim: int = 768) -> None:
        self.snn = snn
        self.feature_dim = feature_dim

    def reset(self) -> None:
        self.snn.reset()

    @torch.inference_mode()
    def forward_elastic(
        self, images: torch.Tensor, max_timestep: int
    ) -> Iterator[ElasticOutput]:
        self.reset()
        zero = torch.zeros_like(images)
        cumulative = torch.zeros(
            images.shape[0], self.feature_dim, device=images.device, dtype=images.dtype
        )
        cumulative_ms = 0.0
        for index in range(max_timestep):
            if images.is_cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                delta = self.snn.forward_step(images, zero, index)
                end.record()
                end.synchronize()
                step_ms = float(start.elapsed_time(end))
            else:
                started = time.perf_counter_ns()
                delta = self.snn.forward_step(images, zero, index)
                step_ms = (time.perf_counter_ns() - started) / 1e6
            cumulative = cumulative + delta
            cumulative_ms += step_ms
            yield ElasticOutput(
                timestep=index + 1,
                latency_ms=cumulative_ms,
                step_latency_ms=step_ms,
                feature=cumulative,
            )

