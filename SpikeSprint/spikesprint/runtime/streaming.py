from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn

from spikesprint.models.elastic_output import ElasticOutput, ElasticVisionBackbone
from spikesprint.runtime.spike_state import FeatureHistory


class ElasticTemporalPredictor:
    """Streaming hazard/TTC predictor with finalized past-frame features."""

    def __init__(
        self,
        backbone: ElasticVisionBackbone,
        head: nn.Module,
        *,
        history: int,
        task: str,
    ) -> None:
        if task not in ("risk", "ttc"):
            raise ValueError("task must be risk or ttc")
        self.backbone = backbone
        self.head = head
        self.history = FeatureHistory(history)
        self.task = task

    def reset_stream(self) -> None:
        self.backbone.reset()
        self.history.clear()

    @torch.inference_mode()
    def process_frame(
        self, image: torch.Tensor, max_timestep: int
    ) -> Iterator[ElasticOutput]:
        final_feature = None
        for output in self.backbone.forward_elastic(image, max_timestep):
            final_feature = output.feature
            value = self.head(self.history.context(output.feature)).squeeze(-1)
            yield ElasticOutput(
                timestep=output.timestep,
                latency_ms=output.latency_ms,
                step_latency_ms=output.step_latency_ms,
                feature=output.feature,
                logits=value if self.task == "risk" else None,
                score=torch.sigmoid(value) if self.task == "risk" else value,
            )
        if final_feature is None:
            raise RuntimeError("elastic backbone produced no timestep")
        self.history.commit(final_feature)

