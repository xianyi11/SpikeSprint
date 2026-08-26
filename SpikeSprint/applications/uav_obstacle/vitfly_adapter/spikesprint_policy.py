from __future__ import annotations

from collections.abc import Callable, Iterator

import cv2
import numpy as np
import torch
from torch import nn

from spikesprint.models.elastic_output import ElasticOutput, ElasticVisionBackbone


class ElasticViTFlyController:
    """ROS-independent core: publish T1 now, then optionally refine T2..Tmax."""

    def __init__(
        self,
        backbone: ElasticVisionBackbone,
        head: nn.Module,
        *,
        device: torch.device,
        publish: Callable[[ElasticOutput], None] | None = None,
    ) -> None:
        self.backbone = backbone
        self.head = head
        self.device = device
        self.publish = publish
        self.hidden = None

    def reset_episode(self) -> None:
        self.backbone.reset()
        self.hidden = None

    def preprocess_depth(self, depth: np.ndarray) -> torch.Tensor:
        if depth.ndim != 2:
            raise ValueError("ViTFly depth input must be a two-dimensional image")
        resized = cv2.resize(depth, (224, 224), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).to(torch.float32)
        if tensor.max() > 1:
            tensor = tensor / 255.0
        tensor = tensor[None].repeat(3, 1, 1)
        mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
        return ((tensor - mean) / std).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def process_depth(
        self,
        depth: np.ndarray,
        desired_velocity: float,
        quaternion: np.ndarray,
        max_timestep: int,
    ) -> Iterator[ElasticOutput]:
        image = self.preprocess_depth(depth)
        desired = torch.tensor([desired_velocity], device=self.device)
        quat = torch.as_tensor(quaternion, device=self.device).reshape(1, 4)
        hidden_before = self.hidden
        final_hidden = None
        for output in self.backbone.forward_elastic(image, max_timestep):
            action, candidate_hidden = self.head(
                output.feature, desired, quat, hidden_before
            )
            action = action[:, -1]
            norm = action.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            action = action / norm * desired[:, None]
            emitted = ElasticOutput(
                timestep=output.timestep,
                latency_ms=output.latency_ms,
                step_latency_ms=output.step_latency_ms,
                feature=output.feature,
                action=action,
            )
            if self.publish is not None:
                self.publish(emitted)
            yield emitted
            final_hidden = candidate_hidden
        if final_hidden is None:
            raise RuntimeError("elastic backbone produced no timestep")
        # T1/T2/Tmax are alternate refinements of one environment frame. Only
        # the final refinement advances recurrent environment-time state.
        self.hidden = tuple(value.detach() for value in final_hidden)
