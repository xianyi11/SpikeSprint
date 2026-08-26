from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from spikesprint.resolution import patch_aligned_size


_SPIKESPRINT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASYNCT_ROOT = Path(
    os.environ.get("SPIKESPRINT_ASYNCT_ROOT", _SPIKESPRINT_ROOT.parent / "AsyncT")
).expanduser().resolve()
DEFAULT_QANN_CHECKPOINT = DEFAULT_ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth"


def load_asynct_qann_backbone(
    checkpoint: str | Path = DEFAULT_QANN_CHECKPOINT,
    *,
    device: str | torch.device = "cuda",
    image_size: int | tuple[int, int] = 224,
    train: bool = False,
) -> tuple[nn.Module, dict]:
    """Load the actual six-level AsyncT QANN and expose its 768-D feature."""

    root = DEFAULT_ASYNCT_ROOT
    if not (root / "models_vit.py").is_file():
        raise FileNotFoundError(f"AsyncT checkout not found at {root}")
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from depolyable_SNN.imagenet_integer_common import build_fake_qann_from_qann

    content_size = (
        (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
    )
    model_size = patch_aligned_size(content_size)
    args = SimpleNamespace(
        nb_classes=1000,
        drop_path=0.1,
        drop_rate=0.0,
        global_pool=True,
        drop_cls_token=False,
        input_size=model_size,
        level=6,
        qann_weight_wrapper_bit=32,
        weight_bit=4,
        no_dyht_softmax=True,
        no_align_residual_scales=False,
        full_keys=False,
        device=str(device),
    )
    model, report = build_fake_qann_from_qann(
        args, checkpoint, reset_new_quantizers=False
    )
    # Keep an explicit Linear head because both AsyncT's integer converter and
    # binary_neuron's optimized DeltaLinear runtime use the final linear as the
    # deployment boundary. An identity initialization exposes the pooled 768-D
    # representation without retaining ImageNet's 1000-class semantics.
    feature_head = nn.Linear(768, 768, bias=True, device=device)
    with torch.no_grad():
        feature_head.weight.copy_(
            torch.eye(768, device=feature_head.weight.device, dtype=feature_head.weight.dtype)
        )
        feature_head.bias.zero_()
    model.head = feature_head
    model._spikesprint_content_size = content_size
    model._spikesprint_model_size = model_size
    model.train(train)
    return model, report


class QANNFeatureAdapter(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        content_size = getattr(self.backbone, "_spikesprint_content_size", images.shape[-2:])
        model_size = getattr(self.backbone, "_spikesprint_model_size", content_size)
        if tuple(images.shape[-2:]) != tuple(content_size):
            raise ValueError(
                f"expected image content size {tuple(content_size)}, got {tuple(images.shape[-2:])}"
            )
        pad_height = model_size[0] - content_size[0]
        pad_width = model_size[1] - content_size[1]
        if pad_height or pad_width:
            images = F.pad(images, (0, pad_width, 0, pad_height))
        features = self.backbone(images)
        if features.ndim != 2 or features.shape[-1] != 768:
            raise RuntimeError(
                f"QANN feature contract is [B,768], got {tuple(features.shape)}"
            )
        return features
