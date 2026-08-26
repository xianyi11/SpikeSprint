"""Standalone exact A2 sparse prototypes for the ViT FC2 projection.

This module is deliberately independent from the deployment runtime.  It is an
ablation harness for row-event and P/N-word execution, not a production
fallback.  All integer cores consume values in ``{-1, 0, +1}`` and return exact
int32 accumulators.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_fc2_sparse_prototype"


@dataclass(frozen=True)
class EventIndex:
    indices: torch.Tensor
    signs: torch.Tensor
    counts: torch.Tensor

    @property
    def capacity_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.indices, self.signs, self.counts)
        )


@dataclass(frozen=True)
class A2Words:
    positive: torch.Tensor
    negative: torch.Tensor
    in_features: int

    @property
    def packed_bytes(self) -> int:
        return (
            self.positive.numel() * self.positive.element_size()
            + self.negative.numel() * self.negative.element_size()
        )


@dataclass(frozen=True)
class ActiveK:
    codes: torch.Tensor
    weight_kn: torch.Tensor
    indices: torch.Tensor
    original_in_features: int


@functools.lru_cache(maxsize=1)
def load_fc2_sparse_extension(*, verbose: bool | None = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FC2 sparse prototype")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "fc2_sparse_prototype.cpp"),
            str(_HERE / "fc2_sparse_prototype_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def validate_a2_codes(codes: torch.Tensor) -> None:
    if codes.ndim != 2:
        raise ValueError(f"codes must have shape [M,K], got {tuple(codes.shape)}")
    if codes.dtype != torch.int8:
        raise TypeError(f"codes must be int8, got {codes.dtype}")
    if not codes.is_cuda:
        raise ValueError("codes must be CUDA")


def build_event_index(codes: torch.Tensor) -> EventIndex:
    validate_a2_codes(codes)
    indices, signs, counts = load_fc2_sparse_extension().build_event_index(
        codes.contiguous()
    )
    return EventIndex(indices=indices, signs=signs, counts=counts)


def event_linear(events: EventIndex, weight_kn: torch.Tensor) -> torch.Tensor:
    return load_fc2_sparse_extension().event_linear(
        events.indices, events.signs, events.counts, weight_kn.contiguous()
    )


def pack_a2_words(codes: torch.Tensor) -> A2Words:
    validate_a2_codes(codes)
    positive, negative = load_fc2_sparse_extension().pack_a2_words(
        codes.contiguous()
    )
    return A2Words(
        positive=positive,
        negative=negative,
        in_features=int(codes.shape[1]),
    )


def word_linear(words: A2Words, weight_kn: torch.Tensor) -> torch.Tensor:
    return load_fc2_sparse_extension().word_linear(
        words.positive,
        words.negative,
        weight_kn.contiguous(),
        words.in_features,
    )


def dense_s8_linear(codes: torch.Tensor, weight_kn: torch.Tensor) -> torch.Tensor:
    validate_a2_codes(codes)
    if weight_kn.dtype != torch.int8 or weight_kn.ndim != 2:
        raise TypeError("weight_kn must be int8 [K,N]")
    return torch._int_mm(codes.contiguous(), weight_kn.contiguous())


def compact_active_k(codes: torch.Tensor, weight_kn: torch.Tensor) -> ActiveK:
    """Remove K columns that are zero across every row, without approximation."""

    validate_a2_codes(codes)
    if weight_kn.dtype != torch.int8 or tuple(weight_kn.shape[:1]) != (
        codes.shape[1],
    ):
        raise TypeError("weight_kn must be int8 [K,N]")
    indices = torch.nonzero(codes.ne(0).any(dim=0), as_tuple=False).flatten()
    compact_codes = codes.index_select(1, indices).contiguous()
    compact_weight = weight_kn.index_select(0, indices).contiguous()
    # cublasLt's int8 path requires K to be a multiple of 16.
    padding = (-compact_codes.shape[1]) % 16
    if compact_codes.shape[1] == 0:
        padding = 16
    if padding:
        compact_codes = torch.nn.functional.pad(compact_codes, (0, padding))
        compact_weight = torch.nn.functional.pad(compact_weight, (0, 0, 0, padding))
    return ActiveK(
        codes=compact_codes,
        weight_kn=compact_weight,
        indices=indices,
        original_in_features=int(codes.shape[1]),
    )


def active_k_linear(compact: ActiveK) -> torch.Tensor:
    return torch._int_mm(compact.codes, compact.weight_kn)


def quantize_exact_a2(input: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0:
        raise ValueError("scale must be positive")
    codes = torch.round(input / scale).to(torch.int8)
    return codes


def epilogue(
    accumulator: torch.Tensor,
    activation_scale: float,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    output = accumulator.float() * (
        weight_scale.reshape(1, -1) * activation_scale
    )
    if bias is not None:
        output = output + bias.reshape(1, -1)
    return output


def k256_tile_occupancy(
    codes: torch.Tensor, *, rows_per_tile: int = 16, channels_per_tile: int = 256
) -> torch.Tensor:
    """Return exact nonzero occupancy for each padded M16 x K256 tile."""

    if codes.ndim != 2:
        raise ValueError("codes must be two-dimensional")
    rows, channels = codes.shape
    padded_rows = ((rows + rows_per_tile - 1) // rows_per_tile) * rows_per_tile
    padded_channels = (
        (channels + channels_per_tile - 1) // channels_per_tile
    ) * channels_per_tile
    padded = torch.zeros(
        (padded_rows, padded_channels), dtype=torch.bool, device=codes.device
    )
    padded[:rows, :channels] = codes != 0
    return padded.reshape(
        padded_rows // rows_per_tile,
        rows_per_tile,
        padded_channels // channels_per_tile,
        channels_per_tile,
    ).any(dim=1).any(dim=-1)


def apply_hidden_permutation(
    hidden: torch.Tensor,
    fc2_weight: torch.Tensor,
    permutation: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply the same hidden-channel order to activations and FC2 columns."""

    if permutation.ndim != 1 or permutation.numel() != hidden.shape[-1]:
        raise ValueError("permutation does not match the hidden dimension")
    return hidden.index_select(-1, permutation), fc2_weight.index_select(1, permutation)


def permute_mlp_tensors(
    fc1_weight: torch.Tensor,
    fc1_bias: Optional[torch.Tensor],
    fc2_weight: torch.Tensor,
    permutation: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Return an exactly equivalent FC1/elementwise-activation/FC2 ordering."""

    hidden_features = fc1_weight.shape[0]
    if (
        permutation.ndim != 1
        or permutation.numel() != hidden_features
        or fc2_weight.shape[1] != hidden_features
    ):
        raise ValueError("permutation does not match the MLP hidden dimension")
    permuted_bias = (
        None if fc1_bias is None else fc1_bias.index_select(0, permutation)
    )
    return (
        fc1_weight.index_select(0, permutation),
        permuted_bias,
        fc2_weight.index_select(1, permutation),
    )


def permute_mlp_hidden_(
    fc1: nn.Linear, fc2: nn.Linear, permutation: torch.Tensor
) -> None:
    """Apply a fixed hidden-channel permutation to an existing MLP in place.

    FC1 output rows, bias, per-output weight scale and codes are reordered with
    FC2 input columns.  A scalar/elementwise activation between the projections
    is equivariant to this operation.  FC2 output-channel scales are unchanged.
    """

    if not isinstance(fc1, nn.Linear) or not isinstance(fc2, nn.Linear):
        raise TypeError("fc1 and fc2 must be nn.Linear modules")
    hidden_features = fc1.out_features
    permutation = permutation.to(device=fc1.weight.device, dtype=torch.long)
    if (
        fc2.in_features != hidden_features
        or permutation.ndim != 1
        or permutation.numel() != hidden_features
        or not torch.equal(
            torch.sort(permutation).values,
            torch.arange(hidden_features, device=permutation.device),
        )
    ):
        raise ValueError("invalid hidden-channel permutation")
    if fc2.weight.device != fc1.weight.device:
        raise ValueError("fc1 and fc2 must share a device")

    with torch.no_grad():
        fc1.weight.copy_(fc1.weight.index_select(0, permutation))
        if fc1.bias is not None:
            fc1.bias.copy_(fc1.bias.index_select(0, permutation))
        fc2.weight.copy_(fc2.weight.index_select(1, permutation))

        if hasattr(fc1, "_deploy_qweight"):
            fc1._deploy_qweight.copy_(
                fc1._deploy_qweight.index_select(0, permutation)
            )
        if hasattr(fc1, "_deploy_weight_scale"):
            scale = fc1._deploy_weight_scale
            if scale.numel() == hidden_features:
                scale.copy_(scale.index_select(0, permutation))
            elif scale.numel() != 1:
                raise ValueError("FC1 deploy weight scale is neither scalar nor per-output")
        if hasattr(fc2, "_deploy_qweight"):
            fc2._deploy_qweight.copy_(
                fc2._deploy_qweight.index_select(1, permutation)
            )


def activity_sort_permutation(profile: torch.Tensor) -> torch.Tensor:
    """Cluster low-activity channels using a fixed, exact channel permutation."""

    if profile.ndim < 2:
        raise ValueError("profile must contain observations and channels")
    channels = profile.shape[-1]
    counts = profile.reshape(-1, channels).ne(0).sum(dim=0)
    return torch.argsort(counts, stable=True)


def signature_sort_permutation(context_activity: torch.Tensor) -> torch.Tensor:
    """Cluster channels with similar active-context bit signatures.

    ``context_activity`` is typically ``[timestep * M16_group, K]``.  Sorting
    packed signatures is deterministic and changes only the channel order.
    """

    if context_activity.ndim != 2:
        raise ValueError("context_activity must have shape [contexts, channels]")
    signatures = np.ascontiguousarray(np.packbits(
        context_activity.detach().to(device="cpu", dtype=torch.uint8).numpy().T,
        axis=1,
        bitorder="little",
    ))
    # numpy.void makes each packed row one fixed-width lexicographic key.
    keys = signatures.view(np.dtype((np.void, signatures.shape[1]))).reshape(-1)
    order = np.argsort(keys, kind="stable")
    return torch.from_numpy(order.astype(np.int64, copy=False)).to(
        context_activity.device
    )
