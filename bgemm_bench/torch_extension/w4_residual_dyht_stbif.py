"""Strict one-timestep W4 residual, Delta-DyHT, ST-BIF, and A2 producer.

The prototype targets the ViT residual boundary immediately after an W4
projection (attention projection or MLP FC2).  One invocation consumes one
packed activation delta and one dense residual delta, writes the resulting
dense residual for the later skip connection, advances exactly one Delta-DyHT
and FP32 ST-BIF state transition, and emits fragment-major P/N planes.

No invocation observes or combines another timestep.  Bias realization remains
an explicit caller decision: pass the current step's bias for ``timestep < 2``
and ``None`` afterwards.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Optional, Tuple

import torch

from .native_bgemm import PackedA2, _round_up
from .native_w4_bgemm import PackedW4


_HERE = Path(__file__).resolve().parent
_SOURCE_DIR = _HERE.parent / "src"
_EXTENSION_NAME = "binary_neuron_w4_residual_dyht_stbif_v1"
_OUT_FEATURES = 768


@dataclass
class W4ResidualDyHTSTBIFState:
    """Persistent logical state for one strict single-step producer."""

    cumulative_input: torch.Tensor
    previous_output: torch.Tensor
    voltage: torch.Tensor
    tracer: torch.Tensor
    current_step: int = 0

    @classmethod
    def create(
        cls, residual_like: torch.Tensor
    ) -> "W4ResidualDyHTSTBIFState":
        _validate_residual(residual_like)
        return cls(
            cumulative_input=torch.empty_like(residual_like),
            previous_output=torch.empty_like(residual_like),
            voltage=torch.full_like(residual_like, 0.5),
            tracer=torch.zeros_like(residual_like),
        )

    def reset_(self, *, eager: bool = False) -> None:
        """Reset logically; the first call overwrites every state element."""

        if eager:
            self.cumulative_input.zero_()
            self.previous_output.zero_()
            self.voltage.fill_(0.5)
            self.tracer.zero_()
        self.current_step = 0


@dataclass(frozen=True)
class W4ResidualDyHTSTBIFWorkspace:
    """Fixed-address dense residual and padded P/N output storage."""

    residual_output: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    coarse_flags: torch.Tensor
    fine_flags: torch.Tensor
    positive_fine_flags: torch.Tensor
    negative_fine_flags: torch.Tensor
    tile_list: torch.Tensor
    tile_count: torch.Tensor
    output_shape: Tuple[int, int, int]
    rows: int
    padded_rows: int
    padded_features: int

    @classmethod
    def create(
        cls, residual_like: torch.Tensor
    ) -> "W4ResidualDyHTSTBIFWorkspace":
        _validate_residual(residual_like)
        output_shape = tuple(map(int, residual_like.shape))
        rows = math.prod(output_shape[:-1])
        padded_rows = _round_up(rows, 128)
        padded_features = _round_up(output_shape[-1], 512)
        coarse_shape = (padded_rows // 128, padded_features // 512)
        fine_shape = (padded_rows // 16, padded_features // 256)
        device = residual_like.device
        int_options = {"dtype": torch.int32, "device": device}
        byte_options = {"dtype": torch.uint8, "device": device}
        k_tiles = coarse_shape[1]
        tile_row = torch.arange(k_tiles, **int_options)
        return cls(
            residual_output=torch.empty_like(residual_like),
            positive=torch.empty(
                padded_rows * (padded_features // 32), **int_options
            ),
            negative=torch.empty(
                padded_rows * (padded_features // 32), **int_options
            ),
            # Conservative all-active metadata is exact for dense consumers and
            # safe for every sparse consumer; P/N still carries the exact zeros.
            coarse_flags=torch.ones(coarse_shape, **byte_options),
            fine_flags=torch.ones(fine_shape, **byte_options),
            positive_fine_flags=torch.ones(fine_shape, **byte_options),
            negative_fine_flags=torch.ones(fine_shape, **byte_options),
            tile_list=tile_row.expand(*coarse_shape).contiguous(),
            tile_count=torch.full(
                (coarse_shape[0],), k_tiles, **int_options
            ),
            output_shape=output_shape,
            rows=rows,
            padded_rows=padded_rows,
            padded_features=padded_features,
        )

    def packed(self, activation_scale: float) -> PackedA2:
        return PackedA2(
            positive=self.positive,
            negative=self.negative,
            coarse_flags=self.coarse_flags,
            fine_flags=self.fine_flags,
            positive_fine_flags=self.positive_fine_flags,
            negative_fine_flags=self.negative_fine_flags,
            tile_list=self.tile_list,
            tile_count=self.tile_count,
            input_shape=self.output_shape,
            rows=self.rows,
            in_features=self.output_shape[-1],
            padded_rows=self.padded_rows,
            padded_in_features=self.padded_features,
            activation_scale=float(activation_scale),
        )


@dataclass(frozen=True)
class W4ResidualDyHTSTBIFResult:
    residual_output: torch.Tensor
    packed: PackedA2


@functools.lru_cache(maxsize=1)
def load_w4_residual_dyht_stbif_extension(
    *, verbose: bool | None = None
):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the W4 residual prototype")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "w4_residual_dyht_stbif.cpp"),
            str(_HERE / "w4_residual_dyht_stbif_kernel.cu"),
        ],
        extra_include_paths=[str(_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
        with_cuda=True,
        verbose=verbose,
    )


def _validate_residual(residual: torch.Tensor) -> None:
    if (
        residual.ndim != 3
        or int(residual.shape[0]) != 1
        or int(residual.shape[-1]) != _OUT_FEATURES
    ):
        raise ValueError(
            "the projection prototype requires residual shape [1,N,768]"
        )
    if residual.dtype != torch.float32:
        raise TypeError(f"residual must be float32, got {residual.dtype}")
    if not residual.is_cuda:
        raise ValueError("residual must be CUDA")
    if not residual.is_contiguous():
        raise ValueError("residual must be contiguous")


def _checked_float32(value: Real, name: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a Python real number")
    converted = float(value)
    if (
        not math.isfinite(converted)
        or (positive and converted <= 0.0)
        or abs(converted) > float(torch.finfo(torch.float32).max)
    ):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier} and representable as float32")
    return converted


def _validate_cuda_float_parameter(
    tensor: torch.Tensor,
    *,
    name: str,
    elements: int,
    device: torch.device,
) -> torch.Tensor:
    if (
        tensor.dtype != torch.float32
        or not tensor.is_cuda
        or tensor.device != device
        or tensor.numel() != elements
        or not tensor.is_contiguous()
    ):
        raise TypeError(
            f"{name} must be contiguous CUDA float32 with {elements} "
            "element(s) on the activation device"
        )
    return tensor.view(-1)


def _validate_activation_and_weight(
    activation: PackedA2, packed_weight: PackedW4
) -> None:
    if not isinstance(activation, PackedA2):
        raise TypeError(
            f"activation must be PackedA2, got {type(activation).__name__}"
        )
    if not isinstance(packed_weight, PackedW4):
        raise TypeError(
            f"packed_weight must be PackedW4, got {type(packed_weight).__name__}"
        )
    if (
        len(activation.input_shape) != 3
        or activation.input_shape[0] != 1
        or activation.in_features != packed_weight.in_features
        or activation.rows != math.prod(activation.input_shape[:-1])
    ):
        raise ValueError("packed activation shape does not match the W4 input")
    if packed_weight.out_features != _OUT_FEATURES:
        raise ValueError("the projection prototype requires 768 output features")
    if activation.padded_rows != _round_up(activation.rows, 128):
        raise ValueError("packed activation row padding is inconsistent")
    if activation.padded_in_features != _round_up(
        packed_weight.in_features, 512
    ):
        raise ValueError("packed activation K padding is inconsistent")
    expected_activation_words = (
        activation.padded_rows * (activation.padded_in_features // 32)
    )
    expected_weight_words = (
        packed_weight.padded_out_features
        * (packed_weight.padded_in_features // 32)
    )
    for name, tensor in (
        ("activation.positive", activation.positive),
        ("activation.negative", activation.negative),
    ):
        if (
            tensor.dtype != torch.int32
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != packed_weight.device
            or tensor.numel() != expected_activation_words
        ):
            raise ValueError(f"{name} storage is inconsistent")
    if (
        packed_weight.data.dtype != torch.int32
        or not packed_weight.data.is_cuda
        or not packed_weight.data.is_contiguous()
        or tuple(packed_weight.data.shape) != (4, expected_weight_words)
    ):
        raise ValueError("packed W4 storage is inconsistent")


def w4_residual_dyht_stbif_step(
    activation: PackedA2,
    packed_weight: PackedW4,
    weight_scale: torch.Tensor,
    residual_delta: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    state: W4ResidualDyHTSTBIFState,
    workspace: W4ResidualDyHTSTBIFWorkspace,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
    bias: Optional[torch.Tensor] = None,
) -> W4ResidualDyHTSTBIFResult:
    """Advance one projection-residual-normalization timestep.

    The recurrent transition count is exactly one.  ``activation`` and
    ``residual_delta`` must both represent the same current timestep.
    """

    _validate_activation_and_weight(activation, packed_weight)
    _validate_residual(residual_delta)
    expected_shape = (*activation.input_shape[:-1], _OUT_FEATURES)
    if tuple(residual_delta.shape) != expected_shape:
        raise ValueError("residual shape does not match the W4 output")
    device = activation.device
    if residual_delta.device != device:
        raise ValueError("residual and packed activation must share a device")
    activation_scale = _checked_float32(
        activation.activation_scale, "activation_scale", positive=False
    )
    if activation_scale < 0.0:
        raise ValueError("activation_scale must be nonnegative")
    threshold = _checked_float32(threshold, "threshold", positive=True)
    if (
        isinstance(qmin, bool)
        or isinstance(qmax, bool)
        or not isinstance(qmin, int)
        or not isinstance(qmax, int)
    ):
        raise TypeError("qmin and qmax must be Python integers")
    if qmin > 0 or qmax < 0 or qmin > qmax:
        raise ValueError("qmin/qmax must straddle zero")

    weight_scale = _validate_cuda_float_parameter(
        weight_scale,
        name="weight_scale",
        elements=_OUT_FEATURES,
        device=device,
    )
    alpha = _validate_cuda_float_parameter(
        alpha, name="alpha", elements=_OUT_FEATURES, device=device
    )
    beta = _validate_cuda_float_parameter(
        beta, name="beta", elements=_OUT_FEATURES, device=device
    )
    gamma = _validate_cuda_float_parameter(
        gamma, name="gamma", elements=1, device=device
    )
    if bias is not None:
        bias = _validate_cuda_float_parameter(
            bias, name="bias", elements=_OUT_FEATURES, device=device
        )

    if not isinstance(state, W4ResidualDyHTSTBIFState):
        raise TypeError(
            "state must be W4ResidualDyHTSTBIFState, got "
            f"{type(state).__name__}"
        )
    if (
        isinstance(state.current_step, bool)
        or not isinstance(state.current_step, int)
        or state.current_step < 0
    ):
        raise ValueError("state.current_step must be a nonnegative integer")
    for name, tensor in (
        ("cumulative_input", state.cumulative_input),
        ("previous_output", state.previous_output),
        ("voltage", state.voltage),
        ("tracer", state.tracer),
    ):
        if (
            tensor.dtype != torch.float32
            or tuple(tensor.shape) != expected_shape
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            raise ValueError(
                f"state.{name} must be contiguous CUDA float32 with "
                f"shape {expected_shape}"
            )
    if not isinstance(workspace, W4ResidualDyHTSTBIFWorkspace):
        raise TypeError(
            "workspace must be W4ResidualDyHTSTBIFWorkspace, got "
            f"{type(workspace).__name__}"
        )
    expected_padded_rows = _round_up(activation.rows, 128)
    expected_padded_features = _round_up(_OUT_FEATURES, 512)
    expected_words = expected_padded_rows * (expected_padded_features // 32)
    if (
        workspace.output_shape != expected_shape
        or workspace.rows != activation.rows
        or workspace.padded_rows != expected_padded_rows
        or workspace.padded_features != expected_padded_features
        or tuple(workspace.residual_output.shape) != expected_shape
    ):
        raise ValueError("workspace metadata does not match the operator output")
    for name, tensor in (
        ("positive", workspace.positive),
        ("negative", workspace.negative),
    ):
        if (
            tensor.dtype != torch.int32
            or tensor.numel() != expected_words
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            raise ValueError(f"workspace.{name} storage is inconsistent")

    load_w4_residual_dyht_stbif_extension().step_out(
        activation.positive,
        activation.negative,
        packed_weight.data,
        weight_scale,
        bias,
        residual_delta,
        alpha,
        beta,
        gamma,
        workspace.residual_output,
        state.cumulative_input,
        state.previous_output,
        state.voltage,
        state.tracer,
        workspace.positive,
        workspace.negative,
        activation_scale,
        activation.rows,
        activation.in_features,
        _OUT_FEATURES,
        threshold,
        qmin,
        qmax,
        state.current_step == 0,
    )
    state.current_step += 1
    return W4ResidualDyHTSTBIFResult(
        residual_output=workspace.residual_output,
        packed=workspace.packed(threshold),
    )
