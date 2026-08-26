"""Strict single-timestep Delta-DyHT, ST-BIF, and A2 pack fusion.

This prototype fuses the pointwise block-normalization path into the existing
fragment producer contract. It never reads a future timestep: each invocation
applies exactly one input delta and performs one externally visible recurrent
state transition.

For finite FP32 inputs and parameters, the CUDA kernel explicitly rounds every
DyHT arithmetic operation instead of contracting ``alpha * x + beta`` into an
FMA. This preserves the eager operation order:

``cumulative += delta; hardtanh(alpha * cumulative + beta) * gamma; diff``.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .stbif_pack import (
    STBIFPackWorkspace,
    STBIFStepResult,
)


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_dyht_stbif_pack_producer_v3"


@dataclass
class DyHTSTBIFPackState:
    """Persistent state for one Delta-DyHT + ST-BIF producer."""

    cumulative_input: torch.Tensor
    voltage: torch.Tensor
    tracer: torch.Tensor
    current_step: int = 0

    @classmethod
    def create(cls, input_like: torch.Tensor) -> "DyHTSTBIFPackState":
        _validate_input(input_like)
        return cls(
            cumulative_input=torch.empty_like(input_like),
            voltage=torch.full_like(input_like, 0.5),
            tracer=torch.zeros_like(input_like, dtype=torch.int8),
        )

    def reset_(self, *, eager: bool = False) -> None:
        """Reset logically; timestep zero overwrites every persistent element."""

        if eager:
            self.cumulative_input.zero_()
            self.voltage.fill_(0.5)
            self.tracer.zero_()
        self.current_step = 0


@dataclass
class DyHTEndpointSTBIFPackState:
    """Minimal recurrent state for the canonical S7 endpoint producer."""

    cumulative_input: torch.Tensor
    tracer: torch.Tensor
    current_step: int = 0

    @classmethod
    def create(cls, input_like: torch.Tensor) -> "DyHTEndpointSTBIFPackState":
        _validate_input(input_like)
        return cls(
            cumulative_input=torch.empty_like(input_like),
            tracer=torch.empty_like(input_like, dtype=torch.int8),
        )

    def reset_(self, *, eager: bool = False) -> None:
        """Reset logically; timestep zero overwrites every persistent element."""

        if eager:
            self.cumulative_input.zero_()
            self.tracer.zero_()
        self.current_step = 0


@functools.lru_cache(maxsize=1)
def load_dyht_stbif_pack_extension(*, verbose: bool | None = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fused Delta-DyHT producer")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "dyht_stbif_pack.cpp"),
            str(_HERE / "dyht_stbif_pack_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def _validate_input(input_delta: torch.Tensor) -> None:
    if input_delta.ndim != 3 or input_delta.shape[-1] <= 0:
        raise ValueError(
            "strict single-step input_delta must have shape [B,N,C]"
        )
    if input_delta.dtype not in (torch.float32, torch.float16):
        raise TypeError(
            f"input_delta must be float32 or float16, got {input_delta.dtype}"
        )
    if not input_delta.is_cuda:
        raise ValueError("input_delta must be CUDA")
    if not input_delta.is_contiguous():
        raise ValueError("the identity-layout prototype requires contiguous input")


def _validate_parameter(
    parameter: torch.Tensor,
    *,
    name: str,
    elements: int,
    input_delta: torch.Tensor,
) -> None:
    if (
        parameter.dtype != input_delta.dtype
        or not parameter.is_cuda
        or not parameter.is_contiguous()
        or parameter.device != input_delta.device
        or parameter.numel() != elements
    ):
        raise TypeError(
            f"{name} must be contiguous CUDA {input_delta.dtype} with "
            f"{elements} element(s) on the input device"
        )


def _validate_state_and_workspace(
    input_delta: torch.Tensor,
    state: DyHTSTBIFPackState,
    workspace: STBIFPackWorkspace,
) -> None:
    if not isinstance(state, DyHTSTBIFPackState):
        raise TypeError(
            f"state must be DyHTSTBIFPackState, got {type(state).__name__}"
        )
    if not isinstance(workspace, STBIFPackWorkspace):
        raise TypeError(
            f"workspace must be STBIFPackWorkspace, got {type(workspace).__name__}"
        )
    shape = tuple(map(int, input_delta.shape))
    if workspace.input_shape != shape or workspace.output_layout != "identity":
        raise ValueError("workspace must match input_delta in identity layout")
    for name, tensor in (
        ("cumulative_input", state.cumulative_input),
        ("voltage", state.voltage),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != input_delta.dtype
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != input_delta.device
        ):
            raise TypeError(
                f"{name} must be contiguous CUDA {input_delta.dtype} "
                "matching input_delta"
            )
    if (
        tuple(state.tracer.shape) != shape
        or state.tracer.dtype != torch.int8
        or not state.tracer.is_cuda
        or not state.tracer.is_contiguous()
        or state.tracer.device != input_delta.device
    ):
        raise TypeError("tracer must be contiguous CUDA int8 matching input_delta")


def _validate_endpoint_state_and_workspace(
    input_delta: torch.Tensor,
    state: DyHTEndpointSTBIFPackState,
    workspace: STBIFPackWorkspace,
) -> None:
    if not isinstance(state, DyHTEndpointSTBIFPackState):
        raise TypeError(
            "state must be DyHTEndpointSTBIFPackState, "
            f"got {type(state).__name__}"
        )
    if not isinstance(workspace, STBIFPackWorkspace):
        raise TypeError(
            f"workspace must be STBIFPackWorkspace, got {type(workspace).__name__}"
        )
    shape = tuple(map(int, input_delta.shape))
    if workspace.input_shape != shape or workspace.output_layout != "identity":
        raise ValueError("workspace must match input_delta in identity layout")
    cumulative = state.cumulative_input
    if (
        tuple(cumulative.shape) != shape
        or cumulative.dtype != input_delta.dtype
        or not cumulative.is_cuda
        or not cumulative.is_contiguous()
        or cumulative.device != input_delta.device
    ):
        raise TypeError(
            "cumulative_input must be contiguous CUDA "
            f"{input_delta.dtype} matching input_delta"
        )
    if (
        tuple(state.tracer.shape) != shape
        or state.tracer.dtype != torch.int8
        or not state.tracer.is_cuda
        or not state.tracer.is_contiguous()
        or state.tracer.device != input_delta.device
    ):
        raise TypeError("tracer must be contiguous CUDA int8 matching input_delta")


def dyht_stbif_pack_step(
    input_delta: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    state: DyHTSTBIFPackState,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
    workspace: STBIFPackWorkspace | None = None,
    emit_dense: bool = True,
    emit_fine: bool = True,
    build_coarse: bool = True,
    residual_in: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> STBIFStepResult:
    """Advance exactly one Delta-DyHT and ST-BIF timestep.

    ``alpha`` and ``beta`` have one entry per last-dimension channel; ``gamma``
    is scalar, matching the checkpoint DyHT module. The output planes use the
    same fragment-major layout and metadata contract as :mod:`stbif_pack`.
    """

    _validate_input(input_delta)
    columns = int(input_delta.shape[-1])
    _validate_parameter(
        alpha, name="alpha", elements=columns, input_delta=input_delta
    )
    _validate_parameter(
        beta, name="beta", elements=columns, input_delta=input_delta
    )
    _validate_parameter(
        gamma, name="gamma", elements=1, input_delta=input_delta
    )
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not isinstance(qmin, int) or not isinstance(qmax, int):
        raise TypeError("qmin and qmax must be Python integers")
    if qmin > 0 or qmax < 0 or qmin > qmax:
        raise ValueError("qmin/qmax must straddle zero")
    if qmin < -128 or qmax > 127:
        raise ValueError("qmin/qmax must fit the persistent int8 tracer")
    if build_coarse and not emit_fine:
        raise ValueError("build_coarse requires emit_fine=True")
    if workspace is None:
        workspace = STBIFPackWorkspace.create(
            input_delta, output_layout="identity"
        )
    _validate_state_and_workspace(input_delta, state, workspace)

    if (residual_in is None) != (residual_out is None):
        raise ValueError("residual_in and residual_out must be provided together")
    load_dyht_stbif_pack_extension().step_out(
        input_delta,
        residual_in,
        residual_out,
        alpha,
        beta,
        gamma,
        state.cumulative_input,
        state.voltage,
        state.tracer,
        workspace.spike,
        workspace.positive,
        workspace.negative,
        workspace.coarse_flags,
        workspace.fine_flags,
        workspace.positive_fine_flags,
        workspace.negative_fine_flags,
        workspace.tile_list,
        workspace.tile_count,
        float(threshold),
        qmin,
        qmax,
        state.current_step == 0,
        bool(emit_dense),
        bool(emit_fine),
        bool(build_coarse),
    )
    state.current_step += 1
    return STBIFStepResult(
        spike=workspace.spike,
        packed=workspace.packed(float(threshold)),
    )


def dyht_endpoint_stbif_pack_step(
    input_delta: torch.Tensor,
    scale_over_threshold: torch.Tensor,
    endpoint_bias: torch.Tensor,
    state: DyHTEndpointSTBIFPackState,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
    workspace: STBIFPackWorkspace | None = None,
    emit_dense: bool = True,
    emit_fine: bool = True,
    build_coarse: bool = True,
    residual_in: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> STBIFStepResult:
    """Advance the canonical S7 DyHT/ST-BIF endpoint recurrence.

    ``endpoint_bias[t]`` already contains the prefire offset and the prefix
    sum of all load-time allocated currents, normalized by the threshold.
    The CUDA producer therefore needs only cumulative input and the integer
    tracer; it never materializes a DyHT delta or a floating voltage tensor.
    """

    _validate_input(input_delta)
    columns = int(input_delta.shape[-1])
    _validate_parameter(
        scale_over_threshold,
        name="scale_over_threshold",
        elements=columns,
        input_delta=input_delta,
    )
    if (
        endpoint_bias.ndim != 2
        or endpoint_bias.shape[1] != columns
        or endpoint_bias.dtype != input_delta.dtype
        or not endpoint_bias.is_cuda
        or not endpoint_bias.is_contiguous()
        or endpoint_bias.device != input_delta.device
    ):
        raise TypeError(
            "endpoint_bias must be contiguous CUDA "
            f"{input_delta.dtype} [T,{columns}] on the input device"
        )
    if state.current_step >= endpoint_bias.shape[0]:
        raise ValueError(
            f"endpoint table has {endpoint_bias.shape[0]} steps, "
            f"but state requested step {state.current_step}"
        )
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not isinstance(qmin, int) or not isinstance(qmax, int):
        raise TypeError("qmin and qmax must be Python integers")
    if qmin > 0 or qmax < 0 or qmin > qmax:
        raise ValueError("qmin/qmax must straddle zero")
    if qmin < -128 or qmax > 127:
        raise ValueError("qmin/qmax must fit the persistent int8 tracer")
    if build_coarse and not emit_fine:
        raise ValueError("build_coarse requires emit_fine=True")
    if workspace is None:
        workspace = STBIFPackWorkspace.create(
            input_delta, output_layout="identity"
        )
    _validate_endpoint_state_and_workspace(input_delta, state, workspace)
    if (residual_in is None) != (residual_out is None):
        raise ValueError("residual_in and residual_out must be provided together")

    load_dyht_stbif_pack_extension().endpoint_step_out(
        input_delta,
        residual_in,
        residual_out,
        scale_over_threshold,
        endpoint_bias[state.current_step],
        state.cumulative_input,
        state.tracer,
        workspace.spike,
        workspace.positive,
        workspace.negative,
        workspace.coarse_flags,
        workspace.fine_flags,
        workspace.positive_fine_flags,
        workspace.negative_fine_flags,
        workspace.tile_list,
        workspace.tile_count,
        float(threshold),
        qmin,
        qmax,
        state.current_step == 0,
        bool(emit_dense),
        bool(emit_fine),
        bool(build_coarse),
    )
    state.current_step += 1
    return STBIFStepResult(
        spike=workspace.spike,
        packed=workspace.packed(float(threshold)),
    )


def dyht_endpoint_residual_mean_stbif_step(
    residual: torch.Tensor,
    branch: torch.Tensor,
    scale_over_threshold: torch.Tensor,
    endpoint_bias: torch.Tensor,
    state: DyHTEndpointSTBIFPackState,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
    workspace: STBIFPackWorkspace,
) -> torch.Tensor:
    """Fuse the final FP16 residual add, non-CLS mean, and S7 endpoint.

    The persistent recurrence and dense spike have shape ``[B,1,C]`` while
    ``residual`` and ``branch`` retain the full ``[B,N,C]`` token stream.
    """

    _validate_input(residual)
    if (
        branch.shape != residual.shape
        or branch.dtype != residual.dtype
        or branch.device != residual.device
        or not branch.is_cuda
        or not branch.is_contiguous()
    ):
        raise TypeError("branch must be contiguous and match residual")
    if residual.dtype != torch.float16:
        raise TypeError("S7.3 residual-mean endpoint requires float16")
    if residual.shape[1] <= 1:
        raise ValueError("S7.3 residual-mean endpoint requires a CLS token")
    columns = int(residual.shape[-1])
    _validate_parameter(
        scale_over_threshold,
        name="scale_over_threshold",
        elements=columns,
        input_delta=residual,
    )
    _validate_parameter(
        endpoint_bias,
        name="endpoint_bias",
        elements=columns,
        input_delta=residual,
    )
    pooled_shape = (int(residual.shape[0]), 1, columns)
    if workspace.input_shape != pooled_shape or workspace.output_layout != "identity":
        raise ValueError("workspace must have pooled [B,1,C] identity layout")
    _validate_endpoint_state_and_workspace(workspace.spike, state, workspace)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if qmin > 0 or qmax < 0 or qmin > qmax or qmin < -128 or qmax > 127:
        raise ValueError("qmin/qmax must straddle zero and fit int8")
    if state.current_step >= 1 << 31:
        raise OverflowError("endpoint state timestep exceeds int32")

    load_dyht_stbif_pack_extension().endpoint_residual_mean_step_out(
        residual,
        branch,
        scale_over_threshold,
        endpoint_bias,
        state.cumulative_input,
        state.tracer,
        workspace.spike,
        float(threshold),
        qmin,
        qmax,
        state.current_step == 0,
    )
    state.current_step += 1
    return workspace.spike.reshape(int(residual.shape[0]), columns)
