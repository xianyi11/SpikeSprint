"""Single-step Q/K/V ST-BIF CUDA producer."""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

import torch

if TYPE_CHECKING:
    from .native_bgemm import PackedA2
    from .native_w4_bgemm import PackedW4


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_native_qkv_stbif"


@dataclass(frozen=True)
class QKVSTBIFConfig:
    thresholds: tuple[float, float, float]
    maxima: tuple[int, int, int] = (2, 2, 2)
    minima: tuple[int, int, int] = (-2, -2, -2)
    prefire: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if len(self.thresholds) != 3 or any(
            not math.isfinite(value) or value <= 0.0 for value in self.thresholds
        ):
            raise ValueError("three finite positive Q/K/V thresholds are required")
        if len(self.maxima) != 3 or len(self.minima) != 3:
            raise ValueError("three Q/K/V tracer maxima and minima are required")
        if any(not isinstance(value, int) or not -128 <= value <= 127 for value in (*self.maxima, *self.minima)):
            raise ValueError("Q/K/V tracer bounds must be int8 values")
        if any(lo > hi for lo, hi in zip(self.minima, self.maxima)):
            raise ValueError("Q/K/V tracer minima must not exceed maxima")
        if len(self.prefire) != 3 or any(not math.isfinite(value) for value in self.prefire):
            raise ValueError("three finite Q/K/V prefire values are required")


@dataclass
class QKVSTBIFState:
    voltage: torch.Tensor
    tracer: torch.Tensor
    code_bundle: torch.Tensor
    cumulative_bundle: torch.Tensor
    batch: int
    heads: int
    tokens: int
    head_dim: int
    config: QKVSTBIFConfig
    # Q is row-major; K and V are flattened m16n8k64 fragment-major operands.
    cumulative_qk_s4: torch.Tensor | None = None
    cumulative_v_s4_t: torch.Tensor | None = None
    timestep: int = 0


@dataclass(frozen=True)
class QKVSTBIFResult:
    q_codes: torch.Tensor
    k_codes: torch.Tensor
    v_codes: torch.Tensor
    code_bundle: torch.Tensor
    cumulative_bundle: torch.Tensor
    cumulative_qk_s4: torch.Tensor | None = None
    cumulative_v_s4_t: torch.Tensor | None = None


def _triple(values: Sequence[float | int], caster):
    converted = tuple(caster(value) for value in values)
    if len(converted) != 3:
        raise ValueError("expected exactly three Q/K/V values")
    return converted


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def make_qkv_stbif_config(
    thresholds: Sequence[float],
    maxima: Sequence[int] = (2, 2, 2),
    minima: Sequence[int] = (-2, -2, -2),
    prefire: Sequence[float] = (0.0, 0.0, 0.0),
) -> QKVSTBIFConfig:
    return QKVSTBIFConfig(
        thresholds=_triple(thresholds, float),
        maxima=_triple(maxima, int),
        minima=_triple(minima, int),
        prefire=_triple(prefire, float),
    )


@functools.lru_cache(maxsize=1)
def load_native_qkv_stbif_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build native QKV ST-BIF")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "native_qkv_stbif.cpp"),
            str(_HERE / "native_qkv_stbif_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def native_qkv_stbif_available(*, build: bool = False) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        if build:
            load_native_qkv_stbif_extension()
    except (OSError, RuntimeError):
        return False
    return True


def empty_qkv_stbif_state(
    batch: int,
    heads: int,
    tokens: int,
    head_dim: int,
    config: QKVSTBIFConfig,
    *,
    device: torch.device | str | None = None,
    allocate_s4: bool | None = None,
) -> QKVSTBIFState:
    if any(value <= 0 for value in (batch, heads, tokens, head_dim)):
        raise ValueError("B/H/N/D dimensions must be positive")
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("native QKV ST-BIF state must be on CUDA")
    shape = (3, batch * heads, tokens, head_dim)
    padded_tokens = ((tokens + 15) // 16) * 16
    attention_k_padded = ((tokens + 63) // 64) * 64
    if allocate_s4 is None:
        s10_3_int4 = _env_flag("BGEMM_S10_3_AA_INT4")
    elif not isinstance(allocate_s4, bool):
        raise TypeError("allocate_s4 must be a bool or None")
    else:
        s10_3_int4 = allocate_s4
    if s10_3_int4:
        if batch != 1 or head_dim != 64 or tokens not in {197, 1601, 3061}:
            raise ValueError(
                "S10.3 packed QKV state requires batch=1, head_dim=64, "
                "and ViT-B tokens in {197,1601,3061}"
            )
        if any(
            bound < -8 or bound > 7
            for bound in (*config.maxima, *config.minima)
        ):
            raise ValueError(
                "S10.3 signed-INT4 Q/K/V state requires tracer bounds in [-8,7]"
            )
    variant = os.environ.get("BGEMM_SNN_OPT_VARIANT", "S1").upper()
    if variant not in {
        "S1", "S2", "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1",
        "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3",
    }:
        raise ValueError(
            "BGEMM_SNN_OPT_VARIANT must be S1, S2, S3, S4, S4.3, S5, "
            "S6, S7, S7.1, S7.2, S7.3, S7.4, S7.5, S8, S8.1, or S8.3, "
            f"got {variant!r}"
        )
    voltage_dtype = (
        torch.float16
        if variant in {
            "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
            "S8.1", "S8.3",
        }
        else torch.float32
    )
    state = QKVSTBIFState(
        voltage=torch.empty(shape, dtype=voltage_dtype, device=device),
        tracer=torch.empty(shape, dtype=torch.int8, device=device),
        code_bundle=torch.empty(shape, dtype=torch.int8, device=device),
        cumulative_bundle=torch.empty(
            (3, batch * heads, padded_tokens, head_dim),
            dtype=torch.int8,
            device=device,
        ),
        batch=batch,
        heads=heads,
        tokens=tokens,
        head_dim=head_dim,
        config=config,
        cumulative_qk_s4=(
            torch.empty(
                (2, batch * heads, padded_tokens, head_dim // 2),
                dtype=torch.uint8,
                device=device,
            )
            if s10_3_int4
            else None
        ),
        cumulative_v_s4_t=(
            torch.empty(
                (batch * heads, head_dim, attention_k_padded // 2),
                dtype=torch.uint8,
                device=device,
            )
            if s10_3_int4
            else None
        ),
    )
    reset_qkv_stbif_state_(state)
    return state


def reset_qkv_stbif_state_(state: QKVSTBIFState) -> None:
    load_native_qkv_stbif_extension().reset_(
        state.voltage,
        state.tracer,
        *state.config.prefire,
    )
    state.timestep = 0


def qkv_stbif_step_(
    qkv: torch.Tensor, state: QKVSTBIFState, *, emit_aux: bool = True
) -> QKVSTBIFResult:
    if qkv.dtype not in (torch.float32, torch.float16) or not qkv.is_cuda:
        raise TypeError("qkv must be a CUDA float32 or float16 tensor")
    if not qkv.is_contiguous():
        raise ValueError("qkv must be contiguous")
    flat_width = 3 * state.heads * state.head_dim
    expected_flat = (state.batch, state.tokens, flat_width)
    expected_5d = (
        state.batch,
        state.tokens,
        3,
        state.heads,
        state.head_dim,
    )
    if tuple(qkv.shape) not in (expected_flat, expected_5d):
        raise ValueError(
            f"qkv must have shape {expected_flat} or {expected_5d}; got {tuple(qkv.shape)}"
        )
    if qkv.device != state.voltage.device:
        raise ValueError("qkv and state must share one CUDA device")
    if qkv.dtype != state.voltage.dtype:
        raise TypeError("qkv and voltage must use the same floating-point dtype")
    config = state.config
    load_native_qkv_stbif_extension().step_out_(
        qkv,
        state.voltage,
        state.tracer,
        state.code_bundle,
        state.cumulative_bundle,
        state.batch,
        state.heads,
        state.tokens,
        state.head_dim,
        *config.thresholds,
        *config.maxima,
        *config.minima,
        *config.prefire,
        state.timestep == 0,
        bool(emit_aux),
    )
    state.timestep += 1
    bundle = state.code_bundle
    q_codes, k_codes, v_codes = bundle.unbind(0)
    return QKVSTBIFResult(
        q_codes,
        k_codes,
        v_codes,
        bundle,
        state.cumulative_bundle,
    )


def w4a2_qkv_stbif_step_(
    activation: "PackedA2",
    packed_weight: "PackedW4",
    weight_scale: torch.Tensor,
    state: QKVSTBIFState,
    bias: torch.Tensor | None = None,
    *,
    validate_packed: bool = True,
    emit_aux: bool = True,
    s10_qkv_tail: bool | None = None,
    s10_3_aa_int4: bool | None = None,
) -> QKVSTBIFResult:
    """Run one W4A2 QKV linear and exactly one three-route ST-BIF step.

    The fused path is specialized for batch-one ViT-B attention with
    ``head_dim=64``. It writes the existing fixed-address cumulative bundle
    without materializing a dense QKV output. ``emit_aux=False`` also elides
    the dead per-step code and unpadded tracer stores used only by validation.
    """

    from .native_bgemm import load_native_extension
    from .native_w4_bgemm import (
        _check_packed_activation,
        _check_scale_bias,
    )

    if s10_qkv_tail is None:
        values = {
            "BGEMM_S10_FUSED_STBIF_VEC4": os.environ.get(
                "BGEMM_S10_FUSED_STBIF_VEC4", "0"
            ),
            "BGEMM_S10_QKV_TAIL": os.environ.get("BGEMM_S10_QKV_TAIL", "0"),
        }
        for name, value in values.items():
            if value not in {"0", "1"}:
                raise ValueError(f"{name} must be 0 or 1, got {value!r}")
        s10_qkv_tail = any(value == "1" for value in values.values())

    if s10_3_aa_int4 is None:
        s10_3_int4 = _env_flag("BGEMM_S10_3_AA_INT4")
    elif not isinstance(s10_3_aa_int4, bool):
        raise TypeError("s10_3_aa_int4 must be a bool or None")
    else:
        s10_3_int4 = s10_3_aa_int4
    if s10_3_int4:
        if emit_aux:
            raise ValueError("S10.3 packed QKV producer requires emit_aux=False")
        if not s10_qkv_tail:
            raise ValueError("S10.3 packed QKV producer requires the S10 QKV tail")

    if not isinstance(state, QKVSTBIFState):
        raise TypeError(
            f"state must be QKVSTBIFState, got {type(state).__name__}"
        )
    if (
        isinstance(state.timestep, bool)
        or not isinstance(state.timestep, int)
        or state.timestep < 0
    ):
        raise ValueError("state.timestep must be a nonnegative Python integer")
    if state.batch != 1 or state.head_dim != 64:
        raise ValueError(
            "the fused W4 QKV path requires batch=1 and head_dim=64"
        )
    if s10_3_int4 and (
        state.cumulative_qk_s4 is None
        or state.cumulative_v_s4_t is None
    ):
        raise ValueError(
            "S10.3 packed QKV state must be allocated with "
            "BGEMM_S10_3_AA_INT4=1"
        )
    activation_scale = _check_packed_activation(
        activation, packed_weight, validate_packed=validate_packed
    )
    expected_shape = (state.batch, state.tokens, packed_weight.in_features)
    if tuple(activation.input_shape) != expected_shape:
        raise ValueError(
            f"packed activation must represent shape {expected_shape}, got "
            f"{activation.input_shape}"
        )
    if packed_weight.out_features != 3 * state.heads * state.head_dim:
        raise ValueError(
            "packed QKV out_features must equal 3*heads*head_dim"
        )

    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed_weight,
        activation.device,
        dtype=state.voltage.dtype,
    )
    config = state.config
    if s10_3_int4 and any(
        bound < -8 or bound > 7
        for bound in (*config.maxima, *config.minima)
    ):
        raise ValueError(
            "S10.3 signed-INT4 Q/K/V state requires tracer bounds in [-8,7]"
        )
    extension = load_native_extension()
    native_arguments = (
        activation.positive,
        activation.negative,
        packed_weight.data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed_weight.out_features,
        state.voltage,
        state.tracer,
        state.code_bundle,
        state.cumulative_bundle,
        state.batch,
        state.heads,
        state.tokens,
        state.head_dim,
        *config.thresholds,
        *config.maxima,
        *config.minima,
        *config.prefire,
        state.timestep == 0,
        bool(emit_aux),
        bool(s10_qkv_tail),
    )
    if s10_3_int4:
        extension.w4a2_linear_packed_qkv_stbif_s103_out(
            *native_arguments,
            state.cumulative_qk_s4,
            state.cumulative_v_s4_t,
        )
    else:
        extension.w4a2_linear_packed_qkv_stbif_out(*native_arguments)
    state.timestep += 1
    bundle = state.code_bundle
    q_codes, k_codes, v_codes = bundle.unbind(0)
    return QKVSTBIFResult(
        q_codes,
        k_codes,
        v_codes,
        bundle,
        state.cumulative_bundle,
        state.cumulative_qk_s4,
        state.cumulative_v_s4_t,
    )


def persistent_state_bytes(state: QKVSTBIFState) -> int:
    tensors = [state.voltage, state.cumulative_bundle]
    tensors.extend(
        tensor
        for tensor in (state.cumulative_qk_s4, state.cumulative_v_s4_t)
        if tensor is not None
    )
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def output_workspace_bytes(state: QKVSTBIFState) -> int:
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in (state.tracer, state.code_bundle)
    )
