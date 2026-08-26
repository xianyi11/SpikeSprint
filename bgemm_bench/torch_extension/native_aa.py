"""Native small-integer attention for level-6 ST-BIF inference.

Q/K/V spike frames remain signed A2 values in ``{-1, 0, +1}``.  Their
cumulative tracers are int8, while score and attention-value products use
int32 accumulators.  The attention neuron uses an integer rational threshold,
so the CUDA operator and the Python oracle have an exact comparison contract.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, Optional

import torch


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_native_aa"
NativeAAMode = Literal["incremental", "cumulative"]
_MODE_IDS = {"incremental": 0, "cumulative": 1}


@dataclass
class NativeAAState:
    q_tracer: torch.Tensor
    k_tracer: torch.Tensor
    v_tracer: torch.Tensor
    score_accumulator: torch.Tensor
    attention_tracer: torch.Tensor
    av_accumulator: torch.Tensor
    timestep: int = 0


@dataclass(frozen=True)
class NativeAAStepStats:
    mode: NativeAAMode
    timestep: int
    score_logical_products: int
    av_logical_products: int
    t1_zero_terms_skipped: int


@dataclass(frozen=True)
class NativeAAStepResult:
    attention_frame: torch.Tensor
    av_delta: torch.Tensor
    stats: NativeAAStepStats


@dataclass(frozen=True)
class IntegerAAState:
    q_tracer: torch.Tensor
    k_tracer: torch.Tensor
    v_tracer: torch.Tensor
    score_accumulator: torch.Tensor
    attention_tracer: torch.Tensor
    av_accumulator: torch.Tensor
    timestep: int = 0


@dataclass(frozen=True)
class IntegerAAStepResult:
    state: IntegerAAState
    attention_frame: torch.Tensor
    av_delta: torch.Tensor


@functools.lru_cache(maxsize=1)
def load_native_aa_extension(*, verbose: Optional[bool] = None):
    """Build and load the independent AA extension once per process."""

    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build native AA")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[str(_HERE / "native_aa.cpp"), str(_HERE / "native_aa_kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def native_aa_available(*, build: bool = False) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability()
        if major < 6:
            return False
        if build:
            load_native_aa_extension()
    except (OSError, RuntimeError):
        return False
    return True


def rationalize_checkpoint_score_scale(
    q_threshold: float,
    k_threshold: float,
    attention_threshold: float,
    *,
    tokens: int = 197,
    head_dim: int = 64,
    max_denominator: int = 1_000_000_000,
) -> tuple[int, int]:
    """Convert the checkpoint QK scale into the operator's rational form.

    The normalized score seen by the attention neuron is
    ``Q_code @ K_code.T * q_th * k_th / sqrt(D) / N / attention_th``.
    The bounded rational makes the CUDA threshold comparison integer exact.
    """

    values = (q_threshold, k_threshold, attention_threshold)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("checkpoint thresholds must be finite and positive")
    if tokens <= 0 or head_dim <= 0:
        raise ValueError("tokens and head_dim must be positive")
    if not 1 <= max_denominator <= 1_000_000_000:
        raise ValueError("max_denominator must be in [1, 1e9]")
    ratio = (
        q_threshold
        * k_threshold
        / (math.sqrt(head_dim) * tokens * attention_threshold)
    )
    fraction = Fraction(ratio).limit_denominator(max_denominator)
    if fraction.numerator > 1_000_000_000:
        raise ValueError("checkpoint score ratio exceeds the int64 comparison contract")
    return fraction.numerator, fraction.denominator


def empty_native_aa_state(
    batch_heads: int,
    tokens: int = 197,
    head_dim: int = 64,
    *,
    device: torch.device | str | None = None,
) -> NativeAAState:
    """Allocate zeroed state for ``batch * heads`` independent matrices."""

    if batch_heads <= 0 or tokens <= 0 or head_dim <= 0:
        raise ValueError("batch_heads, tokens, and head_dim must be positive")
    if head_dim % 4:
        raise ValueError("head_dim must be a multiple of four")
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("native AA state must be allocated on CUDA")
    frame_shape = (batch_heads, tokens, head_dim)
    score_shape = (batch_heads, tokens, tokens)
    return NativeAAState(
        q_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        k_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        v_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        score_accumulator=torch.zeros(score_shape, dtype=torch.int32, device=device),
        attention_tracer=torch.zeros(score_shape, dtype=torch.int8, device=device),
        av_accumulator=torch.zeros(frame_shape, dtype=torch.int32, device=device),
    )


def empty_integer_aa_state(
    batch_heads: int,
    tokens: int,
    head_dim: int,
    *,
    device: torch.device | str = "cpu",
) -> IntegerAAState:
    frame_shape = (batch_heads, tokens, head_dim)
    score_shape = (batch_heads, tokens, tokens)
    return IntegerAAState(
        q_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        k_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        v_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        score_accumulator=torch.zeros(score_shape, dtype=torch.int32, device=device),
        attention_tracer=torch.zeros(score_shape, dtype=torch.int8, device=device),
        av_accumulator=torch.zeros(frame_shape, dtype=torch.int32, device=device),
    )


def _validate_frames(q_frame: torch.Tensor, k_frame: torch.Tensor, v_frame: torch.Tensor) -> None:
    if q_frame.ndim != 3:
        raise ValueError("Q/K/V frames must have shape [batch_heads,tokens,head_dim]")
    if q_frame.shape != k_frame.shape or q_frame.shape != v_frame.shape:
        raise ValueError("Q/K/V frames must have identical shapes")
    if q_frame.dtype != torch.int8 or k_frame.dtype != torch.int8 or v_frame.dtype != torch.int8:
        raise TypeError("Q/K/V frames must use torch.int8")
    if not q_frame.is_cuda or not k_frame.is_cuda or not v_frame.is_cuda:
        raise ValueError("Q/K/V frames must be CUDA tensors")
    if q_frame.device != k_frame.device or q_frame.device != v_frame.device:
        raise ValueError("Q/K/V frames must share one CUDA device")
    if q_frame.shape[-1] % 4:
        raise ValueError("head_dim must be a multiple of four")


def _validate_ternary(frame: torch.Tensor, name: str) -> None:
    if not bool(((frame >= -1) & (frame <= 1)).all().item()):
        raise ValueError(f"{name} contains values outside {{-1, 0, +1}}")


def native_aa_step_(
    q_frame: torch.Tensor,
    k_frame: torch.Tensor,
    v_frame: torch.Tensor,
    state: NativeAAState,
    *,
    score_scale_num: int,
    score_scale_den: int,
    attention_max: int = 2,
    mode: NativeAAMode = "cumulative",
    validate_frames: bool = False,
) -> NativeAAStepResult:
    """Advance one AA timestep in place.

    ``score_scale_num / score_scale_den`` is ``score_scale / attn_threshold``.
    For the checkpoint it represents
    ``q_threshold * k_threshold / (8 * 197 * attn_threshold)``.

    ``incremental`` follows the deployed delta identities.  Its t1 branch
    explicitly omits ``Q_previous @ k_t.T`` and ``a_t @ V_previous``.
    ``cumulative`` uses the stronger telescoping identity and evaluates only
    ``Q_sum @ K_sum.T`` plus ``A_sum @ V_sum`` per timestep.
    """

    _validate_frames(q_frame, k_frame, v_frame)
    if mode not in _MODE_IDS:
        raise ValueError(f"unknown native AA mode {mode!r}")
    if not isinstance(score_scale_num, int) or not 1 <= score_scale_num <= 1_000_000_000:
        raise ValueError("score_scale_num must be an integer in [1, 1e9]")
    if not isinstance(score_scale_den, int) or not 1 <= score_scale_den <= 1_000_000_000:
        raise ValueError("score_scale_den must be an integer in [1, 1e9]")
    if not isinstance(attention_max, int) or not 1 <= attention_max <= 127:
        raise ValueError("attention_max must be an integer in [1, 127]")
    if validate_frames:
        _validate_ternary(q_frame, "q_frame")
        _validate_ternary(k_frame, "k_frame")
        _validate_ternary(v_frame, "v_frame")

    expected_frame_shape = q_frame.shape
    expected_score_shape = (*q_frame.shape[:-1], q_frame.shape[-2])
    for name in ("q_tracer", "k_tracer", "v_tracer"):
        tensor = getattr(state, name)
        if tensor.shape != expected_frame_shape or tensor.dtype != torch.int8:
            raise ValueError(f"state.{name} has an invalid shape or dtype")
    if state.score_accumulator.shape != expected_score_shape or state.score_accumulator.dtype != torch.int32:
        raise ValueError("state.score_accumulator has an invalid shape or dtype")
    if state.attention_tracer.shape != expected_score_shape or state.attention_tracer.dtype != torch.int8:
        raise ValueError("state.attention_tracer has an invalid shape or dtype")
    if state.av_accumulator.shape != expected_frame_shape or state.av_accumulator.dtype != torch.int32:
        raise ValueError("state.av_accumulator has an invalid shape or dtype")
    state_tensors = (
        state.q_tracer,
        state.k_tracer,
        state.v_tracer,
        state.score_accumulator,
        state.attention_tracer,
        state.av_accumulator,
    )
    if any(tensor.device != q_frame.device for tensor in state_tensors):
        raise ValueError("frames and state must share one CUDA device")
    if any(not tensor.is_contiguous() for tensor in (*state_tensors, q_frame, k_frame, v_frame)):
        raise ValueError("frames and state must be contiguous")

    attention_frame, av_delta = load_native_aa_extension().step_(
        q_frame,
        k_frame,
        v_frame,
        state.q_tracer,
        state.k_tracer,
        state.v_tracer,
        state.score_accumulator,
        state.attention_tracer,
        state.av_accumulator,
        state.timestep,
        score_scale_num,
        score_scale_den,
        attention_max,
        _MODE_IDS[mode],
    )
    timestep = state.timestep
    state.timestep += 1
    logical_products = 1 if timestep == 0 else 2
    return NativeAAStepResult(
        attention_frame=attention_frame,
        av_delta=av_delta,
        stats=NativeAAStepStats(
            mode=mode,
            timestep=timestep,
            score_logical_products=(1 if mode == "cumulative" else logical_products),
            av_logical_products=(1 if mode == "cumulative" else logical_products),
            t1_zero_terms_skipped=2 if timestep == 0 else 0,
        ),
    )


def integer_oracle_step(
    q_frame: torch.Tensor,
    k_frame: torch.Tensor,
    v_frame: torch.Tensor,
    state: IntegerAAState,
    *,
    score_scale_num: int,
    score_scale_den: int,
    attention_max: int = 2,
) -> IntegerAAStepResult:
    """Functional integer oracle, normally run on CPU with int64 products."""

    if q_frame.shape != state.q_tracer.shape or k_frame.shape != q_frame.shape or v_frame.shape != q_frame.shape:
        raise ValueError("oracle frame and state shapes do not match")
    if any(frame.dtype != torch.int8 for frame in (q_frame, k_frame, v_frame)):
        raise TypeError("oracle frames must use torch.int8")
    q_new64 = state.q_tracer.to(torch.int64) + q_frame.to(torch.int64)
    k_new64 = state.k_tracer.to(torch.int64) + k_frame.to(torch.int64)
    v_new64 = state.v_tracer.to(torch.int64) + v_frame.to(torch.int64)
    if any(bool((tensor < -128).any() or (tensor > 127).any()) for tensor in (q_new64, k_new64, v_new64)):
        raise OverflowError("int8 Q/K/V tracer overflow in integer oracle")

    score64 = q_new64 @ k_new64.transpose(-2, -1)
    if bool((score64 < -(2**31)).any() or (score64 >= 2**31).any()):
        raise OverflowError("int32 score accumulator overflow in integer oracle")
    tracer64 = state.attention_tracer.to(torch.int64)
    lhs = 2 * score_scale_num * score64
    positive = (lhs >= score_scale_den * (2 * tracer64 + 1)) & (tracer64 < attention_max)
    negative = (lhs < score_scale_den * (2 * tracer64 - 1)) & (tracer64 > 0)
    attention_frame64 = torch.where(
        positive,
        torch.ones_like(tracer64),
        torch.where(negative, -torch.ones_like(tracer64), torch.zeros_like(tracer64)),
    )
    attention_new64 = tracer64 + attention_frame64
    av64 = attention_new64 @ v_new64
    if bool((av64 < -(2**31)).any() or (av64 >= 2**31).any()):
        raise OverflowError("int32 AV accumulator overflow in integer oracle")
    av_delta64 = av64 - state.av_accumulator.to(torch.int64)
    next_state = IntegerAAState(
        q_tracer=q_new64.to(torch.int8),
        k_tracer=k_new64.to(torch.int8),
        v_tracer=v_new64.to(torch.int8),
        score_accumulator=score64.to(torch.int32),
        attention_tracer=attention_new64.to(torch.int8),
        av_accumulator=av64.to(torch.int32),
        timestep=state.timestep + 1,
    )
    return IntegerAAStepResult(
        state=next_state,
        attention_frame=attention_frame64.to(torch.int8),
        av_delta=av_delta64.to(torch.int32),
    )


__all__ = [
    "IntegerAAState",
    "IntegerAAStepResult",
    "NativeAAMode",
    "NativeAAState",
    "NativeAAStepResult",
    "NativeAAStepStats",
    "empty_integer_aa_state",
    "empty_native_aa_state",
    "integer_oracle_step",
    "load_native_aa_extension",
    "native_aa_available",
    "native_aa_step_",
    "rationalize_checkpoint_score_scale",
]
