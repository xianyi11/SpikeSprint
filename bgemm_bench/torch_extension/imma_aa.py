"""Integer Tensor Core implementation of cumulative ST-BIF AA.

The public frames retain their real ``[BH, N, D]`` shape. Persistent state
pads ``N`` to a multiple of 16 once, allowing both QK and AV to execute with
signed-int8 WMMA or producer-packed signed-int4 ``mma.sync`` instructions
without per-timestep transpose or layout materialization.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_imma_aa"


@dataclass
class ImmaAAState:
    q_tracer: torch.Tensor
    k_tracer: torch.Tensor
    v_tracer: torch.Tensor
    score: torch.Tensor
    attention_tracer: torch.Tensor
    av_accumulator: torch.Tensor
    attention_frame: torch.Tensor
    av_delta: torch.Tensor
    scaled_av_delta: torch.Tensor
    zero_attention_bias: torch.Tensor
    zero_after_attn_bias: torch.Tensor
    tokens: int
    optimization_mode: int = 0
    timestep: int = 0
    preupdated_qkv_mode: Optional[bool] = None


@dataclass(frozen=True)
class ImmaAAStepResult:
    attention_frame: torch.Tensor
    av_delta: torch.Tensor
    scaled_av_delta: torch.Tensor


@dataclass(frozen=True)
class ImmaAAAfterAttnPackStepResult:
    """One AA step whose AV delta directly advances the projection neuron."""

    attention_frame: Optional[torch.Tensor]
    av_delta: Optional[torch.Tensor]
    scaled_av_delta: Optional[torch.Tensor]
    packed: object


def padded_tokens(tokens: int) -> int:
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    return (tokens + 15) // 16 * 16


def _s7_fp32_normalized_score(
    score: int,
    bias: np.float32,
    score_scale_num: np.float32,
    score_scale_den: np.float32,
) -> np.float32:
    """Reproduce the ordered FP32 operations in the S7 CUDA hot path."""

    product = np.float32(score_scale_num * np.float32(score))
    quotient = np.float32(product / score_scale_den)
    return np.float32(quotient + bias)


def build_s7_attention_cutoffs(
    attention_bias_prefix: torch.Tensor,
    *,
    score_scale_num: int,
    score_scale_den: int,
    attention_max: int = 2,
) -> torch.Tensor:
    """Build packed INT16 score cutoffs equivalent to S7 FP32 comparisons."""

    if (
        attention_bias_prefix.ndim != 1
        or attention_bias_prefix.dtype != torch.float16
        or not attention_bias_prefix.is_cuda
        or not attention_bias_prefix.is_contiguous()
    ):
        raise TypeError(
            "S7.2 attention cutoff construction requires contiguous CUDA "
            "float16 bias"
        )
    if score_scale_num <= 0 or score_scale_den <= 0:
        raise ValueError("attention score scale numerator/denominator must be positive")
    if attention_max != 2:
        raise ValueError("the packed S7.2 cutoff layout requires attention_max=2")

    biases = (
        attention_bias_prefix.detach().cpu().numpy().astype(np.float32, copy=False)
    )
    numerator = np.float32(score_scale_num)
    denominator = np.float32(score_scale_den)
    packed = np.empty((biases.size, attention_max + 1), dtype=np.uint32)

    def first_score_at_or_above(bias: np.float32, boundary: np.float32) -> int:
        low = -32768
        high = 32767
        if _s7_fp32_normalized_score(low, bias, numerator, denominator) >= boundary:
            return low
        if _s7_fp32_normalized_score(high, bias, numerator, denominator) < boundary:
            raise OverflowError(
                "S7.2 attention cutoff exceeds signed INT16; use the S7 FP32 path"
            )
        while low < high:
            midpoint = (low + high) // 2
            if (
                _s7_fp32_normalized_score(
                    midpoint, bias, numerator, denominator
                )
                >= boundary
            ):
                high = midpoint
            else:
                low = midpoint + 1
        return low

    for column, bias in enumerate(biases):
        for tracer in range(attention_max + 1):
            positive = first_score_at_or_above(
                bias, np.float32(tracer + 0.5)
            )
            negative = first_score_at_or_above(
                bias, np.float32(tracer - 0.5)
            )
            positive_bits = np.uint32(np.uint16(np.int16(positive)))
            negative_bits = np.uint32(np.uint16(np.int16(negative)))
            packed[column, tracer] = positive_bits | (
                negative_bits << np.uint32(16)
            )

    return torch.from_numpy(packed.view(np.int32)).to(
        device=attention_bias_prefix.device
    )


@functools.lru_cache(maxsize=1)
def load_imma_aa_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build IMMA AA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 0):
        raise RuntimeError(
            "the IMMA AA extension requires compute capability >= 8.0"
        )
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[str(_HERE / "imma_aa.cpp"), str(_HERE / "imma_aa_kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        with_cuda=True,
        verbose=verbose,
    )


def imma_aa_available(*, build: bool = False) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        if torch.cuda.get_device_capability() < (8, 0):
            return False
        if build:
            load_imma_aa_extension()
    except (OSError, RuntimeError):
        return False
    return True


def extension_binary_path() -> Path:
    return Path(load_imma_aa_extension().__file__).resolve()


def empty_imma_aa_state(
    batch_heads: int,
    tokens: int = 197,
    head_dim: int = 64,
    *,
    device: torch.device | str | None = None,
    float_dtype: torch.dtype = torch.float32,
    allocate_auxiliary_outputs: bool = True,
    optimization_mode: int = 0,
) -> ImmaAAState:
    if batch_heads <= 0 or tokens <= 0 or head_dim <= 0:
        raise ValueError("batch_heads, tokens, and head_dim must be positive")
    if head_dim % 16:
        raise ValueError("head_dim must be a multiple of 16")
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("IMMA AA state must be allocated on CUDA")
    if float_dtype not in (torch.float32, torch.float16):
        raise ValueError("IMMA AA floating workspace must be float32 or float16")
    if not isinstance(allocate_auxiliary_outputs, bool):
        raise TypeError("allocate_auxiliary_outputs must be a Python bool")
    if not isinstance(optimization_mode, int) or optimization_mode not in range(19):
        raise ValueError("optimization_mode must be an integer in [0,18]")
    if optimization_mode in {15, 16, 17, 18} and (
        tokens not in {197, 1601, 3061} or head_dim != 64
    ):
        raise ValueError(
            "S10.4 compact AA state requires ViT-B D=64 and "
            "N in {197,1601,3061}"
        )
    compact_av_int16 = (
        optimization_mode in {15, 16, 17, 18}
        and tokens * 2 * 8 <= torch.iinfo(torch.int16).max
    )
    if optimization_mode in {15, 16} and not compact_av_int16:
        raise ValueError(
            "S10.4 modes 15/16 require a provably safe INT16 AV state; "
            "use mode 17 for automatic INT32 fallback"
        )
    if optimization_mode == 18 and tokens != 197:
        raise ValueError("S11.2 M32 AA mode 18 is retained only for N=197")
    padded = padded_tokens(tokens)
    frame_shape = (batch_heads, padded, head_dim)
    score_shape = (batch_heads, padded, padded)
    attention_state_shape = (
        (batch_heads, padded // 16, padded // 8, 32)
        if optimization_mode in {16, 17, 18}
        else score_shape
    )
    attention_state_dtype = (
        torch.uint8 if optimization_mode in {16, 17, 18} else torch.int8
    )
    av_state_dtype = torch.int16 if compact_av_int16 else torch.int32
    auxiliary_score_shape = score_shape if allocate_auxiliary_outputs else (1,)
    auxiliary_attention_shape = (
        (batch_heads, tokens, tokens) if allocate_auxiliary_outputs else (1,)
    )
    auxiliary_av_shape = (
        (batch_heads, tokens, head_dim) if allocate_auxiliary_outputs else (1,)
    )
    return ImmaAAState(
        q_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        k_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        v_tracer=torch.zeros(frame_shape, dtype=torch.int8, device=device),
        score=torch.zeros(
            auxiliary_score_shape, dtype=torch.int32, device=device
        ),
        attention_tracer=torch.zeros(
            attention_state_shape, dtype=attention_state_dtype, device=device
        ),
        av_accumulator=torch.zeros(frame_shape, dtype=av_state_dtype, device=device),
        attention_frame=torch.empty(
            auxiliary_attention_shape, dtype=torch.int8, device=device
        ),
        av_delta=torch.empty(
            auxiliary_av_shape, dtype=torch.int32, device=device
        ),
        scaled_av_delta=torch.empty(
            auxiliary_av_shape, dtype=float_dtype, device=device
        ),
        zero_attention_bias=torch.zeros(
            tokens, dtype=float_dtype, device=device
        ),
        zero_after_attn_bias=torch.zeros(
            batch_heads * head_dim, dtype=float_dtype, device=device
        ),
        tokens=tokens,
        optimization_mode=(optimization_mode if optimization_mode >= 15 else 0),
    )


def imma_aa_step_(
    q_frame: torch.Tensor,
    k_frame: torch.Tensor,
    v_frame: torch.Tensor,
    state: ImmaAAState,
    *,
    score_scale_num: int,
    score_scale_den: int,
    attention_max: int = 2,
    validate_frames: bool = False,
    output_scale: float = 1.0,
    preupdated_qkv: Optional[torch.Tensor] = None,
) -> ImmaAAStepResult:
    if state.optimization_mode != 0:
        raise ValueError("compact S10.4 state is only supported by the fused AA path")
    if q_frame.ndim != 3 or q_frame.shape != k_frame.shape or q_frame.shape != v_frame.shape:
        raise ValueError("Q/K/V frames must have the same [BH,N,D] shape")
    if any(frame.dtype != torch.int8 for frame in (q_frame, k_frame, v_frame)):
        raise TypeError("Q/K/V frames must use torch.int8")
    if any(not frame.is_cuda for frame in (q_frame, k_frame, v_frame)):
        raise ValueError("Q/K/V frames must be CUDA tensors")
    if any(not frame.is_contiguous() for frame in (q_frame, k_frame, v_frame)):
        raise ValueError("Q/K/V frames must be contiguous")
    if q_frame.shape[1] != state.tokens:
        raise ValueError("frame token count does not match state")
    if validate_frames:
        for name, frame in zip(("q_frame", "k_frame", "v_frame"), (q_frame, k_frame, v_frame)):
            if not bool(((frame >= -1) & (frame <= 1)).all().item()):
                raise ValueError(f"{name} contains values outside {{-1,0,+1}}")
    if not isinstance(score_scale_num, int) or not 1 <= score_scale_num <= 1_000_000_000:
        raise ValueError("score_scale_num must be an integer in [1,1e9]")
    if not isinstance(score_scale_den, int) or not 1 <= score_scale_den <= 1_000_000_000:
        raise ValueError("score_scale_den must be an integer in [1,1e9]")
    if not isinstance(attention_max, int) or not 1 <= attention_max <= 127:
        raise ValueError("attention_max must be an integer in [1,127]")
    if not isinstance(output_scale, float) or not output_scale > 0.0:
        raise ValueError("output_scale must be a positive Python float")

    q_state = state.q_tracer
    k_state = state.k_tracer
    v_state = state.v_tracer
    states_preupdated = preupdated_qkv is not None
    if (
        state.timestep > 0
        and state.preupdated_qkv_mode is not None
        and state.preupdated_qkv_mode != states_preupdated
    ):
        raise RuntimeError(
            "cannot mix internal and preupdated Q/K/V accumulation within "
            "one recurrent sequence"
        )
    if state.timestep == 0:
        state.preupdated_qkv_mode = states_preupdated
    if preupdated_qkv is not None:
        expected = (
            3,
            q_frame.shape[0],
            padded_tokens(state.tokens),
            q_frame.shape[2],
        )
        if tuple(preupdated_qkv.shape) != expected:
            raise ValueError(
                f"preupdated_qkv must have shape {expected}, got "
                f"{tuple(preupdated_qkv.shape)}"
            )
        if (
            preupdated_qkv.dtype != torch.int8
            or not preupdated_qkv.is_cuda
            or not preupdated_qkv.is_contiguous()
            or preupdated_qkv.device != q_frame.device
        ):
            raise TypeError(
                "preupdated_qkv must be contiguous CUDA int8 on the frame device"
            )
        q_state, k_state, v_state = preupdated_qkv.unbind(0)

    load_imma_aa_extension().step_out_(
        q_frame,
        k_frame,
        v_frame,
        q_state,
        k_state,
        v_state,
        state.score,
        state.attention_tracer,
        state.av_accumulator,
        state.attention_frame,
        state.av_delta,
        state.scaled_av_delta,
        state.tokens,
        state.timestep,
        score_scale_num,
        score_scale_den,
        attention_max,
        output_scale,
        states_preupdated,
    )
    state.timestep += 1
    return ImmaAAStepResult(
        attention_frame=state.attention_frame,
        av_delta=state.av_delta,
        scaled_av_delta=state.scaled_av_delta,
    )


def imma_aa_after_attn_pack_step_(
    q_frame: torch.Tensor,
    k_frame: torch.Tensor,
    v_frame: torch.Tensor,
    state: ImmaAAState,
    after_attn_state,
    workspace,
    *,
    batch: int,
    heads: int,
    score_scale_num: int,
    score_scale_den: int,
    output_scale: float,
    after_attn_threshold: float,
    qmin: int,
    qmax: int,
    attention_max: int = 2,
    emit_av_delta: bool = False,
    emit_scaled_av_delta: bool = False,
    emit_auxiliary_outputs: bool = True,
    preupdated_qkv: Optional[torch.Tensor] = None,
    preupdated_qkv_s4: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    optimization_mode: int = 0,
    attention_bias_prefix: Optional[torch.Tensor] = None,
    after_attn_bias: Optional[torch.Tensor] = None,
    attention_cutoffs: Optional[torch.Tensor] = None,
) -> ImmaAAAfterAttnPackStepResult:
    """Advance AA and the projection-input ST-BIF in one strict timestep.

    This optional ViT-B deployment path fuses only work within the current
    timestep. It produces the same fragment-major positive/negative planes as
    ``stbif_pack_step(..., output_layout="heads_to_channels")``. Fine/coarse
    occupancy and the dense ST-BIF spike are intentionally not emitted. S10
    mode 13 uses ``state.timestep`` only to select separate compile-time init
    and steady kernels; it does not introduce a model-dependent schedule.
    """

    from .stbif_pack import STBIFPackWorkspace, STBIFState

    if not isinstance(state, ImmaAAState):
        raise TypeError(f"state must be ImmaAAState, got {type(state).__name__}")
    if not isinstance(after_attn_state, STBIFState):
        raise TypeError(
            "after_attn_state must be STBIFState, got "
            f"{type(after_attn_state).__name__}"
        )
    if not isinstance(workspace, STBIFPackWorkspace):
        raise TypeError(
            f"workspace must be STBIFPackWorkspace, got {type(workspace).__name__}"
        )
    if not isinstance(batch, int) or not isinstance(heads, int):
        raise TypeError("batch and heads must be Python integers")
    if batch <= 0 or heads <= 0 or q_frame.shape[0] != batch * heads:
        raise ValueError("batch/heads do not match the flattened Q/K/V frames")
    if (
        q_frame.ndim != 3
        or q_frame.shape != k_frame.shape
        or q_frame.shape != v_frame.shape
    ):
        raise ValueError("Q/K/V frames must have the same [B*H,N,D] shape")
    if any(frame.dtype != torch.int8 for frame in (q_frame, k_frame, v_frame)):
        raise TypeError("Q/K/V frames must use torch.int8")
    if any(
        not frame.is_cuda or not frame.is_contiguous()
        for frame in (q_frame, k_frame, v_frame)
    ):
        raise ValueError("Q/K/V frames must be contiguous CUDA tensors")
    if q_frame.shape[1] != state.tokens:
        raise ValueError("frame token count does not match AA state")
    if q_frame.shape[1] not in {197, 1601, 3061} or q_frame.shape[2] != 64:
        raise ValueError(
            "the fused AA/after-attn pack path requires ViT-B D=64 and "
            "N in {197,1601,3061}"
        )
    if heads * q_frame.shape[2] != 768:
        raise ValueError(
            "the fused AA/after-attn pack path requires H*D=768"
        )
    expected_after_shape = (
        batch,
        heads,
        int(q_frame.shape[1]),
        int(q_frame.shape[2]),
    )
    state_dtype = after_attn_state.voltage.dtype
    if state_dtype not in (torch.float32, torch.float16):
        raise TypeError("after-attn state must use float32 or float16")
    if not isinstance(optimization_mode, int) or optimization_mode not in range(19):
        raise ValueError("optimization_mode must be an integer in [0,18]")
    if optimization_mode >= 14 and torch.cuda.get_device_capability(
        q_frame.device
    ) < (8, 0):
        raise RuntimeError(
            "S10.3 native signed-INT4 mma.sync requires compute capability >= 8.0"
        )
    if optimization_mode in {15, 16} and state.av_accumulator.dtype != torch.int16:
        raise ValueError(
            "S10.4 modes 15/16 require INT16 AV state; use mode 17 for "
            "automatic INT32 fallback"
        )
    if optimization_mode == 18 and state.tokens != 197:
        raise ValueError("S11.2 M32 AA mode 18 is retained only for N=197")
    uses_packed_state = optimization_mode in {9, 10}
    if not uses_packed_state and (
        tuple(after_attn_state.voltage.shape) != expected_after_shape
        or tuple(after_attn_state.tracer.shape) != expected_after_shape
    ):
        raise ValueError("after-attn state shape does not match [B,H,N,D]")
    expected_tracer_dtype = (
        torch.int8
        if optimization_mode in {
            3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
        }
        else state_dtype
    )
    for name, tensor, expected_dtype in (
        ("after_attn voltage", after_attn_state.voltage, state_dtype),
        ("after_attn tracer", after_attn_state.tracer, expected_tracer_dtype),
    ):
        if (
            tensor.dtype != expected_dtype
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != q_frame.device
        ):
            raise TypeError(
                f"{name} must be contiguous CUDA {expected_dtype} on the frame device"
            )
    packed_state = after_attn_state.packed_state
    if packed_state is None:
        raise ValueError("after-attn state is missing its packed-state tensor")
    if (
        packed_state.dtype != torch.int32
        or not packed_state.is_cuda
        or not packed_state.is_contiguous()
        or packed_state.device != q_frame.device
        or (
            uses_packed_state
            and tuple(packed_state.shape) != expected_after_shape
        )
        or (not uses_packed_state and packed_state.numel() < 1)
    ):
        raise TypeError("after-attn packed state has an invalid layout")
    if state.scaled_av_delta.dtype != state_dtype:
        raise TypeError(
            "scaled AV workspace and after-attn state must share a floating dtype"
        )
    if workspace.input_shape != expected_after_shape:
        raise ValueError("after-attn workspace shape does not match [B,H,N,D]")
    if workspace.output_layout != "heads_to_channels":
        raise ValueError(
            "the fused AA/after-attn path requires heads_to_channels output"
        )
    for name, tensor in (
        ("positive", workspace.positive),
        ("negative", workspace.negative),
    ):
        if (
            tensor.dtype != torch.int32
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != q_frame.device
        ):
            raise TypeError(
                f"{name} must be contiguous CUDA int32 on the frame device"
            )
    if state.timestep != after_attn_state.current_step:
        raise RuntimeError(
            "AA and after-attn recurrent states must be at the same timestep"
        )
    if not isinstance(score_scale_num, int) or not 1 <= score_scale_num <= 1_000_000_000:
        raise ValueError("score_scale_num must be an integer in [1,1e9]")
    if not isinstance(score_scale_den, int) or not 1 <= score_scale_den <= 1_000_000_000:
        raise ValueError("score_scale_den must be an integer in [1,1e9]")
    if not isinstance(attention_max, int) or not 1 <= attention_max <= 127:
        raise ValueError("attention_max must be an integer in [1,127]")
    if not isinstance(emit_auxiliary_outputs, bool):
        raise TypeError("emit_auxiliary_outputs must be a Python bool")
    if not emit_auxiliary_outputs and (emit_av_delta or emit_scaled_av_delta):
        raise ValueError(
            "emit_av_delta/emit_scaled_av_delta require auxiliary outputs"
        )
    if optimization_mode == 4 and (
        emit_auxiliary_outputs or emit_av_delta or emit_scaled_av_delta
    ):
        raise ValueError(
            "direct-cumulative S5 mode does not materialize AV delta outputs"
        )
    if not isinstance(qmin, int) or not isinstance(qmax, int):
        raise TypeError("qmin/qmax must be Python integers")
    if qmin > 0 or qmax < 0 or qmin > qmax:
        raise ValueError("qmin/qmax must straddle zero")
    if optimization_mode >= 13 and not (-128 <= qmin <= qmax <= 127):
        raise ValueError("S10 packed INT8 tracer bounds must fit signed int8")
    if (
        optimization_mode in {15, 16, 17, 18}
        and state.av_accumulator.dtype == torch.int16
        and attention_max * state.tokens * 8 > torch.iinfo(torch.int16).max
    ):
        raise ValueError("S10.4 INT16 AV state would overflow for this attention_max")
    if optimization_mode in {16, 17, 18} and attention_max > 3:
        raise ValueError("S10.4 2-bit attention tracer requires attention_max <= 3")
    if not isinstance(output_scale, float) or not output_scale > 0.0:
        raise ValueError("output_scale must be a positive Python float")
    if (
        not isinstance(after_attn_threshold, float)
        or not after_attn_threshold > 0.0
    ):
        raise ValueError("after_attn_threshold must be a positive Python float")

    has_bias_allocation = (
        attention_bias_prefix is not None or after_attn_bias is not None
    )
    if optimization_mode == 11 and (
        not has_bias_allocation or state_dtype != torch.float16
    ):
        raise ValueError(
            "S7.1 FP16 attention-bias mode requires bias allocation and FP16 state"
        )
    if optimization_mode in {12, 13, 14, 15, 16, 17, 18} and (
        not has_bias_allocation or state_dtype != torch.float16
    ):
        raise ValueError(
            "S7.2/S10 integer attention-cutoff mode requires bias allocation "
            "and FP16 state"
        )
    if has_bias_allocation and (
        attention_bias_prefix is None or after_attn_bias is None
    ):
        raise ValueError(
            "attention and after-attn bias allocations must be supplied together"
        )
    if attention_bias_prefix is None:
        attention_bias_prefix = state.zero_attention_bias
        after_attn_bias = state.zero_after_attn_bias
    if attention_cutoffs is None:
        attention_cutoffs = state.score
    assert after_attn_bias is not None
    for name, tensor, shape in (
        (
            "attention bias prefix",
            attention_bias_prefix,
            (state.tokens,),
        ),
        (
            "after-attn bias",
            after_attn_bias,
            (heads * q_frame.shape[2],),
        ),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != state_dtype
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != q_frame.device
        ):
            raise TypeError(
                f"{name} must be contiguous CUDA {state_dtype} with shape {shape}"
            )
    if optimization_mode in {12, 13, 14, 15, 16, 17, 18}:
        expected_cutoff_shape = (state.tokens, attention_max + 1)
        if (
            tuple(attention_cutoffs.shape) != expected_cutoff_shape
            or attention_cutoffs.dtype != torch.int32
            or not attention_cutoffs.is_cuda
            or not attention_cutoffs.is_contiguous()
            or attention_cutoffs.device != q_frame.device
        ):
            raise TypeError(
                "S7.2/S10 attention cutoffs must be contiguous CUDA int32 with "
                f"shape {expected_cutoff_shape}"
            )

    q_state = state.q_tracer
    k_state = state.k_tracer
    v_state = state.v_tracer
    if preupdated_qkv is not None and preupdated_qkv_s4 is not None:
        raise ValueError("preupdated_qkv and preupdated_qkv_s4 are mutually exclusive")
    states_preupdated = preupdated_qkv is not None or preupdated_qkv_s4 is not None
    if optimization_mode >= 14 and preupdated_qkv_s4 is None:
        raise ValueError("S10.3/S10.4 INT4 AA requires packed preupdated Q/K/V state")
    if optimization_mode < 14 and preupdated_qkv_s4 is not None:
        raise ValueError("packed signed-INT4 Q/K/V state requires optimization_mode>=14")
    expected_state_format = optimization_mode if optimization_mode >= 15 else 0
    if state.optimization_mode != expected_state_format:
        raise ValueError(
            "AA state format does not match optimization_mode: "
            f"state={state.optimization_mode}, requested={expected_state_format}"
        )
    if optimization_mode == 4 and not states_preupdated:
        raise ValueError("direct-cumulative S5 mode requires preupdated Q/K/V state")
    if (
        state.timestep > 0
        and state.preupdated_qkv_mode is not None
        and state.preupdated_qkv_mode != states_preupdated
    ):
        raise RuntimeError(
            "cannot mix internal and preupdated Q/K/V accumulation within "
            "one recurrent sequence"
        )
    if state.timestep == 0:
        state.preupdated_qkv_mode = states_preupdated
    if preupdated_qkv is not None:
        expected = (
            3,
            q_frame.shape[0],
            padded_tokens(state.tokens),
            q_frame.shape[2],
        )
        if tuple(preupdated_qkv.shape) != expected:
            raise ValueError(
                f"preupdated_qkv must have shape {expected}, got "
                f"{tuple(preupdated_qkv.shape)}"
            )
        if (
            preupdated_qkv.dtype != torch.int8
            or not preupdated_qkv.is_cuda
            or not preupdated_qkv.is_contiguous()
            or preupdated_qkv.device != q_frame.device
        ):
            raise TypeError(
                "preupdated_qkv must be contiguous CUDA int8 on the frame device"
            )
        q_state, k_state, v_state = preupdated_qkv.unbind(0)

    # Legacy modes do not consume these ABI placeholders. Use byte views so
    # pybind's uint8_t pointer contract remains valid without allocation.
    qk_s4 = state.q_tracer.view(torch.uint8)
    v_s4_t = state.v_tracer.view(torch.uint8)
    if preupdated_qkv_s4 is not None:
        if not isinstance(preupdated_qkv_s4, tuple) or len(preupdated_qkv_s4) != 2:
            raise TypeError("preupdated_qkv_s4 must be a (qk_s4, v_s4_t) tuple")
        qk_s4, v_s4_t = preupdated_qkv_s4
        expected_qk = (2, q_frame.shape[0], padded_tokens(state.tokens), 32)
        expected_v = (
            q_frame.shape[0],
            64,
            ((state.tokens + 63) // 64 * 64) // 2,
        )
        for name, tensor, expected in (
            ("qk_s4", qk_s4, expected_qk),
            ("v_s4_t", v_s4_t, expected_v),
        ):
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{name} must have shape {expected}, got {tuple(tensor.shape)}")
            if (
                tensor.dtype != torch.uint8
                or not tensor.is_cuda
                or not tensor.is_contiguous()
                or tensor.device != q_frame.device
            ):
                raise TypeError(f"{name} must be contiguous CUDA uint8 on the frame device")

    load_imma_aa_extension().step_after_attn_pack_out_(
        q_frame,
        k_frame,
        v_frame,
        q_state,
        k_state,
        v_state,
        qk_s4,
        v_s4_t,
        state.score,
        state.attention_tracer,
        state.av_accumulator,
        state.attention_frame,
        state.av_delta,
        state.scaled_av_delta,
        after_attn_state.voltage,
        after_attn_state.tracer,
        packed_state,
        workspace.positive,
        workspace.negative,
        attention_bias_prefix,
        after_attn_bias,
        attention_cutoffs,
        state.tokens,
        state.timestep,
        score_scale_num,
        score_scale_den,
        attention_max,
        output_scale,
        after_attn_threshold,
        qmin,
        qmax,
        batch,
        heads,
        states_preupdated,
        bool(emit_av_delta),
        bool(emit_scaled_av_delta),
        emit_auxiliary_outputs,
        optimization_mode,
        has_bias_allocation,
    )
    state.timestep += 1
    after_attn_state.current_step += 1
    return ImmaAAAfterAttnPackStepResult(
        attention_frame=(
            state.attention_frame if emit_auxiliary_outputs else None
        ),
        av_delta=state.av_delta if emit_av_delta else None,
        scaled_av_delta=state.scaled_av_delta if emit_scaled_av_delta else None,
        packed=workspace.packed(float(after_attn_threshold)),
    )


def persistent_state_bytes(state: ImmaAAState) -> int:
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in (
            state.q_tracer,
            state.k_tracer,
            state.v_tracer,
            state.score,
            state.attention_tracer,
            state.av_accumulator,
        )
    )


def output_workspace_bytes(state: ImmaAAState) -> int:
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in (
            state.attention_frame,
            state.av_delta,
            state.scaled_av_delta,
        )
    )
