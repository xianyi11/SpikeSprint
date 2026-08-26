"""End-to-end QANN block Linears backed by signed-s4 Tensor Cores.

The deployment wrapper fuses each immediately preceding static activation
quantizer into the A4 pack launch. The main kernel executes integer W4A4
GEMM and folds activation scale, per-output weight scale, and bias into its
epilogue. Patch embedding, QK/AV, and the classifier remain unchanged.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_qann_w4a4_v4"


def _p4_backend_name() -> Optional[str]:
    backend = os.environ.get("BGEMM_QANN_P4_BACKEND", "").strip().lower()
    if not backend:
        return None
    if backend not in {"cutlass", "atom", "bitblas"}:
        raise ValueError(
            "BGEMM_QANN_P4_BACKEND must be 'cutlass', 'atom', or 'bitblas', "
            f"got {backend!r}"
        )
    return backend


def _p4_p3_aligned() -> bool:
    return os.environ.get("BGEMM_QANN_P4_P3_ALIGNED", "0") == "1"


@functools.lru_cache(maxsize=1)
def load_qann_w4a4_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build QANN W4A4")
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("signed-s4 Tensor Cores require sm80 or newer")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "qann_w4a4.cpp"),
            str(_HERE / "qann_w4a4_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


@torch.library.custom_op(
    "binary_neuron_qann_w4a4::linear_out",
    mutates_args={"packed_activation", "output"},
    device_types="cuda",
    schema=(
        "(Tensor input, Tensor packed_weight, Tensor weight_scale, "
        "Tensor? bias, Tensor(a!) packed_activation, Tensor(b!) output, "
        "Tensor? quant_thresholds, float activation_scale, "
        "int qmin, int qmax) -> ()"
    ),
)
def _linear_out_custom_op(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    activation_scale: float,
    qmin: int,
    qmax: int,
) -> None:
    """Compiler-visible wrapper around the fixed-workspace CUDA extension."""

    extension = load_qann_w4a4_extension()
    if input.dtype == torch.float16:
        extension.linear_out_fp16(
            input,
            packed_weight,
            weight_scale,
            bias,
            packed_activation,
            output,
            quant_thresholds,
            activation_scale,
            qmin,
            qmax,
        )
    else:
        extension.linear_out(
            input,
            packed_weight,
            weight_scale,
            bias,
            packed_activation,
            output,
            activation_scale,
            qmin,
            qmax,
        )


@_linear_out_custom_op.register_fake
def _linear_out_custom_op_fake(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    activation_scale: float,
    qmin: int,
    qmax: int,
) -> None:
    # Shapes and storage are fixed by W4A4Linear._ensure_workspace. The op
    # mutates the two explicitly declared workspaces and allocates nothing.
    return None


@torch.library.custom_op(
    "binary_neuron_qann_w4a4::linear_fused_out_fp16",
    mutates_args={"packed_activation", "output"},
    device_types="cuda",
    schema=(
        "(Tensor input, Tensor packed_weight, Tensor weight_scale, "
        "Tensor? bias, Tensor? dyht_alpha, Tensor? dyht_beta, "
        "Tensor? dyht_gamma, Tensor? residual, "
        "Tensor(a!) packed_activation, Tensor(b!) output, "
        "Tensor? quant_thresholds, float activation_scale, "
        "int qmin, int qmax, "
        "int transform_mode) -> ()"
    ),
)
def _linear_fused_out_fp16_custom_op(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    dyht_alpha: Optional[torch.Tensor],
    dyht_beta: Optional[torch.Tensor],
    dyht_gamma: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    activation_scale: float,
    qmin: int,
    qmax: int,
    transform_mode: int,
) -> None:
    load_qann_w4a4_extension().linear_fused_out_fp16(
        input,
        packed_weight,
        weight_scale,
        bias,
        dyht_alpha,
        dyht_beta,
        dyht_gamma,
        residual,
        packed_activation,
        output,
        quant_thresholds,
        activation_scale,
        qmin,
        qmax,
        transform_mode,
    )


@_linear_fused_out_fp16_custom_op.register_fake
def _linear_fused_out_fp16_custom_op_fake(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    dyht_alpha: Optional[torch.Tensor],
    dyht_beta: Optional[torch.Tensor],
    dyht_gamma: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    activation_scale: float,
    qmin: int,
    qmax: int,
    transform_mode: int,
) -> None:
    return None


@torch.library.custom_op(
    "binary_neuron_qann_w4a4::linear_prepacked_out_fp16",
    mutates_args={"output"},
    device_types="cuda",
    schema=(
        "(Tensor input, Tensor packed_weight, Tensor weight_scale, "
        "Tensor? bias, Tensor? residual, Tensor packed_activation, "
        "Tensor(a!) output, Tensor? quant_thresholds, "
        "float activation_scale, int qmin, int qmax) -> ()"
    ),
)
def _linear_prepacked_out_fp16_custom_op(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    activation_scale: float,
    qmin: int,
    qmax: int,
) -> None:
    load_qann_w4a4_extension().linear_prepacked_out_fp16(
        input,
        packed_weight,
        weight_scale,
        bias,
        residual,
        packed_activation,
        output,
        quant_thresholds,
        activation_scale,
        qmin,
        qmax,
    )


@_linear_prepacked_out_fp16_custom_op.register_fake
def _linear_prepacked_out_fp16_custom_op_fake(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    activation_scale: float,
    qmin: int,
    qmax: int,
) -> None:
    return None


@torch.library.custom_op(
    "binary_neuron_qann_w4a4::linear_pipeline_out_fp16",
    mutates_args={"packed_activation", "output", "next_packed_activation"},
    device_types="cuda",
    schema=(
        "(Tensor input, Tensor packed_weight, Tensor weight_scale, "
        "Tensor? bias, Tensor? dyht_alpha, Tensor? dyht_beta, "
        "Tensor? dyht_gamma, Tensor? residual, "
        "Tensor(a!) packed_activation, Tensor(b!) output, "
        "Tensor? quant_thresholds, Tensor(c!) next_packed_activation, "
        "Tensor? next_dyht_alpha, Tensor? next_dyht_beta, "
        "Tensor? next_dyht_gamma, Tensor next_quant_thresholds, "
        "float activation_scale, int qmin, int qmax, "
        "int transform_mode, float next_activation_scale, "
        "int next_qmin, int next_qmax, int next_transform_mode, "
        "bool skip_current_pack) -> ()"
    ),
)
def _linear_pipeline_out_fp16_custom_op(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    dyht_alpha: Optional[torch.Tensor],
    dyht_beta: Optional[torch.Tensor],
    dyht_gamma: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    next_packed_activation: torch.Tensor,
    next_dyht_alpha: Optional[torch.Tensor],
    next_dyht_beta: Optional[torch.Tensor],
    next_dyht_gamma: Optional[torch.Tensor],
    next_quant_thresholds: torch.Tensor,
    activation_scale: float,
    qmin: int,
    qmax: int,
    transform_mode: int,
    next_activation_scale: float,
    next_qmin: int,
    next_qmax: int,
    next_transform_mode: int,
    skip_current_pack: bool,
) -> None:
    load_qann_w4a4_extension().linear_pipeline_out_fp16(
        input,
        packed_weight,
        weight_scale,
        bias,
        dyht_alpha,
        dyht_beta,
        dyht_gamma,
        residual,
        packed_activation,
        output,
        quant_thresholds,
        next_packed_activation,
        next_dyht_alpha,
        next_dyht_beta,
        next_dyht_gamma,
        next_quant_thresholds,
        activation_scale,
        qmin,
        qmax,
        transform_mode,
        next_activation_scale,
        next_qmin,
        next_qmax,
        next_transform_mode,
        skip_current_pack,
    )


@_linear_pipeline_out_fp16_custom_op.register_fake
def _linear_pipeline_out_fp16_custom_op_fake(
    input: torch.Tensor,
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    dyht_alpha: Optional[torch.Tensor],
    dyht_beta: Optional[torch.Tensor],
    dyht_gamma: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    packed_activation: torch.Tensor,
    output: torch.Tensor,
    quant_thresholds: Optional[torch.Tensor],
    next_packed_activation: torch.Tensor,
    next_dyht_alpha: Optional[torch.Tensor],
    next_dyht_beta: Optional[torch.Tensor],
    next_dyht_gamma: Optional[torch.Tensor],
    next_quant_thresholds: torch.Tensor,
    activation_scale: float,
    qmin: int,
    qmax: int,
    transform_mode: int,
    next_activation_scale: float,
    next_qmin: int,
    next_qmax: int,
    next_transform_mode: int,
    skip_current_pack: bool,
) -> None:
    return None


@torch.library.custom_op(
    "binary_neuron_qann_w4a4::attention_out_fp16",
    mutates_args={
        "packed_q",
        "packed_k",
        "packed_v",
        "output",
        "projection_packed",
    },
    device_types="cuda",
    schema=(
        "(Tensor qkv, Tensor q_thresholds, Tensor k_thresholds, "
        "Tensor v_thresholds, Tensor attention_code_table, "
        "Tensor av_value_table, Tensor av_code_table, "
        "Tensor(a!) packed_q, Tensor(b!) packed_k, Tensor(c!) packed_v, "
        "Tensor(d!) output, Tensor(e!) projection_packed, "
        "bool write_projection_packed) -> ()"
    ),
)
def _attention_out_fp16_custom_op(
    qkv: torch.Tensor,
    q_thresholds: torch.Tensor,
    k_thresholds: torch.Tensor,
    v_thresholds: torch.Tensor,
    attention_code_table: torch.Tensor,
    av_value_table: torch.Tensor,
    av_code_table: torch.Tensor,
    packed_q: torch.Tensor,
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
    output: torch.Tensor,
    projection_packed: torch.Tensor,
    write_projection_packed: bool,
) -> None:
    load_qann_w4a4_extension().attention_out_fp16(
        qkv,
        q_thresholds,
        k_thresholds,
        v_thresholds,
        attention_code_table,
        av_value_table,
        av_code_table,
        packed_q,
        packed_k,
        packed_v,
        output,
        projection_packed,
        write_projection_packed,
    )


@_attention_out_fp16_custom_op.register_fake
def _attention_out_fp16_custom_op_fake(
    qkv: torch.Tensor,
    q_thresholds: torch.Tensor,
    k_thresholds: torch.Tensor,
    v_thresholds: torch.Tensor,
    attention_code_table: torch.Tensor,
    av_value_table: torch.Tensor,
    av_code_table: torch.Tensor,
    packed_q: torch.Tensor,
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
    output: torch.Tensor,
    projection_packed: torch.Tensor,
    write_projection_packed: bool,
) -> None:
    return None


def _quantizer_contract(quantizer: nn.Module) -> tuple[float, int, int]:
    scale_tensor = torch.minimum(
        quantizer.s.detach().abs(),
        quantizer.s_max.detach().reshape(-1).min().abs(),
    )
    scale = float(scale_tensor.item())
    qmin, qmax = int(quantizer.lo), int(quantizer.hi)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("activation scale must be finite and positive")
    if not (-8 <= qmin <= 0 <= qmax <= 7):
        raise ValueError("activation quantizer does not fit signed s4")
    return scale, qmin, qmax


def _fp16_quant_thresholds(
    scale: float, qmin: int, qmax: int
) -> torch.Tensor:
    """Exact monotone thresholds for blanket-FP16 Quan.forward.

    The table is derived over every finite IEEE FP16 value. At runtime the
    quantizer becomes a few comparisons while remaining bit-exact to
    floor(fp16(fp16(x / s) + 0.5)).
    """

    bit_patterns = np.arange(1 << 16, dtype=np.uint16)
    values = bit_patterns.view(np.float16)
    values = np.unique(np.sort(values[np.isfinite(values)]))
    scale16 = np.float16(scale)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ratio = np.asarray(values / scale16, dtype=np.float16)
        shifted = np.asarray(ratio + np.float16(0.5), dtype=np.float16)
    codes = np.floor(shifted.astype(np.float32))
    codes = np.clip(codes, qmin, qmax)
    thresholds = []
    for code in range(qmin + 1, qmax + 1):
        candidates = values[codes >= code]
        if candidates.size == 0:
            raise ValueError(f"FP16 quantizer never reaches code {code}")
        thresholds.append(float(candidates[0]))
    return torch.tensor(thresholds, dtype=torch.float16)


def _fp16_quantize_codes(
    values: torch.Tensor, scale: float, qmin: int, qmax: int
) -> torch.Tensor:
    scale_tensor = torch.tensor(
        scale, dtype=torch.float16, device=values.device
    )
    return torch.floor(values / scale_tensor + 0.5).clamp(qmin, qmax)


def _qann_attention_tables(
    attention: nn.Module,
    tokens: int = 197,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode exact FP16 rescale/Quan results for integer QK and AV dots."""

    device = attention.quan_q.s.device
    q_scale, qmin, qmax = _quantizer_contract(attention.quan_q)
    k_scale, kmin, kmax = _quantizer_contract(attention.quan_k)
    v_scale, vmin, vmax = _quantizer_contract(attention.quan_v)
    a_scale, amin, amax = _quantizer_contract(attention.attn_quan)
    p_scale, pmin, pmax = _quantizer_contract(
        attention.after_attn_quan
    )
    if (qmin, qmax, kmin, kmax, vmin, vmax, amin, amax) != (
        -2,
        2,
        -2,
        2,
        -2,
        2,
        0,
        2,
    ):
        raise ValueError(
            "native INT4 attention requires the checkpoint Q/K/V and "
            "attention quantizer contracts"
        )
    half = torch.float16
    q_base = torch.tensor(q_scale, dtype=half, device=device)
    q_base = q_base * float(attention.scale)
    k_base = torch.tensor(k_scale, dtype=half, device=device)
    qk_dots = torch.arange(-256, 257, dtype=torch.float32, device=device)
    qk_product = q_base.float() * k_base.float()
    qk_values = (qk_dots * qk_product).half()
    qk_values = qk_values / float(
        attention.divisor_override or tokens
    )
    attention_codes = _fp16_quantize_codes(
        qk_values, a_scale, amin, amax
    ).to(torch.int8)

    attention_base = torch.tensor(a_scale, dtype=half, device=device)
    v_base = torch.tensor(v_scale, dtype=half, device=device)
    av_dot_max = tokens * 2 * 2
    av_dots = torch.arange(
        -av_dot_max, av_dot_max + 1, dtype=torch.float32, device=device
    )
    av_product = attention_base.float() * v_base.float()
    av_values = (av_dots * av_product).half()
    av_codes = _fp16_quantize_codes(
        av_values, p_scale, pmin, pmax
    ).to(torch.int8)
    return (
        attention_codes.contiguous(),
        av_values.contiguous(),
        av_codes.contiguous(),
    )


def pack_w4_codes(qweight: torch.Tensor) -> torch.Tensor:
    if (
        qweight.ndim != 2
        or qweight.dtype != torch.int8
        or not qweight.is_cuda
        or not qweight.is_contiguous()
    ):
        raise TypeError("qweight must be contiguous CUDA int8 [N,K]")
    if qweight.shape[1] % 32:
        raise ValueError("W4A4 K must be a multiple of 32")
    qmin, qmax = torch.aminmax(qweight)
    if int(qmin.item()) < -8 or int(qmax.item()) > 7:
        raise ValueError("qweight contains values outside signed W4")
    low = torch.bitwise_and(qweight[:, 0::2].to(torch.int16), 0xF)
    high = torch.bitwise_left_shift(
        torch.bitwise_and(qweight[:, 1::2].to(torch.int16), 0xF), 4
    )
    return torch.bitwise_or(low, high).to(torch.uint8).contiguous()


class W4A4Linear(nn.Module):
    """Fixed-shape deployment Linear with a fused input quantizer."""

    def __init__(
        self,
        linear: nn.Linear,
        quantizer: nn.Module,
        *,
        input_dyht: Optional[nn.Module] = None,
        relu_input: bool = False,
    ):
        super().__init__()
        if not hasattr(linear, "_deploy_qweight"):
            raise ValueError("Linear has no deploy W4 code buffer")
        if int(linear._deploy_weight_bits_value) != 4:
            raise ValueError("W4A4Linear requires W4 deploy weights")
        qweight = linear._deploy_qweight
        if qweight.device.type != "cuda":
            raise ValueError("convert the QANN to CUDA before W4A4 wrapping")
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.io_dtype = linear.weight.dtype
        if self.io_dtype not in (torch.float16, torch.float32):
            raise TypeError("W4A4Linear requires FP16 or FP32 outer I/O")
        if input_dyht is not None and relu_input:
            raise ValueError("DyHT and ReLU input transforms are exclusive")
        self.transform_mode = 1 if input_dyht is not None else (
            2 if relu_input else 0
        )
        if input_dyht is None:
            self.dyht_alpha = None
            self.dyht_beta = None
            self.dyht_gamma = None
        else:
            self.register_buffer(
                "dyht_alpha",
                input_dyht.alpha.detach().contiguous(),
                persistent=False,
            )
            self.register_buffer(
                "dyht_beta",
                input_dyht.beta.detach().contiguous(),
                persistent=False,
            )
            self.register_buffer(
                "dyht_gamma",
                input_dyht.gamma.detach().contiguous(),
                persistent=False,
            )
        self.activation_scale, self.qmin, self.qmax = _quantizer_contract(
            quantizer
        )
        if self.io_dtype == torch.float16:
            self.register_buffer(
                "quant_thresholds",
                _fp16_quant_thresholds(
                    self.activation_scale, self.qmin, self.qmax
                )
                .to(qweight.device)
                .contiguous(),
                persistent=False,
            )
        else:
            self.quant_thresholds = None
        self.register_buffer(
            "packed_weight", pack_w4_codes(qweight), persistent=False
        )
        self.register_buffer(
            "weight_scale",
            linear._deploy_weight_scale.detach().float().reshape(-1).contiguous(),
            persistent=False,
        )
        bias = linear.bias
        if bias is None:
            self.bias = None
        else:
            self.register_buffer(
                "bias", bias.detach().float().contiguous(), persistent=False
            )
        self._workspace_key = None
        self._packed_activation = None
        self._output = None
        self._p4_accumulator = None
        self._next_linear: Optional[W4A4Linear] = None
        self._consume_prepacked = False

    def pipeline_to(self, next_linear: "W4A4Linear") -> None:
        if self.io_dtype != torch.float16 or next_linear.io_dtype != torch.float16:
            raise TypeError("W4A4 activation pipeline requires FP16 outer I/O")
        if self.out_features != next_linear.in_features:
            raise ValueError(
                "producer output width must match consumer input width"
            )
        if self._next_linear is not None:
            raise RuntimeError("W4A4Linear already has a packed consumer")
        if next_linear._consume_prepacked:
            raise RuntimeError("W4A4Linear already consumes another producer")
        self._next_linear = next_linear
        next_linear._consume_prepacked = True

    def accept_prepacked(self) -> None:
        if self.io_dtype != torch.float16:
            raise TypeError("prepacked W4A4 activation requires FP16 outer I/O")
        if self._consume_prepacked:
            raise RuntimeError("W4A4Linear already has a packed producer")
        self._consume_prepacked = True

    def _ensure_workspace(self, x: torch.Tensor) -> None:
        if (
            x.dtype != self.io_dtype
            or not x.is_cuda
            or not x.is_contiguous()
            or x.shape[-1] != self.in_features
        ):
            raise TypeError(
                "W4A4Linear input must be contiguous CUDA "
                f"{self.io_dtype} with "
                f"last dimension {self.in_features}"
            )
        rows = x.numel() // self.in_features
        key = (
            tuple(x.shape),
            x.device.type,
            x.device.index,
            x.dtype,
        )
        padded_rows = (rows + 7) // 8 * 8
        if self._workspace_key == key:
            if _p4_backend_name() is not None and self._p4_accumulator is None:
                self._p4_accumulator = torch.empty(
                    (padded_rows, self.out_features),
                    dtype=torch.int32,
                    device=x.device,
                )
            return
        self._packed_activation = torch.empty(
            padded_rows * (self.in_features // 2),
            dtype=torch.uint8,
            device=x.device,
        )
        self._output = torch.empty(
            (*x.shape[:-1], self.out_features),
            dtype=self.io_dtype,
            device=x.device,
        )
        self._p4_accumulator = (
            torch.empty(
                (padded_rows, self.out_features),
                dtype=torch.int32,
                device=x.device,
            )
            if _p4_backend_name() is not None
            else None
        )
        self._workspace_key = key

    def _forward_p4(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor],
        backend: str,
    ) -> torch.Tensor:
        from .p4_w4a4 import linear_out, linear_pipeline_out, pack_out_fp16

        assert self._packed_activation is not None
        assert self._output is not None
        assert self._p4_accumulator is not None
        assert self.quant_thresholds is not None
        padded_rows = self._p4_accumulator.shape[0]
        packed_input = self._packed_activation.view(
            padded_rows, self.in_features // 2
        )
        if not self._consume_prepacked:
            pack_out_fp16(
                x,
                self._packed_activation,
                self.quant_thresholds,
                self.dyht_alpha,
                self.dyht_beta,
                self.dyht_gamma,
                qmin=self.qmin,
                qmax=self.qmax,
                transform_mode=self.transform_mode,
            )
        if self._next_linear is not None and _p4_p3_aligned():
            self._next_linear._ensure_workspace(self._output)
            assert self._next_linear._packed_activation is not None
            assert self._next_linear.quant_thresholds is not None
            linear_pipeline_out(
                packed_input,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                residual,
                self._p4_accumulator,
                self._output,
                self._next_linear._packed_activation,
                self._next_linear.quant_thresholds,
                self._next_linear.dyht_alpha,
                self._next_linear.dyht_beta,
                self._next_linear.dyht_gamma,
                activation_scale=self.activation_scale,
                qmin=self._next_linear.qmin,
                qmax=self._next_linear.qmax,
                transform_mode=self._next_linear.transform_mode,
                backend=backend,
            )
        else:
            linear_out(
                packed_input,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                residual,
                self._p4_accumulator,
                self._output,
                activation_scale=self.activation_scale,
                backend=backend,
            )
        if self._next_linear is not None and not _p4_p3_aligned():
            self._next_linear._ensure_workspace(self._output)
            assert self._next_linear._packed_activation is not None
            assert self._next_linear.quant_thresholds is not None
            pack_out_fp16(
                self._output,
                self._next_linear._packed_activation,
                self._next_linear.quant_thresholds,
                self._next_linear.dyht_alpha,
                self._next_linear.dyht_beta,
                self._next_linear.dyht_gamma,
                qmin=self._next_linear.qmin,
                qmax=self._next_linear.qmax,
                transform_mode=self._next_linear.transform_mode,
            )
        return self._output

    def forward(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._ensure_workspace(x)
        p4_backend = _p4_backend_name()
        if p4_backend is not None:
            return self._forward_p4(x, residual, p4_backend)
        assert self._packed_activation is not None
        assert self._output is not None
        if self._next_linear is not None:
            self._next_linear._ensure_workspace(self._output)
            assert self._next_linear._packed_activation is not None
            assert self._next_linear.quant_thresholds is not None
            _linear_pipeline_out_fp16_custom_op(
                x,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                self.dyht_alpha,
                self.dyht_beta,
                self.dyht_gamma,
                residual,
                self._packed_activation,
                self._output,
                self.quant_thresholds,
                self._next_linear._packed_activation,
                self._next_linear.dyht_alpha,
                self._next_linear.dyht_beta,
                self._next_linear.dyht_gamma,
                self._next_linear.quant_thresholds,
                self.activation_scale,
                self.qmin,
                self.qmax,
                self.transform_mode,
                self._next_linear.activation_scale,
                self._next_linear.qmin,
                self._next_linear.qmax,
                self._next_linear.transform_mode,
                self._consume_prepacked,
            )
            return self._output
        if self._consume_prepacked:
            _linear_prepacked_out_fp16_custom_op(
                x,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                residual,
                self._packed_activation,
                self._output,
                self.quant_thresholds,
                self.activation_scale,
                self.qmin,
                self.qmax,
            )
            return self._output
        use_fused = self.transform_mode != 0 or residual is not None
        if use_fused:
            if self.io_dtype != torch.float16:
                raise TypeError(
                    "DyHT/ReLU/residual W4A4 fusion requires FP16 outer I/O"
                )
            _linear_fused_out_fp16_custom_op(
                x,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                self.dyht_alpha,
                self.dyht_beta,
                self.dyht_gamma,
                residual,
                self._packed_activation,
                self._output,
                self.quant_thresholds,
                self.activation_scale,
                self.qmin,
                self.qmax,
                self.transform_mode,
            )
        else:
            _linear_out_custom_op(
                x,
                self.packed_weight,
                self.weight_scale,
                self.bias,
                self._packed_activation,
                self._output,
                self.quant_thresholds,
                self.activation_scale,
                self.qmin,
                self.qmax,
            )
        return self._output


class W4A4Attention(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        input_quantizer: nn.Module,
        *,
        input_dyht: Optional[nn.Module] = None,
        fuse_residual: bool = False,
        tokens: int = 197,
    ):
        super().__init__()
        self.h = int(attention.h)
        self.dh = int(attention.dh)
        self.scale = float(attention.scale)
        self.qkv = W4A4Linear(
            attention.qkv,
            input_quantizer,
            input_dyht=input_dyht,
        )
        self.quan_q = attention.quan_q
        self.quan_k = attention.quan_k
        self.quan_v = attention.quan_v
        self.attn_quan = attention.attn_quan
        self.proj = W4A4Linear(attention.proj, attention.after_attn_quan)
        self.divisor_override = attention.divisor_override
        self.fuse_residual = fuse_residual
        self.tokens = int(tokens)
        if self.tokens not in (197, 1601, 3061):
            raise ValueError(
                "native P3 attention supports 197, 1601, or 3061 tokens, "
                f"got {self.tokens}"
            )
        native_int4_setting = os.environ.get(
            "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"
        )
        if native_int4_setting is None:
            # Compatibility with result scripts created before the native
            # signed-s4 Tensor Core path was named explicitly.
            native_int4_setting = os.environ.get(
                "BGEMM_QANN_W4A4_LOWPREC_ATTN", "0"
            )
        self.native_int4 = (
            attention.qkv.weight.dtype == torch.float16
            and native_int4_setting == "1"
        )
        self.attention_output_pack = (
            self.native_int4
            and os.environ.get(
                "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK", "1"
            )
            != "0"
        )
        if self.native_int4:
            for name, quantizer in (
                ("q_thresholds", attention.quan_q),
                ("k_thresholds", attention.quan_k),
                ("v_thresholds", attention.quan_v),
            ):
                scale, qmin, qmax = _quantizer_contract(quantizer)
                self.register_buffer(
                    name,
                    _fp16_quant_thresholds(scale, qmin, qmax)
                    .to(attention.qkv.weight.device)
                    .contiguous(),
                    persistent=False,
                )
            (
                attention_code_table,
                av_value_table,
                av_code_table,
            ) = _qann_attention_tables(attention, self.tokens)
            self.register_buffer(
                "attention_code_table",
                attention_code_table,
                persistent=False,
            )
            self.register_buffer(
                "av_value_table", av_value_table, persistent=False
            )
            self.register_buffer(
                "av_code_table", av_code_table, persistent=False
            )
            if self.attention_output_pack:
                self.proj.accept_prepacked()
        else:
            self.q_thresholds = None
            self.k_thresholds = None
            self.v_thresholds = None
            self.attention_code_table = None
            self.av_value_table = None
            self.av_code_table = None
        self._attention_workspace_device = None
        self._packed_q = None
        self._packed_k = None
        self._packed_v = None
        self._attention_output = None
        self._p4_qk_accumulator = None
        self._p4_packed_attention = None
        self._p4_av_accumulator = None

    def _ensure_attention_workspace(self, qkv: torch.Tensor) -> None:
        if (
            qkv.shape != (1, self.tokens, 2304)
            or qkv.dtype != torch.float16
            or not qkv.is_cuda
            or not qkv.is_contiguous()
        ):
            raise TypeError(
                "native INT4 attention requires contiguous FP16 "
                f"QKV with shape [1,{self.tokens},2304]"
            )
        key = (qkv.device.type, qkv.device.index, self.tokens)
        if self._attention_workspace_device == key:
            if (
                _p4_backend_name() is not None
                and self._p4_qk_accumulator is None
            ):
                self._allocate_p4_attention_workspace(qkv.device)
            return
        rows_padded = (self.tokens + 7) // 8 * 8
        k_padded = (self.tokens + 31) // 32 * 32
        self._packed_q = torch.empty(
            12 * rows_padded * 64 // 2, dtype=torch.uint8, device=qkv.device
        )
        self._packed_k = torch.empty_like(self._packed_q)
        self._packed_v = torch.empty(
            12 * 64 * k_padded // 2, dtype=torch.uint8, device=qkv.device
        )
        self._attention_output = torch.empty(
            (1, self.tokens, 768), dtype=torch.float16, device=qkv.device
        )
        if _p4_backend_name() is not None:
            self._allocate_p4_attention_workspace(qkv.device)
        self._attention_workspace_device = key

    def _allocate_p4_attention_workspace(self, device: torch.device) -> None:
        if self.tokens != 197:
            raise ValueError("P4 external attention backends only support 197 tokens")
        self._p4_qk_accumulator = torch.empty(
            (12, 200, 200), dtype=torch.int32, device=device
        )
        self._p4_packed_attention = torch.empty(
            (12, 200, 224 // 2), dtype=torch.uint8, device=device
        )
        self._p4_av_accumulator = torch.empty(
            (12, 200, 64), dtype=torch.int32, device=device
        )

    def _forward_p4_attention(
        self,
        qkv_raw: torch.Tensor,
        x: torch.Tensor,
        backend: str,
    ) -> torch.Tensor:
        from .p4_w4a4 import (
            attention_av_epilogue,
            attention_pack_qkv,
            attention_qk_epilogue,
            gemm_out,
        )

        assert self._packed_q is not None
        assert self._packed_k is not None
        assert self._packed_v is not None
        assert self._attention_output is not None
        assert self._p4_qk_accumulator is not None
        assert self._p4_packed_attention is not None
        assert self._p4_av_accumulator is not None
        assert self.q_thresholds is not None
        assert self.k_thresholds is not None
        assert self.v_thresholds is not None
        assert self.attention_code_table is not None
        assert self.av_value_table is not None
        assert self.av_code_table is not None
        attention_pack_qkv(
            qkv_raw,
            self.q_thresholds,
            self.k_thresholds,
            self.v_thresholds,
            self._packed_q,
            self._packed_k,
            self._packed_v,
        )
        gemm_out(
            self._packed_q.view(12, 200, 64 // 2),
            self._packed_k.view(12, 200, 64 // 2),
            self._p4_qk_accumulator,
            backend=backend,
        )
        attention_qk_epilogue(
            self._p4_qk_accumulator,
            self.attention_code_table,
            self._p4_packed_attention,
        )
        gemm_out(
            self._p4_packed_attention,
            self._packed_v.view(12, 64, 224 // 2),
            self._p4_av_accumulator,
            backend=backend,
        )
        self.proj._ensure_workspace(self._attention_output)
        assert self.proj._packed_activation is not None
        attention_av_epilogue(
            self._p4_av_accumulator,
            self.av_value_table,
            self.av_code_table,
            self._attention_output,
            self.proj._packed_activation,
            write_projection_packed=self.attention_output_pack,
        )
        return self.proj(
            self._attention_output,
            residual=x if self.fuse_residual else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv_raw = self.qkv(x)
        if self.native_int4:
            self._ensure_attention_workspace(qkv_raw)
            assert self._packed_q is not None
            assert self._packed_k is not None
            assert self._packed_v is not None
            assert self._attention_output is not None
            assert self.q_thresholds is not None
            assert self.k_thresholds is not None
            assert self.v_thresholds is not None
            assert self.attention_code_table is not None
            assert self.av_value_table is not None
            assert self.av_code_table is not None
            p4_backend = _p4_backend_name()
            if p4_backend is not None:
                return self._forward_p4_attention(qkv_raw, x, p4_backend)
            self.proj._ensure_workspace(self._attention_output)
            assert self.proj._packed_activation is not None
            _attention_out_fp16_custom_op(
                qkv_raw,
                self.q_thresholds,
                self.k_thresholds,
                self.v_thresholds,
                self.attention_code_table,
                self.av_value_table,
                self.av_code_table,
                self._packed_q,
                self._packed_k,
                self._packed_v,
                self._attention_output,
                self.proj._packed_activation,
                self.attention_output_pack,
            )
            return self.proj(
                self._attention_output,
                residual=x if self.fuse_residual else None,
            )
        qkv = (
            qkv_raw
            .reshape(batch, tokens, 3, self.h, self.dh)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q = self.quan_q(q)
        k = self.quan_k(k)
        v = self.quan_v(v)
        attention = (q * self.scale) @ k.transpose(-2, -1)
        attention = self.attn_quan(
            attention / (self.divisor_override or tokens)
        )
        av = attention @ v
        projection_input = av.transpose(1, 2).reshape(
            batch, tokens, channels
        )
        return self.proj(
            projection_input,
            residual=x if self.fuse_residual else None,
        )


class W4A4Mlp(nn.Module):
    def __init__(
        self,
        mlp: nn.Module,
        input_quantizer: nn.Module,
        *,
        input_dyht: Optional[nn.Module] = None,
        fuse_residual: bool = False,
    ):
        super().__init__()
        self.fc1 = W4A4Linear(
            mlp.fc1,
            input_quantizer,
            input_dyht=input_dyht,
        )
        self.fc2 = W4A4Linear(
            mlp.fc2[0],
            mlp.act[1],
            relu_input=input_dyht is not None,
        )
        self.fuse_residual = fuse_residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        if self.fc2.transform_mode == 0:
            hidden = F.relu(hidden)
        return self.fc2(
            hidden, residual=x if self.fuse_residual else None
        )


class W4A4Block(nn.Module):
    def __init__(self, block: nn.Module, *, tokens: int = 197):
        super().__init__()
        self.fuse_outer = (
            block.attn.qkv.weight.dtype == torch.float16
            and os.environ.get("BGEMM_QANN_W4A4_FUSE_OUTER", "1") != "0"
        )
        if self.fuse_outer:
            self.norm1_dyht = None
            self.norm2_dyht = None
            self.attn = W4A4Attention(
                block.attn,
                block.norm1[1],
                input_dyht=block.norm1[0],
                fuse_residual=True,
                tokens=tokens,
            )
            self.mlp = W4A4Mlp(
                block.mlp,
                block.norm2[1],
                input_dyht=block.norm2[0],
                fuse_residual=True,
            )
        else:
            self.norm1_dyht = block.norm1[0]
            self.attn = W4A4Attention(block.attn, block.norm1[1], tokens=tokens)
            self.norm2_dyht = block.norm2[0]
            self.mlp = W4A4Mlp(block.mlp, block.norm2[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fuse_outer:
            return self.mlp(self.attn(x))
        assert self.norm1_dyht is not None
        assert self.norm2_dyht is not None
        x = x + self.attn(self.norm1_dyht(x))
        return x + self.mlp(self.norm2_dyht(x))


def convert_qann_to_w4a4_(model: nn.Module) -> nn.Module:
    """Replace all 48 block Linears and their four producer quantizers."""

    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, nn.ModuleList):
        raise TypeError("expected a QViT model with ModuleList blocks")
    tokens = int(getattr(model, "pos_embed").shape[1])
    for index, block in enumerate(list(blocks)):
        blocks[index] = W4A4Block(block, tokens=tokens)
    use_pipeline = (
        os.environ.get("BGEMM_QANN_W4A4_PIPELINE_PACK", "1") != "0"
        and all(
            isinstance(block, W4A4Block) and block.fuse_outer
            for block in blocks
        )
    )
    if use_pipeline:
        for index, block in enumerate(blocks):
            block.attn.proj.pipeline_to(block.mlp.fc1)
            block.mlp.fc1.pipeline_to(block.mlp.fc2)
            if index + 1 < len(blocks):
                block.mlp.fc2.pipeline_to(blocks[index + 1].attn.qkv)
    return model
