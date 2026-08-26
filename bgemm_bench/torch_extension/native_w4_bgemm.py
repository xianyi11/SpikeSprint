"""Native signed W4 x A2 P/N BMMA operators.

W4 values use four two's-complement planes with coefficients
``{1, 2, 4, -8}``.  Activations retain the signed ternary A2 contract and are
evaluated as ``W @ positive - W @ negative``.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from numbers import Real
from typing import Optional, Sequence, Tuple

import torch

from .dyht_stbif_pack import DyHTEndpointSTBIFPackState
from .native_bgemm import (
    NativeLinearStats,
    PackedA2,
    _check_packed_activation_storage,
    _checked_activation_scale,
    _require_supported_device,
    _round_up,
    load_native_extension,
    validate_ternary_input,
)
from .stbif_pack import STBIFPackWorkspace


@functools.lru_cache(maxsize=1)
def _projection_w4a1_dispatch_api():
    # Delayed import avoids a module cycle: projection_w4a1 consumes PackedW4
    # from this module.  Returning the bound C++ extension also keeps the hot
    # path free of repeated Python import and wrapper validation overhead.
    from .projection_w4a1 import (
        PRODUCTION_LAYER_VARIANT,
        VARIANTS,
        load_projection_extension,
    )

    return load_projection_extension(), PRODUCTION_LAYER_VARIANT, VARIANTS


@dataclass(frozen=True)
class PackedW4:
    """Four two's-complement W4 planes in BMMA fragment-major layout."""

    data: torch.Tensor
    in_features: int
    out_features: int
    padded_in_features: int
    padded_out_features: int
    s8_data: Optional[torch.Tensor] = None
    s8_int4_data: Optional[torch.Tensor] = None
    s81_mma_data: Optional[torch.Tensor] = None

    @property
    def packed_bytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def s8_packed_bytes(self) -> int:
        tensors = (self.s8_data, self.s8_int4_data, self.s81_mma_data)
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in tensors
            if tensor is not None
        )


@dataclass
class W4A2STBIFState:
    """Persistent state for the single-timestep fused FC1 epilogue."""

    voltage: torch.Tensor
    tracer: torch.Tensor
    current_step: int = 0

    @classmethod
    def create(
        cls,
        activation: PackedA2,
        out_features: int,
        *,
        voltage_dtype: Optional[torch.dtype] = None,
    ) -> "W4A2STBIFState":
        output_shape = _fused_output_shape(activation, out_features)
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
        if voltage_dtype is None:
            voltage_dtype = (
                torch.float16
                if variant in {
                    "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                    "S8", "S8.1", "S8.3",
                }
                else torch.float32
            )
        if voltage_dtype not in (torch.float16, torch.float32):
            raise ValueError("voltage_dtype must be torch.float16 or torch.float32")
        voltage_options = {
            "dtype": voltage_dtype,
            "device": activation.positive.device,
        }
        return cls(
            voltage=torch.full(output_shape, 0.5, **voltage_options),
            tracer=torch.zeros(
                output_shape,
                dtype=(
                    torch.int8
                    if variant in {
                        "S2", "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1",
                        "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3",
                    }
                    else torch.float32
                ),
                device=activation.positive.device,
            ),
        )

    def reset_(self, *, eager: bool = False) -> None:
        if eager:
            self.voltage.fill_(0.5)
            self.tracer.zero_()
        self.current_step = 0


@dataclass(frozen=True)
class W4A2STBIFPackWorkspace:
    """Fixed-address P/N output storage for the fused single-step path.

    Occupancy metadata is conservatively marked fully active. This makes the
    returned ``PackedA2`` correct for every downstream mode while keeping this
    FC1 prototype focused on eliminating the dense hidden activation write.
    """

    positive: torch.Tensor
    negative: torch.Tensor
    coarse_flags: torch.Tensor
    fine_flags: torch.Tensor
    positive_fine_flags: torch.Tensor
    negative_fine_flags: torch.Tensor
    tile_list: torch.Tensor
    tile_count: torch.Tensor
    input_shape: Tuple[int, ...]
    rows: int
    out_features: int
    padded_rows: int
    s8_counts: Optional[torch.Tensor]
    s8_entries: Optional[torch.Tensor]
    s8_segment_counts: Optional[torch.Tensor]
    s8_segment_entries: Optional[torch.Tensor]
    s8_row_headers: Optional[torch.Tensor]
    s8_row_entries: Optional[torch.Tensor]
    s83_row_headers: Optional[torch.Tensor]
    s83_row_k_indices: Optional[torch.Tensor]
    s83_row_masks: Optional[torch.Tensor]
    s81_k64_flags: Optional[torch.Tensor]
    s81_int4_fragments: Optional[torch.Tensor]
    s9_block_state: Optional[torch.Tensor]
    s9_density_tags: Optional[torch.Tensor]
    s9_previous_density_tags: Optional[torch.Tensor]

    @classmethod
    def create(
        cls,
        activation: PackedA2,
        out_features: int,
        *,
        s9_schedule: Optional[bool] = None,
    ) -> "W4A2STBIFPackWorkspace":
        output_shape = _fused_output_shape(activation, out_features)
        rows = math.prod(output_shape[:-1])
        padded_rows = _round_up(rows, 128)
        mb = padded_rows // 128
        kt = out_features // 512
        device = activation.positive.device
        int_options = {"dtype": torch.int32, "device": device}
        byte_options = {"dtype": torch.uint8, "device": device}
        tile_row = torch.arange(kt, **int_options)
        variant = os.environ.get("BGEMM_SNN_OPT_VARIANT", "S1").upper()
        s8_format = os.environ.get("BGEMM_S8_FORMAT", "rowslab").lower()
        if variant == "S8" and s8_format not in {"csr", "rowslab"}:
            raise ValueError("BGEMM_S8_FORMAT must be csr or rowslab")
        use_s8_csr = variant == "S8" and s8_format == "csr"
        use_s8_rowslab = variant == "S8" and s8_format == "rowslab"
        use_s83_rowslab = variant == "S8.3"
        requested_s9_schedule = (
            os.environ.get("BGEMM_S9_ENABLE", "0") == "1"
            and os.environ.get("BGEMM_S9_LOCAL_CONSUMER", "0") != "1"
            and out_features == 3072
        )
        if s9_schedule is not None:
            requested_s9_schedule = requested_s9_schedule and s9_schedule
        use_s9_schedule = requested_s9_schedule
        use_s9_tags = (
            os.environ.get("BGEMM_S9_ENABLE", "0") == "1"
            and out_features == 3072
        )
        if s9_schedule is not None:
            use_s9_tags = use_s9_tags and s9_schedule
        s8_groups = (rows + 7) // 8
        s8_segments = out_features // 32
        s83_groups = (rows + 31) // 32
        return cls(
            positive=torch.empty(padded_rows * (out_features // 32), **int_options),
            negative=torch.empty(padded_rows * (out_features // 32), **int_options),
            coarse_flags=torch.ones((mb, kt), **byte_options),
            fine_flags=torch.ones((mb * 8, kt * 2), **byte_options),
            positive_fine_flags=torch.ones((mb * 8, kt * 2), **byte_options),
            negative_fine_flags=torch.ones((mb * 8, kt * 2), **byte_options),
            tile_list=tile_row.expand(mb, kt).contiguous(),
            tile_count=torch.full((mb,), kt, **int_options),
            input_shape=output_shape,
            rows=rows,
            out_features=out_features,
            padded_rows=padded_rows,
            # S8 keeps deterministic K32 producer segments, then a parallel
            # compactor materializes true int32 CSR. Capacity stays fixed for
            # CUDA Graph address stability; only row_ptr[-1] entries are live.
            s8_counts=(
                torch.empty((s8_groups + 1,), **int_options)
                if use_s8_csr
                else None
            ),
            s8_entries=(
                torch.empty((s8_groups * out_features,), **int_options)
                if use_s8_csr
                else None
            ),
            s8_segment_counts=(
                torch.empty(
                    (s8_groups, s8_segments), **int_options
                )
                if use_s8_csr
                else None
            ),
            s8_segment_entries=(
                torch.empty(
                    (s8_groups, s8_segments, 32), **int_options
                )
                if use_s8_csr
                else None
            ),
            s8_row_headers=(
                torch.zeros((s8_groups,), **int_options)
                if use_s8_rowslab
                else None
            ),
            s8_row_entries=(
                torch.empty(
                    (s8_groups, out_features), **int_options
                )
                if use_s8_rowslab
                else None
            ),
            s83_row_headers=(
                torch.zeros((s83_groups,), **int_options)
                if use_s83_rowslab
                else None
            ),
            s83_row_k_indices=(
                torch.empty(
                    (s83_groups, out_features),
                    dtype=torch.int16,
                    device=device,
                )
                if use_s83_rowslab
                else None
            ),
            s83_row_masks=(
                torch.empty(
                    (s83_groups, out_features),
                    dtype=torch.int64,
                    device=device,
                )
                if use_s83_rowslab
                else None
            ),
            s81_k64_flags=(
                torch.zeros(
                    (padded_rows // 16, out_features // 64),
                    **byte_options,
                )
                if variant == "S8.1"
                else None
            ),
            s81_int4_fragments=(
                torch.empty(
                    (padded_rows // 16, out_features // 64, 32, 4),
                    **int_options,
                )
                if variant == "S8.1"
                else None
            ),
            s9_block_state=(
                torch.zeros(
                    (padded_rows // 16, out_features // 256),
                    **int_options,
                )
                if use_s9_schedule
                else None
            ),
            s9_density_tags=(
                torch.zeros(
                    (padded_rows // 16, out_features // 256),
                    **byte_options,
                )
                if use_s9_tags
                else None
            ),
            s9_previous_density_tags=(
                torch.zeros(
                    (padded_rows // 16, out_features // 256),
                    **byte_options,
                )
                if use_s9_tags
                else None
            ),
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
            input_shape=self.input_shape,
            rows=self.rows,
            in_features=self.out_features,
            padded_rows=self.padded_rows,
            padded_in_features=self.out_features,
            activation_scale=float(activation_scale),
        )


def _fused_output_shape(
    activation: PackedA2, out_features: int
) -> Tuple[int, ...]:
    if not isinstance(activation, PackedA2):
        raise TypeError(
            f"activation must be PackedA2, got {type(activation).__name__}"
        )
    if isinstance(out_features, bool) or not isinstance(out_features, int):
        raise TypeError("out_features must be a Python integer")
    if out_features <= 0 or out_features % 512 != 0:
        raise ValueError(
            "the fused W4/ST-BIF path requires out_features divisible by 512"
        )
    if (
        not isinstance(activation.input_shape, tuple)
        or len(activation.input_shape) < 2
    ):
        raise ValueError("activation.input_shape must have rank at least two")
    return (*activation.input_shape[:-1], out_features)


def _checked_stbif_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError("threshold must be a Python real number")
    value = float(threshold)
    if (
        not math.isfinite(value)
        or value <= 0.0
        or value > float(torch.finfo(torch.float32).max)
    ):
        raise ValueError(
            "threshold must be finite, positive, and representable as float32"
        )
    return value


def pack_w4(qweight: torch.Tensor, *, validate: bool = True) -> PackedW4:
    """Pack CUDA int8 ``[N,K]`` signed W4 codes into four BMMA planes."""

    if qweight.ndim != 2:
        raise ValueError(f"qweight must have shape [N,K], got {tuple(qweight.shape)}")
    if qweight.dtype != torch.int8:
        raise TypeError(f"qweight must be torch.int8, got {qweight.dtype}")
    _require_supported_device(qweight.device)
    out_features, in_features = map(int, qweight.shape)
    if out_features <= 0 or in_features <= 0:
        raise ValueError("qweight dimensions must be nonzero")
    if validate:
        qmin, qmax = torch.aminmax(qweight)
        qmin_i, qmax_i = int(qmin.item()), int(qmax.item())
        if qmin_i < -8 or qmax_i > 7:
            raise ValueError(
                f"qweight is not signed W4: observed range [{qmin_i}, {qmax_i}]"
            )

    contiguous = qweight.contiguous()
    extension = load_native_extension()
    packed_data = extension.pack_w4(contiguous)
    variant = os.environ.get("BGEMM_SNN_OPT_VARIANT", "S1").upper()
    s8_data = extension.pack_w4_s8(contiguous) if variant == "S8" else None
    s8_int4_data = (
        extension.pack_w4_s8_int4(contiguous)
        if variant in {"S8", "S8.3"}
        else None
    )
    s81_mma_data = (
        extension.pack_w4_s81_mma(contiguous)
        if variant == "S8.1"
        else None
    )
    return PackedW4(
        data=packed_data,
        in_features=in_features,
        out_features=out_features,
        padded_in_features=_round_up(in_features, 512),
        padded_out_features=_round_up(out_features, 64),
        s8_data=s8_data,
        s8_int4_data=s8_int4_data,
        s81_mma_data=s81_mma_data,
    )


def _check_weight_storage(packed: PackedW4) -> None:
    if not isinstance(packed, PackedW4):
        raise TypeError(f"packed must be PackedW4, got {type(packed).__name__}")
    if packed.data.dtype != torch.int32 or packed.data.ndim != 2:
        raise TypeError("PackedW4.data must be a 2-D torch.int32 tensor")
    if not packed.data.is_contiguous():
        raise ValueError("PackedW4.data must be contiguous")
    if int(packed.data.shape[0]) != 4:
        raise ValueError("PackedW4.data must contain exactly four W4 bitplanes")
    expected_words = packed.padded_out_features * (packed.padded_in_features // 32)
    if int(packed.data.shape[1]) != expected_words:
        raise ValueError(
            f"PackedW4.data has {packed.data.shape[1]} words/plane, "
            f"expected {expected_words}"
        )


def _check_scale_bias(
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    packed: PackedW4,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if weight_scale.dtype != dtype or weight_scale.numel() != packed.out_features:
        raise TypeError(
            f"weight_scale must be {dtype} with {packed.out_features} elements"
        )
    if weight_scale.device != device:
        raise ValueError("weight_scale must share the operator CUDA device")
    if bias is not None:
        if bias.dtype != dtype or bias.numel() != packed.out_features:
            raise TypeError(
                f"bias must be {dtype} with {packed.out_features} elements"
            )
        if bias.device != device:
            raise ValueError("bias must share the operator CUDA device")
    return weight_scale.contiguous().view(-1), (
        None if bias is None else bias.contiguous().view(-1)
    )


def _linear_impl(
    input: torch.Tensor,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation_scale: float,
    *,
    sparse: bool,
    validate_input: bool,
    collect_stats: bool,
):
    _check_weight_storage(packed)
    if input.ndim < 2 or int(input.shape[-1]) != packed.in_features:
        raise ValueError(
            f"input last dimension must be {packed.in_features}, got {tuple(input.shape)}"
        )
    if input.dtype != torch.float32:
        raise TypeError(f"input must be torch.float32, got {input.dtype}")
    _require_supported_device(input.device)
    if input.device != packed.device:
        raise ValueError("input and packed weights must share a CUDA device")
    activation_scale = _checked_activation_scale(activation_scale)
    if validate_input and not validate_ternary_input(input, activation_scale):
        raise ValueError(
            "input contains values outside {-activation_scale, 0, +activation_scale}"
        )
    weight_scale, bias = _check_scale_bias(
        weight_scale, bias, packed, input.device
    )
    return load_native_extension().w4a2_linear(
        input.contiguous(),
        packed.data,
        weight_scale,
        bias,
        float(activation_scale),
        packed.in_features,
        packed.out_features,
        bool(sparse),
        bool(collect_stats),
    )


def w4a2_linear(
    input: torch.Tensor,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_scale: float = 1.0,
    *,
    sparse: bool = False,
    validate_input: bool = True,
) -> torch.Tensor:
    """Compute fused signed W4 x ternary A2 linear output."""

    output, _ = _linear_impl(
        input,
        packed,
        weight_scale,
        bias,
        activation_scale,
        sparse=sparse,
        validate_input=validate_input,
        collect_stats=False,
    )
    return output


def w4a2_linear_with_stats(
    input: torch.Tensor,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_scale: float = 1.0,
    *,
    sparse: bool = False,
    validate_input: bool = True,
) -> Tuple[torch.Tensor, NativeLinearStats]:
    """Run W4A2 and synchronously return coarse K-tile activity evidence."""

    output, active_tiles_device = _linear_impl(
        input,
        packed,
        weight_scale,
        bias,
        activation_scale,
        sparse=sparse,
        validate_input=validate_input,
        collect_stats=True,
    )
    rows = input.numel() // packed.in_features
    total_tiles = _round_up(rows, 128) // 128 * (packed.padded_in_features // 512)
    active_tiles = int(active_tiles_device.item()) if sparse else total_tiles
    return output, NativeLinearStats(active_tiles, total_tiles)


def _check_packed_activation(
    activation: PackedA2,
    packed: PackedW4,
    *,
    validate_packed: bool,
) -> float:
    if validate_packed:
        _check_weight_storage(packed)
    elif not isinstance(packed, PackedW4):
        raise TypeError(f"packed must be PackedW4, got {type(packed).__name__}")
    return _check_packed_activation_storage(
        activation,
        in_features=packed.in_features,
        device=packed.device,
        validate_storage=validate_packed,
    )


def w4a2_linear_packed(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    sparse: bool = False,
    sparsity: Optional[str] = None,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume reusable A2 P/N planes with a signed W4 weight operand.

    ``validate_packed=False`` is reserved for activations and cached weights
    produced by trusted native packers. Public calls validate both packed
    structures in Python; the CUDA extension retains its own boundary checks.
    """

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if weight_scale.dtype not in (torch.float32, torch.float16):
        raise TypeError(
            "packed W4A2 weight_scale must be torch.float32 or torch.float16"
        )
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=weight_scale.dtype,
    )
    modes = {"dense": 0, "coarse": 1, "fine": 2, "sign_aware": 3}
    if sparsity is None:
        sparsity = "coarse" if sparse else "dense"
    elif sparse and sparsity != "coarse":
        raise ValueError("sparse=True may only be combined with sparsity='coarse'")
    if sparsity not in modes:
        raise ValueError("sparsity must be one of: dense, coarse, fine, sign_aware")
    if weight_scale.dtype == torch.float16 and sparsity != "dense":
        raise ValueError("the FP16 W4A2 epilogue requires sparsity='dense'")

    output_2d = load_native_extension().w4a2_linear_packed(
        activation.positive,
        activation.negative,
        packed.data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        modes[sparsity],
        activation.tile_list,
        activation.tile_count,
        activation.fine_flags,
        activation.positive_fine_flags,
        activation.negative_fine_flags,
    )
    return output_2d.view(*activation.input_shape[:-1], packed.out_features)


def w4a1_linear_packed(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    polarity: str,
    validate_packed: bool = True,
    validate_binary: bool = True,
) -> torch.Tensor:
    """Consume one scheduled A1 plane with the S9 W4A1 K256 kernel.

    ``polarity`` is explicit because the packed bits encode only occupancy:
    ``"positive"`` computes ``W @ P`` and ``"negative"`` computes
    ``-W @ N``.  With ``validate_binary=True`` the unused A2 plane is checked
    synchronously, preventing a ternary tile from being silently truncated.
    Trusted S9 producers should disable both validations on the hot path.
    """

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if polarity not in {"positive", "negative"}:
        raise ValueError("polarity must be 'positive' or 'negative'")
    if weight_scale.dtype != torch.float16:
        raise TypeError("the S9 W4A1 consumer requires torch.float16 weight_scale")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    if activation.rows != 197 or activation.in_features not in (768, 3072):
        raise ValueError(
            "the S9 W4A1 consumer currently requires rows=197 and K=768 or 3072"
        )

    if polarity == "positive":
        selected = activation.positive
        unused_flags = activation.negative_fine_flags
        sign = 1
    else:
        selected = activation.negative
        unused_flags = activation.positive_fine_flags
        sign = -1
    if validate_binary and bool(torch.any(unused_flags).item()):
        raise ValueError(
            f"W4A1 {polarity} dispatch requires the opposite activation plane "
            "to be empty"
        )

    projection_variant = os.environ.get(
        "BGEMM_PROJECTION_W4A1_VARIANT", ""
    ).strip()
    if (
        projection_variant.upper() not in {"", "0", "OFF"}
        and polarity == "positive"
        and activation.rows == 197
        and activation.in_features == 768
        and packed.in_features == 768
        and packed.out_features == 768
        and torch.cuda.get_device_capability(activation.device) == (8, 7)
    ):
        projection_extension, production_variant, projection_variants = (
            _projection_w4a1_dispatch_api()
        )

        selected_variant = (
            production_variant
            if projection_variant.upper() == "AUTO"
            else projection_variant.lower()
        )
        if selected_variant not in projection_variants:
            raise ValueError(
                "BGEMM_PROJECTION_W4A1_VARIANT must be AUTO, OFF, or one of "
                f"{tuple(projection_variants)}, got {projection_variant!r}"
            )
        output = torch.empty(
            (activation.rows, packed.out_features),
            dtype=torch.float16,
            device=activation.device,
        )
        projection_extension.linear_out(
            activation.positive,
            packed.data,
            weight_scale,
            bias,
            output,
            float(activation_scale),
            projection_variants[selected_variant],
        )
        return output.view(
            *activation.input_shape[:-1], packed.out_features
        )

    output_2d = load_native_extension().w4a1_linear_packed(
        selected,
        selected,
        activation.tile_count,
        None,
        None,
        packed.data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        sign,
    )
    return output_2d.view(*activation.input_shape[:-1], packed.out_features)


def w4a1_linear_packed_dynamic(
    activation: PackedA2,
    density_tags: Optional[torch.Tensor],
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    binary_only: bool = False,
    local_schedule: bool = False,
    partial_counts: bool = False,
    byte_tags: bool = False,
    rollback_voltage: Optional[torch.Tensor] = None,
    rollback_tracer: Optional[torch.Tensor] = None,
    validate_packed: bool = True,
    validate_tags: bool = True,
) -> torch.Tensor:
    """Run the S9 per-M16xK256 dynamic consumer.

    Tag bit 0 enables the positive plane and bit 1 enables the negative plane.
    The producer must already have applied S9 suppression/rollback semantics;
    this consumer changes only activation-plane loads and BMMA issue count.
    """

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if weight_scale.dtype != torch.float16:
        raise TypeError("the S9 W4A1 consumer requires torch.float16 weight_scale")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    if activation.rows != 197 or activation.in_features not in (768, 3072):
        raise ValueError(
            "the S9 dynamic consumer currently requires rows=197 and K=768 or 3072"
        )
    k256_tiles = (activation.in_features + 255) // 256
    expected_shape = (
        (activation.padded_rows // 16, k256_tiles, 4)
        if partial_counts
        else (activation.padded_rows // 16, k256_tiles)
        if byte_tags
        else (activation.padded_rows // 16,)
    )
    if not local_schedule and (
        not isinstance(density_tags, torch.Tensor)
        or density_tags.dtype != (torch.uint8 if byte_tags else torch.int32)
        or tuple(density_tags.shape) != expected_shape
        or not density_tags.is_contiguous()
        or density_tags.device != activation.device
    ):
        raise ValueError(
            "density_tags must be packed contiguous CUDA int32 with shape "
            f"{expected_shape}"
        )
    if local_schedule and density_tags is None:
        # Mode 4 derives the four-state tag from the two staged activation
        # planes. Standalone calls may omit the output TagWord workspace.
        density_tags = torch.empty(expected_shape, device=activation.device,
                                   dtype=torch.int32)
    if validate_tags and not local_schedule and not partial_counts and not byte_tags:
        valid_mask = (1 << (2 * k256_tiles)) - 1
        if bool(torch.any(torch.bitwise_and(density_tags, ~valid_mask)).item()):
            raise ValueError("packed density_tags contain bits beyond logical K256 tags")
    if (rollback_voltage is None) != (rollback_tracer is None):
        raise ValueError("rollback_voltage and rollback_tracer must be supplied together")
    if rollback_voltage is not None:
        expected_state = activation.rows * activation.in_features
        if (
            rollback_voltage.dtype != torch.float16
            or rollback_tracer.dtype != torch.int8
            or not rollback_voltage.is_cuda
            or not rollback_tracer.is_cuda
            or not rollback_voltage.is_contiguous()
            or not rollback_tracer.is_contiguous()
            or rollback_voltage.device != activation.device
            or rollback_tracer.device != activation.device
            or rollback_voltage.numel() != expected_state
            or rollback_tracer.numel() != expected_state
        ):
            raise ValueError(
                "binary rollback requires contiguous FP16 voltage and INT8 tracer "
                "with rows*in_features elements on the activation device"
            )

    output_2d = load_native_extension().w4a1_linear_packed(
        activation.positive,
        activation.negative,
        density_tags,
        rollback_voltage,
        rollback_tracer,
        packed.data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        4 if local_schedule
        else (7 if byte_tags else (6 if partial_counts else (3 if binary_only else 2))),
    )
    return output_2d.view(*activation.input_shape[:-1], packed.out_features)


def s9_schedule_packed_(
    activation: PackedA2,
    density_tags: torch.Tensor,
    *,
    voltage: Optional[torch.Tensor],
    tracer: torch.Tensor,
    output_layout: str = "identity",
    heads: int = 1,
    tokens: int = 1,
    head_dim: int = 1,
    binary_count: int = 512,
) -> torch.Tensor:
    """Apply the S9-Aggressive scheduler in place to packed P/N and state.

    The CUDA kernel counts every M16xK256 block, emits one packed 2-bit TagWord
    per M16 row group, clears the suppressed polarity, and rolls suppressed
    spikes back into FP16 voltage / INT8 tracer state.  ``voltage=None`` is the
    S7 endpoint form where voltage is implicit in cumulative input and tracer.
    """

    if output_layout not in {"identity", "heads_to_channels"}:
        raise ValueError("output_layout must be identity or heads_to_channels")
    expected_tags = (activation.padded_rows // 16,)
    if (
        density_tags.dtype != torch.int32
        or tuple(density_tags.shape) != expected_tags
        or not density_tags.is_contiguous()
        or density_tags.device != activation.device
    ):
        raise ValueError(
            "density_tags must be contiguous CUDA int32 with shape "
            f"{expected_tags}"
        )
    state_elements = activation.rows * activation.in_features
    if (
        tracer.dtype != torch.int8
        or not tracer.is_cuda
        or not tracer.is_contiguous()
        or tracer.device != activation.device
        or tracer.numel() != state_elements
    ):
        raise TypeError(
            "S9 tracer must be contiguous CUDA int8 with one element per "
            "logical activation"
        )
    if voltage is not None and (
        voltage.dtype != torch.float16
        or not voltage.is_cuda
        or not voltage.is_contiguous()
        or voltage.device != activation.device
        or voltage.numel() != state_elements
    ):
        raise TypeError(
            "S9 voltage must be contiguous CUDA float16 with one element per "
            "logical activation"
        )
    if isinstance(binary_count, bool) or not isinstance(binary_count, int):
        raise TypeError("binary_count must be an integer")
    if not 1 <= binary_count <= 4096:
        raise ValueError("binary_count must be in [1,4096]")

    load_native_extension().s9_schedule_packed(
        activation.positive,
        activation.negative,
        activation.positive_fine_flags,
        activation.negative_fine_flags,
        activation.fine_flags,
        density_tags,
        voltage,
        tracer,
        activation.rows,
        activation.in_features,
        0 if output_layout == "identity" else 1,
        int(heads),
        int(tokens),
        int(head_dim),
        binary_count,
    )
    return density_tags


def s9_rollback_batched_(
    activations: Sequence[PackedA2],
    density_tags: Sequence[torch.Tensor],
    voltages: Sequence[torch.Tensor],
    tracers: Sequence[torch.Tensor],
) -> None:
    """Apply all deferred FC1 state rollbacks in one CUDA launch."""

    layers = len(activations)
    if not 0 < layers <= 12:
        raise ValueError("S9 batched rollback requires 1..12 layers")
    if not (len(density_tags) == len(voltages) == len(tracers) == layers):
        raise ValueError("S9 batched rollback sequences must have equal lengths")
    rows = activations[0].rows
    in_features = activations[0].in_features
    if rows != 197 or in_features != 3072:
        raise ValueError("S9 batched rollback currently requires rows=197, K=3072")
    for activation, tags, voltage, tracer in zip(
        activations, density_tags, voltages, tracers
    ):
        if activation.rows != rows or activation.in_features != in_features:
            raise ValueError("all deferred S9 activations must share one geometry")
        if (
            tags.dtype != torch.uint8
            or tags.numel() != (activation.padded_rows // 16) * 12
            or not tags.is_cuda
            or not tags.is_contiguous()
            or voltage.dtype != torch.float16
            or tracer.dtype != torch.int8
            or voltage.numel() != rows * in_features
            or tracer.numel() != rows * in_features
            or not voltage.is_cuda
            or not tracer.is_cuda
            or not voltage.is_contiguous()
            or not tracer.is_contiguous()
        ):
            raise ValueError("invalid S9 deferred rollback tensor")
    load_native_extension().s9_rollback_batched(
        [activation.positive for activation in activations],
        [activation.negative for activation in activations],
        list(density_tags),
        list(voltages),
        list(tracers),
        rows,
        in_features,
        False,
    )


def s9_retained_commit_batched_(
    activations: Sequence[PackedA2],
    density_tags: Sequence[torch.Tensor],
    voltages: Sequence[torch.Tensor],
    tracers: Sequence[torch.Tensor],
) -> None:
    """Commit only tag-retained FC1 spikes in one end-of-step launch."""

    layers = len(activations)
    if not 0 < layers <= 12:
        raise ValueError("S9 retained commit requires 1..12 layers")
    if not (len(density_tags) == len(voltages) == len(tracers) == layers):
        raise ValueError("S9 retained commit sequences must have equal lengths")
    rows = activations[0].rows
    in_features = activations[0].in_features
    if rows != 197 or in_features != 3072:
        raise ValueError("S9 retained commit currently requires rows=197, K=3072")
    for activation, tags, voltage, tracer in zip(
        activations, density_tags, voltages, tracers
    ):
        if activation.rows != rows or activation.in_features != in_features:
            raise ValueError("all S9 retained activations must share one geometry")
        if (
            tags.dtype != torch.uint8
            or tags.numel() != (activation.padded_rows // 16) * 12
            or not tags.is_cuda
            or not tags.is_contiguous()
            or voltage.dtype != torch.float16
            or tracer.dtype != torch.int8
            or voltage.numel() != rows * in_features
            or tracer.numel() != rows * in_features
            or not voltage.is_cuda
            or not tracer.is_cuda
            or not voltage.is_contiguous()
            or not tracer.is_contiguous()
        ):
            raise ValueError("invalid S9 retained state tensor")
    load_native_extension().s9_rollback_batched(
        [activation.positive for activation in activations],
        [activation.negative for activation in activations],
        list(density_tags),
        list(voltages),
        list(tracers),
        rows,
        in_features,
        True,
    )


def w4a1_linear_packed_adaptive(
    activation: PackedA2,
    density_tags: Optional[torch.Tensor],
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    local_schedule: bool = False,
    partial_counts: bool = False,
    byte_tags: bool = False,
    rollback_voltage: Optional[torch.Tensor] = None,
    rollback_tracer: Optional[torch.Tensor] = None,
    policy: str = "aggressive",
    validate_packed: bool = True,
    validate_tags: bool = True,
) -> torch.Tensor:
    """Apply the measured S9 shape-static routing policy.

    The measured aggressive policy schedules only the sparse FC1 output. Sparse
    M16xK256 blocks dynamically select their majority polarity while denser
    blocks retain both planes, so the consumer implements all four tags instead
    of degenerating into a whole-layer positive or negative kernel.
    """

    if policy != "aggressive":
        raise ValueError("the only validated adaptive policy is 'aggressive'")
    is_fc2 = packed.in_features == 3072 and packed.out_features == 768
    if is_fc2:
        return w4a1_linear_packed_dynamic(
            activation,
            density_tags,
            packed,
            weight_scale,
            bias,
            binary_only=True,
            local_schedule=local_schedule,
            partial_counts=partial_counts,
            byte_tags=byte_tags,
            rollback_voltage=rollback_voltage,
            rollback_tracer=rollback_tracer,
            validate_packed=validate_packed,
            validate_tags=validate_tags,
        )
    return w4a2_linear_packed(
        activation,
        packed,
        weight_scale,
        bias,
        sparsity="dense",
        validate_packed=validate_packed,
    )


def w4a2_linear_packed_stbif(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    state: W4A2STBIFState,
    workspace: W4A2STBIFPackWorkspace,
    bias: Optional[torch.Tensor] = None,
    *,
    threshold: float,
    schedule_s9: bool = True,
    validate_packed: bool = True,
) -> PackedA2:
    """Run one dense W4A2 FC1 and one exact A2 ST-BIF step into P/N.

    This API advances exactly one timestep per call. Bias is applied only when
    supplied by the caller, so realization schedules such as ``timestep < 2``
    remain explicit. The hot path writes no dense ``[rows, out_features]``
    hidden activation and performs no CUDA allocation.
    """

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if packed.out_features % 512 != 0:
        raise ValueError(
            "the fused W4/ST-BIF path requires out_features divisible by 512"
        )
    threshold = _checked_stbif_threshold(threshold)
    output_shape = (*activation.input_shape[:-1], packed.out_features)
    if not isinstance(state, W4A2STBIFState):
        raise TypeError(
            f"state must be W4A2STBIFState, got {type(state).__name__}"
        )
    state_dtype = state.voltage.dtype
    if state_dtype not in (torch.float32, torch.float16):
        raise ValueError("state.voltage must use float32 or float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=state_dtype,
    )
    if (
        isinstance(state.current_step, bool)
        or not isinstance(state.current_step, int)
        or state.current_step < 0
    ):
        raise ValueError("state.current_step must be a nonnegative Python integer")
    if (
        tuple(state.voltage.shape) != output_shape
        or not state.voltage.is_contiguous()
        or state.voltage.device != activation.device
    ):
        raise ValueError(
            f"state.voltage must be contiguous {state_dtype} with shape "
            f"{output_shape} on {activation.device}"
        )
    if (
        state.tracer.dtype
        not in (
            (torch.int8,)
            if state_dtype == torch.float16
            else (torch.float32, torch.int8)
        )
        or tuple(state.tracer.shape) != output_shape
        or not state.tracer.is_contiguous()
        or state.tracer.device != activation.device
    ):
        raise ValueError(
            f"state.tracer must be contiguous float32 or int8 with shape "
            f"{output_shape} on {activation.device}"
        )
    if not isinstance(workspace, W4A2STBIFPackWorkspace):
        raise TypeError(
            "workspace must be W4A2STBIFPackWorkspace, got "
            f"{type(workspace).__name__}"
        )
    expected_words = _round_up(activation.rows, 128) * (
        packed.out_features // 32
    )
    if (
        workspace.input_shape != output_shape
        or workspace.rows != activation.rows
        or workspace.out_features != packed.out_features
        or workspace.padded_rows != _round_up(activation.rows, 128)
    ):
        raise ValueError("workspace metadata does not match the fused output")
    for name, tensor in (
        ("positive", workspace.positive),
        ("negative", workspace.negative),
    ):
        if (
            tensor.dtype != torch.int32
            or tuple(tensor.shape) != (expected_words,)
            or not tensor.is_contiguous()
            or tensor.device != activation.device
        ):
            raise ValueError(
                f"workspace.{name} has an invalid shape, dtype, layout, or device"
            )

    schedule_s9 = bool(schedule_s9) and (
        workspace.s9_block_state is not None
        and workspace.s9_density_tags is not None
        and workspace.s9_previous_density_tags is not None
    )
    current_s9_tags = (
        workspace.s9_previous_density_tags if schedule_s9 else None
    )
    previous_s9_tags = workspace.s9_density_tags if schedule_s9 else None
    load_native_extension().w4a2_linear_packed_stbif_out(
        activation.positive,
        activation.negative,
        packed.data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        state.voltage,
        state.tracer,
        workspace.positive,
        workspace.negative,
        threshold,
        state.current_step == 0,
        workspace.s8_segment_counts,
        workspace.s8_segment_entries,
        workspace.s8_row_headers,
        workspace.s8_row_entries,
        workspace.s83_row_headers,
        workspace.s83_row_k_indices,
        workspace.s83_row_masks,
        workspace.s81_k64_flags,
        workspace.s81_int4_fragments,
        workspace.s9_block_state if schedule_s9 else None,
        current_s9_tags,
        previous_s9_tags,
    )
    if schedule_s9:
        # Ping-pong tags across timesteps. The previous buffer remains
        # read-only for the whole FC1 launch, eliminating cross-CTA races.
        object.__setattr__(workspace, "s9_density_tags", current_s9_tags)
        object.__setattr__(
            workspace, "s9_previous_density_tags", previous_s9_tags
        )
    state.current_step += 1
    return workspace.packed(threshold)


def w4a2_linear_packed_endpoint_stbif(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    residual: torch.Tensor,
    residual_output: torch.Tensor,
    scale_over_threshold: torch.Tensor,
    endpoint_bias: torch.Tensor,
    state: DyHTEndpointSTBIFPackState,
    workspace: STBIFPackWorkspace,
    bias: Optional[torch.Tensor] = None,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
    validate_packed: bool = True,
) -> PackedA2:
    """Fuse one S7.5 W4A2 linear with residual and the S7 endpoint.

    The linear value is rounded to FP16 before the residual/cumulative
    recurrence, matching the ordinary S7.5 linear followed by the canonical
    endpoint producer.  No dense branch or dense spike tensor is written.
    """

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if packed.in_features not in (768, 3072) or packed.out_features != 768:
        raise ValueError(
            "S7.5.3 endpoint fusion requires K in {768,3072} and N=768"
        )
    output_shape = (*activation.input_shape[:-1], packed.out_features)
    for name, tensor, dtype in (
        ("residual", residual, torch.float16),
        ("residual_output", residual_output, torch.float16),
    ):
        if (
            tuple(tensor.shape) != output_shape
            or tensor.dtype != dtype
            or tensor.device != activation.device
            or not tensor.is_contiguous()
        ):
            raise TypeError(
                f"{name} must be contiguous CUDA {dtype} with shape "
                f"{output_shape} on {activation.device}"
            )
    if not isinstance(state, DyHTEndpointSTBIFPackState):
        raise TypeError("state must be DyHTEndpointSTBIFPackState")
    if (
        tuple(state.cumulative_input.shape) != output_shape
        or state.cumulative_input.dtype != torch.float16
        or state.cumulative_input.device != activation.device
        or not state.cumulative_input.is_contiguous()
        or tuple(state.tracer.shape) != output_shape
        or state.tracer.dtype != torch.int8
        or state.tracer.device != activation.device
        or not state.tracer.is_contiguous()
    ):
        raise TypeError(
            "S7.5.3 endpoint state must be FP16 cumulative_input and INT8 "
            "tracer matching the linear output"
        )
    if not isinstance(workspace, STBIFPackWorkspace):
        raise TypeError("workspace must be STBIFPackWorkspace")
    if workspace.input_shape != output_shape or workspace.output_layout != "identity":
        raise ValueError("workspace must match the identity-layout output")
    threshold = _checked_stbif_threshold(threshold)
    if (
        isinstance(qmin, bool)
        or isinstance(qmax, bool)
        or not isinstance(qmin, int)
        or not isinstance(qmax, int)
        or qmin < -128
        or qmax > 127
        or qmin > 0
        or qmax < 0
        or qmin > qmax
    ):
        raise ValueError("qmin/qmax must be int8 bounds that straddle zero")
    if (
        scale_over_threshold.dtype != torch.float16
        or scale_over_threshold.device != activation.device
        or scale_over_threshold.numel() != packed.out_features
        or not scale_over_threshold.is_contiguous()
    ):
        raise TypeError("scale_over_threshold must be contiguous CUDA FP16 [N]")
    if (
        endpoint_bias.ndim != 2
        or endpoint_bias.shape[1] != packed.out_features
        or endpoint_bias.dtype != torch.float16
        or endpoint_bias.device != activation.device
        or not endpoint_bias.is_contiguous()
    ):
        raise TypeError("endpoint_bias must be contiguous CUDA FP16 [T,N]")
    if state.current_step < 0 or state.current_step >= endpoint_bias.shape[0]:
        raise ValueError("endpoint state timestep is outside the bias table")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )

    load_native_extension().w4a2_linear_packed_endpoint_stbif_out(
        activation.positive,
        activation.negative,
        packed.data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        residual,
        residual_output,
        scale_over_threshold,
        endpoint_bias[state.current_step],
        state.cumulative_input,
        state.tracer,
        workspace.positive,
        workspace.negative,
        qmin,
        qmax,
        state.current_step == 0,
    )
    state.current_step += 1
    return workspace.packed(threshold).to_native_packed_a2()


def w4a2_linear_packed_s81_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    k64_bitmap: torch.Tensor,
    int4_fragments: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Run fragment-ready W4A4 and skip exact all-zero M16xK64 tiles."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if activation.rows != 197 or activation.in_features != 3072:
        raise ValueError(
            "S8.1 FC2 currently requires a [197,3072] packed activation"
        )
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8.1 weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    expected_bitmap = (
        activation.padded_rows // 16,
        activation.in_features // 64,
    )
    if (
        k64_bitmap.dtype != torch.uint8
        or tuple(k64_bitmap.shape) != expected_bitmap
        or not k64_bitmap.is_contiguous()
        or k64_bitmap.device != activation.device
    ):
        raise ValueError(
            "S8.1 k64_bitmap must be contiguous CUDA uint8 with shape "
            f"{expected_bitmap}"
        )
    expected_fragments = (*expected_bitmap, 32, 4)
    if (
        int4_fragments.dtype != torch.int32
        or tuple(int4_fragments.shape) != expected_fragments
        or not int4_fragments.is_contiguous()
        or int4_fragments.device != activation.device
    ):
        raise ValueError(
            "S8.1 int4_fragments must be contiguous CUDA int32 with shape "
            f"{expected_fragments}"
        )
    if packed.s81_mma_data is None:
        raise ValueError("PackedW4 is missing S8.1 fragment-ready INT4 weights")
    expected_output = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_output
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            "S8.1 output must be contiguous CUDA float16 with shape "
            f"{expected_output}"
        )
    load_native_extension().w4a2_linear_packed_s81_out(
        int4_fragments,
        k64_bitmap,
        packed.s81_mma_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        output,
    )
    return output


def w4a2_linear_packed_s8_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    counts: torch.Tensor,
    entries: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume S8 compact 8x1 slots into a fixed-address FP16 output."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    kernel = os.environ.get("BGEMM_S8_FC2_KERNEL", "scalar").lower()
    if kernel not in {"scalar", "bmma"}:
        raise ValueError("BGEMM_S8_FC2_KERNEL must be scalar or bmma")
    if packed.s8_data is None or packed.s8_int4_data is None:
        raise ValueError("PackedW4 does not contain complete S8 layouts")
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8 weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    groups = (activation.rows + 7) // 8
    if (
        counts.dtype != torch.int32
        or tuple(counts.shape) != (groups,)
        or not counts.is_contiguous()
        or counts.device != activation.device
    ):
        raise ValueError("S8 counts must be contiguous CUDA int32 [ceil(rows/8)]")
    if (
        entries.dtype != torch.int32
        or tuple(entries.shape) != (groups, activation.in_features)
        or not entries.is_contiguous()
        or entries.device != activation.device
    ):
        raise ValueError("S8 entries must be contiguous CUDA int32 [groups,K]")
    expected_shape = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_shape
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            f"S8 output must be contiguous CUDA float16 with shape {expected_shape}"
        )
    extension = load_native_extension()
    operator = (
        extension.w4a2_linear_packed_s8_scalar_out
        if kernel == "scalar"
        else extension.w4a2_linear_packed_s8_out
    )
    packed_data = (
        packed.s8_int4_data if kernel == "scalar" else packed.s8_data
    )
    operator(
        counts,
        entries,
        packed_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        output,
    )
    return output


def w4a2_linear_packed_s8_segments_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    segment_counts: torch.Tensor,
    segment_entries: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume FC1-produced K32 S8 segments without a flatten launch."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    kernel = os.environ.get("BGEMM_S8_FC2_KERNEL", "bmma").lower()
    if kernel not in {"bmma", "s4"}:
        raise ValueError("BGEMM_S8_FC2_KERNEL must be bmma or s4")
    if packed.s8_data is None or packed.s8_int4_data is None:
        raise ValueError("PackedW4 does not contain complete S8 layouts")
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8 weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    groups = (activation.rows + 7) // 8
    segments = activation.in_features // 32
    if (
        segment_counts.dtype != torch.int32
        or tuple(segment_counts.shape) != (groups, segments)
        or not segment_counts.is_contiguous()
        or segment_counts.device != activation.device
    ):
        raise ValueError(
            "S8 segment_counts must be contiguous CUDA int32 [groups,K/32]"
        )
    if (
        segment_entries.dtype != torch.int32
        or tuple(segment_entries.shape) != (groups, segments, 32)
        or not segment_entries.is_contiguous()
        or segment_entries.device != activation.device
    ):
        raise ValueError(
            "S8 segment_entries must be contiguous CUDA int32 "
            "[groups,K/32,32]"
        )
    expected_shape = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_shape
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            f"S8 output must be contiguous CUDA float16 with shape {expected_shape}"
        )
    extension = load_native_extension()
    operator = (
        extension.w4a2_linear_packed_s8_segments_out
        if kernel == "bmma"
        else extension.w4a2_linear_packed_s8_s4_segments_out
    )
    packed_data = (
        packed.s8_data if kernel == "bmma" else packed.s8_int4_data
    )
    operator(
        segment_counts,
        segment_entries,
        packed_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        output,
    )
    return output


def w4a2_linear_packed_s8_csr_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    segment_counts: torch.Tensor,
    segment_entries: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_entries: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Build exact row-major 8x1 CSR and consume it with direct INT4 MMA."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    kernel = os.environ.get("BGEMM_S8_FC2_KERNEL", "s4").lower()
    if kernel not in {"bmma", "s4"}:
        raise ValueError("BGEMM_S8_FC2_KERNEL must be bmma or s4")
    if packed.s8_data is None or packed.s8_int4_data is None:
        raise ValueError("PackedW4 does not contain complete S8 layouts")
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8 CSR weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    groups = (activation.rows + 7) // 8
    segments = activation.in_features // 32
    expected_tensors = (
        (
            "segment_counts",
            segment_counts,
            (groups, segments),
        ),
        (
            "segment_entries",
            segment_entries,
            (groups, segments, 32),
        ),
        ("csr_row_ptr", csr_row_ptr, (groups + 1,)),
        ("csr_entries", csr_entries, (groups * activation.in_features,)),
    )
    for name, tensor, shape in expected_tensors:
        if (
            tensor.dtype != torch.int32
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or tensor.device != activation.device
        ):
            raise ValueError(
                f"S8 {name} must be contiguous CUDA int32 with shape {shape}"
            )
    expected_shape = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_shape
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            f"S8 CSR output must be contiguous CUDA float16 with shape "
            f"{expected_shape}"
        )
    load_native_extension().w4a2_linear_packed_s8_csr_out(
        segment_counts,
        segment_entries,
        csr_row_ptr,
        csr_entries,
        packed.s8_data if kernel == "bmma" else packed.s8_int4_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        output,
    )
    return output


def w4a2_linear_packed_s8_rowslab_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    row_headers: torch.Tensor,
    row_entries: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume producer-native M8 row slabs without a CSR builder launch."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if packed.s8_int4_data is None:
        raise ValueError("PackedW4 does not contain the S8 INT4 layout")
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8 row-slab weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    groups = (activation.rows + 7) // 8
    expected_tensors = (
        ("row_headers", row_headers, (groups,)),
        (
            "row_entries",
            row_entries,
            (groups, activation.in_features),
        ),
    )
    for name, tensor, shape in expected_tensors:
        if (
            tensor.dtype != torch.int32
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or tensor.device != activation.device
        ):
            raise ValueError(
                f"S8 {name} must be contiguous CUDA int32 with shape {shape}"
            )
    expected_shape = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_shape
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            f"S8 row-slab output must be contiguous CUDA float16 with shape "
            f"{expected_shape}"
        )
    load_native_extension().w4a2_linear_packed_s8_rowslab_out(
        row_headers,
        row_entries,
        packed.s8_int4_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        output,
    )
    return output


def w4a2_linear_packed_s83_rowslab_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    row_headers: torch.Tensor,
    row_k_indices: torch.Tensor,
    row_masks: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume a four-M8 M32 union with one CTA-shared N64 W4 tile."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if packed.s8_int4_data is None:
        raise ValueError("PackedW4 does not contain the S8.3 INT4 layout")
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8.3 weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    groups = (activation.rows + 31) // 32
    expected_tensors = (
        ("row_headers", row_headers, torch.int32, (groups,)),
        (
            "row_k_indices",
            row_k_indices,
            torch.int16,
            (groups, activation.in_features),
        ),
        (
            "row_masks",
            row_masks,
            torch.int64,
            (groups, activation.in_features),
        ),
    )
    for name, tensor, dtype, shape in expected_tensors:
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or tensor.device != activation.device
        ):
            raise ValueError(
                f"S8.3 {name} must be contiguous CUDA {dtype} with shape "
                f"{shape}"
            )
    expected_shape = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_shape
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            "S8.3 output must be contiguous CUDA float16 with shape "
            f"{expected_shape}"
        )
    load_native_extension().w4a2_linear_packed_s83_rowslab_out(
        row_headers,
        row_k_indices,
        row_masks,
        packed.s8_int4_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        output,
    )
    return output


def w4a2_linear_packed_s83_splitk_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    row_headers: torch.Tensor,
    row_k_indices: torch.Tensor,
    row_masks: torch.Tensor,
    partial_output: torch.Tensor,
    output: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume an M32 union using two K-split M32xN64 CTAs."""

    activation_scale = _check_packed_activation(
        activation, packed, validate_packed=validate_packed
    )
    if packed.s8_int4_data is None:
        raise ValueError("PackedW4 does not contain the S8.3 INT4 layout")
    if weight_scale.dtype != torch.float16:
        raise TypeError("S8.3 split-K weight_scale must be torch.float16")
    weight_scale, bias = _check_scale_bias(
        weight_scale,
        bias,
        packed,
        activation.device,
        dtype=torch.float16,
    )
    groups = (activation.rows + 31) // 32
    padded_rows = groups * 32
    expected_tensors = (
        ("row_headers", row_headers, torch.int32, (groups,)),
        (
            "row_k_indices",
            row_k_indices,
            torch.int16,
            (groups, activation.in_features),
        ),
        (
            "row_masks",
            row_masks,
            torch.int64,
            (groups, activation.in_features),
        ),
        (
            "partial_output",
            partial_output,
            torch.int32,
            (2, padded_rows, packed.out_features),
        ),
    )
    for name, tensor, dtype, shape in expected_tensors:
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or tensor.device != activation.device
        ):
            raise ValueError(
                f"S8.3 {name} must be contiguous CUDA {dtype} with shape "
                f"{shape}"
            )
    expected_shape = (*activation.input_shape[:-1], packed.out_features)
    if (
        output.dtype != torch.float16
        or tuple(output.shape) != expected_shape
        or not output.is_contiguous()
        or output.device != activation.device
    ):
        raise ValueError(
            "S8.3 split-K output must be contiguous CUDA float16 with shape "
            f"{expected_shape}"
        )
    load_native_extension().w4a2_linear_packed_s83_splitk_out(
        row_headers,
        row_k_indices,
        row_masks,
        packed.s8_int4_data,
        weight_scale,
        bias,
        activation_scale,
        activation.rows,
        activation.in_features,
        packed.out_features,
        partial_output,
        output,
    )
    return output
