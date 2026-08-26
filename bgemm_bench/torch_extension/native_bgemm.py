"""Lazy Python API for native W5 x A2 P/N BMMA operators."""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Optional, Tuple

import torch


_HERE = Path(__file__).resolve().parent
_SOURCE_DIR = _HERE.parent / "src"
_EXTENSION_NAME = "binary_neuron_w5a1_bgemm_v7"
_FLOAT32_MAX = float(torch.finfo(torch.float32).max)


@dataclass(frozen=True)
class PackedW5:
    """Five two's-complement W5 planes in the BMMA fragment-major layout."""

    data: torch.Tensor
    in_features: int
    out_features: int
    padded_in_features: int
    padded_out_features: int

    @property
    def packed_bytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    @property
    def device(self) -> torch.device:
        return self.data.device


@dataclass(frozen=True)
class PackedA2:
    """Reusable P/N activation fragments and two-level occupancy metadata."""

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
    in_features: int
    padded_rows: int
    padded_in_features: int
    activation_scale: float

    @property
    def packed_bytes(self) -> int:
        tensors = (
            self.positive,
            self.negative,
            self.coarse_flags,
            self.fine_flags,
            self.positive_fine_flags,
            self.negative_fine_flags,
            self.tile_list,
            self.tile_count,
        )
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    @property
    def device(self) -> torch.device:
        return self.positive.device


@dataclass(frozen=True)
class NativeLinearStats:
    active_tiles: int
    total_tiles: int

    @property
    def active_fraction(self) -> float:
        if self.total_tiles == 0:
            return 0.0
        return self.active_tiles / self.total_tiles


def _require_supported_device(device: torch.device) -> None:
    if device.type != "cuda":
        raise ValueError(f"native W5A2 BMMA requires CUDA, got {device}")
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        raise RuntimeError(
            "native W5A2 BMMA requires compute capability 8.0 or newer; "
            f"got sm_{major}{minor}"
        )


@functools.lru_cache(maxsize=1)
def load_native_extension(*, verbose: Optional[bool] = None):
    """Build and load the extension once per Python process."""

    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build native W5A2 BMMA")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"

    cuda_flags = [
        "-O3",
        "--expt-relaxed-constexpr",
        "-DBGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR",
    ]
    if os.environ.get("BGEMM_NCU_LINEINFO", "0") == "1":
        cuda_flags.append("-lineinfo")

    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "w5a1_bgemm.cpp"),
            str(_HERE / "w5a1_bgemm_kernel.cu"),
            str(_HERE / "w4a2_sparse_fc2_kernel.cu"),
        ],
        extra_include_paths=[str(_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        with_cuda=True,
        verbose=verbose,
    )


def native_available(*, build: bool = False) -> bool:
    """Return whether the environment can run the operator.

    ``build=True`` also compiles and loads the extension, so compiler failures
    are reflected in the result.  Normal deployment should call the operator
    directly so failures are not hidden behind a fallback.
    """

    if not torch.cuda.is_available():
        return False
    try:
        _require_supported_device(torch.device("cuda", torch.cuda.current_device()))
        if build:
            load_native_extension()
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _checked_activation_scale(activation_scale: float) -> float:
    if isinstance(activation_scale, bool) or not isinstance(activation_scale, Real):
        raise TypeError("activation_scale must be a Python real number")
    value = float(activation_scale)
    if not math.isfinite(value) or value < 0.0 or value > _FLOAT32_MAX:
        raise ValueError(
            "activation_scale must be finite, nonnegative, and representable as float32"
        )
    return value


def pack_w5(qweight: torch.Tensor, *, validate: bool = True) -> PackedW5:
    """Pack an ``int8 [N,K]`` W5 tensor into five native BMMA bitplanes.

    Packing is an offline operation.  ``validate=True`` therefore deliberately
    synchronizes once to reject values outside the signed W5 range [-16, 15].
    """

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
        if qmin_i < -16 or qmax_i > 15:
            raise ValueError(
                f"qweight is not signed W5: observed range [{qmin_i}, {qmax_i}]"
            )

    qweight = qweight.contiguous()
    packed_data = load_native_extension().pack_w5(qweight)
    return PackedW5(
        data=packed_data,
        in_features=in_features,
        out_features=out_features,
        padded_in_features=_round_up(in_features, 512),
        padded_out_features=_round_up(out_features, 64),
    )


def pack_a2(
    input: torch.Tensor,
    activation_scale: float,
    *,
    validate: bool = True,
) -> PackedA2:
    """Pack a dense ternary spike tensor once for one or more W5 consumers.

    Besides fragment-major positive/negative planes, the producer emits exact
    M128xK512 and M16xK256 occupancy flags plus a compact coarse tile list.
    Validation is synchronous and should be disabled on a trusted hot path.
    """

    if input.ndim < 2 or input.numel() == 0:
        raise ValueError(f"input must be a nonempty tensor with rank >=2, got {tuple(input.shape)}")
    if input.dtype != torch.float32:
        raise TypeError(f"input must be torch.float32, got {input.dtype}")
    _require_supported_device(input.device)
    activation_scale = _checked_activation_scale(activation_scale)
    if validate and not validate_ternary_input(input, activation_scale):
        raise ValueError("input contains values outside {-activation_scale, 0, +activation_scale}")

    contiguous = input.contiguous()
    (
        positive,
        negative,
        coarse,
        fine,
        positive_fine,
        negative_fine,
        tile_list,
        tile_count,
    ) = (
        load_native_extension().pack_a2(contiguous)
    )
    input_shape = tuple(map(int, input.shape))
    in_features = input_shape[-1]
    rows = input.numel() // in_features
    return PackedA2(
        positive=positive,
        negative=negative,
        coarse_flags=coarse,
        fine_flags=fine,
        positive_fine_flags=positive_fine,
        negative_fine_flags=negative_fine,
        tile_list=tile_list,
        tile_count=tile_count,
        input_shape=input_shape,
        rows=rows,
        in_features=in_features,
        padded_rows=_round_up(rows, 128),
        padded_in_features=_round_up(in_features, 512),
        activation_scale=float(activation_scale),
    )


def validate_ternary_input(
    input: torch.Tensor,
    activation_scale: float,
    *,
    atol: float = 1e-6,
) -> bool:
    """Synchronously check that input values are in ``{-scale, 0, +scale}``."""

    if (
        not isinstance(activation_scale, Real)
        or isinstance(activation_scale, bool)
        or not math.isfinite(float(activation_scale))
        or float(activation_scale) < 0.0
        or float(activation_scale) > _FLOAT32_MAX
    ):
        return False
    if input.numel() == 0 or input.dtype != torch.float32:
        return False
    magnitude = input.detach().abs()
    zero = magnitude <= atol
    scaled = (magnitude - float(activation_scale)).abs() <= atol
    return bool(torch.logical_or(zero, scaled).all().item())


def _check_packed_activation_storage(
    activation: PackedA2,
    *,
    in_features: int,
    device: torch.device,
    validate_storage: bool = True,
) -> float:
    if not isinstance(activation, PackedA2):
        raise TypeError(
            f"activation must be PackedA2, got {type(activation).__name__}"
        )
    if not validate_storage:
        if not isinstance(activation.positive, torch.Tensor):
            raise TypeError("PackedA2.positive must be a tensor")
        if activation.in_features != in_features:
            raise ValueError(
                "packed activation/weight feature mismatch: "
                f"{activation.in_features} != {in_features}"
            )
        if activation.positive.device != device:
            raise ValueError("packed activation and weights must share a CUDA device")
        return _checked_activation_scale(activation.activation_scale)
    integer_fields = {
        "rows": activation.rows,
        "in_features": activation.in_features,
        "padded_rows": activation.padded_rows,
        "padded_in_features": activation.padded_in_features,
    }
    if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_fields.values()):
        raise TypeError("PackedA2 dimension metadata must contain Python integers")
    if activation.rows <= 0 or activation.in_features <= 0:
        raise ValueError("PackedA2 logical dimensions must be positive")
    if activation.in_features != in_features:
        raise ValueError(
            "packed activation/weight feature mismatch: "
            f"{activation.in_features} != {in_features}"
        )
    if activation.padded_rows != _round_up(activation.rows, 128):
        raise ValueError("PackedA2.padded_rows is inconsistent with rows")
    if activation.padded_in_features != _round_up(activation.in_features, 512):
        raise ValueError(
            "PackedA2.padded_in_features is inconsistent with in_features"
        )
    if (
        not isinstance(activation.input_shape, tuple)
        or len(activation.input_shape) < 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in activation.input_shape
        )
        or activation.input_shape[-1] != activation.in_features
        or math.prod(activation.input_shape[:-1]) != activation.rows
    ):
        raise ValueError("PackedA2.input_shape is inconsistent with logical dimensions")

    expected_words = (
        activation.padded_rows * (activation.padded_in_features // 32)
    )
    mb = activation.padded_rows // 128
    kt = activation.padded_in_features // 512
    specifications = (
        ("positive", activation.positive, torch.int32, (expected_words,)),
        ("negative", activation.negative, torch.int32, (expected_words,)),
        ("coarse_flags", activation.coarse_flags, torch.uint8, (mb, kt)),
        ("fine_flags", activation.fine_flags, torch.uint8, (mb * 8, kt * 2)),
        (
            "positive_fine_flags",
            activation.positive_fine_flags,
            torch.uint8,
            (mb * 8, kt * 2),
        ),
        (
            "negative_fine_flags",
            activation.negative_fine_flags,
            torch.uint8,
            (mb * 8, kt * 2),
        ),
        ("tile_list", activation.tile_list, torch.int32, (mb, kt)),
        ("tile_count", activation.tile_count, torch.int32, (mb,)),
    )
    for name, tensor, dtype, shape in specifications:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"PackedA2.{name} must be a tensor")
        if (
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            raise ValueError(
                f"PackedA2.{name} has an invalid shape, dtype, layout, or device"
            )
    return _checked_activation_scale(activation.activation_scale)


def _check_linear_args(
    input: torch.Tensor,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation_scale: float,
    validate_input: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if not isinstance(packed, PackedW5):
        raise TypeError(f"packed must be PackedW5, got {type(packed).__name__}")
    if input.ndim < 2 or int(input.shape[-1]) != packed.in_features:
        raise ValueError(
            f"input last dimension must be {packed.in_features}, got {tuple(input.shape)}"
        )
    if input.dtype != torch.float32:
        raise TypeError(f"input must be torch.float32, got {input.dtype}")
    _require_supported_device(input.device)
    if input.device != packed.device:
        raise ValueError(f"input is on {input.device}, packed weights are on {packed.device}")
    if packed.data.dtype != torch.int32 or packed.data.ndim != 2:
        raise TypeError("PackedW5.data must be a 2-D torch.int32 tensor")
    if tuple(packed.data.shape)[0] != 5:
        raise ValueError("PackedW5.data must contain exactly five W5 bitplanes")
    expected_words = packed.padded_out_features * (packed.padded_in_features // 32)
    if int(packed.data.shape[1]) != expected_words:
        raise ValueError(
            f"PackedW5.data has {packed.data.shape[1]} words/plane, expected {expected_words}"
        )
    if weight_scale.dtype != torch.float32 or weight_scale.numel() != packed.out_features:
        raise TypeError(
            f"weight_scale must be float32 with {packed.out_features} elements"
        )
    if weight_scale.device != input.device:
        raise ValueError("weight_scale must be on the same CUDA device as input")
    if bias is not None:
        if bias.dtype != torch.float32 or bias.numel() != packed.out_features:
            raise TypeError(f"bias must be float32 with {packed.out_features} elements")
        if bias.device != input.device:
            raise ValueError("bias must be on the same CUDA device as input")
    activation_scale = _checked_activation_scale(activation_scale)
    if validate_input and not validate_ternary_input(input, activation_scale):
        raise ValueError("input contains values outside {-activation_scale, 0, +activation_scale}")
    return input.contiguous(), weight_scale.contiguous().view(-1), (
        None if bias is None else bias.contiguous().view(-1)
    )


def _check_packed_linear_args(
    activation: PackedA2,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    validate_packed: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
    if not isinstance(packed, PackedW5):
        raise TypeError(f"packed must be PackedW5, got {type(packed).__name__}")
    activation_scale = _check_packed_activation_storage(
        activation,
        in_features=packed.in_features,
        device=packed.device,
        validate_storage=validate_packed,
    )
    if weight_scale.dtype != torch.float32 or weight_scale.numel() != packed.out_features:
        raise TypeError(
            f"weight_scale must be float32 with {packed.out_features} elements"
        )
    if weight_scale.device != activation.device:
        raise ValueError("weight_scale must share the packed activation device")
    if bias is not None:
        if bias.dtype != torch.float32 or bias.numel() != packed.out_features:
            raise TypeError(f"bias must be float32 with {packed.out_features} elements")
        if bias.device != activation.device:
            raise ValueError("bias must share the packed activation device")
    return (
        weight_scale.contiguous().view(-1),
        None if bias is None else bias.contiguous().view(-1),
        activation_scale,
    )


def _linear_impl(
    input: torch.Tensor,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation_scale: float,
    *,
    sparse: bool,
    validate_input: bool,
    collect_stats: bool,
    legacy: bool = False,
):
    input, weight_scale, bias = _check_linear_args(
        input,
        packed,
        weight_scale,
        bias,
        activation_scale,
        validate_input,
    )
    extension = load_native_extension()
    operator = extension.w5a2_linear_legacy if legacy else extension.w5a2_linear
    output, active_tiles = operator(
        input,
        packed.data,
        weight_scale,
        bias,
        float(activation_scale),
        packed.in_features,
        packed.out_features,
        bool(sparse),
        bool(collect_stats),
    )
    return output, active_tiles


def w5a2_linear(
    input: torch.Tensor,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_scale: float = 1.0,
    *,
    sparse: bool = False,
    validate_input: bool = True,
) -> torch.Tensor:
    """Compute a fused native W5 x A2 P/N linear operation.

    The timed deployment path should pass the producer's static threshold as
    ``activation_scale`` and set ``validate_input=False``.  Validation is on by
    default for direct use and synchronizes to surface violated input contracts.
    """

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


def w5a2_linear_with_stats(
    input: torch.Tensor,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_scale: float = 1.0,
    *,
    sparse: bool = False,
    validate_input: bool = True,
) -> Tuple[torch.Tensor, NativeLinearStats]:
    """Run the operator and synchronously return K-tile activity evidence."""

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
    if sparse:
        active_tiles = int(active_tiles_device.item())
    else:
        active_tiles = total_tiles
    return output, NativeLinearStats(active_tiles=active_tiles, total_tiles=total_tiles)


def w5a2_linear_packed(
    activation: PackedA2,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    sparse: bool = False,
    sparsity: Optional[str] = None,
    validate_packed: bool = True,
) -> torch.Tensor:
    """Consume reusable A2 planes with dense/coarse/fine/sign-aware dispatch.

    ``sparse=True`` remains a compatibility spelling for ``sparsity="coarse"``.
    Fine modes consume the M16xK256 hierarchy; ``sign_aware`` independently
    suppresses positive and negative BMMA work. ``validate_packed=False`` is
    reserved for frames produced by a trusted native producer; public calls
    validate the full ``PackedA2`` structure by default.
    """

    weight_scale, bias, activation_scale = _check_packed_linear_args(
        activation,
        packed,
        weight_scale,
        bias,
        validate_packed=validate_packed,
    )
    modes = {"dense": 0, "coarse": 1, "fine": 2, "sign_aware": 3}
    if sparsity is None:
        sparsity = "coarse" if sparse else "dense"
    elif sparse and sparsity != "coarse":
        raise ValueError("sparse=True may only be combined with sparsity='coarse'")
    if sparsity not in modes:
        raise ValueError(
            "sparsity must be one of: dense, coarse, fine, sign_aware"
        )
    output_2d = load_native_extension().w5a2_linear_packed(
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


def w5a2_linear_legacy(
    input: torch.Tensor,
    packed: PackedW5,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation_scale: float = 1.0,
    *,
    sparse: bool = False,
    validate_input: bool = True,
) -> torch.Tensor:
    """Run the pre-fusion 5 BMMA + 5 combine + epilogue implementation.

    This is retained only for numerical and launch/performance comparisons.
    Deployment callers should use :func:`w5a2_linear`.
    """

    output, _ = _linear_impl(
        input,
        packed,
        weight_scale,
        bias,
        activation_scale,
        sparse=sparse,
        validate_input=validate_input,
        collect_stats=False,
        legacy=True,
    )
    return output


# The original public name described each b1 instruction rather than the
# logical ternary activation.  Keep it as an exact compatibility alias while
# exposing the correct W5A2 name to new callers.
w5a1_linear = w5a2_linear
w5a1_linear_with_stats = w5a2_linear_with_stats
