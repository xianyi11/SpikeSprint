"""Orin-specific W4A1 Projection candidates for the 197x768x768 shape."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional

import torch

from .native_bgemm import PackedA2
from .native_w4_bgemm import PackedW4


_HERE = Path(__file__).resolve().parent
_SOURCE_DIR = _HERE.parent / "src"
_EXTENSION_NAME = "binary_neuron_projection_w4a1_orin_v2"

VARIANTS = {
    "legacy_transpose": 0,
    "direct_m32n64_w8": 1,
    "reuse_m32n64_w8": 2,
    "g1_m32n64_w4": 3,
    "g2_m32n128_w8": 4,
    "g3_m64n64_w8": 5,
    "g4_m64n128_w4": 6,
    "g4_m64n128_w4_stage3": 7,
    "g3_m64n64_w8_stage3": 8,
    "g3_m64n64_w8_no_reuse": 9,
    "g3_m64n64_w4": 10,
    "g4_m64n128_w8_m4n2": 11,
    "g4_m64n128_w8_m2n4": 12,
    "g5_m128n64_horner_m4n2": 13,
    "g6_m128n64_horner_m2n4": 14,
}

PRODUCTION_CORE_VARIANT = "g5_m128n64_horner_m4n2"
PRODUCTION_LAYER_VARIANT = "g3_m64n64_w8"


def is_projection_contract(activation: PackedA2, packed: PackedW4) -> bool:
    """Return whether tensors match the guarded ImageNet Projection route."""

    return (
        isinstance(activation, PackedA2)
        and isinstance(packed, PackedW4)
        and activation.rows == 197
        and activation.in_features == 768
        and packed.in_features == 768
        and packed.out_features == 768
        and activation.device == packed.device
        and activation.device.type == "cuda"
        and torch.cuda.get_device_capability(activation.device) == (8, 7)
    )


def _require_projection_contract(activation: PackedA2, packed: PackedW4) -> None:
    if not is_projection_contract(activation, packed):
        raise ValueError(
            "the Orin Projection specialization requires packed "
            "M197xK768xN768 tensors on SM87"
        )


@functools.lru_cache(maxsize=1)
def load_projection_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("Projection W4A1 extension requires CUDA")
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("Projection W4A1 BMMA requires compute capability 8.0+")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    cuda_flags = [
        "-O3",
        "--expt-relaxed-constexpr",
        "--ptxas-options=-v",
    ]
    if os.environ.get("BGEMM_NCU_LINEINFO", "0") == "1":
        cuda_flags.append("-lineinfo")
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "projection_w4a1.cpp"),
            str(_HERE / "projection_w4a1_kernel.cu"),
        ],
        extra_include_paths=[str(_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        with_cuda=True,
        verbose=verbose,
    )


def _variant_id(variant: str) -> int:
    try:
        return VARIANTS[variant.lower()]
    except KeyError as error:
        raise ValueError(
            f"variant must be one of {tuple(VARIANTS)}, got {variant!r}"
        ) from error


def gemm_out(
    activation: PackedA2,
    packed: PackedW4,
    output: torch.Tensor,
    *,
    variant: str,
) -> torch.Tensor:
    """Run exact INT32 W4A1 Projection into a preallocated output."""

    _require_projection_contract(activation, packed)
    if variant.lower() == "legacy_transpose":
        raise ValueError("legacy_transpose is only meaningful for FP16 output")
    load_projection_extension().gemm_out(
        activation.positive, packed.data, output, _variant_id(variant)
    )
    return output


def linear_out(
    activation: PackedA2,
    packed: PackedW4,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    output: torch.Tensor,
    *,
    activation_scale: Optional[float] = None,
    variant: str,
) -> torch.Tensor:
    """Run W4A1 Projection plus the native FP16 scale/bias epilogue."""

    _require_projection_contract(activation, packed)
    if activation_scale is None:
        activation_scale = activation.activation_scale
    load_projection_extension().linear_out(
        activation.positive,
        packed.data,
        weight_scale,
        bias,
        output,
        float(activation_scale),
        _variant_id(variant),
    )
    return output


def resources(variant: str, *, fp16_output: bool) -> dict[str, int | bool | str]:
    """Return CUDA function attributes and occupancy for one candidate."""

    values = load_projection_extension().resources(
        _variant_id(variant), bool(fp16_output)
    )
    keys = (
        "variant_id",
        "fp16_output",
        "threads",
        "dynamic_smem_bytes",
        "registers_per_thread",
        "local_bytes_per_thread",
        "active_ctas_per_sm",
        "grid_x",
        "grid_y",
        "cta_m",
        "cta_n",
        "stages",
        "binary_version",
        "ptx_version",
    )
    record = dict(zip(keys, map(int, values)))
    record["fp16_output"] = bool(record["fp16_output"])
    record["variant"] = variant
    return record
