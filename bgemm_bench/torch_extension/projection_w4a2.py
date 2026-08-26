"""Orin-specific ternary W4A2 Projection candidates for 197x768x768."""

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
_EXTENSION_NAME = "binary_neuron_projection_w4a2_orin_v1"

VARIANTS = {
    "t1_complement_horner_m4n2": 1,
}

PRODUCTION_CORE_VARIANT = "t1_complement_horner_m4n2"


def is_projection_contract(activation: PackedA2, packed: PackedW4) -> bool:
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
            "the Orin ternary Projection specialization requires packed "
            "M197xK768xN768 tensors on SM87"
        )


@functools.lru_cache(maxsize=1)
def load_projection_w4a2_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("Projection W4A2 extension requires CUDA")
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("Projection W4A2 BMMA requires compute capability 8.0+")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "projection_w4a2.cpp"),
            str(_HERE / "projection_w4a2_kernel.cu"),
        ],
        extra_include_paths=[str(_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--expt-relaxed-constexpr",
            "--ptxas-options=-v",
        ],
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


def negative_row_counts(input: torch.Tensor) -> torch.Tensor:
    """Return the untimed per-row correction metadata for complement W4A2."""

    if input.ndim != 2 or tuple(input.shape) != (197, 768):
        raise ValueError("input must have shape [197,768]")
    if input.device.type != "cuda":
        raise ValueError("input must be a CUDA tensor")
    return torch.sum(input < 0, dim=1, dtype=torch.int32).contiguous()


def gemm_out(
    activation: PackedA2,
    packed: PackedW4,
    row_counts: torch.Tensor,
    output: torch.Tensor,
    *,
    variant: str,
) -> torch.Tensor:
    """Run exact ternary W4A2 Projection into preallocated INT32 output."""

    _require_projection_contract(activation, packed)
    load_projection_w4a2_extension().gemm_out(
        activation.positive,
        activation.negative,
        packed.data,
        row_counts,
        output,
        _variant_id(variant),
    )
    return output


def resources(variant: str) -> dict[str, int | bool | str]:
    values = load_projection_w4a2_extension().resources(_variant_id(variant))
    keys = (
        "variant_id",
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
        "complement_identity",
        "cache_activation",
        "binary_version",
        "ptx_version",
    )
    record = dict(zip(keys, map(int, values)))
    record["complement_identity"] = bool(record["complement_identity"])
    record["cache_activation"] = bool(record["cache_activation"])
    record["variant"] = variant
    return record
