"""Balanced M64xN64 complement-Horner ternary Projection for Orin."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional

import torch

from .native_bgemm import PackedA2
from .native_w4_bgemm import PackedW4
from .projection_w4a2 import is_projection_contract


_HERE = Path(__file__).resolve().parent
_SOURCE_DIR = _HERE.parent / "src"
_EXTENSION_NAME = "binary_neuron_projection_w4a2_orin_complement_m64n64_v1"
VARIANT = "t14_balanced_m64n64_complement_horner"
VARIANT_ID = 14
PRODUCTION_CORE_VARIANT = VARIANT


@functools.lru_cache(maxsize=1)
def load_projection_w4a2_complement_m64n64_extension(
    *, verbose: Optional[bool] = None
):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("Projection M64N64 complement core requires CUDA")
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("Projection W4A2 BMMA requires compute capability 8.0+")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "projection_w4a2.cpp"),
            str(_HERE / "projection_w4a2_complement_m64n64_kernel.cu"),
        ],
        extra_include_paths=[str(_SOURCE_DIR), str(_HERE)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--expt-relaxed-constexpr",
            "--ptxas-options=-v",
        ],
        with_cuda=True,
        verbose=verbose,
    )


def gemm_out(
    activation: PackedA2,
    packed: PackedW4,
    negative_row_counts: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    if not is_projection_contract(activation, packed):
        raise ValueError(
            "the M64N64 complement Projection specialization requires "
            "packed M197xK768xN768 tensors on SM87"
        )
    load_projection_w4a2_complement_m64n64_extension().gemm_out(
        activation.positive,
        activation.negative,
        packed.data,
        negative_row_counts,
        output,
        VARIANT_ID,
    )
    return output


def resources() -> dict[str, int | bool | str]:
    values = load_projection_w4a2_complement_m64n64_extension().resources(VARIANT_ID)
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
    record["variant"] = VARIANT
    return record
