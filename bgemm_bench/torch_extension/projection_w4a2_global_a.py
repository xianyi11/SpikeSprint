"""Low-register global-A ternary Projection candidate for Orin."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional


_HERE = Path(__file__).resolve().parent
_SOURCE_DIR = _HERE.parent / "src"
_EXTENSION_NAME = "binary_neuron_projection_w4a2_orin_global_a_v1"
VARIANT_ID = 5
VARIANT_NAME = "t5_complement_global_a_m4n2"


@functools.lru_cache(maxsize=1)
def load_projection_w4a2_global_a_extension(
    *, verbose: Optional[bool] = None
):
    from torch.utils.cpp_extension import load

    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "projection_w4a2.cpp"),
            str(_HERE / "projection_w4a2_global_a_kernel.cu"),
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
