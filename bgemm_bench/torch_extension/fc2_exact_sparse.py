"""Standalone exact sparse FC2 prototype consuming native fragment P/N."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

from .native_bgemm import PackedA2


_HERE = Path(__file__).resolve().parent
_SOURCE_DIR = _HERE.parent / "src"
_EXTENSION_NAME = "binary_neuron_fc2_exact_sparse_v1"


@functools.lru_cache(maxsize=1)
def load_fc2_exact_sparse_extension(*, verbose: bool | None = None):
    from torch.utils.cpp_extension import load

    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "fc2_exact_sparse.cpp"),
            str(_HERE / "fc2_exact_sparse_kernel.cu"),
        ],
        extra_include_paths=[str(_SOURCE_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def fc2_exact_sparse_out(
    activation: PackedA2,
    weight_kn: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate one current-timestep FC2 into caller-owned storage."""

    if not isinstance(activation, PackedA2):
        raise TypeError("activation must be PackedA2")
    if weight_kn.dtype != torch.int8 or weight_kn.ndim != 2:
        raise TypeError("weight_kn must be contiguous int8 [K,N]")
    expected_shape = (*activation.input_shape[:-1], int(weight_kn.shape[1]))
    if output.dtype != torch.float32 or tuple(output.shape) != expected_shape:
        raise ValueError(f"output must be float32 {expected_shape}")
    load_fc2_exact_sparse_extension().linear_out(
        activation.positive,
        activation.negative,
        weight_kn.contiguous(),
        weight_scale.contiguous(),
        bias,
        output,
        activation.rows,
        activation.in_features,
        activation.activation_scale,
    )
    return output
