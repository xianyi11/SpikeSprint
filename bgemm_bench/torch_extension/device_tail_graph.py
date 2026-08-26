"""CUDA 12 device-tail graph support for S4.2 early exit.

The extension owns the source ``cudaGraph_t`` long enough to instantiate it
with ``cudaGraphInstantiateFlagDeviceLaunch``.  PyTorch 2.4's public
``torch.cuda.CUDAGraph`` wrapper instantiates a host graph immediately and does
not expose either CUDA graph handle.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional

import torch


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_device_tail_graph_v3"


@functools.lru_cache(maxsize=1)
def load_device_tail_graph_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import CUDA_HOME, load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot build device-tail graphs")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    cuda_include = Path(CUDA_HOME) / "include"
    if not (cuda_include / "cuda_runtime_api.h").is_file():
        cuda_include = Path("/usr/local/cuda/include")
    if not (cuda_include / "cuda_runtime_api.h").is_file():
        raise RuntimeError("cannot locate CUDA runtime headers")
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "device_tail_graph.cpp"),
            str(_HERE / "device_tail_graph_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        extra_include_paths=[str(cuda_include)],
        with_cuda=True,
        verbose=verbose,
    )


def device_tail_graph_available(*, build: bool = False) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        if build:
            load_device_tail_graph_extension()
    except (OSError, RuntimeError):
        return False
    return True


def fused_margin_decision_(
    logits: torch.Tensor,
    margins: torch.Tensor,
    top_indices: torch.Tensor,
    thresholds: torch.Tensor,
    min_timestep: torch.Tensor,
    max_timestep: torch.Tensor,
    exit_timestep: torch.Tensor,
    launch_error: torch.Tensor,
    next_graph_handles: torch.Tensor,
    timestep: int,
) -> None:
    """Write top-2 metadata and tail-launch the next graph when required."""

    load_device_tail_graph_extension().fused_margin_decision_(
        logits,
        margins,
        top_indices,
        thresholds,
        min_timestep,
        max_timestep,
        exit_timestep,
        launch_error,
        next_graph_handles,
        int(timestep),
    )


def fused_accumulate_margin_decision_(
    delta_logits: torch.Tensor,
    previous_logits: torch.Tensor,
    cumulative_logits: torch.Tensor,
    margins: torch.Tensor,
    top_indices: torch.Tensor,
    thresholds: torch.Tensor,
    min_timestep: torch.Tensor,
    max_timestep: torch.Tensor,
    exit_timestep: torch.Tensor,
    launch_error: torch.Tensor,
    next_graph_handles: torch.Tensor,
    timestep: int,
    *,
    initialize_logits: bool,
) -> None:
    """Accumulate one delta and make the Device-Tail decision in one launch."""

    load_device_tail_graph_extension().fused_accumulate_margin_decision_(
        delta_logits,
        previous_logits,
        cumulative_logits,
        margins,
        top_indices,
        thresholds,
        min_timestep,
        max_timestep,
        exit_timestep,
        launch_error,
        next_graph_handles,
        int(timestep),
        bool(initialize_logits),
    )


def fused_head_gemv_accumulate_(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    previous_logits: torch.Tensor,
    cumulative_logits: torch.Tensor,
    *,
    initialize_logits: bool,
) -> None:
    """Experimental head GEMV whose FP16 output is accumulated in-place."""

    load_device_tail_graph_extension().fused_head_gemv_accumulate_(
        input_tensor,
        weight,
        bias,
        previous_logits,
        cumulative_logits,
        bool(initialize_logits),
    )
