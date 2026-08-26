"""Exact SKS adapter for the official APNN-TC v78 W1A4 kernel."""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_APNN = _ROOT / "third_party" / "p4" / "APNN-TC" / "APNN-TC-kernel"
_UPSTREAM = _APNN / "bmmaTensorCoreGemm" / "versions" / "78_bmmaTensorCoreGemm.cu"


@dataclass(frozen=True)
class PackedAPNNW4:
    positive: torch.Tensor
    negative: torch.Tensor
    unsigned_weight: torch.Tensor
    signed_row_sum: torch.Tensor
    logical_m: int
    n: int
    k: int
    ternary: bool


@functools.lru_cache(maxsize=1)
def load_sks_apnn_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("APNN-TC requires CUDA")
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("the APNN-TC BMMA adapter requires sm80+")
    if not _UPSTREAM.is_file():
        raise FileNotFoundError(f"official APNN-TC v78 source is missing: {_UPSTREAM}")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name="binary_neuron_sks_apnn_w4_v1",
        sources=[
            str(_HERE / "sks_apnn_w4.cpp"),
            str(_HERE / "sks_apnn_w4_kernel.cu"),
        ],
        extra_include_paths=[
            str(_UPSTREAM.parent),
            str(_APNN / "Common"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def _pack_bit_plane(values: np.ndarray, padded_rows: int) -> np.ndarray:
    """Pack row-major 0/1 values with logical K index in the uint32 bit index."""

    rows, k = values.shape
    if k % 32:
        raise ValueError("APNN-TC requires K divisible by 32")
    padded = np.zeros((padded_rows, k), dtype=np.uint8)
    padded[:rows] = values.astype(np.uint8, copy=False)
    byte_rows = np.packbits(padded, axis=1, bitorder="little")
    return np.ascontiguousarray(byte_rows).view("<u4")


def pack_sks_apnn_w4(
    activation: np.ndarray,
    weight: np.ndarray,
    *,
    device: torch.device,
) -> PackedAPNNW4:
    """Pack logical ``A[M,K]`` and signed ``W[K,N]`` for APNN v78."""

    if activation.dtype != np.int8 or activation.ndim != 2:
        raise TypeError("activation must be a 2-D NumPy INT8 matrix")
    if weight.dtype != np.int8 or weight.ndim != 2:
        raise TypeError("weight must be a 2-D NumPy INT8 matrix")
    m, k = map(int, activation.shape)
    if weight.shape[0] != k:
        raise ValueError("activation/weight K mismatch")
    n = int(weight.shape[1])
    if k % 128 or n % 16:
        raise ValueError("APNN-TC v78 requires K%128==0 and N%16==0")
    if int(weight.min()) < -8 or int(weight.max()) > 7:
        raise ValueError("weight is not signed W4")
    values = set(map(int, np.unique(activation)))
    if not values.issubset({-1, 0, 1}):
        raise ValueError("activation is not binary/ternary")
    ternary = -1 in values
    padded_m = ((m + 63) // 64) * 64
    positive_np = _pack_bit_plane(activation > 0, padded_m)
    negative_np = _pack_bit_plane(activation < 0, padded_m)

    # APNN interprets four planes as an unsigned integer.  Store u=w+8 and
    # apply the exact signed correction in the extension epilogue.
    unsigned = weight.T.astype(np.int16) + 8
    planes = np.stack(
        [_pack_bit_plane(((unsigned >> bit) & 1).astype(np.uint8), n)
         for bit in range(4)],
        axis=0,
    )
    row_sum = activation.astype(np.int32).sum(axis=1, dtype=np.int32)

    def cuda_i32(array: np.ndarray) -> torch.Tensor:
        signed = np.ascontiguousarray(array).view(np.int32)
        return torch.from_numpy(signed).to(device=device, non_blocking=False)

    return PackedAPNNW4(
        positive=cuda_i32(positive_np),
        negative=cuda_i32(negative_np),
        unsigned_weight=cuda_i32(planes),
        signed_row_sum=cuda_i32(row_sum),
        logical_m=m,
        n=n,
        k=k,
        ternary=ternary,
    )


@dataclass
class APNNWorkspace:
    raw_positive: torch.Tensor
    raw_negative: torch.Tensor
    output: torch.Tensor

    @classmethod
    def create(cls, packed: PackedAPNNW4) -> "APNNWorkspace":
        options = {"dtype": torch.int32, "device": packed.positive.device}
        raw_shape = (packed.positive.shape[0], packed.n)
        return cls(
            raw_positive=torch.empty(raw_shape, **options),
            raw_negative=torch.empty(raw_shape, **options),
            output=torch.empty((packed.logical_m, packed.n), **options),
        )


def gemm_complete_out(
    packed: PackedAPNNW4, workspace: APNNWorkspace
) -> torch.Tensor:
    load_sks_apnn_extension().gemm_complete_out(
        packed.positive,
        packed.negative,
        packed.unsigned_weight,
        packed.signed_row_sum,
        workspace.raw_positive,
        workspace.raw_negative,
        workspace.output,
        packed.ternary,
    )
    return workspace.output


def gemm_core_out(
    packed_activation: torch.Tensor,
    unsigned_weight: torch.Tensor,
    raw_output: torch.Tensor,
) -> torch.Tensor:
    load_sks_apnn_extension().gemm_core_out(
        packed_activation, unsigned_weight, raw_output
    )
    return raw_output
