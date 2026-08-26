from __future__ import annotations

import numpy as np
import pytest
import torch

from torch_extension.sks_apnn_w4 import (
    APNNWorkspace,
    gemm_complete_out,
    pack_sks_apnn_w4,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("ternary", [False, True])
def test_apnn_signed_w4_adapter_is_exact(ternary: bool) -> None:
    rng = np.random.default_rng(20260825 + int(ternary))
    m, k, n = 67, 128, 32
    if ternary:
        activation = rng.choice(
            np.array([-1, 0, 1], dtype=np.int8),
            size=(m, k), p=(0.05, 0.90, 0.05),
        )
    else:
        activation = (rng.random((m, k)) >= 0.9).astype(np.int8)
    weight = rng.integers(-8, 8, size=(k, n), dtype=np.int8)

    packed = pack_sks_apnn_w4(
        activation, weight, device=torch.device("cuda")
    )
    workspace = APNNWorkspace.create(packed)
    actual = gemm_complete_out(packed, workspace)
    expected = torch.from_numpy(activation.astype(np.float32)).cuda() @ torch.from_numpy(
        weight.astype(np.float32)
    ).cuda()
    torch.cuda.synchronize()

    assert tuple(packed.positive.shape) == (128, k // 32)
    assert tuple(packed.unsigned_weight.shape) == (4, n, k // 32)
    assert torch.equal(actual, expected.to(torch.int32))
