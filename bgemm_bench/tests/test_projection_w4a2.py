from __future__ import annotations

import pytest
import torch

from torch_extension.native_bgemm import pack_a2
from torch_extension.native_w4_bgemm import pack_w4
from torch_extension.projection_w4a2 import (
    PRODUCTION_CORE_VARIANT,
    gemm_out,
    negative_row_counts,
    resources,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Projection W4A2 requires CUDA"
)


@pytest.fixture(scope="module")
def ternary_projection_case():
    torch.manual_seed(20260826)
    activity = torch.rand((197, 768), device="cuda") < 0.1
    signs = torch.where(
        torch.rand((197, 768), device="cuda") < 0.5,
        -torch.ones((), device="cuda"),
        torch.ones((), device="cuda"),
    )
    activation = torch.where(activity, signs, 0.0)
    weight = torch.randint(
        -8, 8, (768, 768), dtype=torch.int8, device="cuda"
    )
    packed_activation = pack_a2(activation, 1.0, validate=False)
    packed_weight = pack_w4(weight.T.contiguous(), validate=False)
    reference = (activation @ weight.float()).to(torch.int32)
    return activation, packed_activation, packed_weight, reference


def test_projection_ternary_complement_horner_is_exact(
    ternary_projection_case,
):
    dense, activation, weight, reference = ternary_projection_case
    row_counts = negative_row_counts(dense)
    output = torch.empty_like(reference)
    gemm_out(
        activation,
        weight,
        row_counts,
        output,
        variant=PRODUCTION_CORE_VARIANT,
    )
    torch.cuda.synchronize()
    assert torch.equal(output, reference)


def test_negative_row_count_metadata_is_exact(ternary_projection_case):
    dense, _, _, _ = ternary_projection_case
    counts = negative_row_counts(dense)
    assert counts.dtype == torch.int32
    assert counts.is_contiguous()
    assert torch.equal(counts.cpu(), (dense.cpu() < 0).sum(dim=1).int())


def test_projection_ternary_resource_gate():
    record = resources(PRODUCTION_CORE_VARIANT)
    assert record["threads"] == 256
    assert record["dynamic_smem_bytes"] == 48 * 1024
    assert record["registers_per_thread"] <= 114
    assert record["local_bytes_per_thread"] == 0
    assert record["active_ctas_per_sm"] >= 2
    assert record["grid_x"] * record["grid_y"] == 24
    assert record["complement_identity"]
    assert record["cache_activation"]
