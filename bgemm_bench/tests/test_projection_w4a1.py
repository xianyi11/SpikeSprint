from __future__ import annotations

import pytest
import torch

from torch_extension.native_bgemm import pack_a2
from torch_extension.native_w4_bgemm import pack_w4, w4a1_linear_packed
from torch_extension.projection_w4a1 import (
    VARIANTS,
    gemm_out,
    linear_out,
    resources,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Projection W4A1 requires CUDA"
)


@pytest.fixture(scope="module")
def projection_case():
    torch.manual_seed(20260825)
    activation = (
        torch.rand((197, 768), device="cuda") < 0.1
    ).to(torch.float32)
    weight = torch.randint(
        -8, 8, (768, 768), dtype=torch.int8, device="cuda"
    )
    packed_activation = pack_a2(activation, 1.0, validate=False)
    packed_weight = pack_w4(weight.T.contiguous(), validate=False)
    reference = (activation @ weight.float()).to(torch.int32)
    return packed_activation, packed_weight, reference


@pytest.mark.parametrize(
    "variant", [name for name in VARIANTS if name != "legacy_transpose"]
)
def test_projection_core_is_exact(projection_case, variant):
    activation, weight, reference = projection_case
    output = torch.empty_like(reference)
    gemm_out(activation, weight, output, variant=variant)
    torch.cuda.synchronize()
    assert torch.equal(output, reference)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_projection_fp16_is_exact(projection_case, variant):
    activation, weight, reference = projection_case
    scale = torch.ones(768, dtype=torch.float16, device="cuda")
    bias = torch.zeros_like(scale)
    output = torch.empty((197, 768), dtype=torch.float16, device="cuda")
    linear_out(
        activation, weight, scale, bias, output, variant=variant
    )
    torch.cuda.synchronize()
    assert torch.equal(output, reference.to(torch.float16))


def test_g4_two_stage_meets_resource_gate():
    record = resources("g4_m64n128_w4", fp16_output=True)
    assert record["threads"] == 128
    assert record["dynamic_smem_bytes"] == 36 * 1024
    assert record["registers_per_thread"] <= 160
    assert record["local_bytes_per_thread"] == 0
    assert record["active_ctas_per_sm"] >= 3
    assert record["grid_x"] * record["grid_y"] == 24


def test_three_stage_resource_tradeoff_is_visible():
    two_stage = resources("g4_m64n128_w4", fp16_output=True)
    three_stage = resources(
        "g4_m64n128_w4_stage3", fp16_output=True
    )
    assert three_stage["dynamic_smem_bytes"] > two_stage["dynamic_smem_bytes"]
    assert three_stage["active_ctas_per_sm"] < two_stage["active_ctas_per_sm"]


def test_m128_horner_core_meets_resource_gate():
    record = resources("g5_m128n64_horner_m4n2", fp16_output=False)
    assert record["threads"] == 256
    assert record["dynamic_smem_bytes"] == 36 * 1024
    assert record["registers_per_thread"] <= 80
    assert record["local_bytes_per_thread"] == 0
    assert record["active_ctas_per_sm"] >= 3
    assert record["grid_x"] * record["grid_y"] == 24
    assert record["cta_m"] == 128
    assert record["cta_n"] == 64


def test_auto_dispatch_selects_guarded_projection(projection_case, monkeypatch):
    activation, weight, reference = projection_case
    scale = torch.ones(768, dtype=torch.float16, device="cuda")
    bias = torch.zeros_like(scale)
    monkeypatch.setenv("BGEMM_PROJECTION_W4A1_VARIANT", "AUTO")
    output = w4a1_linear_packed(
        activation,
        weight,
        scale,
        bias,
        polarity="positive",
        validate_packed=False,
        validate_binary=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(output, reference.to(torch.float16))
