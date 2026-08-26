from __future__ import annotations

import pytest
import torch

from bgemm_bench.torch_extension.fc2_exact_sparse import fc2_exact_sparse_out
from bgemm_bench.torch_extension.native_bgemm import pack_a2
from bgemm_bench.torch_extension.native_w4_bgemm import (
    pack_w4,
    w4a2_linear_packed,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)


@pytest.mark.parametrize("density", [0.0, 0.02, 0.5, 1.0])
def test_exact_sparse_matches_integer_oracle(density: float):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(1701)
    m, k, n = 197, 3072, 768
    active = torch.rand((m, k), generator=generator, device=device) < density
    sign = torch.randint(
        0, 2, (m, k), generator=generator, device=device, dtype=torch.int8
    ).mul_(2).sub_(1)
    codes = torch.where(active, sign, torch.zeros_like(sign))
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, device=device, dtype=torch.int8
    )
    scale = torch.rand((n,), generator=generator, device=device) * 0.1
    bias = torch.rand((n,), generator=generator, device=device) - 0.5
    activation_scale = 0.125
    packed = pack_a2(codes.float() * activation_scale, activation_scale)
    weight_kn = qweight.t().contiguous()
    output = torch.empty((m, n), device=device)

    fc2_exact_sparse_out(packed, weight_kn, scale, output, bias=bias)
    accumulator = torch._int_mm(codes.contiguous(), weight_kn)
    expected = accumulator.float() * (scale * activation_scale) + bias
    torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)
    native = w4a2_linear_packed(
        packed, pack_w4(qweight), scale, bias=bias, validate_packed=False
    )
    assert torch.equal(output, native)


def test_cuda_graph_fixed_address_and_replay_updates_input():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(1901)
    m, k, n = 197, 3072, 768
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, device=device, dtype=torch.int8
    )
    scale = torch.ones((n,), device=device)
    output = torch.empty((m, n), device=device)
    positive_codes = torch.zeros((m, k), device=device)
    positive_codes[:, ::97] = 1.0
    negative_codes = torch.zeros((m, k), device=device)
    negative_codes[:, ::89] = -1.0
    packed_positive = pack_a2(positive_codes, 1.0)
    packed_negative = pack_a2(negative_codes, 1.0)
    weight_kn = qweight.t().contiguous()

    for _ in range(3):
        fc2_exact_sparse_out(packed_positive, weight_kn, scale, output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fc2_exact_sparse_out(packed_positive, weight_kn, scale, output)
    pointer = output.data_ptr()
    graph.replay()
    first = output.clone()
    packed_positive.positive.copy_(packed_negative.positive)
    packed_positive.negative.copy_(packed_negative.negative)
    graph.replay()
    second = output.clone()

    assert output.data_ptr() == pointer
    assert not torch.equal(first, second)
    expected = torch._int_mm(negative_codes.to(torch.int8), weight_kn).float()
    torch.testing.assert_close(second, expected, rtol=0.0, atol=0.0)
