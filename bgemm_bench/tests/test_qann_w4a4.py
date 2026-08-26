from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bgemm_bench" / "scripts"))

from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    W4A4Linear,
    convert_qann_to_w4a4_,
    load_qann_w4a4_extension,
)
from bgemm_bench.scripts import eval_snn_timesteps as evaluation  # noqa: E402


CHECKPOINT = (
    REPO_ROOT
    / "bgemm_bench"
    / "results"
    / "snn_eval"
    / "w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


@pytest.fixture(scope="module", autouse=True)
def require_s4_tensor_cores():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("signed-s4 Tensor Cores require sm80+")
    load_qann_w4a4_extension()


class Quantizer(nn.Module):
    def __init__(self, scale: float, qmin: int, qmax: int):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(scale))
        self.s_max = nn.Parameter(
            torch.tensor(1000.0), requires_grad=False
        )
        self.lo = qmin
        self.hi = qmax


def make_linear(
    n: int, k: int, seed: int, scale: float = 0.125
) -> nn.Linear:
    generator = torch.Generator().manual_seed(seed)
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, dtype=torch.int8
    )
    weight_scale = torch.linspace(0.001, 0.02, n)
    bias = torch.linspace(-0.25, 0.5, n)
    linear = nn.Linear(k, n).cuda()
    with torch.no_grad():
        linear.weight.copy_(qweight.cuda().float() * weight_scale.cuda()[:, None])
        linear.bias.copy_(bias.cuda())
    linear.register_buffer(
        "_deploy_qweight", qweight.cuda().contiguous(), persistent=False
    )
    linear.register_buffer(
        "_deploy_weight_scale",
        weight_scale.cuda().contiguous(),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 4
    return linear


@pytest.mark.parametrize(
    ("shape", "n", "k"),
    [
        ((1, 1, 32), 8, 32),
        ((1, 7, 64), 24, 64),
        ((1, 197, 768), 768, 768),
        ((1, 17, 3072), 768, 3072),
    ],
)
@pytest.mark.parametrize(
    ("qmin", "qmax"), [(-2, 2), (0, 2)]
)
def test_w4a4_linear_is_integer_exact(shape, n, k, qmin, qmax):
    scale = 0.125
    linear = make_linear(n, k, seed=n + k)
    quantizer = Quantizer(scale, qmin, qmax).cuda()
    operator = W4A4Linear(linear, quantizer)
    generator = torch.Generator().manual_seed(n * 1000 + k)
    raw = torch.randn(shape, generator=generator).cuda() * 0.7
    codes = torch.floor(raw / scale + 0.5).clamp(qmin, qmax)
    expected_integer = (
        codes.reshape(-1, k).cpu().double()
        @ linear._deploy_qweight.cpu().double().t()
    ).cuda().float().view(*shape[:-1], n)
    expected = (
        expected_integer
        * scale
        * linear._deploy_weight_scale
        + linear.bias
    )
    actual = operator(raw)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-6)


def test_w4a4_quantizer_tie_contract():
    scale = 0.25
    linear = make_linear(8, 32, seed=7)
    quantizer = Quantizer(scale, -2, 2).cuda()
    operator = W4A4Linear(linear, quantizer)
    values = torch.tensor(
        [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
        device="cuda",
    ) * scale
    raw = values.repeat(6)[:32].view(1, 1, 32).contiguous()
    codes = torch.floor(raw / scale + 0.5).clamp(-2, 2)
    integer = (
        codes.reshape(-1, 32).cpu().double()
        @ linear._deploy_qweight.cpu().double().t()
    ).cuda().float()
    expected = (
        integer.view(1, 1, 8)
        * scale
        * linear._deploy_weight_scale
        + linear.bias
    )
    torch.testing.assert_close(
        operator(raw), expected, rtol=0.0, atol=2e-6
    )


def test_real_qann_conversion_has_same_output_shape_and_finite_logits():
    model = evaluation.load_quantized_checkpoint(CHECKPOINT).eval().cuda()
    convert_qann_to_w4a4_(model)
    images = torch.randn(1, 3, 224, 224, device="cuda")
    with torch.inference_mode():
        logits = model(images)
    assert logits.shape == (1, 1000)
    assert torch.isfinite(logits).all()
