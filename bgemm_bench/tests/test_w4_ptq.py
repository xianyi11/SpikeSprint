from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_snn_timesteps import (  # noqa: E402
    SNNQViT,
    SpikeQuantizer,
    load_quantized_checkpoint,
    quantize_weight_tensor,
    round_half_up,
    weight_scale_selection,
    weight_quantization_bounds,
)


def test_signed_w4_contract_and_historical_rounding():
    assert weight_quantization_bounds(4) == (-8, 7)
    values = torch.tensor(
        [[-8.6, -8.5, -7.5, -0.5, 0.5, 6.5, 7.5]],
        dtype=torch.float32,
    )
    expected = torch.tensor(
        [[-8, -8, -7, 0, 1, 7, 7]], dtype=torch.int8
    )
    actual = round_half_up(values).clamp(-8, 7).to(torch.int8)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_weight_scale_selection_has_one_canonical_value_per_policy():
    assert weight_scale_selection("per_channel") == "per_channel"
    assert (
        weight_scale_selection("per_channel_mse")
        == "per_output_channel_mse_grid"
    )
    with pytest.raises(ValueError, match="granularity"):
        weight_scale_selection("unknown")


@pytest.mark.parametrize("bits", [1, 9, 4.0, True])
def test_weight_bit_contract_rejects_non_writable_widths(bits):
    with pytest.raises(ValueError, match="weight bits"):
        weight_quantization_bounds(bits)


def test_w4_per_channel_absmax_scale_is_explicit_and_deterministic():
    weight = torch.tensor(
        [[-7.0, 0.0, 7.0], [-14.0, 0.0, 7.0]], dtype=torch.float32
    )
    qweight, scale, search = quantize_weight_tensor(weight, 4, "per_channel")

    torch.testing.assert_close(scale, torch.tensor([[1.0], [2.0]]))
    torch.testing.assert_close(
        qweight,
        torch.tensor([[-7, 0, 7], [-7, 0, 4]], dtype=torch.int8),
        atol=0,
        rtol=0,
    )
    assert search["strategy"] == "absmax"
    assert qweight.min().item() >= -8
    assert qweight.max().item() <= 7


def test_per_channel_mse_search_never_worsens_baseline():
    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(16, 257, generator=generator)
    weight[0, 0] = 10.0

    baseline_q, baseline_scale, _ = quantize_weight_tensor(
        weight, 4, "per_channel"
    )
    optimized_q, optimized_scale, search = quantize_weight_tensor(
        weight, 4, "per_channel_mse"
    )
    baseline_error = (
        baseline_q.float() * baseline_scale - weight
    ).square().mean(dim=1)
    optimized_error = (
        optimized_q.float() * optimized_scale - weight
    ).square().mean(dim=1)

    assert torch.all(optimized_error <= baseline_error)
    assert torch.any(optimized_error < baseline_error)
    assert search["strategy"] == "mse_grid"
    assert search["candidate_count"] == len(search["clip_ratios"])
    assert 0.5 <= search["selected_clip_ratio_min"] <= 1.0
    assert optimized_q.dtype == torch.int8
    assert optimized_q.min().item() >= -8
    assert optimized_q.max().item() <= 7


def test_w5_per_channel_baseline_math_is_unchanged():
    weight = torch.tensor(
        [[-3.0, -1.5, -0.1, 0.1, 1.5, 3.0]], dtype=torch.float32
    )
    qweight, scale, _ = quantize_weight_tensor(weight, 5, "per_channel")
    expected_scale = weight.abs().amax(dim=1, keepdim=True) / 15.0
    expected_qweight = (
        torch.floor(weight / expected_scale + 0.5)
        .clamp(-16, 15)
        .to(torch.int8)
    )
    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)
    torch.testing.assert_close(qweight, expected_qweight, atol=0, rtol=0)


W4_CHECKPOINT = (
    ROOT
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
W4_MSE_CHECKPOINT = (
    ROOT
    / "results/snn_eval/w4-block-pc-mse-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_mse_fp32_io.pt"
)


@pytest.mark.skipif(
    not W4_CHECKPOINT.is_file(),
    reason="local compact W4 checkpoint artifact is not present",
)
def test_compact_w4_checkpoint_loads_for_qann_and_a2_snn_reference():
    model = load_quantized_checkpoint(W4_CHECKPOINT)
    assert model._deploy_checkpoint_metadata == {
        "format": "binary_neuron_quantized_qann_v2",
        "bits": 4,
        "granularity": "per_channel",
        "scope": "block",
        "qmin": -8,
        "qmax": 7,
        "rounding": "floor(x + 0.5)",
        "scale_selection": "per_channel",
        "source_checkpoint_sha256": (
            "792e45dfb6d065cac46f1de65299167ee6a81918c420caa6352905ce5cada164"
        ),
    }
    assert "_deploy_checkpoint_metadata" not in model.state_dict()
    assert "_deploy_checkpoint_metadata" not in model._buffers
    assert "_deploy_checkpoint_metadata" not in model._parameters
    assert "_deploy_checkpoint_metadata" not in model._modules
    deploy_modules = [
        module for module in model.modules() if hasattr(module, "_deploy_qweight")
    ]
    assert len(deploy_modules) == 48
    assert all(module._deploy_weight_bits_value == 4 for module in deploy_modules)
    assert all(module._deploy_qweight.dtype == torch.int8 for module in deploy_modules)
    assert all(module._deploy_qweight.min().item() >= -8 for module in deploy_modules)
    assert all(module._deploy_qweight.max().item() <= 7 for module in deploy_modules)

    snn = SNNQViT(
        model,
        timesteps=8,
        realization_steps=2,
        encoding="analog",
    )
    spike_quantizers = [
        module for module in snn.modules() if isinstance(module, SpikeQuantizer)
    ]
    assert len(spike_quantizers) == 97
    assert any(module.qmin < 0 for module in spike_quantizers)
    assert all(module.qmin <= 0 <= module.qmax for module in spike_quantizers)


@pytest.mark.skipif(
    not W4_MSE_CHECKPOINT.is_file(),
    reason="local compact W4 MSE checkpoint artifact is not present",
)
def test_compact_w4_mse_checkpoint_preserves_scale_selection_metadata():
    model = load_quantized_checkpoint(W4_MSE_CHECKPOINT)
    metadata = model._deploy_checkpoint_metadata
    assert metadata["bits"] == 4
    assert metadata["granularity"] == "per_channel_mse"
    assert metadata["scale_selection"] == "per_output_channel_mse_grid"
    assert metadata["qmin"] == -8
    assert metadata["qmax"] == 7
