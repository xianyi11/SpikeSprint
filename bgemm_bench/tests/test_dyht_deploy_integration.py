from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from bgemm_bench.deploy_runtime import DeployRuntime  # noqa: E402
from bgemm_bench.torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    STBIFState,
    stbif_pack_step,
)


def _attach_w5_metadata(
    linear: nn.Linear,
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: float,
) -> None:
    linear.register_buffer("_deploy_qweight", qweight, persistent=False)
    linear.register_buffer(
        "_deploy_weight_scale", weight_scale, persistent=False
    )
    linear.register_buffer(
        "_deploy_weight_bits",
        torch.tensor(5, dtype=torch.int16, device="cuda"),
        persistent=False,
    )
    linear.register_buffer(
        "_deploy_input_scale",
        torch.tensor(activation_scale, device="cuda"),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 5
    linear._deploy_input_scale_value = activation_scale


def _integer_linear(
    spike: torch.Tensor,
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    codes = (spike / threshold).reshape(-1, spike.shape[-1]).cpu().double()
    accum = codes @ qweight.cpu().double().t()
    shape = (*spike.shape[:-1], qweight.shape[0])
    return (
        accum.reshape(shape).cuda().float()
        * threshold
        * weight_scale
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_runtime_dyht_stbif_frame_is_consumed_once_per_timestep():
    torch.manual_seed(3301)
    batch, tokens, in_features, out_features = 1, 5, 129, 37
    shape = (batch, tokens, in_features)
    threshold = 0.25
    qmin, qmax = -2, 2

    generator = torch.Generator().manual_seed(3307)
    qweight = torch.randint(
        -16,
        16,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    weight_scale = torch.linspace(0.01, 0.03, out_features, device="cuda")
    linear = nn.Linear(
        in_features, out_features, bias=False, device="cuda"
    )
    _attach_w5_metadata(linear, qweight, weight_scale, threshold)

    alpha = torch.linspace(0.18, 0.31, in_features, device="cuda")
    beta = torch.linspace(-0.07, 0.06, in_features, device="cuda")
    gamma = torch.tensor([0.97], device="cuda")
    inputs = [
        torch.randn(shape, device="cuda") * scale
        for scale in (0.31, 0.19, 0.27, 0.13)
    ]

    runtime = DeployRuntime(
        "snn_bitpack",
        bitpack_backend="native_w5a2",
        native_stbif_pack=True,
        native_dyht_stbif=True,
        validate_native_inputs=True,
    )
    assert runtime.native_dyht_stbif
    producer = "snn.blocks.0.norm1.1"
    consumer = "snn.blocks.0.attn.qkv"
    reference_state = STBIFState.create(inputs[0])
    reference_workspace = STBIFPackWorkspace.create(inputs[0])
    cumulative_input = None
    previous_output = None

    for timestep, input_delta in enumerate(inputs):
        cumulative_input = (
            input_delta
            if cumulative_input is None
            else cumulative_input + input_delta
        )
        output = (
            F.hardtanh(
                alpha * cumulative_input + beta,
                min_val=-1.0,
                max_val=1.0,
            )
            * gamma
        )
        output_delta = (
            output if previous_output is None else output - previous_output
        )
        previous_output = output
        expected_frame = stbif_pack_step(
            output_delta,
            reference_state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=reference_workspace,
            emit_dense=True,
            emit_fine=False,
            build_coarse=False,
        )

        token = runtime.native_dyht_stbif_step(
            producer,
            input_delta,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
        )
        pending = runtime._native_stbif_pending[consumer]["frame"]
        assert torch.equal(pending.positive, expected_frame.packed.positive)
        assert torch.equal(pending.negative, expected_frame.packed.negative)
        actual = runtime.linear(
            consumer, linear, token, None, timestep=timestep
        )
        expected = _integer_linear(
            expected_frame.spike,
            qweight,
            weight_scale,
            threshold,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=2e-5)
        assert consumer not in runtime._native_stbif_pending

    assert runtime.counters["native_dyht_stbif_calls"] == 4
    assert runtime.counters["native_dyht_stbif_state_allocations"] == 1
    assert runtime.counters["native_dyht_stbif_workspace_allocations"] == 1
    assert runtime.counters["native_dyht_stbif_cache_misses"] == 1
    assert runtime.counters["native_dyht_stbif_cache_hits"] == 3
    assert runtime.counters["native_dyht_baseline_launches_subsumed"] == 26
    assert runtime.counters["native_stbif_calls"] == 4
    assert runtime.counters["native_stbif_cache_hits"] == 4
    assert runtime.metadata["native_dyht_stbif_layers"][producer][
        "state_transition"
    ] == "exactly_one_timestep_per_call"
