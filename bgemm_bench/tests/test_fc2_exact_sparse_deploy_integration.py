from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from bgemm_bench.deploy_runtime import (
    NATIVE_FC2_EXACT_SPARSE_T4_ALLOWLIST,
    DeployRuntime,
)


def _attach_w4_metadata(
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
        torch.tensor(4, dtype=torch.int16, device=qweight.device),
        persistent=False,
    )
    linear.register_buffer(
        "_deploy_input_scale",
        torch.tensor(activation_scale, device=qweight.device),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 4
    linear._deploy_input_scale_value = activation_scale


def _runtime(enabled: bool) -> DeployRuntime:
    return DeployRuntime(
        "snn_sparse_bitpack",
        bitpack_backend="native_w4a2",
        native_stbif_pack=True,
        native_fc2_exact_sparse_t4=enabled,
        validate_native_inputs=True,
    )


def test_fc2_exact_sparse_t4_rejects_non_sparse_or_non_native_scope():
    with pytest.raises(ValueError, match="requires snn_sparse_bitpack"):
        DeployRuntime(
            "snn_bitpack",
            bitpack_backend="native_w4a2",
            native_stbif_pack=True,
            native_fc2_exact_sparse_t4=True,
        )
    with pytest.raises(ValueError, match="requires snn_sparse_bitpack"):
        DeployRuntime(
            "snn_sparse_bitpack",
            bitpack_backend="transport",
            native_fc2_exact_sparse_t4=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fc2_exact_sparse_t4_runtime_is_bitwise_and_fixed_address():
    generator = torch.Generator().manual_seed(7201)
    batch, tokens, in_features, out_features = 1, 17, 512, 129
    threshold = 0.125
    qweight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    weight_scale = torch.linspace(
        0.0025, 0.025, out_features, device="cuda"
    )
    linear = nn.Linear(
        in_features, out_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(linear, qweight, weight_scale, threshold)
    inputs = [
        torch.randn((batch, tokens, in_features), device="cuda") * scale
        for scale in (0.19, 0.11, 0.07, 0.025)
    ]
    producer = "snn.blocks.0.mlp.act.1"
    consumer = "snn.blocks.0.mlp.fc2.0"
    baseline = _runtime(False)
    candidate = _runtime(True)

    candidate_outputs = []
    for timestep, input_delta in enumerate(inputs):
        baseline_token = baseline.native_stbif_step(
            producer,
            input_delta,
            threshold=threshold,
            qmin=0,
            qmax=2,
        )
        candidate_token = candidate.native_stbif_step(
            producer,
            input_delta,
            threshold=threshold,
            qmin=0,
            qmax=2,
        )
        expected = baseline.linear(
            consumer, linear, baseline_token, None, timestep=timestep
        )
        actual = candidate.linear(
            consumer, linear, candidate_token, None, timestep=timestep
        )
        assert torch.equal(actual, expected)
        candidate_outputs.append(actual)

    assert candidate.counters["native_fc2_exact_sparse_t4_calls"] == 1
    assert candidate.counters[
        "native_fc2_exact_sparse_t4_dense_aw_launches_elided"
    ] == 1
    assert candidate.counters[
        "native_fc2_exact_sparse_t4_policy_skips"
    ] == 3
    assert candidate.counters[
        "native_fc2_exact_sparse_t4_workspace_allocations"
    ] == 1
    assert candidate.counters[
        "native_fc2_exact_sparse_t4_weight_copy_allocations"
    ] == 1
    output_pointer = candidate_outputs[-1].data_ptr()
    candidate.seal_native_caches()
    candidate.reset_native_stbif(producer)
    for timestep, input_delta in enumerate(inputs):
        token = candidate.native_stbif_step(
            producer,
            input_delta,
            threshold=threshold,
            qmin=0,
            qmax=2,
        )
        replay = candidate.linear(
            consumer, linear, token, None, timestep=timestep
        )
    assert replay.data_ptr() == output_pointer
    assert candidate.metadata["native_fc2_exact_sparse_t4_layers"][
        consumer
    ]["temporal_merge"] is False
    assert tuple(
        candidate.metadata["native_fc2_exact_sparse_t4_allowlist"]
    ) == NATIVE_FC2_EXACT_SPARSE_T4_ALLOWLIST


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fc2_exact_sparse_t4_excluded_block_uses_dense_native_path():
    generator = torch.Generator().manual_seed(7301)
    in_features, out_features = 512, 65
    threshold = 0.125
    qweight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    linear = nn.Linear(
        in_features, out_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        linear,
        qweight,
        torch.ones(out_features, device="cuda"),
        threshold,
    )
    runtime = _runtime(True)
    producer = "snn.blocks.5.mlp.act.1"
    consumer = "snn.blocks.5.mlp.fc2.0"
    for timestep in range(4):
        token = runtime.native_stbif_step(
            producer,
            torch.randn(1, 3, in_features, device="cuda") * 0.05,
            threshold=threshold,
            qmin=0,
            qmax=2,
        )
        runtime.linear(consumer, linear, token, None, timestep=timestep)
    assert runtime.counters["native_fc2_exact_sparse_t4_calls"] == 0
    assert runtime.counters[
        "native_fc2_exact_sparse_t4_policy_skips"
    ] == 4
