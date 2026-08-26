from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy_runtime import (  # noqa: E402
    SNN_VARIANT_NAMES,
    VARIANT_SPECS,
    DeployRuntime,
    get_variant_spec,
    native_stbif_consumer,
    native_stbif_producer,
    pack_ternary,
    select_native_aw_sparse,
    ternary_roundtrip,
    unpack_ternary,
)


def _random_ternary(shape, threshold=0.25):
    generator = torch.Generator().manual_seed(7)
    signs = torch.randint(-1, 2, shape, generator=generator)
    return signs.float() * threshold


@pytest.mark.parametrize("last_dim", [1, 31, 32, 33, 65])
def test_positive_negative_bitpack_roundtrip_is_exact(last_dim):
    spikes = _random_ternary((2, 3, last_dim))
    packed = pack_ternary(spikes, threshold=0.25)

    assert packed.positive.dtype == torch.int32
    assert packed.negative.dtype == torch.int32
    assert packed.positive.shape == (2, 3, (last_dim + 31) // 32)
    torch.testing.assert_close(unpack_ternary(packed), spikes, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        ternary_roundtrip(spikes, 0.25), spikes, rtol=0.0, atol=0.0
    )


def test_variant_matrix_has_qann_point_and_four_snn_curves():
    assert tuple(VARIANT_SPECS) == (
        "qann_dense",
        "snn_dense",
        "snn_sparse",
        "snn_bitpack",
        "snn_sparse_bitpack",
    )
    assert SNN_VARIANT_NAMES == tuple(VARIANT_SPECS)[1:]
    factors = {
        (get_variant_spec(name).sparsity, get_variant_spec(name).bitpack)
        for name in SNN_VARIANT_NAMES
    }
    assert factors == {(False, False), (True, False), (False, True), (True, True)}
    assert VARIANT_SPECS["qann_dense"].kind == "point"
    assert all(VARIANT_SPECS[name].kind == "curve" for name in SNN_VARIANT_NAMES)
    assert VARIANT_SPECS["snn_dense"].release_eligible is True
    assert VARIANT_SPECS["snn_sparse"].release_eligible is False
    assert VARIANT_SPECS["snn_bitpack"].release_eligible is False


@pytest.mark.parametrize(
    ("policy", "name", "timestep", "expected"),
    [
        ("always", "blocks.0.mlp.fc2", 0, True),
        ("never", "blocks.0.mlp.fc2", 7, False),
        ("profiled_t7_t8", "blocks.0.mlp.fc2", None, False),
        ("profiled_t7_t8", "blocks.0.mlp.fc2", 5, False),
        ("profiled_t7_t8", "blocks.0.mlp.fc2", 6, True),
        ("profiled_t7_t8", "blocks.0.mlp.fc2", 7, True),
        ("profiled_t7_t8", "head", 7, False),
    ],
)
def test_native_aw_sparse_policy(policy, name, timestep, expected):
    assert select_native_aw_sparse(policy, name, timestep) is expected


def test_native_aw_sparse_policy_rejects_unknown_policy():
    with pytest.raises(ValueError, match="unknown native AW sparse policy"):
        select_native_aw_sparse("unknown", "blocks.0.mlp.fc2", 0)


@pytest.mark.parametrize(
    ("producer", "consumer", "layout"),
    [
        ("snn.blocks.3.norm1.1", "snn.blocks.3.attn.qkv", "identity"),
        (
            "snn.blocks.3.attn.after_attn_quan",
            "snn.blocks.3.attn.proj",
            "heads_to_channels",
        ),
        ("snn.blocks.3.norm2.1", "snn.blocks.3.mlp.fc1", "identity"),
        ("snn.blocks.3.mlp.act.1", "snn.blocks.3.mlp.fc2.0", "identity"),
    ],
)
def test_native_stbif_mapping_is_bijective(producer, consumer, layout):
    assert native_stbif_consumer(producer) == (consumer, layout)
    assert native_stbif_producer(consumer) == producer


def test_native_stbif_mapping_excludes_attention_and_head_quantizers():
    assert native_stbif_consumer("blocks.0.attn.quan_q") is None
    assert native_stbif_consumer("fc_norm.1") is None
    assert native_stbif_producer("head") is None


def test_native_stbif_pack_is_explicit_and_requires_native_bitpack():
    runtime = DeployRuntime("snn_bitpack")
    assert runtime.native_stbif_pack is False
    assert runtime.native_dyht_stbif is False
    assert runtime.native_w4_proj_residual_dyht_stbif is False
    assert runtime.metadata["native_stbif_pack"] is False
    assert (
        runtime.metadata["native_w4_proj_residual_dyht_stbif"] is False
    )
    with pytest.raises(ValueError, match="requires a bit-pack variant"):
        DeployRuntime("snn_dense", native_stbif_pack=True)
    with pytest.raises(ValueError, match="requires native_stbif_pack"):
        DeployRuntime("snn_dense", native_dyht_stbif=True)
    with pytest.raises(ValueError, match="requires a bit-pack variant"):
        DeployRuntime(
            "snn_bitpack",
            bitpack_backend="transport",
            native_stbif_pack=True,
        )
    with pytest.raises(ValueError, match="requires native_w4a2"):
        DeployRuntime(
            "snn_bitpack",
            bitpack_backend="transport",
            native_w4_proj_residual_dyht_stbif=True,
        )


@pytest.mark.parametrize(
    ("fc1_gate", "fc2_gate"),
    [("1", "0"), ("0", "1")],
)
def test_s12_t1_w4a1_gates_must_be_paired(
    monkeypatch, fc1_gate, fc2_gate
):
    monkeypatch.setenv("BGEMM_S12_FC1_T1_POSITIVE_ONLY", fc1_gate)
    monkeypatch.setenv("BGEMM_S12_FC2_T1_W4A1", fc2_gate)
    with pytest.raises(ValueError, match="enabled or disabled together"):
        DeployRuntime("snn_bitpack")


@pytest.mark.parametrize("invalid", ["", "2", "true", "-1"])
def test_s12_t1_w4a1_gates_are_strict_binary(monkeypatch, invalid):
    monkeypatch.setenv("BGEMM_S12_FC1_T1_POSITIVE_ONLY", invalid)
    monkeypatch.setenv("BGEMM_S12_FC2_T1_W4A1", "0")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        DeployRuntime("snn_bitpack")


def test_s12_1_fc2_tile_is_strict(monkeypatch):
    monkeypatch.setenv("BGEMM_S12_1_FC2_TILE", "N32")
    with pytest.raises(ValueError, match="must be 0, M32N64, or M32N32"):
        DeployRuntime("snn_bitpack")


def test_s12_1_fc2_tile_requires_s12(monkeypatch):
    monkeypatch.setenv("BGEMM_S12_1_FC2_TILE", "M32N32")
    with pytest.raises(ValueError, match="requires the paired S12 gates"):
        DeployRuntime("snn_bitpack")


@pytest.mark.parametrize("variant", ["S7.3", "S7.4", "S7.5"])
@pytest.mark.parametrize("mode", ["decision", "custom_gemv"])
def test_s73_head_accumulation_mode_is_explicit(monkeypatch, variant, mode):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", variant)
    monkeypatch.setenv("BGEMM_S73_HEAD_ACCUMULATION", mode)
    runtime = DeployRuntime(
        "snn_sparse_bitpack", bitpack_backend="native_w4a2"
    )
    assert runtime.snn_opt_variant == variant
    assert runtime.s73_head_accumulation == mode
    assert runtime.metadata["s73_head_accumulation"] == mode


def test_s752_enables_all_step_qkv_fusion_without_changing_runtime_family(
    monkeypatch,
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_5_2_FUSED_QKV_STBIF", "1")
    runtime = DeployRuntime(
        "snn_sparse_bitpack",
        bitpack_backend="native_w4a2",
        native_aa_mode="imma",
        native_stbif_pack=True,
        native_qkv_stbif=True,
    )
    assert runtime.snn_opt_variant == "S7.5"
    assert runtime.s75_fused_qkv_all_steps is True
    assert runtime.native_w4_qkv_stbif_enabled is True
    assert runtime.metadata["s752_fused_qkv_all_steps"] is True
    assert runtime.metadata["native_w4_qkv_stbif"] is True


@pytest.mark.parametrize(
    "flag_name",
    ["BGEMM_S10_FUSED_STBIF_VEC4", "BGEMM_S10_QKV_TAIL"],
)
def test_s10_vec4_flag_and_legacy_alias_enable_all_fused_stbif(
    monkeypatch, flag_name
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_5_2_FUSED_QKV_STBIF", "1")
    monkeypatch.setenv(flag_name, "1")
    runtime = DeployRuntime(
        "snn_sparse_bitpack",
        bitpack_backend="native_w4a2",
        native_aa_mode="imma",
        native_stbif_pack=True,
        native_qkv_stbif=True,
    )
    assert runtime.s10_fused_stbif_vec4 is True
    assert runtime.s10_qkv_tail is True
    assert runtime.metadata["s10_fused_stbif_vec4"] is True
    assert runtime.metadata["s10_qkv_tail"] is True


def _enable_s10_3_environment(monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_5_2_FUSED_QKV_STBIF", "1")
    monkeypatch.setenv("BGEMM_S10_FUSED_STBIF_VEC4", "1")
    monkeypatch.setenv("BGEMM_S10_3_AA_INT4", "1")


def test_s10_3_int4_requires_complete_s10_runtime(monkeypatch):
    monkeypatch.setenv("BGEMM_S10_3_AA_INT4", "1")
    with pytest.raises(ValueError, match="complete production S10 path"):
        DeployRuntime("snn_sparse_bitpack", bitpack_backend="native_w4a2")


def test_s10_3_int4_runtime_contract_and_metadata(monkeypatch):
    _enable_s10_3_environment(monkeypatch)
    runtime = DeployRuntime(
        "snn_sparse_bitpack",
        bitpack_backend="native_w4a2",
        native_aa_mode="imma",
        native_stbif_pack=True,
        native_aa_output_pack=True,
        native_qkv_stbif=True,
    )

    assert runtime.s10_3_aa_int4_enabled is True
    assert runtime.native_w4_qkv_stbif_enabled is True
    assert runtime.metadata["s10_3_aa_int4"] is True
    assert runtime.metadata["native_aa_backend"] == (
        "imma_s4_tensor_core_m16n8k64"
    )
    assert "packed_s4" in runtime.metadata["native_aa_qkv_state_update"]
    assert "s10_3_aa_s4_tensor_core" in runtime.metadata["backend"]


def test_s10_3_int4_environment_value_is_strict(monkeypatch):
    monkeypatch.setenv("BGEMM_S10_3_AA_INT4", "true")
    with pytest.raises(ValueError, match="BGEMM_S10_3_AA_INT4 must be 0 or 1"):
        DeployRuntime("snn_dense")


def test_sparse_linear_matches_dense_with_and_without_bias():
    generator = torch.Generator().manual_seed(3)
    linear = nn.Linear(7, 5)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(5, 7, generator=generator))
        linear.bias.copy_(torch.randn(5, generator=generator))
    inputs = torch.randn(2, 4, 7, generator=generator)
    inputs[inputs.abs() < 0.7] = 0
    dense = DeployRuntime("snn_dense")
    sparse = DeployRuntime("snn_sparse")

    for bias in (None, linear.bias / 2):
        expected = dense.linear("layer", linear, inputs, bias)
        actual = sparse.linear("layer", linear, inputs, bias)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    assert sparse.counters["sparse_linear_calls"] == 2
    assert sparse.counters["sparse_conversions"] == 2
    assert sparse.counters["sparse_dense_elements"] == 2 * inputs.numel()
    assert sparse.counters["sparse_nnz"] == 2 * int(torch.count_nonzero(inputs))


def test_sparse_attention_delta_operators_match_dense():
    generator = torch.Generator().manual_seed(11)
    q_delta = torch.randn(2, 3, 4, 5, generator=generator)
    k_delta = torch.randn(2, 3, 6, 5, generator=generator)
    q_previous = torch.randn(2, 3, 4, 5, generator=generator)
    k_previous = torch.randn(2, 3, 6, 5, generator=generator)
    attention_delta = torch.randn(2, 3, 4, 6, generator=generator)
    value_delta = torch.randn(2, 3, 6, 5, generator=generator)
    attention_previous = torch.randn(2, 3, 4, 6, generator=generator)
    value_previous = torch.randn(2, 3, 6, 5, generator=generator)
    for delta in (q_delta, k_delta, attention_delta, value_delta):
        delta[delta.abs() < 0.8] = 0

    dense = DeployRuntime("snn_dense")
    sparse = DeployRuntime("snn_sparse")
    torch.testing.assert_close(
        sparse.qk("qk", q_delta, k_delta, q_previous, k_previous),
        dense.qk("qk", q_delta, k_delta, q_previous, k_previous),
        rtol=1e-5,
        atol=2e-6,
    )
    torch.testing.assert_close(
        sparse.av(
            "av",
            attention_delta,
            value_delta,
            attention_previous,
            value_previous,
        ),
        dense.av(
            "av",
            attention_delta,
            value_delta,
            attention_previous,
            value_previous,
        ),
        rtol=1e-5,
        atol=2e-6,
    )
    assert sparse.counters["sparse_bmm_calls"] == 4
    assert sparse.counters["sparse_conversions"] == 4
    expected_dense_elements = (
        k_delta.numel()
        + q_delta.numel()
        + value_delta.numel()
        + attention_delta.numel()
    )
    expected_nnz = sum(
        int(torch.count_nonzero(delta))
        for delta in (k_delta, q_delta, value_delta, attention_delta)
    )
    assert sparse.counters["sparse_dense_elements"] == expected_dense_elements
    assert sparse.counters["sparse_nnz"] == expected_nnz


def test_bitpack_runtime_counters_and_metadata_are_json_serializable():
    runtime = DeployRuntime("snn_sparse_bitpack")
    spikes = _random_ternary((2, 33))
    torch.testing.assert_close(
        runtime.spike("blocks.0.attn.quan_q", spikes, torch.tensor([0.25])),
        spikes,
        rtol=0.0,
        atol=0.0,
    )
    assert runtime.counters["bitpack_roundtrips"] == 1
    assert runtime.counters["bitpack_plane_words"] == 8
    assert runtime.counters["bitpack_input_elements"] == spikes.numel()
    assert runtime.counters["bitpack_bytes"] == 8 * 4
    assert runtime.metadata["native_sparse_compute"] is True
    assert runtime.metadata["native_packed_compute"] is False
    assert runtime.metadata["release_eligible"] is False
    json.dumps(runtime.metadata)
    json.dumps(runtime.counters)

    runtime.reset_counters()
    assert runtime.counters["bitpack_roundtrips"] == 0
    assert runtime.counters["operators"] == {}


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown deploy variant"):
        DeployRuntime("missing")


def test_native_aa_mode_defaults_disabled_and_rejects_unknown_mode():
    runtime = DeployRuntime("snn_dense")
    assert runtime.native_aa_enabled is False
    assert runtime.native_aa_mode == "disabled"
    assert runtime.metadata["native_aa_compute"] is False
    assert runtime.metadata["release_eligible"] is True

    with pytest.raises(ValueError, match="unknown native AA mode"):
        DeployRuntime("snn_dense", native_aa_mode="unknown")

    imma = DeployRuntime("snn_dense", native_aa_mode="imma")
    assert imma.native_aa_enabled is True
    assert imma.metadata["native_aa_backend"] == "imma_s8_tensor_core"
    with pytest.raises(ValueError, match="requires native AA"):
        DeployRuntime("snn_dense", native_qkv_stbif=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float32, 1e-5, 2e-5),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
    ],
)
def test_cuda_sparse_attention_and_bitpack_paths(dtype, rtol, atol):
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(19)
    left = torch.randn(2, 3, 5, generator=generator).to(device, dtype=dtype)
    right = torch.randn(2, 5, 4, generator=generator).to(device, dtype=dtype)
    left[left.abs() < 0.7] = 0

    sparse = DeployRuntime("snn_sparse")
    actual = sparse.qk(
        "qk",
        left,
        right.transpose(-2, -1),
        torch.zeros_like(left),
        torch.zeros_like(right.transpose(-2, -1)),
    )
    expected = left @ right
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert sparse.counters["sparse_nnz"] > 0
    assert sparse.counters["sparse_dense_elements"] > sparse.counters["sparse_nnz"]

    spikes = _random_ternary((2, 65)).to(device, dtype=dtype)
    packed = DeployRuntime("snn_bitpack")
    torch.testing.assert_close(
        packed.spike("spike", spikes, 0.25), spikes, rtol=0.0, atol=0.0
    )
    assert packed.counters["bitpack_bytes"] == 2 * 2 * 3 * 4


@pytest.mark.parametrize("variant", ["snn_dense", "snn_sparse"])
def test_t1_attention_eliminates_both_zero_history_products(variant):
    generator = torch.Generator().manual_seed(19)
    q_delta = torch.randn(2, 3, 5, 4, generator=generator)
    k_delta = torch.randn(2, 3, 7, 4, generator=generator)
    attention_delta = torch.randn(2, 3, 5, 7, generator=generator)
    value_delta = torch.randn(2, 3, 7, 4, generator=generator)
    for delta in (q_delta, k_delta, attention_delta, value_delta):
        delta[delta.abs() < 0.8] = 0
    runtime = DeployRuntime(variant)

    qk = runtime.qk(
        "qk",
        q_delta,
        k_delta,
        torch.zeros_like(q_delta),
        torch.zeros_like(k_delta),
        timestep=0,
    )
    av = runtime.av(
        "av",
        attention_delta,
        value_delta,
        torch.zeros_like(attention_delta),
        torch.zeros_like(value_delta),
        timestep=0,
    )

    torch.testing.assert_close(
        qk, q_delta @ k_delta.transpose(-2, -1), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        av, attention_delta @ value_delta, rtol=1e-5, atol=1e-6
    )
    assert runtime.counters["qk_logical_products"] == 1
    assert runtime.counters["av_logical_products"] == 1
    assert runtime.counters["t1_zero_terms_skipped"] == 2
    expected_sparse_products = 2 if variant == "snn_sparse" else 0
    assert runtime.counters["sparse_bmm_calls"] == expected_sparse_products
    assert runtime.counters["sparse_conversions"] == expected_sparse_products


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_sparse_csr_attention_survives_t8_and_zero_nnz():
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(23)
    runtime = DeployRuntime("snn_sparse")
    q_previous = torch.zeros(2, 6, 7, 5, device=device)
    k_previous = torch.zeros(2, 6, 9, 5, device=device)

    for timestep in range(8):
        if timestep % 2 == 0:
            q_delta = torch.zeros_like(q_previous)
            k_delta = torch.zeros_like(k_previous)
        else:
            q_delta = torch.randn(
                q_previous.shape, generator=generator
            ).to(device)
            k_delta = torch.randn(
                k_previous.shape, generator=generator
            ).to(device)
            q_delta[q_delta.abs() < 0.8] = 0
            k_delta[k_delta.abs() < 0.8] = 0

        expected = (q_delta + q_previous) @ k_delta.transpose(-2, -1)
        expected = expected + q_delta @ k_previous.transpose(-2, -1)
        actual = runtime.qk(
            "blocks.0.attn.qk",
            q_delta,
            k_delta,
            q_previous,
            k_previous,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        q_previous = q_previous + q_delta
        k_previous = k_previous + k_delta

    torch.cuda.synchronize(device)
    assert runtime.counters["qk_calls"] == 8
    assert runtime.counters["sparse_conversions"] == 16
