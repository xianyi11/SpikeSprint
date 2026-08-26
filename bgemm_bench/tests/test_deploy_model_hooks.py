from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_qann import QAttn  # noqa: E402
from eval_snn_timesteps import SNNLinearAttention  # noqa: E402
from deploy_runtime import DeployRuntime  # noqa: E402
from spike_quan_layer import AttentionMulti, AttentionMulti1  # noqa: E402


class PassthroughRuntime:
    def __init__(self):
        self.calls = []
        self.qk_delta = AttentionMulti()
        self.av_delta = AttentionMulti1()

    def linear(self, name, linear, x_delta, bias, timestep=None):
        self.calls.append(("linear", name))
        return F.linear(x_delta, linear.weight, bias)

    def spike(self, name, output_delta, threshold):
        self.calls.append(("spike", name))
        assert threshold.numel() == 1
        return output_delta

    def qk(
        self,
        name,
        q_delta,
        k_delta,
        q_previous,
        k_previous,
        timestep=None,
    ):
        self.calls.append(("qk", name))
        return self.qk_delta(
            q_delta, k_delta, q_previous, k_previous
        )

    def av(
        self,
        name,
        attention_delta,
        value_delta,
        attention_previous,
        value_previous,
        timestep=None,
    ):
        self.calls.append(("av", name))
        return self.av_delta(
            attention_delta,
            value_delta,
            attention_previous,
            value_previous,
        )


def test_attention_runtime_hooks_are_passthrough_with_stable_names():
    torch.manual_seed(0)
    qann_attention = QAttn(dim=8, heads=2).eval()
    for quantizer in (
        qann_attention.quan_q,
        qann_attention.quan_k,
        qann_attention.quan_v,
        qann_attention.attn_quan,
        qann_attention.after_attn_quan,
    ):
        quantizer.s.data.fill_(0.25)

    reference = SNNLinearAttention(
        copy.deepcopy(qann_attention),
        timesteps=4,
        realization_steps=2,
        name="blocks.0.attn",
    ).eval()
    runtime = PassthroughRuntime()
    hooked = SNNLinearAttention(
        copy.deepcopy(qann_attention),
        timesteps=4,
        realization_steps=2,
        runtime=runtime,
        name="blocks.0.attn",
    ).eval()

    inputs = [torch.randn(2, 3, 8) for _ in range(2)]
    with torch.inference_mode():
        for timestep, x_delta in enumerate(inputs):
            torch.testing.assert_close(
                hooked(x_delta, timestep),
                reference(x_delta, timestep),
                atol=0.0,
                rtol=0.0,
            )

    calls_per_timestep = [
        ("linear", "blocks.0.attn.qkv"),
        ("spike", "blocks.0.attn.quan_q"),
        ("spike", "blocks.0.attn.quan_k"),
        ("spike", "blocks.0.attn.quan_v"),
        ("qk", "blocks.0.attn.qk"),
        ("spike", "blocks.0.attn.attn_quan"),
        ("av", "blocks.0.attn.av"),
        ("spike", "blocks.0.attn.after_attn_quan"),
        ("linear", "blocks.0.attn.proj"),
    ]
    assert runtime.calls == calls_per_timestep * len(inputs)
    assert {kind for kind, _ in runtime.calls} == {
        "linear",
        "spike",
        "qk",
        "av",
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("mode", ["cumulative", "incremental"])
def test_native_aa_attention_matches_dense_across_timesteps(mode):
    torch.manual_seed(4)
    qann_attention = QAttn(dim=8, heads=2).eval()
    for quantizer in (
        qann_attention.quan_q,
        qann_attention.quan_k,
        qann_attention.quan_v,
        qann_attention.attn_quan,
        qann_attention.after_attn_quan,
    ):
        quantizer.s.data.fill_(0.25)
        quantizer.s_max.data.fill_(1.0)

    reference = SNNLinearAttention(
        copy.deepcopy(qann_attention),
        timesteps=4,
        realization_steps=2,
        name="blocks.0.attn",
    ).cuda().eval()
    runtime = DeployRuntime("snn_dense", native_aa_mode=mode)
    native = SNNLinearAttention(
        copy.deepcopy(qann_attention),
        timesteps=4,
        realization_steps=2,
        runtime=runtime,
        name="blocks.0.attn",
    ).cuda().eval()
    inputs = [torch.randn(2, 3, 8, device="cuda") for _ in range(4)]

    reference.reset()
    native.reset()
    with torch.inference_mode():
        for timestep, x_delta in enumerate(inputs):
            torch.testing.assert_close(
                native(x_delta, timestep),
                reference(x_delta, timestep),
                rtol=0.0,
                atol=0.0,
            )

    expected_products = 4 if mode == "cumulative" else 7
    assert runtime.counters["native_aa_calls"] == 4
    assert runtime.counters[f"native_aa_{mode}_calls"] == 4
    assert runtime.counters["native_aa_qk_products"] == expected_products
    assert runtime.counters["native_aa_av_products"] == expected_products
    assert runtime.counters["native_aa_zero_terms_skipped"] == 2
    assert runtime.counters["native_aa_validation_calls"] == 0
    assert runtime.metadata["native_aa_layers"]["blocks.0.attn"] == {
        "q_threshold": 0.25,
        "k_threshold": 0.25,
        "v_threshold": 0.25,
        "attention_threshold": 0.25,
        "score_scale_numerator": 1,
        "score_scale_denominator": 24,
        "tokens": 3,
        "head_dim": 4,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("mode", ["cumulative", "imma"])
def test_native_qkv_stbif_feeds_native_aa_without_python_neurons(mode):
    if mode == "imma" and torch.cuda.get_device_capability() < (7, 2):
        pytest.skip("signed-int8 WMMA is unavailable")
    torch.manual_seed(41)
    qann_attention = QAttn(dim=32, heads=2).eval()
    for quantizer in (
        qann_attention.quan_q,
        qann_attention.quan_k,
        qann_attention.quan_v,
        qann_attention.attn_quan,
        qann_attention.after_attn_quan,
    ):
        quantizer.s.data.fill_(0.25)
        quantizer.s_max.data.fill_(1.0)

    reference = SNNLinearAttention(
        copy.deepcopy(qann_attention),
        timesteps=4,
        realization_steps=2,
        name="blocks.0.attn",
    ).cuda().eval()
    runtime = DeployRuntime(
        "snn_dense", native_aa_mode=mode, native_qkv_stbif=True
    )
    native = SNNLinearAttention(
        copy.deepcopy(qann_attention),
        timesteps=4,
        realization_steps=2,
        runtime=runtime,
        name="blocks.0.attn",
    ).cuda().eval()
    inputs = [
        torch.randn(2, 6, 32, device="cuda")[:, ::2, :]
        for _ in range(4)
    ]
    assert all(not value.is_contiguous() for value in inputs)

    reference.reset()
    native.reset()
    with torch.inference_mode():
        for timestep, x_delta in enumerate(inputs):
            torch.testing.assert_close(
                native(x_delta, timestep),
                reference(x_delta, timestep),
                rtol=0.0,
                atol=0.0,
            )

    assert runtime.counters["native_qkv_stbif_calls"] == 4
    assert runtime.counters["native_qkv_stbif_producer_launches"] == 4
    assert runtime.counters["native_qkv_stbif_python_neuron_bypasses"] == 12
    assert runtime.counters["native_aa_code_input_calls"] == 4
    assert runtime.counters["native_aa_frame_cast_elements"] == 0
    if mode == "imma":
        assert runtime.counters["native_aa_fused_scale_restore_calls"] == 4
        assert runtime.counters["native_aa_preupdated_qkv_calls"] == 4
        assert (
            runtime.counters["native_aa_qkv_state_update_launches_elided"]
            == 4
        )
        assert runtime.metadata["native_aa_scale_restore"] == (
            "imma_av_epilogue_preallocated_fp32"
        )
        assert runtime.metadata["native_aa_qkv_state_update"] == (
            "same_step_native_qkv_post_state_direct"
        )
    else:
        assert runtime.counters["native_aa_preupdated_qkv_calls"] == 0
        assert runtime.counters["native_aa_qkv_state_update_launches_elided"] == 0

    runtime.seal_native_caches()
    native.reset()
    with pytest.raises(RuntimeError, match="cache miss after warmup"):
        native(torch.randn(1, 3, 32, device="cuda"), 0)


def test_native_aa_rejects_unsupported_attention_neuron_bounds():
    attention = QAttn(dim=32, heads=2).eval()
    attention.attn_quan.lo = -2
    runtime = DeployRuntime("snn_dense", native_aa_mode="cumulative")
    with pytest.raises(ValueError, match=r"requires attention tracer bounds \[0,2\]"):
        SNNLinearAttention(
            attention,
            timesteps=4,
            realization_steps=2,
            runtime=runtime,
            name="blocks.0.attn",
        )
