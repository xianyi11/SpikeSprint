from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from bgemm_bench.deploy_runtime import DeployRuntime  # noqa: E402


def _attach_weight_metadata(
    linear: nn.Linear,
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: float,
    weight_bits: int,
) -> None:
    linear.register_buffer("_deploy_qweight", qweight, persistent=False)
    linear.register_buffer(
        "_deploy_weight_scale", weight_scale, persistent=False
    )
    linear.register_buffer(
        "_deploy_weight_bits",
        torch.tensor(weight_bits, dtype=torch.int16, device="cuda"),
        persistent=False,
    )
    linear.register_buffer(
        "_deploy_input_scale",
        torch.tensor(activation_scale, device="cuda"),
        persistent=False,
    )
    linear._deploy_weight_bits_value = weight_bits
    linear._deploy_input_scale_value = activation_scale


def _runtime(*, fused: bool, weight_bits: int) -> DeployRuntime:
    return DeployRuntime(
        "snn_bitpack",
        bitpack_backend=f"native_w{weight_bits}a2",
        native_aa_mode="imma",
        native_stbif_pack=True,
        native_aa_output_pack=fused,
        native_qkv_stbif=True,
        validate_native_inputs=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("weight_bits", [4, 5])
def test_aa_output_pack_runtime_matches_generic_projection_t1_t4(weight_bits):
    torch.manual_seed(4401)
    batch, heads, tokens, head_dim = 1, 12, 197, 64
    batch_heads = batch * heads
    channels = heads * head_dim
    output_features = 67
    threshold = 0.25
    attention_name = "snn.blocks.0.attn"
    producer = f"{attention_name}.after_attn_quan"
    consumer = f"{attention_name}.proj"

    generator = torch.Generator().manual_seed(4409)
    qweight = torch.randint(
        -(1 << (weight_bits - 1)),
        1 << (weight_bits - 1),
        (output_features, channels),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    weight_scale = torch.linspace(
        0.01, 0.03, output_features, device="cuda"
    )
    linear = nn.Linear(
        channels, output_features, bias=False, device="cuda"
    )
    _attach_weight_metadata(
        linear, qweight, weight_scale, threshold, weight_bits
    )

    code_generator = torch.Generator(device="cuda").manual_seed(4417)
    code_steps = []
    generated_state = torch.zeros(
        (3, batch_heads, tokens, head_dim),
        dtype=torch.int8,
        device="cuda",
    )
    for _ in range(4):
        requested = torch.randint(
            -1,
            2,
            generated_state.shape,
            generator=code_generator,
            dtype=torch.int8,
            device="cuda",
        )
        next_state = (generated_state + requested).clamp_(-2, 2)
        actual_frame = next_state - generated_state
        code_steps.append(tuple(actual_frame.unbind(0)))
        generated_state = next_state

    baseline = _runtime(fused=False, weight_bits=weight_bits)
    fused = _runtime(fused=True, weight_bits=weight_bits)
    cumulative = torch.zeros(
        (3, batch_heads, 208, head_dim),
        dtype=torch.int8,
        device="cuda",
    )

    for timestep, (q_codes, k_codes, v_codes) in enumerate(code_steps):
        for index, frame in enumerate((q_codes, k_codes, v_codes)):
            cumulative[index, :, :tokens].add_(frame)

        baseline_delta = baseline.native_aa_codes_step(
            attention_name,
            q_codes,
            k_codes,
            v_codes,
            batch=batch,
            heads=heads,
            output_dtype=torch.float32,
            q_threshold=threshold,
            k_threshold=threshold,
            v_threshold=threshold,
            attention_threshold=threshold,
            score_scale_num=1,
            score_scale_den=64,
            timestep=timestep,
            preupdated_qkv=cumulative,
        )
        baseline_token = baseline.native_stbif_step(
            producer,
            baseline_delta,
            threshold=threshold,
            qmin=-2,
            qmax=2,
        )
        fused_token = fused.native_aa_codes_step(
            attention_name,
            q_codes,
            k_codes,
            v_codes,
            batch=batch,
            heads=heads,
            output_dtype=torch.float32,
            q_threshold=threshold,
            k_threshold=threshold,
            v_threshold=threshold,
            attention_threshold=threshold,
            score_scale_num=1,
            score_scale_den=64,
            timestep=timestep,
            preupdated_qkv=cumulative,
            after_attn_name=producer,
            after_attn_threshold=threshold,
            after_attn_qmin=-2,
            after_attn_qmax=2,
        )

        baseline_frame = baseline._native_stbif_pending[consumer]["frame"]
        fused_frame = fused._native_stbif_pending[consumer]["frame"]
        assert torch.equal(
            fused_frame.positive, baseline_frame.positive
        )
        assert torch.equal(
            fused_frame.negative, baseline_frame.negative
        )
        baseline_output = baseline.linear(
            consumer,
            linear,
            baseline_token,
            None,
            timestep=timestep,
        )
        fused_output = fused.linear(
            consumer,
            linear,
            fused_token,
            None,
            timestep=timestep,
        )
        assert torch.equal(fused_output, baseline_output)

        baseline_aa = baseline._native_aa_states[attention_name]
        fused_aa = fused._native_aa_states[attention_name]
        for field in (
            "q_tracer",
            "k_tracer",
            "v_tracer",
            "attention_tracer",
            "av_accumulator",
        ):
            assert torch.equal(
                getattr(fused_aa, field), getattr(baseline_aa, field)
            )
        baseline_stbif = baseline._native_stbif_slots[producer]["state"]
        fused_stbif = fused._native_stbif_slots[producer]["state"]
        assert torch.equal(fused_stbif.voltage, baseline_stbif.voltage)
        assert torch.equal(fused_stbif.tracer, baseline_stbif.tracer)

    assert fused.counters["native_aa_output_pack_calls"] == 4
    assert (
        fused.counters["native_aa_output_pack_generic_launches_elided"]
        == 4
    )
    assert fused.counters["native_aa_output_pack_state_allocations"] == 1
    assert fused.counters["native_aa_output_pack_workspace_allocations"] == 1
    assert fused.counters["native_stbif_calls"] == 4
    assert fused.counters["native_stbif_cache_hits"] == 4
    assert fused.metadata["native_aa_output_pack_layers"][producer][
        "auxiliary_outputs_emitted"
    ] is False
    assert fused.metadata["native_aa_output_pack_layers"][producer][
        "state_transition"
    ] == "exactly_one_timestep_per_call"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s4_3_aa_output_pack_uses_fp16_floating_state(monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S4.3")
    batch, heads, tokens, head_dim = 1, 12, 197, 64
    attention_name = "snn.blocks.0.attn"
    producer = f"{attention_name}.after_attn_quan"
    runtime = _runtime(fused=True, weight_bits=4)
    codes = torch.zeros(
        (batch * heads, tokens, head_dim),
        dtype=torch.int8,
        device="cuda",
    )
    cumulative = torch.zeros(
        (3, batch * heads, 208, head_dim),
        dtype=torch.int8,
        device="cuda",
    )

    token = runtime.native_aa_codes_step(
        attention_name,
        codes,
        codes,
        codes,
        batch=batch,
        heads=heads,
        output_dtype=torch.float16,
        q_threshold=0.25,
        k_threshold=0.25,
        v_threshold=0.25,
        attention_threshold=0.25,
        score_scale_num=1,
        score_scale_den=64,
        timestep=0,
        preupdated_qkv=cumulative,
        after_attn_name=producer,
        after_attn_threshold=0.25,
        after_attn_qmin=-2,
        after_attn_qmax=2,
    )

    aa_state = runtime._native_aa_states[attention_name]
    output_state = runtime._native_stbif_slots[producer]["state"]
    assert token.dtype == torch.float16
    assert aa_state.scaled_av_delta.dtype == torch.float16
    assert output_state.voltage.dtype == torch.float16
    assert output_state.tracer.dtype == torch.float16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s5_aa_output_pack_elides_auxiliary_and_uses_int8_tracer(monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S5")
    monkeypatch.delenv("BGEMM_S5_AA_MODE", raising=False)
    monkeypatch.delenv("BGEMM_S5_AA_ELIDE_AUX", raising=False)
    batch, heads, tokens, head_dim = 1, 12, 197, 64
    attention_name = "snn.blocks.0.attn"
    producer = f"{attention_name}.after_attn_quan"
    runtime = _runtime(fused=True, weight_bits=4)
    codes = torch.zeros(
        (batch * heads, tokens, head_dim),
        dtype=torch.int8,
        device="cuda",
    )
    cumulative = torch.zeros(
        (3, batch * heads, 208, head_dim),
        dtype=torch.int8,
        device="cuda",
    )

    runtime.native_aa_codes_step(
        attention_name,
        codes,
        codes,
        codes,
        batch=batch,
        heads=heads,
        output_dtype=torch.float16,
        q_threshold=0.25,
        k_threshold=0.25,
        v_threshold=0.25,
        attention_threshold=0.25,
        score_scale_num=1,
        score_scale_den=64,
        timestep=0,
        preupdated_qkv=cumulative,
        after_attn_name=producer,
        after_attn_threshold=0.058344922959804535,
        after_attn_qmin=-2,
        after_attn_qmax=2,
    )

    aa_state = runtime._native_aa_states[attention_name]
    output_state = runtime._native_stbif_slots[producer]["state"]
    assert runtime.s5_aa_mode == 8
    assert aa_state.score.numel() == 1
    assert aa_state.attention_frame.numel() == 1
    assert aa_state.av_delta.numel() == 1
    assert aa_state.scaled_av_delta.numel() == 1
    assert output_state.voltage.dtype == torch.float16
    assert output_state.tracer.dtype == torch.int8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s5_reciprocal_int8_matches_s4_3_for_four_steps(monkeypatch):
    batch, heads, tokens, head_dim = 1, 12, 197, 64
    attention_name = "snn.blocks.0.attn"
    producer = f"{attention_name}.after_attn_quan"
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S4.3")
    baseline = _runtime(fused=True, weight_bits=4)
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S5")
    monkeypatch.delenv("BGEMM_S5_AA_MODE", raising=False)
    candidate = _runtime(fused=True, weight_bits=4)
    cumulative = torch.zeros(
        (3, batch * heads, 208, head_dim),
        dtype=torch.int8,
        device="cuda",
    )
    generator = torch.Generator(device="cuda").manual_seed(2026080617)
    for timestep in range(4):
        frames = tuple(
            torch.randint(
                -1,
                2,
                (batch * heads, tokens, head_dim),
                generator=generator,
                dtype=torch.int8,
                device="cuda",
            )
            for _ in range(3)
        )
        cumulative[:, :, :tokens].add_(torch.stack(frames))
        outputs = []
        for runtime in (baseline, candidate):
            outputs.append(
                runtime.native_aa_codes_step(
                    attention_name,
                    *frames,
                    batch=batch,
                    heads=heads,
                    output_dtype=torch.float16,
                    q_threshold=0.25,
                    k_threshold=0.25,
                    v_threshold=0.2823042571544647,
                    attention_threshold=0.004032985772937536,
                    score_scale_num=4_624_827,
                    score_scale_den=159_793_903,
                    timestep=timestep,
                    preupdated_qkv=cumulative,
                    after_attn_name=producer,
                    after_attn_threshold=0.058344922959804535,
                    after_attn_qmin=-2,
                    after_attn_qmax=2,
                )
            )
        baseline_frame = baseline._native_stbif_pending[
            f"{attention_name}.proj"
        ]["frame"]
        candidate_frame = candidate._native_stbif_pending[
            f"{attention_name}.proj"
        ]["frame"]
        assert torch.equal(candidate_frame.positive, baseline_frame.positive)
        assert torch.equal(candidate_frame.negative, baseline_frame.negative)
        baseline_aa = baseline._native_aa_states[attention_name]
        candidate_aa = candidate._native_aa_states[attention_name]
        assert torch.equal(
            candidate_aa.attention_tracer, baseline_aa.attention_tracer
        )
        assert torch.equal(
            candidate_aa.av_accumulator, baseline_aa.av_accumulator
        )
        baseline_after = baseline._native_stbif_slots[producer]["state"]
        candidate_after = candidate._native_stbif_slots[producer]["state"]
        assert torch.equal(candidate_after.voltage, baseline_after.voltage)
        assert torch.equal(
            candidate_after.tracer,
            baseline_after.tracer.to(torch.int8),
        )
        baseline._native_stbif_pending.pop(f"{attention_name}.proj")
        candidate._native_stbif_pending.pop(f"{attention_name}.proj")
