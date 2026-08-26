from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def test_qkv_stbif_config_validates_independent_routes():
    module = importlib.import_module(
        "bgemm_bench.torch_extension.native_qkv_stbif"
    )
    config = module.make_qkv_stbif_config(
        (0.25, 0.5, 1.0), maxima=(2, 1, 3), minima=(-2, -1, -3)
    )
    assert config.thresholds == (0.25, 0.5, 1.0)
    assert config.maxima == (2, 1, 3)
    with pytest.raises(ValueError):
        module.make_qkv_stbif_config((0.25, 0.5))
    with pytest.raises(ValueError):
        module.make_qkv_stbif_config((0.25, 0.0, 1.0))
    with pytest.raises(ValueError):
        module.make_qkv_stbif_config(
            (0.25, 0.5, 1.0), maxima=(1, 1, 1), minima=(0, 2, 0)
        )


@pytest.fixture(scope="module")
def native_qkv_stbif():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = importlib.import_module(
        "bgemm_bench.torch_extension.native_qkv_stbif"
    )
    try:
        module.load_native_qkv_stbif_extension()
    except Exception as exc:  # pragma: no cover - toolchain dependent
        pytest.skip(f"native QKV ST-BIF extension cannot be loaded: {exc}")
    return module


def _route_view(
    qkv: torch.Tensor, batch: int, heads: int, tokens: int, head_dim: int
) -> torch.Tensor:
    return (
        qkv.reshape(batch, tokens, 3, heads, head_dim)
        .permute(2, 0, 3, 1, 4)
        .reshape(3, batch * heads, tokens, head_dim)
    )


def test_s10_3_state_allocation_uses_explicit_flag(
    native_qkv_stbif, monkeypatch
):
    monkeypatch.setenv("BGEMM_S10_3_AA_INT4", "0")
    config = native_qkv_stbif.make_qkv_stbif_config(
        (1.0, 1.0, 1.0), maxima=(2, 2, 2), minima=(-2, -2, -2)
    )
    state = native_qkv_stbif.empty_qkv_stbif_state(
        1, 12, 197, 64, config, device="cuda", allocate_s4=True
    )
    assert state.cumulative_qk_s4 is not None
    assert state.cumulative_qk_s4.shape == (2, 12, 208, 32)
    assert state.cumulative_v_s4_t is not None
    assert state.cumulative_v_s4_t.shape == (12, 64, 128)


def test_fused_qkv_matches_python_state_machine_and_reset(native_qkv_stbif):
    batch, heads, tokens, head_dim = 2, 3, 17, 16
    config = native_qkv_stbif.make_qkv_stbif_config(
        (0.31, 0.47, 0.83),
        maxima=(2, 1, 3),
        minima=(-2, -1, -3),
        prefire=(0.0, 0.1, -0.1),
    )
    state = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    voltage = (
        torch.tensor((0.5, 0.6, 0.4), device="cuda")
        .reshape(3, 1, 1, 1)
        .expand_as(state.voltage)
        .clone()
    )
    tracer = torch.zeros_like(state.tracer)
    thresholds = torch.tensor(config.thresholds, device="cuda").reshape(3, 1, 1, 1)
    maxima = torch.tensor(config.maxima, device="cuda").reshape(3, 1, 1, 1)
    minima = torch.tensor(config.minima, device="cuda").reshape(3, 1, 1, 1)
    generator = torch.Generator().manual_seed(923)
    negative_spikes = 0

    for _timestep in range(8):
        qkv = (
            torch.randn(
                batch,
                tokens,
                3 * heads * head_dim,
                generator=generator,
            ).cuda()
            * 0.6
        )
        membrane = voltage + _route_view(
            qkv, batch, heads, tokens, head_dim
        ) / thresholds
        positive = (membrane >= 1.0) & (tracer < maxima)
        negative = (membrane < 0.0) & (tracer > minima)
        expected = torch.where(
            positive,
            torch.ones_like(tracer),
            torch.where(
                negative, -torch.ones_like(tracer), torch.zeros_like(tracer)
            ),
        ).to(torch.int8)
        voltage = membrane - expected
        tracer = tracer + expected
        result = native_qkv_stbif.qkv_stbif_step_(qkv, state)
        assert result.code_bundle.is_contiguous()
        assert all(
            route.is_contiguous()
            for route in (result.q_codes, result.k_codes, result.v_codes)
        )
        torch.testing.assert_close(
            result.code_bundle, expected, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(state.tracer, tracer, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            result.cumulative_bundle[:, :, :tokens],
            tracer,
            rtol=0.0,
            atol=0.0,
        )
        assert not bool(result.cumulative_bundle[:, :, tokens:].count_nonzero())
        torch.testing.assert_close(state.voltage, voltage, rtol=0.0, atol=0.0)
        negative_spikes += int((expected < 0).sum())

    assert state.timestep == 8
    assert negative_spikes > 0
    native_qkv_stbif.reset_qkv_stbif_state_(state)
    assert state.timestep == 0
    assert not bool(state.tracer.count_nonzero())
    expected_initial = torch.tensor((0.5, 0.6, 0.4), device="cuda")
    observed_initial = state.voltage[:, 0, 0, 0]
    torch.testing.assert_close(
        observed_initial, expected_initial, rtol=0.0, atol=0.0
    )


def test_real_vit_shape_5d_and_flat_inputs_are_equivalent(native_qkv_stbif):
    batch, heads, tokens, head_dim = 1, 12, 197, 64
    config = native_qkv_stbif.make_qkv_stbif_config((0.4, 0.5, 0.6))
    flat_state = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    view_state = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    qkv = torch.randn(
        batch, tokens, 3 * heads * head_dim, device="cuda"
    )
    flat = native_qkv_stbif.qkv_stbif_step_(qkv, flat_state)
    view = native_qkv_stbif.qkv_stbif_step_(
        qkv.reshape(batch, tokens, 3, heads, head_dim), view_state
    )
    torch.testing.assert_close(
        flat.code_bundle, view.code_bundle, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        flat.cumulative_bundle, view.cumulative_bundle, rtol=0.0, atol=0.0
    )
    assert flat.q_codes.shape == (batch * heads, tokens, head_dim)
    assert flat.cumulative_bundle.shape == (3, batch * heads, 208, head_dim)


def test_s0_s1_real_vit_state_is_bitwise_exact(
    native_qkv_stbif, monkeypatch
):
    batch, heads, tokens, head_dim = 1, 12, 197, 64
    config = native_qkv_stbif.make_qkv_stbif_config(
        (0.31, 0.47, 0.83),
        maxima=(2, 1, 3),
        minima=(-2, -1, -3),
        prefire=(0.125, -0.2, 0.3),
    )
    s0 = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    s1 = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    generator = torch.Generator().manual_seed(31_064)

    for _ in range(4):
        qkv = torch.randn(
            batch,
            tokens,
            3 * heads * head_dim,
            generator=generator,
        ).cuda()
        monkeypatch.setenv("BGEMM_SNN_STATE_VARIANT", "S0")
        s0_result = native_qkv_stbif.qkv_stbif_step_(qkv, s0)
        monkeypatch.setenv("BGEMM_SNN_STATE_VARIANT", "S1")
        s1_result = native_qkv_stbif.qkv_stbif_step_(qkv, s1)

        assert torch.equal(s0_result.code_bundle, s1_result.code_bundle)
        assert torch.equal(
            s0_result.cumulative_bundle, s1_result.cumulative_bundle
        )
        assert torch.equal(s0.voltage, s1.voltage)
        assert torch.equal(s0.tracer, s1.tracer)


def test_t0_step_overwrites_poisoned_qkv_state(native_qkv_stbif):
    batch, heads, tokens, head_dim = 1, 2, 17, 16
    config = native_qkv_stbif.make_qkv_stbif_config(
        (0.31, 0.47, 0.83),
        maxima=(2, 1, 3),
        minima=(-2, -1, -3),
        prefire=(0.0, 0.1, -0.1),
    )
    dirty = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    fresh = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    dirty.voltage.fill_(37.25)
    dirty.tracer.fill_(-17)
    dirty.code_bundle.fill_(91)
    dirty.cumulative_bundle.fill_(-101)
    dirty.timestep = 0
    qkv = torch.randn(
        batch,
        tokens,
        3 * heads * head_dim,
        generator=torch.Generator().manual_seed(711),
    ).cuda()

    dirty_result = native_qkv_stbif.qkv_stbif_step_(qkv, dirty)
    fresh_result = native_qkv_stbif.qkv_stbif_step_(qkv, fresh)

    torch.testing.assert_close(
        dirty_result.code_bundle, fresh_result.code_bundle, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(dirty.voltage, fresh.voltage, rtol=0.0, atol=0.0)
    torch.testing.assert_close(dirty.tracer, fresh.tracer, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        dirty_result.cumulative_bundle,
        fresh_result.cumulative_bundle,
        rtol=0.0,
        atol=0.0,
    )
    assert not bool(dirty_result.cumulative_bundle[:, :, tokens:].count_nonzero())
    assert dirty.timestep == fresh.timestep == 1


def test_s4_fp16_qkv_state_is_reset_deterministic(
    native_qkv_stbif, monkeypatch
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S4")
    config = native_qkv_stbif.make_qkv_stbif_config(
        (0.31, 0.47, 0.83),
        maxima=(2, 1, 3),
        minima=(-2, -1, -3),
        prefire=(0.125, -0.2, 0.3),
    )
    first = native_qkv_stbif.empty_qkv_stbif_state(
        1, 12, 197, 64, config, device="cuda"
    )
    second = native_qkv_stbif.empty_qkv_stbif_state(
        1, 12, 197, 64, config, device="cuda"
    )
    qkv = torch.randn(
        1,
        197,
        3 * 12 * 64,
        generator=torch.Generator().manual_seed(719),
        dtype=torch.float16,
    ).cuda()
    first.voltage.fill_(37.25)
    first.tracer.fill_(-17)
    first.cumulative_bundle.fill_(-101)
    first.timestep = 0

    first_result = native_qkv_stbif.qkv_stbif_step_(
        qkv, first, emit_aux=False
    )
    second_result = native_qkv_stbif.qkv_stbif_step_(
        qkv, second, emit_aux=False
    )

    assert first.voltage.dtype == torch.float16
    assert torch.equal(first.voltage, second.voltage)
    assert torch.equal(
        first_result.cumulative_bundle, second_result.cumulative_bundle
    )


@pytest.mark.parametrize("timesteps", (1, 2, 3, 4))
def test_padded_cumulative_bundle_matches_sequential_post_step_tracer(
    native_qkv_stbif, timesteps
):
    batch, heads, tokens, head_dim = 2, 3, 17, 16
    config = native_qkv_stbif.make_qkv_stbif_config(
        (0.31, 0.47, 0.83),
        maxima=(2, 1, 3),
        minima=(-2, -1, -3),
        prefire=(0.125, -0.2, 0.3),
    )
    state = native_qkv_stbif.empty_qkv_stbif_state(
        batch, heads, tokens, head_dim, config, device="cuda"
    )
    pointers = (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        state.code_bundle.data_ptr(),
        state.cumulative_bundle.data_ptr(),
    )
    state.voltage.fill_(37.25)
    state.tracer.fill_(-17)
    state.code_bundle.fill_(91)
    state.cumulative_bundle.fill_(-101)
    state.timestep = 0

    voltage = (
        torch.tensor(
            tuple(0.5 + value for value in config.prefire), device="cuda"
        )
        .reshape(3, 1, 1, 1)
        .expand_as(state.voltage)
        .clone()
    )
    tracer = torch.zeros_like(state.tracer)
    thresholds = torch.tensor(config.thresholds, device="cuda").reshape(
        3, 1, 1, 1
    )
    maxima = torch.tensor(config.maxima, device="cuda").reshape(3, 1, 1, 1)
    minima = torch.tensor(config.minima, device="cuda").reshape(3, 1, 1, 1)
    generator = torch.Generator().manual_seed(19_700 + timesteps)

    for _ in range(timesteps):
        qkv = (
            torch.randn(
                batch,
                tokens,
                3 * heads * head_dim,
                generator=generator,
            ).cuda()
            * 0.8
        )
        membrane = voltage + _route_view(
            qkv, batch, heads, tokens, head_dim
        ) / thresholds
        positive = (membrane >= 1.0) & (tracer < maxima)
        negative = (membrane < 0.0) & (tracer > minima)
        expected_codes = torch.where(
            positive,
            torch.ones_like(tracer),
            torch.where(
                negative, -torch.ones_like(tracer), torch.zeros_like(tracer)
            ),
        ).to(torch.int8)
        voltage = membrane - expected_codes
        tracer = tracer + expected_codes

        result = native_qkv_stbif.qkv_stbif_step_(qkv, state)
        assert result.cumulative_bundle.data_ptr() == pointers[3]
        assert result.cumulative_bundle.shape == (
            3,
            batch * heads,
            32,
            head_dim,
        )
        torch.testing.assert_close(
            result.code_bundle, expected_codes, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(state.voltage, voltage, rtol=0.0, atol=0.0)
        torch.testing.assert_close(state.tracer, tracer, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            result.cumulative_bundle[:, :, :tokens],
            tracer,
            rtol=0.0,
            atol=0.0,
        )
        assert not bool(result.cumulative_bundle[:, :, tokens:].count_nonzero())

    assert pointers == (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        state.code_bundle.data_ptr(),
        state.cumulative_bundle.data_ptr(),
    )
    assert state.timestep == timesteps
