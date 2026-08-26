from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="module")
def native_aa():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    try:
        module = importlib.import_module(
            "bgemm_bench.torch_extension.native_aa"
        )
        if not module.native_aa_available(build=True):
            pytest.skip("native AA extension is unavailable")
    except Exception as exc:  # pragma: no cover - toolchain dependent
        pytest.skip(f"native AA extension cannot be loaded: {exc}")
    return module


def _bounded_frame_sequence(
    timesteps: int,
    shape: tuple[int, int, int],
    seed: int,
) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    tracer = torch.zeros(shape, dtype=torch.int8)
    frames = []
    for _ in range(timesteps):
        proposal = torch.randint(
            -1, 2, shape, generator=generator, dtype=torch.int8
        )
        proposal[(tracer == 2) & (proposal > 0)] = 0
        proposal[(tracer == -2) & (proposal < 0)] = 0
        tracer = tracer + proposal
        frames.append(proposal)
    return frames


def _assert_state_equal(native_state, oracle_state) -> None:
    for name in (
        "q_tracer",
        "k_tracer",
        "v_tracer",
        "score_accumulator",
        "attention_tracer",
        "av_accumulator",
    ):
        torch.testing.assert_close(
            getattr(native_state, name).cpu(),
            getattr(oracle_state, name).cpu(),
            rtol=0.0,
            atol=0.0,
        )
    assert native_state.timestep == oracle_state.timestep


def test_integer_oracle_exercises_positive_and_negative_a2_spikes():
    module = importlib.import_module("bgemm_bench.torch_extension.native_aa")
    shape = (1, 1, 4)
    state = module.empty_integer_aa_state(*shape)
    ones = torch.ones(shape, dtype=torch.int8)
    zeros = torch.zeros(shape, dtype=torch.int8)

    first = module.integer_oracle_step(
        ones,
        ones,
        ones,
        state,
        score_scale_num=1,
        score_scale_den=4,
    )
    assert first.attention_frame.item() == 1
    assert first.state.attention_tracer.item() == 1

    second = module.integer_oracle_step(
        -ones,
        zeros,
        -ones,
        first.state,
        score_scale_num=1,
        score_scale_den=4,
    )
    assert second.attention_frame.item() == -1
    assert second.state.attention_tracer.item() == 0


def test_checkpoint_thresholds_rationalize_to_integer_contract():
    module = importlib.import_module("bgemm_bench.torch_extension.native_aa")
    numerator, denominator = module.rationalize_checkpoint_score_scale(
        0.41056740283966064,
        0.44805747270584106,
        0.004032985772937536,
    )
    expected = (
        0.41056740283966064
        * 0.44805747270584106
        / (math.sqrt(64) * 197 * 0.004032985772937536)
    )
    assert numerator == 4_624_827
    assert denominator == 159_793_903
    assert math.isclose(numerator / denominator, expected, rel_tol=0.0, abs_tol=1e-15)


@pytest.mark.parametrize("mode", ["incremental", "cumulative"])
def test_native_aa_matches_integer_oracle_each_timestep(native_aa, mode):
    shape = (2, 11, 8)
    timesteps = 8
    q_frames = _bounded_frame_sequence(timesteps, shape, seed=101)
    k_frames = _bounded_frame_sequence(timesteps, shape, seed=102)
    v_frames = _bounded_frame_sequence(timesteps, shape, seed=103)
    native_state = native_aa.empty_native_aa_state(*shape, device="cuda")
    oracle_state = native_aa.empty_integer_aa_state(*shape)

    observed_signs: set[int] = set()
    for timestep, cpu_frames in enumerate(zip(q_frames, k_frames, v_frames)):
        oracle_result = native_aa.integer_oracle_step(
            *cpu_frames,
            oracle_state,
            score_scale_num=1,
            score_scale_den=8,
        )
        native_result = native_aa.native_aa_step_(
            *(frame.cuda() for frame in cpu_frames),
            native_state,
            score_scale_num=1,
            score_scale_den=8,
            mode=mode,
            validate_frames=True,
        )
        oracle_state = oracle_result.state
        _assert_state_equal(native_state, oracle_state)
        torch.testing.assert_close(
            native_result.attention_frame.cpu(),
            oracle_result.attention_frame,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            native_result.av_delta.cpu(),
            oracle_result.av_delta,
            rtol=0.0,
            atol=0.0,
        )
        observed_signs.update(oracle_result.attention_frame.unique().tolist())
        if timestep == 0:
            assert native_result.stats.t1_zero_terms_skipped == 2
            assert native_result.stats.score_logical_products == 1
            assert native_result.stats.av_logical_products == 1
        elif mode == "incremental":
            assert native_result.stats.score_logical_products == 2
            assert native_result.stats.av_logical_products == 2
        else:
            assert native_result.stats.score_logical_products == 1
            assert native_result.stats.av_logical_products == 1
    assert {-1, 0, 1}.issubset(observed_signs)


def test_incremental_and_cumulative_modes_are_state_exact(native_aa):
    shape = (1, 17, 12)
    timesteps = 6
    sequences = [
        _bounded_frame_sequence(timesteps, shape, seed)
        for seed in (201, 202, 203)
    ]
    incremental = native_aa.empty_native_aa_state(*shape, device="cuda")
    cumulative = native_aa.empty_native_aa_state(*shape, device="cuda")
    for cpu_frames in zip(*sequences):
        frames = tuple(frame.cuda() for frame in cpu_frames)
        incremental_result = native_aa.native_aa_step_(
            *frames,
            incremental,
            score_scale_num=3,
            score_scale_den=29,
            mode="incremental",
        )
        cumulative_result = native_aa.native_aa_step_(
            *frames,
            cumulative,
            score_scale_num=3,
            score_scale_den=29,
            mode="cumulative",
        )
        _assert_state_equal(incremental, cumulative)
        torch.testing.assert_close(
            incremental_result.attention_frame,
            cumulative_result.attention_frame,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            incremental_result.av_delta,
            cumulative_result.av_delta,
            rtol=0.0,
            atol=0.0,
        )


def test_real_vit_b_shape_t1_is_exact(native_aa):
    shape = (12, 197, 64)
    generator = torch.Generator().manual_seed(301)
    cpu_frames = tuple(
        torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8)
        for _ in range(3)
    )
    oracle = native_aa.integer_oracle_step(
        *cpu_frames,
        native_aa.empty_integer_aa_state(*shape),
        score_scale_num=1,
        score_scale_den=197,
    )
    state = native_aa.empty_native_aa_state(*shape, device="cuda")
    result = native_aa.native_aa_step_(
        *(frame.cuda() for frame in cpu_frames),
        state,
        score_scale_num=1,
        score_scale_den=197,
        mode="cumulative",
    )
    _assert_state_equal(state, oracle.state)
    torch.testing.assert_close(
        result.attention_frame.cpu(), oracle.attention_frame, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        result.av_delta.cpu(), oracle.av_delta, rtol=0.0, atol=0.0
    )


def test_native_aa_uses_current_cuda_stream(native_aa):
    shape = (1, 9, 8)
    frames = tuple(
        torch.randint(-1, 2, shape, dtype=torch.int8, device="cuda")
        for _ in range(3)
    )
    oracle = native_aa.integer_oracle_step(
        *(frame.cpu() for frame in frames),
        native_aa.empty_integer_aa_state(*shape),
        score_scale_num=1,
        score_scale_den=7,
    )
    state = native_aa.empty_native_aa_state(*shape, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        result = native_aa.native_aa_step_(
            *frames,
            state,
            score_scale_num=1,
            score_scale_den=7,
            mode="incremental",
        )
    torch.cuda.current_stream().wait_stream(stream)
    _assert_state_equal(state, oracle.state)
    torch.testing.assert_close(
        result.av_delta.cpu(), oracle.av_delta, rtol=0.0, atol=0.0
    )


def test_native_aa_rejects_non_ternary_frame(native_aa):
    shape = (1, 3, 4)
    frames = [torch.zeros(shape, dtype=torch.int8, device="cuda") for _ in range(3)]
    frames[0][0, 0, 0] = 2
    state = native_aa.empty_native_aa_state(*shape, device="cuda")
    with pytest.raises(ValueError, match="outside"):
        native_aa.native_aa_step_(
            *frames,
            state,
            score_scale_num=1,
            score_scale_den=1,
            validate_frames=True,
        )
