from __future__ import annotations

import importlib
import shutil
import subprocess
from pathlib import Path

import pytest
import torch


def test_padded_tokens_rounds_to_wmma_tile():
    module = importlib.import_module("bgemm_bench.torch_extension.imma_aa")
    assert module.padded_tokens(1) == 16
    assert module.padded_tokens(197) == 208
    assert module.padded_tokens(208) == 208
    with pytest.raises(ValueError):
        module.padded_tokens(0)


@pytest.fixture(scope="module")
def imma_aa():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    module = importlib.import_module("bgemm_bench.torch_extension.imma_aa")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("the IMMA AA extension requires Ampere or newer")
    try:
        module.load_imma_aa_extension()
    except Exception as exc:  # pragma: no cover - toolchain dependent
        pytest.skip(f"IMMA AA extension cannot be loaded: {exc}")
    return module


def test_imma_sass_contains_integer_tensor_core_instructions(imma_aa):
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        for candidate in (
            "/usr/local/cuda/bin/cuobjdump",
            "/usr/local/cuda-12.4/bin/cuobjdump",
        ):
            if Path(candidate).is_file():
                cuobjdump = candidate
                break
    if cuobjdump is None:
        pytest.skip("cuobjdump is unavailable")
    output = subprocess.run(
        [cuobjdump, "--dump-sass", str(imma_aa.extension_binary_path())],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "IMMA." in output
    marker = "aa_row_fused_vitb_kernel"
    assert marker in output
    fused_section = output.split(marker, 1)[1].split("Function :", 1)[0]
    assert fused_section.count("IMMA.16816.S8.S8") >= 2
    assert "IMMA.16864.S4.S4" in output


def test_imma_t1_and_steady_are_integer_exact(imma_aa):
    oracle_module = importlib.import_module("bgemm_bench.torch_extension.native_aa")
    shape = (2, 17, 16)
    generator = torch.Generator().manual_seed(191)
    state = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    oracle_state = oracle_module.empty_integer_aa_state(*shape)
    observed_signs: set[int] = set()
    for _timestep in range(2):
        frames = tuple(
            torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8)
            for _ in range(3)
        )
        oracle = oracle_module.integer_oracle_step(
            *frames,
            oracle_state,
            score_scale_num=1,
            score_scale_den=17,
        )
        result = imma_aa.imma_aa_step_(
            *(frame.cuda() for frame in frames),
            state,
            score_scale_num=1,
            score_scale_den=17,
            validate_frames=True,
            output_scale=0.125,
        )
        torch.testing.assert_close(
            result.attention_frame.cpu(), oracle.attention_frame, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            result.av_delta.cpu(), oracle.av_delta, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            result.scaled_av_delta.cpu(),
            oracle.av_delta.float() * 0.125,
            rtol=0.0,
            atol=0.0,
        )
        tokens = shape[1]
        torch.testing.assert_close(
            state.q_tracer[:, :tokens].cpu(), oracle.state.q_tracer, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            state.k_tracer[:, :tokens].cpu(), oracle.state.k_tracer, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            state.v_tracer[:, :tokens].cpu(), oracle.state.v_tracer, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            state.score[:, :tokens, :tokens].cpu(),
            oracle.state.score_accumulator,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.attention_tracer[:, :tokens, :tokens].cpu(),
            oracle.state.attention_tracer,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.av_accumulator[:, :tokens].cpu(),
            oracle.state.av_accumulator,
            rtol=0.0,
            atol=0.0,
        )
        assert not bool(state.q_tracer[:, tokens:].count_nonzero())
        assert not bool(state.attention_tracer[:, tokens:].count_nonzero())
        observed_signs.update(oracle.attention_frame.unique().tolist())
        oracle_state = oracle.state
    assert state.timestep == oracle_state.timestep == 2
    assert observed_signs.issubset({-1, 0, 1})


def test_imma_grouped_av_vit_shape_is_integer_exact(imma_aa):
    oracle_module = importlib.import_module("bgemm_bench.torch_extension.native_aa")
    shape = (2, 197, 64)
    generator = torch.Generator().manual_seed(8117)
    state = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    oracle_state = oracle_module.empty_integer_aa_state(*shape)
    for _timestep in range(2):
        frames = tuple(
            torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8)
            for _ in range(3)
        )
        oracle = oracle_module.integer_oracle_step(
            *frames,
            oracle_state,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
        )
        result = imma_aa.imma_aa_step_(
            *(frame.cuda() for frame in frames),
            state,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            validate_frames=True,
            output_scale=0.125,
        )
        torch.testing.assert_close(
            result.attention_frame.cpu(),
            oracle.attention_frame,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            result.av_delta.cpu(), oracle.av_delta, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            result.scaled_av_delta.cpu(),
            oracle.av_delta.float() * 0.125,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.q_tracer[:, : shape[1]].cpu(),
            oracle.state.q_tracer,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.k_tracer[:, : shape[1]].cpu(),
            oracle.state.k_tracer,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.v_tracer[:, : shape[1]].cpu(),
            oracle.state.v_tracer,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.score[:, : shape[1], : shape[1]].cpu(),
            oracle.state.score_accumulator,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.attention_tracer[:, : shape[1], : shape[1]].cpu(),
            oracle.state.attention_tracer,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            state.av_accumulator[:, : shape[1]].cpu(),
            oracle.state.av_accumulator,
            rtol=0.0,
            atol=0.0,
        )
        assert not bool(state.q_tracer[:, shape[1] :].count_nonzero())
        assert not bool(
            state.attention_tracer[:, shape[1] :].count_nonzero()
        )
        oracle_state = oracle.state


@pytest.mark.parametrize("shape", [(2, 17, 16), (2, 197, 64)])
def test_imma_preupdated_qkv_matches_internal_accumulation(imma_aa, shape):
    tokens = shape[1]
    padded = imma_aa.padded_tokens(tokens)
    normal = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    preupdated = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    preupdated.q_tracer.fill_(91)
    preupdated.k_tracer.fill_(-101)
    preupdated.v_tracer.fill_(73)
    preupdated.score.fill_(123456)
    preupdated.attention_tracer.fill_(2)
    preupdated.av_accumulator.fill_(-999)
    cumulative = torch.zeros(
        (3, shape[0], padded, shape[2]),
        dtype=torch.int8,
        device="cuda",
    )
    generator = torch.Generator().manual_seed(20260723 + tokens)
    scale = (
        (4_624_827, 159_793_903)
        if shape == (2, 197, 64)
        else (1, 17)
    )

    for _timestep in range(2):
        frames = tuple(
            torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
            for _ in range(3)
        )
        cumulative[:, :, :tokens].add_(torch.stack(frames))
        normal_result = imma_aa.imma_aa_step_(
            *frames,
            normal,
            score_scale_num=scale[0],
            score_scale_den=scale[1],
            output_scale=0.125,
        )
        preupdated_result = imma_aa.imma_aa_step_(
            *frames,
            preupdated,
            score_scale_num=scale[0],
            score_scale_den=scale[1],
            output_scale=0.125,
            preupdated_qkv=cumulative,
        )

        for observed, expected in (
            (preupdated_result.attention_frame, normal_result.attention_frame),
            (preupdated_result.av_delta, normal_result.av_delta),
            (preupdated_result.scaled_av_delta, normal_result.scaled_av_delta),
            (preupdated.score, normal.score),
            (preupdated.attention_tracer, normal.attention_tracer),
            (preupdated.av_accumulator, normal.av_accumulator),
            (cumulative[0], normal.q_tracer),
            (cumulative[1], normal.k_tracer),
            (cumulative[2], normal.v_tracer),
        ):
            torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    assert normal.timestep == preupdated.timestep == 2


def test_imma_rejects_switching_qkv_state_source_mid_sequence(imma_aa):
    shape = (1, 17, 16)
    state = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    frames = tuple(
        torch.zeros(shape, dtype=torch.int8, device="cuda") for _ in range(3)
    )
    imma_aa.imma_aa_step_(
        *frames,
        state,
        score_scale_num=1,
        score_scale_den=17,
    )
    cumulative = torch.zeros(
        (3, shape[0], imma_aa.padded_tokens(shape[1]), shape[2]),
        dtype=torch.int8,
        device="cuda",
    )
    with pytest.raises(RuntimeError, match="cannot mix"):
        imma_aa.imma_aa_step_(
            *frames,
            state,
            score_scale_num=1,
            score_scale_den=17,
            preupdated_qkv=cumulative,
        )


def test_imma_fused_vit_t0_overwrites_poisoned_state(imma_aa):
    shape = (1, 197, 64)
    dirty = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    fresh = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    dirty.q_tracer.fill_(7)
    dirty.k_tracer.fill_(-5)
    dirty.v_tracer.fill_(3)
    dirty.score.fill_(123456)
    dirty.attention_tracer.fill_(2)
    dirty.av_accumulator.fill_(-999)
    dirty.timestep = 0
    generator = torch.Generator().manual_seed(7231)
    frames = tuple(
        torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
        for _ in range(3)
    )

    dirty_result = imma_aa.imma_aa_step_(
        *frames,
        dirty,
        score_scale_num=4_624_827,
        score_scale_den=159_793_903,
        output_scale=0.125,
    )
    fresh_result = imma_aa.imma_aa_step_(
        *frames,
        fresh,
        score_scale_num=4_624_827,
        score_scale_den=159_793_903,
        output_scale=0.125,
    )

    for observed, expected in (
        (dirty.q_tracer, fresh.q_tracer),
        (dirty.k_tracer, fresh.k_tracer),
        (dirty.v_tracer, fresh.v_tracer),
        (dirty.score, fresh.score),
        (dirty.attention_tracer, fresh.attention_tracer),
        (dirty.av_accumulator, fresh.av_accumulator),
        (dirty_result.attention_frame, fresh_result.attention_frame),
        (dirty_result.av_delta, fresh_result.av_delta),
        (dirty_result.scaled_av_delta, fresh_result.scaled_av_delta),
    ):
        torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    assert dirty.timestep == fresh.timestep == 1


def test_imma_step_reuses_preallocated_output_workspace(imma_aa):
    shape = (2, 17, 16)
    state = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    pointers = (
        state.attention_frame.data_ptr(),
        state.av_delta.data_ptr(),
        state.scaled_av_delta.data_ptr(),
    )
    frames = [torch.zeros(shape, dtype=torch.int8, device="cuda") for _ in range(3)]
    for _ in range(2):
        result = imma_aa.imma_aa_step_(
            *frames, state, score_scale_num=1, score_scale_den=17
        )
        assert result.attention_frame.data_ptr() == pointers[0]
        assert result.av_delta.data_ptr() == pointers[1]
        assert result.scaled_av_delta.data_ptr() == pointers[2]
    assert imma_aa.output_workspace_bytes(state) > 0


def test_imma_t0_step_overwrites_poisoned_persistent_state(imma_aa):
    shape = (2, 17, 16)
    dirty = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    fresh = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    dirty.q_tracer.fill_(7)
    dirty.k_tracer.fill_(-5)
    dirty.v_tracer.fill_(3)
    dirty.score.fill_(123456)
    dirty.attention_tracer.fill_(2)
    dirty.av_accumulator.fill_(-999)
    dirty.timestep = 0
    generator = torch.Generator().manual_seed(811)
    frames = tuple(
        torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
        for _ in range(3)
    )

    dirty_result = imma_aa.imma_aa_step_(
        *frames,
        dirty,
        score_scale_num=1,
        score_scale_den=17,
        output_scale=0.125,
    )
    fresh_result = imma_aa.imma_aa_step_(
        *frames,
        fresh,
        score_scale_num=1,
        score_scale_den=17,
        output_scale=0.125,
    )

    for observed, expected in (
        (dirty.q_tracer, fresh.q_tracer),
        (dirty.k_tracer, fresh.k_tracer),
        (dirty.v_tracer, fresh.v_tracer),
        (dirty.score, fresh.score),
        (dirty.attention_tracer, fresh.attention_tracer),
        (dirty.av_accumulator, fresh.av_accumulator),
        (dirty_result.attention_frame, fresh_result.attention_frame),
        (dirty_result.av_delta, fresh_result.av_delta),
        (dirty_result.scaled_av_delta, fresh_result.scaled_av_delta),
    ):
        torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    assert dirty.timestep == fresh.timestep == 1


@pytest.mark.parametrize("qmin", [-2, 0])
def test_imma_after_attn_pack_matches_strict_stepwise_producer_t1_t4(
    imma_aa, qmin
):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    output_shape = (1, 12, 197, 64)
    output_scale = float(0.004032985772937536 * 0.2823042571544647)
    after_threshold = 0.058344922959804535
    baseline_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    fused_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    input_like = torch.empty(output_shape, dtype=torch.float32, device="cuda")
    baseline_after = stbif.STBIFState.create(input_like)
    fused_after = stbif.STBIFState.create(input_like)
    baseline_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    fused_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    for aa_state in (baseline_aa, fused_aa):
        aa_state.q_tracer.fill_(7)
        aa_state.k_tracer.fill_(-5)
        aa_state.v_tracer.fill_(3)
        aa_state.score.fill_(123456)
        aa_state.attention_tracer.fill_(2)
        aa_state.av_accumulator.fill_(-999)
    for after_state in (baseline_after, fused_after):
        after_state.voltage.fill_(float("nan"))
        after_state.tracer.fill_(127)
    for workspace in (baseline_workspace, fused_workspace):
        workspace.positive.fill_(-1)
        workspace.negative.fill_(-1)

    baseline_cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device="cuda",
    )
    fused_cumulative = torch.zeros_like(baseline_cumulative)
    generator = torch.Generator().manual_seed(202607231)
    observed_negative_correction = False
    for _timestep in range(4):
        frames = tuple(
            torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
            for _ in range(3)
        )
        stacked = torch.stack(frames)
        baseline_cumulative[:, :, :197].add_(stacked)
        fused_cumulative[:, :, :197].add_(stacked)
        baseline_result = imma_aa.imma_aa_step_(
            *frames,
            baseline_aa,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            output_scale=output_scale,
            preupdated_qkv=baseline_cumulative,
        )
        baseline_packed = stbif.stbif_pack_step(
            baseline_result.scaled_av_delta.reshape(output_shape),
            baseline_after,
            threshold=after_threshold,
            qmin=qmin,
            qmax=2,
            workspace=baseline_workspace,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
        fused_result = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            fused_aa,
            fused_after,
            fused_workspace,
            batch=1,
            heads=12,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            output_scale=output_scale,
            after_attn_threshold=after_threshold,
            qmin=qmin,
            qmax=2,
            emit_av_delta=True,
            emit_scaled_av_delta=True,
            preupdated_qkv=fused_cumulative,
        )

        for observed, expected in (
            (fused_result.attention_frame, baseline_result.attention_frame),
            (fused_result.av_delta, baseline_result.av_delta),
            (fused_result.scaled_av_delta, baseline_result.scaled_av_delta),
            (fused_aa.score, baseline_aa.score),
            (fused_aa.attention_tracer, baseline_aa.attention_tracer),
            (fused_aa.av_accumulator, baseline_aa.av_accumulator),
            (fused_after.voltage, baseline_after.voltage),
            (fused_after.tracer, baseline_after.tracer),
            (fused_result.packed.positive, baseline_packed.packed.positive),
            (fused_result.packed.negative, baseline_packed.packed.negative),
        ):
            assert observed is not None
            assert torch.equal(observed, expected)
        observed_negative_correction |= bool(
            torch.count_nonzero(fused_result.packed.negative).item()
        )
    assert baseline_aa.timestep == fused_aa.timestep == 4
    assert baseline_after.current_step == fused_after.current_step == 4
    if qmin == 0:
        assert observed_negative_correction


def test_imma_after_attn_pack_auxiliary_elision_is_exact_and_write_free(
    imma_aa,
):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    output_shape = (1, 12, 197, 64)
    output_scale = float(0.004032985772937536 * 0.2823042571544647)
    after_threshold = 0.058344922959804535
    reference_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    elided_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    input_like = torch.empty(output_shape, dtype=torch.float32, device="cuda")
    reference_after = stbif.STBIFState.create(input_like)
    elided_after = stbif.STBIFState.create(input_like)
    reference_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    elided_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    score_sentinel = 123456
    attention_sentinel = -17
    av_sentinel = -7654321
    scaled_sentinel = -123.25
    elided_aa.score.fill_(score_sentinel)
    elided_aa.attention_frame.fill_(attention_sentinel)
    elided_aa.av_delta.fill_(av_sentinel)
    elided_aa.scaled_av_delta.fill_(scaled_sentinel)
    dead_pointers = tuple(
        tensor.data_ptr()
        for tensor in (
            elided_aa.score,
            elided_aa.attention_frame,
            elided_aa.av_delta,
            elided_aa.scaled_av_delta,
        )
    )

    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device="cuda",
    )
    generator = torch.Generator().manual_seed(202607233)
    for _timestep in range(4):
        frames = tuple(
            torch.randint(
                -1, 2, shape, generator=generator, dtype=torch.int8
            ).cuda()
            for _ in range(3)
        )
        cumulative[:, :, :197].add_(torch.stack(frames))
        reference = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            reference_aa,
            reference_after,
            reference_workspace,
            batch=1,
            heads=12,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            output_scale=output_scale,
            after_attn_threshold=after_threshold,
            qmin=-2,
            qmax=2,
            emit_av_delta=True,
            emit_scaled_av_delta=True,
            preupdated_qkv=cumulative,
        )
        elided = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            elided_aa,
            elided_after,
            elided_workspace,
            batch=1,
            heads=12,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            output_scale=output_scale,
            after_attn_threshold=after_threshold,
            qmin=-2,
            qmax=2,
            emit_auxiliary_outputs=False,
            preupdated_qkv=cumulative,
        )

        assert elided.attention_frame is None
        assert elided.av_delta is None
        assert elided.scaled_av_delta is None
        for observed, expected in (
            (elided_aa.attention_tracer, reference_aa.attention_tracer),
            (elided_aa.av_accumulator, reference_aa.av_accumulator),
            (elided_after.voltage, reference_after.voltage),
            (elided_after.tracer, reference_after.tracer),
            (elided.packed.positive, reference.packed.positive),
            (elided.packed.negative, reference.packed.negative),
        ):
            assert torch.equal(observed, expected)
        assert bool(torch.all(elided_aa.score == score_sentinel))
        assert bool(
            torch.all(elided_aa.attention_frame == attention_sentinel)
        )
        assert bool(torch.all(elided_aa.av_delta == av_sentinel))
        assert bool(
            torch.all(elided_aa.scaled_av_delta == scaled_sentinel)
        )
        assert dead_pointers == tuple(
            tensor.data_ptr()
            for tensor in (
                elided_aa.score,
                elided_aa.attention_frame,
                elided_aa.av_delta,
                elided_aa.scaled_av_delta,
            )
        )

    assert reference_aa.timestep == elided_aa.timestep == 4
    assert reference_after.current_step == elided_after.current_step == 4


def test_imma_after_attn_pack_t0_poison_is_cuda_graph_reusable(imma_aa):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    output_shape = (1, 12, 197, 64)
    output_scale = float(0.004032985772937536 * 0.2823042571544647)
    after_threshold = 0.058344922959804535
    generator = torch.Generator().manual_seed(202607232)
    frames = tuple(
        torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
        for _ in range(3)
    )
    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device="cuda",
    )
    cumulative[:, :, :197].copy_(torch.stack(frames))

    expected_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    expected_after = stbif.STBIFState.create(
        torch.empty(output_shape, dtype=torch.float32, device="cuda")
    )
    expected_workspace = stbif.STBIFPackWorkspace.create(
        expected_after.voltage, output_layout="heads_to_channels"
    )
    expected = imma_aa.imma_aa_after_attn_pack_step_(
        *frames,
        expected_aa,
        expected_after,
        expected_workspace,
        batch=1,
        heads=12,
        score_scale_num=4_624_827,
        score_scale_den=159_793_903,
        output_scale=output_scale,
        after_attn_threshold=after_threshold,
        qmin=-2,
        qmax=2,
        emit_av_delta=True,
        emit_scaled_av_delta=True,
        preupdated_qkv=cumulative,
    )
    expected_tensors = tuple(
        tensor.clone()
        for tensor in (
            expected_aa.score,
            expected_aa.attention_tracer,
            expected_aa.av_accumulator,
            expected.attention_frame,
            expected.av_delta,
            expected.scaled_av_delta,
            expected_after.voltage,
            expected_after.tracer,
            expected.packed.positive,
            expected.packed.negative,
        )
        if tensor is not None
    )

    captured_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    captured_after = stbif.STBIFState.create(
        torch.empty(output_shape, dtype=torch.float32, device="cuda")
    )
    captured_workspace = stbif.STBIFPackWorkspace.create(
        captured_after.voltage, output_layout="heads_to_channels"
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            captured_aa,
            captured_after,
            captured_workspace,
            batch=1,
            heads=12,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            output_scale=output_scale,
            after_attn_threshold=after_threshold,
            qmin=-2,
            qmax=2,
            emit_av_delta=True,
            emit_scaled_av_delta=True,
            preupdated_qkv=cumulative,
        )
    pointers = tuple(
        tensor.data_ptr()
        for tensor in (
            captured_aa.av_accumulator,
            captured_after.voltage,
            captured_after.tracer,
            captured_workspace.positive,
            captured_workspace.negative,
        )
    )

    for poison in (-17, 91):
        captured_aa.score.fill_(123456)
        captured_aa.attention_tracer.fill_(2)
        captured_aa.av_accumulator.fill_(poison)
        captured_after.voltage.fill_(float("nan"))
        captured_after.tracer.fill_(127)
        captured_workspace.positive.fill_(-1)
        captured_workspace.negative.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        actual_tensors = tuple(
            tensor
            for tensor in (
                captured_aa.score,
                captured_aa.attention_tracer,
                captured_aa.av_accumulator,
                captured.attention_frame,
                captured.av_delta,
                captured.scaled_av_delta,
                captured_after.voltage,
                captured_after.tracer,
                captured.packed.positive,
                captured.packed.negative,
            )
            if tensor is not None
        )
        for actual, expected_tensor in zip(actual_tensors, expected_tensors):
            assert torch.equal(actual, expected_tensor)
        assert pointers == tuple(
            tensor.data_ptr()
            for tensor in (
                captured_aa.av_accumulator,
                captured_after.voltage,
                captured_after.tracer,
                captured_workspace.positive,
                captured_workspace.negative,
            )
        )


def test_imma_after_attn_pack_elided_outputs_are_graph_fixed_address(
    imma_aa,
):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    output_shape = (1, 12, 197, 64)
    output_scale = float(0.004032985772937536 * 0.2823042571544647)
    after_threshold = 0.058344922959804535
    generator = torch.Generator().manual_seed(202607234)
    frames = tuple(
        torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
        for _ in range(3)
    )
    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device="cuda",
    )
    cumulative[:, :, :197].copy_(torch.stack(frames))

    expected_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    expected_after = stbif.STBIFState.create(
        torch.empty(output_shape, dtype=torch.float32, device="cuda")
    )
    expected_workspace = stbif.STBIFPackWorkspace.create(
        expected_after.voltage, output_layout="heads_to_channels"
    )
    expected = imma_aa.imma_aa_after_attn_pack_step_(
        *frames,
        expected_aa,
        expected_after,
        expected_workspace,
        batch=1,
        heads=12,
        score_scale_num=4_624_827,
        score_scale_den=159_793_903,
        output_scale=output_scale,
        after_attn_threshold=after_threshold,
        qmin=-2,
        qmax=2,
        emit_av_delta=True,
        emit_scaled_av_delta=True,
        preupdated_qkv=cumulative,
    )

    captured_aa = imma_aa.empty_imma_aa_state(*shape, device="cuda")
    captured_after = stbif.STBIFState.create(
        torch.empty(output_shape, dtype=torch.float32, device="cuda")
    )
    captured_workspace = stbif.STBIFPackWorkspace.create(
        captured_after.voltage, output_layout="heads_to_channels"
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            captured_aa,
            captured_after,
            captured_workspace,
            batch=1,
            heads=12,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
            output_scale=output_scale,
            after_attn_threshold=after_threshold,
            qmin=-2,
            qmax=2,
            emit_auxiliary_outputs=False,
            preupdated_qkv=cumulative,
        )
    assert captured.attention_frame is None
    assert captured.av_delta is None
    assert captured.scaled_av_delta is None
    live_tensors = (
        captured_aa.attention_tracer,
        captured_aa.av_accumulator,
        captured_after.voltage,
        captured_after.tracer,
        captured_workspace.positive,
        captured_workspace.negative,
    )
    live_pointers = tuple(tensor.data_ptr() for tensor in live_tensors)

    graph.replay()
    torch.cuda.synchronize()
    allocated_bytes = torch.cuda.memory_allocated()
    for poison in (-17, 91):
        captured_aa.score.fill_(123456)
        captured_aa.attention_frame.fill_(-7)
        captured_aa.av_delta.fill_(-7654321)
        captured_aa.scaled_av_delta.fill_(-123.25)
        captured_aa.attention_tracer.fill_(2)
        captured_aa.av_accumulator.fill_(poison)
        captured_after.voltage.fill_(float("nan"))
        captured_after.tracer.fill_(127)
        captured_workspace.positive.fill_(-1)
        captured_workspace.negative.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()

        for actual, reference in (
            (captured_aa.attention_tracer, expected_aa.attention_tracer),
            (captured_aa.av_accumulator, expected_aa.av_accumulator),
            (captured_after.voltage, expected_after.voltage),
            (captured_after.tracer, expected_after.tracer),
            (captured_workspace.positive, expected.packed.positive),
            (captured_workspace.negative, expected.packed.negative),
        ):
            assert torch.equal(actual, reference)
        assert bool(torch.all(captured_aa.score == 123456))
        assert bool(torch.all(captured_aa.attention_frame == -7))
        assert bool(torch.all(captured_aa.av_delta == -7654321))
        assert bool(torch.all(captured_aa.scaled_av_delta == -123.25))
        assert live_pointers == tuple(
            tensor.data_ptr() for tensor in live_tensors
        )
        assert torch.cuda.memory_allocated() == allocated_bytes


def test_s7_1_attention_bias_uses_fp16_normalization(imma_aa):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    output_shape = (1, 12, 197, 64)
    numerator = 4_624_827
    denominator = 159_793_903
    generator = torch.Generator().manual_seed(202608071)
    frames = tuple(
        torch.randint(-1, 2, shape, generator=generator, dtype=torch.int8).cuda()
        for _ in range(3)
    )
    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device="cuda",
    )
    cumulative[:, :, :197].copy_(torch.stack(frames))
    state = imma_aa.empty_imma_aa_state(
        *shape, device="cuda", float_dtype=torch.float16
    )
    input_like = torch.empty(output_shape, dtype=torch.float16, device="cuda")
    after_state = stbif.STBIFState.create(
        input_like, tracer_dtype=torch.int8
    )
    workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    attention_bias = torch.linspace(
        -0.25, 0.25, 197, dtype=torch.float16, device="cuda"
    )
    after_bias = torch.linspace(
        -0.05, 0.05, 768, dtype=torch.float16, device="cuda"
    )

    imma_aa.imma_aa_after_attn_pack_step_(
        *frames,
        state,
        after_state,
        workspace,
        batch=1,
        heads=12,
        score_scale_num=numerator,
        score_scale_den=denominator,
        output_scale=float(0.004032985772937536 * 0.2823042571544647),
        after_attn_threshold=0.058344922959804535,
        qmin=-2,
        qmax=2,
        emit_auxiliary_outputs=True,
        preupdated_qkv=cumulative,
        optimization_mode=11,
        attention_bias_prefix=attention_bias,
        after_attn_bias=after_bias,
    )

    ratio = torch.tensor(
        numerator / denominator, dtype=torch.float16, device="cuda"
    )
    score_fp16 = state.score[:, :197, :197].to(torch.float16)
    normalized = (
        score_fp16.float() * ratio.float()
        + attention_bias.view(1, 1, 197).float()
    ).to(torch.float16)
    expected = (normalized >= 0.5).to(torch.int8)
    torch.testing.assert_close(
        state.attention_tracer[:, :197, :197],
        expected,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("emit_auxiliary_outputs", [True, False])
def test_s7_2_integer_cutoffs_match_s7_fp32_bias_path(
    imma_aa, emit_auxiliary_outputs
):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    output_shape = (1, 12, 197, 64)
    numerator = 4_624_827
    denominator = 159_793_903
    generator = torch.Generator().manual_seed(202608072)
    s7_state = imma_aa.empty_imma_aa_state(
        *shape,
        device="cuda",
        float_dtype=torch.float16,
        allocate_auxiliary_outputs=emit_auxiliary_outputs,
    )
    s7_2_state = imma_aa.empty_imma_aa_state(
        *shape,
        device="cuda",
        float_dtype=torch.float16,
        allocate_auxiliary_outputs=emit_auxiliary_outputs,
    )
    s10_state = imma_aa.empty_imma_aa_state(
        *shape,
        device="cuda",
        float_dtype=torch.float16,
        allocate_auxiliary_outputs=emit_auxiliary_outputs,
    )
    input_like = torch.empty(output_shape, dtype=torch.float16, device="cuda")
    s7_after = stbif.STBIFState.create(input_like, tracer_dtype=torch.int8)
    s7_2_after = stbif.STBIFState.create(input_like, tracer_dtype=torch.int8)
    s10_after = stbif.STBIFState.create(input_like, tracer_dtype=torch.int8)
    s7_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    s7_2_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    s10_workspace = stbif.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device="cuda",
    )

    # T1 must be independent of every historical AA/after-attention buffer.
    # Use different valid poisons so a surviving init-state load changes the
    # mode-12/mode-13 comparison instead of being hidden by zero allocation.
    for index, (aa_state, after_state) in enumerate(
        (
            (s7_state, s7_after),
            (s7_2_state, s7_2_after),
            (s10_state, s10_after),
        )
    ):
        aa_state.attention_tracer.fill_(index % 3)
        aa_state.av_accumulator.fill_(101 + index * 37)
        after_state.voltage.fill_(0.125 + index * 0.25)
        after_state.tracer.fill_(-1 + index)

    # Exercise the complete production horizon so the packed-byte recurrence
    # cannot hide a late-timestep carry or saturation mismatch.
    for timestep in range(8):
        frames = tuple(
            torch.randint(
                -1, 2, shape, generator=generator, dtype=torch.int8
            ).cuda()
            for _ in range(3)
        )
        real_cumulative = cumulative[:, :, :197].to(torch.int16)
        real_cumulative.add_(torch.stack(frames).to(torch.int16))
        cumulative[:, :, :197].copy_(
            real_cumulative.clamp_(-2, 2).to(torch.int8)
        )
        attention_bias = torch.linspace(
            -1.25 + 0.25 * timestep,
            0.85 - 0.125 * timestep,
            197,
            dtype=torch.float16,
            device="cuda",
        )
        after_bias = torch.linspace(
            -0.05, 0.05, 768, dtype=torch.float16, device="cuda"
        )
        common = {
            "batch": 1,
            "heads": 12,
            "score_scale_num": numerator,
            "score_scale_den": denominator,
            "output_scale": float(
                0.004032985772937536 * 0.2823042571544647
            ),
            "after_attn_threshold": 0.058344922959804535,
            "qmin": -2,
            "qmax": 2,
            "emit_av_delta": emit_auxiliary_outputs,
            "emit_scaled_av_delta": emit_auxiliary_outputs,
            "emit_auxiliary_outputs": emit_auxiliary_outputs,
            "preupdated_qkv": cumulative,
            "attention_bias_prefix": attention_bias,
            "after_attn_bias": after_bias,
        }
        if emit_auxiliary_outputs:
            s7_result = imma_aa.imma_aa_after_attn_pack_step_(
                *frames,
                s7_state,
                s7_after,
                s7_workspace,
                optimization_mode=8,
                **common,
            )
        cutoffs = imma_aa.build_s7_attention_cutoffs(
            attention_bias,
            score_scale_num=numerator,
            score_scale_den=denominator,
        )
        s7_2_result = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            s7_2_state,
            s7_2_after,
            s7_2_workspace,
            optimization_mode=12,
            attention_cutoffs=cutoffs,
            **common,
        )
        s10_result = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            s10_state,
            s10_after,
            s10_workspace,
            optimization_mode=13,
            attention_cutoffs=cutoffs,
            **common,
        )
        if emit_auxiliary_outputs:
            for actual, expected in (
                (s7_2_state.attention_tracer, s7_state.attention_tracer),
                (s7_2_state.av_accumulator, s7_state.av_accumulator),
                (s7_2_after.voltage, s7_after.voltage),
                (s7_2_after.tracer, s7_after.tracer),
                (s7_2_result.packed.positive, s7_result.packed.positive),
                (s7_2_result.packed.negative, s7_result.packed.negative),
            ):
                assert torch.equal(actual, expected)
        s10_pairs = [
            (s10_state.attention_tracer, s7_2_state.attention_tracer),
            (s10_state.av_accumulator, s7_2_state.av_accumulator),
            (s10_after.voltage, s7_2_after.voltage),
            (s10_after.tracer, s7_2_after.tracer),
            (s10_result.packed.positive, s7_2_result.packed.positive),
            (s10_result.packed.negative, s7_2_result.packed.negative),
        ]
        if emit_auxiliary_outputs:
            s10_pairs.extend(
                [
                    (s10_state.score, s7_2_state.score),
                    (s10_state.attention_frame, s7_2_state.attention_frame),
                    (s10_state.av_delta, s7_2_state.av_delta),
                    (
                        s10_state.scaled_av_delta,
                        s7_2_state.scaled_av_delta,
                    ),
                ]
            )
        for actual, expected in s10_pairs:
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("full_s4_range", [False, True])
@pytest.mark.parametrize("candidate_mode", [14, 15, 16, 17, 18])
def test_s10_4_int4_aa_matches_s10_through_t8(
    imma_aa, full_s4_range, candidate_mode
):
    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, 197, 64)
    padded = imma_aa.padded_tokens(shape[1])
    generator = torch.Generator(device="cuda").manual_seed(202608123)
    states = [
        imma_aa.empty_imma_aa_state(
            *shape,
            device="cuda",
            float_dtype=torch.float16,
            allocate_auxiliary_outputs=False,
            optimization_mode=mode,
        )
        for mode in (13, candidate_mode)
    ]
    input_like = torch.empty(
        (1, *shape), dtype=torch.float16, device="cuda"
    )
    after_states = [
        stbif.STBIFState.create(input_like, tracer_dtype=torch.int8)
        for _ in range(2)
    ]
    workspaces = [
        stbif.STBIFPackWorkspace.create(
            input_like, output_layout="heads_to_channels"
        )
        for _ in range(2)
    ]
    for workspace in workspaces:
        workspace.positive.zero_()
        workspace.negative.zero_()
    cumulative = torch.zeros(
        (3, shape[0], padded, shape[2]),
        dtype=torch.int8,
        device="cuda",
    )

    def pack_pairs(values):
        low = values[..., 0::2].to(torch.int16).bitwise_and_(0xF)
        high = values[..., 1::2].to(torch.int16).bitwise_and_(0xF)
        return low.bitwise_or_(high.bitwise_left_shift(4)).to(torch.uint8)

    def decode_attention(values, mode):
        if mode >= 16:
            lanes = torch.stack(
                tuple((values >> shift) & 0x3 for shift in (0, 2, 4, 6)),
                dim=-1,
            )
        else:
            lanes = values.view(torch.uint8).view(
                shape[0], 13, 26, 32, 4
            )
        result = torch.empty(
            (shape[0], padded, padded), dtype=torch.int8, device="cuda"
        )
        for row_tile in range(13):
            for n8 in range(26):
                tile = lanes[:, row_tile, n8].view(
                    shape[0], 8, 4, 2, 2
                )
                result[
                    :, row_tile * 16 : (row_tile + 1) * 16,
                    n8 * 8 : (n8 + 1) * 8,
                ] = tile.permute(0, 3, 1, 2, 4).reshape(
                    shape[0], 16, 8
                )
        return result

    for timestep in range(8):
        frames = tuple(
            torch.randint(
                -1, 2, shape, generator=generator, dtype=torch.int8,
                device="cuda"
            )
            for _ in range(3)
        )
        if full_s4_range:
            cumulative[:, :, : shape[1]].copy_(
                torch.randint(
                    -8,
                    8,
                    (3, *shape),
                    generator=generator,
                    dtype=torch.int8,
                    device="cuda",
                )
            )
        else:
            real = cumulative[:, :, : shape[1]].to(torch.int16)
            real.add_(torch.stack(frames).to(torch.int16))
            cumulative[:, :, : shape[1]].copy_(
                real.clamp_(-2, 2).to(torch.int8)
            )
        q_rowmajor = pack_pairs(cumulative[0])
        k_rowmajor = pack_pairs(cumulative[1])
        k_fragment_major = (
            k_rowmajor.view(shape[0], 26, 8, 2, 4, 4)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(shape[0], 208, 32)
            .contiguous()
        )
        qk_s4 = torch.stack((q_rowmajor, k_fragment_major))
        v_transposed = torch.zeros(
            (shape[0], shape[2], 256), dtype=torch.int8, device="cuda"
        )
        v_transposed[:, :, :padded].copy_(cumulative[2].transpose(1, 2))
        v_s4_t = (
            pack_pairs(v_transposed)
            .view(shape[0], 8, 8, 4, 2, 16)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(shape[0], 64, 128)
            .contiguous()
        )
        attention_bias = torch.linspace(
            -1.25 + 0.25 * timestep,
            0.85 - 0.125 * timestep,
            shape[1],
            dtype=torch.float16,
            device="cuda",
        )
        after_bias = torch.linspace(
            -0.05 + 0.0025 * timestep,
            0.05 - 0.00125 * timestep,
            768,
            dtype=torch.float16,
            device="cuda",
        )
        cutoffs = imma_aa.build_s7_attention_cutoffs(
            attention_bias,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
        )
        common = {
            "batch": 1,
            "heads": 12,
            "score_scale_num": 4_624_827,
            "score_scale_den": 159_793_903,
            "output_scale": float(0.004032985772937536 * 0.2823042571544647),
            "after_attn_threshold": 0.058344922959804535,
            "qmin": -2,
            "qmax": 2,
            "emit_auxiliary_outputs": False,
            "attention_bias_prefix": attention_bias,
            "after_attn_bias": after_bias,
            "attention_cutoffs": cutoffs,
        }
        baseline = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            states[0],
            after_states[0],
            workspaces[0],
            preupdated_qkv=cumulative,
            optimization_mode=13,
            **common,
        )
        candidate = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            states[1],
            after_states[1],
            workspaces[1],
            preupdated_qkv_s4=(qk_s4, v_s4_t),
            optimization_mode=candidate_mode,
            **common,
        )
        for actual, expected in (
            (
                decode_attention(states[1].attention_tracer, candidate_mode),
                states[0].attention_tracer,
            ),
            (states[1].av_accumulator.to(torch.int32), states[0].av_accumulator),
            (after_states[1].voltage, after_states[0].voltage),
            (after_states[1].tracer, after_states[0].tracer),
            (candidate.packed.positive, baseline.packed.positive),
            (candidate.packed.negative, baseline.packed.negative),
        ):
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("tokens", [1601, 3061])
def test_compact_int4_aa_high_resolution_matches_int8_state_reference(
    imma_aa, tokens
):
    """The large-M compact state changes storage only, not AA arithmetic."""

    stbif = importlib.import_module("bgemm_bench.torch_extension.stbif_pack")
    shape = (12, tokens, 64)
    padded = imma_aa.padded_tokens(tokens)
    av_padded = ((tokens + 63) // 64) * 64
    av_stages = av_padded // 64
    generator = torch.Generator(device="cuda").manual_seed(202608150 + tokens)
    states = [
        imma_aa.empty_imma_aa_state(
            *shape,
            device="cuda",
            float_dtype=torch.float16,
            allocate_auxiliary_outputs=mode == 0,
            optimization_mode=mode,
        )
        for mode in (0, 17)
    ]
    input_like = torch.empty((1, *shape), dtype=torch.float16, device="cuda")
    after_states = [
        stbif.STBIFState.create(input_like, tracer_dtype=torch.int8)
        for _ in range(2)
    ]
    workspaces = [
        stbif.STBIFPackWorkspace.create(
            input_like, output_layout="heads_to_channels"
        )
        for _ in range(2)
    ]
    for workspace in workspaces:
        workspace.positive.zero_()
        workspace.negative.zero_()

    cumulative = torch.zeros(
        (3, shape[0], padded, shape[2]), dtype=torch.int8, device="cuda"
    )

    def pack_pairs(values):
        low = values[..., 0::2].to(torch.int16).bitwise_and_(0xF)
        high = values[..., 1::2].to(torch.int16).bitwise_and_(0xF)
        return low.bitwise_or_(high.bitwise_left_shift(4)).to(torch.uint8)

    attention_bias = torch.zeros(tokens, dtype=torch.float16, device="cuda")
    after_bias = torch.zeros(768, dtype=torch.float16, device="cuda")
    cutoffs = imma_aa.build_s7_attention_cutoffs(
        attention_bias,
        score_scale_num=4_624_827,
        score_scale_den=159_793_903,
    )
    common = {
        "batch": 1,
        "heads": 12,
        "score_scale_num": 4_624_827,
        "score_scale_den": 159_793_903,
        "output_scale": float(0.004032985772937536 * 0.2823042571544647),
        "after_attn_threshold": 0.058344922959804535,
        "qmin": -2,
        "qmax": 2,
        "emit_auxiliary_outputs": False,
        "attention_bias_prefix": attention_bias,
        "after_attn_bias": after_bias,
        "attention_cutoffs": cutoffs,
    }
    for _timestep in range(4):
        frames = tuple(
            torch.randint(
                -1,
                2,
                shape,
                generator=generator,
                dtype=torch.int8,
                device="cuda",
            )
            for _ in range(3)
        )
        real = cumulative[:, :, :tokens].to(torch.int16)
        real.add_(torch.stack(frames).to(torch.int16))
        cumulative[:, :, :tokens].copy_(real.clamp_(-2, 2).to(torch.int8))

        q_rowmajor = pack_pairs(cumulative[0])
        k_rowmajor = pack_pairs(cumulative[1])
        k_fragment_major = (
            k_rowmajor.view(shape[0], padded // 8, 8, 2, 4, 4)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(shape[0], padded, 32)
            .contiguous()
        )
        qk_s4 = torch.stack((q_rowmajor, k_fragment_major))
        v_transposed = torch.zeros(
            (shape[0], shape[2], av_padded), dtype=torch.int8, device="cuda"
        )
        v_transposed[:, :, :tokens].copy_(
            cumulative[2, :, :tokens].transpose(1, 2)
        )
        v_s4_t = (
            pack_pairs(v_transposed)
            .view(shape[0], 8, 8, av_stages, 2, 16)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(shape[0], 64, av_stages * 32)
            .contiguous()
        )
        baseline_aa = imma_aa.imma_aa_step_(
            *frames,
            states[0],
            score_scale_num=common["score_scale_num"],
            score_scale_den=common["score_scale_den"],
            output_scale=common["output_scale"],
            preupdated_qkv=cumulative,
        )
        baseline = stbif.stbif_pack_step(
            baseline_aa.scaled_av_delta.reshape(input_like.shape)
            + after_bias.view(1, shape[0], 1, shape[2]),
            after_states[0],
            threshold=common["after_attn_threshold"],
            qmin=common["qmin"],
            qmax=common["qmax"],
            workspace=workspaces[0],
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
        candidate = imma_aa.imma_aa_after_attn_pack_step_(
            *frames,
            states[1],
            after_states[1],
            workspaces[1],
            preupdated_qkv_s4=(qk_s4, v_s4_t),
            optimization_mode=17,
            **common,
        )
        for actual, expected in (
            (states[1].av_accumulator.to(torch.int32), states[0].av_accumulator),
            (after_states[1].tracer, after_states[0].tracer),
            (candidate.packed.positive, baseline.packed.positive),
            (candidate.packed.negative, baseline.packed.negative),
        ):
            assert torch.equal(actual, expected)
        assert torch.equal(after_states[1].voltage, after_states[0].voltage)
