from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from bgemm_bench.deploy_runtime import DeployRuntime  # noqa: E402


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
        torch.tensor(4, dtype=torch.int16, device="cuda"),
        persistent=False,
    )
    linear.register_buffer(
        "_deploy_input_scale",
        torch.tensor(activation_scale, device="cuda"),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 4
    linear._deploy_input_scale_value = activation_scale


def _runtime(*, fused: bool) -> DeployRuntime:
    return DeployRuntime(
        "snn_bitpack",
        bitpack_backend="native_w4a2",
        native_stbif_pack=True,
        native_w4_fc1_stbif=fused,
        validate_native_inputs=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_runtime_w4_fc1_fusion_matches_generic_fc2_t1_t2():
    torch.manual_seed(5501)
    batch, tokens, in_features = 1, 3, 129
    hidden_features, out_features = 512, 31
    input_threshold = 0.25
    hidden_threshold = 0.125
    generator = torch.Generator().manual_seed(5503)

    fc1_qweight = torch.randint(
        -8,
        8,
        (hidden_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    fc1_scale = torch.linspace(
        0.005, 0.02, hidden_features, device="cuda"
    )
    fc1 = nn.Linear(
        in_features, hidden_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(fc1, fc1_qweight, fc1_scale, input_threshold)

    fc2_qweight = torch.randint(
        -8,
        8,
        (out_features, hidden_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    fc2_scale = torch.linspace(
        0.01, 0.03, out_features, device="cuda"
    )
    fc2 = nn.Linear(
        hidden_features, out_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(fc2, fc2_qweight, fc2_scale, hidden_threshold)
    bias = torch.linspace(-0.1, 0.1, hidden_features, device="cuda")

    baseline = _runtime(fused=False)
    fused = _runtime(fused=True)
    input_producer = "snn.blocks.0.norm2.1"
    fc1_name = "snn.blocks.0.mlp.fc1"
    output_producer = "snn.blocks.0.mlp.act.1"
    fc2_name = "snn.blocks.0.mlp.fc2.0"
    inputs = [
        torch.randn(
            (batch, tokens, in_features), device="cuda"
        )
        * input_threshold
        for _ in range(2)
    ]

    for timestep, input_delta in enumerate(inputs):
        baseline_token = baseline.native_stbif_step(
            input_producer,
            input_delta,
            threshold=input_threshold,
            qmin=-2,
            qmax=2,
        )
        fused_token = fused.native_stbif_step(
            input_producer,
            input_delta,
            threshold=input_threshold,
            qmin=-2,
            qmax=2,
        )
        step_bias = bias / 2.0
        baseline_hidden = baseline.linear(
            fc1_name,
            fc1,
            baseline_token,
            step_bias,
            timestep=timestep,
        )
        baseline_hidden_token = baseline.native_stbif_step(
            output_producer,
            baseline_hidden,
            threshold=hidden_threshold,
            qmin=0,
            qmax=2,
        )
        fused_hidden_token = fused.native_w4_fc1_stbif_step(
            fc1_name,
            fc1,
            fused_token,
            step_bias,
            timestep=timestep,
            output_name=output_producer,
            threshold=hidden_threshold,
            qmin=0,
            qmax=2,
        )

        baseline_frame = baseline._native_stbif_pending[fc2_name]["frame"]
        fused_frame = fused._native_stbif_pending[fc2_name]["frame"]
        assert torch.equal(
            fused_frame.positive, baseline_frame.positive
        )
        assert torch.equal(
            fused_frame.negative, baseline_frame.negative
        )
        baseline_output = baseline.linear(
            fc2_name,
            fc2,
            baseline_hidden_token,
            None,
            timestep=timestep,
        )
        fused_output = fused.linear(
            fc2_name,
            fc2,
            fused_hidden_token,
            None,
            timestep=timestep,
        )
        assert torch.equal(fused_output, baseline_output)

        baseline_state = baseline._native_stbif_slots[
            output_producer
        ]["state"]
        fused_state = fused._native_stbif_slots[output_producer]["state"]
        assert torch.equal(fused_state.voltage, baseline_state.voltage)
        assert torch.equal(fused_state.tracer, baseline_state.tracer)

    assert fused.counters["native_w4_fc1_stbif_calls"] == 2
    assert fused.counters["native_w4_fc1_stbif_state_allocations"] == 1
    assert fused.counters["native_w4_fc1_stbif_workspace_allocations"] == 1
    assert (
        fused.counters["native_w4_fc1_stbif_generic_launches_elided"]
        == 2
    )
    assert fused.counters["native_stbif_calls"] == 4
    assert fused.metadata["native_w4_fc1_stbif_layers"][
        output_producer
    ]["occupancy_metadata"] == "conservative_all_active"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s751_unfused_fc1_matches_s75_fused_vitb_t1_t8(monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_5_1_UNFUSED_FC1", "0")
    monkeypatch.setenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE", "1")
    generator = torch.Generator().manual_seed(5751)
    rows, in_features = 197, 768
    hidden_features, out_features = 3072, 768
    input_threshold = 0.25
    hidden_threshold = 0.125

    fc1 = nn.Linear(in_features, hidden_features, bias=False, device="cuda")
    _attach_w4_metadata(
        fc1,
        torch.randint(
            -8,
            8,
            (hidden_features, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.linspace(
            0.00390625,
            0.015625,
            hidden_features,
            device="cuda",
            dtype=torch.float16,
        ),
        input_threshold,
    )
    fc2 = nn.Linear(hidden_features, out_features, bias=False, device="cuda")
    _attach_w4_metadata(
        fc2,
        torch.randint(
            -8,
            8,
            (out_features, hidden_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.linspace(
            0.00390625,
            0.015625,
            out_features,
            device="cuda",
            dtype=torch.float16,
        ),
        hidden_threshold,
    )
    step_biases = [
        torch.linspace(
            -0.0625 * (timestep + 1),
            0.0625 * (timestep + 1),
            hidden_features,
            device="cuda",
            dtype=torch.float16,
        )
        for timestep in range(8)
    ]
    inputs = [
        torch.randint(
            -1,
            2,
            (1, rows, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda().float()
        * input_threshold
        for _ in range(8)
    ]

    unfused = _runtime(fused=False)
    fused = _runtime(fused=True)
    input_producer = "snn.blocks.0.norm2.1"
    fc1_name = "snn.blocks.0.mlp.fc1"
    output_producer = "snn.blocks.0.mlp.act.1"
    fc2_name = "snn.blocks.0.mlp.fc2.0"

    for timestep, (input_delta, step_bias) in enumerate(
        zip(inputs, step_biases)
    ):
        unfused_token = unfused.native_stbif_step(
            input_producer,
            input_delta,
            threshold=input_threshold,
            qmin=-2,
            qmax=2,
        )
        fused_token = fused.native_stbif_step(
            input_producer,
            input_delta,
            threshold=input_threshold,
            qmin=-2,
            qmax=2,
        )
        hidden_delta = unfused.linear(
            fc1_name,
            fc1,
            unfused_token,
            step_bias,
            timestep=timestep,
        )
        assert hidden_delta.dtype == torch.float16
        unfused_hidden_token = unfused.native_stbif_step(
            output_producer,
            hidden_delta,
            threshold=hidden_threshold,
            qmin=0,
            qmax=2,
        )
        fused_hidden_token = fused.native_w4_fc1_stbif_step(
            fc1_name,
            fc1,
            fused_token,
            step_bias,
            timestep=timestep,
            output_name=output_producer,
            threshold=hidden_threshold,
            qmin=0,
            qmax=2,
        )

        unfused_frame = unfused._native_stbif_pending[fc2_name]["frame"]
        fused_frame = fused._native_stbif_pending[fc2_name]["frame"]
        assert torch.equal(unfused_frame.positive, fused_frame.positive)
        assert torch.equal(unfused_frame.negative, fused_frame.negative)
        unfused_state = unfused._native_stbif_slots[output_producer]["state"]
        fused_state = fused._native_stbif_slots[output_producer]["state"]
        assert unfused_state.voltage.dtype == torch.float16
        assert unfused_state.tracer.dtype == torch.int8
        assert torch.equal(unfused_state.voltage, fused_state.voltage)
        assert torch.equal(unfused_state.tracer, fused_state.tracer)

        unfused_output = unfused.linear(
            fc2_name,
            fc2,
            unfused_hidden_token,
            None,
            timestep=timestep,
        )
        fused_output = fused.linear(
            fc2_name,
            fc2,
            fused_hidden_token,
            None,
            timestep=timestep,
        )
        assert torch.equal(unfused_output, fused_output)

    assert unfused.counters["native_w4_fc1_stbif_calls"] == 0
    assert unfused.counters["native_stbif_calls"] == 16
    assert fused.counters["native_w4_fc1_stbif_calls"] == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("s8_format", ["csr", "rowslab"])
def test_s8_runtime_fc1_slots_and_transposed_fc2_match_dense(
    monkeypatch, s8_format
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8")
    monkeypatch.setenv("BGEMM_S8_FORMAT", s8_format)
    generator = torch.Generator().manual_seed(5801)
    rows, in_features = 17, 129
    hidden_features, out_features = 512, 64
    input_threshold = 0.25
    hidden_threshold = 0.125

    fc1 = nn.Linear(
        in_features, hidden_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        fc1,
        torch.randint(
            -8,
            8,
            (hidden_features, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.full(
            (hidden_features,), 0.015625, device="cuda", dtype=torch.float16
        ),
        input_threshold,
    )
    fc2 = nn.Linear(
        hidden_features, out_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        fc2,
        torch.randint(
            -8,
            8,
            (out_features, hidden_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.linspace(
            0.00390625,
            0.03125,
            out_features,
            device="cuda",
            dtype=torch.float16,
        ),
        hidden_threshold,
    )
    runtime = _runtime(fused=True)
    input_name = "snn.blocks.0.norm2.1"
    fc1_name = "snn.blocks.0.mlp.fc1"
    output_name = "snn.blocks.0.mlp.act.1"
    fc2_name = "snn.blocks.0.mlp.fc2.0"
    input_delta = torch.randint(
        -1,
        2,
        (1, rows, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda().float() * input_threshold
    input_token = runtime.native_stbif_step(
        input_name,
        input_delta,
        threshold=input_threshold,
        qmin=-2,
        qmax=2,
    ).half()
    hidden_token = runtime.native_w4_fc1_stbif_step(
        fc1_name,
        fc1,
        input_token,
        torch.zeros(
            hidden_features, device="cuda", dtype=torch.float16
        ),
        timestep=0,
        output_name=output_name,
        threshold=hidden_threshold,
        qmin=0,
        qmax=2,
    )
    pending = runtime._native_stbif_pending[fc2_name]
    if s8_format == "csr":
        assert pending["s8_segment_counts"] is not None
        assert pending["s8_segment_entries"] is not None
    else:
        assert pending["s8_row_headers"] is not None
        assert pending["s8_row_entries"] is not None
    api, packed_fc2, scale, _activation_scale = (
        runtime._prepare_native_linear(fc2_name, fc2, hidden_token, None)
    )
    scale, _ = runtime._s4_linear_parameters(
        fc2_name, fc2, scale, None
    )
    expected = api["linear_packed"](
        pending["frame"],
        packed_fc2,
        scale,
        None,
        sparsity="dense",
        validate_packed=False,
    )
    actual = runtime.linear(
        fc2_name,
        fc2,
        hidden_token,
        None,
        timestep=0,
    )
    assert torch.equal(actual, expected)
    assert runtime.counters["native_s8_slot_encode_calls"] == 1
    assert runtime.counters["native_s8_fc2_calls"] == 1
    assert runtime.counters["native_s8_fc2_dense_aw_launches_elided"] == 1
    if s8_format == "rowslab":
        headers = pending["s8_row_headers"].view(torch.int32)
        assert bool(((headers & 0xFFFF) == 0).all())
        archived_counts = (headers >> 16) & 0xFFFF
        assert bool((archived_counts <= hidden_features).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s81_runtime_int4_k64_skip_matches_s72_dense(monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8.1")
    generator = torch.Generator().manual_seed(5811)
    rows, in_features = 197, 768
    hidden_features, out_features = 3072, 768
    input_threshold = 0.25
    hidden_threshold = 0.125

    fc1 = nn.Linear(
        in_features, hidden_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        fc1,
        torch.randint(
            -8,
            8,
            (hidden_features, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.full(
            (hidden_features,),
            0.00390625,
            device="cuda",
            dtype=torch.float16,
        ),
        input_threshold,
    )
    fc2 = nn.Linear(
        hidden_features, out_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        fc2,
        torch.randint(
            -8,
            8,
            (out_features, hidden_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.full(
            (out_features,),
            0.00390625,
            device="cuda",
            dtype=torch.float16,
        ),
        hidden_threshold,
    )
    runtime = _runtime(fused=True)
    input_name = "snn.blocks.0.norm2.1"
    fc1_name = "snn.blocks.0.mlp.fc1"
    output_name = "snn.blocks.0.mlp.act.1"
    fc2_name = "snn.blocks.0.mlp.fc2.0"
    input_delta = torch.randint(
        -1,
        2,
        (1, rows, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda().float() * input_threshold
    input_token = runtime.native_stbif_step(
        input_name,
        input_delta,
        threshold=input_threshold,
        qmin=-2,
        qmax=2,
    ).half()
    hidden_token = runtime.native_w4_fc1_stbif_step(
        fc1_name,
        fc1,
        input_token,
        torch.zeros(
            hidden_features, device="cuda", dtype=torch.float16
        ),
        timestep=0,
        output_name=output_name,
        threshold=hidden_threshold,
        qmin=0,
        qmax=2,
    )
    pending = runtime._native_stbif_pending[fc2_name]
    flags = pending["s81_k64_flags"]
    fragments = pending["s81_int4_fragments"]
    assert flags is not None
    assert fragments is not None
    assert tuple(flags.shape) == (16, 48)
    assert tuple(fragments.shape) == (16, 48, 32, 4)
    api, packed_fc2, scale, _activation_scale = (
        runtime._prepare_native_linear(fc2_name, fc2, hidden_token, None)
    )
    scale, _ = runtime._s4_linear_parameters(
        fc2_name, fc2, scale, None
    )
    expected = api["linear_packed"](
        pending["frame"],
        packed_fc2,
        scale,
        None,
        sparsity="dense",
        validate_packed=False,
    )
    actual = runtime.linear(
        fc2_name,
        fc2,
        hidden_token,
        None,
        timestep=0,
    )
    assert torch.equal(actual, expected)
    assert runtime.counters["native_s81_k64_flag_calls"] == 1
    assert runtime.counters["native_s81_fc2_calls"] == 1
    assert runtime.counters["native_s81_fc2_dense_aw_launches_elided"] == 1
    layer = runtime.metadata["native_s81_fc2_layers"][fc2_name]
    assert layer["weight_layout"] == "static_fragment_ready_int4"
    assert layer["skip_granularity"] == "M16xK64"
    assert layer["tensor_core_tile"] == "mma_m16n8k64_s4_s4"
    assert layer["cta_tile"] == "M16xN64"
    assert layer["dynamic_weight_gather"] is False
    assert layer["activation_transpose"] is False
    assert layer["partial_accumulator_writeback"] is False
    assert layer["zero_fragment_write_elision"] is True
    assert layer["inactive_tile_work"] == "bitmap_read_and_uniform_branch_only"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_runtime_w4_fc1_caches_distinct_allocated_bias_per_timestep(
    monkeypatch,
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S4.3")
    generator = torch.Generator().manual_seed(5521)
    input_threshold = 0.25
    hidden_threshold = 0.125
    in_features, hidden_features, out_features = 129, 512, 512

    fc1 = nn.Linear(
        in_features, hidden_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        fc1,
        torch.randint(
            -8,
            8,
            (hidden_features, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.linspace(
            0.005,
            0.02,
            hidden_features,
            device="cuda",
            dtype=torch.float16,
        ),
        input_threshold,
    )
    fc2 = nn.Linear(
        hidden_features, out_features, bias=False, device="cuda"
    )
    _attach_w4_metadata(
        fc2,
        torch.randint(
            -8,
            8,
            (out_features, hidden_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        torch.linspace(
            0.01,
            0.03,
            out_features,
            device="cuda",
            dtype=torch.float16,
        ),
        hidden_threshold,
    )

    runtime = _runtime(fused=True)
    runtime.asynct_bias_allocation_fp32_fc1 = True
    input_producer = "snn.blocks.0.norm2.1"
    fc1_name = "snn.blocks.0.mlp.fc1"
    output_producer = "snn.blocks.0.mlp.act.1"
    fc2_name = "snn.blocks.0.mlp.fc2.0"
    step_biases = (
        torch.linspace(
            -0.1,
            0.1,
            hidden_features,
            device="cuda",
            dtype=torch.float16,
        ),
        torch.linspace(
            0.2,
            -0.2,
            hidden_features,
            device="cuda",
            dtype=torch.float16,
        ),
    )

    for timestep, step_bias in enumerate(step_biases):
        input_delta = torch.randn(
            (1, 197, in_features),
            generator=generator,
        ).cuda()
        input_token = runtime.native_stbif_step(
            input_producer,
            input_delta,
            threshold=input_threshold,
            qmin=-2,
            qmax=2,
        ).half()
        hidden_token = runtime.native_w4_fc1_stbif_step(
            fc1_name,
            fc1,
            input_token,
            step_bias,
            timestep=timestep,
            output_name=output_producer,
            threshold=hidden_threshold,
            qmin=0,
            qmax=2,
        )
        runtime.linear(
            fc2_name,
            fc2,
            hidden_token,
            None,
            timestep=timestep,
        )

    bias_cache = runtime._native_stbif_slots[output_producer][
        "epilogue_bias_cache"
    ]
    assert set(bias_cache) == {0, 1}
    for timestep, expected in enumerate(step_biases):
        cached = bias_cache[timestep][1]
        assert cached.dtype == torch.float32
        assert torch.equal(cached, expected.float())
    assert not torch.equal(bias_cache[0][1], bias_cache[1][1])
