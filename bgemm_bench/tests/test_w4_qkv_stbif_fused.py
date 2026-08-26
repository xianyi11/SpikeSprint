from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
W4_CHECKPOINT = (
    REPO_ROOT
    / "bgemm_bench"
    / "results"
    / "snn_eval"
    / "w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


@pytest.fixture(scope="module")
def native_modules():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    major, _minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("native b1 mma.sync requires compute capability 8.0+")
    native_aw = importlib.import_module("bgemm_bench.torch_extension")
    native_qkv = importlib.import_module(
        "bgemm_bench.torch_extension.native_qkv_stbif"
    )
    native_aw.load_native_extension()
    native_qkv.load_native_qkv_stbif_extension()
    return native_aw, native_qkv


def _checkpoint_qkv(native_qkv):
    if not W4_CHECKPOINT.exists():
        pytest.skip(f"missing W4 checkpoint: {W4_CHECKPOINT}")
    bundle = torch.load(W4_CHECKPOINT, map_location="cpu", weights_only=True)
    quantized = bundle["weights"]["blocks.0.attn.qkv"]
    route_names = (
        "blocks.0.attn.quan_q",
        "blocks.0.attn.quan_k",
        "blocks.0.attn.quan_v",
    )
    routes = tuple(bundle["activation_quantizers"][name] for name in route_names)
    config = native_qkv.make_qkv_stbif_config(
        tuple(float(route["threshold"]) for route in routes),
        maxima=tuple(int(route["qmax"]) for route in routes),
        minima=tuple(int(route["qmin"]) for route in routes),
    )
    return {
        "qweight": quantized["qweight"].cuda(),
        "weight_scale": quantized["scale"].cuda(),
        "bias": bundle["float_state"]["blocks.0.attn.qkv.bias"].cuda(),
        "input_scale": float(
            bundle["activation_quantizers"]["blocks.0.norm1.1"]["threshold"]
        ),
        "config": config,
    }


def _make_state(native_qkv, config):
    return native_qkv.empty_qkv_stbif_state(
        1, 12, 197, 64, config, device="cuda"
    )


def test_w4_qkv_stbif_real_checkpoint_t1_t4_is_bitwise_exact(native_modules):
    native_aw, native_qkv = native_modules
    tensors = _checkpoint_qkv(native_qkv)
    assert tuple(tensors["qweight"].shape) == (2304, 768)
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    generator = torch.Generator().manual_seed(4201)
    inputs = [
        torch.randint(-1, 2, (1, 197, 768), generator=generator).cuda().float()
        * tensors["input_scale"]
        for _ in range(4)
    ]
    packed_inputs = [
        native_aw.pack_a2(value, tensors["input_scale"], validate=False)
        for value in inputs
    ]
    reference_state = _make_state(native_qkv, tensors["config"])
    fused_state = _make_state(native_qkv, tensors["config"])
    pointers = (
        fused_state.voltage.data_ptr(),
        fused_state.tracer.data_ptr(),
        fused_state.code_bundle.data_ptr(),
        fused_state.cumulative_bundle.data_ptr(),
    )
    fused_state.voltage.fill_(float("nan"))
    fused_state.tracer.fill_(-17)
    fused_state.code_bundle.fill_(91)
    fused_state.cumulative_bundle.fill_(-101)
    fused_state.timestep = 0
    negative_codes = 0

    for timestep, packed_input in enumerate(packed_inputs):
        step_bias = tensors["bias"] / 2.0 if timestep < 2 else None
        dense_qkv = native_aw.w4a2_linear_packed(
            packed_input,
            packed_weight,
            tensors["weight_scale"],
            bias=step_bias,
            validate_packed=False,
        )
        reference = native_qkv.qkv_stbif_step_(dense_qkv, reference_state)
        actual = native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            tensors["weight_scale"],
            fused_state,
            bias=step_bias,
            validate_packed=False,
        )

        assert fused_state.timestep == timestep + 1
        assert torch.equal(fused_state.voltage, reference_state.voltage)
        assert torch.equal(fused_state.tracer, reference_state.tracer)
        assert torch.equal(actual.code_bundle, reference.code_bundle)
        assert torch.equal(
            actual.cumulative_bundle, reference.cumulative_bundle
        )
        assert not bool(
            actual.cumulative_bundle[:, :, 197:].count_nonzero().item()
        )
        negative_codes += int((actual.code_bundle < 0).sum().item())

    assert negative_codes > 0
    assert pointers == (
        fused_state.voltage.data_ptr(),
        fused_state.tracer.data_ptr(),
        fused_state.code_bundle.data_ptr(),
        fused_state.cumulative_bundle.data_ptr(),
    )


def test_w4_qkv_stbif_cuda_graph_reuses_fixed_addresses(native_modules):
    native_aw, native_qkv = native_modules
    tensors = _checkpoint_qkv(native_qkv)
    generator = torch.Generator().manual_seed(4409)
    input_delta = (
        torch.randint(-1, 2, (1, 197, 768), generator=generator).cuda().float()
        * tensors["input_scale"]
    )
    activation = native_aw.pack_a2(
        input_delta, tensors["input_scale"], validate=False
    )
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    bias = (tensors["bias"] / 2.0).contiguous()
    state = _make_state(native_qkv, tensors["config"])
    state.timestep = 1
    initial_voltage = torch.rand_like(state.voltage)
    initial_tracer = torch.randint(
        -2, 3, state.tracer.shape, device="cuda", dtype=torch.int8
    )
    state.voltage.copy_(initial_voltage)
    state.tracer.copy_(initial_tracer)
    state.code_bundle.fill_(91)
    state.cumulative_bundle.zero_()
    pointers = (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        state.code_bundle.data_ptr(),
        state.cumulative_bundle.data_ptr(),
    )

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        native_qkv.w4a2_qkv_stbif_step_(
            activation,
            packed_weight,
            tensors["weight_scale"],
            state,
            bias=bias,
            validate_packed=False,
        )

    reference_state = _make_state(native_qkv, tensors["config"])
    reference_state.voltage.copy_(initial_voltage)
    reference_state.tracer.copy_(initial_tracer)
    reference_state.code_bundle.fill_(91)
    reference_state.cumulative_bundle.zero_()
    reference_state.timestep = 1
    reference = native_qkv.w4a2_qkv_stbif_step_(
        activation,
        packed_weight,
        tensors["weight_scale"],
        reference_state,
        bias=bias,
        validate_packed=False,
    )

    state.voltage.copy_(initial_voltage)
    state.tracer.copy_(initial_tracer)
    state.code_bundle.fill_(91)
    state.cumulative_bundle.zero_()
    graph.replay()
    torch.cuda.synchronize()

    assert pointers == (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        state.code_bundle.data_ptr(),
        state.cumulative_bundle.data_ptr(),
    )
    assert torch.equal(state.voltage, reference_state.voltage)
    assert torch.equal(state.tracer, reference_state.tracer)
    assert torch.equal(state.code_bundle, reference.code_bundle)
    assert torch.equal(state.cumulative_bundle, reference.cumulative_bundle)


def test_s752_fp16_qkv_fusion_t1_t8_matches_s75_and_elides_aux(
    native_modules, monkeypatch
):
    native_aw, native_qkv = native_modules
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_4_TRANSPOSE_ALIAS", "1")
    monkeypatch.setenv("BGEMM_S7_4_QKV_TRANSPOSE_MODE", "2cta")
    monkeypatch.setenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE", "1")
    monkeypatch.setenv("BGEMM_S7_5_ORDINARY_A_REUSE", "1")
    tensors = _checkpoint_qkv(native_qkv)
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    weight_scale = tensors["weight_scale"].half()
    bias = tensors["bias"].half()
    generator = torch.Generator().manual_seed(7521)
    inputs = [
        torch.randint(-1, 2, (1, 197, 768), generator=generator).cuda().float()
        * tensors["input_scale"]
        for _ in range(8)
    ]
    packed_inputs = [
        native_aw.pack_a2(value, tensors["input_scale"], validate=False)
        for value in inputs
    ]
    reference_state = _make_state(native_qkv, tensors["config"])
    fused_state = _make_state(native_qkv, tensors["config"])
    assert reference_state.voltage.dtype == torch.float16
    for state in (reference_state, fused_state):
        state.voltage.fill_(13.0)
        state.cumulative_bundle.fill_(73)
    fused_state.code_bundle.fill_(91)
    fused_state.tracer.fill_(-17)

    for timestep, packed_input in enumerate(packed_inputs):
        step_bias = bias / 2 if timestep < 2 else None
        dense_qkv = native_aw.w4a2_linear_packed(
            packed_input,
            packed_weight,
            weight_scale,
            bias=step_bias,
            validate_packed=False,
        )
        native_qkv.qkv_stbif_step_(
            dense_qkv, reference_state, emit_aux=False
        )
        native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            weight_scale,
            fused_state,
            bias=step_bias,
            validate_packed=False,
            emit_aux=False,
        )

        assert torch.equal(fused_state.voltage, reference_state.voltage)
        assert torch.equal(
            fused_state.cumulative_bundle,
            reference_state.cumulative_bundle,
        )
        assert not bool(
            fused_state.cumulative_bundle[:, :, 197:].count_nonzero().item()
        )
        assert bool(torch.all(fused_state.code_bundle == 91).item())
        assert bool(torch.all(fused_state.tracer == -17).item())


def _configure_s10_qkv_test(monkeypatch) -> None:
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_4_TRANSPOSE_ALIAS", "1")
    monkeypatch.setenv("BGEMM_S7_4_QKV_TRANSPOSE_MODE", "2cta")
    monkeypatch.setenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE", "1")
    monkeypatch.setenv("BGEMM_S7_5_ORDINARY_A_REUSE", "1")


def _s10_qkv_inputs(native_aw, tensors, *, timesteps: int):
    generator = torch.Generator().manual_seed(10_752)
    values = [
        torch.randint(
            -1,
            2,
            (1, 197, 768),
            generator=generator,
            dtype=torch.int8,
        ).to(device="cuda", dtype=torch.float32)
        * tensors["input_scale"]
        for _ in range(timesteps)
    ]
    return [
        native_aw.pack_a2(value, tensors["input_scale"], validate=False)
        for value in values
    ]


def _poison_qkv_state(state) -> tuple[int, int, int, int]:
    state.voltage.fill_(13.0)
    state.cumulative_bundle.fill_(73)
    state.tracer.fill_(-17)
    state.code_bundle.fill_(91)
    state.timestep = 0
    return (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        state.code_bundle.data_ptr(),
        state.cumulative_bundle.data_ptr(),
    )


def test_s10_qkv_tail_t1_t8_matches_s753_with_aux_elided(
    native_modules, monkeypatch
):
    native_aw, native_qkv = native_modules
    _configure_s10_qkv_test(monkeypatch)
    tensors = _checkpoint_qkv(native_qkv)
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    weight_scale = tensors["weight_scale"].half()
    bias = tensors["bias"].half()
    packed_inputs = _s10_qkv_inputs(native_aw, tensors, timesteps=8)
    baseline_state = _make_state(native_qkv, tensors["config"])
    s10_state = _make_state(native_qkv, tensors["config"])
    baseline_pointers = _poison_qkv_state(baseline_state)
    s10_pointers = _poison_qkv_state(s10_state)

    for timestep, packed_input in enumerate(packed_inputs):
        step_bias = bias / 2 if timestep < 2 else None
        monkeypatch.setenv("BGEMM_S10_QKV_TAIL", "0")
        baseline = native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            weight_scale,
            baseline_state,
            bias=step_bias,
            validate_packed=False,
            emit_aux=False,
        )
        monkeypatch.setenv("BGEMM_S10_QKV_TAIL", "1")
        actual = native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            weight_scale,
            s10_state,
            bias=step_bias,
            validate_packed=False,
            emit_aux=False,
        )

        assert baseline_state.timestep == s10_state.timestep == timestep + 1
        assert torch.equal(s10_state.voltage, baseline_state.voltage)
        assert torch.equal(
            actual.cumulative_bundle, baseline.cumulative_bundle
        )
        assert torch.equal(
            s10_state.cumulative_bundle, baseline_state.cumulative_bundle
        )
        assert not bool(
            s10_state.cumulative_bundle[:, :, 197:].count_nonzero().item()
        )
        for state in (baseline_state, s10_state):
            assert bool(torch.all(state.code_bundle == 91).item())
            assert bool(torch.all(state.tracer == -17).item())

    assert baseline_pointers == (
        baseline_state.voltage.data_ptr(),
        baseline_state.tracer.data_ptr(),
        baseline_state.code_bundle.data_ptr(),
        baseline_state.cumulative_bundle.data_ptr(),
    )
    assert s10_pointers == (
        s10_state.voltage.data_ptr(),
        s10_state.tracer.data_ptr(),
        s10_state.code_bundle.data_ptr(),
        s10_state.cumulative_bundle.data_ptr(),
    )


def test_s10_qkv_tail_emit_aux_true_remains_compatible(
    native_modules, monkeypatch
):
    native_aw, native_qkv = native_modules
    _configure_s10_qkv_test(monkeypatch)
    tensors = _checkpoint_qkv(native_qkv)
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    weight_scale = tensors["weight_scale"].half()
    bias = tensors["bias"].half()
    packed_inputs = _s10_qkv_inputs(native_aw, tensors, timesteps=4)
    baseline_state = _make_state(native_qkv, tensors["config"])
    s10_state = _make_state(native_qkv, tensors["config"])
    _poison_qkv_state(baseline_state)
    _poison_qkv_state(s10_state)

    for timestep, packed_input in enumerate(packed_inputs):
        step_bias = bias / 2 if timestep < 2 else None
        monkeypatch.setenv("BGEMM_S10_QKV_TAIL", "0")
        baseline = native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            weight_scale,
            baseline_state,
            bias=step_bias,
            validate_packed=False,
            emit_aux=True,
        )
        monkeypatch.setenv("BGEMM_S10_QKV_TAIL", "1")
        actual = native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            weight_scale,
            s10_state,
            bias=step_bias,
            validate_packed=False,
            emit_aux=True,
        )

        assert torch.equal(s10_state.voltage, baseline_state.voltage)
        assert torch.equal(s10_state.tracer, baseline_state.tracer)
        assert torch.equal(actual.code_bundle, baseline.code_bundle)
        assert torch.equal(
            actual.cumulative_bundle, baseline.cumulative_bundle
        )
        assert not bool(
            actual.cumulative_bundle[:, :, 197:].count_nonzero().item()
        )


def test_s10_qkv_tail_rejects_misaligned_voltage(
    native_modules, monkeypatch
):
    native_aw, native_qkv = native_modules
    _configure_s10_qkv_test(monkeypatch)
    tensors = _checkpoint_qkv(native_qkv)
    activation = _s10_qkv_inputs(native_aw, tensors, timesteps=1)[0]
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    state = _make_state(native_qkv, tensors["config"])
    storage = torch.empty(
        state.voltage.numel() + 1,
        device=state.voltage.device,
        dtype=state.voltage.dtype,
    )
    state.voltage = storage[1:].view_as(state.voltage)
    assert state.voltage.is_contiguous()
    assert state.voltage.data_ptr() % 8 != 0

    with pytest.raises(RuntimeError, match="8-byte aligned"):
        native_qkv.w4a2_qkv_stbif_step_(
            activation,
            packed_weight,
            tensors["weight_scale"].half(),
            state,
            bias=tensors["bias"].half() / 2,
            validate_packed=False,
            emit_aux=False,
            s10_qkv_tail=True,
        )


def _signed_s4_pack_last_dim(values: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.int16).bitwise_and(0xF)
    return (
        values[..., 0::2] | values[..., 1::2].bitwise_left_shift(4)
    ).to(torch.uint8)


def test_s103_qkv_tail_directly_produces_packed_s4_state(
    native_modules, monkeypatch
):
    native_aw, native_qkv = native_modules
    _configure_s10_qkv_test(monkeypatch)
    monkeypatch.setenv("BGEMM_S10_FUSED_STBIF_VEC4", "1")
    monkeypatch.setenv("BGEMM_S10_3_AA_INT4", "1")
    tensors = _checkpoint_qkv(native_qkv)
    packed_weight = native_aw.pack_w4(tensors["qweight"], validate=False)
    weight_scale = tensors["weight_scale"].half()
    bias = tensors["bias"].half()
    packed_inputs = _s10_qkv_inputs(native_aw, tensors, timesteps=2)
    state = _make_state(native_qkv, tensors["config"])
    assert state.cumulative_qk_s4.shape == (2, 12, 208, 32)
    assert state.cumulative_v_s4_t.shape == (12, 64, 128)
    state.cumulative_qk_s4.fill_(0xA5)
    state.cumulative_v_s4_t.fill_(0x5A)

    for timestep, packed_input in enumerate(packed_inputs):
        native_qkv.w4a2_qkv_stbif_step_(
            packed_input,
            packed_weight,
            weight_scale,
            state,
            bias=bias / 2 if timestep < 2 else None,
            validate_packed=False,
            emit_aux=False,
            s10_qkv_tail=True,
            s10_3_aa_int4=True,
        )

        expected_qk = _signed_s4_pack_last_dim(state.cumulative_bundle[:2])
        observed_k = (
            state.cumulative_qk_s4[1]
            .view(12, 26, 2, 8, 4, 4)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(12, 208, 32)
        )
        assert torch.equal(state.cumulative_qk_s4[0], expected_qk[0])
        assert torch.equal(observed_k, expected_qk[1])

        v_padded = torch.zeros(
            (12, 256, 64), device="cuda", dtype=torch.int8
        )
        v_padded[:, :197].copy_(state.cumulative_bundle[2, :, :197])
        expected_v_t = _signed_s4_pack_last_dim(
            v_padded.transpose(1, 2).contiguous()
        )
        observed_v_t = (
            state.cumulative_v_s4_t.view(12, 8, 4, 2, 8, 16)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(12, 64, 128)
        )
        assert torch.equal(observed_v_t, expected_v_t)
        assert not bool(
            state.cumulative_qk_s4[0, :, 197:].count_nonzero()
        )
        assert not bool(observed_k[:, 197:].count_nonzero())
        assert not bool(observed_v_t[:, :, 99:].count_nonzero())


def test_s103_qkv_rejects_out_of_s4_bounds(
    native_modules, monkeypatch
):
    _native_aw, native_qkv = native_modules
    _configure_s10_qkv_test(monkeypatch)
    monkeypatch.setenv("BGEMM_S10_3_AA_INT4", "1")
    config = native_qkv.make_qkv_stbif_config(
        (0.5, 0.5, 0.5), maxima=(8, 2, 2), minima=(-2, -2, -2)
    )
    with pytest.raises(ValueError, match=r"\[-8,7\]"):
        native_qkv.empty_qkv_stbif_state(
            1, 12, 197, 64, config, device="cuda"
        )
