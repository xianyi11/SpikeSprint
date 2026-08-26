from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from bgemm_bench.torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    STBIFState,
    assert_zero_bias_channel_contract,
    inspect_zero_bias_channel_contract,
    load_stbif_pack_extension,
    stbif_pack_step,
)


@pytest.fixture(scope="module", autouse=True)
def require_extension():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    try:
        load_stbif_pack_extension()
    except Exception as exc:  # pragma: no cover - toolchain dependent
        pytest.skip(f"ST-BIF producer extension is unavailable: {exc}")


def _reference_step(
    input_delta: torch.Tensor,
    voltage: torch.Tensor,
    tracer: torch.Tensor,
    threshold: float,
    qmin: int,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    accumulated = voltage + input_delta / threshold
    positive = (accumulated >= 1.0) & (tracer < qmax)
    negative = (accumulated < 0.0) & (tracer > qmin)
    code = torch.where(
        positive,
        torch.ones_like(accumulated),
        torch.where(negative, -torch.ones_like(accumulated), torch.zeros_like(accumulated)),
    )
    return code * threshold, accumulated - code, tracer + code


def _assert_tracer_matches(
    actual: torch.Tensor, expected_float: torch.Tensor
) -> None:
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual,
        expected_float,
        rtol=0.0,
        atol=0.0,
    )


def _fragment_offset(row: int, word: int) -> int:
    tile_m = row >> 4
    row_in_tile = row & 15
    group = row_in_tile & 7
    half = row_in_tile >> 3
    k_step = word >> 3
    word_in_step = word & 7
    thread_in_group = word_in_step & 3
    high = word_in_step >> 2
    return (
        (((tile_m * 2 + k_step) * 32) + (group * 4 + thread_in_group)) * 4
        + half
        + 2 * high
    )


def _decode_plane(
    packed: torch.Tensor, rows: int, columns: int
) -> torch.Tensor:
    padded_rows = math.ceil(rows / 128) * 128
    padded_columns = math.ceil(columns / 512) * 512
    coarse_k_tiles = padded_columns // 512
    host = packed.cpu()
    decoded = torch.zeros((padded_rows, padded_columns), dtype=torch.bool)
    for row in range(padded_rows):
        for word in range(padded_columns // 32):
            block = (row >> 7) * coarse_k_tiles + (word >> 4)
            offset = block * (128 * 16) + _fragment_offset(row & 127, word & 15)
            value = int(host[offset])
            for lane in range(32):
                decoded[row, word * 32 + lane] = bool((value >> lane) & 1)
    return decoded


def _expected_fine_flags(decoded: torch.Tensor) -> torch.Tensor:
    fine_rows = decoded.shape[0] // 16
    fine_columns = decoded.shape[1] // 256
    return torch.stack(
        [
            decoded[
                fine_row * 16 : (fine_row + 1) * 16,
                fine_column * 256 : (fine_column + 1) * 256,
            ].any()
            for fine_row in range(fine_rows)
            for fine_column in range(fine_columns)
        ]
    ).reshape(fine_rows, fine_columns).to(torch.uint8)


def _assert_packed_matches_spike(
    result,
    expected_spike: torch.Tensor,
    output_layout: str,
) -> None:
    if output_layout == "heads_to_channels":
        batch, heads, tokens, head_dim = expected_spike.shape
        downstream = expected_spike.transpose(1, 2).reshape(
            batch, tokens, heads * head_dim
        )
    else:
        downstream = expected_spike
    rows = downstream.numel() // downstream.shape[-1]
    columns = downstream.shape[-1]
    positive = _decode_plane(result.packed.positive, rows, columns)
    negative = _decode_plane(result.packed.negative, rows, columns)
    codes = downstream.reshape(rows, columns).cpu()
    torch.testing.assert_close(positive[:rows, :columns], codes > 0)
    torch.testing.assert_close(negative[:rows, :columns], codes < 0)
    assert not positive[rows:].any()
    assert not negative[rows:].any()
    assert not positive[:, columns:].any()
    assert not negative[:, columns:].any()
    expected_positive_fine = _expected_fine_flags(positive)
    expected_negative_fine = _expected_fine_flags(negative)
    torch.testing.assert_close(
        result.packed.positive_fine_flags.cpu(), expected_positive_fine
    )
    torch.testing.assert_close(
        result.packed.negative_fine_flags.cpu(), expected_negative_fine
    )
    torch.testing.assert_close(
        result.packed.fine_flags.cpu(),
        expected_positive_fine | expected_negative_fine,
    )


def test_state_allocates_fp32_tracer_and_rejects_wrong_dtype():
    input_delta = torch.zeros((1, 3), device="cuda")
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)
    assert state.voltage.dtype == torch.float32
    assert state.tracer.dtype == torch.float32
    assert state.tracer.element_size() == 4

    int8_state = STBIFState(
        voltage=torch.empty_like(input_delta),
        tracer=torch.empty_like(input_delta, dtype=torch.int8),
    )
    with pytest.raises(TypeError, match="tracer must be contiguous CUDA float32"):
        stbif_pack_step(
            input_delta,
            int8_state,
            threshold=1.0,
            qmin=-2,
            qmax=2,
            workspace=workspace,
        )


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
@pytest.mark.parametrize(
    ("shape", "output_layout"),
    [
        ((1, 17, 73), "identity"),
        ((1, 3, 5, 7), "heads_to_channels"),
    ],
)
def test_fp16_int8_state_matches_qkv_stbif_semantics_across_steps(
    shape, output_layout, qmin, qmax
):
    generator = torch.Generator(device="cuda").manual_seed(
        1701 + shape[-1] + qmin
    )
    threshold = 0.375
    inverse_threshold = torch.tensor(
        1.0 / threshold, dtype=torch.float16, device="cuda"
    )
    inputs = [
        torch.randn(shape, generator=generator, device="cuda").to(
            torch.float16
        )
        * 0.25
        for _ in range(8)
    ]
    state = STBIFState.create(inputs[0], tracer_dtype=torch.int8)
    state.voltage.fill_(37.0)
    state.tracer.fill_(127)
    workspace = STBIFPackWorkspace.create(
        inputs[0], output_layout=output_layout
    )
    reference_voltage = torch.full_like(inputs[0], 0.5)
    reference_tracer = torch.zeros_like(inputs[0], dtype=torch.int8)

    for input_delta in inputs:
        accumulated = torch.addcmul(
            reference_voltage, input_delta, inverse_threshold
        )
        positive = (accumulated >= 1.0) & (reference_tracer < qmax)
        negative = (accumulated < 0.0) & (reference_tracer > qmin)
        reference_code = positive.to(torch.int8) - negative.to(torch.int8)
        reference_voltage = accumulated - reference_code.to(torch.float16)
        reference_tracer = reference_tracer + reference_code
        expected_spike = reference_code.to(torch.float16) * threshold

        result = stbif_pack_step(
            input_delta,
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
        )
        assert torch.equal(result.spike, expected_spike)
        assert torch.equal(state.voltage, reference_voltage)
        assert torch.equal(state.tracer, reference_tracer)
        _assert_packed_matches_spike(result, expected_spike, output_layout)


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
@pytest.mark.parametrize(
    ("shape", "output_layout"),
    [
        ((1, 17, 73), "identity"),
        ((1, 3, 5, 7), "heads_to_channels"),
    ],
)
def test_int8_tracer_is_strictly_exact_across_sequential_steps(
    shape, output_layout, qmin, qmax
):
    generator = torch.Generator(device="cuda").manual_seed(
        701 + shape[-1] + qmin
    )
    inputs = [
        torch.randint(
            -4,
            5,
            shape,
            generator=generator,
            dtype=torch.int32,
            device="cuda",
        ).to(torch.float32)
        * 0.25
        for _ in range(4)
    ]
    state = STBIFState.create(inputs[0])
    state.voltage.fill_(37.0)
    state.tracer.fill_(127)
    workspace = STBIFPackWorkspace.create(
        inputs[0], output_layout=output_layout
    )
    reference_voltage = torch.full_like(inputs[0], 0.5)
    reference_tracer = torch.zeros_like(inputs[0])

    for input_delta in inputs:
        expected_spike, reference_voltage, reference_tracer = _reference_step(
            input_delta,
            reference_voltage,
            reference_tracer,
            1.0,
            qmin,
            qmax,
        )
        result = stbif_pack_step(
            input_delta,
            state,
            threshold=1.0,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
        )
        assert torch.equal(result.spike, expected_spike)
        assert torch.equal(state.voltage, reference_voltage)
        _assert_tracer_matches(state.tracer, reference_tracer)
        _assert_packed_matches_spike(result, expected_spike, output_layout)


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
@pytest.mark.parametrize(
    ("shape", "output_layout"),
    [
        ((1, 17, 73), "identity"),
        ((1, 3, 5, 7), "heads_to_channels"),
    ],
)
def test_int8_tracer_t0_overwrite_is_cuda_graph_reusable(
    shape, output_layout, qmin, qmax
):
    generator = torch.Generator(device="cuda").manual_seed(
        809 + shape[-1] + qmin
    )
    input_delta = (
        torch.randint(
            -4,
            5,
            shape,
            generator=generator,
            dtype=torch.int32,
            device="cuda",
        ).to(torch.float32)
        * 0.25
    )
    expected_state = STBIFState.create(input_delta)
    expected_workspace = STBIFPackWorkspace.create(
        input_delta, output_layout=output_layout
    )
    expected = stbif_pack_step(
        input_delta,
        expected_state,
        threshold=1.0,
        qmin=qmin,
        qmax=qmax,
        workspace=expected_workspace,
    )
    expected_tensors = tuple(
        tensor.clone()
        for tensor in (
            expected.spike,
            expected.packed.positive,
            expected.packed.negative,
            expected.packed.fine_flags,
            expected.packed.positive_fine_flags,
            expected.packed.negative_fine_flags,
            expected_state.voltage,
            expected_state.tracer,
        )
    )

    state = STBIFState.create(input_delta)
    state.voltage.fill_(float("nan"))
    state.tracer.fill_(127)
    workspace = STBIFPackWorkspace.create(
        input_delta, output_layout=output_layout
    )
    pointers = (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        workspace.spike.data_ptr(),
        workspace.positive.data_ptr(),
        workspace.negative.data_ptr(),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = stbif_pack_step(
            input_delta,
            state,
            threshold=1.0,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
        )

    for poison in (-128, 127):
        state.voltage.fill_(float("nan"))
        state.tracer.fill_(poison)
        graph.replay()
        torch.cuda.synchronize()
        actual_tensors = (
            captured.spike,
            captured.packed.positive,
            captured.packed.negative,
            captured.packed.fine_flags,
            captured.packed.positive_fine_flags,
            captured.packed.negative_fine_flags,
            state.voltage,
            state.tracer,
        )
        for actual, expected_tensor in zip(actual_tensors, expected_tensors):
            assert torch.equal(actual, expected_tensor)
        assert pointers == (
            state.voltage.data_ptr(),
            state.tracer.data_ptr(),
            workspace.spike.data_ptr(),
            workspace.positive.data_ptr(),
            workspace.negative.data_ptr(),
        )


@pytest.mark.parametrize(
    ("shape", "threshold", "qmin", "qmax"),
    [
        ((2, 3), 1.0, 0, 2),
        ((1, 17, 73), 0.16254867613315582, -2, 2),
        ((1, 197, 768), 0.41056740283966064, -2, 2),
        ((1, 197, 3072), 0.0903125, 0, 5),
    ],
)
def test_matches_reference_and_fragment_layout(shape, threshold, qmin, qmax):
    generator = torch.Generator(device="cuda").manual_seed(17 + shape[-1])
    inputs = [
        torch.randn(shape, generator=generator, device="cuda") * threshold * scale
        for scale in (0.8, 0.5, 1.2, 0.25)
    ]
    state = STBIFState.create(inputs[0])
    workspace = STBIFPackWorkspace.create(inputs[0])
    reference_voltage = torch.full_like(inputs[0], 0.5)
    reference_tracer = torch.zeros_like(inputs[0])

    for input_delta in inputs:
        expected_spike, reference_voltage, reference_tracer = _reference_step(
            input_delta,
            reference_voltage,
            reference_tracer,
            threshold,
            qmin,
            qmax,
        )
        result = stbif_pack_step(
            input_delta,
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
        )
        torch.testing.assert_close(result.spike, expected_spike, rtol=0.0, atol=1e-6)
        torch.testing.assert_close(state.voltage, reference_voltage, rtol=0.0, atol=1e-6)
        _assert_tracer_matches(state.tracer, reference_tracer)

        rows = expected_spike.numel() // shape[-1]
        positive = _decode_plane(result.packed.positive, rows, shape[-1])
        negative = _decode_plane(result.packed.negative, rows, shape[-1])
        expected_codes = expected_spike.reshape(rows, shape[-1]) / threshold
        torch.testing.assert_close(
            positive[:rows, : shape[-1]], expected_codes.cpu() > 0
        )
        torch.testing.assert_close(
            negative[:rows, : shape[-1]], expected_codes.cpu() < 0
        )
        assert not positive[rows:].any()
        assert not negative[rows:].any()
        assert not positive[:, shape[-1] :].any()
        assert not negative[:, shape[-1] :].any()

    assert state.current_step == len(inputs)


def test_asymmetric_quantizer_keeps_negative_correction_plane():
    first = torch.tensor([[0.6]], device="cuda")
    correction = torch.tensor([[-0.2]], device="cuda")
    state = STBIFState.create(first)
    workspace = STBIFPackWorkspace.create(first)
    positive = stbif_pack_step(
        first,
        state,
        threshold=1.0,
        qmin=0,
        qmax=5,
        workspace=workspace,
    )
    assert positive.spike.item() == 1.0
    corrected = stbif_pack_step(
        correction,
        state,
        threshold=1.0,
        qmin=0,
        qmax=5,
        workspace=workspace,
    )
    assert corrected.spike.item() == -1.0
    assert not _decode_plane(corrected.packed.positive, 1, 1)[0, 0]
    assert _decode_plane(corrected.packed.negative, 1, 1)[0, 0]
    assert state.tracer.item() == 0.0


def test_heads_to_channels_layout_packs_the_projection_input_directly():
    shape = (1, 3, 5, 7)
    input_delta = torch.linspace(-1.2, 1.2, math.prod(shape), device="cuda").reshape(shape)
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(
        input_delta, output_layout="heads_to_channels"
    )
    expected_spike, expected_voltage, expected_tracer = _reference_step(
        input_delta,
        torch.full_like(input_delta, 0.5),
        torch.zeros_like(input_delta),
        1.0,
        -2,
        2,
    )
    result = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=-2,
        qmax=2,
        workspace=workspace,
    )
    torch.testing.assert_close(result.spike, expected_spike)
    torch.testing.assert_close(state.voltage, expected_voltage)
    _assert_tracer_matches(state.tracer, expected_tracer)
    downstream = expected_spike.transpose(1, 2).reshape(1, 5, 21)
    positive = _decode_plane(result.packed.positive, 5, 21)
    negative = _decode_plane(result.packed.negative, 5, 21)
    torch.testing.assert_close(positive[:5, :21], downstream.reshape(5, 21).cpu() > 0)
    torch.testing.assert_close(negative[:5, :21], downstream.reshape(5, 21).cpu() < 0)
    assert result.packed.input_shape == (1, 5, 21)
    assert result.packed.in_features == 21


def test_heads_to_channels_reads_noncontiguous_sparse_av_view_without_copy():
    storage = torch.linspace(
        -1.2, 1.2, 1 * 3 * 7 * 5, device="cuda"
    ).reshape(1, 3, 7, 5)
    input_delta = storage.transpose(-2, -1)
    assert input_delta.shape == (1, 3, 5, 7)
    assert not input_delta.is_contiguous()
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(
        input_delta, output_layout="heads_to_channels"
    )
    assert state.voltage.is_contiguous()
    assert state.tracer.is_contiguous()
    expected_spike, expected_voltage, expected_tracer = _reference_step(
        input_delta,
        torch.full_like(input_delta, 0.5),
        torch.zeros_like(input_delta),
        1.0,
        -2,
        2,
    )
    result = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=-2,
        qmax=2,
        workspace=workspace,
        emit_dense=False,
        emit_fine=False,
        build_coarse=False,
    )
    torch.testing.assert_close(state.voltage, expected_voltage)
    _assert_tracer_matches(state.tracer, expected_tracer)
    downstream = expected_spike.transpose(1, 2).reshape(1, 5, 21)
    positive = _decode_plane(result.packed.positive, 5, 21)
    negative = _decode_plane(result.packed.negative, 5, 21)
    torch.testing.assert_close(positive[:5, :21], downstream.reshape(5, 21).cpu() > 0)
    torch.testing.assert_close(negative[:5, :21], downstream.reshape(5, 21).cpu() < 0)


def test_fine_coarse_and_sign_occupancy_are_exact():
    input_delta = torch.full((1, 130, 530), -0.5, device="cuda")
    input_delta[:, :16, :256] = 0.6
    input_delta[:, 128:, 512:] = 0.6
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)
    result = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=0,
        qmax=5,
        workspace=workspace,
    )
    expected_positive = torch.zeros((16, 4), dtype=torch.uint8, device="cuda")
    expected_positive[0, 0] = 1
    expected_positive[8, 2] = 1
    expected_negative = torch.zeros_like(expected_positive)
    torch.testing.assert_close(result.packed.positive_fine_flags, expected_positive)
    torch.testing.assert_close(result.packed.negative_fine_flags, expected_negative)
    torch.testing.assert_close(result.packed.fine_flags, expected_positive)
    torch.testing.assert_close(
        result.packed.coarse_flags,
        torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8, device="cuda"),
    )
    torch.testing.assert_close(
        result.packed.tile_count,
        torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(
        result.packed.tile_list,
        torch.tensor([[0, -1], [1, -1]], dtype=torch.int32, device="cuda"),
    )


def test_reused_workspace_is_allocation_free_at_the_api_boundary():
    input_delta = torch.randn((1, 197, 768), device="cuda")
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)
    pointers = tuple(
        tensor.data_ptr()
        for tensor in (
            workspace.spike,
            workspace.positive,
            workspace.negative,
            workspace.fine_flags,
            workspace.coarse_flags,
            workspace.tile_list,
            workspace.tile_count,
        )
    )
    for _ in range(3):
        stbif_pack_step(
            input_delta,
            state,
            threshold=1.0,
            qmin=-2,
            qmax=2,
            workspace=workspace,
        )
    assert pointers == tuple(
        tensor.data_ptr()
        for tensor in (
            workspace.spike,
            workspace.positive,
            workspace.negative,
            workspace.fine_flags,
            workspace.coarse_flags,
            workspace.tile_list,
            workspace.tile_count,
        )
    )


def test_one_launch_hot_path_elides_dense_and_optional_metadata_writes():
    input_delta = torch.tensor([[0.6, -0.6] * 17], device="cuda")
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)
    workspace.spike.fill_(7.0)
    workspace.fine_flags.fill_(9)
    workspace.coarse_flags.fill_(8)
    workspace.tile_list.fill_(77)
    workspace.tile_count.fill_(66)
    result = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=-2,
        qmax=2,
        workspace=workspace,
        emit_dense=False,
        emit_fine=False,
        build_coarse=False,
    )
    assert torch.all(result.spike == 7.0)
    assert torch.all(result.packed.fine_flags == 9)
    assert torch.all(result.packed.coarse_flags == 8)
    assert torch.all(result.packed.tile_list == 77)
    assert torch.all(result.packed.tile_count == 66)
    positive = _decode_plane(result.packed.positive, 1, 34)
    negative = _decode_plane(result.packed.negative, 1, 34)
    assert torch.all(positive[0, :34:2])
    assert torch.all(negative[0, 1:34:2])


def test_one_launch_sign_metadata_does_not_build_coarse_list():
    input_delta = torch.tensor([[0.6, -0.6] * 17], device="cuda")
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)
    workspace.coarse_flags.fill_(8)
    workspace.tile_list.fill_(77)
    workspace.tile_count.fill_(66)
    result = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=-2,
        qmax=2,
        workspace=workspace,
        emit_dense=False,
        emit_fine=True,
        build_coarse=False,
    )
    assert result.packed.fine_flags[0, 0].item() == 1
    assert result.packed.positive_fine_flags[0, 0].item() == 1
    assert result.packed.negative_fine_flags[0, 0].item() == 1
    assert torch.all(result.packed.coarse_flags == 8)
    assert torch.all(result.packed.tile_list == 77)
    assert torch.all(result.packed.tile_count == 66)


def test_lazy_reset_is_exact_without_filling_state_buffers():
    input_delta = torch.tensor([[0.6, -0.2]], device="cuda")
    state = STBIFState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)
    first = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=0,
        qmax=2,
        workspace=workspace,
    ).spike.clone()
    stale_voltage = state.voltage.clone()
    stale_tracer = state.tracer.clone()
    state.reset_()
    torch.testing.assert_close(state.voltage, stale_voltage)
    torch.testing.assert_close(state.tracer, stale_tracer)
    repeated = stbif_pack_step(
        input_delta,
        state,
        threshold=1.0,
        qmin=0,
        qmax=2,
        workspace=workspace,
    ).spike
    torch.testing.assert_close(repeated, first)


def test_uses_the_current_cuda_stream():
    stream = torch.cuda.Stream()
    done = torch.cuda.Event()
    with torch.cuda.stream(stream):
        input_delta = torch.full((1, 197, 768), 0.6, device="cuda")
        state = STBIFState.create(input_delta)
        workspace = STBIFPackWorkspace.create(input_delta)
        result = stbif_pack_step(
            input_delta,
            state,
            threshold=1.0,
            qmin=0,
            qmax=5,
            workspace=workspace,
        )
        done.record()
    torch.cuda.current_stream().wait_event(done)
    assert torch.all(result.spike == 1.0)
    assert torch.all(state.tracer == 1.0)


def test_bias_channel_contract_rejects_nonzero_values():
    class Holder(nn.Module):
        def __init__(self, values):
            super().__init__()
            self.bias_channel = nn.Parameter(
                torch.tensor(values, dtype=torch.float32), requires_grad=False
            )

    model = nn.Sequential(Holder([0.0, 0.0]), Holder([0.0]))
    contract = assert_zero_bias_channel_contract(model)
    assert contract.valid
    assert contract.modules == 2
    assert contract.elements == 3

    model[1].bias_channel[0] = 0.25
    contract = inspect_zero_bias_channel_contract(model)
    assert not contract.valid
    assert contract.nonzero == 1
    assert contract.max_abs == 0.25
    with pytest.raises(ValueError, match="requires zero bias_channel"):
        assert_zero_bias_channel_contract(model)
