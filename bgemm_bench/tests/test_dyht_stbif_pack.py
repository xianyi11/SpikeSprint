from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from bgemm_bench.torch_extension.dyht_stbif_pack import (  # noqa: E402
    DyHTEndpointSTBIFPackState,
    DyHTSTBIFPackState,
    dyht_endpoint_residual_mean_stbif_step,
    dyht_endpoint_stbif_pack_step,
    dyht_stbif_pack_step,
    load_dyht_stbif_pack_extension,
)
from bgemm_bench.torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    STBIFState,
    load_stbif_pack_extension,
    stbif_pack_step,
)


@pytest.fixture(scope="module", autouse=True)
def require_extensions():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    try:
        load_stbif_pack_extension()
        load_dyht_stbif_pack_extension()
    except Exception as exc:  # pragma: no cover - toolchain dependent
        pytest.skip(f"Delta-DyHT/ST-BIF CUDA extension is unavailable: {exc}")


def _inputs_and_parameters(
    shape: tuple[int, ...], seed: int
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    columns = shape[-1]
    inputs = [
        torch.randn(shape, generator=generator, device="cuda") * scale
        for scale in (0.31, 0.19, 0.27, 0.13)
    ]
    alpha = (
        torch.randn(columns, generator=generator, device="cuda") * 0.08 + 0.25
    )
    beta = torch.randn(columns, generator=generator, device="cuda") * 0.06
    gamma = torch.randn(1, generator=generator, device="cuda") * 0.04 + 0.97
    return inputs, alpha, beta, gamma


class _EagerReference:
    def __init__(self, input_like: torch.Tensor):
        self.cumulative_input: torch.Tensor | None = None
        self.previous_output: torch.Tensor | None = None
        self.stbif_state = STBIFState.create(input_like)
        self.workspace = STBIFPackWorkspace.create(input_like)

    def step(
        self,
        input_delta: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        *,
        threshold: float,
        qmin: int,
        qmax: int,
        emit_dense: bool = True,
        emit_fine: bool = True,
        build_coarse: bool = True,
    ):
        if self.cumulative_input is None:
            self.cumulative_input = input_delta
        else:
            self.cumulative_input = self.cumulative_input + input_delta
        output = F.hardtanh(
            alpha * self.cumulative_input + beta, min_val=-1.0, max_val=1.0
        ) * gamma
        output_delta = (
            output
            if self.previous_output is None
            else output - self.previous_output
        )
        self.previous_output = output
        return stbif_pack_step(
            output_delta,
            self.stbif_state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=self.workspace,
            emit_dense=emit_dense,
            emit_fine=emit_fine,
            build_coarse=build_coarse,
        )


def _packed_tensors(result) -> tuple[torch.Tensor, ...]:
    return (
        result.packed.positive,
        result.packed.negative,
        result.packed.coarse_flags,
        result.packed.fine_flags,
        result.packed.positive_fine_flags,
        result.packed.negative_fine_flags,
        result.packed.tile_list,
        result.packed.tile_count,
    )


def _assert_step_bitwise(
    actual,
    actual_state: DyHTSTBIFPackState,
    expected,
    reference: _EagerReference,
) -> None:
    assert reference.cumulative_input is not None
    assert reference.previous_output is not None
    for actual_tensor, expected_tensor in (
        (actual_state.cumulative_input, reference.cumulative_input),
        (actual_state.voltage, reference.stbif_state.voltage),
        (actual_state.tracer, reference.stbif_state.tracer),
        (actual.spike, expected.spike),
        *zip(_packed_tensors(actual), _packed_tensors(expected)),
    ):
        assert torch.equal(actual_tensor, expected_tensor)


def _endpoint_reference_step(
    input_delta: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    cumulative: torch.Tensor | None,
    tracer: torch.Tensor | None,
    *,
    qmin: int,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cumulative = (
        input_delta.clone()
        if cumulative is None
        else cumulative + input_delta
    )
    if tracer is None:
        tracer = torch.zeros_like(input_delta, dtype=torch.int8)
    endpoint = (
        scale.float() * cumulative.float() + bias.float() - tracer.float()
    )
    code = torch.where(
        (endpoint >= 1.0) & (tracer < qmax),
        torch.ones_like(tracer),
        torch.where(
            (endpoint < 0.0) & (tracer > qmin),
            -torch.ones_like(tracer),
            torch.zeros_like(tracer),
        ),
    )
    return cumulative, tracer + code, code


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
def test_s7_fp16_endpoint_state_and_packing_match_reference(qmin, qmax):
    shape = (1, 197, 768)
    timesteps = 4
    threshold = 0.25
    generator = torch.Generator(device="cuda").manual_seed(947 + qmin)
    inputs = [
        torch.randn(
            shape,
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        * 0.18
        for _ in range(timesteps)
    ]
    scale = (
        torch.randn(
            shape[-1],
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        * 0.04
        + 0.75
    ).contiguous()
    endpoint_bias = (
        0.5
        + torch.randn(
            timesteps,
            shape[-1],
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        .mul_(0.035)
        .cumsum(dim=0)
    ).contiguous()
    state = DyHTEndpointSTBIFPackState.create(inputs[0])
    state.cumulative_input.fill_(float("nan"))
    state.tracer.fill_(127)
    workspace = STBIFPackWorkspace.create(inputs[0])

    cumulative = None
    tracer = None
    for timestep, input_delta in enumerate(inputs):
        cumulative, tracer, code = _endpoint_reference_step(
            input_delta,
            scale,
            endpoint_bias[timestep],
            cumulative,
            tracer,
            qmin=qmin,
            qmax=qmax,
        )
        actual = dyht_endpoint_stbif_pack_step(
            input_delta,
            scale,
            endpoint_bias,
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
        )
        assert state.current_step == timestep + 1
        assert torch.equal(state.cumulative_input, cumulative)
        assert torch.equal(state.tracer, tracer)
        assert torch.equal(
            actual.spike,
            code.to(torch.float16)
            * torch.tensor(threshold, device="cuda", dtype=torch.float16),
        )

        packing_input = code.to(torch.float32) * threshold
        packing_state = STBIFState.create(packing_input)
        packing_workspace = STBIFPackWorkspace.create(packing_input)
        packed_reference = stbif_pack_step(
            packing_input,
            packing_state,
            threshold=threshold,
            qmin=-1,
            qmax=1,
            workspace=packing_workspace,
            emit_dense=True,
            emit_fine=True,
            build_coarse=True,
        )
        for actual_tensor, expected_tensor in zip(
            _packed_tensors(actual), _packed_tensors(packed_reference)
        ):
            assert torch.equal(actual_tensor, expected_tensor)


def test_s73_residual_mean_endpoint_is_bit_exact_to_three_kernel_tail():
    full_shape = (1, 197, 768)
    pooled_shape = (1, 1, 768)
    timesteps = 8
    threshold = 0.25
    generator = torch.Generator(device="cuda").manual_seed(7331)
    scale = (
        torch.randn(
            768, generator=generator, device="cuda", dtype=torch.float16
        )
        * 0.04
        + 0.75
    ).contiguous()
    endpoint_bias = (
        0.5
        + torch.randn(
            timesteps,
            768,
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        .mul_(0.035)
        .cumsum(dim=0)
    ).contiguous()
    template = torch.empty(pooled_shape, device="cuda", dtype=torch.float16)
    reference_state = DyHTEndpointSTBIFPackState.create(template)
    fused_state = DyHTEndpointSTBIFPackState.create(template)
    reference_workspace = STBIFPackWorkspace.create(template)
    fused_workspace = STBIFPackWorkspace.create(template)

    for timestep in range(timesteps):
        residual = torch.randn(
            full_shape,
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        branch = torch.randn(
            full_shape,
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        pooled = (residual + branch)[:, 1:, :].mean(dim=1, keepdim=True)
        reference = dyht_endpoint_stbif_pack_step(
            pooled,
            scale,
            endpoint_bias,
            reference_state,
            threshold=threshold,
            qmin=-2,
            qmax=2,
            workspace=reference_workspace,
            emit_dense=True,
            emit_fine=False,
            build_coarse=False,
        )
        fused = dyht_endpoint_residual_mean_stbif_step(
            residual,
            branch,
            scale,
            endpoint_bias[timestep],
            fused_state,
            threshold=threshold,
            qmin=-2,
            qmax=2,
            workspace=fused_workspace,
        )
        assert torch.equal(
            fused_state.cumulative_input, reference_state.cumulative_input
        )
        assert torch.equal(fused_state.tracer, reference_state.tracer)
        assert torch.equal(fused, reference.spike.reshape(1, 768))


def test_fp16_dyht_state_uses_precomputed_reciprocal():
    shape = (1, 17, 64)
    generator = torch.Generator(device="cuda").manual_seed(1217)
    input_delta = torch.randn(
        shape, generator=generator, device="cuda", dtype=torch.float16
    )
    alpha = (
        torch.randn(
            shape[-1],
            generator=generator,
            device="cuda",
            dtype=torch.float16,
        )
        * 0.08
        + 0.25
    )
    beta = torch.randn(
        shape[-1],
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    ) * 0.06
    gamma = torch.tensor([0.97], device="cuda", dtype=torch.float16)
    threshold = 0.25
    state = DyHTSTBIFPackState.create(input_delta)
    workspace = STBIFPackWorkspace.create(input_delta)

    dyht_stbif_pack_step(
        input_delta,
        alpha,
        beta,
        gamma,
        state,
        threshold=threshold,
        qmin=-2,
        qmax=2,
        workspace=workspace,
        emit_dense=True,
        emit_fine=False,
        build_coarse=False,
    )
    output = torch.clamp(
        alpha * input_delta + beta, min=-1.0, max=1.0
    ) * gamma
    accumulated = (
        torch.full_like(output, 0.5)
        + output
        * torch.tensor(
            1.0 / threshold, device="cuda", dtype=torch.float16
        )
    )
    codes = torch.where(
        accumulated >= 1.0,
        torch.ones_like(accumulated),
        torch.where(
            accumulated < 0.0,
            -torch.ones_like(accumulated),
            torch.zeros_like(accumulated),
        ),
    )

    assert state.cumulative_input.dtype == torch.float16
    assert state.voltage.dtype == torch.float16
    assert workspace.spike.dtype == torch.float16
    torch.testing.assert_close(
        state.cumulative_input, input_delta, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        state.voltage,
        accumulated - codes,
        rtol=0.0,
        atol=2 * float(torch.finfo(torch.float16).eps),
    )
    assert torch.equal(state.tracer, codes.to(torch.int8))


def _fill_elided_outputs(workspace: STBIFPackWorkspace) -> None:
    workspace.spike.fill_(7.0)
    workspace.coarse_flags.fill_(8)
    workspace.fine_flags.fill_(9)
    workspace.positive_fine_flags.fill_(10)
    workspace.negative_fine_flags.fill_(11)
    workspace.tile_list.fill_(77)
    workspace.tile_count.fill_(66)


def test_rejects_a_rank4_tensor_with_an_explicit_timestep_axis():
    temporal_input = torch.zeros((4, 1, 2, 3), device="cuda")
    with pytest.raises(ValueError, match=r"single-step.*\[B,N,C\]"):
        DyHTSTBIFPackState.create(temporal_input)


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
@pytest.mark.parametrize("shape", [(1, 197, 768), (1, 197, 3072)])
def test_t1_through_t4_are_bitwise_exact_for_vit_identity_shape(
    shape, qmin, qmax
):
    threshold = 0.16254867613315582
    inputs, alpha, beta, gamma = _inputs_and_parameters(
        shape, seed=1901 + shape[-1] + qmin
    )
    state = DyHTSTBIFPackState.create(inputs[0])
    workspace = STBIFPackWorkspace.create(inputs[0])
    reference = _EagerReference(inputs[0])

    for timestep, input_delta in enumerate(inputs):
        expected = reference.step(
            input_delta,
            alpha,
            beta,
            gamma,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
        )
        actual = dyht_stbif_pack_step(
            input_delta,
            alpha,
            beta,
            gamma,
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
        )
        _assert_step_bitwise(actual, state, expected, reference)
        assert state.current_step == timestep + 1


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
def test_t0_overwrites_poisoned_recurrent_state_bitwise(qmin, qmax):
    shape = (1, 197, 768)
    threshold = 0.41056740283966064
    inputs, alpha, beta, gamma = _inputs_and_parameters(
        shape, seed=2303 + qmin
    )
    reference = _EagerReference(inputs[0])
    expected = reference.step(
        inputs[0],
        alpha,
        beta,
        gamma,
        threshold=threshold,
        qmin=qmin,
        qmax=qmax,
    )

    state = DyHTSTBIFPackState.create(inputs[0])
    state.cumulative_input.fill_(float("nan"))
    state.voltage.fill_(float("nan"))
    state.tracer.fill_(127)
    workspace = STBIFPackWorkspace.create(inputs[0])
    actual = dyht_stbif_pack_step(
        inputs[0],
        alpha,
        beta,
        gamma,
        state,
        threshold=threshold,
        qmin=qmin,
        qmax=qmax,
        workspace=workspace,
    )
    _assert_step_bitwise(actual, state, expected, reference)


def test_real_checkpoint_dyht_t1_through_t4_match_in_deploy_mode():
    checkpoint = (
        REPO_ROOT
        / "bgemm_bench/results/snn_eval/w4-block-pc-quantized-checkpoint"
        / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
    )
    if not checkpoint.is_file():
        pytest.skip("the local W4 deploy checkpoint is unavailable")
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state_dict = bundle["float_state"]
    contract = bundle["activation_quantizers"]["blocks.0.norm1.1"]
    alpha = state_dict["blocks.0.norm1.0.alpha"].cuda()
    beta = state_dict["blocks.0.norm1.0.beta"].cuda()
    gamma = state_dict["blocks.0.norm1.0.gamma"].cuda()
    threshold = float(contract["threshold"])
    qmin = int(contract["qmin"])
    qmax = int(contract["qmax"])
    assert (qmin, qmax) == (-2, 2)

    shape = (1, 197, alpha.numel())
    inputs, _, _, _ = _inputs_and_parameters(shape, seed=2707)
    state = DyHTSTBIFPackState.create(inputs[0])
    workspace = STBIFPackWorkspace.create(inputs[0])
    reference = _EagerReference(inputs[0])
    _fill_elided_outputs(workspace)
    _fill_elided_outputs(reference.workspace)

    for input_delta in inputs:
        expected = reference.step(
            input_delta,
            alpha,
            beta,
            gamma,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
        actual = dyht_stbif_pack_step(
            input_delta,
            alpha,
            beta,
            gamma,
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=workspace,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
        _assert_step_bitwise(actual, state, expected, reference)

    assert torch.all(workspace.spike == 7.0)
    assert torch.all(workspace.coarse_flags == 8)
    assert torch.all(workspace.fine_flags == 9)
    assert torch.all(workspace.positive_fine_flags == 10)
    assert torch.all(workspace.negative_fine_flags == 11)
    assert torch.all(workspace.tile_list == 77)
    assert torch.all(workspace.tile_count == 66)


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
def test_t1_to_t4_cuda_graph_replay_is_fixed_address_and_allocation_free(
    qmin, qmax
):
    shape = (1, 197, 768)
    threshold = 0.23828125
    inputs, alpha, beta, gamma = _inputs_and_parameters(
        shape, seed=2909 + qmin
    )

    reference = _EagerReference(inputs[0])
    expected = None
    for input_delta in inputs:
        expected = reference.step(
            input_delta,
            alpha,
            beta,
            gamma,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
        )
    assert expected is not None
    expected_tensors = tuple(
        tensor.clone()
        for tensor in (
            reference.cumulative_input,
            reference.stbif_state.voltage,
            reference.stbif_state.tracer,
            expected.spike,
            *_packed_tensors(expected),
        )
    )

    state = DyHTSTBIFPackState.create(inputs[0])
    workspace = STBIFPackWorkspace.create(inputs[0])
    persistent = (
        state.cumulative_input,
        state.voltage,
        state.tracer,
        workspace.spike,
        workspace.positive,
        workspace.negative,
        workspace.coarse_flags,
        workspace.fine_flags,
        workspace.positive_fine_flags,
        workspace.negative_fine_flags,
        workspace.tile_list,
        workspace.tile_count,
    )
    pointers = tuple(tensor.data_ptr() for tensor in persistent)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = None
        for input_delta in inputs:
            captured = dyht_stbif_pack_step(
                input_delta,
                alpha,
                beta,
                gamma,
                state,
                threshold=threshold,
                qmin=qmin,
                qmax=qmax,
                workspace=workspace,
            )
    assert captured is not None

    graph.replay()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    for poison in (-128, 127):
        state.cumulative_input.fill_(float("nan"))
        state.voltage.fill_(float("nan"))
        state.tracer.fill_(poison)
        graph.replay()
        torch.cuda.synchronize()
        actual_tensors = (
            state.cumulative_input,
            state.voltage,
            state.tracer,
            captured.spike,
            *_packed_tensors(captured),
        )
        for actual_tensor, expected_tensor in zip(
            actual_tensors, expected_tensors
        ):
            assert torch.equal(actual_tensor, expected_tensor)
        assert torch.cuda.memory_allocated() == allocated_before
        assert tuple(tensor.data_ptr() for tensor in persistent) == pointers


@pytest.mark.parametrize(("qmin", "qmax"), [(-2, 2), (0, 2)])
def test_deploy_only_t1_to_t4_cuda_graph_overwrites_state_and_packed_padding(
    qmin, qmax
):
    shape = (1, 197, 768)
    threshold = 0.23828125
    inputs, alpha, beta, gamma = _inputs_and_parameters(
        shape, seed=3109 + qmin
    )

    reference = _EagerReference(inputs[0])
    expected = None
    for input_delta in inputs:
        expected = reference.step(
            input_delta,
            alpha,
            beta,
            gamma,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
    assert expected is not None
    expected_tensors = tuple(
        tensor.clone()
        for tensor in (
            reference.cumulative_input,
            reference.stbif_state.voltage,
            reference.stbif_state.tracer,
            expected.packed.positive,
            expected.packed.negative,
        )
    )

    state = DyHTSTBIFPackState.create(inputs[0])
    workspace = STBIFPackWorkspace.create(inputs[0])
    _fill_elided_outputs(workspace)
    persistent = (
        state.cumulative_input,
        state.voltage,
        state.tracer,
        workspace.spike,
        workspace.positive,
        workspace.negative,
        workspace.coarse_flags,
        workspace.fine_flags,
        workspace.positive_fine_flags,
        workspace.negative_fine_flags,
        workspace.tile_list,
        workspace.tile_count,
    )
    pointers = tuple(tensor.data_ptr() for tensor in persistent)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = None
        for input_delta in inputs:
            captured = dyht_stbif_pack_step(
                input_delta,
                alpha,
                beta,
                gamma,
                state,
                threshold=threshold,
                qmin=qmin,
                qmax=qmax,
                workspace=workspace,
                emit_dense=False,
                emit_fine=False,
                build_coarse=False,
            )
    assert captured is not None

    graph.replay()
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    for poison in (-1, 0x5A5A5A5A):
        state.cumulative_input.fill_(float("nan"))
        state.voltage.fill_(float("nan"))
        state.tracer.fill_(-128 if poison == -1 else 127)
        workspace.positive.fill_(poison)
        workspace.negative.fill_(poison)
        graph.replay()
        torch.cuda.synchronize()
        actual_tensors = (
            state.cumulative_input,
            state.voltage,
            state.tracer,
            captured.packed.positive,
            captured.packed.negative,
        )
        for actual_tensor, expected_tensor in zip(
            actual_tensors, expected_tensors
        ):
            assert torch.equal(actual_tensor, expected_tensor)
        assert torch.cuda.memory_allocated() == allocated_before
        assert tuple(tensor.data_ptr() for tensor in persistent) == pointers

    assert torch.all(workspace.spike == 7.0)
    assert torch.all(workspace.coarse_flags == 8)
    assert torch.all(workspace.fine_flags == 9)
    assert torch.all(workspace.positive_fine_flags == 10)
    assert torch.all(workspace.negative_fine_flags == 11)
    assert torch.all(workspace.tile_list == 77)
    assert torch.all(workspace.tile_count == 66)
