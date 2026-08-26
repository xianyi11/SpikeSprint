from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
CHECKPOINT = (
    REPO_ROOT
    / "bgemm_bench/results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)

from bgemm_bench.torch_extension import (  # noqa: E402
    pack_a2,
    pack_w4,
    w4a2_linear_packed,
)
from bgemm_bench.torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    STBIFState,
    load_stbif_pack_extension,
    stbif_pack_step,
)
from bgemm_bench.torch_extension.w4_residual_dyht_stbif import (  # noqa: E402
    W4ResidualDyHTSTBIFState,
    W4ResidualDyHTSTBIFWorkspace,
    load_w4_residual_dyht_stbif_extension,
    w4_residual_dyht_stbif_step,
)


@pytest.fixture(scope="module", autouse=True)
def require_extensions():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    major, _minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("b1 mma.sync requires compute capability 8.0+")
    if not CHECKPOINT.is_file():
        pytest.skip(f"local W4 deploy checkpoint is unavailable: {CHECKPOINT}")
    try:
        load_stbif_pack_extension()
        load_w4_residual_dyht_stbif_extension()
    except Exception as exc:  # pragma: no cover - toolchain dependent
        pytest.skip(f"the CUDA extensions are unavailable: {exc}")


@pytest.fixture(scope="module")
def projection_contract():
    bundle = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    quantized = bundle["weights"]["blocks.0.attn.proj"]
    float_state = bundle["float_state"]
    activation = bundle["activation_quantizers"]
    input_contract = activation["blocks.0.attn.after_attn_quan"]
    output_contract = activation["blocks.0.norm2.1"]
    assert (int(output_contract["qmin"]), int(output_contract["qmax"])) == (
        -2,
        2,
    )
    return {
        "packed_weight": pack_w4(
            quantized["qweight"].cuda(), validate=False
        ),
        "weight_scale": quantized["scale"].cuda().reshape(-1),
        "bias": float_state["blocks.0.attn.proj.bias"].cuda(),
        "alpha": float_state["blocks.0.norm2.0.alpha"].cuda(),
        "beta": float_state["blocks.0.norm2.0.beta"].cuda(),
        "gamma": float_state["blocks.0.norm2.0.gamma"].cuda(),
        "input_scale": float(input_contract["threshold"]),
        "threshold": float(output_contract["threshold"]),
        "qmin": int(output_contract["qmin"]),
        "qmax": int(output_contract["qmax"]),
    }


def _frames(contract, seed: int):
    shape = (1, 197, 768)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    inputs = [
        torch.randint(
            -1, 2, shape, generator=generator, device="cuda"
        ).float()
        * contract["input_scale"]
        for _ in range(4)
    ]
    residuals = [
        torch.randn(shape, generator=generator, device="cuda") * scale
        for scale in (0.31, 0.17, 0.23, 0.11)
    ]
    return inputs, residuals


class _ReferenceBoundary:
    def __init__(self, residual_like: torch.Tensor):
        self.cumulative_input: torch.Tensor | None = None
        self.previous_output: torch.Tensor | None = None
        self.stbif_state = STBIFState.create(residual_like)
        self.workspace = STBIFPackWorkspace.create(residual_like)
        self.residual_output: torch.Tensor | None = None

    def step(self, activation, residual_delta, contract, bias):
        projection = w4a2_linear_packed(
            activation,
            contract["packed_weight"],
            contract["weight_scale"],
            bias=bias,
            sparsity="dense",
            validate_packed=False,
        )
        self.residual_output = projection + residual_delta
        if self.cumulative_input is None:
            self.cumulative_input = self.residual_output
        else:
            self.cumulative_input = (
                self.cumulative_input + self.residual_output
            )
        output = (
            F.hardtanh(
                contract["alpha"] * self.cumulative_input + contract["beta"],
                min_val=-1.0,
                max_val=1.0,
            )
            * contract["gamma"]
        )
        output_delta = (
            output
            if self.previous_output is None
            else output - self.previous_output
        )
        self.previous_output = output
        return stbif_pack_step(
            output_delta,
            self.stbif_state,
            threshold=contract["threshold"],
            qmin=contract["qmin"],
            qmax=contract["qmax"],
            workspace=self.workspace,
        )


def _step_bias(contract, timestep: int):
    return (
        (contract["bias"] / 2.0).contiguous()
        if timestep < 2
        else None
    )


def _assert_exact(actual, state, expected, reference):
    assert reference.residual_output is not None
    assert reference.cumulative_input is not None
    assert reference.previous_output is not None
    for actual_tensor, expected_tensor in (
        (actual.residual_output, reference.residual_output),
        (state.cumulative_input, reference.cumulative_input),
        (state.previous_output, reference.previous_output),
        (state.voltage, reference.stbif_state.voltage),
        (state.tracer, reference.stbif_state.tracer),
        (actual.packed.positive, expected.packed.positive),
        (actual.packed.negative, expected.packed.negative),
    ):
        assert torch.equal(actual_tensor, expected_tensor)


def _run_reference(inputs, residuals, contract):
    reference = _ReferenceBoundary(residuals[0])
    expected = None
    for timestep, (input_delta, residual_delta) in enumerate(
        zip(inputs, residuals)
    ):
        activation = pack_a2(
            input_delta, contract["input_scale"], validate=False
        )
        expected = reference.step(
            activation,
            residual_delta,
            contract,
            _step_bias(contract, timestep),
        )
    assert expected is not None
    return reference, expected


def test_rejects_an_explicit_timestep_axis(projection_contract):
    residual = torch.zeros((4, 1, 197, 768), device="cuda")
    with pytest.raises(ValueError, match=r"residual shape \[1,N,768\]"):
        W4ResidualDyHTSTBIFState.create(residual)


def test_real_projection_t1_t4_is_bitwise_exact(projection_contract):
    contract = projection_contract
    inputs, residuals = _frames(contract, seed=5101)
    state = W4ResidualDyHTSTBIFState.create(residuals[0])
    workspace = W4ResidualDyHTSTBIFWorkspace.create(residuals[0])
    reference = _ReferenceBoundary(residuals[0])

    for timestep, (input_delta, residual_delta) in enumerate(
        zip(inputs, residuals)
    ):
        activation = pack_a2(
            input_delta, contract["input_scale"], validate=False
        )
        bias = _step_bias(contract, timestep)
        expected = reference.step(
            activation, residual_delta, contract, bias
        )
        actual = w4_residual_dyht_stbif_step(
            activation,
            contract["packed_weight"],
            contract["weight_scale"],
            residual_delta,
            contract["alpha"],
            contract["beta"],
            contract["gamma"],
            state,
            workspace,
            threshold=contract["threshold"],
            qmin=contract["qmin"],
            qmax=contract["qmax"],
            bias=bias,
        )
        _assert_exact(actual, state, expected, reference)
        assert state.current_step == timestep + 1
        assert actual.packed.padded_in_features == 1024
        assert actual.packed.padded_rows == 256


def test_t0_overwrites_poisoned_state_and_complete_padded_planes(
    projection_contract,
):
    contract = projection_contract
    inputs, residuals = _frames(contract, seed=5303)
    reference = _ReferenceBoundary(residuals[0])
    activation = pack_a2(
        inputs[0], contract["input_scale"], validate=False
    )
    bias = _step_bias(contract, 0)
    expected = reference.step(
        activation, residuals[0], contract, bias
    )

    state = W4ResidualDyHTSTBIFState.create(residuals[0])
    state.cumulative_input.fill_(float("nan"))
    state.previous_output.fill_(float("nan"))
    state.voltage.fill_(float("nan"))
    state.tracer.fill_(37.0)
    workspace = W4ResidualDyHTSTBIFWorkspace.create(residuals[0])
    workspace.residual_output.fill_(float("nan"))
    workspace.positive.fill_(-1)
    workspace.negative.fill_(-1)
    actual = w4_residual_dyht_stbif_step(
        activation,
        contract["packed_weight"],
        contract["weight_scale"],
        residuals[0],
        contract["alpha"],
        contract["beta"],
        contract["gamma"],
        state,
        workspace,
        threshold=contract["threshold"],
        qmin=contract["qmin"],
        qmax=contract["qmax"],
        bias=bias,
    )
    _assert_exact(actual, state, expected, reference)
    assert torch.isfinite(state.cumulative_input).all()
    assert torch.isfinite(state.previous_output).all()
    assert torch.isfinite(state.voltage).all()
    assert torch.isfinite(state.tracer).all()


def test_t1_t4_cuda_graph_replay_uses_fixed_addresses(
    projection_contract,
):
    contract = projection_contract
    inputs, residuals = _frames(contract, seed=5507)
    activations = [
        pack_a2(value, contract["input_scale"], validate=False)
        for value in inputs
    ]
    biases = [_step_bias(contract, timestep) for timestep in range(4)]
    reference, expected = _run_reference(inputs, residuals, contract)

    state = W4ResidualDyHTSTBIFState.create(residuals[0])
    workspace = W4ResidualDyHTSTBIFWorkspace.create(residuals[0])
    persistent = (
        state.cumulative_input,
        state.previous_output,
        state.voltage,
        state.tracer,
        workspace.residual_output,
        workspace.positive,
        workspace.negative,
    )
    pointers = tuple(tensor.data_ptr() for tensor in persistent)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = None
        for timestep, (activation, residual_delta) in enumerate(
            zip(activations, residuals)
        ):
            captured = w4_residual_dyht_stbif_step(
                activation,
                contract["packed_weight"],
                contract["weight_scale"],
                residual_delta,
                contract["alpha"],
                contract["beta"],
                contract["gamma"],
                state,
                workspace,
                threshold=contract["threshold"],
                qmin=contract["qmin"],
                qmax=contract["qmax"],
                bias=biases[timestep],
            )
    assert captured is not None
    graph.replay()
    torch.cuda.synchronize()
    _assert_exact(captured, state, expected, reference)

    state.cumulative_input.fill_(float("nan"))
    state.previous_output.fill_(float("nan"))
    state.voltage.fill_(float("nan"))
    state.tracer.fill_(99.0)
    workspace.residual_output.fill_(float("nan"))
    workspace.positive.fill_(-1)
    workspace.negative.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()

    assert pointers == tuple(tensor.data_ptr() for tensor in persistent)
    _assert_exact(captured, state, expected, reference)
