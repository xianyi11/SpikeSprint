from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
CHECKPOINT = (
    REPO_ROOT
    / "bgemm_bench/results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)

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
        native_w4_proj_residual_dyht_stbif=fused,
        validate_native_inputs=True,
    )


@pytest.fixture(scope="module")
def block0_contract():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not CHECKPOINT.is_file():
        pytest.skip(f"local W4 checkpoint is unavailable: {CHECKPOINT}")
    bundle = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    weights = bundle["weights"]
    float_state = bundle["float_state"]
    quantizers = bundle["activation_quantizers"]
    input_contract = quantizers["blocks.0.attn.after_attn_quan"]
    output_contract = quantizers["blocks.0.norm2.1"]
    assert (int(output_contract["qmin"]), int(output_contract["qmax"])) == (
        -2,
        2,
    )

    projection_weight = weights["blocks.0.attn.proj"]
    projection = nn.Linear(768, 768, bias=True, device="cuda")
    projection.bias.data.copy_(
        float_state["blocks.0.attn.proj.bias"].cuda()
    )
    _attach_w4_metadata(
        projection,
        projection_weight["qweight"].cuda(),
        projection_weight["scale"].cuda().reshape(-1),
        float(input_contract["threshold"]),
    )

    fc1_weight = weights["blocks.0.mlp.fc1"]
    fc1 = nn.Linear(768, 3072, bias=True, device="cuda")
    fc1.bias.data.copy_(float_state["blocks.0.mlp.fc1.bias"].cuda())
    _attach_w4_metadata(
        fc1,
        fc1_weight["qweight"].cuda(),
        fc1_weight["scale"].cuda().reshape(-1),
        float(output_contract["threshold"]),
    )
    return {
        "projection": projection,
        "fc1": fc1,
        "alpha": float_state["blocks.0.norm2.0.alpha"].cuda(),
        "beta": float_state["blocks.0.norm2.0.beta"].cuda(),
        "gamma": float_state["blocks.0.norm2.0.gamma"].cuda(),
        "input_threshold": float(input_contract["threshold"]),
        "output_threshold": float(output_contract["threshold"]),
        "qmin": int(output_contract["qmin"]),
        "qmax": int(output_contract["qmax"]),
    }


def _step_bias(linear: nn.Linear, timestep: int):
    return (
        (linear.bias / 2.0).contiguous()
        if linear.bias is not None and timestep < 2
        else None
    )


def test_real_block0_runtime_boundary_is_bitwise_exact_t1_t4(
    block0_contract,
):
    contract = block0_contract
    baseline = _runtime(fused=False)
    fused = _runtime(fused=True)
    input_producer = "snn.blocks.0.attn.after_attn_quan"
    projection_name = "snn.blocks.0.attn.proj"
    output_producer = "snn.blocks.0.norm2.1"
    fc1_name = "snn.blocks.0.mlp.fc1"
    generator = torch.Generator(device="cuda").manual_seed(6503)
    cumulative_input = None
    previous_output = None

    for timestep in range(4):
        after_attn_delta = (
            torch.randint(
                -2,
                3,
                (1, 12, 197, 64),
                generator=generator,
                device="cuda",
            ).float()
            * contract["input_threshold"]
        )
        residual_delta = (
            torch.randn(
                (1, 197, 768),
                generator=generator,
                device="cuda",
            )
            * (0.13 + 0.04 * timestep)
        ).contiguous()
        baseline_projection_token = baseline.native_stbif_step(
            input_producer,
            after_attn_delta,
            threshold=contract["input_threshold"],
            qmin=-2,
            qmax=2,
        )
        fused_projection_token = fused.native_stbif_step(
            input_producer,
            after_attn_delta,
            threshold=contract["input_threshold"],
            qmin=-2,
            qmax=2,
        )
        projection_bias = _step_bias(contract["projection"], timestep)
        projected = baseline.linear(
            projection_name,
            contract["projection"],
            baseline_projection_token,
            projection_bias,
            timestep=timestep,
        )
        expected_residual = projected + residual_delta
        cumulative_input = (
            expected_residual
            if cumulative_input is None
            else cumulative_input + expected_residual
        )
        output = (
            F.hardtanh(
                contract["alpha"] * cumulative_input + contract["beta"],
                min_val=-1.0,
                max_val=1.0,
            )
            * contract["gamma"]
        )
        output_delta = (
            output
            if previous_output is None
            else output - previous_output
        )
        previous_output = output
        baseline_fc1_token = baseline.native_stbif_step(
            output_producer,
            output_delta,
            threshold=contract["output_threshold"],
            qmin=contract["qmin"],
            qmax=contract["qmax"],
        )

        fused_residual = (
            fused.native_w4_proj_residual_dyht_stbif_step(
                projection_name,
                contract["projection"],
                fused_projection_token,
                residual_delta,
                projection_bias,
                timestep=timestep,
                output_name=output_producer,
                output_consumer=fc1_name,
                alpha=contract["alpha"],
                beta=contract["beta"],
                gamma=contract["gamma"],
                threshold=contract["output_threshold"],
                qmin=contract["qmin"],
                qmax=contract["qmax"],
            )
        )
        fused_fc1_token = fused.native_stbif_linear_token(fc1_name)
        baseline_frame = baseline._native_stbif_pending[fc1_name]["frame"]
        fused_frame = fused._native_stbif_pending[fc1_name]["frame"]
        baseline_state = baseline._native_stbif_slots[
            output_producer
        ]["state"]
        fused_state = (
            fused._native_w4_proj_residual_dyht_stbif_slots[
                output_producer
            ]["state"]
        )

        for actual, expected in (
            (fused_residual, expected_residual),
            (fused_state.cumulative_input, cumulative_input),
            (fused_state.previous_output, previous_output),
            (fused_state.voltage, baseline_state.voltage),
            (fused_state.tracer, baseline_state.tracer),
            (fused_frame.positive, baseline_frame.positive),
            (fused_frame.negative, baseline_frame.negative),
        ):
            assert torch.equal(actual, expected)
        assert fused_state.current_step == timestep + 1

        fc1_bias = _step_bias(contract["fc1"], timestep)
        baseline_fc1 = baseline.linear(
            fc1_name,
            contract["fc1"],
            baseline_fc1_token,
            fc1_bias,
            timestep=timestep,
        )
        fused_fc1 = fused.linear(
            fc1_name,
            contract["fc1"],
            fused_fc1_token,
            fc1_bias,
            timestep=timestep,
        )
        assert torch.equal(fused_fc1, baseline_fc1)

    elements = 4 * 197 * 768
    assert (
        fused.counters["native_w4_proj_residual_dyht_stbif_calls"]
        == 4
    )
    assert (
        fused.counters[
            "native_w4_proj_residual_dyht_stbif_state_allocations"
        ]
        == 1
    )
    assert (
        fused.counters[
            "native_w4_proj_residual_dyht_stbif_workspace_allocations"
        ]
        == 1
    )
    assert (
        fused.counters[
            "native_w4_proj_residual_dyht_stbif_"
            "baseline_launches_subsumed"
        ]
        == 34
    )
    assert (
        fused.counters[
            "native_w4_proj_residual_dyht_stbif_generic_launches_elided"
        ]
        == 30
    )
    assert (
        fused.counters[
            "native_w4_proj_residual_dyht_stbif_"
            "projection_dense_writes_elided"
        ]
        == elements
    )
    assert (
        fused.counters[
            "native_w4_proj_residual_dyht_stbif_residual_dense_writes"
        ]
        == elements
    )
    layer = fused.metadata[
        "native_w4_proj_residual_dyht_stbif_layers"
    ][output_producer]
    assert layer["projection_dense_write"] == "elided"
    assert layer["residual_dense_write"] == "preserved"
    assert layer["state_transition"] == "exactly_one_timestep_per_call"

    fused.reset_native_stbif(output_producer)
    reset_state = fused._native_w4_proj_residual_dyht_stbif_slots[
        output_producer
    ]["state"]
    assert reset_state.current_step == 0
    assert fc1_name not in fused._native_stbif_pending
