from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
REAL_ARTIFACT = (
    ROOT
    / "results/sparse_dense_semantic_audit/w4-a2-imma-qkv-t8/diagnostic.json"
)
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_sparse_dense_semantics import (  # noqa: E402
    EXPECTED_COVERAGE_KEYS,
    audit_csr_linear_same_input,
    build_conclusion_gates,
    select_first_boundary,
    strict_code_from_scalars,
    strict_stbif_reference,
)


def test_csr_linear_audit_proves_lossless_structure_and_dense_math():
    linear = nn.Linear(5, 3, bias=True)
    with torch.no_grad():
        linear.weight.copy_(
            torch.tensor(
                [
                    [0.5, -0.25, 0.0, 1.0, -2.0],
                    [1.0, 0.0, 0.5, -0.5, 0.25],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                ]
            )
        )
        linear.bias.copy_(torch.tensor([0.25, -0.5, 0.75]))
    inputs = torch.tensor(
        [[[1.0, 0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, -1.0]]]
    )
    output, row = audit_csr_linear_same_input(inputs, linear, linear.bias)

    torch.testing.assert_close(
        output, torch.nn.functional.linear(inputs, linear.weight, linear.bias)
    )
    assert row["dense_nonzeros"] == row["csr_stored_nonzeros"] == 4
    assert row["csr_stored_zero_values"] == 0
    assert row["csr_reconstruction_bit_exact"] is True
    assert row["sparse_structure_lossless"] is True
    assert row["operator_within_fp32_tolerance"] is True


def test_strict_stbif_reference_uses_ge_one_and_lt_zero_without_epsilon():
    inputs = torch.tensor([[0.5, -0.5, 0.49999994, -0.49999997]])
    voltage = torch.full_like(inputs, 0.5)
    tracer = torch.zeros_like(inputs)
    codes, next_voltage, next_tracer, membrane = strict_stbif_reference(
        inputs,
        voltage,
        tracer,
        threshold=1.0,
        qmin=-2,
        qmax=2,
    )

    torch.testing.assert_close(membrane, voltage + inputs, rtol=0.0, atol=0.0)
    assert codes.tolist() == [[1.0, 0.0, 0.0, 0.0]]
    torch.testing.assert_close(next_voltage, membrane - codes)
    torch.testing.assert_close(next_tracer, codes)


def test_scalar_strict_code_respects_tracer_limits():
    assert strict_code_from_scalars(1.0, 0, -2, 2) == 1
    assert strict_code_from_scalars(1.0, 2, -2, 2) == 0
    assert strict_code_from_scalars(-1e-12, 0, -2, 2) == -1
    assert strict_code_from_scalars(-1.0, -2, -2, 2) == 0


def test_first_boundary_orders_timestep_then_block_stage():
    candidates = [
        {
            "timestep": 2,
            "execution_order": [0, 0],
            "source_index": 2,
            "state_index": [0, 0],
            "kind": "python_stbif",
        },
        {
            "timestep": 1,
            "execution_order": [1, 0],
            "source_index": 2,
            "state_index": [0, 0],
            "kind": "python_stbif",
        },
        {
            "timestep": 1,
            "execution_order": [0, 2],
            "source_index": 2,
            "state_index": [0, 0],
            "kind": "native_qkv_stbif",
        },
    ]
    assert select_first_boundary(candidates)["kind"] == "native_qkv_stbif"


def test_conclusion_gate_does_not_claim_unproved_reduction_order():
    coverage = {key: {} for key in EXPECTED_COVERAGE_KEYS}
    gates = build_conclusion_gates(
        linear_summary={
            "sparse_structure_lossless": True,
            "operator_matches_dense_within_fp32_tolerance": True,
            "non_bit_exact_calls": 0,
            "operator_mismatch_elements": 0,
        },
        attention_same_input_rows=[],
        python_rows=[],
        first_boundary=None,
        coverage=coverage,
        source_stable=True,
    )

    assert gates["sparse_structure_lossless"] is True
    assert gates["first_strict_threshold_flip_located"] is False
    assert gates["divergence_is_fp32_reduction_order_not_dropped_work"] is False


def test_coverage_gate_rejects_missing_timestep_key():
    coverage = {key: {} for key in EXPECTED_COVERAGE_KEYS[:-1]}
    gates = build_conclusion_gates(
        linear_summary={},
        attention_same_input_rows=[],
        python_rows=[],
        first_boundary=None,
        coverage=coverage,
        source_stable=True,
    )
    assert gates["coverage_is_exactly_snn_sparse_t1_through_t8"] is False


def test_real_w4_artifact_has_strict_provenance_and_required_gates():
    artifact = json.loads(REAL_ARTIFACT.read_text(encoding="utf-8"))

    assert artifact["checkpoint"]["sha256"] == (
        "3a8d6be9b86eadf73f28da33d2d92127bb33f2812e454169c882fb0c33eb1185"
    )
    assert artifact["configuration"]["activation_contract"] == (
        "A2_ternary_signed_{-1,0,+1}"
    )
    assert artifact["configuration"]["timestep_execution"] == "strict_sequential"
    assert artifact["configuration"]["observable_state_transitions_per_step"] == 1
    assert artifact["configuration"]["temporal_merge"] is False
    assert artifact["configuration"]["future_input"] is False
    assert tuple(artifact["coverage_keys"]) == EXPECTED_COVERAGE_KEYS
    assert artifact["frontier_reference"]["coverage_matches_reference"] is True

    gates = artifact["conclusion_gates"]
    for key in (
        "sparse_structure_lossless",
        "operator_matches_dense_within_fp32_tolerance",
        "native_attention_same_input_exact",
        "python_stbif_actual_kernel_replay_exact",
        "same_input_stbif_exact_at_first_boundary",
        "divergence_is_fp32_reduction_order_not_dropped_work",
    ):
        assert gates[key] is True
    # This remains explicit rather than being hidden by the causal conclusion.
    assert gates["python_stbif_host_formula_exact_all_calls"] is False
