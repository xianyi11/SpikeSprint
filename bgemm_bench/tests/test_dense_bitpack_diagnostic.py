from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_dense_bitpack_semantics import (  # noqa: E402
    compare_curves,
    integer_epilogue_linear,
)


def _annotated_linear() -> nn.Linear:
    linear = nn.Linear(4, 3, bias=True)
    qweight = torch.tensor(
        [[-8, -1, 0, 7], [7, 2, -3, -8], [1, 1, 1, 1]],
        dtype=torch.int8,
    )
    weight_scale = torch.tensor([0.125, 0.25, 0.5])
    with torch.no_grad():
        linear.weight.copy_(qweight.float() * weight_scale[:, None])
        linear.bias.copy_(torch.tensor([0.25, -0.5, 0.75]))
    linear.register_buffer("_deploy_qweight", qweight, persistent=False)
    linear.register_buffer(
        "_deploy_weight_scale", weight_scale, persistent=False
    )
    linear._deploy_input_scale_value = 0.25
    return linear


def test_integer_epilogue_linear_uses_integer_dot_then_late_scale():
    linear = _annotated_linear()
    codes = torch.tensor([[1, 0, -1, 1], [-1, 1, 0, 0]], dtype=torch.float32)
    inputs = codes * linear._deploy_input_scale_value
    actual = integer_epilogue_linear(linear, inputs, linear.bias / 2)
    integer = codes @ linear._deploy_qweight.float().t()
    expected = integer * (
        linear._deploy_input_scale_value * linear._deploy_weight_scale
    ) + linear.bias / 2
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_integer_epilogue_linear_rejects_non_a2_input():
    linear = _annotated_linear()
    invalid = torch.tensor([[0.25, 0.0, -0.25, 0.125]])
    with pytest.raises(ValueError, match="exact A2 input"):
        integer_epilogue_linear(linear, invalid, None)


def test_compare_curves_reports_exactness_and_prediction_agreement():
    expected = torch.tensor(
        [[[2.0, 1.0], [0.0, 3.0]], [[1.0, 2.0], [4.0, 0.0]]]
    )
    actual = expected.clone()
    actual[1, 0, 0] += 2.0
    rows = compare_curves(actual, expected)
    assert rows[0]["bit_exact"] is True
    assert rows[0]["prediction_agreement"] == 100.0
    assert rows[1]["bit_exact"] is False
    assert rows[1]["mismatch_elements"] == 1
    assert rows[1]["max_abs_logit_diff"] == 2.0
    assert rows[1]["prediction_agreement"] == 50.0
