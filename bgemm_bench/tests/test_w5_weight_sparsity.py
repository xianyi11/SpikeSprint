from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_w5_weight_sparsity.py"
SPEC = importlib.util.spec_from_file_location("analyze_w5_weight_sparsity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_analyze_qweight_finds_empty_full_and_identical_planes():
    qweight = torch.zeros((2, 4), dtype=torch.int8)
    result = analysis.analyze_qweight(qweight, n_tile=1, k_tile=2)

    assert result["tiles"] == 4
    assert result["zero_values"] == 8
    assert result["zero_output_rows"] == 2
    assert result["zero_k_slabs_all_outputs"] == 2
    assert result["groups_4_at_most_2_nonzero"] == 2
    assert result["output_rows_2_4_compliant"] == 2
    assert result["matrix_2_4_compliant"] is True
    assert result["empty_value_tiles"] == 4
    assert result["empty_plane_tiles"] == [4] * 5
    assert result["full_plane_tiles"] == [0] * 5
    assert result["identical_plane_pairs"] == 40
    assert result["complementary_plane_pairs"] == 0


def test_analyze_qweight_observes_signed_twos_complement_planes():
    qweight = torch.tensor([[-1, 0, 1, 15], [-16, -8, 2, 4]], dtype=torch.int8)
    result = analysis.analyze_qweight(qweight, n_tile=2, k_tile=4)

    assert result["tiles"] == 1
    assert result["zero_values"] == 1
    assert result["bit_ones"] == [3, 3, 3, 3, 3]
    assert result["empty_plane_tiles"] == [0] * 5
    assert result["groups_4"] == 2
    assert result["groups_4_at_most_2_nonzero"] == 0
    assert result["matrix_2_4_compliant"] is False


def test_analyze_qweight_supports_signed_w4_planes():
    qweight = torch.tensor([[-8, -1, 0, 7]], dtype=torch.int8)
    result = analysis.analyze_qweight(
        qweight, weight_bits=4, n_tile=1, k_tile=4
    )

    assert result["weight_bits"] == 4
    assert result["bit_ones"] == [2, 2, 2, 2]
    assert len(result["empty_plane_tiles"]) == 4
    assert result["plane_pair_opportunities"] == 6
    with pytest.raises(ValueError, match="outside signed W4"):
        analysis.analyze_qweight(
            torch.tensor([[8]], dtype=torch.int8), weight_bits=4
        )


def test_analyze_qweight_rejects_wrong_dtype_and_out_of_range():
    with pytest.raises(TypeError):
        analysis.analyze_qweight(torch.zeros((2, 2), dtype=torch.float32))
    with pytest.raises(ValueError, match="outside signed W5"):
        analysis.analyze_qweight(torch.tensor([[16]], dtype=torch.int8))


def test_aggregate_modules_uses_weighted_fractions():
    first = analysis.analyze_qweight(
        torch.zeros((1, 2), dtype=torch.int8), n_tile=1, k_tile=2
    )
    first["operator"] = "fc2"
    second = analysis.analyze_qweight(
        torch.ones((1, 6), dtype=torch.int8), n_tile=1, k_tile=2
    )
    second["operator"] = "fc2"

    result = analysis.aggregate_modules([first, second])["fc2"]
    assert result["modules"] == 2
    assert result["elements"] == 8
    assert result["zero_fraction"] == pytest.approx(0.25)
    assert result["zero_output_rows"] == 1
    assert result["zero_k_slabs_all_outputs"] == 1
    assert result["groups_4_at_most_2_nonzero_fraction"] == pytest.approx(2 / 3)
    assert result["matrices_2_4_compliant"] == 1
