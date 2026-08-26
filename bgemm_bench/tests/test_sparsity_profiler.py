from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/profile_snn_sparsity.py"
SPEC = importlib.util.spec_from_file_location("profile_snn_sparsity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


def test_plane_block_stats_counts_signed_planes_and_empty_blocks():
    tensor = torch.tensor([[1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    stats = profile.plane_block_stats(tensor, ((1, 2),))

    assert stats["elements"] == 8
    assert stats["positive"] == 1
    assert stats["negative"] == 1
    assert stats["nonzero"] == 2
    assert stats["zero_rows"] == 1
    assert stats["blocks_1x2_union"] == 4
    assert stats["empty_blocks_1x2_union"] == 2
    assert stats["empty_blocks_1x2_positive"] == 3
    assert stats["empty_blocks_1x2_negative"] == 3
    assert stats["active_channel_union_1_sum"] == 2


def test_plane_block_stats_includes_padding_as_empty_activity():
    tensor = torch.ones((3, 3))
    stats = profile.plane_block_stats(tensor, ((2, 2),))

    assert stats["blocks_2x2_union"] == 4
    assert stats["empty_blocks_2x2_union"] == 0
    assert stats["empty_blocks_2x2_negative"] == 4


def test_matrix_block_stats_keeps_leading_matrices_independent():
    tensor = torch.zeros((2, 3, 3))
    tensor[0, 0, 0] = 1
    stats = profile.matrix_block_stats(tensor, block=2)

    assert stats["matrix_blocks_2x2"] == 8
    assert stats["empty_matrix_blocks_2x2"] == 7


def test_aggregate_rows_computes_activity_fractions():
    rows = [
        {
            "kind": "aw",
            "operator": "fc2",
            "operand": "activation_delta",
            "timestep": 1,
            "elements": 8,
            "positive": 1,
            "negative": 1,
            "nonzero": 2,
            "rows": 2,
            "zero_rows": 1,
            "blocks_1x2_union": 4,
            "empty_blocks_1x2_union": 2,
            "active_channel_union_1_sum": 2,
            "active_channel_union_1_groups": 2,
        },
        {
            "kind": "aw",
            "operator": "fc2",
            "operand": "activation_delta",
            "timestep": 1,
            "elements": 8,
            "positive": 0,
            "negative": 0,
            "nonzero": 0,
            "rows": 2,
            "zero_rows": 2,
            "blocks_1x2_union": 4,
            "empty_blocks_1x2_union": 4,
            "active_channel_union_1_sum": 0,
            "active_channel_union_1_groups": 2,
        },
    ]
    result = profile.aggregate_rows(rows)

    assert len(result) == 1
    assert result[0]["calls"] == 2
    assert result[0]["nonzero_fraction"] == pytest.approx(0.125)
    assert result[0]["zero_row_fraction"] == pytest.approx(0.75)
    assert result[0]["empty_blocks_1x2_union_fraction"] == pytest.approx(0.75)
    assert result[0]["active_channel_union_1_mean"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("kind", "operator", "operand", "expected"),
    [
        ("aw", "blocks.2.attn.qkv", "activation_delta", "qkv"),
        ("aw", "blocks.2.mlp.fc2.0", "activation_delta", "fc2"),
        ("aw", "head", "activation_delta", "head"),
        ("aa", "blocks.2.attn.qk", "k_delta", "k_delta"),
    ],
)
def test_operator_family(kind, operator, operand, expected):
    assert profile.operator_family(
        {"kind": kind, "operator": operator, "operand": operand}
    ) == expected
