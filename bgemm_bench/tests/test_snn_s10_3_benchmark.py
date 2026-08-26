from __future__ import annotations

import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_snn_s10_3_aa import (  # noqa: E402
    pack_cumulative_qkv_s4,
    pack_signed_int4_pairs,
)


def test_signed_int4_pair_layout_uses_low_then_high_nibble():
    values = torch.tensor(
        [[-8, -1, 0, 7, 1, -2]], dtype=torch.int8
    )
    packed = pack_signed_int4_pairs(values)

    assert packed.dtype == torch.uint8
    assert packed.tolist() == [[0xF8, 0x70, 0xE1]]


def test_qkv_pack_builds_q_rowmajor_and_kv_fragment_major_layout():
    cumulative = torch.zeros((3, 2, 208, 64), dtype=torch.int8)
    cumulative[0, 1, 7, 2:4] = torch.tensor([-3, 5], dtype=torch.int8)
    cumulative[2, 1, 3, 5] = -2
    cumulative[2, 1, 207, 5] = 7

    qk_s4, v_s4_t = pack_cumulative_qkv_s4(cumulative)

    assert qk_s4.shape == (2, 2, 208, 32)
    assert v_s4_t.shape == (2, 64, 128)
    assert qk_s4[0, 1, 7, 1].item() == 0x5D
    k_rowmajor = (
        qk_s4[1].view(2, 26, 2, 8, 4, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(2, 208, 32)
    )
    assert not bool(k_rowmajor.count_nonzero())
    # Decode the consumer-native [N8,K64,half,lane] fragment layout.
    v_rowmajor = (
        v_s4_t.view(2, 8, 4, 2, 8, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .reshape(2, 64, 128)
    )
    # Token 3 is the high nibble of the second packed token pair.
    assert v_rowmajor[1, 5, 1].item() == 0xE0
    # Token 207 is the high nibble of pair 206/207.
    assert v_rowmajor[1, 5, 103].item() == 0x70
    assert not bool(v_rowmajor[:, :, 104:].count_nonzero())
