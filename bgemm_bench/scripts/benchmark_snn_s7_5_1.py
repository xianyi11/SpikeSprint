#!/usr/bin/env python3
"""Benchmark S7.5.1 unfused FC1 against the fused S7.5 baseline."""

from __future__ import annotations

import os
from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.5"
harness.CANDIDATE = "S7.5.1"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_5_s7_5_1_gpu0_20260811.json"
)


if __name__ == "__main__":
    os.environ.update(
        {
            "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
            "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
            "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
            "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
            "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
            "BGEMM_S7_5_FC2_A_REUSE": "1",
            "BGEMM_S7_5_FC1_A_REUSE": "1",
            "BGEMM_S7_5_FC1_STEADY_A_REUSE": "1",
        }
    )
    harness.main()
