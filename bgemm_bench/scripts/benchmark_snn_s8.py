#!/usr/bin/env python3
"""Benchmark S8 transposed 8x1 sparse FC2 against S7.2."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.2"
harness.CANDIDATE = "S8"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s8_gpu0_20260808.json"
)


if __name__ == "__main__":
    harness.main()
