#!/usr/bin/env python3
"""Benchmark S7.2 integer AA cutoffs and K256 W4A2 pipeline against S7.1."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.1"
harness.CANDIDATE = "S7.2"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_1_s7_2_gpu0_20260807.json"
)


if __name__ == "__main__":
    harness.main()
