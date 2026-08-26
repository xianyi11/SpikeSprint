#!/usr/bin/env python3
"""Benchmark S7.2 against the bit-exact S7 numerical baseline."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7"
harness.CANDIDATE = "S7.2"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_s7_2_exact_gpu0_20260807.json"
)


if __name__ == "__main__":
    harness.main()
