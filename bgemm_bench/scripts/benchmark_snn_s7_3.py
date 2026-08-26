#!/usr/bin/env python3
"""Benchmark the S7.3 classifier-tail optimizations against S7.2."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.2"
harness.CANDIDATE = "S7.3"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s7_3_gpu0_20260811.json"
)


if __name__ == "__main__":
    harness.main()
