#!/usr/bin/env python3
"""Benchmark the S6 W4A2 linear path against S5 on one GPU."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S5"
harness.CANDIDATE = "S6"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s5_s6_gpu0_20260807.json"
)


if __name__ == "__main__":
    harness.main()
