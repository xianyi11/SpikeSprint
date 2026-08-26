#!/usr/bin/env python3
"""Benchmark the shared endpoint S7 DyHT/ST-BIF path against S6."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S6"
harness.CANDIDATE = "S7"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s6_s7_gpu0_20260807.json"
)


if __name__ == "__main__":
    harness.main()
