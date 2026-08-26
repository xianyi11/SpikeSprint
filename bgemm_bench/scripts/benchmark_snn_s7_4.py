#!/usr/bin/env python3
"""Benchmark S7.4 shared-memory and FC2 pipeline changes against S7.3."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.3"
harness.CANDIDATE = "S7.4"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_3_s7_4_gpu0_20260811.json"
)


if __name__ == "__main__":
    harness.main()
