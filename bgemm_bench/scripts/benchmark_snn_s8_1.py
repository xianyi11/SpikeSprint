#!/usr/bin/env python3
"""Benchmark S8.1 INT4 M16xK64 bitmap skipping against S7.2."""

from __future__ import annotations

from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.2"
harness.CANDIDATE = "S8.1"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s8_1_int4_k64_gpu0_20260811.json"
)


if __name__ == "__main__":
    harness.main()
