#!/usr/bin/env python3
"""Benchmark S8.3 M32 four-M8 union FC2 against S7.2."""

from __future__ import annotations

from pathlib import Path

if __package__:
    from bgemm_bench.scripts import benchmark_snn_s5 as harness
else:
    import benchmark_snn_s5 as harness


harness.BASELINE = "S7.2"
harness.CANDIDATE = "S8.3"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s8_3_gpu0_20260810.json"
)


if __name__ == "__main__":
    harness.main()
