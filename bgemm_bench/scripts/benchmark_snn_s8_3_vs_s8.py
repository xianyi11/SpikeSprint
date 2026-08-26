#!/usr/bin/env python3
"""Benchmark S8.3 M32-union FC2 against the final S8 row-slab path."""

from __future__ import annotations

from pathlib import Path

if __package__:
    from bgemm_bench.scripts import benchmark_snn_s5 as harness
else:
    import benchmark_snn_s5 as harness


harness.BASELINE = "S8"
harness.CANDIDATE = "S8.3"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s8_s8_3_gpu0_20260810.json"
)


if __name__ == "__main__":
    harness.main()
