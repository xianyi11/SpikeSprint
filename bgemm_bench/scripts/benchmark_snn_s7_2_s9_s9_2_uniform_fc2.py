#!/usr/bin/env python3
"""Uniform all-block/all-timestep FC2 comparison for S7.2, S9, and S9.2."""

from pathlib import Path

import benchmark_snn_s7_2_s9_s9_2 as benchmark


benchmark.FC2_BLOCK_SCOPE = "*"
benchmark.TIMESTEP_SCOPE = "*"
benchmark.EXPERIMENT = "snn_s7_2_s9_s9_2_uniform_all_fc2"
benchmark.S92_LAZY_RETAINED_COMMIT = False
benchmark.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s9_s9_2_uniform_all_fc2_gpu0.json"
)


if __name__ == "__main__":
    benchmark.main()
