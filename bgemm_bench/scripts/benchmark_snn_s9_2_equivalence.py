#!/usr/bin/env python3
"""Compare immediate retained-only commit with lazy no-rollback S9.2."""

from __future__ import annotations

import os
from pathlib import Path

import benchmark_snn_s4_3 as benchmark
import benchmark_snn_s5 as harness
import eval_snn_timesteps as evaluation


harness.BASELINE = "S9"
harness.CANDIDATE = "S9.2"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s9_s9_2_equivalence_gpu0.json"
)


def make_variant(
    checkpoint,
    device,
    variant,
    candidate_mode,
    candidate_elide_auxiliary,
    snn_checkpoint=None,
):
    del candidate_mode, candidate_elide_auxiliary
    lazy_commit = variant == "S9.2"
    os.environ["BGEMM_S9_ENABLE"] = "1"
    os.environ["BGEMM_S9_LOCAL_CONSUMER"] = "0"
    os.environ["BGEMM_S9_PROFILE"] = "aggressive"
    os.environ["BGEMM_S9_VERSION"] = "S9.2"
    os.environ["BGEMM_S9_FC2_BLOCKS"] = "0"
    os.environ["BGEMM_S9_TIMESTEPS"] = "*"
    os.environ["BGEMM_S9_DEFER_STATE_COMMIT"] = "1"
    os.environ["BGEMM_S9_LAZY_RETAINED_COMMIT"] = (
        "1" if lazy_commit else "0"
    )
    runtime, snn = benchmark.make_variant(checkpoint, device, "S7.2")
    if snn_checkpoint is not None:
        evaluation.load_asynct_bias_allocation_(snn, snn_checkpoint)
    return runtime, snn


harness.make_variant = make_variant


if __name__ == "__main__":
    harness.main()
