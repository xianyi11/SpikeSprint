#!/usr/bin/env python3
"""Benchmark exact no-rollback S9.2 scheduling on every T1--T8 timestep."""

from __future__ import annotations

import os
from pathlib import Path

import benchmark_snn_s4_3 as benchmark
import benchmark_snn_s5 as harness
import eval_snn_timesteps as evaluation


harness.BASELINE = "S7.2"
harness.CANDIDATE = "S9.2"
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_2_s9_2_all_timesteps_no_rollback_gpu0.json"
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
    enabled = variant == "S9.2"
    os.environ["BGEMM_S9_ENABLE"] = "1" if enabled else "0"
    os.environ["BGEMM_S9_LOCAL_CONSUMER"] = "0"
    os.environ["BGEMM_S9_PROFILE"] = "aggressive"
    os.environ["BGEMM_S9_VERSION"] = "S9.2"
    # Preserve the accepted aggressive scheduling domain from S9: block 0 on
    # every timestep. Enabling all twelve FC2 layers pays twelve producer-tag
    # costs and is a separate negative ablation, not the S9.2 candidate.
    os.environ["BGEMM_S9_FC2_BLOCKS"] = "0"
    os.environ["BGEMM_S9_TIMESTEPS"] = "*"
    # S9.2 never commits a candidate spike before tag selection.  The fused
    # FC1 stores accumulated membrane state; FC2 consumes only retained bits;
    # the next FC1 state load commits those retained bits. This is equivalent
    # to immediate retained-only commit and contains no rollback operation.
    os.environ["BGEMM_S9_DEFER_STATE_COMMIT"] = "1"
    os.environ["BGEMM_S9_LAZY_RETAINED_COMMIT"] = "1"
    runtime, snn = benchmark.make_variant(checkpoint, device, "S7.2")
    if snn_checkpoint is not None:
        evaluation.load_asynct_bias_allocation_(snn, snn_checkpoint)
    return runtime, snn


harness.make_variant = make_variant


if __name__ == "__main__":
    harness.main()
