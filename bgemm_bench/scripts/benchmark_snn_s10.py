#!/usr/bin/env python3
"""Benchmark all S10 fused-neuron optimizations against S7.5.3."""

from __future__ import annotations

import os
from pathlib import Path

import benchmark_snn_s5 as harness


harness.BASELINE = "S7.5.3"
harness.CANDIDATE = "S10"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s7_5_3_s10_gpu0_20260812.json"
)


S10_ALL_FUSED_FLAG = "BGEMM_S10_FUSED_STBIF_VEC4"
S10_REJECTED_CANDIDATE_FLAGS = (
    "BGEMM_S10_FC1_VEC4",
    "BGEMM_S10_ENDPOINT_VEC4",
)
_configure_variant_environment = harness.configure_variant_environment


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    """Select both S10 features atomically for each captured variant."""

    _configure_variant_environment(
        variant, candidate_mode, candidate_elide_auxiliary
    )
    os.environ[S10_ALL_FUSED_FLAG] = "1" if variant == "S10" else "0"
    # Both candidates remain available to the standalone rejection harness,
    # but the production S10 graph must not inherit them from the caller's
    # shell: FC1 is already lane-parallel and endpoint already uses half2/char4.
    for flag in S10_REJECTED_CANDIDATE_FLAGS:
        os.environ[flag] = "0"


# benchmark_snn_s5 owns the shared Device-Tail protocol.  Its context manager
# resolves this global function at runtime, so replacing it keeps both flags
# scoped through model construction and graph capture without duplicating the
# end-to-end harness here.
harness.configure_variant_environment = configure_variant_environment
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys(
        (
            *harness._VARIANT_SCOPED_ENVIRONMENT_KEYS,
            S10_ALL_FUSED_FLAG,
            *S10_REJECTED_CANDIDATE_FLAGS,
        )
    )
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys(
        (
            *harness._VARIANT_CONFIGURATION_KEYS,
            S10_ALL_FUSED_FLAG,
            *S10_REJECTED_CANDIDATE_FLAGS,
        )
    )
)


if __name__ == "__main__":
    os.environ.update(
        {
            # Preserve the canonical S7.5.3 kernel configuration.  The harness
            # scopes both S10 flags separately for baseline and candidate.
            "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
            "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
            "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
            "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
            "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
            "BGEMM_S7_5_FC2_A_REUSE": "1",
            "BGEMM_S7_5_FC1_A_REUSE": "1",
            "BGEMM_S7_5_FC1_STEADY_A_REUSE": "1",
            "BGEMM_S7_5_3_FUSE_PROJECTION": "1",
            "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1": "1",
            "BGEMM_S9_ENABLE": "0",
            "BGEMM_S9_LOCAL_CONSUMER": "0",
            "BGEMM_S9_DEFER_STATE_COMMIT": "0",
            "BGEMM_S9_LAZY_RETAINED_COMMIT": "0",
            "BGEMM_S9_BATCHED_RETAINED_COMMIT": "0",
            "BGEMM_S9_FC1_GATED_COMMIT": "0",
        }
    )
    harness.main()
