#!/usr/bin/env python3
"""Same-process end-to-end S10.3 versus S10.4 compact-AA benchmark."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import benchmark_snn_s10_3 as s10_3


harness = s10_3.harness
# Reuse the harness's recognized S10/S10.3 keys internally. Metadata records
# the actual logical pair as S10.3/S10.4.
harness.BASELINE = "S10"
harness.CANDIDATE = "S10.3"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s10_3_s10_4_compact_aa_gpu0.json"
)

S10_3_FLAG = "BGEMM_S10_3_AA_INT4"
S10_4_FLAG = "BGEMM_S10_4_AA_COMPACT"


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    s10_3._configure_s10("S10", candidate_mode, candidate_elide_auxiliary)
    os.environ[S10_3_FLAG] = "1"
    os.environ[S10_4_FLAG] = "1" if variant == "S10.3" else "0"


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    variant = args[2] if len(args) > 2 else kwargs["variant"]
    runtime, model = s10_3._make_variant(*args, **kwargs)
    logical = "S10.4" if variant == "S10.3" else "S10.3"
    runtime.metadata["logical_snn_variant"] = logical
    runtime.metadata["runtime_snn_variant_family"] = "S7.5"
    runtime.metadata["s10_qkv_tail"] = True
    runtime.metadata["s10_all_fused_stbif_vec4"] = True
    runtime.metadata["s10_3_aa_int4"] = True
    runtime.metadata["s10_4_aa_compact"] = logical == "S10.4"
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_SCOPED_ENVIRONMENT_KEYS, S10_4_FLAG))
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_CONFIGURATION_KEYS, S10_4_FLAG))
)


if __name__ == "__main__":
    if (
        "--snn-checkpoint" not in sys.argv
        and "--help" not in sys.argv
        and "-h" not in sys.argv
    ):
        raise ValueError("S10.4 requires --snn-checkpoint with bias allocation")
    os.environ.update(
        {
            "BGEMM_S73_HEAD_ACCUMULATION": "decision",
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
