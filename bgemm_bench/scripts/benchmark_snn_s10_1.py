#!/usr/bin/env python3
"""Benchmark S10.1 index/address specialization against production S10."""

from __future__ import annotations

import os
from pathlib import Path

import benchmark_snn_s10 as s10


harness = s10.harness
harness.BASELINE = "S10"
harness.CANDIDATE = "S10.1"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s10_s10_1_gpu0_20260812.json"
)

# S10.1 has the same graph/runtime family and math as S10.  It selects distinct
# fixed-shape CUDA templates during graph capture; the historical tiling
# candidates remain available only as explicit ablations.
harness.S75_RUNTIME_LOGICAL_VARIANTS = frozenset(
    (*harness.S75_RUNTIME_LOGICAL_VARIANTS, "S10.1")
)
harness.S752_FUSED_QKV_LOGICAL_VARIANTS = frozenset(
    (*harness.S752_FUSED_QKV_LOGICAL_VARIANTS, "S10.1")
)
harness.S753_FUSED_ENDPOINT_LOGICAL_VARIANTS = frozenset(
    (*harness.S753_FUSED_ENDPOINT_LOGICAL_VARIANTS, "S10.1")
)

S10_1_FLAGS = (
    "BGEMM_S10_1_INDEX_OPT",
    "BGEMM_S10_1_QKV_INDEX",
    "BGEMM_S10_1_FC1_INDEX",
    "BGEMM_S10_1_FC2_INDEX",
    "BGEMM_S10_1_ENDPOINT_PADDING",
    "BGEMM_S10_1_FC1_TAIL_ZERO",
    "BGEMM_S10_1_FC1_K256_PIPELINE",
    "BGEMM_S10_1_FC1_TILE",
    "BGEMM_S10_1_ENDPOINT_TILE",
)
S10_1_INDEX_COMPONENT_FLAGS = (
    "BGEMM_S10_1_QKV_INDEX",
    "BGEMM_S10_1_FC1_INDEX",
    "BGEMM_S10_1_FC2_INDEX",
    "BGEMM_S10_1_ENDPOINT_PADDING",
)
_component_spec = os.environ.get("BGEMM_S10_1_COMPONENTS", "")
S10_1_COMPONENTS = frozenset(
    component.strip().lower()
    for component in _component_spec.split(",")
    if component.strip()
)
_unknown_components = S10_1_COMPONENTS - {
    "fc1",
    "fc1-k256",
    "fc1-m64",
    "fc1-tail",
    "fc2",
}
if _unknown_components:
    raise ValueError(
        "BGEMM_S10_1_COMPONENTS accepts only 'fc1', 'fc1-k256', "
        "'fc1-m64', 'fc1-tail', and 'fc2'; got "
        + ", ".join(sorted(_unknown_components))
    )
_configure_s10 = s10.configure_variant_environment
_make_variant = harness.make_variant


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    # Both graphs inherit the full production S10 feature set. Captured graph
    # nodes then pin the baseline or S10.1 template selected below.
    _configure_s10("S10", candidate_mode, candidate_elide_auxiliary)
    candidate = variant == "S10.1"
    os.environ["BGEMM_S10_1_INDEX_OPT"] = "1" if candidate else "0"
    fc1_k256_candidate = candidate and bool(
        S10_1_COMPONENTS & {"fc1", "fc1-k256"}
    )
    fc1_m64_candidate = candidate and bool(
        S10_1_COMPONENTS & {"fc1", "fc1-m64"}
    )
    fc1_tail_candidate = candidate and "fc1-tail" in S10_1_COMPONENTS
    fc2_candidate = candidate and "fc2" in S10_1_COMPONENTS
    os.environ["BGEMM_S10_1_FC1_TAIL_ZERO"] = (
        "1" if fc1_tail_candidate else "0"
    )
    os.environ["BGEMM_S10_1_FC1_K256_PIPELINE"] = (
        "1" if fc1_k256_candidate else "0"
    )
    os.environ["BGEMM_S10_1_FC1_TILE"] = (
        "M64N32" if fc1_m64_candidate else "M32N64"
    )
    os.environ["BGEMM_S10_1_ENDPOINT_TILE"] = (
        "FC2_M64N32" if fc2_candidate else "M32N64"
    )


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    """Preserve S10 metadata and feature selection for the S10.1 label."""

    variant = args[2] if len(args) > 2 else kwargs["variant"]
    # Keep the logical S10.1 label through the shared constructor.  It invokes
    # configure_variant_environment() a second time before model construction;
    # rewriting the label to S10 here would therefore disable the S10.1 master
    # switch immediately before graph capture.
    runtime, model = _make_variant(*args, **kwargs)
    if variant == "S10.1":
        runtime.metadata["logical_snn_variant"] = "S10.1"
        runtime.metadata["runtime_snn_variant_family"] = "S7.5"
        runtime.metadata["s10_qkv_tail"] = True
        runtime.metadata["s10_all_fused_stbif_vec4"] = True
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_SCOPED_ENVIRONMENT_KEYS, *S10_1_FLAGS))
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_CONFIGURATION_KEYS, *S10_1_FLAGS))
)


if __name__ == "__main__":
    if "--snn-checkpoint" not in __import__("sys").argv:
        raise ValueError("S10.1 requires --snn-checkpoint with bias allocation")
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
    # The accepted S10.1 set is empty: retain each implementation as an
    # explicit ablation, but never enable a measured-negative candidate merely
    # because the master experiment switch is active.
    for flag in S10_1_INDEX_COMPONENT_FLAGS:
        os.environ.setdefault(flag, "0")
    harness.main()
