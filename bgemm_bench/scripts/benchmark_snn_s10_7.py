#!/usr/bin/env python3
"""Same-process end-to-end S10.6 versus S10.7 fusion-tail benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import benchmark_snn_s10_6 as s10_6


harness = s10_6.harness
harness.BASELINE = "S10"
harness.CANDIDATE = "S10.3"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s10_6_s10_7_fusion_tail_gpu0.json"
)

S10_6_FLAGS = {
    "BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1",
    "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "1",
    "BGEMM_S10_6_TRACE_STORE_SKIP": "1",
    "BGEMM_S10_6_FC1_PREFETCH": "CHUNKED",
    "BGEMM_S10_6_FC1_PAIR_BARRIER": "0",
    "BGEMM_S10_6_QKV_V_DIRECT_PACK": "0",
    "BGEMM_S10_6_FC1_INIT_STATE_ELIDE": "0",
}
S10_7_FLAGS = {
    "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
    "BGEMM_S10_7_ENDPOINT_HALF4_IO": "0",
    "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH": "0",
    "BGEMM_S10_7_REGISTER_OWNER": "1",
    "BGEMM_S10_7_FC1_REGISTER_OWNER": "1",
}


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    s10_6.s10_4.s10_3._configure_s10(
        "S10", candidate_mode, candidate_elide_auxiliary
    )
    os.environ[s10_6.s10_4.S10_3_FLAG] = "1"
    os.environ[s10_6.s10_4.S10_4_FLAG] = "1"
    os.environ.update(S10_6_FLAGS)
    enabled = variant == "S10.3"
    for name, value in S10_7_FLAGS.items():
        os.environ[name] = value if enabled else "0"


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    variant = args[2] if len(args) > 2 else kwargs["variant"]
    runtime, model = s10_6.s10_4.s10_3._make_variant(*args, **kwargs)
    logical = "S10.7" if variant == "S10.3" else "S10.6"
    runtime.metadata["logical_snn_variant"] = logical
    runtime.metadata["runtime_snn_variant_family"] = "S7.5"
    runtime.metadata["s10_qkv_tail"] = True
    runtime.metadata["s10_all_fused_stbif_vec4"] = True
    runtime.metadata["s10_3_aa_int4"] = True
    runtime.metadata["s10_4_aa_compact"] = True
    runtime.metadata["s10_6_fusion_tail"] = True
    runtime.metadata["s10_6_features"] = dict(S10_6_FLAGS)
    runtime.metadata["s10_7_fusion_tail"] = logical == "S10.7"
    runtime.metadata["s10_7_features"] = dict(S10_7_FLAGS)
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys(
        (
            *harness._VARIANT_SCOPED_ENVIRONMENT_KEYS,
            *S10_6_FLAGS,
            *S10_7_FLAGS,
        )
    )
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys(
        (
            *harness._VARIANT_CONFIGURATION_KEYS,
            *S10_6_FLAGS,
            *S10_7_FLAGS,
        )
    )
)


def _published_output_path() -> Path:
    if "--output" in sys.argv:
        index = sys.argv.index("--output")
        if index + 1 >= len(sys.argv):
            raise ValueError("--output requires a path")
        return Path(sys.argv[index + 1])
    for argument in sys.argv[1:]:
        if argument.startswith("--output="):
            return Path(argument.split("=", 1)[1])
    return harness.DEFAULT_OUTPUT


def _relabel_variant_keys(value: Any) -> Any:
    key_mapping = {
        "S10": "S10.6",
        "S10.3": "S10.7",
        "S10.3_vs_S10": "S10.7_vs_S10.6",
    }
    if isinstance(value, dict):
        return {
            key_mapping.get(key, key): _relabel_variant_keys(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_relabel_variant_keys(item) for item in value]
    if isinstance(value, str):
        return key_mapping.get(value, value)
    return value


def _publish_logical_labels(output_path: Path) -> None:
    payload = _relabel_variant_keys(
        json.loads(output_path.read_text(encoding="utf-8"))
    )
    payload["experiment"] = "snn_s10_6_vs_s10_7_fusion_tail"
    payload["baseline_variant"] = "S10.6"
    payload["candidate_variant"] = "S10.7"
    output_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    if (
        "--snn-checkpoint" not in sys.argv
        and "--help" not in sys.argv
        and "-h" not in sys.argv
    ):
        raise ValueError("S10.7 requires --snn-checkpoint with bias allocation")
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
            "BGEMM_S6_FC1_STATE_PREFETCH": "1",
            "BGEMM_S9_ENABLE": "0",
            "BGEMM_S9_LOCAL_CONSUMER": "0",
            "BGEMM_S9_DEFER_STATE_COMMIT": "0",
            "BGEMM_S9_LAZY_RETAINED_COMMIT": "0",
            "BGEMM_S9_BATCHED_RETAINED_COMMIT": "0",
            "BGEMM_S9_FC1_GATED_COMMIT": "0",
        }
    )
    harness.main()
    _publish_logical_labels(_published_output_path())
