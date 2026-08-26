#!/usr/bin/env python3
"""Same-process end-to-end S10.7 versus production S11 benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import benchmark_snn_s10_7 as s107


harness = s107.harness
harness.BASELINE = "S10"
harness.CANDIDATE = "S10.3"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/snn_s10_7_s11_custom_owner_gpu0.json"
)

S11_FLAGS = {
    "BGEMM_S11_CUSTOM_OWNER": "1",
    "BGEMM_S11_FC1_INIT_OWNER": "0",
    "BGEMM_S11_PROJECTION_OWNER": "1",
    "BGEMM_S11_QKV_OWNER": "0",
}


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    # Both sides inherit the complete production S10.7 configuration. S11
    # changes only the compile-time owner specializations selected below.
    s107.configure_variant_environment(
        "S10.3", candidate_mode, candidate_elide_auxiliary
    )
    enabled = variant == "S10.3"
    for name, value in S11_FLAGS.items():
        os.environ[name] = value if enabled else "0"


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    variant = args[2] if len(args) > 2 else kwargs["variant"]
    runtime, model = s107.make_variant(*args, **kwargs)
    logical = "S11" if variant == "S10.3" else "S10.7"
    runtime.metadata["logical_snn_variant"] = logical
    runtime.metadata["s10_7_fusion_tail"] = True
    runtime.metadata["s11_custom_accumulator_owner"] = logical == "S11"
    runtime.metadata["s11_features"] = dict(S11_FLAGS)
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_SCOPED_ENVIRONMENT_KEYS, *S11_FLAGS))
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_CONFIGURATION_KEYS, *S11_FLAGS))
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
        "S10": "S10.7",
        "S10.3": "S11",
        "S10.3_vs_S10": "S11_vs_S10.7",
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
    payload["experiment"] = "snn_s10_7_vs_s11_custom_accumulator_owner"
    payload["baseline_variant"] = "S10.7"
    payload["candidate_variant"] = "S11"
    payload["s11_features"] = dict(S11_FLAGS)
    output_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    if (
        "--snn-checkpoint" not in sys.argv
        and "--help" not in sys.argv
        and "-h" not in sys.argv
    ):
        raise ValueError("S11 requires --snn-checkpoint with bias allocation")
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
