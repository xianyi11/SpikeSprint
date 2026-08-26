#!/usr/bin/env python3
"""Same-process end-to-end production S11.1 versus S12 benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import benchmark_snn_s11_1 as s11_1


harness = s11_1.harness
harness.BASELINE = "S10"
harness.CANDIDATE = "S10.3"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "results/snn_s11_1_s12_gpu0.json"
)

S12_FLAGS = {
    "BGEMM_S12_FC1_T1_POSITIVE_ONLY": "1",
    "BGEMM_S12_FC2_T1_W4A1": "1",
}
PRODUCTION_ENVIRONMENT = dict(s11_1.PRODUCTION_ENVIRONMENT)


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    # Both variants retain the complete accepted S11.1 P0/P1/P2 setup.
    # S12 changes only the paired T1 FC1/FC2 dataflow.
    s11_1.configure_variant_environment(
        "S10.3", candidate_mode, candidate_elide_auxiliary
    )
    enabled = variant == "S10.3"
    for name in S12_FLAGS:
        os.environ[name] = "1" if enabled else "0"


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    variant = args[2] if len(args) > 2 else kwargs["variant"]
    runtime, model = s11_1.make_variant(*args, **kwargs)
    logical = "S12" if variant == "S10.3" else "S11.1"
    runtime.metadata["logical_snn_variant"] = logical
    runtime.metadata["s11_1_linear_tail"] = True
    runtime.metadata["s12_t1_w4a1"] = logical == "S12"
    runtime.metadata["s12_features"] = {
        name: os.environ.get(name, "0") for name in S12_FLAGS
    }
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_SCOPED_ENVIRONMENT_KEYS, *S12_FLAGS))
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_CONFIGURATION_KEYS, *S12_FLAGS))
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
    mapping = {
        "S10": "S11.1",
        "S10.3": "S12",
        "S10.3_vs_S10": "S12_vs_S11.1",
    }
    if isinstance(value, dict):
        return {
            mapping.get(key, key): _relabel_variant_keys(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_relabel_variant_keys(item) for item in value]
    if isinstance(value, str):
        return mapping.get(value, value)
    return value


def _publish_logical_labels(output_path: Path) -> None:
    payload = _relabel_variant_keys(
        json.loads(output_path.read_text(encoding="utf-8"))
    )
    payload["experiment"] = "snn_s11_1_vs_s12_t1_positive_w4a1"
    payload["baseline_variant"] = "S11.1"
    payload["candidate_variant"] = "S12"
    payload["s12_features"] = dict(S12_FLAGS)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if (
        "--snn-checkpoint" not in sys.argv
        and "--help" not in sys.argv
        and "-h" not in sys.argv
    ):
        raise ValueError("S12 requires --snn-checkpoint with bias allocation")
    os.environ.update(PRODUCTION_ENVIRONMENT)
    harness.main()
    _publish_logical_labels(_published_output_path())
