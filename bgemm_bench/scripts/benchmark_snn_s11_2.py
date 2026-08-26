#!/usr/bin/env python3
"""Same-process end-to-end production S11.1 versus S11.2 benchmark.

S11.2 preserves the accepted S11.1 P0/P1/P2 linear kernels and changes only
the recurrent (T2+) ViT-B attention geometry from one M16 row tile per CTA to
two M16 row tiles per M32 CTA.  T1 deliberately retains the S11.1 M16 init
specialization.
"""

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
    Path(__file__).resolve().parents[1] / "results/snn_s11_1_s11_2_gpu0.json"
)

S112_FLAG = "BGEMM_S11_2_AA_M32"
S112_FEATURES = {
    S112_FLAG: "1",
    "attention_init_geometry": "M16",
    "attention_steady_geometry": "M32_two_row_tiles_per_CTA",
}
PRODUCTION_ENVIRONMENT = dict(s11_1.PRODUCTION_ENVIRONMENT)


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    # Both sides use the complete accepted S11.1 linear configuration.  The
    # only candidate delta is the M32 recurrent attention specialization.
    s11_1.configure_variant_environment(
        "S10.3", candidate_mode, candidate_elide_auxiliary
    )
    os.environ[S112_FLAG] = "1" if variant == "S10.3" else "0"


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    variant = args[2] if len(args) > 2 else kwargs["variant"]
    runtime, model = s11_1.make_variant(*args, **kwargs)
    logical = "S11.2" if variant == "S10.3" else "S11.1"
    runtime.metadata["logical_snn_variant"] = logical
    runtime.metadata["s11_1_linear_tail"] = True
    runtime.metadata["s11_2_aa_m32"] = logical == "S11.2"
    runtime.metadata["s11_2_features"] = dict(S112_FEATURES)
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_SCOPED_ENVIRONMENT_KEYS, S112_FLAG))
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_CONFIGURATION_KEYS, S112_FLAG))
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
        "S10": "S11.1",
        "S10.3": "S11.2",
        "S10.3_vs_S10": "S11.2_vs_S11.1",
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
    payload["experiment"] = "snn_s11_1_vs_s11_2_orin_attention_m32"
    payload["baseline_variant"] = "S11.1"
    payload["candidate_variant"] = "S11.2"
    payload["s11_2_features"] = dict(S112_FEATURES)
    output_path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    if (
        "--snn-checkpoint" not in sys.argv
        and "--help" not in sys.argv
        and "-h" not in sys.argv
    ):
        raise ValueError("S11.2 requires --snn-checkpoint with bias allocation")
    os.environ.update(PRODUCTION_ENVIRONMENT)
    harness.main()
    _publish_logical_labels(_published_output_path())
