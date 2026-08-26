#!/usr/bin/env python3
"""Same-process end-to-end S12 versus Orin-specialized S12.1 benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import benchmark_snn_s12 as s12


harness = s12.harness
harness.BASELINE = "S10"
harness.CANDIDATE = "S10.3"
harness.__doc__ = __doc__
harness.DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "results/snn_s12_s12_1_orin.json"
)

S12_FLAGS = dict(s12.S12_FLAGS)
S121_KEY = "BGEMM_S12_1_FC2_TILE"
S121_TILE = os.environ.get("BGEMM_S12_1_PRODUCTION_TILE", "M32N32").upper()
if S121_TILE not in {"M32N64", "M32N32"}:
    raise ValueError("BGEMM_S12_1_PRODUCTION_TILE must be M32N64 or M32N32")
PRODUCTION_ENVIRONMENT = dict(s12.PRODUCTION_ENVIRONMENT)


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    # Both sides are the complete accepted S11.1+S12 stack.  The only delta
    # is the S12.1 T1/K3072 FC2 cubin selected for the candidate.
    s12.s11_1.configure_variant_environment(
        "S10.3", candidate_mode, candidate_elide_auxiliary
    )
    for name in S12_FLAGS:
        os.environ[name] = "1"
    os.environ[S121_KEY] = S121_TILE if variant == "S10.3" else "0"


harness.configure_variant_environment = configure_variant_environment


def make_variant(*args, **kwargs):
    requested = args[2] if len(args) > 2 else kwargs["variant"]
    # Keep the original internal label. The shared base builder calls the
    # process-global configuration hook again; rewriting S10 -> S10.3 here
    # would silently turn the baseline graph into the S12.1 graph.
    runtime, model = s12.make_variant(*args, **kwargs)
    logical = "S12.1" if requested == "S10.3" else "S12"
    runtime.metadata["logical_snn_variant"] = logical
    runtime.metadata["s12_t1_w4a1"] = True
    runtime.metadata["s12_1_fc2_tile"] = (
        S121_TILE if logical == "S12.1" else "0"
    )
    return runtime, model


harness.make_variant = make_variant
harness._VARIANT_SCOPED_ENVIRONMENT_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_SCOPED_ENVIRONMENT_KEYS, *S12_FLAGS, S121_KEY))
)
harness._VARIANT_CONFIGURATION_KEYS = tuple(
    dict.fromkeys((*harness._VARIANT_CONFIGURATION_KEYS, *S12_FLAGS, S121_KEY))
)


def _published_output_path() -> Path:
    if "--output" in sys.argv:
        index = sys.argv.index("--output")
        return Path(sys.argv[index + 1])
    for argument in sys.argv[1:]:
        if argument.startswith("--output="):
            return Path(argument.split("=", 1)[1])
    return harness.DEFAULT_OUTPUT


def _relabel(value: Any) -> Any:
    mapping = {
        "S10": "S12",
        "S10.3": "S12.1",
        "S10.3_vs_S10": "S12.1_vs_S12",
    }
    if isinstance(value, dict):
        return {mapping.get(key, key): _relabel(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relabel(item) for item in value]
    if isinstance(value, str):
        return mapping.get(value, value)
    return value


def _publish(path: Path) -> None:
    payload = _relabel(json.loads(path.read_text(encoding="utf-8")))
    payload["experiment"] = "snn_s12_vs_s12_1_orin_fc2"
    payload["baseline_variant"] = "S12"
    payload["candidate_variant"] = "S12.1"
    payload["s12_1_features"] = {
        "positive_A_reuse": True,
        "FC2_tile": S121_TILE,
        "scope": "T1_K3072_fused_and_ordinary_FC2_only",
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if (
        "--snn-checkpoint" not in sys.argv
        and "--help" not in sys.argv
        and "-h" not in sys.argv
    ):
        raise ValueError("S12.1 requires --snn-checkpoint with bias allocation")
    os.environ.update(PRODUCTION_ENVIRONMENT)
    harness.main()
    _publish(_published_output_path())
