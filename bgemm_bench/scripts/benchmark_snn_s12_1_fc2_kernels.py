#!/usr/bin/env python3
"""S12 versus S12.1 Orin FC2 exactness and bidirectional microbenchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import benchmark_snn_s12_fc2_kernels as bench


BASELINE = "S12"
CANDIDATE = "S12.1"
TILE = os.environ.get("BGEMM_S12_1_BENCH_TILE", "M32N32").upper()
if TILE not in {"M32N64", "M32N32"}:
    raise ValueError("BGEMM_S12_1_BENCH_TILE must be M32N64 or M32N32")

bench.BASELINE = BASELINE
bench.CANDIDATE = CANDIDATE


def configs() -> dict[str, dict[str, str]]:
    source = bench.__dict__["_s12_source_configs"]()
    # The source helper reads its module-level labels dynamically.  After the
    # wrapper relabels them, its accepted S12 side is named CANDIDATE here.
    baseline = dict(source[CANDIDATE])
    baseline["BGEMM_S12_1_FC2_TILE"] = "0"
    candidate = dict(baseline)
    candidate["BGEMM_S12_1_FC2_TILE"] = TILE
    return {BASELINE: baseline, CANDIDATE: candidate}


bench._s12_source_configs = bench.configs
bench.configs = configs


def ordinary_pair(device):
    operations, keepalive = bench.__dict__["_s12_source_ordinary_pair"](device)
    # S12 and S12.1 are both W4A1 here; only the environment selects the new
    # mainloop/tile cubin.  The source benchmark's baseline operation is W4A2
    # and belongs only to the S11.1->S12 experiment.
    w4a1 = operations[CANDIDATE]
    return {BASELINE: w4a1, CANDIDATE: w4a1}, keepalive


bench._s12_source_ordinary_pair = bench.ordinary_pair
bench.ordinary_pair = ordinary_pair


def output_path() -> Path:
    for index, value in enumerate(sys.argv):
        if value == "--output":
            return Path(sys.argv[index + 1])
        if value.startswith("--output="):
            return Path(value.split("=", 1)[1])
    return Path(__file__).resolve().parents[1] / "results/profiles/snn_s12_1_fc2_orin.json"


if __name__ == "__main__":
    bench.main()
    path = output_path()
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["experiment"] = "snn_s12_vs_s12_1_fc2_orin"
    payload["baseline_variant"] = BASELINE
    payload["candidate_variant"] = CANDIDATE
    payload["s12_1_tile"] = TILE
    payload["resource_contract"] = {
        "baseline_geometry": "M32xN64_K256",
        "candidate_geometry": f"M32xN{32 if TILE == 'M32N32' else 64}_K256",
        "baseline_endpoint_shared_bytes": 18 * 1024,
        "candidate_endpoint_shared_bytes": (
            10 * 1024 if TILE == "M32N32" else 18 * 1024
        ),
        "candidate_launch_bounds_cta_per_sm": 3,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
