#!/usr/bin/env python3
"""Compile and measure the S11.1 shared-fragment ldmatrix probe."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR
        / "results/profiles/snn_s11_1_ldmatrix_probe_gpu0.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = REPO_DIR / "scripts/s11_1_ldmatrix_probe.cu"
    with tempfile.TemporaryDirectory(prefix="s11_1_ldmatrix_") as directory:
        executable = Path(directory) / "probe"
        subprocess.run(
            [
                "/usr/local/cuda/bin/nvcc",
                "-O3",
                "-arch=sm_89",
                str(source),
                "-o",
                str(executable),
            ],
            check=True,
        )
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
        completed = subprocess.run(
            [str(executable)],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
    measurement = json.loads(completed.stdout)
    payload = {
        "schema_version": 1,
        "experiment": "snn_s11_1_ldmatrix_b1_fragment_probe",
        "gpu": args.gpu,
        "source": str(source),
        "fragment_bytes_per_warp": 512,
        "repeats_per_kernel": 1024,
        "blocks": 256,
        "rounds": 100,
        "measurement": measurement,
        "decision": (
            "reject" if measurement["ldmatrix_over_direct"] >= 1.0
            else "accept"
        ),
        "reason": (
            "b1 BMMA expects the existing lane fragment; ldmatrix is slower "
            "before the additional lane/register permutation is paid"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
