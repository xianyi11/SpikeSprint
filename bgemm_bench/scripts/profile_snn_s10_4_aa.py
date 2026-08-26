#!/usr/bin/env python3
"""Launch one S10.4 T1 and one steady AA kernel for Nsight Compute."""

from __future__ import annotations

import argparse

import torch

import benchmark_snn_s10_4_aa as s10_4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    inputs = s10_4.bench.build_inputs(device, 20260813104, 2)
    runtime = s10_4.bench.new_runtime(device, 17)
    for step_input in inputs:
        s10_4.run_step(17, step_input, runtime)
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
