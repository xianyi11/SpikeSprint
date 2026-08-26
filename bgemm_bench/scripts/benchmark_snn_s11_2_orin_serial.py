#!/usr/bin/env python3
"""Capacity-safe single-variant S11.1/S11.2 benchmark for Jetson Orin.

Each invocation holds only one model.  Run S11.1 and S11.2 in fresh processes
and merge them with ``merge_snn_s11_2_orin_serial.py``.
"""

from __future__ import annotations

import benchmark_snn_s11_1_orin_serial as serial
import benchmark_snn_s11_2 as experiment


serial.experiment = experiment
serial.harness = experiment.harness
serial.benchmark = experiment.harness.benchmark
serial.graph_benchmark = experiment.harness.graph_benchmark
serial.LOGICAL_TO_INTERNAL = {
    "S11.1": experiment.harness.BASELINE,
    "S11.2": experiment.harness.CANDIDATE,
}


if __name__ == "__main__":
    serial.main()
