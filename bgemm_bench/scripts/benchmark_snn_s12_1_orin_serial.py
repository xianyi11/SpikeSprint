#!/usr/bin/env python3
"""Capacity-safe single-model S12/S12.1 benchmark for Jetson Orin."""

from __future__ import annotations

import benchmark_snn_s11_1_orin_serial as serial
import benchmark_snn_s12_1 as experiment


serial.experiment = experiment
serial.harness = experiment.harness
serial.benchmark = experiment.harness.benchmark
serial.graph_benchmark = experiment.harness.graph_benchmark
serial.LOGICAL_TO_INTERNAL = {
    "S12": experiment.harness.BASELINE,
    "S12.1": experiment.harness.CANDIDATE,
}


if __name__ == "__main__":
    serial.main()
