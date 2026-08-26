#!/usr/bin/env python3
"""Summarize Nsight Compute P1 single-operator reports into one JSON."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from profile_qann_p1_single_operator import TARGETS  # noqa: E402


TARGET_ORDER = tuple(TARGETS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def number(value: str) -> float | int | None:
    value = value.strip().replace(",", "")
    if not value:
        return None
    parsed = float(value)
    return int(parsed) if parsed.is_integer() else parsed


def short_kernel_name(name: str) -> str:
    base = name.split("(", 1)[0].rsplit("::", 1)[-1]
    return base.replace("<__half>", "_fp16")


def metric(
    rows: list[dict[str, str]], section: str, name: str
) -> float | int | None:
    matches = [
        row["Metric Value"]
        for row in rows
        if row["Section Name"] == section and row["Metric Name"] == name
    ]
    if len(matches) != 1:
        return None
    return number(matches[0])


def parse_details(path: Path) -> list[dict[str, object]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        kernel_name = row["Kernel Name"]
        if kernel_name:
            grouped.setdefault(kernel_name, []).append(row)
    kernels = []
    for kernel_name, kernel_rows in grouped.items():
        first = kernel_rows[0]
        kernels.append(
            {
                "kernel": kernel_name,
                "short_kernel": short_kernel_name(kernel_name),
                "block_size": first["Block Size"],
                "grid_size": first["Grid Size"],
                "duration_us": metric(
                    kernel_rows,
                    "GPU Speed Of Light Throughput",
                    "Duration",
                ),
                "compute_throughput_percent": metric(
                    kernel_rows,
                    "GPU Speed Of Light Throughput",
                    "Compute (SM) Throughput",
                ),
                "memory_throughput_percent": metric(
                    kernel_rows,
                    "GPU Speed Of Light Throughput",
                    "Memory Throughput",
                ),
                "dram_throughput_percent": metric(
                    kernel_rows,
                    "GPU Speed Of Light Throughput",
                    "DRAM Throughput",
                ),
                "l1_tex_throughput_percent": metric(
                    kernel_rows,
                    "GPU Speed Of Light Throughput",
                    "L1/TEX Cache Throughput",
                ),
                "l2_throughput_percent": metric(
                    kernel_rows,
                    "GPU Speed Of Light Throughput",
                    "L2 Cache Throughput",
                ),
                "memory_bandwidth_gbyte_per_second": metric(
                    kernel_rows,
                    "Memory Workload Analysis",
                    "Memory Throughput",
                ),
                "l1_tex_hit_rate_percent": metric(
                    kernel_rows,
                    "Memory Workload Analysis",
                    "L1/TEX Hit Rate",
                ),
                "l2_hit_rate_percent": metric(
                    kernel_rows,
                    "Memory Workload Analysis",
                    "L2 Hit Rate",
                ),
                "achieved_occupancy_percent": metric(
                    kernel_rows, "Occupancy", "Achieved Occupancy"
                ),
                "registers_per_thread": metric(
                    kernel_rows,
                    "Launch Statistics",
                    "Registers Per Thread",
                ),
                "waves_per_sm": metric(
                    kernel_rows, "Launch Statistics", "Waves Per SM"
                ),
                "no_eligible_percent": metric(
                    kernel_rows,
                    "Scheduler Statistics",
                    "No Eligible",
                ),
                "executed_instructions": metric(
                    kernel_rows,
                    "Instruction Statistics",
                    "Executed Instructions",
                ),
            }
        )
    return kernels


def parse_raw_metrics(report: Path) -> dict[str, dict[str, object]]:
    completed = subprocess.run(
        [
            "ncu",
            "--import",
            str(report),
            "--page",
            "raw",
            "--csv",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = csv.DictReader(io.StringIO(completed.stdout))
    result = {}
    for row in rows:
        kernel_name = row.get("Kernel Name", "")
        if not kernel_name:
            continue
        stalls = {}
        for metric_name, value in row.items():
            prefix = "smsp__average_warps_issue_stalled_"
            suffix = "_per_issue_active.ratio"
            if (
                metric_name
                and metric_name.startswith(prefix)
                and metric_name.endswith(suffix)
                and value
            ):
                stall_name = metric_name[len(prefix) : -len(suffix)]
                stalls[stall_name] = float(value)
        result[kernel_name] = {
            "imma_active_percent": number(
                row.get(
                    "sm__pipe_tensor_op_imma_cycles_active_v2.avg."
                    "pct_of_peak_sustained_active",
                    "",
                )
            ),
            "hmma_active_percent": number(
                row.get(
                    "sm__pipe_tensor_op_hmma_cycles_active_v2.avg."
                    "pct_of_peak_sustained_active",
                    "",
                )
            ),
            "issue_active_percent": number(
                row.get(
                    "smsp__issue_active.avg.pct_of_peak_sustained_active",
                    "",
                )
            ),
            "warp_stalls_per_issue_active": dict(
                sorted(stalls.items(), key=lambda item: item[1], reverse=True)
            ),
        }
    return result


def operator_duration(result: dict[str, object]) -> float:
    kernels = result["kernels"]
    assert isinstance(kernels, list)
    return sum(float(kernel["duration_us"]) for kernel in kernels)


def comparison(
    p1_result: dict[str, object], fp16_result: dict[str, object]
) -> dict[str, float]:
    p1_us = operator_duration(p1_result)
    fp16_us = operator_duration(fp16_result)
    return {
        "p1_kernel_duration_us": p1_us,
        "fp16_kernel_duration_us": fp16_us,
        "p1_speedup_over_fp16": fp16_us / p1_us,
        "p1_latency_change_percent": 100.0 * (p1_us / fp16_us - 1.0),
    }


def main() -> int:
    args = parse_args()
    profile_dir = args.profile_dir.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else profile_dir / "summary.json"
    )
    results = {}
    for target_name in TARGET_ORDER:
        target = TARGETS[target_name]
        details_path = profile_dir / f"{target_name}_details.csv"
        timing_path = profile_dir / f"{target_name}_timing.json"
        if not details_path.is_file():
            raise FileNotFoundError(details_path)
        if not timing_path.is_file():
            raise FileNotFoundError(timing_path)
        timing_payload = json.loads(timing_path.read_text())
        kernels = parse_details(details_path)
        raw_metrics = parse_raw_metrics(
            profile_dir / f"{target_name}.ncu-rep"
        )
        for kernel in kernels:
            kernel.update(raw_metrics.get(str(kernel["kernel"]), {}))
        if not kernels:
            raise RuntimeError(f"no kernels found in {details_path}")
        results[target_name] = {
            "family": target.family,
            "shape": target.shape,
            "description": target.description,
            "operator_event_timing": timing_payload["timing"],
            "ncu_kernel_duration_total_us": sum(
                float(kernel["duration_us"]) for kernel in kernels
            ),
            "kernels": kernels,
            "artifacts": {
                "ncu_report": str(profile_dir / f"{target_name}.ncu-rep"),
                "ncu_details_csv": str(details_path),
                "timing_json": str(timing_path),
            },
        }

    comparisons = {
        "qkv0_standalone_vs_fp16": comparison(
            results["p1_qkv0_standalone"], results["fp16_qkv"]
        ),
        "qkv_prepacked_vs_fp16": comparison(
            results["p1_qkv_prepacked"], results["fp16_qkv"]
        ),
        "proj_pipeline_vs_fp16": comparison(
            results["p1_proj_pipeline"], results["fp16_proj"]
        ),
        "fc1_pipeline_vs_fp16": comparison(
            results["p1_fc1_pipeline"], results["fp16_fc1"]
        ),
        "fc2_pipeline_vs_fp16": comparison(
            results["p1_fc2_pipeline"], results["fp16_fc2"]
        ),
        "fc2_terminal_vs_fp16": comparison(
            results["p1_fc2_terminal"], results["fp16_fc2"]
        ),
    }
    p1_weighted = (
        operator_duration(results["p1_qkv0_standalone"])
        + 11.0 * operator_duration(results["p1_qkv_prepacked"])
        + 12.0 * operator_duration(results["p1_proj_pipeline"])
        + 12.0 * operator_duration(results["p1_fc1_pipeline"])
        + 11.0 * operator_duration(results["p1_fc2_pipeline"])
        + operator_duration(results["p1_fc2_terminal"])
    )
    fp16_weighted = (
        12.0 * operator_duration(results["fp16_qkv"])
        + 12.0 * operator_duration(results["fp16_proj"])
        + 12.0 * operator_duration(results["fp16_fc1"])
        + 12.0 * operator_duration(results["fp16_fc2"])
    )
    payload = {
        "schema_version": 1,
        "experiment": "qann_p1_single_operator_ncu_profile",
        "profile_dir": str(profile_dir),
        "results": results,
        "matched_comparisons": comparisons,
        "isolated_weighted_linear_estimate": {
            "warning": (
                "Sum of isolated NCU durations; do not substitute for "
                "whole-graph timing because graph cache/context differs."
            ),
            "p1_us": p1_weighted,
            "fp16_us": fp16_weighted,
            "p1_speedup_over_fp16": fp16_weighted / p1_weighted,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {output}")
    for name, values in comparisons.items():
        print(
            f"{name}: P1={values['p1_kernel_duration_us']:.2f} us "
            f"FP16={values['fp16_kernel_duration_us']:.2f} us "
            f"speedup={values['p1_speedup_over_fp16']:.3f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
