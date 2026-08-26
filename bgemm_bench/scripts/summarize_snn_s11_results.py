#!/usr/bin/env python3
"""Consolidate S11 microbench, end-to-end, and NCU evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


REPO_DIR = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPO_DIR / "results/profiles"
MICRO_STAGE = "C_projection_owner"
MICRO_BASELINE = "S7.5.3"
MICRO_CANDIDATE = "S10"
RESOURCE_METRICS = (
    "Registers Per Thread",
    "Block Limit Registers",
    "Block Limit Shared Mem",
    "Achieved Occupancy",
    "sm__sass_inst_executed_op_local_ld.sum",
    "sm__sass_inst_executed_op_local_st.sum",
    "smsp__inst_executed_pipe_tensor_op_imma_v2.sum",
)
INSTRUCTION_METRICS = (
    "sm__sass_thread_inst_executed_op_integer_pred_on.sum",
    "sm__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "sm__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--micro-forward",
        type=Path,
        default=PROFILE_DIR / "snn_s11_production_fused_kernel_forward_gpu0.json",
    )
    parser.add_argument(
        "--micro-reverse",
        type=Path,
        default=PROFILE_DIR / "snn_s11_production_fused_kernel_reverse_gpu0.json",
    )
    parser.add_argument(
        "--e2e-forward",
        type=Path,
        default=REPO_DIR / "results/snn_s10_7_s11_custom_owner_final_forward_gpu0.json",
    )
    parser.add_argument(
        "--e2e-reverse",
        type=Path,
        default=REPO_DIR / "results/snn_s10_7_s11_custom_owner_final_reverse_gpu0.json",
    )
    parser.add_argument("--ncu", default="/usr/bin/ncu")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROFILE_DIR / "snn_s11_custom_accumulator_owner_summary_gpu0.json",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def balanced_micro(forward: dict[str, Any], reverse: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for case in forward["stages"][MICRO_STAGE]["cases"]:
        rows = [
            payload["stages"][MICRO_STAGE]["cases"][case]
            for payload in (forward, reverse)
        ]
        if not all(row["exactness"]["all_exact"] for row in rows):
            raise RuntimeError(f"{case}: microbench exactness failed")
        baseline = sum(
            row["timing_us"][MICRO_BASELINE]["median_us"] for row in rows
        ) / 2
        candidate = sum(
            row["timing_us"][MICRO_CANDIDATE]["median_us"] for row in rows
        ) / 2
        output[case] = {
            "s10_7_median_us": baseline,
            "s11_median_us": candidate,
            "saved_us": baseline - candidate,
            "speedup": baseline / candidate,
            "reduction_percent": 100 * (baseline - candidate) / baseline,
            "all_exact": True,
            "kernel": rows[0]["kernel"],
        }
    return output


def balanced_e2e(forward: dict[str, Any], reverse: dict[str, Any]) -> dict[str, Any]:
    output = {}
    forward_rows = {row["horizon"]: row for row in forward["fixed_horizons"]}
    reverse_rows = {row["horizon"]: row for row in reverse["fixed_horizons"]}
    for timestep in range(1, 9):
        rows = [forward_rows[timestep], reverse_rows[timestep]]
        baseline = sum(row["timing"]["S10.7"]["median_ms"] for row in rows) / 2
        candidate = sum(row["timing"]["S11"]["median_ms"] for row in rows) / 2
        if any(row["numerical_difference"]["maximum_absolute_error"] != 0 for row in rows):
            raise RuntimeError(f"T{timestep}: end-to-end exactness failed")
        output[f"T{timestep}"] = {
            "s10_7_median_ms": baseline,
            "s11_median_ms": candidate,
            "saved_us": 1000 * (baseline - candidate),
            "speedup": baseline / candidate,
            "reduction_percent": 100 * (baseline - candidate) / baseline,
            "maximum_absolute_logit_error": 0.0,
            "prediction_agreement": 1.0,
        }
    return output


def read_ncu_metrics(ncu: str, path: Path, wanted: tuple[str, ...]) -> dict[str, float]:
    text = subprocess.check_output(
        [ncu, "--import", str(path), "--page", "details", "--csv"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    result = {}
    for row in csv.DictReader(text.splitlines()):
        name = row.get("Metric Name")
        if name in wanted:
            result[name] = float(row["Metric Value"].replace(",", ""))
    return result


def read_source_opcode_summary(ncu: str, path: Path) -> dict[str, float]:
    text = subprocess.check_output(
        [ncu, "--import", str(path), "--page", "source", "--csv"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    # NCU emits a one-line kernel-name record before the source-page header.
    rows = list(csv.DictReader(text.splitlines()[1:]))
    shuffles = [
        row for row in rows if row.get("Source", "").strip().startswith("SHFL")
    ]
    return {
        "static_shuffle_instructions": float(len(shuffles)),
        "dynamic_warp_shuffle_instructions": sum(
            float(row["Instructions Executed"].replace(",", "") or 0)
            for row in shuffles
        ),
        "dynamic_thread_shuffle_instructions": sum(
            float(row["Thread Instructions Executed"].replace(",", "") or 0)
            for row in shuffles
        ),
    }


def ncu_summary(ncu: str) -> tuple[dict[str, Any], dict[str, str]]:
    reports = {
        "fc1_steady": {
            "resource": {
                "S10.7": PROFILE_DIR / "snn_s10_7_owner_fc1_steady_resources_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc1_steady_resources_gpu0.ncu-rep",
            },
            "instruction_memory": {
                "S10.7": PROFILE_DIR / "snn_s10_7_fc1_steady_instruction_memory_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc1_steady_instruction_memory_gpu0.ncu-rep",
            },
            "source": {
                "S10.7": PROFILE_DIR / "snn_s10_7_fc1_steady_source_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc1_steady_source_gpu0.ncu-rep",
            },
        },
        "projection_init": {
            "resource": {
                "S10.7": PROFILE_DIR / "snn_s10_7_projection_init_resources_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_projection_init_resources_gpu0.ncu-rep",
            },
        },
        "projection_steady": {
            "resource": {
                "S10.7": PROFILE_DIR / "snn_s10_7_projection_steady_abc_resources_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_projection_steady_resources_gpu0.ncu-rep",
            },
            "instruction_memory": {
                "S10.7": PROFILE_DIR / "snn_s10_7_projection_steady_instruction_memory_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_projection_steady_instruction_memory_gpu0.ncu-rep",
            },
        },
        "fc2_init": {
            "resource": {
                "S10.7": PROFILE_DIR / "snn_s10_7_fc2_init_resources_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc2_init_resources_gpu0.ncu-rep",
            },
            "instruction_memory": {
                "S10.7": PROFILE_DIR / "snn_s10_7_fc2_init_instruction_memory_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc2_init_instruction_memory_gpu0.ncu-rep",
            },
        },
        "fc2_steady": {
            "resource": {
                "S10.7": PROFILE_DIR / "snn_s10_7_fc2_steady_abc_resources_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc2_steady_resources_gpu0.ncu-rep",
            },
            "instruction_memory": {
                "S10.7": PROFILE_DIR / "snn_s10_7_fc2_steady_instruction_memory_gpu0.ncu-rep",
                "S11": PROFILE_DIR / "snn_s11_fc2_steady_instruction_memory_gpu0.ncu-rep",
            },
        },
    }
    output: dict[str, Any] = {}
    hashes = {}
    for case, groups in reports.items():
        output[case] = {}
        for group, variants in groups.items():
            output[case][group] = {}
            for variant, path in variants.items():
                if group == "source":
                    output[case][group][variant] = read_source_opcode_summary(
                        ncu, path
                    )
                else:
                    wanted = (
                        RESOURCE_METRICS
                        if group == "resource"
                        else INSTRUCTION_METRICS
                    )
                    output[case][group][variant] = read_ncu_metrics(
                        ncu, path, wanted
                    )
                hashes[str(path.resolve())] = sha256_file(path)
    return output, hashes


def main() -> None:
    args = parse_args()
    paths = (args.micro_forward, args.micro_reverse, args.e2e_forward, args.e2e_reverse)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    micro_forward, micro_reverse, e2e_forward, e2e_reverse = map(read_json, paths)
    ncu, ncu_hashes = ncu_summary(args.ncu)
    payload = {
        "schema_version": 1,
        "experiment": "snn_s11_custom_accumulator_owner_summary",
        "device_name": e2e_forward["device_name"],
        "protocol": {
            "microbench": "20 warmup, 100 rounds, CUDA Graph, forward/reverse capture-order average",
            "end_to_end": "same-process S10.7/S11, 100 ImageNet images, 20 warmup, 100 rounds, forward/reverse capture-order average",
            "ncu": "single marked launch; resource, dynamic integer instruction, and shared-wavefront counters",
        },
        "production_flags": e2e_forward["s11_features"],
        "microbench_order_balanced": balanced_micro(micro_forward, micro_reverse),
        "end_to_end_order_balanced": balanced_e2e(e2e_forward, e2e_reverse),
        "ncu": ncu,
        "provenance": {
            "json": {str(path.resolve()): sha256_file(path) for path in paths},
            "ncu": ncu_hashes,
        },
        "notes": [
            "QKV and FC1 init production dispatch byte-identical S10.7 specializations; timing differences for those control cases are measurement dispersion.",
            "PC/source phase fractions are not regenerated because the owner rewrite moves source boundaries; NCU counters and isolated CUDA Graph timing are reported directly.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")
    for timestep, row in payload["end_to_end_order_balanced"].items():
        print(
            f"{timestep}: {row['s10_7_median_ms']:.6f} -> "
            f"{row['s11_median_ms']:.6f} ms, saved={row['saved_us']:.3f} us"
        )


if __name__ == "__main__":
    main()
