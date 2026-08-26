#!/usr/bin/env python3
"""Summarize S7.5 linear NCU reports into a reproducible JSON artifact.

The source page is exported as CUDA+SASS so one machine instruction can occur
under several inlined source contexts.  SASS addresses are therefore the
identity key: duplicate rows are merged before any metric is accumulated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE_DIR = REPO_DIR / "results/profiles"
DEFAULT_ABBA = (
    DEFAULT_PROFILE_DIR
    / "snn_s7_4_s7_5_all_linears_all_steps_abba_gpu0.json"
)
DEFAULT_OUTPUT = (
    DEFAULT_PROFILE_DIR / "snn_s7_5_linear_bottleneck_profile.json"
)

CASE_SPECS = {
    "qkv": {
        "gpu": 0,
        "abba_operator": "qkv",
        "abba_phase": None,
        "m": 197,
        "k": 768,
        "n": 2304,
        "m_ctas": 7,
    },
    "projection": {
        "gpu": 1,
        "abba_operator": "projection",
        "abba_phase": None,
        "m": 197,
        "k": 768,
        "n": 768,
        "m_ctas": 7,
    },
    "fc2": {
        "gpu": 2,
        "abba_operator": "fc2",
        "abba_phase": None,
        "m": 197,
        "k": 3072,
        "n": 768,
        "m_ctas": 7,
    },
    "fc1_init": {
        "gpu": 3,
        "abba_operator": "fused_fc1_stbif_pack",
        "abba_phase": "init",
        "m": 197,
        "k": 768,
        "n": 3072,
        "m_ctas": 8,
    },
    "fc1_steady": {
        "gpu": 4,
        "abba_operator": "fused_fc1_stbif_pack",
        "abba_phase": "steady",
        "m": 197,
        "k": 768,
        "n": 3072,
        "m_ctas": 8,
    },
}

RAW_METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "dram_read_bytes": "dram__bytes_read.sum",
    "dram_write_bytes": "dram__bytes_write.sum",
    "dram_throughput_pct": (
        "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    ),
    "l1_global_load_bytes": "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum",
    "l1_global_store_bytes": "l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum",
    "l1_global_load_sectors": (
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"
    ),
    "l1_global_store_sectors": (
        "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"
    ),
    "l2_read_sectors": "lts__t_sectors_srcunit_tex_op_read.sum",
    "l2_read_hit_sectors": (
        "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"
    ),
    "l2_read_miss_sectors": (
        "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"
    ),
    "l2_write_sectors": "lts__t_sectors_srcunit_tex_op_write.sum",
    "shared_load_wavefronts": (
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"
    ),
    "shared_store_wavefronts": (
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum"
    ),
    "shared_load_bank_conflicts": (
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
    ),
    "shared_store_bank_conflicts": (
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
    ),
    "bmma_warp_instructions": (
        "smsp__inst_executed_pipe_tensor_op_imma_v2.sum"
    ),
    "bmma_active_cycles_pct": (
        "smsp__pipe_tensor_op_imma_cycles_active_v2.avg."
        "pct_of_peak_sustained_elapsed"
    ),
    "fp16_thread_instructions": (
        "smsp__sass_thread_inst_executed_op_fp16_pred_on.sum"
    ),
    "conversion_thread_instructions": (
        "smsp__sass_thread_inst_executed_op_conversion_pred_on.sum"
    ),
    "stall_barrier_pct": (
        "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
    ),
    "stall_lg_throttle_pct": (
        "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"
    ),
    "stall_long_scoreboard_pct": (
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
    ),
    "stall_math_pipe_throttle_pct": (
        "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"
    ),
    "stall_mio_throttle_pct": (
        "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"
    ),
    "stall_short_scoreboard_pct": (
        "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
    ),
    "stall_wait_pct": "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "active_warps_pct": (
        "smsp__warps_active.avg.pct_of_peak_sustained_active"
    ),
    "grid_size": "launch__grid_size",
    "registers_per_thread": "launch__registers_per_thread",
    "dynamic_shared_bytes_per_cta": "launch__shared_mem_per_block_dynamic",
    "register_cta_limit": "launch__occupancy_limit_registers",
    "shared_memory_cta_limit": "launch__occupancy_limit_shared_mem",
    "waves_per_sm": "launch__waves_per_multiprocessor",
}

# Only extensive counters are meaningful after division by launch grid size.
# Duration and utilization percentages are intentionally excluded.
PER_CTA_METRICS = {
    "dram_read_bytes",
    "dram_write_bytes",
    "l1_global_load_bytes",
    "l1_global_store_bytes",
    "l1_global_load_sectors",
    "l1_global_store_sectors",
    "l2_read_sectors",
    "l2_read_hit_sectors",
    "l2_read_miss_sectors",
    "l2_write_sectors",
    "shared_load_wavefronts",
    "shared_store_wavefronts",
    "shared_load_bank_conflicts",
    "shared_store_bank_conflicts",
    "bmma_warp_instructions",
    "fp16_thread_instructions",
    "conversion_thread_instructions",
}

SOURCE_COUNTER_FIELDS = (
    "Instructions Executed",
    "Thread Instructions Executed",
    "Predicated-On Thread Instructions Executed",
    "L1 Tag Requests Global",
    "L1 Wavefronts Shared",
    "L1 Wavefronts Shared Ideal",
    "L2 Theoretical Sectors Global",
    "L2 Theoretical Sectors Global Ideal",
)
SOURCE_SAMPLE_FIELDS = (
    "Warp Stall Sampling (All Samples)",
    "Warp Stall Sampling (Not-issued Samples)",
    "# Samples",
    "stall_barrier (Not Issued)",
    "stall_branch_resolving (Not Issued)",
    "stall_dispatch (Not Issued)",
    "stall_drain (Not Issued)",
    "stall_imc (Not Issued)",
    "stall_lg (Not Issued)",
    "stall_long_sb (Not Issued)",
    "stall_math (Not Issued)",
    "stall_membar (Not Issued)",
    "stall_mio (Not Issued)",
    "stall_misc (Not Issued)",
    "stall_no_inst (Not Issued)",
    "stall_not_selected (Not Issued)",
    "stall_selected (Not Issued)",
    "stall_short_sb (Not Issued)",
    "stall_sleeping (Not Issued)",
    "stall_tex (Not Issued)",
    "stall_wait (Not Issued)",
)

STAGE_ORDER = (
    "setup_control",
    "global_to_shared_issue",
    "global_to_shared_sync",
    "shared_to_register_activation",
    "shared_to_register_weight",
    "bmma_compute",
    "mainloop_integer_accumulate_control",
    "fp16_epilogue",
    "accumulator_to_shared",
    "output_sync",
    "shared_to_global_writeback",
    "direct_global_writeback",
    "neuron_state_pack_writeback",
    "other_tail_control",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE_DIR)
    parser.add_argument("--abba", type=Path, default=DEFAULT_ABBA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--transformer-blocks", type=int, default=12)
    return parser.parse_args()


def number(value: str) -> float | int | None:
    value = value.strip()
    if value in {"", "-", "n/a", "N/A"}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return int(parsed) if parsed.is_integer() else parsed


def run_ncu_csv(ncu: str, report: Path, page: str) -> list[list[str]]:
    if not report.is_file():
        raise FileNotFoundError(report)
    command = [
        ncu,
        "-i",
        str(report),
        "--page",
        page,
        "--csv",
        "--print-units",
        "base",
    ]
    if page == "source":
        command.extend(["--print-source", "cuda,sass"])
    completed = subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=True,
    )
    return list(csv.reader(io.StringIO(completed.stdout)))


def parse_raw_page(ncu: str, report: Path) -> dict[str, Any]:
    rows = run_ncu_csv(ncu, report, "raw")
    header_index = next(
        (
            index
            for index, row in enumerate(rows)
            if "Kernel Name" in row and "launch__grid_size" in row
        ),
        None,
    )
    if header_index is None or header_index + 2 >= len(rows):
        raise RuntimeError(f"cannot locate raw metric table in {report}")
    header = rows[header_index]
    units = rows[header_index + 1]
    data_rows = [
        row
        for row in rows[header_index + 2 :]
        if len(row) == len(header) and row[header.index("Kernel Name")]
    ]
    if len(data_rows) != 1:
        raise RuntimeError(
            f"expected one kernel row in {report}, found {len(data_rows)}"
        )
    values = data_rows[0]
    raw = dict(zip(header, values))
    unit_map = dict(zip(header, units))
    selected = {
        friendly: number(raw.get(metric, ""))
        for friendly, metric in RAW_METRICS.items()
    }
    grid_size = selected["grid_size"]
    if not isinstance(grid_size, (int, float)) or grid_size <= 0:
        raise RuntimeError(f"invalid launch grid size in {report}: {grid_size}")
    per_cta = {
        key: (selected[key] / grid_size if selected[key] is not None else None)
        for key in sorted(PER_CTA_METRICS)
    }
    missing = [key for key, value in selected.items() if value is None]
    return {
        "report": str(report.resolve()),
        "kernel_name": raw["Kernel Name"],
        "metrics": selected,
        "per_launched_cta": per_cta,
        "missing_selected_metrics": missing,
        "selected_metric_units": {
            friendly: unit_map.get(metric, "")
            for friendly, metric in RAW_METRICS.items()
        },
    }


def source_value(row: list[str], header: list[str], field: str) -> float:
    try:
        index = header.index(field)
    except ValueError:
        return 0.0
    if index >= len(row):
        return 0.0
    parsed = number(row[index])
    return float(parsed) if parsed is not None else 0.0


def merge_source_row(
    record: dict[str, Any],
    row: list[str],
    header: list[str],
    context: tuple[str | None, int | None, str | None],
) -> None:
    assembly = row[3].strip()
    if record["assembly"] != assembly:
        raise RuntimeError(
            f"one SASS address has inconsistent assembly: "
            f"{record['assembly']!r}, {assembly!r}"
        )
    record["contexts"].add(context)
    for field in SOURCE_COUNTER_FIELDS + SOURCE_SAMPLE_FIELDS:
        candidate = source_value(row, header, field)
        previous = record["metrics"].get(field)
        if previous is not None and candidate != previous:
            record["metric_conflicts"].add(field)
        # Inline source mappings repeat one hardware counter.  Taking the
        # largest non-empty value preserves the instruction once; summing here
        # would multiply it by the number of inline contexts.
        record["metrics"][field] = max(previous or 0.0, candidate)


def parse_source_page(ncu: str, report: Path) -> dict[str, Any]:
    rows = run_ncu_csv(ncu, report, "source")
    current_file: str | None = None
    current_line: int | None = None
    current_source: str | None = None
    header: list[str] | None = None
    instructions: dict[int, dict[str, Any]] = {}
    source_rows = 0

    for row in rows:
        if not row:
            continue
        if row[0] == "File Path":
            current_file = row[1]
            current_line = None
            current_source = None
            continue
        if row[0] == "Line No":
            header = row
            continue
        if row[0].isdigit():
            current_line = int(row[0])
            current_source = row[1] if len(row) > 1 else None
        if len(row) <= 3 or not row[2].startswith("0x"):
            continue
        if header is None:
            raise RuntimeError(f"SASS row appears before a header in {report}")
        address = int(row[2], 16)
        assembly = row[3].strip()
        source_rows += 1
        if address not in instructions:
            instructions[address] = {
                "assembly": assembly,
                "contexts": set(),
                "metrics": {},
                "metric_conflicts": set(),
            }
        merge_source_row(
            instructions[address],
            row,
            header,
            (current_file, current_line, current_source),
        )

    if not instructions:
        raise RuntimeError(f"no SASS instructions found in {report}")
    base_address = min(instructions)
    normalized = {}
    for address, record in instructions.items():
        offset = address - base_address
        record["address"] = f"0x{address:x}"
        record["offset"] = offset
        normalized[offset] = record
    normalized_assembly = "\n".join(
        f"{offset:x}:"
        + re.sub(
            r"0x[0-9a-fA-F]{8,}",
            "0xADDR",
            normalized[offset]["assembly"],
        )
        for offset in sorted(normalized)
    )
    return {
        "report": str(report.resolve()),
        "source_rows": source_rows,
        "unique_sass_addresses": len(normalized),
        "deduplicated_rows": source_rows - len(normalized),
        "addresses_with_metric_conflicts": sum(
            bool(record["metric_conflicts"])
            for record in normalized.values()
        ),
        "normalized_sass_sha256": hashlib.sha256(
            normalized_assembly.encode()
        ).hexdigest(),
        "instructions": normalized,
    }


def opcode(assembly: str) -> str:
    instruction = assembly.strip()
    instruction = re.sub(r"^@!?[A-Z0-9]+\s+", "", instruction)
    return instruction.split(maxsplit=1)[0] if instruction else ""


def phase_boundaries(instructions: dict[int, dict[str, Any]]) -> dict[str, int | None]:
    ldgsts = [
        offset
        for offset, record in instructions.items()
        if opcode(record["assembly"]).startswith("LDGSTS")
    ]
    bmmas = [
        offset
        for offset, record in instructions.items()
        if opcode(record["assembly"]).startswith("BMMA")
    ]
    if not ldgsts or not bmmas:
        raise RuntimeError("profiled kernel lacks LDGSTS or BMMA instructions")
    last_bmma = max(bmmas)
    explicit_sts = sorted(
        offset
        for offset, record in instructions.items()
        if offset > last_bmma
        and opcode(record["assembly"]).startswith("STS")
    )
    barriers_after_sts = []
    if explicit_sts:
        barriers_after_sts = sorted(
            offset
            for offset, record in instructions.items()
            if offset > explicit_sts[0]
            and opcode(record["assembly"]).startswith(("BAR", "BSYNC"))
        )
    return {
        "first_ldgsts": min(ldgsts),
        "last_bmma": last_bmma,
        "first_output_sts": explicit_sts[0] if explicit_sts else None,
        "first_output_barrier": (
            barriers_after_sts[0] if barriers_after_sts else None
        ),
    }


def classify_instruction(
    case: str,
    offset: int,
    assembly: str,
    boundaries: dict[str, int | None],
) -> str:
    op = opcode(assembly)
    first_ldgsts = int(boundaries["first_ldgsts"] or 0)
    last_bmma = int(boundaries["last_bmma"] or 0)
    first_output_sts = boundaries["first_output_sts"]
    first_output_barrier = boundaries["first_output_barrier"]

    # A/W use two pipeline stages and base registers, so the destination
    # immediate alone is not a stable operand identity.  Keep PC attribution
    # combined and publish the independent tile-level A/W traffic model.
    if op.startswith("LDGSTS"):
        return "global_to_shared_issue"
    if offset <= last_bmma:
        if op.startswith(("LDGDEPBAR", "DEPBAR", "BAR", "BSYNC")):
            return "global_to_shared_sync"
        if op.startswith("LDS.128"):
            return "shared_to_register_activation"
        if op.startswith("LDS.64"):
            return "shared_to_register_weight"
        # NVCC emits WARPSYNC in the inlined bmma.cuh wrapper immediately
        # around BMMA.  It belongs to the tensor-core consumer path, not to
        # the CTA-wide cp.async wait/barrier pipeline.
        if op.startswith(("BMMA", "WARPSYNC")):
            return "bmma_compute"
        return (
            "setup_control"
            if offset < first_ldgsts
            else "mainloop_integer_accumulate_control"
        )

    if case == "fc2":
        if op.startswith("STG"):
            return "direct_global_writeback"
        return "fp16_epilogue"

    if first_output_sts is None:
        return "other_tail_control"
    if first_output_barrier is None or offset < first_output_barrier:
        return (
            "accumulator_to_shared"
            if op.startswith("STS")
            else "fp16_epilogue"
        )
    if offset == first_output_barrier:
        return "output_sync"
    if case in {"qkv", "projection"}:
        return "shared_to_global_writeback"
    return "neuron_state_pack_writeback"


def stage_totals(source: dict[str, Any], case: str) -> dict[str, Any]:
    instructions = source["instructions"]
    boundaries = phase_boundaries(instructions)
    stages: dict[str, dict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    address_counts = defaultdict(int)
    for offset, record in instructions.items():
        stage = classify_instruction(
            case, offset, record["assembly"], boundaries
        )
        address_counts[stage] += 1
        for field in SOURCE_COUNTER_FIELDS + SOURCE_SAMPLE_FIELDS:
            stages[stage][field] += record["metrics"].get(field, 0.0)
    return {
        "boundaries": {
            key: (f"0x{value:x}" if value is not None else None)
            for key, value in boundaries.items()
        },
        "stages": {
            stage: {
                "unique_sass_addresses": address_counts[stage],
                **{
                    field: stages[stage][field]
                    for field in SOURCE_COUNTER_FIELDS + SOURCE_SAMPLE_FIELDS
                },
            }
            for stage in STAGE_ORDER
        },
    }


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def combine_source_runs(
    runs: list[dict[str, Any]],
    case: str,
    grid_size: float,
    formal_latency_us: float,
) -> dict[str, Any]:
    hashes = {run["normalized_sass_sha256"] for run in runs}
    if len(hashes) != 1:
        raise RuntimeError(f"{case} source reports contain different SASS")
    totals = [stage_totals(run, case) for run in runs]
    combined = {}
    for stage in STAGE_ORDER:
        row: dict[str, Any] = {
            "unique_sass_addresses": int(
                median(
                    [
                        float(total["stages"][stage]["unique_sass_addresses"])
                        for total in totals
                    ]
                )
            )
        }
        for field in SOURCE_COUNTER_FIELDS:
            row[field] = median(
                [float(total["stages"][stage][field]) for total in totals]
            )
        # PC sampling is stochastic. Pooling the three independent runs gives
        # a more stable stage distribution than averaging percentages.
        for field in SOURCE_SAMPLE_FIELDS:
            row[field] = sum(
                float(total["stages"][stage][field]) for total in totals
            )
        row["requested_global_bytes"] = (
            row["L2 Theoretical Sectors Global"] * 32.0
        )
        row["per_launched_cta"] = {
            "instructions_executed": row["Instructions Executed"] / grid_size,
            "thread_instructions_executed": (
                row["Thread Instructions Executed"] / grid_size
            ),
            "shared_wavefronts": row["L1 Wavefronts Shared"] / grid_size,
            "l1_global_tag_requests": (
                row["L1 Tag Requests Global"] / grid_size
            ),
            "l2_theoretical_sectors": (
                row["L2 Theoretical Sectors Global"] / grid_size
            ),
            "requested_global_bytes": (
                row["requested_global_bytes"] / grid_size
            ),
        }
        combined[stage] = row

    total_samples = sum(
        row["Warp Stall Sampling (Not-issued Samples)"]
        for row in combined.values()
    )
    total_all_samples = sum(
        row["Warp Stall Sampling (All Samples)"]
        for row in combined.values()
    )
    total_instructions = sum(
        row["Instructions Executed"] for row in combined.values()
    )
    for row in combined.values():
        row["all_sample_fraction"] = (
            row["Warp Stall Sampling (All Samples)"] / total_all_samples
            if total_all_samples
            else 0.0
        )
        # PC sampling estimates where resident warps were observed; scaling it
        # by formal ABBA latency is a diagnostic residency proxy, not an
        # additive or causal wall-time measurement.
        row["all_sample_equivalent_us"] = (
            row["all_sample_fraction"] * formal_latency_us
        )
        row["not_issued_sample_fraction"] = (
            row["Warp Stall Sampling (Not-issued Samples)"] / total_samples
            if total_samples
            else 0.0
        )
        row["executed_instruction_fraction"] = (
            row["Instructions Executed"] / total_instructions
            if total_instructions
            else 0.0
        )
    ranking = sorted(
        (
            {
                "stage": stage,
                "not_issued_samples": row[
                    "Warp Stall Sampling (Not-issued Samples)"
                ],
                "fraction": row["not_issued_sample_fraction"],
            }
            for stage, row in combined.items()
        ),
        key=lambda item: item["not_issued_samples"],
        reverse=True,
    )
    all_sample_ranking = sorted(
        (
            {
                "stage": stage,
                "all_samples": row["Warp Stall Sampling (All Samples)"],
                "fraction": row["all_sample_fraction"],
                "all_sample_equivalent_us": row[
                    "all_sample_equivalent_us"
                ],
            }
            for stage, row in combined.items()
        ),
        key=lambda item: item["all_samples"],
        reverse=True,
    )
    return {
        "method": {
            "address_identity": (
                "absolute SASS address within each report; normalized offset "
                "across ASLR-distinct runs"
            ),
            "inline_deduplication": (
                "take each metric once per SASS address; duplicate CUDA/inlined "
                "source mappings use the maximum identical hardware value"
            ),
            "deterministic_counters": "median across three source reports",
            "pc_sampling": "pooled sum across three source reports",
            "pc_sample_time_scaling": (
                "all_sample_equivalent_us = pooled all-sample fraction times "
                "formal ABBA latency; warp-residency proxy only, not an "
                "additive phase wall-time decomposition"
            ),
            "global_to_shared_operand_split": (
                "not inferred from PC/SASS because double-buffer stage base "
                "registers make LDGSTS destination immediates ambiguous; use "
                "logical_traffic_model for activation versus weight"
            ),
        },
        "reports": [
            {
                key: value
                for key, value in run.items()
                if key != "instructions"
            }
            for run in runs
        ],
        "normalized_sass_sha256": next(iter(hashes)),
        "stage_boundaries_from_first_run": totals[0]["boundaries"],
        "stages": combined,
        "ranking_by_not_issued_pc_samples": ranking,
        "ranking_by_all_pc_samples": all_sample_ranking,
    }


def report_paths(profile_dir: Path, case: str, gpu: int) -> dict[str, Any]:
    prefix = profile_dir / f"snn_s7_5_linear_bottleneck_{case}"
    return {
        "warm": Path(f"{prefix}_metrics_gpu{gpu}.ncu-rep"),
        "cold": Path(f"{prefix}_cold_metrics_gpu{gpu}.ncu-rep"),
        "source": [
            Path(f"{prefix}_gpu{gpu}.ncu-rep"),
            Path(f"{prefix}_r2_gpu{gpu}.ncu-rep"),
            Path(f"{prefix}_r3_gpu{gpu}.ncu-rep"),
        ],
    }


def formal_latency(abba: dict[str, Any], spec: dict[str, Any]) -> float:
    row = abba["operators"][spec["abba_operator"]]["timing_us"]
    if spec["abba_phase"] is not None:
        row = row[spec["abba_phase"]]
    return float(row["S7.5"]["order_balanced_median_us"])


def logical_traffic_model(
    case: str, spec: dict[str, Any], launched_ctas: int
) -> dict[str, Any]:
    """Return exact tile-level payloads independent of PC attribution."""
    m = int(spec["m"])
    k = int(spec["k"])
    n = int(spec["n"])
    m_ctas = int(spec["m_ctas"])
    if k % 256 or n % 64:
        raise ValueError(f"{case} dimensions are not K256/N64 aligned")
    k256_iterations = k // 256
    n64_ctas = n // 64
    expected_ctas = m_ctas * n64_ctas
    if launched_ctas != expected_ctas:
        raise RuntimeError(
            f"{case} grid/model mismatch: {launched_ctas} != {expected_ctas}"
        )

    valid_m16 = (m + 15) // 16
    # Per K256: A2 M32xK256 = 2 KiB; W4 K256xN64 = 8 KiB.
    g2s_a_full = 2048
    g2s_w_full = 8192
    # Four warp-N consumers reread A and two warp-M consumers reread W.
    s2r_a_full = 8192
    s2r_w_full = 16384
    bmma_full = 128

    if case.startswith("fc1_"):
        # Fused FC1 predicates its two M16 activation halves.  Weight issue is
        # still per launched CTA, including the fully invalid eighth M32 row.
        g2s_a_launch = (
            n64_ctas * valid_m16 * k256_iterations * (g2s_a_full // 2)
        )
    else:
        # Ordinary QKV/projection/FC2 issue a full M32 A tile for every CTA,
        # including the final M tail CTA.
        g2s_a_launch = launched_ctas * k256_iterations * g2s_a_full
    g2s_w_launch = launched_ctas * k256_iterations * g2s_w_full
    s2r_a_launch = (
        n64_ctas * valid_m16 * k256_iterations * (s2r_a_full // 2)
    )
    s2r_w_launch = launched_ctas * k256_iterations * s2r_w_full
    bmma_executed = launched_ctas * k256_iterations * bmma_full
    bmma_effective = n64_ctas * valid_m16 * k256_iterations * (bmma_full // 2)

    def per_cta(value: int) -> float:
        return value / launched_ctas

    return {
        "basis": (
            "independent M32xN64 W4A2 tile model; it does not classify "
            "LDGSTS PC samples or claim cache-hit/miss behavior"
        ),
        "shape_mkn": [m, k, n],
        "launched_ctas": launched_ctas,
        "m32_ctas": m_ctas,
        "n64_ctas": n64_ctas,
        "valid_m16_tiles": valid_m16,
        "k256_iterations_per_cta": k256_iterations,
        "per_full_cta": {
            "global_to_shared_activation_bytes": g2s_a_full * k256_iterations,
            "global_to_shared_weight_bytes": g2s_w_full * k256_iterations,
            "shared_to_register_activation_useful_bytes": (
                s2r_a_full * k256_iterations
            ),
            "shared_to_register_weight_useful_bytes": (
                s2r_w_full * k256_iterations
            ),
            "bmma_warp_instructions": bmma_full * k256_iterations,
        },
        "per_launch": {
            "global_to_shared_activation_bytes": g2s_a_launch,
            "global_to_shared_weight_bytes": g2s_w_launch,
            "shared_to_register_activation_useful_bytes": s2r_a_launch,
            "shared_to_register_weight_useful_bytes": s2r_w_launch,
            "bmma_warp_instructions_executed": bmma_executed,
            "bmma_warp_instructions_effective_math": bmma_effective,
            "dense_fp16_output_bytes": (
                None if case.startswith("fc1_") else m * n * 2
            ),
            "fp16_scale_plus_bias_bytes": n * 4,
        },
        "per_launched_cta": {
            "global_to_shared_activation_bytes": per_cta(g2s_a_launch),
            "global_to_shared_weight_bytes": per_cta(g2s_w_launch),
            "shared_to_register_activation_useful_bytes": per_cta(
                s2r_a_launch
            ),
            "shared_to_register_weight_useful_bytes": per_cta(s2r_w_launch),
            "bmma_warp_instructions_executed": per_cta(bmma_executed),
            "bmma_warp_instructions_effective_math": per_cta(bmma_effective),
        },
        "operand_fractions": {
            "global_to_shared_activation": (
                g2s_a_launch / (g2s_a_launch + g2s_w_launch)
            ),
            "global_to_shared_weight": (
                g2s_w_launch / (g2s_a_launch + g2s_w_launch)
            ),
            "shared_to_register_activation": (
                s2r_a_launch / (s2r_a_launch + s2r_w_launch)
            ),
            "shared_to_register_weight": (
                s2r_w_launch / (s2r_a_launch + s2r_w_launch)
            ),
        },
    }


def sum_counters(
    operators: list[str], profiles: dict[str, Any], cache: str
) -> dict[str, float]:
    result = {}
    for metric in sorted(PER_CTA_METRICS):
        values = [profiles[name][cache]["metrics"].get(metric) for name in operators]
        if all(value is not None for value in values):
            result[metric] = float(sum(float(value) for value in values))
    return result


def sum_source_stages(
    operators: list[str], profiles: dict[str, Any]
) -> dict[str, dict[str, float]]:
    fields = (
        "Instructions Executed",
        "Thread Instructions Executed",
        "L1 Tag Requests Global",
        "L1 Wavefronts Shared",
        "L2 Theoretical Sectors Global",
        "requested_global_bytes",
        "Warp Stall Sampling (Not-issued Samples)",
        "Warp Stall Sampling (All Samples)",
        "all_sample_equivalent_us",
    )
    return {
        stage: {
            field: sum(
                float(profiles[name]["source"]["stages"][stage][field])
                for name in operators
            )
            for field in fields
        }
        for stage in STAGE_ORDER
    }


def sum_logical_traffic(
    operators: list[str], profiles: dict[str, Any]
) -> dict[str, float]:
    fields = (
        "global_to_shared_activation_bytes",
        "global_to_shared_weight_bytes",
        "shared_to_register_activation_useful_bytes",
        "shared_to_register_weight_useful_bytes",
        "bmma_warp_instructions_executed",
        "bmma_warp_instructions_effective_math",
        "fp16_scale_plus_bias_bytes",
    )
    values = {
        field: sum(
            float(
                profiles[name]["logical_traffic_model"]["per_launch"][field]
            )
            for name in operators
        )
        for field in fields
    }
    g2s_total = (
        values["global_to_shared_activation_bytes"]
        + values["global_to_shared_weight_bytes"]
    )
    s2r_total = (
        values["shared_to_register_activation_useful_bytes"]
        + values["shared_to_register_weight_useful_bytes"]
    )
    values.update(
        {
            "global_to_shared_activation_fraction": (
                values["global_to_shared_activation_bytes"] / g2s_total
            ),
            "global_to_shared_weight_fraction": (
                values["global_to_shared_weight_bytes"] / g2s_total
            ),
            "shared_to_register_activation_fraction": (
                values["shared_to_register_activation_useful_bytes"]
                / s2r_total
            ),
            "shared_to_register_weight_fraction": (
                values["shared_to_register_weight_useful_bytes"] / s2r_total
            ),
        }
    )
    return values


def transformer_block_summary(
    profiles: dict[str, Any], block_count: int
) -> dict[str, Any]:
    summaries = {}
    for name, fc1 in (("t1_fc1_init", "fc1_init"), ("steady_fc1", "fc1_steady")):
        operators = ["qkv", "projection", fc1, "fc2"]
        latency = sum(profiles[operator]["formal_abba_latency_us"] for operator in operators)
        summaries[name] = {
            "operators": operators,
            "formal_abba_linear_latency_us_per_transformer_block": latency,
            "formal_abba_linear_latency_us_for_all_blocks": latency * block_count,
            "warm_full_kernel_additive_counters_per_transformer_block": (
                sum_counters(operators, profiles, "warm")
            ),
            "cold_full_kernel_additive_counters_per_transformer_block": (
                sum_counters(operators, profiles, "cold")
            ),
            "independent_logical_traffic_per_transformer_block": (
                sum_logical_traffic(operators, profiles)
            ),
            "source_event_totals_per_transformer_block": sum_source_stages(
                operators, profiles
            ),
        }
    return summaries


def main() -> None:
    args = parse_args()
    if args.transformer_blocks <= 0:
        raise ValueError("--transformer-blocks must be positive")
    ncu = shutil.which(args.ncu)
    if ncu is None:
        raise FileNotFoundError(f"cannot locate NCU executable {args.ncu!r}")
    if not args.abba.is_file():
        raise FileNotFoundError(args.abba)
    abba = json.loads(args.abba.read_text())

    profiles: dict[str, Any] = {}
    for case, spec in CASE_SPECS.items():
        paths = report_paths(args.profile_dir, case, spec["gpu"])
        warm = parse_raw_page(ncu, paths["warm"])
        cold = parse_raw_page(ncu, paths["cold"])
        if warm["kernel_name"] != cold["kernel_name"]:
            raise RuntimeError(f"{case} warm/cold reports use different kernels")
        grid_size = float(warm["metrics"]["grid_size"])
        if cold["metrics"]["grid_size"] != warm["metrics"]["grid_size"]:
            raise RuntimeError(f"{case} warm/cold reports use different grids")
        formal_us = formal_latency(abba, spec)
        source_runs = [parse_source_page(ncu, path) for path in paths["source"]]
        profiles[case] = {
            "formal_abba_latency_us": formal_us,
            "logical_traffic_model": logical_traffic_model(
                case, spec, int(grid_size)
            ),
            "warm": warm,
            "cold": cold,
            "source": combine_source_runs(
                source_runs, case, grid_size, formal_us
            ),
        }

    payload = {
        "schema_version": 2,
        "experiment": "snn_s7_5_linear_ncu_bottleneck_profile",
        "ncu": ncu,
        "ncu_version": subprocess.run(
            [ncu, "--version"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip(),
        "formal_abba_artifact": str(args.abba.resolve()),
        "scope": {
            "variant": "S7.5",
            "linear_types": list(CASE_SPECS),
            "transformer_blocks": args.transformer_blocks,
            "per_cta_definition": (
                "extensive hardware counter divided by launch__grid_size; "
                "kernel duration is not divided because CTAs execute concurrently"
            ),
            "warm_cold_definition": (
                "taken from the cache-control-none and cache-control-all NCU "
                "reports supplied to this script"
            ),
        },
        "limitations": [
            "NCU counters and PC samples are structural diagnostics, not an additive wall-time breakdown.",
            "Actual DRAM bytes are whole-kernel counters and cannot be split into activation and weight operands.",
            "Activation/weight values in logical_traffic_model are issued/useful tile payloads, not actual DRAM misses.",
            "PC samples combine activation and weight global-to-shared issue because double-buffer addressing prevents a reliable operand split from SASS destination offsets.",
            "all_sample_equivalent_us scales sampled warp residency by formal latency and is not an additive phase timing measurement.",
            "Per-CTA values are launched-CTA means and include M-tail CTAs.",
            "FC1 init and steady are separate because steady-state voltage/tracer traffic differs.",
        ],
        "profiles": profiles,
        "per_transformer_block": transformer_block_summary(
            profiles, args.transformer_blocks
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for case, profile in profiles.items():
        ranking = profile["source"]["ranking_by_all_pc_samples"]
        dominant = next((row for row in ranking if row["all_samples"] > 0), None)
        dominant_text = (
            f"{dominant['stage']} ({100.0 * dominant['fraction']:.1f}%)"
            if dominant is not None
            else "no PC samples"
        )
        print(
            f"{case}: formal={profile['formal_abba_latency_us']:.6f} us "
            f"dominant_all_sample_stage={dominant_text}"
        )


if __name__ == "__main__":
    main()
