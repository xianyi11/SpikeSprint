#!/usr/bin/env python3
"""Summarize S7.5.3 W4A2 linear NCU reports.

This script deliberately keeps hardware traffic and sampled-PC residency
separate.  The former is additive; the latter is a diagnostic proxy and must
not be presented as an additive phase wall-time decomposition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import summarize_snn_s7_5_linear_bottlenecks as s75  # noqa: E402


# S7.5.3 also records scheduler supply.  These intensive metrics distinguish
# a genuinely stalled pipeline from projection/FC2's 84-CTA grid underfill.
s75.RAW_METRICS = {
    **s75.RAW_METRICS,
    "issue_active_pct": (
        "smsp__issue_active.avg.pct_of_peak_sustained_active"
    ),
    "eligible_warps_per_active_cycle": (
        "smsp__warps_eligible.avg.per_cycle_active"
    ),
    "stall_not_selected_pct": (
        "smsp__warp_issue_stalled_not_selected_per_warp_active.pct"
    ),
}


REPO_DIR = SCRIPT_DIR.parent
DEFAULT_PROFILE_DIR = REPO_DIR / "results/profiles"
DEFAULT_OUTPUT = (
    DEFAULT_PROFILE_DIR / "snn_s7_5_3_linear_bottleneck_profile.json"
)


# All cases use the production M32xN64 geometry.  FC1 covers the full padded
# 256-row PackedA2 output, while the ordinary/fused-endpoint linears launch
# only ceil(197 / 32) M CTAs.
CASE_SPECS: dict[str, dict[str, Any]] = {
    "qkv_init": {
        "gpu": 0,
        "m": 197,
        "k": 768,
        "n": 2304,
        "m_ctas": 7,
        "tail_kind": "qkv_stbif",
        "activation_issue_policy": "full_m32",
        "phase": "init",
    },
    "qkv_steady": {
        "gpu": 1,
        "m": 197,
        "k": 768,
        "n": 2304,
        "m_ctas": 7,
        "tail_kind": "qkv_stbif",
        "activation_issue_policy": "full_m32",
        "phase": "steady",
    },
    "projection_endpoint_init": {
        "gpu": 2,
        "m": 197,
        "k": 768,
        "n": 768,
        "m_ctas": 7,
        "tail_kind": "endpoint",
        "activation_issue_policy": "full_m32",
        "phase": "init",
    },
    "projection_endpoint_steady": {
        "gpu": 3,
        "m": 197,
        "k": 768,
        "n": 768,
        "m_ctas": 7,
        "tail_kind": "endpoint",
        "activation_issue_policy": "full_m32",
        "phase": "steady",
    },
    "fc1_init": {
        "gpu": 4,
        "m": 197,
        "k": 768,
        "n": 3072,
        "m_ctas": 8,
        "tail_kind": "fc1_stbif",
        "activation_issue_policy": "valid_m16",
        "phase": "init",
    },
    "fc1_steady": {
        "gpu": 5,
        "m": 197,
        "k": 768,
        "n": 3072,
        "m_ctas": 8,
        "tail_kind": "fc1_stbif",
        "activation_issue_policy": "valid_m16",
        "phase": "steady",
    },
    "fc2_endpoint_init": {
        "gpu": 6,
        "m": 197,
        "k": 3072,
        "n": 768,
        "m_ctas": 7,
        "tail_kind": "endpoint",
        "activation_issue_policy": "full_m32",
        "phase": "init",
    },
    "fc2_endpoint_steady": {
        "gpu": 7,
        "m": 197,
        "k": 3072,
        "n": 768,
        "m_ctas": 7,
        "tail_kind": "endpoint",
        "activation_issue_policy": "full_m32",
        "phase": "steady",
    },
    "fc2_tail": {
        "gpu": 0,
        "m": 197,
        "k": 3072,
        "n": 768,
        "m_ctas": 7,
        "tail_kind": "direct_global",
        "activation_issue_policy": "full_m32",
        "phase": "all",
    },
}


STAGE_ORDER = (
    "setup_control",
    "global_to_shared_issue",
    "global_to_shared_sync",
    "shared_to_register_activation",
    "shared_to_register_weight",
    "bmma_compute",
    "mainloop_integer_accumulate_control",
    "fp16_epilogue",
    "fp16_output_to_shared",
    "output_sync",
    "qkv_stbif_state_pack",
    "endpoint_residual_state_pack",
    "fc1_stbif_state_pack",
    "direct_global_writeback",
    "other_tail_control",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--report-prefix",
        default="snn_s7_5_3_linear_bottleneck",
        help="basename prefix shared by the NCU reports",
    )
    parser.add_argument("--variant-label", default="S7.5.3")
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--transformer-blocks", type=int, default=12)
    parser.add_argument(
        "--latency-json",
        type=Path,
        default=None,
        help=(
            "Optional external batched-CUDA-Graph latency artifact.  It is "
            "validated and referenced but not interpreted by this structural "
            "NCU summarizer."
        ),
    )
    return parser.parse_args()


def report_paths(
    profile_dir: Path, report_prefix: str, case: str, gpu: int
) -> dict[str, Any]:
    prefix = profile_dir / f"{report_prefix}_{case}"
    return {
        "warm": Path(f"{prefix}_metrics_gpu{gpu}.ncu-rep"),
        "cold": Path(f"{prefix}_cold_metrics_gpu{gpu}.ncu-rep"),
        "source": [
            Path(f"{prefix}_gpu{gpu}.ncu-rep"),
            Path(f"{prefix}_r2_gpu{gpu}.ncu-rep"),
            Path(f"{prefix}_r3_gpu{gpu}.ncu-rep"),
        ],
    }


def phase_boundaries(
    instructions: Mapping[int, Mapping[str, Any]],
    case: str,
) -> dict[str, int | None]:
    ldgsts = [
        offset
        for offset, record in instructions.items()
        if s75.opcode(str(record["assembly"])).startswith("LDGSTS")
    ]
    bmmas = [
        offset
        for offset, record in instructions.items()
        if s75.opcode(str(record["assembly"])).startswith("BMMA")
    ]
    if not ldgsts or not bmmas:
        raise RuntimeError("profiled kernel lacks LDGSTS or BMMA instructions")

    last_bmma = max(bmmas)
    output_stores = sorted(
        offset
        for offset, record in instructions.items()
        if offset > last_bmma
        and s75.opcode(str(record["assembly"])).startswith("STS")
    )
    barriers = []
    if output_stores:
        barriers = sorted(
            offset
            for offset, record in instructions.items()
            if offset > output_stores[0]
            and s75.opcode(str(record["assembly"])).startswith(
                ("BAR", "BSYNC")
            )
        )

    # Compiler reconvergence BSYNC instructions occur between individual
    # epilogue stores.  They are not the CTA-wide shared-memory hand-off.  The
    # lineinfo reports let us anchor that boundary to the source
    # __syncthreads, avoiding an early split of the FP16 epilogue.
    tail_kind = str(CASE_SPECS[case]["tail_kind"])
    handoff_line = 2271 if tail_kind == "fc1_stbif" else 2963
    output_line_range = (
        range(2240, 2272) if tail_kind == "fc1_stbif" else range(2910, 2964)
    )

    def kernel_lines(record: Mapping[str, Any]) -> set[int]:
        return {
            int(line)
            for file_path, line, _source in record.get("contexts", set())
            if file_path
            and str(file_path).endswith("w5a1_bgemm_kernel.cu")
            and line is not None
        }

    lineinfo_stores = sorted(
        offset
        for offset, record in instructions.items()
        if offset > last_bmma
        and s75.opcode(str(record["assembly"])).startswith("STS")
        and any(line in output_line_range for line in kernel_lines(record))
    )
    lineinfo_barriers = sorted(
        offset
        for offset, record in instructions.items()
        if offset > last_bmma
        and s75.opcode(str(record["assembly"])).startswith(("BAR", "BSYNC"))
        and handoff_line in kernel_lines(record)
    )
    return {
        "first_ldgsts": min(ldgsts),
        "last_bmma": last_bmma,
        "first_output_sts": (
            lineinfo_stores[0]
            if lineinfo_stores
            else (output_stores[0] if output_stores else None)
        ),
        "first_output_barrier": (
            lineinfo_barriers[0]
            if lineinfo_barriers
            else (barriers[0] if barriers else None)
        ),
    }


def classify_instruction(
    case: str,
    offset: int,
    assembly: str,
    boundaries: Mapping[str, int | None],
) -> str:
    spec = CASE_SPECS[case]
    tail_kind = str(spec["tail_kind"])
    op = s75.opcode(assembly)
    first_ldgsts = int(boundaries["first_ldgsts"] or 0)
    last_bmma = int(boundaries["last_bmma"] or 0)
    first_output_sts = boundaries["first_output_sts"]
    first_output_barrier = boundaries["first_output_barrier"]

    # LDGSTS destination offsets are stage-relative in the double buffer and
    # are not a reliable A/W identity.  The independent tile model below owns
    # the global-to-shared operand split.
    if op.startswith("LDGSTS"):
        return "global_to_shared_issue"
    if offset <= last_bmma:
        if op.startswith(("LDGDEPBAR", "DEPBAR", "BAR", "BSYNC")):
            return "global_to_shared_sync"
        if op.startswith("LDS.128"):
            return "shared_to_register_activation"
        if op.startswith("LDS.64"):
            return "shared_to_register_weight"
        if op.startswith(("BMMA", "WARPSYNC")):
            return "bmma_compute"
        return (
            "setup_control"
            if offset < first_ldgsts
            else "mainloop_integer_accumulate_control"
        )

    if tail_kind == "direct_global":
        return (
            "direct_global_writeback" if op.startswith("STG")
            else "fp16_epilogue"
        )

    if first_output_sts is None or first_output_barrier is None:
        # A fused tail must stage the FP16 linear tile in shared memory.  Keep
        # parsing useful for diagnostics, then fail with a targeted validation
        # in stage_totals instead of falsely calling the tail a dense drain.
        return "other_tail_control"
    if offset < first_output_barrier:
        return (
            "fp16_output_to_shared"
            if op.startswith("STS")
            else "fp16_epilogue"
        )
    if offset == first_output_barrier:
        return "output_sync"

    # In S7.5.3 none of these fused tails is a dense shared-to-global drain.
    # Their STG instructions update residual/state/tracer/PackedA2 outputs.
    return {
        "qkv_stbif": "qkv_stbif_state_pack",
        "endpoint": "endpoint_residual_state_pack",
        "fc1_stbif": "fc1_stbif_state_pack",
    }[tail_kind]


def stage_totals(source: dict[str, Any], case: str) -> dict[str, Any]:
    instructions = source["instructions"]
    boundaries = phase_boundaries(instructions, case)
    if CASE_SPECS[case]["tail_kind"] != "direct_global" and (
        boundaries["first_output_sts"] is None
        or boundaries["first_output_barrier"] is None
    ):
        raise RuntimeError(
            f"{case} lacks the FP16 shared handoff expected from its fused tail"
        )

    stages: dict[str, defaultdict[str, float]] = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    address_counts: defaultdict[str, int] = defaultdict(int)
    for offset, record in instructions.items():
        stage = classify_instruction(
            case, offset, str(record["assembly"]), boundaries
        )
        address_counts[stage] += 1
        for field in s75.SOURCE_COUNTER_FIELDS + s75.SOURCE_SAMPLE_FIELDS:
            stages[stage][field] += float(record["metrics"].get(field, 0.0))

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
                    for field in (
                        s75.SOURCE_COUNTER_FIELDS + s75.SOURCE_SAMPLE_FIELDS
                    )
                },
            }
            for stage in STAGE_ORDER
        },
    }


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def combine_source_runs(
    runs: list[dict[str, Any]],
    case: str,
    grid_size: float,
    diagnostic_latency_us: float,
) -> dict[str, Any]:
    hashes = {run["normalized_sass_sha256"] for run in runs}
    if len(hashes) != 1:
        raise RuntimeError(f"{case} source reports contain different SASS")
    totals = [stage_totals(run, case) for run in runs]

    combined: dict[str, dict[str, Any]] = {}
    for stage in STAGE_ORDER:
        row: dict[str, Any] = {
            "unique_sass_addresses": int(
                _median(
                    [
                        float(total["stages"][stage]["unique_sass_addresses"])
                        for total in totals
                    ]
                )
            )
        }
        for field in s75.SOURCE_COUNTER_FIELDS:
            row[field] = _median(
                [float(total["stages"][stage][field]) for total in totals]
            )
        for field in s75.SOURCE_SAMPLE_FIELDS:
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
            "l1_global_tag_requests": row["L1 Tag Requests Global"] / grid_size,
            "l2_theoretical_sectors": (
                row["L2 Theoretical Sectors Global"] / grid_size
            ),
            "requested_global_bytes": row["requested_global_bytes"] / grid_size,
        }
        combined[stage] = row

    not_issued_total = sum(
        row["Warp Stall Sampling (Not-issued Samples)"]
        for row in combined.values()
    )
    all_sample_total = sum(
        row["Warp Stall Sampling (All Samples)"] for row in combined.values()
    )
    instruction_total = sum(
        row["Instructions Executed"] for row in combined.values()
    )
    for row in combined.values():
        row["all_sample_fraction"] = (
            row["Warp Stall Sampling (All Samples)"] / all_sample_total
            if all_sample_total
            else 0.0
        )
        row["diagnostic_ncu_all_sample_equivalent_us"] = (
            row["all_sample_fraction"] * diagnostic_latency_us
        )
        row["not_issued_sample_fraction"] = (
            row["Warp Stall Sampling (Not-issued Samples)"] / not_issued_total
            if not_issued_total
            else 0.0
        )
        row["executed_instruction_fraction"] = (
            row["Instructions Executed"] / instruction_total
            if instruction_total
            else 0.0
        )

    def ranking(sample_field: str, fraction_field: str) -> list[dict[str, Any]]:
        rows = [
            {
                "stage": stage,
                "samples": row[sample_field],
                "fraction": row[fraction_field],
            }
            for stage, row in combined.items()
        ]
        return sorted(rows, key=lambda item: item["samples"], reverse=True)

    return {
        "method": {
            "address_identity": (
                "absolute SASS address within each report; normalized offset "
                "across ASLR-distinct runs"
            ),
            "inline_deduplication": (
                "one metric contribution per SASS address; repeated inline "
                "source mappings use the maximum identical hardware value"
            ),
            "deterministic_counters": "median across three source reports",
            "pc_sampling": "pooled sum across three source reports",
            "diagnostic_time_scaling": (
                "all-PC-sample fraction times warm NCU duration; diagnostic "
                "warp-residency proxy only, not production phase wall time"
            ),
            "global_to_shared_operand_split": (
                "independent logical tile model; double-buffer LDGSTS "
                "destination offsets are not used to infer A versus W"
            ),
        },
        "reports": [
            {key: value for key, value in run.items() if key != "instructions"}
            for run in runs
        ],
        "normalized_sass_sha256": next(iter(hashes)),
        "stage_boundaries_from_first_run": totals[0]["boundaries"],
        "stages": combined,
        "ranking_by_not_issued_pc_samples": ranking(
            "Warp Stall Sampling (Not-issued Samples)",
            "not_issued_sample_fraction",
        ),
        "ranking_by_all_pc_samples": ranking(
            "Warp Stall Sampling (All Samples)", "all_sample_fraction"
        ),
    }


def logical_traffic_model(
    case: str, spec: Mapping[str, Any], launched_ctas: int
) -> dict[str, Any]:
    """Return exact M32xN64 W4A2 tile traffic independent of cache behavior."""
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
    # One full M32xN64xK256 iteration stages A2=2 KiB and W4=8 KiB.
    g2s_a_full = 2048
    g2s_w_full = 8192
    # Four warp-N consumers reread A; two warp-M consumers reread W.
    s2r_a_full = 8192
    s2r_w_full = 16384
    bmma_full = 128

    if spec["activation_issue_policy"] == "valid_m16":
        g2s_a_launch = (
            n64_ctas * valid_m16 * k256_iterations * (g2s_a_full // 2)
        )
    else:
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

    dense_tile_bytes = m * n * 2
    dense_global_bytes = (
        dense_tile_bytes if spec["tail_kind"] == "direct_global" else 0
    )
    linear_parameter_unique_bytes = n * 4
    endpoint_parameter_unique_bytes = (
        n * 4 if spec["tail_kind"] == "endpoint" else 0
    )
    linear_parameter_cta_tile_bytes = linear_parameter_unique_bytes * m_ctas
    endpoint_parameter_cta_tile_bytes = (
        endpoint_parameter_unique_bytes * m_ctas
    )
    return {
        "basis": (
            "exact M32xN64 W4A2 K256 tile model; issued/useful payloads, "
            "not actual DRAM misses"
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
            "linear_fp16_tile_bytes": dense_tile_bytes,
            "dense_fp16_global_output_bytes": dense_global_bytes,
            # Unique FP16 parameter footprint.  This is intentionally not
            # multiplied by CTA count: CTA-issued parameter requests and
            # cache-line traffic are separate measurement domains.
            "linear_fp16_scale_plus_bias_unique_bytes": (
                linear_parameter_unique_bytes
            ),
            "endpoint_fp16_scale_plus_bias_unique_bytes": (
                endpoint_parameter_unique_bytes
            ),
            "fp16_parameter_unique_bytes": (
                linear_parameter_unique_bytes
                + endpoint_parameter_unique_bytes
            ),
            # Lower-bound logical payload: count one N64 parameter slice per
            # M-CTA.  The generated load instructions can request more bytes
            # because warp_m/lane groups reload or broadcast the same values.
            "linear_fp16_scale_plus_bias_cta_tile_logical_bytes": (
                linear_parameter_cta_tile_bytes
            ),
            "endpoint_fp16_scale_plus_bias_cta_tile_logical_bytes": (
                endpoint_parameter_cta_tile_bytes
            ),
            "fp16_parameter_cta_tile_logical_bytes": (
                linear_parameter_cta_tile_bytes
                + endpoint_parameter_cta_tile_bytes
            ),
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


FUSED_IO_FIELDS = (
    "global_read_addressed_bytes",
    "global_write_addressed_bytes",
    "state_semantic_write_bytes",
    "packed_output_physical_write_bytes",
    "dense_fp16_global_output_bytes",
)


def fused_global_io_model(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return source-level addressed tail IO, before cache-line amplification."""
    m = int(spec["m"])
    n = int(spec["n"])
    phase = str(spec["phase"])
    tail_kind = str(spec["tail_kind"])
    values = {field: 0 for field in FUSED_IO_FIELDS}

    if tail_kind == "qkv_stbif":
        voltage_bytes = m * n * 2
        cumulative_valid_bytes = m * n
        if phase == "init":
            # Cumulative is physically initialized through the 208-row
            # padded layout; voltage is predicated to the 197 valid rows.
            cumulative_write_bytes = ((m + 15) // 16 * 16) * n
            values["global_write_addressed_bytes"] = (
                voltage_bytes + cumulative_write_bytes
            )
        else:
            state_bytes = voltage_bytes + cumulative_valid_bytes
            values["global_read_addressed_bytes"] = state_bytes
            values["global_write_addressed_bytes"] = state_bytes
        values["state_semantic_write_bytes"] = values[
            "global_write_addressed_bytes"
        ]
    elif tail_kind == "endpoint":
        residual_bytes = m * n * 2
        cumulative_bytes = residual_bytes
        tracer_bytes = m * n
        state_bytes = residual_bytes + cumulative_bytes + tracer_bytes
        values["global_read_addressed_bytes"] = (
            residual_bytes if phase == "init" else state_bytes
        )
        values["state_semantic_write_bytes"] = state_bytes
        # Init also clears padding words not emitted by the main CTA grid.
        packed_bytes = 65_536 if phase == "init" else 43_008
        values["packed_output_physical_write_bytes"] = packed_bytes
        values["global_write_addressed_bytes"] = state_bytes + packed_bytes
    elif tail_kind == "fc1_stbif":
        voltage_bytes = m * n * 2
        tracer_bytes = m * n
        state_bytes = voltage_bytes + tracer_bytes
        if phase == "steady":
            values["global_read_addressed_bytes"] = state_bytes
        values["state_semantic_write_bytes"] = state_bytes
        packed_bytes = ((m + 127) // 128 * 128) * (n // 32) * 2 * 4
        values["packed_output_physical_write_bytes"] = packed_bytes
        values["global_write_addressed_bytes"] = state_bytes + packed_bytes
    elif tail_kind == "direct_global":
        dense_bytes = m * n * 2
        values["dense_fp16_global_output_bytes"] = dense_bytes
        values["global_write_addressed_bytes"] = dense_bytes
    else:
        raise ValueError(f"unsupported tail_kind {tail_kind!r}")

    return {
        "basis": (
            "source-level addressed bytes after predicates; packed outputs "
            "include physical padded stores; not cache-sector or DRAM bytes"
        ),
        **values,
    }


def _weighted_sum(
    values: Mapping[str, float], multiplicities: Mapping[str, int]
) -> float:
    return float(
        sum(float(values[case]) * count for case, count in multiplicities.items())
    )


def weighted_counters(
    profiles: Mapping[str, Any],
    multiplicities: Mapping[str, int],
    cache: str,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    for metric in sorted(s75.PER_CTA_METRICS):
        values = {
            case: profiles[case][cache]["metrics"].get(metric)
            for case in multiplicities
        }
        if all(value is not None for value in values.values()):
            totals[metric] = _weighted_sum(
                {case: float(value) for case, value in values.items()},
                multiplicities,
            )
    return totals


LOGICAL_SUM_FIELDS = (
    "global_to_shared_activation_bytes",
    "global_to_shared_weight_bytes",
    "shared_to_register_activation_useful_bytes",
    "shared_to_register_weight_useful_bytes",
    "bmma_warp_instructions_executed",
    "bmma_warp_instructions_effective_math",
    "linear_fp16_tile_bytes",
    "dense_fp16_global_output_bytes",
    "linear_fp16_scale_plus_bias_unique_bytes",
    "endpoint_fp16_scale_plus_bias_unique_bytes",
    "fp16_parameter_unique_bytes",
    "linear_fp16_scale_plus_bias_cta_tile_logical_bytes",
    "endpoint_fp16_scale_plus_bias_cta_tile_logical_bytes",
    "fp16_parameter_cta_tile_logical_bytes",
)


def weighted_logical_traffic(
    profiles: Mapping[str, Any], multiplicities: Mapping[str, int]
) -> dict[str, float]:
    totals = {
        field: _weighted_sum(
            {
                case: float(
                    profiles[case]["logical_traffic_model"]["per_launch"][field]
                )
                for case in multiplicities
            },
            multiplicities,
        )
        for field in LOGICAL_SUM_FIELDS
    }
    g2s_total = (
        totals["global_to_shared_activation_bytes"]
        + totals["global_to_shared_weight_bytes"]
    )
    s2r_total = (
        totals["shared_to_register_activation_useful_bytes"]
        + totals["shared_to_register_weight_useful_bytes"]
    )
    totals.update(
        {
            "global_to_shared_activation_fraction": (
                totals["global_to_shared_activation_bytes"] / g2s_total
            ),
            "global_to_shared_weight_fraction": (
                totals["global_to_shared_weight_bytes"] / g2s_total
            ),
            "shared_to_register_activation_fraction": (
                totals["shared_to_register_activation_useful_bytes"] / s2r_total
            ),
            "shared_to_register_weight_fraction": (
                totals["shared_to_register_weight_useful_bytes"] / s2r_total
            ),
        }
    )
    return totals


SOURCE_SUM_FIELDS = (
    "Instructions Executed",
    "Thread Instructions Executed",
    "L1 Tag Requests Global",
    "L1 Wavefronts Shared",
    "L2 Theoretical Sectors Global",
    "requested_global_bytes",
    "Warp Stall Sampling (Not-issued Samples)",
    "Warp Stall Sampling (All Samples)",
    "diagnostic_ncu_all_sample_equivalent_us",
)


def weighted_source_stages(
    profiles: Mapping[str, Any], multiplicities: Mapping[str, int]
) -> dict[str, dict[str, float]]:
    return {
        stage: {
            field: _weighted_sum(
                {
                    case: float(profiles[case]["source"]["stages"][stage][field])
                    for case in multiplicities
                },
                multiplicities,
            )
            for field in SOURCE_SUM_FIELDS
        }
        for stage in STAGE_ORDER
    }


def _phase_multiplicities(phase: str, block_count: int) -> dict[str, int]:
    suffix = "init" if phase == "t1" else "steady"
    return {
        f"qkv_{suffix}": block_count,
        f"projection_endpoint_{suffix}": block_count,
        f"fc1_{suffix}": block_count,
        f"fc2_endpoint_{suffix}": block_count - 1,
        "fc2_tail": 1,
    }


def _summary_for_multiplicities(
    profiles: Mapping[str, Any],
    multiplicities: Mapping[str, int],
    block_divisor: int,
) -> dict[str, Any]:
    durations = {
        case: float(profiles[case]["diagnostic_warm_ncu_duration_us"])
        for case in multiplicities
    }
    total_duration = _weighted_sum(durations, multiplicities)
    warm = weighted_counters(profiles, multiplicities, "warm")
    cold = weighted_counters(profiles, multiplicities, "cold")
    logical = weighted_logical_traffic(profiles, multiplicities)
    source = weighted_source_stages(profiles, multiplicities)
    fused_io = {
        field: _weighted_sum(
            {
                case: float(profiles[case]["fused_global_io_model"][field])
                for case in multiplicities
            },
            multiplicities,
        )
        for field in FUSED_IO_FIELDS
    }

    def averaged(values: Mapping[str, float]) -> dict[str, float]:
        return {key: value / block_divisor for key, value in values.items()}

    logical_mean = {
        field: logical[field] / block_divisor for field in LOGICAL_SUM_FIELDS
    }
    # Fractions are intensive properties; dividing them by the block count
    # would turn a valid A/W ratio into a meaningless value.
    logical_mean.update(
        {
            key: value
            for key, value in logical.items()
            if key not in LOGICAL_SUM_FIELDS
        }
    )

    return {
        "case_multiplicities": dict(multiplicities),
        "diagnostic_warm_ncu_duration_us_total": total_duration,
        "diagnostic_warm_ncu_duration_us_mean_per_transformer_block": (
            total_duration / block_divisor
        ),
        "warm_full_kernel_additive_extensive_counters_total": warm,
        "warm_full_kernel_additive_extensive_counters_mean_per_block": averaged(
            warm
        ),
        "cold_full_kernel_additive_extensive_counters_total": cold,
        "cold_full_kernel_additive_extensive_counters_mean_per_block": averaged(
            cold
        ),
        "independent_logical_traffic_total": logical,
        "independent_logical_traffic_mean_per_block": logical_mean,
        "fused_global_io_addressed_payload_total": fused_io,
        "fused_global_io_addressed_payload_mean_per_block": averaged(fused_io),
        "source_event_totals": source,
        "source_event_means_per_block": {
            stage: averaged(fields) for stage, fields in source.items()
        },
    }


def transformer_block_summary(
    profiles: Mapping[str, Any], block_count: int
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for phase in ("t1", "steady"):
        suffix = "init" if phase == "t1" else "steady"
        all_blocks = _phase_multiplicities(phase, block_count)
        fused_boundary_block = {
            f"qkv_{suffix}": 1,
            f"projection_endpoint_{suffix}": 1,
            f"fc1_{suffix}": 1,
            f"fc2_endpoint_{suffix}": 1,
        }
        terminal_block = {
            f"qkv_{suffix}": 1,
            f"projection_endpoint_{suffix}": 1,
            f"fc1_{suffix}": 1,
            "fc2_tail": 1,
        }
        summaries[phase] = {
            "network_weighting_contract": (
                f"{block_count - 1} blocks use fused FC2->next-norm1; "
                "the final block uses one terminal FC2"
            ),
            "all_transformer_blocks": _summary_for_multiplicities(
                profiles, all_blocks, block_count
            ),
            "representative_fused_boundary_block": _summary_for_multiplicities(
                profiles, fused_boundary_block, 1
            ),
            "terminal_block": _summary_for_multiplicities(
                profiles, terminal_block, 1
            ),
        }
    return summaries


def external_latency_reference(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    parsed = json.loads(raw)
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "top_level_type": type(parsed).__name__,
        "top_level_keys": sorted(parsed) if isinstance(parsed, dict) else None,
        "interpretation": (
            "external reference only; this NCU summarizer does not assume "
            "the artifact's internal schema"
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.transformer_blocks < 2:
        raise ValueError("--transformer-blocks must be at least 2")
    ncu = shutil.which(args.ncu)
    if ncu is None:
        raise FileNotFoundError(f"cannot locate NCU executable {args.ncu!r}")

    profiles: dict[str, Any] = {}
    expected_reports: dict[str, dict[str, Any]] = {}
    for case, spec in CASE_SPECS.items():
        gpu = int(spec["gpu"])
        paths = report_paths(args.profile_dir, args.report_prefix, case, gpu)
        expected_reports[case] = {
            "warm": str(paths["warm"].resolve()),
            "cold": str(paths["cold"].resolve()),
            "source": [str(path.resolve()) for path in paths["source"]],
        }
        warm = s75.parse_raw_page(ncu, paths["warm"])
        cold = s75.parse_raw_page(ncu, paths["cold"])
        if warm["kernel_name"] != cold["kernel_name"]:
            raise RuntimeError(f"{case} warm/cold reports use different kernels")
        if cold["metrics"]["grid_size"] != warm["metrics"]["grid_size"]:
            raise RuntimeError(f"{case} warm/cold reports use different grids")

        grid_size = float(warm["metrics"]["grid_size"])
        duration_ns = warm["metrics"]["duration_ns"]
        if duration_ns is None:
            raise RuntimeError(f"{case} warm report lacks gpu duration")
        diagnostic_latency_us = float(duration_ns) / 1000.0
        source_runs = [
            s75.parse_source_page(ncu, path) for path in paths["source"]
        ]
        profiles[case] = {
            "gpu": gpu,
            "phase": spec["phase"],
            "tail_kind": spec["tail_kind"],
            "diagnostic_warm_ncu_duration_us": diagnostic_latency_us,
            "logical_traffic_model": logical_traffic_model(
                case, spec, int(grid_size)
            ),
            "fused_global_io_model": fused_global_io_model(spec),
            "warm": warm,
            "cold": cold,
            "source": combine_source_runs(
                source_runs, case, grid_size, diagnostic_latency_us
            ),
        }

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_3_linear_ncu_bottleneck_profile",
        "ncu": ncu,
        "ncu_version": subprocess.run(
            [ncu, "--version"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip(),
        "external_latency_artifact": external_latency_reference(
            args.latency_json
        ),
        "scope": {
            "variant": args.variant_label,
            "report_prefix": args.report_prefix,
            "linear_cases": list(CASE_SPECS),
            "case_gpu_mapping": {
                case: int(spec["gpu"]) for case, spec in CASE_SPECS.items()
            },
            "transformer_blocks": args.transformer_blocks,
            "expected_reports": expected_reports,
            "per_cta_definition": (
                "extensive hardware counter divided by launch__grid_size; "
                "kernel duration is not divided because CTAs run concurrently"
            ),
            "warm_cold_definition": (
                "cache-control-none and cache-control-all NCU reports"
            ),
        },
        "provenance": {
            "sources": {
                str(path.relative_to(REPO_DIR)): sha256_file(path)
                for path in (
                    REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
                    REPO_DIR / "scripts/profile_snn_s7_5_3_kernel.py",
                    Path(__file__).resolve(),
                )
            },
            "reports": {
                str(path): sha256_file(Path(path))
                for paths in expected_reports.values()
                for value in paths.values()
                for path in (value if isinstance(value, list) else [value])
            },
        },
        "limitations": [
            (
                "NCU counters and PC samples are structural diagnostics, not "
                "an additive wall-time breakdown."
            ),
            (
                "The diagnostic time proxy uses warm NCU duration, not "
                "production batched-CUDA-Graph latency."
            ),
            (
                "Actual DRAM bytes are whole-kernel counters and cannot be "
                "split into activation and weight operands."
            ),
            (
                "The logical A/W model reports issued/useful tile payloads, "
                "not actual DRAM misses."
            ),
            (
                "Double-buffer LDGSTS offsets are not used to infer A versus "
                "W; the exact tile model provides that split."
            ),
            (
                "FP16 conversion/scale/bias and FP16 output STS share one "
                "epilogue path and do not form independently timed stages."
            ),
            (
                "S7.5.3 QKV and endpoint tails update state/PackedA2 outputs; "
                "they are not dense shared-to-global drains."
            ),
            "Per-CTA values are launched-CTA means and include M-tail or padded CTAs.",
            "Init and steady cases are separate because state-read behavior differs.",
            (
                "Per-network source sample totals extrapolate representative "
                "case samples by layer multiplicity; they are not observations "
                "of one complete network execution."
            ),
        ],
        "profiles": profiles,
        "per_transformer_block": transformer_block_summary(
            profiles, args.transformer_blocks
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")
    for case, profile in profiles.items():
        ranking = profile["source"]["ranking_by_all_pc_samples"]
        dominant = next((row for row in ranking if row["samples"] > 0), None)
        dominant_text = (
            f"{dominant['stage']} ({100.0 * dominant['fraction']:.1f}%)"
            if dominant is not None
            else "no PC samples"
        )
        print(
            f"{case}: ncu_warm={profile['diagnostic_warm_ncu_duration_us']:.6f} us "
            f"dominant_all_sample_stage={dominant_text}"
        )


if __name__ == "__main__":
    main()
