#!/usr/bin/env python3
"""Build the S10.7 register-owner linear/tail breakdown.

Unchanged S10.6 cubins are inherited explicitly.  FC1 steady and FC2 use
fresh three-run SourceCounters reports and a direct-register tail boundary.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import summarize_snn_s10_6_linear_breakdown as s106  # noqa: E402
import summarize_snn_s7_5_linear_bottlenecks as common  # noqa: E402


DIRECT_CASES = frozenset(
    ("fc1_steady", "fc2_endpoint_init", "fc2_endpoint_steady")
)
DIRECT_RANGES = {
    "fc1_steady": {"epilogue": (2543, 2571), "tail": (2572, 2675)},
    "fc2_endpoint_init": {"epilogue": (3570, 3597), "tail": (3598, 3726)},
    "fc2_endpoint_steady": {"epilogue": (3570, 3597), "tail": (3598, 3687)},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, default=REPO_DIR / "results/profiles")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ncu", default="/usr/bin/ncu")
    parser.add_argument(
        "--s106-breakdown",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s10_6_linear_breakdown_gpu0.json",
    )
    parser.add_argument(
        "--forward-latency",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s10_7_fused_kernel_production_forward_gpu0.json",
    )
    parser.add_argument(
        "--reverse-latency",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s10_7_fused_kernel_production_reverse_gpu0.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s10_7_accumulator_owner_linear_breakdown_gpu0.json",
    )
    return parser.parse_args()


def _has_line(record: Mapping[str, Any], first: int, last: int) -> bool:
    return any(first <= line <= last for line in s106.source_lines(record))


def _first_line_offset(
    instructions: Mapping[int, Mapping[str, Any]], first: int, last: int
) -> int:
    offsets = [
        offset
        for offset, record in instructions.items()
        if _has_line(record, first, last)
    ]
    if not offsets:
        raise RuntimeError(f"cannot locate source lines {first}:{last}")
    return min(offsets)


def direct_boundaries(
    instructions: Mapping[int, Mapping[str, Any]], case: str
) -> dict[str, int]:
    ldgsts = [
        offset
        for offset, record in instructions.items()
        if common.opcode(str(record["assembly"])).startswith("LDGSTS")
    ]
    bmmas = [
        offset
        for offset, record in instructions.items()
        if common.opcode(str(record["assembly"])).startswith("BMMA")
    ]
    ranges = DIRECT_RANGES[case]
    return {
        "first_ldgsts": min(ldgsts),
        "last_bmma": max(bmmas),
        "direct_epilogue_start": _first_line_offset(
            instructions, *ranges["epilogue"]
        ),
        "direct_tail_start": _first_line_offset(instructions, *ranges["tail"]),
    }


def direct_classify(
    case: str,
    offset: int,
    record: Mapping[str, Any],
    boundaries: Mapping[str, int],
) -> str:
    op = common.opcode(str(record["assembly"]))
    if op.startswith("LDGSTS"):
        return "global_to_shared_issue"
    if offset <= boundaries["last_bmma"]:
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
            if offset < boundaries["first_ldgsts"]
            else "mainloop_integer_accumulate_control"
        )

    if offset < boundaries["direct_epilogue_start"]:
        return (
            "global_to_shared_sync"
            if op.startswith(("LDGDEPBAR", "DEPBAR", "BAR", "BSYNC"))
            else "mainloop_integer_accumulate_control"
        )
    ranges = DIRECT_RANGES[case]
    if _has_line(record, *ranges["epilogue"]) or _has_line(record, 562, 580):
        return "fp16_epilogue"
    if offset < boundaries["direct_tail_start"]:
        return "fp16_epilogue"
    return "fused_tail"


def direct_tail_substage(case: str, record: Mapping[str, Any]) -> str:
    lines = s106.source_lines(record)
    files = s106.context_file_names(record)
    if any(587 <= line <= 623 for line in lines):
        return "packed_output_build_write"
    if case == "fc1_steady":
        if any(2647 <= line <= 2675 for line in lines):
            return "padding_zero"
        if any(2634 <= line <= 2645 for line in lines):
            return "packed_output_build_write"
        if any(2620 <= line <= 2631 for line in lines):
            return "state_writeback"
        if "stbif_vec4.cuh" in files or any(2617 <= line <= 2619 for line in lines):
            return "neuron_quantize_decision"
        if any(2590 <= line <= 2616 for line in lines):
            return "state_read_decode_accumulate"
        if any(2572 <= line <= 2589 for line in lines):
            return "setup_index_parameter"
        return "control_exit_other"

    if any(3689 <= line <= 3726 for line in lines):
        return "padding_zero"
    if any(3677 <= line <= 3687 for line in lines):
        return "packed_output_build_write"
    if any(3611 <= line <= 3616 for line in lines):
        return "residual_read_add_write"
    if any(3630 <= line <= 3631 or 3665 <= line <= 3675 for line in lines):
        return "state_writeback"
    if "stbif_vec4.cuh" in files or any(3633 <= line <= 3664 for line in lines):
        return "neuron_quantize_decision"
    if any(3618 <= line <= 3629 for line in lines):
        return "state_read_decode_accumulate"
    if any(3598 <= line <= 3610 for line in lines):
        return "setup_index_parameter"
    return "control_exit_other"


def direct_stage_totals(parsed: dict[str, Any], case: str) -> dict[str, Any]:
    boundaries = direct_boundaries(parsed["instructions"], case)
    stages = {stage: {} for stage in s106.STAGE_ORDER}
    addresses = {stage: 0 for stage in s106.STAGE_ORDER}
    accumulators = {
        stage: {field: 0.0 for field in common.SOURCE_COUNTER_FIELDS + common.SOURCE_SAMPLE_FIELDS}
        for stage in s106.STAGE_ORDER
    }
    for offset, record in parsed["instructions"].items():
        stage = direct_classify(case, offset, record, boundaries)
        addresses[stage] += 1
        for field in accumulators[stage]:
            accumulators[stage][field] += float(record["metrics"].get(field, 0.0))
    for stage in s106.STAGE_ORDER:
        stages[stage] = {
            "unique_sass_addresses": addresses[stage],
            **accumulators[stage],
        }
    return {
        "boundaries": {key: f"0x{value:x}" for key, value in boundaries.items()},
        "stages": stages,
    }


def direct_tail_totals(parsed: dict[str, Any], case: str) -> dict[str, Any]:
    boundaries = direct_boundaries(parsed["instructions"], case)
    result = {
        stage: {
            "unique_sass_addresses": 0,
            **{field: 0.0 for field in common.SOURCE_COUNTER_FIELDS + common.SOURCE_SAMPLE_FIELDS},
        }
        for stage in s106.TAIL_SUBSTAGE_ORDER
    }
    for offset, record in parsed["instructions"].items():
        if direct_classify(case, offset, record, boundaries) != "fused_tail":
            continue
        stage = direct_tail_substage(case, record)
        result[stage]["unique_sass_addresses"] += 1
        for field in common.SOURCE_COUNTER_FIELDS + common.SOURCE_SAMPLE_FIELDS:
            result[stage][field] += float(record["metrics"].get(field, 0.0))
    return result


def rescale_inherited(profile: dict[str, Any], latency_us: float) -> None:
    profile["isolated_cuda_graph_latency_us"] = latency_us
    for row in profile["stages"].values():
        row["isolated_latency_equivalent_us_proxy"] = (
            row["all_sample_fraction"] * latency_us
        )
    tail = profile["tail_summary"]
    tail["post_handoff_equivalent_us_proxy"] = tail["post_handoff_fraction"] * latency_us
    tail["semantic_equivalent_us_proxy"] = (
        tail["semantic_fraction_including_prefetch"] * latency_us
    )
    for row in profile["tail_internal_breakdown"]["substages"].values():
        row["isolated_latency_equivalent_us_proxy"] = (
            row["fraction_of_full_kernel"] * latency_us
        )


def read_resource_metrics(ncu: str, report: Path) -> dict[str, float]:
    text = subprocess.check_output(
        [ncu, "--import", str(report), "--page", "details", "--csv"], text=True
    )
    wanted = {
        "Registers Per Thread",
        "Block Limit Registers",
        "Block Limit Shared Mem",
        "Achieved Occupancy",
        "sm__sass_inst_executed_op_local_ld.sum",
        "sm__sass_inst_executed_op_local_st.sum",
        "smsp__inst_executed_pipe_tensor_op_imma_v2.sum",
    }
    return {
        row["Metric Name"]: float(row["Metric Value"].replace(",", ""))
        for row in csv.DictReader(text.splitlines())
        if row.get("Metric Name") in wanted
    }


def main() -> None:
    args = parse_args()
    latency = s106.accepted_latencies(
        args.forward_latency,
        args.reverse_latency,
        "ADE_production",
        "S10",
        "S7.5.3",
    )
    baseline = json.loads(args.s106_breakdown.read_text(encoding="utf-8"))
    profiles: dict[str, Any] = {}
    report_hashes: dict[str, str] = {}

    old_phase_boundaries = s106.phase_boundaries
    old_classify = s106.classify
    old_tail = s106.classify_tail_substage
    old_stage_totals = s106.stage_totals
    old_tail_totals = s106.tail_substage_totals
    try:
        s106.phase_boundaries = direct_boundaries
        s106.classify = direct_classify
        s106.classify_tail_substage = direct_tail_substage
        s106.stage_totals = direct_stage_totals
        s106.tail_substage_totals = direct_tail_totals
        for case, spec in s106.CASE_SPECS.items():
            case_latency = latency["cases"][case]["order_balanced_us"]
            if case not in DIRECT_CASES:
                profile = copy.deepcopy(baseline["profiles"][case])
                rescale_inherited(profile, case_latency)
                profile["profile_origin"] = "inherited_identical_S10.6_cubin"
                profiles[case] = profile
                continue
            stem = args.profile_dir / f"snn_s10_7_owner_{case}"
            paths = [
                Path(f"{stem}_gpu{args.gpu}.ncu-rep"),
                Path(f"{stem}_r2_gpu{args.gpu}.ncu-rep"),
                Path(f"{stem}_r3_gpu{args.gpu}.ncu-rep"),
            ]
            parsed = [common.parse_source_page(args.ncu, path) for path in paths]
            profiles[case] = {
                **spec,
                "profile_origin": "fresh_S10.7_register_owner_three_run_NCU",
                "isolated_cuda_graph_latency_us": case_latency,
                **s106.combine_runs(parsed, case, case_latency),
            }
            for path in paths:
                report_hashes[str(path.resolve())] = s106.sha256_file(path)
    finally:
        s106.phase_boundaries = old_phase_boundaries
        s106.classify = old_classify
        s106.classify_tail_substage = old_tail
        s106.stage_totals = old_stage_totals
        s106.tail_substage_totals = old_tail_totals

    resource_reports = {
        "S10.6_fc1_steady": args.profile_dir / "snn_s10_6_fc1_steady_resources_gpu0.ncu-rep",
        "S10.7_fc1_steady": args.profile_dir / "snn_s10_7_owner_fc1_steady_resources_gpu0.ncu-rep",
        "S10.6_fc2_steady": args.profile_dir / "snn_s10_6_fc2_steady_resources_gpu0.ncu-rep",
        "S10.7_fc2_steady": args.profile_dir / "snn_s10_7_owner_fc2_steady_resources_gpu0.ncu-rep",
    }
    resources = {
        key: read_resource_metrics(args.ncu, path)
        for key, path in resource_reports.items()
    }
    output = {
        "schema_version": 1,
        "experiment": "snn_s10_7_accumulator_owner_linear_internal_breakdown",
        "variant": "S10.7 accumulator ownership production path",
        "gpu": args.gpu,
        "method": {
            "stage_fraction": "three-run pooled NCU SourceCounters PC residency",
            "direct_tail_boundary": "first direct register-owner instruction after FP16 accumulator conversion; no shared handoff exists",
            "inherited_cases": "QKV, projection, and FC1 init dispatch the byte-identical S10.6 specialization",
        },
        "isolated_latency": latency,
        "profiles": profiles,
        "resource_metrics": resources,
        "provenance": {
            "kernel": str((REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu").resolve()),
            "fresh_reports": report_hashes,
            "inherited_s106_breakdown": str(args.s106_breakdown.resolve()),
            "resource_reports": {key: str(path.resolve()) for key, path in resource_reports.items()},
        },
        "limitations": [
            "PC sampling is a residency attribution, not independently timed serial phases.",
            "Equivalent microseconds are PC-fraction proxies based on order-balanced CUDA Graph latency.",
            "Unchanged cubins inherit S10.6 fractions and are explicitly labeled as inherited.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")
    for case, profile in profiles.items():
        tail = profile["tail_summary"]
        print(
            f"{case:28s} {profile['profile_origin']:44s} "
            f"latency={profile['isolated_cuda_graph_latency_us']:.6f} us "
            f"tail={100 * tail['post_handoff_fraction']:.2f}%"
        )


if __name__ == "__main__":
    main()
