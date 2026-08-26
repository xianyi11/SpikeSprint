#!/usr/bin/env python3
"""Build a four-stage S11 fused-linear breakdown from NCU reports.

The reported times are latency-equivalent PC-residency proxies.  They are not
independent timers: a fused CUDA kernel overlaps memory service, tensor-core
work, and state prefetch.  Every SASS address is nevertheless assigned once,
so the four top-level stages close to 100% without double counting cp.async.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import summarize_snn_s7_5_linear_bottlenecks as common  # noqa: E402


PROFILE_DIR = REPO_DIR / "results/profiles"
DEFAULT_OUTPUT = PROFILE_DIR / "snn_s11_four_stage_breakdown_gpu0.json"
DEFAULT_FORWARD = PROFILE_DIR / "snn_s11_production_fused_kernel_forward_gpu0.json"
DEFAULT_REVERSE = PROFILE_DIR / "snn_s11_production_fused_kernel_reverse_gpu0.json"

CASE_SPECS: dict[str, dict[str, Any]] = {
    "qkv_init": {"linear": "QKV", "phase": "init", "tail": "qkv"},
    "qkv_steady": {"linear": "QKV", "phase": "steady", "tail": "qkv"},
    "projection_endpoint_init": {
        "linear": "Projection",
        "phase": "init",
        "tail": "endpoint",
    },
    "projection_endpoint_steady": {
        "linear": "Projection",
        "phase": "steady",
        "tail": "endpoint",
    },
    "fc1_init": {"linear": "FC1", "phase": "init", "tail": "fc1"},
    "fc1_steady": {"linear": "FC1", "phase": "steady", "tail": "fc1"},
    "fc2_endpoint_init": {
        "linear": "FC2",
        "phase": "init",
        "tail": "endpoint",
    },
    "fc2_endpoint_steady": {
        "linear": "FC2",
        "phase": "steady",
        "tail": "endpoint",
    },
}

TOP_STAGE_ORDER = ("loading", "bmma_compute", "tail_neuron", "store")
SUBSTAGE_ORDER = (
    "loading_address_pipeline_setup",
    "loading_g2s_activation_issue",
    "loading_g2s_weight_issue",
    "loading_dram_l2_service_pipeline_sync",
    "loading_s2r_activation_fragment",
    "loading_s2r_weight_fragment",
    "bmma_reg_read_tensor_core_int32_accumulate",
    "bmma_pn_weight_plane_result_accumulate_control",
    "bmma_int32_to_fp16_scale_bias_owner",
    "bmma_accumulator_shared_handoff_sync",
    "tail_index_parameter_control",
    "tail_state_residual_parameter_read_decode",
    "tail_neuron_formula",
    "tail_packing_calculation",
    "store_residual_output",
    "store_state_writeback",
    "store_packed_pn_or_qkv",
    "store_padding_other",
)

SUBSTAGE_TO_TOP = {
    name: (
        "loading"
        if name.startswith("loading_")
        else "bmma_compute"
        if name.startswith("bmma_")
        else "tail_neuron"
        if name.startswith("tail_")
        else "store"
    )
    for name in SUBSTAGE_ORDER
}

COUNTER_FIELDS = (
    "Instructions Executed",
    "Thread Instructions Executed",
    "Predicated-On Thread Instructions Executed",
    "L1 Tag Requests Global",
    "L1 Wavefronts Shared",
    "L1 Wavefronts Shared Ideal",
    "L2 Theoretical Sectors Global",
    "L2 Theoretical Sectors Global Ideal",
)
SAMPLE_FIELD = "Warp Stall Sampling (All Samples)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, default=PROFILE_DIR)
    parser.add_argument("--forward-latency", type=Path, default=DEFAULT_FORWARD)
    parser.add_argument("--reverse-latency", type=Path, default=DEFAULT_REVERSE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ncu", default="/usr/bin/ncu")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_lines(record: Mapping[str, Any]) -> set[int]:
    return {
        int(line)
        for file_path, line, _source in record.get("contexts", set())
        if file_path
        and str(file_path).endswith("w5a1_bgemm_kernel.cu")
        and line is not None
    }


def source_files(record: Mapping[str, Any]) -> set[str]:
    return {
        Path(str(file_path)).name
        for file_path, _line, _source in record.get("contexts", set())
        if file_path
    }


def has_line(record: Mapping[str, Any], first: int, last: int) -> bool:
    return any(first <= line <= last for line in source_lines(record))


def has_any_line(record: Mapping[str, Any], ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(has_line(record, first, last) for first, last in ranges)


def first_offset_with_lines(
    instructions: Mapping[int, Mapping[str, Any]],
    ranges: tuple[tuple[int, int], ...],
) -> int:
    offsets = [
        offset
        for offset, record in instructions.items()
        if has_any_line(record, ranges)
    ]
    if not offsets:
        raise RuntimeError(f"cannot locate source ranges {ranges}")
    return min(offsets)


def case_ranges(case: str) -> dict[str, tuple[tuple[int, int], ...]]:
    tail = CASE_SPECS[case]["tail"]
    phase = CASE_SPECS[case]["phase"]
    if tail == "qkv":
        return {
            "epilogue": ((3577, 3689),),
            "tail": ((4594, 4962),),
            "tail_setup": ((4594, 4669),),
            "tail_read": ((4670, 4704),),
            "tail_formula": ((4705, 4738),),
            "tail_pack": ((4739, 4797), (4900, 4960)),
            "padding": ((4830, 4898), (4948, 4958)),
            "prefetch": (),
        }
    if tail == "fc1" and phase == "init":
        return {
            "epilogue": ((2656, 2671), (2816, 2866)),
            "tail": ((3000, 3271),),
            "tail_setup": ((3000, 3039),),
            "tail_read": ((3040, 3114),),
            "tail_formula": ((3116, 3148), (3180, 3211)),
            "tail_pack": ((3149, 3162), (3213, 3227)),
            "padding": ((3243, 3271),),
            "prefetch": (),
        }
    if tail == "fc1":
        return {
            "epilogue": ((2656, 2715),),
            "tail": ((2717, 2814),),
            "tail_setup": ((2717, 2723), (2784, 2788)),
            "tail_read": ((2724, 2751),),
            "tail_formula": ((2752, 2758),),
            "tail_pack": ((2771, 2783),),
            "padding": ((2790, 2812),),
            "prefetch": (),
        }
    prefetch = ((1305, 1333),) if case.startswith("projection") else ()
    if case == "fc2_endpoint_steady":
        prefetch = ((1272, 1292),)
    return {
        "epilogue": ((3691, 3754),),
        "tail": ((3756, 3893),),
        "tail_setup": ((3756, 3761), (3851, 3854)),
        "tail_read": ((3747, 3754), (3762, 3791)),
        "tail_formula": ((3765, 3826),),
        "tail_pack": ((3841, 3849),),
        "padding": ((3855, 3892),),
        "prefetch": prefetch,
    }


def boundaries(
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
    if not ldgsts or not bmmas:
        raise RuntimeError(f"{case}: missing LDGSTS or BMMA")
    ranges = case_ranges(case)
    return {
        "first_ldgsts": min(ldgsts),
        "last_bmma": max(bmmas),
        "epilogue_start": first_offset_with_lines(instructions, ranges["epilogue"]),
        # NVCC can interleave endpoint-lambda lineinfo with an unrolled fixed-K
        # mainloop.  The semantic tail cannot begin before the final executed
        # BMMA even when an inlined context carries a later CUDA source line.
        "tail_start": max(
            max(bmmas) + 16,
            first_offset_with_lines(instructions, ranges["tail"]),
        ),
    }


def ldgsts_activation(assembly: str) -> bool:
    match = re.search(r"LDGSTS[^\[]*\[R\d+(?:\+0x([0-9a-fA-F]+))?\]", assembly)
    if match is None:
        raise RuntimeError(f"cannot parse LDGSTS destination: {assembly}")
    offset = int(match.group(1), 16) if match.group(1) else 0
    return offset < 0x1000


def is_global_store(op: str) -> bool:
    return op.startswith("STG")


def store_substage(case: str, record: Mapping[str, Any]) -> str:
    lines = source_lines(record)
    ranges = case_ranges(case)
    if any(657 <= line <= 668 for line in lines):
        return "store_packed_pn_or_qkv"
    if has_any_line(record, ranges["padding"]):
        return "store_padding_other"
    if CASE_SPECS[case]["tail"] == "qkv":
        if any(4725 <= line <= 4736 for line in lines):
            return "store_state_writeback"
        if any(4752 <= line <= 4781 or 4942 <= line <= 4958 for line in lines):
            return "store_packed_pn_or_qkv"
    elif CASE_SPECS[case]["tail"] == "fc1":
        if any(
            2759 <= line <= 2769
            or 3144 <= line <= 3147
            or 3200 <= line <= 3209
            for line in lines
        ):
            return "store_state_writeback"
        if any(
            2778 <= line <= 2783
            or 3153 <= line <= 3160
            or 3220 <= line <= 3227
            for line in lines
        ):
            return "store_packed_pn_or_qkv"
    else:
        if any(3768 <= line <= 3769 for line in lines):
            return "store_residual_output"
        if any(3792 <= line <= 3793 or 3827 <= line <= 3835 for line in lines):
            return "store_state_writeback"
        if any(3844 <= line <= 3849 for line in lines):
            return "store_packed_pn_or_qkv"
    # Global stores in a fused tail that lack a precise call-site mapping are
    # maintenance/output stores, never linear mainloop traffic.
    return "store_padding_other"


def semantic_store_substage(
    case: str, record: Mapping[str, Any]
) -> str | None:
    """Include store address/control with the write it serves."""

    lines = source_lines(record)
    ranges = case_ranges(case)
    if has_any_line(record, ranges["padding"]):
        return "store_padding_other"
    if any(657 <= line <= 668 for line in lines):
        return "store_packed_pn_or_qkv"
    tail = CASE_SPECS[case]["tail"]
    if tail == "qkv":
        if any(4725 <= line <= 4736 for line in lines):
            return "store_state_writeback"
        if any(
            4746 <= line <= 4755
            or 4763 <= line <= 4781
            or 4936 <= line <= 4947
            for line in lines
        ):
            return "store_packed_pn_or_qkv"
    elif tail == "fc1":
        if any(
            2759 <= line <= 2769
            or 3144 <= line <= 3147
            or 3200 <= line <= 3209
            for line in lines
        ):
            return "store_state_writeback"
        if any(
            2778 <= line <= 2783
            or 3153 <= line <= 3160
            or 3220 <= line <= 3227
            for line in lines
        ):
            return "store_packed_pn_or_qkv"
    else:
        if any(3768 <= line <= 3769 for line in lines):
            return "store_residual_output"
        if any(3792 <= line <= 3793 or 3827 <= line <= 3835 for line in lines):
            return "store_state_writeback"
        if any(3844 <= line <= 3849 for line in lines):
            return "store_packed_pn_or_qkv"
    if 5186 in lines and float(record["metrics"].get("stall_drain (Not Issued)", 0.0)):
        return "store_padding_other"
    return None


def classify(
    case: str,
    offset: int,
    record: Mapping[str, Any],
    limits: Mapping[str, int],
) -> str:
    op = common.opcode(str(record["assembly"]))
    ranges = case_ranges(case)
    files = source_files(record)

    semantic_store = semantic_store_substage(case, record)
    if semantic_store is not None:
        return semantic_store

    if is_global_store(op) and (
        offset >= limits["tail_start"]
        or has_any_line(record, ranges["tail"])
        or any(533 <= line <= 535 or 657 <= line <= 668 for line in source_lines(record))
    ):
        return store_substage(case, record)

    if has_any_line(record, ranges["prefetch"]):
        return "tail_state_residual_parameter_read_decode"

    if op.startswith("LDGSTS"):
        return (
            "loading_g2s_activation_issue"
            if ldgsts_activation(str(record["assembly"]))
            else "loading_g2s_weight_issue"
        )
    # Mainloop opcodes and source ranges take precedence over address order.
    # Fixed-K endpoint code is aggressively interleaved by NVCC, so a simple
    # "before tail PC" rule would mislabel live BMMA as tail control.
    if op.startswith("LDS.128") and has_any_line(
        record, ((1467, 1478), (1564, 1583), (2167, 2185))
    ):
        return "loading_s2r_activation_fragment"
    if op.startswith("LDS.64") and has_any_line(
        record, ((1500, 1510), (1586, 1594), (2202, 2212))
    ):
        return "loading_s2r_weight_fragment"
    if op.startswith(("LDGDEPBAR", "DEPBAR")) or (
        op.startswith(("BAR", "BSYNC")) and has_line(record, 2360, 2550)
    ):
        return "loading_dram_l2_service_pipeline_sync"
    if op.startswith(("BMMA", "WARPSYNC")):
        return "bmma_reg_read_tensor_core_int32_accumulate"
    if has_any_line(
        record,
        ((1530, 1541), (1614, 1625), (1700, 1712), (2150, 2162), (2231, 2242)),
    ):
        return "bmma_pn_weight_plane_result_accumulate_control"

    if offset < limits["epilogue_start"]:
        if op.startswith("LDS.128"):
            return "loading_s2r_activation_fragment"
        if op.startswith("LDS.64"):
            return "loading_s2r_weight_fragment"
        if offset < limits["first_ldgsts"]:
            return "loading_address_pipeline_setup"
        return "bmma_pn_weight_plane_result_accumulate_control"

    if offset < limits["tail_start"] or has_any_line(record, ranges["epilogue"]):
        if (
            CASE_SPECS[case]["tail"] == "qkv" or case == "fc1_init"
        ) and op.startswith(("STS", "BAR", "BSYNC")):
            return "bmma_accumulator_shared_handoff_sync"
        return "bmma_int32_to_fp16_scale_bias_owner"

    if is_global_store(op):
        return store_substage(case, record)
    if any(611 <= line <= 654 for line in source_lines(record)):
        return "tail_packing_calculation"
    if "pack.cuh" in files or op.startswith(("VOTE", "SHFL")):
        return "tail_packing_calculation"
    if has_any_line(record, ranges["padding"]):
        return "tail_index_parameter_control"
    if has_any_line(record, ranges["tail_pack"]):
        return "tail_packing_calculation"
    if has_any_line(record, ranges["tail_read"]):
        # The first dependent instruction carries load latency in PC sampling,
        # so address/decode stays with the semantic state read.
        if op.startswith(("HADD", "HMUL", "HFMA", "FMUL", "FADD", "FFMA")):
            return "tail_neuron_formula"
        return "tail_state_residual_parameter_read_decode"
    if has_any_line(record, ranges["tail_formula"]) or "stbif_vec4.cuh" in files:
        return "tail_neuron_formula"
    if has_any_line(record, ranges["tail_setup"]):
        return "tail_index_parameter_control"
    if offset <= limits["last_bmma"]:
        return "bmma_pn_weight_plane_result_accumulate_control"
    if offset < limits["tail_start"]:
        return "bmma_int32_to_fp16_scale_bias_owner"
    if "cuda_fp16.hpp" in files and op.startswith(
        ("HADD", "HMUL", "HFMA", "HSET", "FADD", "FMUL", "FFMA", "FSET")
    ):
        return "tail_neuron_formula"
    if any(543 <= line <= 551 for line in source_lines(record)):
        return "tail_state_residual_parameter_read_decode"
    if any(554 <= line <= 559 for line in source_lines(record)):
        return "tail_neuron_formula"
    return "tail_index_parameter_control"


def empty_metrics() -> dict[str, float]:
    return {field: 0.0 for field in COUNTER_FIELDS + (SAMPLE_FIELD,)}


def classify_run(parsed: Mapping[str, Any], case: str) -> dict[str, Any]:
    instructions = parsed["instructions"]
    limits = boundaries(instructions, case)
    rows = {
        substage: {"unique_sass_addresses": 0, **empty_metrics()}
        for substage in SUBSTAGE_ORDER
    }
    for offset, record in instructions.items():
        substage = classify(case, offset, record, limits)
        if substage not in rows:
            raise AssertionError(substage)
        rows[substage]["unique_sass_addresses"] += 1
        for field in COUNTER_FIELDS + (SAMPLE_FIELD,):
            rows[substage][field] += float(record["metrics"].get(field, 0.0))
    if sum(row["unique_sass_addresses"] for row in rows.values()) != len(instructions):
        raise RuntimeError(f"{case}: SASS classification does not close")
    return {
        "boundaries": {key: f"0x{value:x}" for key, value in limits.items()},
        "rows": rows,
    }


def combine_runs(
    parsed_runs: list[Mapping[str, Any]], case: str, latency_us: float
) -> dict[str, Any]:
    hashes = {str(run["normalized_sass_sha256"]) for run in parsed_runs}
    if len(hashes) != 1:
        raise RuntimeError(f"{case}: SourceCounters runs contain different SASS")
    classified = [classify_run(run, case) for run in parsed_runs]
    run_totals = [
        sum(row[SAMPLE_FIELD] for row in run["rows"].values())
        for run in classified
    ]
    if any(total <= 0 for total in run_totals):
        raise RuntimeError(f"{case}: empty PC sample run {run_totals}")
    pooled_samples = sum(run_totals)

    substages: dict[str, Any] = {}
    for substage in SUBSTAGE_ORDER:
        run_samples = [run["rows"][substage][SAMPLE_FIELD] for run in classified]
        fraction = sum(run_samples) / pooled_samples
        row = {
            "top_stage": SUBSTAGE_TO_TOP[substage],
            "unique_sass_addresses": classified[0]["rows"][substage][
                "unique_sass_addresses"
            ],
            "pooled_pc_samples": sum(run_samples),
            "pc_fraction": fraction,
            "pc_fraction_min": min(
                sample / total for sample, total in zip(run_samples, run_totals)
            ),
            "pc_fraction_max": max(
                sample / total for sample, total in zip(run_samples, run_totals)
            ),
            "latency_equivalent_us_proxy": latency_us * fraction,
        }
        for field in COUNTER_FIELDS:
            row[field] = statistics.median(
                run["rows"][substage][field] for run in classified
            )
        substages[substage] = row

    top_stages: dict[str, Any] = {}
    for top_stage in TOP_STAGE_ORDER:
        names = [
            name for name in SUBSTAGE_ORDER if SUBSTAGE_TO_TOP[name] == top_stage
        ]
        fraction = sum(substages[name]["pc_fraction"] for name in names)
        run_fractions = []
        for run, total in zip(classified, run_totals):
            samples = sum(run["rows"][name][SAMPLE_FIELD] for name in names)
            run_fractions.append(samples / total)
        top_stages[top_stage] = {
            "pc_fraction": fraction,
            "pc_fraction_min": min(run_fractions),
            "pc_fraction_max": max(run_fractions),
            "latency_equivalent_us_proxy": latency_us * fraction,
            "substages": names,
        }

    closure = sum(row["pc_fraction"] for row in top_stages.values())
    if not math.isclose(closure, 1.0, abs_tol=1e-12):
        raise RuntimeError(f"{case}: top-stage closure is {closure}")
    return {
        "normalized_sass_sha256": next(iter(hashes)),
        "stage_boundaries": classified[0]["boundaries"],
        "run_pc_samples": run_totals,
        "pooled_pc_samples": pooled_samples,
        "top_stage_fraction_closure": closure,
        "top_stages": top_stages,
        "substages": substages,
    }


def read_order_balanced_latencies(forward: Path, reverse: Path) -> dict[str, Any]:
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in (forward, reverse)]
    values: dict[str, list[float]] = defaultdict(list)
    for payload in payloads:
        stage = payload["stages"]["C_projection_owner"]
        for case, row in stage["cases"].items():
            values[case].append(float(row["timing_us"]["S10"]["median_us"]))
    missing = sorted(set(CASE_SPECS) - set(values))
    if missing:
        raise RuntimeError(f"latency artifacts miss cases: {missing}")
    return {
        case: {
            "forward_us": rows[0],
            "reverse_us": rows[1],
            "order_balanced_us": statistics.mean(rows),
        }
        for case, rows in values.items()
    }


def main() -> None:
    args = parse_args()
    latency = read_order_balanced_latencies(args.forward_latency, args.reverse_latency)
    profiles: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for case, spec in CASE_SPECS.items():
        stem = args.profile_dir / f"snn_s11_four_stage_{case}"
        reports = [
            Path(f"{stem}_gpu{args.gpu}.ncu-rep"),
            Path(f"{stem}_r2_gpu{args.gpu}.ncu-rep"),
            Path(f"{stem}_r3_gpu{args.gpu}.ncu-rep"),
        ]
        parsed = [common.parse_source_page(args.ncu, report) for report in reports]
        metric_report = Path(f"{stem}_metrics_gpu{args.gpu}.ncu-rep")
        cold_metric_report = Path(
            f"{stem}_cold_metrics_gpu{args.gpu}.ncu-rep"
        )
        hardware_metrics = {
            "warm_cache": common.parse_raw_page(args.ncu, metric_report)
        }
        metric_reports = [metric_report]
        if spec["phase"] == "steady":
            hardware_metrics["forced_cold_cache"] = common.parse_raw_page(
                args.ncu, cold_metric_report
            )
            metric_reports.append(cold_metric_report)
        profiles[case] = {
            **spec,
            "isolated_cuda_graph_latency_us": latency[case]["order_balanced_us"],
            "latency_measurements": latency[case],
            "reports": [str(report.resolve()) for report in reports],
            "hardware_metrics": hardware_metrics,
            **combine_runs(parsed, case, latency[case]["order_balanced_us"]),
        }
        for report in reports + metric_reports:
            hashes[str(report.resolve())] = sha256_file(report)

    output = {
        "schema_version": 1,
        "experiment": "snn_s11_four_stage_fused_linear_breakdown",
        "variant": "S11 production",
        "gpu": args.gpu,
        "method": {
            "latency": "forward/reverse capture-order mean of isolated CUDA Graph medians",
            "fraction": "three-run pooled NCU SourceCounters all-PC-sample residency",
            "equivalent_time": "PC fraction multiplied by isolated production latency",
            "global_memory_note": (
                "global memory is an address space, not a buffer after DRAM; "
                "cp.async global read and shared write are one transaction. "
                "Issue and exposed DRAM/L2 pipeline wait are partitioned once."
            ),
        },
        "top_stage_order": TOP_STAGE_ORDER,
        "substage_order": SUBSTAGE_ORDER,
        "profiles": profiles,
        "provenance": {
            "kernel": str((REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu").resolve()),
            "summarizer": str(Path(__file__).resolve()),
            "forward_latency": str(args.forward_latency.resolve()),
            "reverse_latency": str(args.reverse_latency.resolve()),
            "report_sha256": hashes,
        },
        "limitations": [
            "PC residency is an attribution proxy, not independently timed serial phases.",
            "A fused kernel overlaps state prefetch, memory service, and BMMA; equivalent microseconds must not be added across alternative profiling protocols.",
            "A zero PC-sample row means below sampling resolution, not zero hardware latency.",
            "BMMA register operand read, Tensor Core execution, and INT32 accumulator update are one hardware instruction and cannot be timed separately by NCU.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")
    for case, profile in profiles.items():
        stages = profile["top_stages"]
        summary = " ".join(
            f"{name}={100 * stages[name]['pc_fraction']:.2f}%/"
            f"{stages[name]['latency_equivalent_us_proxy']:.3f}us"
            for name in TOP_STAGE_ORDER
        )
        print(
            f"{case:28s} latency={profile['isolated_cuda_graph_latency_us']:.6f}us "
            f"{summary} closure={profile['top_stage_fraction_closure']:.6f}"
        )


if __name__ == "__main__":
    main()
