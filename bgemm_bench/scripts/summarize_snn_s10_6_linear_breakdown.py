#!/usr/bin/env python3
"""Summarize S10.6 fused-linear SourceCounters reports.

The stage percentages are pooled PC-sampling residency fractions.  They close
to 100%, but they are not independently timed, additive wall-clock phases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import summarize_snn_s7_5_linear_bottlenecks as common  # noqa: E402


REPO_DIR = SCRIPT_DIR.parent
DEFAULT_PROFILE_DIR = REPO_DIR / "results/profiles"
DEFAULT_OUTPUT = DEFAULT_PROFILE_DIR / "snn_s10_6_linear_breakdown_gpu0.json"
DEFAULT_FORWARD = (
    DEFAULT_PROFILE_DIR
    / "snn_s10_6_fused_kernel_ablation_production_forward_gpu0.json"
)
DEFAULT_REVERSE = (
    DEFAULT_PROFILE_DIR
    / "snn_s10_6_fused_kernel_ablation_production_reverse_gpu0.json"
)

CASE_SPECS: dict[str, dict[str, Any]] = {
    "qkv_init": {"operator": "QKV + ST-BIF", "phase": "init", "tail": "qkv"},
    "qkv_steady": {
        "operator": "QKV + ST-BIF",
        "phase": "steady",
        "tail": "qkv",
    },
    "projection_endpoint_init": {
        "operator": "Projection + endpoint",
        "phase": "init",
        "tail": "endpoint",
    },
    "projection_endpoint_steady": {
        "operator": "Projection + endpoint",
        "phase": "steady",
        "tail": "endpoint",
    },
    "fc1_init": {"operator": "FC1 + ST-BIF", "phase": "init", "tail": "fc1"},
    "fc1_steady": {
        "operator": "FC1 + ST-BIF",
        "phase": "steady",
        "tail": "fc1",
    },
    "fc2_endpoint_init": {
        "operator": "FC2 + endpoint",
        "phase": "init",
        "tail": "endpoint",
    },
    "fc2_endpoint_steady": {
        "operator": "FC2 + endpoint",
        "phase": "steady",
        "tail": "endpoint",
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
    "fc1_state_prefetch",
    "endpoint_state_prefetch",
    "fp16_epilogue",
    "fp16_output_to_shared",
    "output_handoff_sync",
    "fused_tail",
)

TAIL_SUBSTAGE_ORDER = (
    "setup_index_parameter",
    "residual_read_add_write",
    "state_read_decode_accumulate",
    "neuron_quantize_decision",
    "state_writeback",
    "packed_output_build_write",
    "padding_zero",
    "control_exit_other",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--report-prefix", default="snn_s10_6_linear_breakdown"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ncu", default="/usr/bin/ncu")
    parser.add_argument("--forward-latency", type=Path, default=DEFAULT_FORWARD)
    parser.add_argument("--reverse-latency", type=Path, default=DEFAULT_REVERSE)
    parser.add_argument("--latency-stage", default="accepted_combination")
    parser.add_argument("--latency-key", default="S10")
    parser.add_argument("--baseline-latency-key")
    parser.add_argument(
        "--variant-label", default="S10.6 A+B+C+D production path"
    )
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


def context_file_names(record: Mapping[str, Any]) -> set[str]:
    return {
        Path(str(file_path)).name
        for file_path, _line, _source in record.get("contexts", set())
        if file_path
    }


def phase_boundaries(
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
        raise RuntimeError(f"{case}: target kernel lacks LDGSTS or BMMA")

    is_fc1 = CASE_SPECS[case]["tail"] == "fc1"
    handoff_line = 2510 if is_fc1 else 3316
    epilogue_lines = range(2446, 2511) if is_fc1 else range(3224, 3317)
    last_bmma = max(bmmas)
    output_stores = sorted(
        offset
        for offset, record in instructions.items()
        if offset > last_bmma
        and common.opcode(str(record["assembly"])).startswith("STS")
        and any(line in epilogue_lines for line in source_lines(record))
    )
    handoff_barriers = sorted(
        offset
        for offset, record in instructions.items()
        if offset > last_bmma
        and common.opcode(str(record["assembly"])).startswith(("BAR", "BSYNC"))
        and handoff_line in source_lines(record)
    )
    if not output_stores or not handoff_barriers:
        raise RuntimeError(
            f"{case}: cannot locate lineinfo-anchored FP16 shared handoff "
            f"(stores={len(output_stores)}, barriers={len(handoff_barriers)})"
        )
    return {
        "first_ldgsts": min(ldgsts),
        "last_bmma": last_bmma,
        "first_output_sts": output_stores[0],
        "output_handoff_barrier": handoff_barriers[0],
    }


def is_fc1_prefetch(record: Mapping[str, Any], case: str) -> bool:
    if CASE_SPECS[case]["tail"] != "fc1" or CASE_SPECS[case]["phase"] != "steady":
        return False
    # The lambda is inlined both before and during the K256 loop.  Attribute
    # its address/state loads and index work to the semantic neuron tail even
    # though S10.6 deliberately overlaps them with the tensor-core mainloop.
    return any(1060 <= line <= 1098 for line in source_lines(record))


def is_endpoint_prefetch(record: Mapping[str, Any], case: str) -> bool:
    return (
        CASE_SPECS[case]["tail"] == "endpoint"
        and CASE_SPECS[case]["phase"] == "steady"
        and any(1100 <= line <= 1133 for line in source_lines(record))
    )


def classify(
    case: str,
    offset: int,
    record: Mapping[str, Any],
    boundaries: Mapping[str, int],
) -> str:
    op = common.opcode(str(record["assembly"]))
    if is_fc1_prefetch(record, case):
        return "fc1_state_prefetch"
    if is_endpoint_prefetch(record, case):
        return "endpoint_state_prefetch"
    if op.startswith("LDGSTS"):
        return "global_to_shared_issue"

    first_ldgsts = boundaries["first_ldgsts"]
    last_bmma = boundaries["last_bmma"]
    output_sts = boundaries["first_output_sts"]
    handoff = boundaries["output_handoff_barrier"]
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
    if offset < handoff:
        if offset >= output_sts and op.startswith("STS"):
            return "fp16_output_to_shared"
        return "fp16_epilogue"
    if offset == handoff:
        return "output_handoff_sync"
    return "fused_tail"


def classify_tail_substage(
    case: str, record: Mapping[str, Any]
) -> str:
    """Classify one post-handoff SASS instruction by tail semantics.

    PC samples are charged to the first dependent consumer instruction.  Load
    and decode/accumulate are therefore intentionally kept together instead
    of pretending that source attribution independently times memory access.
    """

    lines = source_lines(record)
    files = context_file_names(record)
    op = common.opcode(str(record["assembly"]))
    tail = str(CASE_SPECS[case]["tail"])

    if "pack.cuh" in files or op.startswith(("VOTE", "SHFL")):
        return "packed_output_build_write"

    if tail == "fc1":
        if any(2890 <= line <= 2919 for line in lines):
            return "padding_zero"
        if any(2860 <= line <= 2887 for line in lines):
            return "packed_output_build_write"
        if any(
            2840 <= line <= 2857
            for line in lines
        ):
            return "state_writeback"
        if any(2827 <= line <= 2859 for line in lines):
            return "neuron_quantize_decision"
        if any(2659 <= line <= 2826 for line in lines):
            return "state_read_decode_accumulate"
        if any(2446 <= line <= 2512 for line in lines):
            return "setup_index_parameter"
        return "control_exit_other"

    if tail == "endpoint":
        if any(3712 <= line <= 3808 for line in lines):
            return "padding_zero"
        if any(3643 <= line <= 3710 for line in lines):
            return "packed_output_build_write"
        if any(3412 <= line <= 3441 for line in lines):
            return "residual_read_add_write"
        if any(
            3515 <= line <= 3523
            or 3577 <= line <= 3586
            or 3620 <= line <= 3633
            for line in lines
        ):
            return "state_writeback"
        if any(3443 <= line <= 3514 for line in lines):
            return "state_read_decode_accumulate"
        if "stbif_vec4.cuh" in files or any(
            3525 <= line <= 3641 for line in lines
        ):
            return "neuron_quantize_decision"
        if any(3338 <= line <= 3411 for line in lines):
            return "setup_index_parameter"
        return "control_exit_other"

    if tail == "qkv":
        if any(4056 <= line <= 4115 for line in lines):
            return "padding_zero"
        if any(
            3956 <= line <= 4055 or 4117 <= line <= 4180
            for line in lines
        ):
            return "packed_output_build_write"
        if any(3935 <= line <= 3955 for line in lines) or any(
            533 <= line <= 535 for line in lines
        ):
            return "state_writeback"
        if "stbif_vec4.cuh" in files or any(
            3927 <= line <= 3955 or 4016 <= line <= 4055
            for line in lines
        ):
            return "neuron_quantize_decision"
        if any(3888 <= line <= 3926 for line in lines) or any(
            526 <= line <= 530 for line in lines
        ):
            return "state_read_decode_accumulate"
        if any(3812 <= line <= 3887 for line in lines):
            return "setup_index_parameter"
        return "control_exit_other"

    raise ValueError(f"unsupported tail kind {tail!r}")


def tail_substage_totals(parsed: dict[str, Any], case: str) -> dict[str, Any]:
    boundaries = phase_boundaries(parsed["instructions"], case)
    handoff = boundaries["output_handoff_barrier"]
    stages = {stage: defaultdict(float) for stage in TAIL_SUBSTAGE_ORDER}
    addresses: defaultdict[str, int] = defaultdict(int)
    for offset, record in parsed["instructions"].items():
        if offset <= handoff:
            continue
        stage = classify_tail_substage(case, record)
        addresses[stage] += 1
        for field in common.SOURCE_COUNTER_FIELDS + common.SOURCE_SAMPLE_FIELDS:
            stages[stage][field] += float(record["metrics"].get(field, 0.0))
    return {
        stage: {
            "unique_sass_addresses": addresses[stage],
            **dict(stages[stage]),
        }
        for stage in TAIL_SUBSTAGE_ORDER
    }


def stage_totals(parsed: dict[str, Any], case: str) -> dict[str, Any]:
    boundaries = phase_boundaries(parsed["instructions"], case)
    stages = {
        stage: defaultdict(float) for stage in STAGE_ORDER
    }
    addresses: defaultdict[str, int] = defaultdict(int)
    for offset, record in parsed["instructions"].items():
        stage = classify(case, offset, record, boundaries)
        addresses[stage] += 1
        for field in common.SOURCE_COUNTER_FIELDS + common.SOURCE_SAMPLE_FIELDS:
            stages[stage][field] += float(record["metrics"].get(field, 0.0))
    return {
        "boundaries": {key: f"0x{value:x}" for key, value in boundaries.items()},
        "stages": {
            stage: {
                "unique_sass_addresses": addresses[stage],
                **dict(stages[stage]),
            }
            for stage in STAGE_ORDER
        },
    }


def accepted_latencies(
    forward: Path, reverse: Path, stage: str, latency_key: str,
    baseline_latency_key: str | None,
) -> dict[str, Any]:
    artifacts = []
    values: dict[str, list[float]] = defaultdict(list)
    baseline_values: dict[str, list[float]] = defaultdict(list)
    for path in (forward, reverse):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases = payload["stages"][stage]["cases"]
        for case in CASE_SPECS:
            values[case].append(
                float(cases[case]["timing_us"][latency_key]["median_us"])
            )
            if baseline_latency_key is not None:
                baseline_values[case].append(
                    float(
                        cases[case]["timing_us"][baseline_latency_key][
                            "median_us"
                        ]
                    )
                )
        artifacts.append({"path": str(path.resolve()), "sha256": sha256_file(path)})
    return {
        "method": "mean of forward-order and reverse-order CUDA Graph medians",
        "artifacts": artifacts,
        "cases": {
            case: {
                "forward_us": samples[0],
                "reverse_us": samples[1],
                "order_balanced_us": statistics.mean(samples),
                **(
                    {
                        "baseline_order_balanced_us": statistics.mean(
                            baseline_values[case]
                        ),
                        "order_balanced_speedup": statistics.mean(
                            baseline_values[case]
                        ) / statistics.mean(samples),
                    }
                    if baseline_latency_key is not None
                    else {}
                ),
            }
            for case, samples in values.items()
        },
    }


def combine_runs(
    parsed_runs: list[dict[str, Any]], case: str, isolated_latency_us: float
) -> dict[str, Any]:
    hashes = {run["normalized_sass_sha256"] for run in parsed_runs}
    if len(hashes) != 1:
        raise RuntimeError(f"{case}: SourceCounters runs contain different SASS")
    totals = [stage_totals(run, case) for run in parsed_runs]
    tail_totals = [tail_substage_totals(run, case) for run in parsed_runs]
    combined: dict[str, dict[str, Any]] = {}
    run_sample_fractions: list[dict[str, float]] = []
    for total in totals:
        sample_total = sum(
            float(total["stages"][stage].get("Warp Stall Sampling (All Samples)", 0))
            for stage in STAGE_ORDER
        )
        run_sample_fractions.append(
            {
                stage: (
                    float(total["stages"][stage].get("Warp Stall Sampling (All Samples)", 0))
                    / sample_total
                    if sample_total
                    else 0.0
                )
                for stage in STAGE_ORDER
            }
        )

    for stage in STAGE_ORDER:
        row: dict[str, Any] = {
            "unique_sass_addresses": int(
                statistics.median(
                    total["stages"][stage]["unique_sass_addresses"]
                    for total in totals
                )
            )
        }
        for field in common.SOURCE_COUNTER_FIELDS:
            row[field] = float(
                statistics.median(
                    total["stages"][stage].get(field, 0.0) for total in totals
                )
            )
        for field in common.SOURCE_SAMPLE_FIELDS:
            row[field] = sum(
                float(total["stages"][stage].get(field, 0.0)) for total in totals
            )
        row["run_all_sample_fraction_min"] = min(
            fractions[stage] for fractions in run_sample_fractions
        )
        row["run_all_sample_fraction_max"] = max(
            fractions[stage] for fractions in run_sample_fractions
        )
        combined[stage] = row

    total_samples = sum(
        row["Warp Stall Sampling (All Samples)"] for row in combined.values()
    )
    total_instructions = sum(row["Instructions Executed"] for row in combined.values())
    for row in combined.values():
        fraction = (
            row["Warp Stall Sampling (All Samples)"] / total_samples
            if total_samples
            else 0.0
        )
        row["all_sample_fraction"] = fraction
        row["isolated_latency_equivalent_us_proxy"] = fraction * isolated_latency_us
        row["executed_instruction_fraction"] = (
            row["Instructions Executed"] / total_instructions
            if total_instructions
            else 0.0
        )

    post_handoff_fraction = combined["fused_tail"]["all_sample_fraction"]
    semantic_tail_fraction = post_handoff_fraction
    if CASE_SPECS[case]["tail"] == "fc1":
        semantic_tail_fraction += combined["fc1_state_prefetch"]["all_sample_fraction"]
    if CASE_SPECS[case]["tail"] == "endpoint":
        semantic_tail_fraction += combined["endpoint_state_prefetch"]["all_sample_fraction"]
    tail_run_fractions: list[dict[str, float]] = []
    for total in tail_totals:
        sample_total = sum(
            float(total[stage].get("Warp Stall Sampling (All Samples)", 0.0))
            for stage in TAIL_SUBSTAGE_ORDER
        )
        tail_run_fractions.append(
            {
                stage: (
                    float(total[stage].get("Warp Stall Sampling (All Samples)", 0.0))
                    / sample_total
                    if sample_total
                    else 0.0
                )
                for stage in TAIL_SUBSTAGE_ORDER
            }
        )

    tail_substages: dict[str, dict[str, Any]] = {}
    pooled_tail_samples = 0.0
    for stage in TAIL_SUBSTAGE_ORDER:
        row: dict[str, Any] = {
            "unique_sass_addresses": int(
                statistics.median(
                    total[stage]["unique_sass_addresses"] for total in tail_totals
                )
            )
        }
        for field in common.SOURCE_COUNTER_FIELDS:
            row[field] = float(
                statistics.median(
                    total[stage].get(field, 0.0) for total in tail_totals
                )
            )
        for field in common.SOURCE_SAMPLE_FIELDS:
            row[field] = sum(
                float(total[stage].get(field, 0.0)) for total in tail_totals
            )
        pooled_tail_samples += row["Warp Stall Sampling (All Samples)"]
        row["run_tail_fraction_min"] = min(
            fractions[stage] for fractions in tail_run_fractions
        )
        row["run_tail_fraction_max"] = max(
            fractions[stage] for fractions in tail_run_fractions
        )
        tail_substages[stage] = row

    for row in tail_substages.values():
        tail_fraction = (
            row["Warp Stall Sampling (All Samples)"] / pooled_tail_samples
            if pooled_tail_samples
            else 0.0
        )
        full_fraction = tail_fraction * post_handoff_fraction
        row["fraction_of_post_handoff_tail"] = tail_fraction
        row["fraction_of_full_kernel"] = full_fraction
        row["isolated_latency_equivalent_us_proxy"] = (
            full_fraction * isolated_latency_us
        )

    return {
        "normalized_sass_sha256": next(iter(hashes)),
        "reports": [run["report"] for run in parsed_runs],
        "stage_boundaries": totals[0]["boundaries"],
        "pooled_all_pc_samples": total_samples,
        "stages": combined,
        "tail_summary": {
            "post_handoff_fraction": post_handoff_fraction,
            "post_handoff_equivalent_us_proxy": (
                post_handoff_fraction * isolated_latency_us
            ),
            "semantic_fraction_including_prefetch": semantic_tail_fraction,
            "semantic_equivalent_us_proxy": semantic_tail_fraction * isolated_latency_us,
            "definition": (
                "FC1 semantic tail includes state prefetch moved before/inside the "
                "mainloop; other operators equal the post-handoff fused tail"
            ),
        },
        "tail_internal_breakdown": {
            "method": (
                "post-handoff SASS instructions classified by current CUDA "
                "lineinfo; three-run PC samples pooled and normalized to 100% "
                "within the post-handoff tail"
            ),
            "pooled_all_pc_samples": pooled_tail_samples,
            "substages": tail_substages,
        },
    }


def main() -> None:
    args = parse_args()
    ncu = shutil.which(args.ncu)
    if ncu is None:
        raise FileNotFoundError(args.ncu)
    latency = accepted_latencies(
        args.forward_latency, args.reverse_latency,
        args.latency_stage, args.latency_key, args.baseline_latency_key
    )
    profiles = {}
    report_hashes = {}
    for case, spec in CASE_SPECS.items():
        stem = args.profile_dir / f"{args.report_prefix}_{case}"
        paths = [
            Path(f"{stem}_gpu{args.gpu}.ncu-rep"),
            Path(f"{stem}_r2_gpu{args.gpu}.ncu-rep"),
            Path(f"{stem}_r3_gpu{args.gpu}.ncu-rep"),
        ]
        parsed = [common.parse_source_page(ncu, path) for path in paths]
        case_latency = latency["cases"][case]["order_balanced_us"]
        profiles[case] = {
            **spec,
            "isolated_cuda_graph_latency_us": case_latency,
            **combine_runs(parsed, case, case_latency),
        }
        report_hashes.update({str(path.resolve()): sha256_file(path) for path in paths})

    output = {
        "schema_version": 1,
        "experiment": "snn_s10_6_fused_linear_internal_breakdown",
        "variant": args.variant_label,
        "gpu": args.gpu,
        "method": {
            "stage_fraction": (
                "three-run pooled Nsight Compute SourceCounters all-PC-sample "
                "residency; stages close to 100% but are not wall-clock timers"
            ),
            "equivalent_time_proxy": (
                "stage PC fraction multiplied by the order-balanced isolated "
                "CUDA Graph kernel latency"
            ),
            "boundary": (
                "lineinfo-anchored CTA barrier after accumulator-to-FP16 shared "
                "transpose; current source lines FC1=2451, ordinary=3249"
            ),
            "production_environment": (
                "S10.6 A+B+C+D plus inherited S10.3 INT4 AA and S10.4 compact-AA flags"
            ),
        },
        "isolated_latency": latency,
        "profiles": profiles,
        "provenance": {
            "kernel": {
                "path": str((REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu").resolve()),
                "sha256": sha256_file(REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu"),
            },
            "tail_helper": {
                "path": str((REPO_DIR / "torch_extension/stbif_vec4.cuh").resolve()),
                "sha256": sha256_file(REPO_DIR / "torch_extension/stbif_vec4.cuh"),
            },
            "reports": report_hashes,
        },
        "limitations": [
            "PC sampling measures warp residency, not independent phase wall time.",
            "Equivalent microseconds are attribution proxies, not directly timed tails.",
            "SourceCounters replay perturbs kernel duration; production latency comes from CUDA Graph microbenchmarks.",
            "FC1 state prefetch overlaps the mainloop and therefore cannot be added to a directly timed post-handoff phase.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}")
    for case, profile in profiles.items():
        tail = profile["tail_summary"]
        print(
            f"{case:28s} latency={profile['isolated_cuda_graph_latency_us']:.6f} us "
            f"post_tail={100 * tail['post_handoff_fraction']:.2f}% "
            f"semantic_tail={100 * tail['semantic_fraction_including_prefetch']:.2f}%"
        )


if __name__ == "__main__":
    main()
