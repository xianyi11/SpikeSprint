#!/usr/bin/env python3
"""Bit-exact T1-T8 and single-operator ABBA benchmark for S10 AA.

Mode 12 is the S7.2 integer-cutoff baseline.  Mode 13 changes only the two
fused ST-BIF updates to packed INT8 vec4 operations.  Each timing graph holds
one fixed timestep specialization.  Persistent state is restored from the
same pre-step snapshot before every replay and the restore is outside the CUDA
event interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


REPO_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_DIR.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from bgemm_bench.torch_extension import imma_aa, stbif_pack  # noqa: E402


BASELINE = "S7.2"
CANDIDATE = "S10"
MODES = {BASELINE: 12, CANDIDATE: 13}
SCORE_SCALE_NUM = 4_624_827
SCORE_SCALE_DEN = 159_793_903
OUTPUT_SCALE = float(0.004032985772937536 * 0.2823042571544647)
AFTER_ATTN_THRESHOLD = 0.058344922959804535
QMIN = -2
QMAX = 2
MAX_TIMESTEPS = 8
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s7_2_s10_aa_vec4_single_op_abba_gpu0.json"
)
ENTRY_SOURCE = Path(__file__).resolve()
HISTORICAL_MODE13_T1_US = 5.496320128440857
HISTORICAL_MODE13_ARTIFACTS = (
    "results/profiles/"
    "snn_s7_2_s10_aa_vec4_single_op_abba_forward_gpu0_20260812.json",
    "results/profiles/"
    "snn_s7_2_s10_aa_vec4_single_op_abba_reverse_gpu0_20260812.json",
)


@dataclass(frozen=True)
class StepInput:
    q_frame: torch.Tensor
    k_frame: torch.Tensor
    v_frame: torch.Tensor
    cumulative_qkv: torch.Tensor
    attention_bias: torch.Tensor
    after_attn_bias: torch.Tensor
    attention_cutoffs: torch.Tensor


@dataclass(frozen=True)
class StateSnapshot:
    attention_tracer: torch.Tensor
    av_accumulator: torch.Tensor
    after_voltage: torch.Tensor
    after_tracer: torch.Tensor
    timestep: int


@dataclass
class RuntimeState:
    aa: imma_aa.ImmaAAState
    after: stbif_pack.STBIFState
    workspace: stbif_pack.STBIFPackWorkspace


@dataclass
class GraphCase:
    name: str
    mode: int
    timestep: int
    step_input: StepInput
    snapshot: StateSnapshot
    runtimes: list[RuntimeState]
    graph: torch.cuda.CUDAGraph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026081210)
    parser.add_argument(
        "--timesteps",
        type=int,
        default=MAX_TIMESTEPS,
        help="Benchmark T1 through this horizon; use 1 for the init-only audit.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--rounds",
        type=int,
        default=200,
        help="ABBA cycles; each implementation receives two samples per cycle.",
    )
    parser.add_argument(
        "--operations-per-graph",
        type=int,
        default=50,
        help=(
            "Independent state replicas of the same fixed operator in each "
            "graph; amortizes one-node graph scheduling overhead."
        ),
    )
    parser.add_argument(
        "--reverse-capture-order",
        action="store_true",
        help=(
            f"Capture {CANDIDATE} before {BASELINE} to audit CUDA Graph "
            "allocation order."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_runtime(device: torch.device, optimization_mode: int = 0) -> RuntimeState:
    aa = imma_aa.empty_imma_aa_state(
        12,
        197,
        64,
        device=device,
        float_dtype=torch.float16,
        allocate_auxiliary_outputs=False,
        optimization_mode=optimization_mode,
    )
    input_like = torch.empty(
        (1, 12, 197, 64), dtype=torch.float16, device=device
    )
    after = stbif_pack.STBIFState.create(
        input_like, tracer_dtype=torch.int8
    )
    workspace = stbif_pack.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    # Production consumers ignore padded token/word slots, but exactness
    # compares the complete fixed-capacity buffer. Initialize those unwritten
    # slots once so different CTA geometries are not judged by allocator data.
    workspace.positive.zero_()
    workspace.negative.zero_()
    return RuntimeState(aa=aa, after=after, workspace=workspace)


def build_inputs(
    device: torch.device, seed: int, timesteps: int
) -> list[StepInput]:
    shape = (12, 197, 64)
    generator = torch.Generator(device=device).manual_seed(seed)
    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device=device,
    )
    inputs = []
    for timestep in range(timesteps):
        frames = tuple(
            torch.randint(
                -1,
                2,
                shape,
                generator=generator,
                dtype=torch.int8,
                device=device,
            )
            for _ in range(3)
        )
        real_cumulative = cumulative[:, :, :197].to(torch.int16)
        real_cumulative.add_(torch.stack(frames).to(torch.int16))
        cumulative[:, :, :197].copy_(
            real_cumulative.clamp_(QMIN, QMAX).to(torch.int8)
        )
        attention_bias = torch.linspace(
            -1.25 + 0.25 * timestep,
            0.85 - 0.125 * timestep,
            197,
            dtype=torch.float16,
            device=device,
        )
        after_attn_bias = torch.linspace(
            -0.05 + 0.0025 * timestep,
            0.05 - 0.00125 * timestep,
            768,
            dtype=torch.float16,
            device=device,
        )
        attention_cutoffs = imma_aa.build_s7_attention_cutoffs(
            attention_bias,
            score_scale_num=SCORE_SCALE_NUM,
            score_scale_den=SCORE_SCALE_DEN,
        )
        inputs.append(
            StepInput(
                q_frame=frames[0],
                k_frame=frames[1],
                v_frame=frames[2],
                cumulative_qkv=cumulative.clone(),
                attention_bias=attention_bias,
                after_attn_bias=after_attn_bias,
                attention_cutoffs=attention_cutoffs,
            )
        )
    return inputs


def snapshot(runtime: RuntimeState) -> StateSnapshot:
    return StateSnapshot(
        attention_tracer=runtime.aa.attention_tracer.clone(),
        av_accumulator=runtime.aa.av_accumulator.clone(),
        after_voltage=runtime.after.voltage.clone(),
        after_tracer=runtime.after.tracer.clone(),
        timestep=runtime.aa.timestep,
    )


def restore(runtime: RuntimeState, source: StateSnapshot) -> None:
    runtime.aa.attention_tracer.copy_(source.attention_tracer)
    runtime.aa.av_accumulator.copy_(source.av_accumulator)
    runtime.after.voltage.copy_(source.after_voltage)
    runtime.after.tracer.copy_(source.after_tracer)
    runtime.aa.timestep = source.timestep
    runtime.after.current_step = source.timestep
    runtime.aa.preupdated_qkv_mode = True if source.timestep else None


def run_step(
    mode: int, step_input: StepInput, runtime: RuntimeState
) -> object:
    return imma_aa.imma_aa_after_attn_pack_step_(
        step_input.q_frame,
        step_input.k_frame,
        step_input.v_frame,
        runtime.aa,
        runtime.after,
        runtime.workspace,
        batch=1,
        heads=12,
        score_scale_num=SCORE_SCALE_NUM,
        score_scale_den=SCORE_SCALE_DEN,
        output_scale=OUTPUT_SCALE,
        after_attn_threshold=AFTER_ATTN_THRESHOLD,
        qmin=QMIN,
        qmax=QMAX,
        emit_auxiliary_outputs=False,
        preupdated_qkv=step_input.cumulative_qkv,
        optimization_mode=mode,
        attention_bias_prefix=step_input.attention_bias,
        after_attn_bias=step_input.after_attn_bias,
        attention_cutoffs=step_input.attention_cutoffs,
    )


def observed(runtime: RuntimeState) -> dict[str, torch.Tensor]:
    return {
        "attention_tracer": runtime.aa.attention_tracer,
        "av_accumulator": runtime.aa.av_accumulator,
        "after_voltage": runtime.after.voltage,
        "after_tracer": runtime.after.tracer,
        "positive": runtime.workspace.positive,
        "negative": runtime.workspace.negative,
    }


def clone_observed(runtime: RuntimeState) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in observed(runtime).items()}


def compare_tensors(
    baseline: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]
) -> dict[str, Any]:
    fields = {}
    for name, reference in baseline.items():
        actual = candidate[name]
        difference = actual != reference
        mismatches = int(difference.count_nonzero().item())
        maximum_absolute_error = 0.0
        if mismatches:
            maximum_absolute_error = float(
                (actual.float() - reference.float()).abs().max().item()
            )
        fields[name] = {
            "exact": mismatches == 0,
            "mismatch_elements": mismatches,
            "elements": reference.numel(),
            "maximum_absolute_error": maximum_absolute_error,
            "shape": list(reference.shape),
            "dtype": str(reference.dtype),
        }
    return {
        "fields": fields,
        "all_exact": all(row["exact"] for row in fields.values()),
    }


def eager_exactness_and_snapshots(
    inputs: list[StepInput], device: torch.device
) -> tuple[dict[str, Any], list[StateSnapshot]]:
    runtimes = {
        name: new_runtime(device, MODES[name]) for name in MODES
    }
    pointers = {
        name: tuple(tensor.data_ptr() for tensor in observed(runtime).values())
        for name, runtime in runtimes.items()
    }
    snapshots = []
    rows = []
    for timestep, step_input in enumerate(inputs, 1):
        snapshots.append(snapshot(runtimes[BASELINE]))
        outputs = {}
        for name, mode in MODES.items():
            run_step(mode, step_input, runtimes[name])
            torch.cuda.synchronize(device)
            outputs[name] = clone_observed(runtimes[name])
        comparison = compare_tensors(outputs[BASELINE], outputs[CANDIDATE])
        comparison.update(
            {
                "timestep": timestep,
                "phase": "init" if timestep == 1 else "steady",
                "host_timestep_exact": all(
                    runtime.aa.timestep == timestep
                    and runtime.after.current_step == timestep
                    for runtime in runtimes.values()
                ),
            }
        )
        rows.append(comparison)
    pointer_identity = all(
        pointers[name]
        == tuple(tensor.data_ptr() for tensor in observed(runtime).values())
        for name, runtime in runtimes.items()
    )
    return (
        {
            "rows": rows,
            "pointer_identity": pointer_identity,
            "all_exact": pointer_identity
            and all(
                row["all_exact"] and row["host_timestep_exact"]
                for row in rows
            ),
        },
        snapshots,
    )


def capture_case(
    name: str,
    timestep: int,
    step_input: StepInput,
    source: StateSnapshot,
    device: torch.device,
    operations_per_graph: int,
) -> GraphCase:
    runtimes = [
        new_runtime(device, MODES[name])
        for _ in range(operations_per_graph)
    ]
    restore(runtimes[0], source)
    run_step(MODES[name], step_input, runtimes[0])
    torch.cuda.synchronize(device)
    for runtime in runtimes:
        restore(runtime, source)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for runtime in runtimes:
            run_step(MODES[name], step_input, runtime)
    torch.cuda.synchronize(device)
    return GraphCase(
        name=name,
        mode=MODES[name],
        timestep=timestep,
        step_input=step_input,
        snapshot=source,
        runtimes=runtimes,
        graph=graph,
    )


def restore_case(case: GraphCase) -> None:
    for runtime in case.runtimes:
        restore(runtime, case.snapshot)


def graph_exactness(cases: dict[int, dict[str, GraphCase]]) -> dict[str, Any]:
    rows = []
    for timestep, step_cases in cases.items():
        outputs = {}
        for name in MODES:
            case = step_cases[name]
            restore_case(case)
            case.graph.replay()
            torch.cuda.synchronize()
            outputs[name] = clone_observed(case.runtimes[0])
            torch.cuda.synchronize()
        comparison = compare_tensors(outputs[BASELINE], outputs[CANDIDATE])
        comparison.update(
            {
                "timestep": timestep,
                "phase": "init" if timestep == 1 else "steady",
            }
        )
        rows.append(comparison)
    return {
        "rows": rows,
        "all_exact": all(row["all_exact"] for row in rows),
    }


def summarize(samples_us: list[float]) -> dict[str, Any]:
    ordered = sorted(samples_us)
    return {
        "sample_count": len(samples_us),
        "median_us": statistics.median(samples_us),
        "mean_us": statistics.fmean(samples_us),
        "minimum_us": ordered[0],
        "maximum_us": ordered[-1],
        "stdev_us": statistics.pstdev(samples_us),
        "p25_us": ordered[(len(ordered) - 1) // 4],
        "p75_us": ordered[(3 * (len(ordered) - 1)) // 4],
        "samples_us": samples_us,
    }


def measure_cases(
    cases: dict[int, dict[str, GraphCase]],
    *,
    warmup: int,
    rounds: int,
    operations_per_graph: int,
) -> dict[str, Any]:
    timesteps = tuple(sorted(cases))
    for timestep in timesteps:
        for name in MODES:
            case = cases[timestep][name]
            for _ in range(warmup):
                restore_case(case)
                case.graph.replay()
    torch.cuda.synchronize()

    timing = {}
    for timestep in timesteps:
        samples = {name: [] for name in MODES}
        events = {
            name: (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for name in MODES
        }
        for cycle in range(rounds):
            order = (
                (BASELINE, CANDIDATE, CANDIDATE, BASELINE)
                if cycle % 2 == 0
                else (CANDIDATE, BASELINE, BASELINE, CANDIDATE)
            )
            for name in order:
                case = cases[timestep][name]
                restore_case(case)
                start, end = events[name]
                start.record()
                case.graph.replay()
                end.record()
                end.synchronize()
                samples[name].append(
                    float(start.elapsed_time(end))
                    * 1000.0
                    / operations_per_graph
                )
        rows = {name: summarize(values) for name, values in samples.items()}
        baseline_us = float(rows[BASELINE]["median_us"])
        candidate_us = float(rows[CANDIDATE]["median_us"])
        rows["comparison"] = {
            "saved_us": baseline_us - candidate_us,
            "speedup": baseline_us / candidate_us,
            "latency_change_pct": 100.0
            * (candidate_us - baseline_us)
            / baseline_us,
        }
        timing[f"T{timestep}"] = rows
    return timing


def aggregate_network_pool(timing: dict[str, Any]) -> dict[str, Any]:
    per_step = {}
    cumulative_baseline = 0.0
    cumulative_candidate = 0.0
    horizons = {}
    timesteps = sorted(int(name.removeprefix("T")) for name in timing)
    for timestep in timesteps:
        row = timing[f"T{timestep}"]
        baseline_us = 12.0 * float(row[BASELINE]["median_us"])
        candidate_us = 12.0 * float(row[CANDIDATE]["median_us"])
        cumulative_baseline += baseline_us
        cumulative_candidate += candidate_us
        per_step[f"T{timestep}"] = {
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
            "saved_us": baseline_us - candidate_us,
            "speedup": baseline_us / candidate_us,
        }
        horizons[f"T1-T{timestep}"] = {
            "baseline_us": cumulative_baseline,
            "candidate_us": cumulative_candidate,
            "saved_us": cumulative_baseline - cumulative_candidate,
            "speedup": cumulative_baseline / cumulative_candidate,
        }
    return {
        "calls_per_network_timestep": 12,
        "scope": "AA fused kernel only; static extrapolation, not end-to-end",
        "per_timestep": per_step,
        "cumulative_horizons": horizons,
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if (
        args.warmup < 0
        or args.rounds <= 0
        or args.operations_per_graph <= 0
    ):
        raise ValueError(
            "warmup must be nonnegative; rounds and operations must be positive"
        )
    if not 1 <= args.timesteps <= MAX_TIMESTEPS:
        raise ValueError(
            f"timesteps must be in [1,{MAX_TIMESTEPS}], got {args.timesteps}"
        )
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"{CANDIDATE} AA benchmark requires CUDA")
    torch.cuda.set_device(device)
    extension = imma_aa.load_imma_aa_extension()
    extension_path = Path(extension.__file__).resolve()
    # Another process can rebuild the shared JIT-extension cache while this
    # benchmark is running. Record the binary that this process loaded now,
    # rather than re-reading a potentially replaced path after measurement.
    extension_sha256 = sha256_file(extension_path)
    inputs = build_inputs(device, args.seed, args.timesteps)
    eager_exactness, snapshots = eager_exactness_and_snapshots(inputs, device)
    if not eager_exactness["all_exact"]:
        raise RuntimeError(
            f"{CANDIDATE} AA failed eager T1-T{args.timesteps} bit exactness"
        )

    capture_order = list(MODES)
    if args.reverse_capture_order:
        capture_order.reverse()
    cases: dict[int, dict[str, GraphCase]] = {}
    for timestep, (step_input, source) in enumerate(
        zip(inputs, snapshots), 1
    ):
        cases[timestep] = {
            name: capture_case(
                name,
                timestep,
                step_input,
                source,
                device,
                args.operations_per_graph,
            )
            for name in capture_order
        }
    captured_exactness = graph_exactness(cases)
    if not captured_exactness["all_exact"]:
        raise RuntimeError(
            f"{CANDIDATE} AA failed single-step CUDA Graph exactness through "
            f"T{args.timesteps}"
        )

    timing = measure_cases(
        cases,
        warmup=args.warmup,
        rounds=args.rounds,
        operations_per_graph=args.operations_per_graph,
    )
    candidate_t1_us = float(timing["T1"][CANDIDATE]["median_us"])
    sources = (
        Path(__file__).resolve(),
        *((ENTRY_SOURCE,) if ENTRY_SOURCE != Path(__file__).resolve() else ()),
        REPO_DIR / "torch_extension/imma_aa.py",
        REPO_DIR / "torch_extension/imma_aa.cpp",
        REPO_DIR / "torch_extension/imma_aa_kernel.cu",
        REPO_DIR / "torch_extension/stbif_vec4.cuh",
    )
    payload = {
        "schema_version": 1,
        "experiment": (
            f"snn_{BASELINE.lower().replace('.', '_')}_vs_"
            f"{CANDIDATE.lower().replace('.', '_')}_aa_single_operator_abba"
        ),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "timesteps": args.timesteps,
        "shape": {
            "qkv": [12, 197, 64],
            "padded_qkv": [3, 12, 208, 64],
            "attention_state": [12, 208, 208],
            "after_attention": [1, 12, 197, 64],
            **(
                {
                    "packed_qk_s4": [2, 12, 208, 32],
                    "packed_v_s4_transposed": [12, 64, 128],
                }
                if MODES[CANDIDATE] == 14
                else {}
            ),
        },
        "contract": {
            "baseline_mode": MODES[BASELINE],
            "candidate_mode": MODES[CANDIDATE],
            "emit_auxiliary_outputs": False,
            "state_dtype": "torch.float16",
            "tracer_dtype": "torch.int8",
            "qmin": QMIN,
            "qmax": QMAX,
            "preupdated_qkv_clamped_to_qmin_qmax": True,
            "per_timestep_attention_bias_and_cutoffs": True,
            "packed_s4_handoff": (
                "producer_ready_before_timing"
                if MODES[CANDIDATE] == 14
                else None
            ),
        },
        "capture_order": capture_order,
        "timing_protocol": {
            "same_process": True,
            "same_gpu": True,
            "one_fixed_timestep_operator_per_cuda_graph": True,
            "independent_state_replicas_per_graph": args.operations_per_graph,
            "state_restore": (
                "identical pre-step snapshot copied before every replay"
            ),
            "state_restore_in_timed_interval": False,
            "int4_pack_in_timed_interval": False,
            "measurement_order": (
                "ABBA and BAAB alternate by cycle for every timestep"
            ),
            "warmup_replays_per_case": args.warmup,
            "abba_cycles": args.rounds,
            "samples_per_implementation_per_timestep": 2 * args.rounds,
            "reported_latency": (
                "CUDA-event graph elapsed divided by independent operators"
            ),
            "cache_note": (
                "state restore immediately precedes both implementations and "
                "therefore gives both the same recurrent-state cache condition"
            ),
        },
        "exactness": {
            "checked_horizon": f"T1-T{args.timesteps}",
            "eager_horizon": eager_exactness,
            "single_step_cuda_graph_horizon": captured_exactness,
        },
        "timing_us": timing,
        "network_pool_extrapolation": aggregate_network_pool(timing),
        "historical_cross_run_reference": {
            "implementation": "pre-init-specialization mode13",
            "median_of_forward_reverse_t1_us": HISTORICAL_MODE13_T1_US,
            "new_mode13_t1_us": candidate_t1_us,
            "new_minus_historical_us": (
                candidate_t1_us - HISTORICAL_MODE13_T1_US
            ),
            "historical_over_new_speedup": (
                HISTORICAL_MODE13_T1_US / candidate_t1_us
            ),
            "artifacts": list(HISTORICAL_MODE13_ARTIFACTS),
            "strict_ab": False,
            "warning": (
                "cross-run context only; strict conclusions use the same-run "
                "mode12 versus mode13 ABBA rows"
            ),
        } if CANDIDATE == "S10" else None,
        "legacy_benchmark_audit": {
            "invalid_artifact": str(
                (
                    REPO_DIR
                    / "results/profiles/"
                    "snn_s10_aa_vec4_modes_gpu0_20260812.json"
                ).resolve()
            ),
            "root_cause": (
                "the artifact cloned graph outputs before synchronizing the "
                "asynchronous replay, so clones raced graph state writes"
            ),
            "additional_protocol_issue": (
                "one graph mixed all T1-T8 state transitions and only checked "
                "the final output, which cannot localize a timestep mismatch"
            ),
            "resolution": (
                "synchronize before any output snapshot and use independent "
                "single-step graphs with explicit pre-step state restoration"
            ),
        },
        "provenance": {
            "sources": {
                str(path.relative_to(REPO_DIR)): sha256_file(path)
                for path in sources
            },
            "extension_binary": str(extension_path),
            "extension_sha256_at_load": extension_sha256,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for timestep in range(1, args.timesteps + 1):
        row = timing[f"T{timestep}"]
        comparison = row["comparison"]
        print(
            f"T{timestep}: {BASELINE}={row[BASELINE]['median_us']:.6f} us "
            f"{CANDIDATE}={row[CANDIDATE]['median_us']:.6f} us "
            f"saved={comparison['saved_us']:+.6f} us "
            f"speedup={comparison['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
