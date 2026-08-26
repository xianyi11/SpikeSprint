#!/usr/bin/env python3
"""Benchmark the S5 IMMA AA optimization modes in one CUDA process."""

from __future__ import annotations

import argparse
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


MODE_NAMES = {
    0: "S4.3-kernel",
    1: "AA1-exact-cutoff",
    2: "AA1+AA3-cutoff-padding",
    3: "AA1+AA3+AA4-int8-tracer",
    4: "AA5-direct-cumulative",
    5: "AA3-padding-only",
    6: "AA4-int8-only",
    7: "AA5-reciprocal-only",
    8: "S5-final-reciprocal-int8",
    9: "AA4-packed-aos-only",
    10: "AA4-packed-aos-reciprocal",
    12: "S7.2-integer-cutoff",
    13: "S10-vec4-STBIF",
}


@dataclass
class ModeCase:
    mode: int
    aa_state: imma_aa.ImmaAAState
    after_state: stbif_pack.STBIFState
    workspace: stbif_pack.STBIFPackWorkspace
    graph: torch.cuda.CUDAGraph
    # CUDA Graph records raw addresses rather than owning the Python tensors.
    # Keep every external graph input alive for all later replays.
    keepalive: tuple[torch.Tensor, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/profiles/snn_s5_aa_modes.json",
    )
    return parser.parse_args()


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def state_bytes(case: ModeCase) -> dict[str, int]:
    aa_persistent = imma_aa.persistent_state_bytes(case.aa_state)
    aa_auxiliary = imma_aa.output_workspace_bytes(case.aa_state)
    after = (
        tensor_bytes(case.after_state.voltage)
        + tensor_bytes(case.after_state.tracer)
        + tensor_bytes(case.after_state.packed_state)
    )
    packed = sum(
        tensor_bytes(tensor)
        for tensor in (
            case.workspace.positive,
            case.workspace.negative,
            case.workspace.coarse_flags,
            case.workspace.fine_flags,
            case.workspace.positive_fine_flags,
            case.workspace.negative_fine_flags,
            case.workspace.tile_list,
            case.workspace.tile_count,
        )
    )
    return {
        "aa_persistent": aa_persistent,
        "aa_auxiliary": aa_auxiliary,
        "after_attention": after,
        "packed_workspace": packed,
        "total": aa_persistent + aa_auxiliary + after + packed,
    }


def build_inputs(device: torch.device) -> list[tuple[torch.Tensor, ...]]:
    shape = (12, 197, 64)
    generator = torch.Generator(device=device).manual_seed(2026080605)
    cumulative = torch.zeros(
        (3, 12, imma_aa.padded_tokens(197), 64),
        dtype=torch.int8,
        device=device,
    )
    inputs = []
    for _ in range(8):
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
        cumulative[:, :, :197].add_(torch.stack(frames))
        inputs.append((*frames, cumulative.clone()))
    return inputs


def make_case(
    mode: int,
    inputs: list[tuple[torch.Tensor, ...]],
    device: torch.device,
) -> ModeCase:
    output_shape = (1, 12, 197, 64)
    allocate_auxiliary = mode == 0
    aa_state = imma_aa.empty_imma_aa_state(
        12,
        197,
        64,
        device=device,
        float_dtype=torch.float16,
        allocate_auxiliary_outputs=allocate_auxiliary,
    )
    input_like = torch.empty(output_shape, dtype=torch.float16, device=device)
    after_state = stbif_pack.STBIFState.create(
        input_like,
        tracer_dtype=(
            torch.int8 if mode in {3, 4, 6, 8, 9, 10, 12, 13} else None
        ),
        packed_state=mode in {9, 10},
    )
    workspace = stbif_pack.STBIFPackWorkspace.create(
        input_like, output_layout="heads_to_channels"
    )
    attention_bias = torch.linspace(
        -1.25, 0.85, 197, dtype=torch.float16, device=device
    )
    after_attn_bias = torch.linspace(
        -0.05, 0.05, 768, dtype=torch.float16, device=device
    )
    attention_cutoffs = (
        imma_aa.build_s7_attention_cutoffs(
            attention_bias,
            score_scale_num=4_624_827,
            score_scale_den=159_793_903,
        )
        if mode in {12, 13}
        else None
    )
    graph = torch.cuda.CUDAGraph()
    first_timestep = True
    with torch.cuda.graph(graph):
        for q_frame, k_frame, v_frame, cumulative in inputs:
            if first_timestep:
                first_timestep = False
            imma_aa.imma_aa_after_attn_pack_step_(
                q_frame,
                k_frame,
                v_frame,
                aa_state,
                after_state,
                workspace,
                batch=1,
                heads=12,
                score_scale_num=4_624_827,
                score_scale_den=159_793_903,
                output_scale=float(0.004032985772937536 * 0.2823042571544647),
                after_attn_threshold=0.058344922959804535,
                qmin=-2,
                qmax=2,
                emit_auxiliary_outputs=False,
                preupdated_qkv=cumulative,
                optimization_mode=mode,
                attention_bias_prefix=(
                    attention_bias if mode in {12, 13} else None
                ),
                after_attn_bias=(
                    after_attn_bias if mode in {12, 13} else None
                ),
                attention_cutoffs=attention_cutoffs,
            )
    keepalive = tuple(tensor for row in inputs for tensor in row)
    keepalive += (attention_bias, after_attn_bias)
    if attention_cutoffs is not None:
        keepalive += (attention_cutoffs,)
    return ModeCase(mode, aa_state, after_state, workspace, graph, keepalive)


def clone_outputs(case: ModeCase) -> dict[str, torch.Tensor]:
    packed_state = case.after_state.packed_state
    if packed_state is not None and packed_state.numel() > 1:
        voltage = (packed_state & 0xFFFF).to(torch.int16).view(torch.float16)
        tracer = (packed_state >> 16).to(torch.int8)
    else:
        voltage = case.after_state.voltage
        tracer = case.after_state.tracer
    return {
        "attention_tracer": case.aa_state.attention_tracer.clone(),
        "av_accumulator": case.aa_state.av_accumulator.clone(),
        "voltage": voltage.clone(),
        "tracer": tracer.clone(),
        "positive": case.workspace.positive.clone(),
        "negative": case.workspace.negative.clone(),
    }


def compare_outputs(
    observed: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name, actual in observed.items():
        expected = reference[name]
        comparable = actual.to(torch.float32) if actual.dtype != expected.dtype else actual
        expected_comparable = (
            expected.to(torch.float32)
            if comparable.dtype != expected.dtype
            else expected
        )
        difference = comparable != expected_comparable
        output[name] = {
            "exact": not bool(difference.any().item()),
            "mismatch_elements": int(difference.count_nonzero().item()),
            "elements": actual.numel(),
        }
    return output


def mode_reference(mode: int) -> int:
    # Modes 12/13 share the S7.2 integer-cutoff and allocated-bias contract;
    # earlier modes intentionally implement a different attention recurrence.
    return 12 if mode == 13 else 0


def summarize(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "samples": len(values),
        "mean_us": statistics.fmean(values),
        "median_us": statistics.median(values),
        "minimum_us": ordered[0],
        "maximum_us": ordered[-1],
        "stdev_us": statistics.pstdev(values),
    }


def time_cases(
    cases: dict[int, ModeCase], warmup: int, rounds: int
) -> dict[int, dict[str, float | int]]:
    for _ in range(warmup):
        for case in cases.values():
            case.graph.replay()
    torch.cuda.synchronize()

    timings = {mode: [] for mode in cases}
    for round_index in range(rounds):
        order = list(cases)
        if round_index % 2:
            order.reverse()
        for mode in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            cases[mode].graph.replay()
            end.record()
            end.synchronize()
            timings[mode].append(start.elapsed_time(end) * 1000.0)
    return {mode: summarize(values) for mode, values in timings.items()}


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.rounds <= 0:
        raise ValueError("warmup must be nonnegative and rounds must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(device)
    inputs = build_inputs(device)
    cases = {mode: make_case(mode, inputs, device) for mode in MODE_NAMES}
    torch.cuda.synchronize()

    outputs = {}
    for mode, case in cases.items():
        case.graph.replay()
        torch.cuda.synchronize()
        outputs[mode] = clone_outputs(case)
    comparisons = {
        mode: compare_outputs(outputs[mode], outputs[mode_reference(mode)])
        for mode in MODE_NAMES
        if mode != 0
    }
    timings = time_cases(cases, args.warmup, args.rounds)
    baseline = float(timings[0]["median_us"])
    payload = {
        "schema_version": 1,
        "experiment": "snn_s5_imma_aa_modes",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "sequence": {
            "timesteps_per_replay": 8,
            "blocks_per_replay": 1,
            "batch_heads": 12,
            "tokens": 197,
            "head_dim": 64,
        },
        "modes": {
            MODE_NAMES[mode]: {
                "mode": mode,
                "timing": timings[mode],
                "median_saved_us_per_t8_sequence": (
                    baseline - float(timings[mode]["median_us"])
                ),
                "state_bytes": state_bytes(case),
                "comparison_to_mode0": comparisons.get(mode),
                "comparison_reference_mode": mode_reference(mode),
            }
            for mode, case in cases.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {args.output}")
    for mode, name in MODE_NAMES.items():
        timing = timings[mode]
        print(
            f"{name}: median={timing['median_us']:.3f} us "
            f"saved={baseline - float(timing['median_us']):+.3f} us "
            f"bytes={state_bytes(cases[mode])['total']}"
        )
        if mode:
            print(comparisons[mode])


if __name__ == "__main__":
    main()
