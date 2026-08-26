#!/usr/bin/env python3
"""S10.3 versus S10.4 AA single-operator ABBA benchmark.

Set ``BGEMM_S10_4_CANDIDATE_MODE`` to 15--18 to isolate compact INT16 AV
state, 2-bit attention state, the T1 cutoff specialization, or the S11.2
M32 two-row-tile CTA candidate.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

import benchmark_snn_s10_3_aa as s10_3


bench = s10_3.bench
baseline_mode = int(os.environ.get("BGEMM_S10_4_BASELINE_MODE", "14"))
candidate_mode = int(os.environ.get("BGEMM_S10_4_CANDIDATE_MODE", "17"))
if baseline_mode not in {14, 15, 16, 17}:
    raise ValueError("BGEMM_S10_4_BASELINE_MODE must be in [14,17]")
if candidate_mode not in {15, 16, 17, 18}:
    raise ValueError("BGEMM_S10_4_CANDIDATE_MODE must be in [15,18]")
BASELINE = "S10.3" if baseline_mode == 14 else f"S10.4-m{baseline_mode}"
CANDIDATE = f"S10.4-m{candidate_mode}"
bench.BASELINE = BASELINE
bench.CANDIDATE = CANDIDATE
bench.MODES = {BASELINE: baseline_mode, CANDIDATE: candidate_mode}
bench.__doc__ = __doc__
bench.ENTRY_SOURCE = Path(__file__).resolve()
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / f"results/profiles/snn_s10_3_s10_4_mode{candidate_mode}_aa_abba.json"
)


def _compact_lane_attention(values: torch.Tensor) -> torch.Tensor:
    items = values.view(torch.uint8).view(values.shape[0], 13, 26, 32, 4)
    return (
        items[..., 0]
        | (items[..., 1] << 2)
        | (items[..., 2] << 4)
        | (items[..., 3] << 6)
    ).contiguous()


def _decode_attention(values: torch.Tensor, mode: int) -> torch.Tensor:
    if mode >= 16:
        items = torch.stack(
            tuple((values >> shift) & 0x3 for shift in (0, 2, 4, 6)),
            dim=-1,
        )
        lane_values = items.contiguous().view(torch.int8).reshape(
            values.shape[0], 208, 208
        )
    else:
        lane_values = values
    return s10_3._lane_major_attention_to_rowmajor(lane_values)


def clone_observed(runtime: bench.RuntimeState) -> dict[str, torch.Tensor]:
    result = dict(s10_3._clone_observed(runtime))
    mode = getattr(runtime, "s10_4_mode")
    result["attention_tracer"] = _decode_attention(
        runtime.aa.attention_tracer, mode
    )
    result["av_accumulator"] = runtime.aa.av_accumulator.to(torch.int32)
    return result


bench.clone_observed = clone_observed


def capture_case(name, timestep, step_input, source, device, operations_per_graph):
    mode = bench.MODES[name]
    if mode >= 15:
        compact_source = (
            source.attention_tracer
            if (
                mode >= 16
                and source.attention_tracer.dtype == torch.uint8
                and tuple(source.attention_tracer.shape[1:]) == (13, 26, 32)
            )
            else (
                _compact_lane_attention(source.attention_tracer)
                if mode >= 16
                else source.attention_tracer
            )
        )
        source = bench.StateSnapshot(
            attention_tracer=compact_source,
            av_accumulator=source.av_accumulator.to(torch.int16),
            after_voltage=source.after_voltage,
            after_tracer=source.after_tracer,
            timestep=source.timestep,
        )
    return s10_3._capture_case(
        name, timestep, step_input, source, device, operations_per_graph
    )


bench.capture_case = capture_case


def run_step(mode: int, step_input: s10_3.PackedStepInput, runtime) -> object:
    runtime.s10_4_mode = mode
    return bench.imma_aa.imma_aa_after_attn_pack_step_(
        step_input.q_frame,
        step_input.k_frame,
        step_input.v_frame,
        runtime.aa,
        runtime.after,
        runtime.workspace,
        batch=1,
        heads=12,
        score_scale_num=bench.SCORE_SCALE_NUM,
        score_scale_den=bench.SCORE_SCALE_DEN,
        output_scale=bench.OUTPUT_SCALE,
        after_attn_threshold=bench.AFTER_ATTN_THRESHOLD,
        qmin=bench.QMIN,
        qmax=bench.QMAX,
        emit_auxiliary_outputs=False,
        preupdated_qkv_s4=(
            step_input.cumulative_qk_s4,
            step_input.cumulative_v_s4_t,
        ),
        optimization_mode=mode,
        attention_bias_prefix=step_input.attention_bias,
        after_attn_bias=step_input.after_attn_bias,
        attention_cutoffs=step_input.attention_cutoffs,
    )


bench.run_step = run_step


if __name__ == "__main__":
    if "--output" not in sys.argv:
        sys.argv.extend(("--output", str(DEFAULT_OUTPUT)))
    bench.main()
