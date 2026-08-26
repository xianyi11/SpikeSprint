#!/usr/bin/env python3
"""Bit-exact T1-T8 single-operator ABBA benchmark for S10 versus S10.3 AA.

Mode 13 is the production S10 INT8 Tensor Core path. Mode 14 consumes the
producer-ready signed-INT4 Q row-major and K/V fragment-major state. Packing is built
before graph capture and is therefore excluded from the timed interval, which
matches the end-to-end contract where fused QKV+ST-BIF emits it directly.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch

import benchmark_snn_s10_aa as bench


BASELINE = "S10"
CANDIDATE = "S10.3"
bench.BASELINE = BASELINE
bench.CANDIDATE = CANDIDATE
bench.MODES = {BASELINE: 13, CANDIDATE: 14}
bench.__doc__ = __doc__
bench.ENTRY_SOURCE = Path(__file__).resolve()
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "results/profiles/snn_s10_s10_3_aa_int4_single_op_abba_gpu0.json"
)


@dataclass(frozen=True)
class PackedStepInput:
    q_frame: torch.Tensor
    k_frame: torch.Tensor
    v_frame: torch.Tensor
    cumulative_qkv: torch.Tensor
    cumulative_qk_s4: torch.Tensor
    cumulative_v_s4_t: torch.Tensor
    attention_bias: torch.Tensor
    after_attn_bias: torch.Tensor
    attention_cutoffs: torch.Tensor


def pack_signed_int4_pairs(values: torch.Tensor) -> torch.Tensor:
    """Pack adjacent signed values as low/high two's-complement nibbles."""

    if values.dtype != torch.int8 or values.shape[-1] % 2:
        raise ValueError("signed INT4 source must be int8 with an even last axis")
    low = values[..., 0::2].to(torch.int16).bitwise_and_(0xF)
    high = values[..., 1::2].to(torch.int16).bitwise_and_(0xF)
    return low.bitwise_or_(high.bitwise_left_shift(4)).to(torch.uint8).contiguous()


def pack_cumulative_qkv_s4(
    cumulative_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build mode14 Q row-major and K/V m16n8k64 fragment-major layouts."""

    if (
        cumulative_qkv.dtype != torch.int8
        or cumulative_qkv.ndim != 4
        or cumulative_qkv.shape[0] != 3
        or cumulative_qkv.shape[-1] != 64
        or cumulative_qkv.shape[-2] != 208
    ):
        raise ValueError("expected int8 cumulative QKV with shape [3,BH,208,64]")
    q_rowmajor = pack_signed_int4_pairs(cumulative_qkv[0])
    k_rowmajor = pack_signed_int4_pairs(cumulative_qkv[1])
    k_fragment_major = (
        k_rowmajor.view(batch_heads := cumulative_qkv.shape[1], 26, 8, 2, 4, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch_heads, 208, 32)
        .contiguous()
    )
    qk_s4 = torch.stack((q_rowmajor, k_fragment_major))
    v_transposed = torch.zeros(
        (batch_heads, 64, 256),
        dtype=torch.int8,
        device=cumulative_qkv.device,
    )
    v_transposed[:, :, :208].copy_(cumulative_qkv[2].transpose(1, 2))
    v_rowmajor = pack_signed_int4_pairs(v_transposed)
    # Consumer-native m16n8k64 B fragments.  Each [half,lane] plane is a
    # contiguous 128-byte transaction instead of eight strided channel loads.
    v_fragment_major = (
        v_rowmajor.view(batch_heads, 8, 8, 4, 2, 16)
        .permute(0, 1, 3, 4, 2, 5)
        .reshape(batch_heads, 64, 128)
        .contiguous()
    )
    return qk_s4, v_fragment_major


_build_inputs = bench.build_inputs


def _lane_major_attention_to_rowmajor(values: torch.Tensor) -> torch.Tensor:
    """Decode mode14's persistent [row-tile,n8,lane,item] tracer layout."""

    batch_heads = values.shape[0]
    lane_items = values.view(torch.uint8).view(batch_heads, 13, 26, 32, 4)
    rowmajor = torch.empty_like(values)
    for row_tile in range(13):
        for n8 in range(26):
            tile = lane_items[:, row_tile, n8].view(
                batch_heads, 8, 4, 2, 2
            )
            tile = tile.permute(0, 3, 1, 2, 4).reshape(
                batch_heads, 16, 8
            )
            rowmajor[
                :, row_tile * 16 : (row_tile + 1) * 16,
                n8 * 8 : (n8 + 1) * 8,
            ] = tile
    return rowmajor


def _rowmajor_attention_to_lane_major(values: torch.Tensor) -> torch.Tensor:
    """Encode row-major tracers into mode14's persistent lane layout."""

    batch_heads = values.shape[0]
    lane_items = torch.empty(
        (batch_heads, 13, 26, 32, 4),
        dtype=torch.uint8,
        device=values.device,
    )
    for row_tile in range(13):
        for n8 in range(26):
            tile = values[
                :, row_tile * 16 : (row_tile + 1) * 16,
                n8 * 8 : (n8 + 1) * 8,
            ].view(torch.uint8)
            lane_items[:, row_tile, n8] = (
                tile.view(batch_heads, 2, 8, 4, 2)
                .permute(0, 2, 3, 1, 4)
                .reshape(batch_heads, 32, 4)
            )
    return lane_items.reshape_as(values).view(torch.int8)


_clone_observed = bench.clone_observed


def clone_observed(runtime: bench.RuntimeState) -> dict[str, torch.Tensor]:
    result = _clone_observed(runtime)
    # The public/state capacity is unchanged; only mode14's private physical
    # interpretation differs. Decode it for cross-mode validation/reporting.
    if getattr(runtime, "s10_3_lane_major_attention", False):
        result = dict(result)
        result["attention_tracer"] = _lane_major_attention_to_rowmajor(
            runtime.aa.attention_tracer
        )
    return result


bench.clone_observed = clone_observed


_capture_case = bench.capture_case


def capture_case(name, timestep, step_input, source, device, operations_per_graph):
    if name == CANDIDATE:
        source = bench.StateSnapshot(
            attention_tracer=_rowmajor_attention_to_lane_major(
                source.attention_tracer
            ),
            av_accumulator=source.av_accumulator,
            after_voltage=source.after_voltage,
            after_tracer=source.after_tracer,
            timestep=source.timestep,
        )
    return _capture_case(
        name, timestep, step_input, source, device, operations_per_graph
    )


bench.capture_case = capture_case


def build_inputs(
    device: torch.device, seed: int, timesteps: int
) -> list[PackedStepInput]:
    rows = []
    for source in _build_inputs(device, seed, timesteps):
        qk_s4, v_s4_t = pack_cumulative_qkv_s4(source.cumulative_qkv)
        rows.append(
            PackedStepInput(
                q_frame=source.q_frame,
                k_frame=source.k_frame,
                v_frame=source.v_frame,
                cumulative_qkv=source.cumulative_qkv,
                cumulative_qk_s4=qk_s4,
                cumulative_v_s4_t=v_s4_t,
                attention_bias=source.attention_bias,
                after_attn_bias=source.after_attn_bias,
                attention_cutoffs=source.attention_cutoffs,
            )
        )
    return rows


def run_step(
    mode: int, step_input: PackedStepInput, runtime: bench.RuntimeState
) -> object:
    runtime.s10_3_lane_major_attention = mode == 14
    kwargs = {}
    if mode == 14:
        kwargs["preupdated_qkv_s4"] = (
            step_input.cumulative_qk_s4,
            step_input.cumulative_v_s4_t,
        )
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
        preupdated_qkv=(step_input.cumulative_qkv if mode == 13 else None),
        optimization_mode=mode,
        attention_bias_prefix=step_input.attention_bias,
        after_attn_bias=step_input.after_attn_bias,
        attention_cutoffs=step_input.attention_cutoffs,
        **kwargs,
    )


bench.build_inputs = build_inputs
bench.run_step = run_step


if __name__ == "__main__":
    if "--output" not in sys.argv:
        sys.argv.extend(("--output", str(DEFAULT_OUTPUT)))
    bench.main()
