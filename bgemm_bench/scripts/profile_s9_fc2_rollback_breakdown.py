#!/usr/bin/env python3
"""Profile the production S9/S9.2 FC2 consumer state-update variants.

The phase split is obtained by controlled tag ablations on the same compiled
M32xN64 byte-tag kernel.  It therefore measures the production instruction
path without adding clock64 instrumentation to the hot kernel.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Callable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from torch_extension import (  # noqa: E402
    pack_a2,
    pack_w4,
    w4a1_linear_packed_dynamic,
    w4a2_linear_packed,
)


DEFAULT_OUTPUT = (
    REPO_DIR / "results/profiles/s9_fc2_rollback_phase_breakdown_20260810.json"
)
ROWS = 197
IN_FEATURES = 3072
OUT_FEATURES = 768
PADDED_M16 = 16
K256_TILES = IN_FEATURES // 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=160)
    parser.add_argument("--kernels-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument(
        "--minority-per-m16-k256",
        type=int,
        default=150,
        help="Suppressed spike count in each full M16xK256 scheduling block.",
    )
    parser.add_argument(
        "--deferred-commit",
        action="store_true",
        help=(
            "Use the S9.2 retained-only state commit path. This never commits "
            "a suppressed candidate spike and performs no rollback."
        ),
    )
    parser.add_argument(
        "--lazy-retained-commit",
        action="store_true",
        help=(
            "Do not update neuron state in FC2. The next FC1 producer commits "
            "only retained bits while loading its state (S9.2 production path)."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "minimum_us": min(samples),
        "maximum_us": max(samples),
        "stdev_us": statistics.pstdev(samples),
    }


def capture(operation: Callable[[], torch.Tensor], repeats: int) -> torch.cuda.CUDAGraph:
    for _ in range(20):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            operation()
    return graph


def measure(
    graphs: dict[str, torch.cuda.CUDAGraph],
    *,
    warmup: int,
    rounds: int,
    kernels_per_graph: int,
    replays_per_round: int,
) -> dict[str, dict[str, float]]:
    for graph in graphs.values():
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in graphs}
    names = tuple(graphs)
    for round_index in range(rounds):
        order = names if round_index % 2 == 0 else names[::-1]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays_per_round):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(
                1000.0
                * float(start.elapsed_time(end))
                / (kernels_per_graph * replays_per_round)
            )
    return {name: summarize(values) for name, values in samples.items()}


def make_codes(
    *,
    majority: int,
    minority_per_block: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Build deterministic ternary blocks below the aggressive tau=512 cutoff."""

    if majority not in (-1, 1):
        raise ValueError("majority must be -1 or +1")
    codes = torch.zeros((ROWS, IN_FEATURES), dtype=torch.int8)
    for m16 in range((ROWS + 15) // 16):
        row_start = 16 * m16
        row_end = min(row_start + 16, ROWS)
        for k256 in range(K256_TILES):
            col_start = 256 * k256
            capacity = (row_end - row_start) * 256
            minority = min(minority_per_block, capacity // 3)
            majority_count = min(2 * minority, capacity - minority)
            order = torch.randperm(capacity, generator=generator)
            block = torch.zeros(capacity, dtype=torch.int8)
            block[order[:majority_count]] = majority
            block[order[majority_count : majority_count + minority]] = -majority
            codes[row_start:row_end, col_start : col_start + 256] = block.view(
                row_end - row_start, 256
            )
    return codes


def byte_tags(raw_tag: int, device: torch.device) -> torch.Tensor:
    tags = torch.zeros((PADDED_M16, K256_TILES), dtype=torch.uint8)
    tags[: (ROWS + 15) // 16].fill_(raw_tag)
    return tags.to(device)


def logical_accounting(minority_per_block: int) -> dict[str, object]:
    m32_ctas = (ROWS + 31) // 32
    n64_ctas = OUT_FEATURES // 64
    ctas = m32_ctas * n64_ctas
    valid_m16_blocks = (ROWS + 15) // 16
    scheduling_blocks = valid_m16_blocks * K256_TILES
    weight_bytes_per_k256_cta = 4 * 64 * 256 // 8
    activation_bytes_per_plane_k256_cta = 32 * 256 // 8
    bmma_per_plane_k256_cta = (32 // 16) * (64 // 8) * 4
    rollback_spikes = scheduling_blocks * minority_per_block
    return {
        "grid": {
            "m32_ctas": m32_ctas,
            "n64_ctas": n64_ctas,
            "total_ctas": ctas,
            "k256_iterations_per_cta": K256_TILES,
        },
        "per_k256_per_cta": {
            "w4_weight_bytes_all_four_planes": weight_bytes_per_k256_cta,
            "activation_bytes_per_selected_plane": activation_bytes_per_plane_k256_cta,
            "bmma_instructions_per_activation_plane": bmma_per_plane_k256_cta,
        },
        "per_fc2_launch_logical": {
            "w4_weight_bytes_before_cache_reuse": (
                ctas * K256_TILES * weight_bytes_per_k256_cta
            ),
            "activation_bytes_per_selected_plane": (
                ctas * K256_TILES * activation_bytes_per_plane_k256_cta
            ),
            "bmma_instructions_per_selected_plane": (
                ctas * K256_TILES * bmma_per_plane_k256_cta
            ),
            "fp16_output_store_bytes": ROWS * OUT_FEATURES * 2,
            "scheduled_m16_k256_blocks": scheduling_blocks,
            "rollback_set_bits_in_synthetic_profile": rollback_spikes,
            "rollback_minimum_state_bytes": rollback_spikes * 6,
        },
        "notes": [
            "Weight bytes are logical requests before L2 reuse across the seven M32 rows.",
            "The rollback byte count applies only to the strict S9 path; S9.2 performs no consumer state RMW.",
            "S9.2 skips activation, all four W4 planes, BMMA, and scale when the complete M32 CTA is tag 00.",
            "A partially active CTA keeps the fully unrolled K256 pipeline; per-K256 runtime skipping was a measured negative optimization.",
        ],
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.minority_per_m16_k256 <= 0 or args.minority_per_m16_k256 >= 512:
        raise ValueError("minority-per-m16-k256 must be in [1, 511]")
    if min(args.warmup, args.rounds, args.kernels_per_graph, args.replays_per_round) <= 0:
        raise ValueError("all timing counts must be positive")
    if args.lazy_retained_commit and not args.deferred_commit:
        raise ValueError("--lazy-retained-commit requires --deferred-commit")

    # This profiler intentionally exercises the accepted rollback version.
    os.environ.update(
        {
            "BGEMM_SNN_OPT_VARIANT": "S7.2",
            "BGEMM_W4A2_M_TILE": "32",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S7_2_K256_PIPELINE": "1",
            "BGEMM_S9_DEFER_STATE_COMMIT": (
                "1" if args.deferred_commit else "0"
            ),
            "BGEMM_S9_LAZY_RETAINED_COMMIT": (
                "1" if args.lazy_retained_commit else "0"
            ),
        }
    )
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    generator = torch.Generator().manual_seed(9712)

    zero_cpu = torch.zeros((ROWS, IN_FEATURES), dtype=torch.int8)
    positive_cpu = make_codes(
        majority=1,
        minority_per_block=args.minority_per_m16_k256,
        generator=generator,
    )
    negative_cpu = make_codes(
        majority=-1,
        minority_per_block=args.minority_per_m16_k256,
        generator=generator,
    )
    ternary_cpu = positive_cpu.clone()
    activations = {
        "zero": pack_a2(zero_cpu.unsqueeze(0).to(device=device, dtype=torch.float32), 1.0, validate=False),
        "positive": pack_a2(positive_cpu.unsqueeze(0).to(device=device, dtype=torch.float32), 1.0, validate=False),
        "negative": pack_a2(negative_cpu.unsqueeze(0).to(device=device, dtype=torch.float32), 1.0, validate=False),
        "ternary": pack_a2(ternary_cpu.unsqueeze(0).to(device=device, dtype=torch.float32), 1.0, validate=False),
    }
    weight = torch.randint(
        -8,
        8,
        (OUT_FEATURES, IN_FEATURES),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    packed_weight = pack_w4(weight, validate=False)
    scale = torch.linspace(0.001, 0.01, OUT_FEATURES, device=device, dtype=torch.float16)
    bias = torch.linspace(-0.01, 0.01, OUT_FEATURES, device=device, dtype=torch.float16)

    state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, codes in (("zero", zero_cpu), ("positive", positive_cpu), ("negative", negative_cpu), ("ternary", ternary_cpu)):
        state[name] = (
            (0.5 - codes.to(torch.float16)).to(device).contiguous(),
            codes.to(device).contiguous(),
        )

    tags = {raw: byte_tags(raw, device) for raw in range(7)}

    def dynamic(name: str, raw_tag: int) -> Callable[[], torch.Tensor]:
        activation = activations[name]
        voltage, tracer = state[name]

        def operation() -> torch.Tensor:
            return w4a1_linear_packed_dynamic(
                activation,
                tags[raw_tag],
                packed_weight,
                scale,
                bias,
                binary_only=True,
                byte_tags=True,
                rollback_voltage=voltage,
                rollback_tracer=tracer,
                validate_packed=False,
                validate_tags=False,
            )

        return operation

    def dense() -> torch.Tensor:
        return w4a2_linear_packed(
            activations["ternary"],
            packed_weight,
            scale,
            bias,
            validate_packed=False,
        )

    operations = {
        "S7.2_dense_W4A2": dense,
        "S9_tag00_fixed_path": dynamic("zero", 0),
        "S9_tag01_one_plane": dynamic("positive", 1),
        "S9_tag10_one_plane": dynamic("negative", 2),
        "S9_tag11_two_planes": dynamic("ternary", 3),
        "S9_tag01_plus_negative_rollback": dynamic("positive", 5),
        "S9_tag10_plus_positive_rollback": dynamic("negative", 6),
    }

    # The high rollback bit must not alter FC2 output; it only restores state.
    output_checks = {
        "tag01_vs_tag05_exact": bool(torch.equal(operations["S9_tag01_one_plane"](), operations["S9_tag01_plus_negative_rollback"]())),
        "tag10_vs_tag06_exact": bool(torch.equal(operations["S9_tag10_one_plane"](), operations["S9_tag10_plus_positive_rollback"]())),
    }
    torch.cuda.synchronize()

    graphs = {}
    for name, operation in operations.items():
        print(f"capturing {name}", flush=True)
        graphs[name] = capture(operation, args.kernels_per_graph)
    timings = measure(
        graphs,
        warmup=args.warmup,
        rounds=args.rounds,
        kernels_per_graph=args.kernels_per_graph,
        replays_per_round=args.replays_per_round,
    )
    medians = {name: values["median_us"] for name, values in timings.items()}
    fixed = medians["S9_tag00_fixed_path"]
    one_plane = statistics.mean(
        (medians["S9_tag01_one_plane"], medians["S9_tag10_one_plane"])
    )
    state_update_delta = statistics.mean(
        (
            medians["S9_tag01_plus_negative_rollback"] - medians["S9_tag01_one_plane"],
            medians["S9_tag10_plus_positive_rollback"] - medians["S9_tag10_one_plane"],
        )
    )
    production_binary = one_plane + state_update_delta
    state_phase_name = (
        "consumer_state_update_us"
        if args.deferred_commit
        else "minority_state_rollback_us"
    )
    fixed_phase_name = (
        "fixed_tag_decode_cta_vote_bias_epilogue_us"
        if args.lazy_retained_commit
        else "fixed_tag_weight_pipeline_sync_epilogue_us"
    )
    phases = {
        fixed_phase_name: fixed,
        "selected_activation_plane_and_four_weight_plane_bmma_us": one_plane - fixed,
        state_phase_name: state_update_delta,
    }
    phases["sum_us"] = sum(phases.values())
    phase_percent = {
        name: value * 100.0 / production_binary
        for name, value in phases.items()
        if name != "sum_us"
    }
    two_plane_increment = medians["S9_tag11_two_planes"] - one_plane

    payload = {
        "schema_version": 1,
        "experiment": (
            "S9.2 FC2 no-rollback controlled-tag phase breakdown"
            if args.deferred_commit
            else "S9 FC2 strict rollback controlled-tag phase breakdown"
        ),
        "protocol": {
            "device": str(device),
            "shape": {"M": ROWS, "N": OUT_FEATURES, "K": IN_FEATURES},
            "cta": "M32xN64",
            "k_pipeline": "12 K256 iterations, cp.async double-buffered",
            "tag_storage": "uint8 [padded_M16, K256]",
            "state_contract": (
                "consumer does not update state; retained bits are committed "
                "by the next FC1 state load"
                if args.lazy_retained_commit
                else (
                    "consumer commits only retained bits without rollback"
                    if args.deferred_commit
                    else "integrated minority rollback"
                )
            ),
            "deferred_state_commit": args.deferred_commit,
            "lazy_retained_commit": args.lazy_retained_commit,
            "minority_per_full_m16_k256": args.minority_per_m16_k256,
            "warmup": args.warmup,
            "rounds": args.rounds,
            "kernels_per_graph": args.kernels_per_graph,
            "replays_per_round": args.replays_per_round,
            "timing": "alternating CUDA-event timing around batched CUDA Graph replay",
        },
        "correctness": output_checks,
        "timings": timings,
        "additive_binary_fc2_breakdown": {
            "phase_us": phases,
            "phase_percent": phase_percent,
            "production_binary_average_us": production_binary,
            "dense_w4a2_us": medians["S7.2_dense_W4A2"],
            "binary_speedup_vs_dense": medians["S7.2_dense_W4A2"] / production_binary,
            "tag11_second_plane_increment_us": two_plane_increment,
            "method": (
                "tag00 is the fixed-path lower bound; mean(tag01,tag10)-tag00 "
                "isolates one selected activation plane plus its BMMA; "
                + (
                    "tag05/tag06 equal tag01/tag10 because S9.2 performs no "
                    "consumer state update or rollback"
                    if args.lazy_retained_commit
                    else "mean(tag05-tag01,tag06-tag10) isolates strict "
                    "minority rollback"
                )
            ),
        },
        "logical_work": logical_accounting(args.minority_per_m16_k256),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["additive_binary_fc2_breakdown"], indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
