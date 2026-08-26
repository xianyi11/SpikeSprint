#!/usr/bin/env python3
"""Same-process S10 versus S10.1 endpoint M64xN32 benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
REPO_ROOT = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_snn_s6_linears as bench  # noqa: E402
import profile_snn_s7_5_3_kernel as fixtures  # noqa: E402
from bgemm_bench.torch_extension import load_native_extension  # noqa: E402


BASELINE = "S10"
CANDIDATE = "S10.1"
IMPLEMENTATIONS = (BASELINE, CANDIDATE)
CASES = (
    "projection_endpoint_init",
    "projection_endpoint_steady",
    "fc2_endpoint_init",
    "fc2_endpoint_steady",
)
DEFAULT_OUTPUT = (
    REPO_DIR / "results/profiles/snn_s10_1_endpoint_tiling_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-capture-order", action="store_true")
    parser.add_argument("--fc2-only", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def config(*, m64n32: bool, fc2_only: bool = False) -> dict[str, str]:
    fixtures.configure_s753()
    result = {
        name: value
        for name, value in os.environ.items()
        if name.startswith("BGEMM_")
    }
    result.update(
        {
            "BGEMM_S10_QKV_TAIL": "1",
            "BGEMM_S10_FUSED_STBIF_VEC4": "1",
            "BGEMM_S10_FC1_VEC4": "0",
            "BGEMM_S10_ENDPOINT_VEC4": "0",
            "BGEMM_S10_1_ENDPOINT_TILE": (
                ("FC2_M64N32" if fc2_only else "M64N32")
                if m64n32
                else "M32N64"
            ),
        }
    )
    return result


def observed(profile: fixtures.ProfileOperation) -> dict[str, torch.Tensor]:
    state = profile.keepalive["state"]
    workspace = profile.keepalive["workspace"]
    return {
        "cumulative_input": state.cumulative_input,
        "tracer": state.tracer,
        "residual_output": workspace.spike,
        "positive": workspace.positive,
        "negative": workspace.negative,
    }


def snapshot(
    profile: fixtures.ProfileOperation, implementation_config: dict[str, str]
) -> dict[str, torch.Tensor]:
    bench.apply_config(implementation_config)
    fields = observed(profile)
    # A steady endpoint may leave fragment-major row padding untouched. Both
    # variants inherit zero padding from T1 in the real sequence, so make that
    # precondition explicit rather than comparing poisoned, non-semantic bytes.
    fields["positive"].zero_()
    fields["negative"].zero_()
    profile.operation()
    torch.cuda.synchronize()
    return {name: value.detach().clone() for name, value in fields.items()}


def compare(
    reference: dict[str, torch.Tensor], actual: dict[str, torch.Tensor]
) -> dict[str, Any]:
    fields = {}
    for name in reference:
        exact = bool(torch.equal(reference[name], actual[name]))
        maximum_absolute_error = 0.0
        if not exact:
            maximum_absolute_error = float(
                (reference[name].float() - actual[name].float())
                .abs()
                .max()
                .item()
            )
        fields[name] = {
            "exact": exact,
            "maximum_absolute_error": maximum_absolute_error,
            "shape": list(reference[name].shape),
            "dtype": str(reference[name].dtype),
        }
    return {
        "all_exact": all(row["exact"] for row in fields.values()),
        "fields": fields,
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if min(
        args.warmup,
        args.rounds,
        args.operations_per_graph,
        args.replays_per_round,
    ) <= 0:
        raise ValueError("all timing counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    configs = {
        BASELINE: config(m64n32=False),
        CANDIDATE: config(m64n32=True, fc2_only=args.fc2_only),
    }
    bench.apply_config(configs[BASELINE])
    extension = load_native_extension()

    cases: dict[str, dict[str, Any]] = {}
    for case_name in CASES:
        exact_profiles = {
            name: fixtures.make_case(case_name, device)
            for name in IMPLEMENTATIONS
        }
        snapshots = {
            name: snapshot(exact_profiles[name], configs[name])
            for name in IMPLEMENTATIONS
        }
        exactness = compare(snapshots[BASELINE], snapshots[CANDIDATE])
        if not exactness["all_exact"]:
            raise RuntimeError(f"{case_name} is not bit-exact")

        profiles = {
            name: fixtures.make_case(case_name, device)
            for name in IMPLEMENTATIONS
        }
        capture_order = list(IMPLEMENTATIONS)
        if args.reverse_capture_order:
            capture_order.reverse()
        graphs = {
            name: bench.capture_batched_graph(
                profiles[name].operation,
                configs[name],
                warmup=args.warmup,
                kernels_per_graph=args.operations_per_graph,
            )
            for name in capture_order
        }
        timing = bench.measure_graphs(
            graphs,
            warmup=args.warmup,
            rounds=args.rounds,
            kernels_per_graph=args.operations_per_graph,
            replays_per_round=args.replays_per_round,
        )
        baseline_us = float(timing[BASELINE]["median_us"])
        candidate_us = float(timing[CANDIDATE]["median_us"])
        cases[case_name] = {
            "operator": (
                "projection" if case_name.startswith("projection") else "fc2"
            ),
            "phase": "init" if case_name.endswith("init") else "steady",
            "shape_mkn": (
                [197, 768, 768]
                if case_name.startswith("projection")
                else [197, 3072, 768]
            ),
            "capture_order": capture_order,
            "exactness": exactness,
            "timing_us": timing,
            "comparison": {
                "saved_us": baseline_us - candidate_us,
                "speedup": baseline_us / candidate_us,
                "latency_change_pct": 100.0
                * (candidate_us - baseline_us)
                / baseline_us,
            },
        }

    payload = {
        "schema_version": 1,
        "experiment": "snn_s10_1_endpoint_m64n32_ab",
        "fc2_only": bool(args.fc2_only),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "configs": configs,
        "timing_protocol": {
            "same_process": True,
            "measurement_order": "forward/reverse alternating per round",
            "reverse_capture_order": bool(args.reverse_capture_order),
            "warmup": args.warmup,
            "rounds": args.rounds,
            "operations_per_graph": args.operations_per_graph,
            "replays_per_round": args.replays_per_round,
        },
        "cases": cases,
        "extension_binary": str(Path(extension.__file__).resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for name, row in cases.items():
        timing = row["timing_us"]
        comparison = row["comparison"]
        print(
            f"{name}: S10={timing[BASELINE]['median_us']:.6f} us "
            f"S10.1={timing[CANDIDATE]['median_us']:.6f} us "
            f"saved={comparison['saved_us']:+.6f} us "
            f"speedup={comparison['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
