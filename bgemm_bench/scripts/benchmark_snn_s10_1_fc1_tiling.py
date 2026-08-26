#!/usr/bin/env python3
"""Same-process S10 versus S10.1 fused-FC1 tiling microbenchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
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
CASES = ("fc1_init", "fc1_steady")
S10_FLAGS = {
    "BGEMM_S10_QKV_TAIL": "1",
    "BGEMM_S10_FUSED_STBIF_VEC4": "1",
    "BGEMM_S10_FC1_VEC4": "0",
    "BGEMM_S10_ENDPOINT_VEC4": "0",
}
DEFAULT_OUTPUT = (
    REPO_DIR / "results/profiles/snn_s10_1_fc1_tiling_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-capture-order", action="store_true")
    parser.add_argument("--candidate-tail-zero", action="store_true")
    parser.add_argument("--candidate-k256", action="store_true")
    parser.add_argument("--candidate-m64n32", action="store_true")
    parser.add_argument("--baseline-tail-zero", action="store_true")
    parser.add_argument("--baseline-k256", action="store_true")
    parser.add_argument("--baseline-m64n32", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config(
    *, tail_zero: bool, k256_pipeline: bool, m64n32: bool
) -> dict[str, str]:
    fixtures.configure_s753()
    result = {
        name: value
        for name, value in __import__("os").environ.items()
        if name.startswith("BGEMM_")
    }
    result.update(S10_FLAGS)
    result["BGEMM_S10_1_FC1_TAIL_ZERO"] = "1" if tail_zero else "0"
    result["BGEMM_S10_1_FC1_K256_PIPELINE"] = (
        "1" if k256_pipeline else "0"
    )
    result["BGEMM_S10_1_FC1_TILE"] = "M64N32" if m64n32 else "M32N64"
    return result


def observed(profile: fixtures.ProfileOperation) -> dict[str, torch.Tensor]:
    _tensors, state, workspace = profile.keepalive
    return {
        "voltage": state.voltage,
        "tracer": state.tracer,
        "positive": workspace.positive,
        "negative": workspace.negative,
    }


def snapshot(
    profile: fixtures.ProfileOperation, implementation_config: dict[str, str]
) -> dict[str, torch.Tensor]:
    bench.apply_config(implementation_config)
    fields = observed(profile)
    fields["positive"].fill_(-1515870811)  # 0xA5A5A5A5 as signed int32
    fields["negative"].fill_(0x5A5A5A5A)
    profile.operation()
    torch.cuda.synchronize()
    return {name: value.detach().clone() for name, value in fields.items()}


def compare(
    reference: dict[str, torch.Tensor], actual: dict[str, torch.Tensor]
) -> dict[str, Any]:
    fields: dict[str, dict[str, Any]] = {}
    for name in reference:
        exact = bool(torch.equal(reference[name], actual[name]))
        max_error = 0.0
        if not exact:
            max_error = float(
                (reference[name].float() - actual[name].float())
                .abs()
                .max()
                .item()
            )
        fields[name] = {
            "exact": exact,
            "maximum_absolute_error": max_error,
            "shape": list(reference[name].shape),
            "dtype": str(reference[name].dtype),
        }
    return {
        "all_exact": all(row["exact"] for row in fields.values()),
        "fields": fields,
    }


def sequence_exactness(
    device: torch.device, configs: dict[str, dict[str, str]]
) -> dict[str, Any]:
    tensors = bench.make_fc1_case(device)
    generator = torch.Generator().manual_seed(10101)
    activations = [
        bench.pack_a2(
            torch.randint(
                -1,
                2,
                (1, 197, 768),
                generator=generator,
                dtype=torch.int8,
                device="cpu",
            ).to(device=device, dtype=torch.float32),
            1.0,
            validate=False,
        )
        for _ in range(8)
    ]
    states = {
        name: bench.W4A2STBIFState.create(activations[0], 3072)
        for name in IMPLEMENTATIONS
    }
    workspaces = {
        name: bench.W4A2STBIFPackWorkspace.create(activations[0], 3072)
        for name in IMPLEMENTATIONS
    }
    steps = []
    for timestep, activation in enumerate(activations):
        for name in IMPLEMENTATIONS:
            bench.apply_config(configs[name])
            bench.w4a2_linear_packed_stbif(
                activation,
                tensors["packed_weight"],
                tensors["weight_scale"],
                states[name],
                workspaces[name],
                tensors["bias"],
                threshold=0.25,
                schedule_s9=False,
                validate_packed=False,
            )
        row = compare(
            {
                "voltage": states[BASELINE].voltage,
                "tracer": states[BASELINE].tracer,
                "positive": workspaces[BASELINE].positive,
                "negative": workspaces[BASELINE].negative,
            },
            {
                "voltage": states[CANDIDATE].voltage,
                "tracer": states[CANDIDATE].tracer,
                "positive": workspaces[CANDIDATE].positive,
                "negative": workspaces[CANDIDATE].negative,
            },
        )
        row["timestep"] = timestep + 1
        row["state_steps"] = {
            name: states[name].current_step for name in IMPLEMENTATIONS
        }
        steps.append(row)
    return {
        "all_exact": all(row["all_exact"] for row in steps),
        "steps": steps,
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    counts = (
        args.warmup,
        args.rounds,
        args.operations_per_graph,
        args.replays_per_round,
    )
    if min(counts) <= 0:
        raise ValueError("all timing counts must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must select CUDA")
    torch.cuda.set_device(device)

    configs = {
        BASELINE: config(
            tail_zero=args.baseline_tail_zero,
            k256_pipeline=args.baseline_k256,
            m64n32=args.baseline_m64n32,
        ),
        CANDIDATE: config(
            tail_zero=args.candidate_tail_zero,
            k256_pipeline=args.candidate_k256,
            m64n32=args.candidate_m64n32,
        ),
    }
    bench.apply_config(configs[BASELINE])
    extension = load_native_extension()

    t1_t8_exactness = sequence_exactness(device, configs)
    if not t1_t8_exactness["all_exact"]:
        failed = [
            str(row["timestep"])
            for row in t1_t8_exactness["steps"]
            if not row["all_exact"]
        ]
        raise RuntimeError("T1-T8 exactness failed at T=" + ",".join(failed))

    exactness: dict[str, dict[str, Any]] = {}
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
        exactness[case_name] = compare(
            snapshots[BASELINE], snapshots[CANDIDATE]
        )
        if not exactness[case_name]["all_exact"]:
            raise RuntimeError(f"{case_name} is not bit-exact")

        timing_profiles = {
            name: fixtures.make_case(case_name, device)
            for name in IMPLEMENTATIONS
        }
        capture_order = list(IMPLEMENTATIONS)
        if args.reverse_capture_order:
            capture_order.reverse()
        graphs = {
            name: bench.capture_batched_graph(
                timing_profiles[name].operation,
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
            "shape_mkn": [197, 768, 3072],
            "capture_order": capture_order,
            "exactness": exactness[case_name],
            "timing_us": timing,
            "comparison": {
                "saved_us": baseline_us - candidate_us,
                "speedup": baseline_us / candidate_us,
                "latency_change_pct": 100.0
                * (candidate_us - baseline_us)
                / baseline_us,
            },
        }

    source = REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu"
    payload = {
        "schema_version": 1,
        "experiment": "snn_s10_1_fc1_tiling_ab",
        "candidate_features": {
            "tail_zero": bool(args.candidate_tail_zero),
            "k256_pipeline": bool(args.candidate_k256),
            "m64n32": bool(args.candidate_m64n32),
        },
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
            "reported_latency": "CUDA-event graph elapsed / operations",
        },
        "cases": cases,
        "t1_t8_exactness": t1_t8_exactness,
        "provenance": {
            "kernel_source_sha256": sha256_file(source),
            "extension_binary": str(Path(extension.__file__).resolve()),
            "extension_sha256": sha256_file(Path(extension.__file__).resolve()),
        },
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
