#!/usr/bin/env python3
"""Same-process S7.5.3 versus S10 all-fused ST-BIF microbenchmark.

The benchmark covers the init and steady specializations of fused QKV, FC1,
projection endpoint, and FC2 endpoint kernels.  Baseline graphs capture with
both S10 switches disabled; candidate graphs capture with both enabled.
"""

from __future__ import annotations

import argparse
import hashlib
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
from bgemm_bench.torch_extension.native_qkv_stbif import (  # noqa: E402
    load_native_qkv_stbif_extension,
)


BASELINE = "S7.5.3"
CANDIDATE = "S10"
IMPLEMENTATIONS = (BASELINE, CANDIDATE)
S10_FLAGS = (
    "BGEMM_S10_QKV_TAIL",
    "BGEMM_S10_FUSED_STBIF_VEC4",
    "BGEMM_S10_FC1_VEC4",
    "BGEMM_S10_ENDPOINT_VEC4",
)
S753_CONFIG_KEYS = (
    "BGEMM_SNN_OPT_VARIANT",
    "BGEMM_W4A2_M_TILE",
    "BGEMM_W4A2_FC1_M_TILE",
    "BGEMM_S6_FC2_M_TILE",
    "BGEMM_S6_DUAL_A2_ACCUM",
    "BGEMM_S6_FC1_DUAL_A2_ACCUM",
    "BGEMM_S6_FIXED_K_TILES",
    "BGEMM_S7_2_K256_PIPELINE",
    "BGEMM_S6_FC1_STATE_PREFETCH",
    "BGEMM_S7_4_TRANSPOSE_ALIAS",
    "BGEMM_S7_4_FC2_WEIGHT_3_STAGE",
    "BGEMM_S7_4_QKV_TRANSPOSE_MODE",
    "BGEMM_S7_5_FOUR_PLANE_A_REUSE",
    "BGEMM_S7_5_ORDINARY_A_REUSE",
    "BGEMM_S7_5_FC2_A_REUSE",
    "BGEMM_S7_5_FC1_A_REUSE",
    "BGEMM_S7_5_FC1_STEADY_A_REUSE",
    "BGEMM_S7_5_2_FUSED_QKV_STBIF",
    "BGEMM_S7_5_3_FUSED_ENDPOINTS",
    "BGEMM_S7_5_3_FUSE_PROJECTION",
    "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1",
)
CASE_SPECS = {
    "qkv_init": {
        "operator": "qkv",
        "phase": "init",
        "shape_mkn": [197, 768, 2304],
        "calls_per_network_step": 12,
    },
    "qkv_steady": {
        "operator": "qkv",
        "phase": "steady",
        "shape_mkn": [197, 768, 2304],
        "calls_per_network_step": 12,
    },
    "projection_endpoint_init": {
        "operator": "projection_endpoint",
        "phase": "init",
        "shape_mkn": [197, 768, 768],
        "calls_per_network_step": 12,
    },
    "projection_endpoint_steady": {
        "operator": "projection_endpoint",
        "phase": "steady",
        "shape_mkn": [197, 768, 768],
        "calls_per_network_step": 12,
    },
    "fc1_init": {
        "operator": "fc1",
        "phase": "init",
        "shape_mkn": [197, 768, 3072],
        "calls_per_network_step": 12,
    },
    "fc1_steady": {
        "operator": "fc1",
        "phase": "steady",
        "shape_mkn": [197, 768, 3072],
        "calls_per_network_step": 12,
    },
    "fc2_endpoint_init": {
        "operator": "fc2_endpoint",
        "phase": "init",
        "shape_mkn": [197, 3072, 768],
        "calls_per_network_step": 11,
    },
    "fc2_endpoint_steady": {
        "operator": "fc2_endpoint",
        "phase": "steady",
        "shape_mkn": [197, 3072, 768],
        "calls_per_network_step": 11,
    },
}
DEFAULT_OUTPUT = (
    REPO_DIR
    / "results/profiles/snn_s7_5_3_s10_all_fused_stbif_gpu0.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--operations-per-graph", type=int, default=100)
    parser.add_argument("--replays-per-round", type=int, default=10)
    parser.add_argument("--reverse-config-order", action="store_true")
    parser.add_argument(
        "--accepted-only",
        action="store_true",
        help="disable measured-negative FC1/endpoint candidates",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_config(
    enabled: bool, *, accepted_only: bool = False
) -> dict[str, str]:
    fixtures.configure_s753()
    config = {name: os.environ[name] for name in S753_CONFIG_KEYS}
    value = "1" if enabled else "0"
    config.update({name: value for name in S10_FLAGS})
    if accepted_only:
        config["BGEMM_S10_FC1_VEC4"] = "0"
        config["BGEMM_S10_ENDPOINT_VEC4"] = "0"
    return config


def observed_tensors(
    case_name: str, profile: fixtures.ProfileOperation
) -> dict[str, torch.Tensor]:
    if case_name.startswith("qkv_"):
        state = profile.keepalive["state"]
        return {
            "voltage": state.voltage,
            "tracer": state.tracer,
            "code_bundle": state.code_bundle,
            "cumulative_bundle": state.cumulative_bundle,
        }
    if case_name.startswith(("projection_endpoint_", "fc2_endpoint_")):
        state = profile.keepalive["state"]
        workspace = profile.keepalive["workspace"]
        return {
            "cumulative_input": state.cumulative_input,
            "tracer": state.tracer,
            "residual_output": workspace.spike,
            "positive": workspace.positive,
            "negative": workspace.negative,
        }
    if case_name.startswith("fc1_"):
        _tensors, state, workspace = profile.keepalive
        return {
            "voltage": state.voltage,
            "tracer": state.tracer,
            "positive": workspace.positive,
            "negative": workspace.negative,
        }
    raise AssertionError(f"unhandled fused case {case_name!r}")


def snapshot_case(
    case_name: str,
    profile: fixtures.ProfileOperation,
    config: dict[str, str],
) -> dict[str, torch.Tensor]:
    bench.apply_config(config)
    # Packed output buffers include fragment-major padding that the steady
    # endpoint contract is allowed to leave untouched. Canonicalize it before
    # comparing implementations so the check observes only semantic output.
    for name, tensor in observed_tensors(case_name, profile).items():
        if name in {"positive", "negative"}:
            tensor.zero_()
    profile.operation()
    torch.cuda.synchronize()
    return {
        name: tensor.detach().clone()
        for name, tensor in observed_tensors(case_name, profile).items()
    }


def compare_snapshots(
    baseline: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
) -> dict[str, Any]:
    if baseline.keys() != candidate.keys():
        raise AssertionError("baseline/candidate snapshot fields disagree")
    fields = {}
    for name in baseline:
        reference = baseline[name]
        actual = candidate[name]
        exact = bool(torch.equal(reference, actual))
        maximum_absolute_error = 0.0
        if not exact and reference.numel():
            maximum_absolute_error = float(
                (reference.float() - actual.float()).abs().max().item()
            )
        fields[name] = {
            "exact": exact,
            "maximum_absolute_error": maximum_absolute_error,
            "shape": list(reference.shape),
            "dtype": str(reference.dtype),
        }
    return {
        "fields": fields,
        "all_exact": all(row["exact"] for row in fields.values()),
    }


def exactness_case(
    case_name: str,
    device: torch.device,
    configs: dict[str, dict[str, str]],
) -> dict[str, Any]:
    profiles = {
        name: fixtures.make_case(case_name, device)
        for name in IMPLEMENTATIONS
    }
    snapshots = {
        name: snapshot_case(case_name, profiles[name], configs[name])
        for name in IMPLEMENTATIONS
    }
    return compare_snapshots(snapshots[BASELINE], snapshots[CANDIDATE])


def timing_case(
    case_name: str,
    device: torch.device,
    configs: dict[str, dict[str, str]],
    *,
    warmup: int,
    rounds: int,
    operations_per_graph: int,
    replays_per_round: int,
    reverse_config_order: bool,
) -> tuple[dict[str, Any], list[str], str]:
    profiles = {
        name: fixtures.make_case(case_name, device)
        for name in IMPLEMENTATIONS
    }
    capture_order = list(IMPLEMENTATIONS)
    if reverse_config_order:
        capture_order.reverse()
    graphs = {
        name: bench.capture_batched_graph(
            profiles[name].operation,
            configs[name],
            warmup=warmup,
            kernels_per_graph=operations_per_graph,
        )
        for name in capture_order
    }
    timing = bench.measure_graphs(
        graphs,
        warmup=warmup,
        rounds=rounds,
        kernels_per_graph=operations_per_graph,
        replays_per_round=replays_per_round,
    )
    baseline_us = float(timing[BASELINE]["median_us"])
    candidate_us = float(timing[CANDIDATE]["median_us"])
    timing["comparison"] = {
        "saved_us": baseline_us - candidate_us,
        "speedup": baseline_us / candidate_us,
        "latency_change_pct": 100.0
        * (candidate_us - baseline_us)
        / baseline_us,
    }
    expected_kernels = {
        profile.expected_kernel for profile in profiles.values()
    }
    if len(expected_kernels) != 1:
        raise AssertionError("baseline/candidate kernel contracts disagree")
    return timing, capture_order, expected_kernels.pop()


def aggregate_network_pool(
    cases: dict[str, dict[str, Any]], phase: str
) -> dict[str, float]:
    selected = [
        (case_name, spec)
        for case_name, spec in CASE_SPECS.items()
        if spec["phase"] == phase
    ]
    baseline_us = sum(
        float(cases[name]["timing_us"][BASELINE]["median_us"])
        * int(spec["calls_per_network_step"])
        for name, spec in selected
    )
    candidate_us = sum(
        float(cases[name]["timing_us"][CANDIDATE]["median_us"])
        * int(spec["calls_per_network_step"])
        for name, spec in selected
    )
    return {
        "baseline_us": baseline_us,
        "candidate_us": candidate_us,
        "saved_us": baseline_us - candidate_us,
        "speedup": baseline_us / candidate_us,
        "latency_change_pct": 100.0
        * (candidate_us - baseline_us)
        / baseline_us,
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
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S10 fused-neuron microbenchmark requires CUDA")
    torch.cuda.set_device(device)

    configs = {
        BASELINE: implementation_config(False, accepted_only=args.accepted_only),
        CANDIDATE: implementation_config(True, accepted_only=args.accepted_only),
    }
    bench.apply_config(configs[BASELINE])
    extension = load_native_extension()
    load_native_qkv_stbif_extension()

    exactness = {
        case_name: exactness_case(case_name, device, configs)
        for case_name in CASE_SPECS
    }
    failed = [
        name for name, row in exactness.items() if not row["all_exact"]
    ]
    if failed:
        raise RuntimeError(
            "S10 fused-neuron exactness failed for " + ", ".join(failed)
        )

    cases = {}
    for case_name, spec in CASE_SPECS.items():
        timing, capture_order, expected_kernel = timing_case(
            case_name,
            device,
            configs,
            warmup=args.warmup,
            rounds=args.rounds,
            operations_per_graph=args.operations_per_graph,
            replays_per_round=args.replays_per_round,
            reverse_config_order=args.reverse_config_order,
        )
        cases[case_name] = {
            **spec,
            "expected_kernel": expected_kernel,
            "capture_order": capture_order,
            "exactness": exactness[case_name],
            "timing_us": timing,
        }

    sources = (
        REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
        REPO_DIR / "torch_extension/w5a1_bgemm.cpp",
        REPO_DIR / "torch_extension/native_w4_bgemm.py",
        REPO_DIR / "torch_extension/native_qkv_stbif.py",
        REPO_DIR / "scripts/profile_snn_s7_5_3_kernel.py",
        Path(__file__).resolve(),
    )
    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_5_3_vs_s10_all_fused_stbif_abba",
        "accepted_only": args.accepted_only,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "features": {name: "0|1" for name in S10_FLAGS},
        "configs": configs,
        "timing_protocol": {
            "same_process": True,
            "same_gpu": True,
            "measurement_order": "forward/reverse alternating per round",
            "reverse_config_order": bool(args.reverse_config_order),
            "warmup": args.warmup,
            "rounds": args.rounds,
            "operations_per_graph": args.operations_per_graph,
            "replays_per_round": args.replays_per_round,
            "reported_latency": (
                "CUDA-event graph elapsed / operations / replays"
            ),
            "stateful_phase_contract": (
                "each graph pins one init or steady specialization"
            ),
        },
        "network_call_multiplicity_per_timestep": {
            "qkv": 12,
            "projection_endpoint": 12,
            "fc1": 12,
            "fc2_endpoint": 11,
        },
        "cases": cases,
        "aggregate_fused_kernel_pool": {
            phase: aggregate_network_pool(cases, phase)
            for phase in ("init", "steady")
        },
        "provenance": {
            "sources": {
                str(path.relative_to(REPO_DIR)): sha256_file(path)
                for path in sources
            },
            "extension_binary": str(Path(extension.__file__).resolve()),
            "extension_sha256": sha256_file(
                Path(extension.__file__).resolve()
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for case_name, row in cases.items():
        timing = row["timing_us"]
        comparison = timing["comparison"]
        print(
            f"{case_name}: {BASELINE}={timing[BASELINE]['median_us']:.6f} us "
            f"{CANDIDATE}={timing[CANDIDATE]['median_us']:.6f} us "
            f"saved={comparison['saved_us']:+.6f} us "
            f"speedup={comparison['speedup']:.6f}x"
        )
    for phase, row in payload["aggregate_fused_kernel_pool"].items():
        print(
            f"{phase}_network_pool: {BASELINE}={row['baseline_us']:.6f} us "
            f"{CANDIDATE}={row['candidate_us']:.6f} us "
            f"saved={row['saved_us']:+.6f} us "
            f"speedup={row['speedup']:.6f}x"
        )


if __name__ == "__main__":
    main()
