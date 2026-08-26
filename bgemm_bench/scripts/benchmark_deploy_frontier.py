#!/usr/bin/env python3
"""Measure a W4/W5 QANN point and SNN deployment ablation frontier.

The primary latency metric is end-to-end, fixed-horizon wall time.  Images are
resident on the target device before timing starts; reset, dynamic sparse/pack
work, all launches, recurrent state updates, cumulative readout, and argmax are
inside the timed region.  Static model construction and host-to-device copies
are outside it.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import random
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
WORKSPACE_DIR = REPO_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

DEFAULT_QUANTIZED_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w5-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
)
DEFAULT_SOURCE_CHECKPOINT = Path("/data/QANN-dyht-6level-78.66.pth")
DEFAULT_DATA = Path("/data/ImageNet/val")
VARIANT_NAMES = (
    "snn_dense",
    "snn_sparse",
    "snn_bitpack",
    "snn_sparse_bitpack",
)
DISPLAY_NAMES = {
    "qann_dense": "QANN dense W5",
    "snn_dense": "SNN dense",
    "snn_sparse": "SNN + sparsity",
    "snn_bitpack": "SNN + bit pack",
    "snn_sparse_bitpack": "SNN + sparsity + bit pack",
}


def display_name(variant: str, weight_bits: int = 5) -> str:
    if variant == "qann_dense":
        return f"QANN dense W{weight_bits}"
    return DISPLAY_NAMES[variant]
IMPLEMENTATION_PATHS = (
    REPO_DIR / "deploy_runtime.py",
    REPO_DIR / "spike_quan_layer.py",
    REPO_DIR / "src/common.cuh",
    REPO_DIR / "src/pack.cuh",
    REPO_DIR / "src/bmma.cuh",
    REPO_DIR / "torch_extension/__init__.py",
    REPO_DIR / "torch_extension/README.md",
    REPO_DIR / "torch_extension/native_bgemm.py",
    REPO_DIR / "torch_extension/native_w4_bgemm.py",
    REPO_DIR / "torch_extension/native_aa.py",
    REPO_DIR / "torch_extension/native_aa.cpp",
    REPO_DIR / "torch_extension/native_aa_kernel.cu",
    REPO_DIR / "torch_extension/imma_aa.py",
    REPO_DIR / "torch_extension/imma_aa.cpp",
    REPO_DIR / "torch_extension/imma_aa_kernel.cu",
    REPO_DIR / "torch_extension/dyht_stbif_pack.py",
    REPO_DIR / "torch_extension/dyht_stbif_pack.cpp",
    REPO_DIR / "torch_extension/dyht_stbif_pack_kernel.cu",
    REPO_DIR / "torch_extension/native_qkv_stbif.py",
    REPO_DIR / "torch_extension/native_qkv_stbif.cpp",
    REPO_DIR / "torch_extension/native_qkv_stbif_kernel.cu",
    REPO_DIR / "torch_extension/stbif_pack.py",
    REPO_DIR / "torch_extension/stbif_pack.cpp",
    REPO_DIR / "torch_extension/stbif_pack_kernel.cu",
    REPO_DIR / "torch_extension/w4_residual_dyht_stbif.py",
    REPO_DIR / "torch_extension/w4_residual_dyht_stbif.cpp",
    REPO_DIR / "torch_extension/w4_residual_dyht_stbif_kernel.cu",
    REPO_DIR / "torch_extension/w5a1_bgemm.cpp",
    REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
    SCRIPT_DIR / "eval_qann.py",
    SCRIPT_DIR / "eval_snn_timesteps.py",
    SCRIPT_DIR / "benchmark_deploy_frontier.py",
    SCRIPT_DIR / "plot_deploy_frontier.py",
)
ACTIVITY_COUNTER_FIELDS = (
    "linear_calls",
    "qk_calls",
    "av_calls",
    "qk_logical_products",
    "av_logical_products",
    "t1_zero_terms_skipped",
    "spike_calls",
    "sparse_linear_calls",
    "sparse_bmm_calls",
    "sparse_conversions",
    "sparse_dense_elements",
    "sparse_nnz",
    "bitpack_roundtrips",
    "bitpack_input_elements",
    "bitpack_bytes",
    "native_aw_linear_calls",
    "native_sparse_aw_linear_calls",
    "native_dense_aw_linear_calls",
    "native_sparse_policy_skips",
    "native_sparse_stats_calls",
    "native_activation_pack_calls",
    "native_activation_packed_bytes",
    "native_weight_pack_calls",
    "native_weight_packed_bytes",
    "native_weight_cache_hits",
    "native_weight_cache_misses",
    "native_dense_fallback_calls",
    "native_bitpack_boundary_calls",
    "native_sparse_active_tiles",
    "native_sparse_total_tiles",
    "native_aa_calls",
    "native_aa_cumulative_calls",
    "native_aa_incremental_calls",
    "native_aa_imma_calls",
    "native_aa_code_input_calls",
    "native_aa_t1_calls",
    "native_aa_state_reset_calls",
    "native_aa_state_allocations",
    "native_aa_state_allocated_bytes",
    "native_aa_cache_hits",
    "native_aa_cache_misses",
    "native_aa_output_workspace_allocations",
    "native_aa_output_workspace_allocated_bytes",
    "native_aa_fused_scale_restore_calls",
    "native_aa_fused_scale_restore_elements",
    "native_aa_qk_products",
    "native_aa_av_products",
    "native_aa_zero_terms_skipped",
    "native_aa_frame_cast_elements",
    "native_aa_scale_restore_elements",
    "native_aa_validation_calls",
    "native_aa_preupdated_qkv_calls",
    "native_aa_qkv_state_update_launches_elided",
    "native_aa_output_pack_calls",
    "native_aa_output_pack_state_allocations",
    "native_aa_output_pack_workspace_allocations",
    "native_aa_output_pack_allocated_bytes",
    "native_aa_output_pack_cache_hits",
    "native_aa_output_pack_cache_misses",
    "native_aa_output_pack_generic_launches_elided",
    "native_aa_output_pack_dense_writes_elided",
    "native_w4_fc1_stbif_calls",
    "native_w4_fc1_stbif_state_allocations",
    "native_w4_fc1_stbif_workspace_allocations",
    "native_w4_fc1_stbif_allocated_bytes",
    "native_w4_fc1_stbif_cache_hits",
    "native_w4_fc1_stbif_cache_misses",
    "native_w4_fc1_stbif_generic_launches_elided",
    "native_w4_fc1_stbif_dense_writes_elided",
    "native_w4_proj_residual_dyht_stbif_calls",
    "native_w4_proj_residual_dyht_stbif_state_allocations",
    "native_w4_proj_residual_dyht_stbif_workspace_allocations",
    "native_w4_proj_residual_dyht_stbif_allocated_bytes",
    "native_w4_proj_residual_dyht_stbif_cache_hits",
    "native_w4_proj_residual_dyht_stbif_cache_misses",
    "native_w4_proj_residual_dyht_stbif_baseline_launches_subsumed",
    "native_w4_proj_residual_dyht_stbif_generic_launches_elided",
    "native_w4_proj_residual_dyht_stbif_projection_dense_writes_elided",
    "native_w4_proj_residual_dyht_stbif_residual_dense_writes",
    "native_stbif_calls",
    "native_stbif_producer_launches",
    "native_stbif_dense_writes",
    "native_stbif_dense_writes_elided",
    "native_stbif_fine_metadata_calls",
    "native_stbif_coarse_metadata_calls",
    "native_stbif_state_allocations",
    "native_stbif_workspace_allocations",
    "native_stbif_allocated_bytes",
    "native_stbif_state_reset_calls",
    "native_stbif_cache_stores",
    "native_stbif_cache_hits",
    "native_stbif_cache_misses",
    "native_stbif_dense_consumer_calls",
    "native_stbif_signaware_consumer_calls",
    "native_dyht_stbif_calls",
    "native_dyht_stbif_state_allocations",
    "native_dyht_stbif_workspace_allocations",
    "native_dyht_stbif_cache_hits",
    "native_dyht_stbif_cache_misses",
    "native_dyht_stbif_allocated_bytes",
    "native_dyht_baseline_launches_subsumed",
    "native_qkv_stbif_calls",
    "native_qkv_stbif_producer_launches",
    "native_qkv_stbif_state_reset_calls",
    "native_qkv_stbif_state_allocations",
    "native_qkv_stbif_workspace_allocations",
    "native_qkv_stbif_allocated_bytes",
    "native_qkv_stbif_cache_hits",
    "native_qkv_stbif_cache_misses",
    "native_qkv_stbif_code_elements",
    "native_qkv_stbif_python_neuron_bypasses",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark one dense W4/W5 QANN point and four cumulative-timestep "
            "SNN deployment curves"
        )
    )
    parser.add_argument(
        "--quantized-checkpoint",
        default=str(DEFAULT_QUANTIZED_CHECKPOINT),
        help=(
            "compact W4/W5 checkpoint; if absent, --source-checkpoint is loaded "
            "and quantized in memory"
        ),
    )
    parser.add_argument(
        "--source-checkpoint", default=str(DEFAULT_SOURCE_CHECKPOINT)
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANT_NAMES,
        default=list(VARIANT_NAMES),
        help="SNN variants to execute; the QANN point is always included",
    )
    parser.add_argument(
        "--bitpack-backend",
        choices=("native_w4a2", "native_w5a2", "native_w5a1", "transport"),
        default="native_w5a2",
        help=(
            "native_w4a2/native_w5a2 run signed Wn x A2 block Linear on the b1 "
            "Tensor Core extension; native_w5a1 is a legacy W5 alias; transport "
            "retains the pack/unpack reference"
        ),
    )
    parser.add_argument(
        "--validate-native-inputs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "synchronously validate every native Linear input against its static "
            "ternary threshold (correctness diagnosis only, not latency runs)"
        ),
    )
    parser.add_argument(
        "--native-aw-sparse-policy",
        choices=("always", "never", "profiled_t7_t8"),
        default="always",
        help=(
            "AW tile-skip dispatch for the native sparse+bit-pack variant; "
            "profiled_t7_t8 enables it only at zero-based timesteps 6 and 7"
        ),
    )
    parser.add_argument(
        "--native-aa-mode",
        choices=("disabled", "cumulative", "incremental", "imma"),
        default="disabled",
        help=(
            "optional small-int native attention backend; disabled preserves "
            "the retained dense/CSR attention baselines"
        ),
    )
    parser.add_argument(
        "--native-stbif-pack",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "fuse the four unique-consumer AW ST-BIF producers directly into "
            "reusable P/N fragments; experimental and disabled by default"
        ),
    )
    parser.add_argument(
        "--native-qkv-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "replace the three Python Q/K/V ST-BIF neurons with the retained "
            "one-launch native producer and feed its int8 codes directly to AA"
        ),
    )
    parser.add_argument(
        "--native-dyht-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "fuse each current-step DeltaDyHT output with its ST-BIF P/N "
            "producer for native bit-pack variants"
        ),
    )
    parser.add_argument(
        "--native-aa-output-pack",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "fuse the current-step IMMA AV epilogue with after-attention "
            "ST-BIF P/N production"
        ),
    )
    parser.add_argument(
        "--native-w4-fc1-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "fuse the current-step W4 FC1 epilogue with its ST-BIF P/N "
            "producer"
        ),
    )
    parser.add_argument(
        "--native-w4-proj-residual-dyht-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "fuse current-step W4 attention projection, first residual, "
            "DeltaDyHT, and norm2 ST-BIF P/N production"
        ),
    )
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument(
        "--encoding", choices=("analog", "rate"), default="analog"
    )
    parser.add_argument(
        "--accuracy-limit",
        type=int,
        default=1000,
        help="stratified accuracy cohort size; 0 uses all ImageNet validation data",
    )
    parser.add_argument("--accuracy-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--check-batches",
        type=int,
        default=2,
        help="leading accuracy batches used for dense-vs-ablation checks",
    )
    parser.add_argument(
        "--exactness-atol",
        type=float,
        default=1e-4,
        help="maximum logit difference allowed by the semantic check",
    )
    parser.add_argument(
        "--strict-checks",
        action="store_true",
        help="fail the run when a selected variant fails its semantic check",
    )
    parser.add_argument(
        "--latency-images",
        type=int,
        default=10,
        help="fixed, device-resident, batch-1 timing cohort",
    )
    parser.add_argument("--latency-rounds", type=int, default=3)
    parser.add_argument("--latency-warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "enable TF32 for dense CUDA matmul; disabled by default so dense "
            "and torch-sparse variants use a comparable FP32 precision contract"
        ),
    )
    parser.add_argument(
        "--verify-sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify the original checkpoint contract when source quantization is used",
    )
    parser.add_argument("--weight-bits", type=int, default=5)
    parser.add_argument(
        "--weight-granularity",
        choices=("per_channel", "per_channel_mse", "legacy_lsq_init_proxy"),
        default="per_channel",
    )
    parser.add_argument(
        "--weight-scope", choices=("block", "all"), default="block"
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="default: results/deploy_frontier/<UTC timestamp>",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.timesteps <= 0:
        raise ValueError("timesteps must be positive")
    if args.realization_steps <= 0 or args.realization_steps > args.timesteps:
        raise ValueError("realization-steps must be in [1, timesteps]")
    if args.accuracy_limit < 0:
        raise ValueError("accuracy-limit cannot be negative")
    if args.accuracy_batch_size <= 0:
        raise ValueError("accuracy-batch-size must be positive")
    if args.workers < 0 or args.check_batches < 0:
        raise ValueError("workers and check-batches cannot be negative")
    if args.exactness_atol < 0:
        raise ValueError("exactness-atol cannot be negative")
    if args.latency_images <= 0:
        raise ValueError("latency-images must be positive")
    if args.latency_rounds <= 0 or args.latency_warmup < 0:
        raise ValueError("latency-rounds must be positive and warmup nonnegative")
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("variants must not contain duplicates")
    if args.weight_bits not in (4, 5):
        raise ValueError("the native deploy frontier supports W4 or W5 weights")
    if (
        args.bitpack_backend in ("native_w4a2", "native_w5a2", "native_w5a1")
        and any("bitpack" in variant for variant in args.variants)
    ):
        if torch.device(args.device).type != "cuda":
            raise ValueError("native W4A2/W5A2 requires a CUDA --device")
        backend_bits = 5 if args.bitpack_backend == "native_w5a1" else int(
            args.bitpack_backend.removeprefix("native_w").removesuffix("a2")
        )
        if backend_bits != args.weight_bits:
            raise ValueError(
                f"{args.bitpack_backend} cannot consume W{args.weight_bits} metadata"
            )
        if args.weight_granularity not in ("per_channel", "per_channel_mse"):
            raise ValueError("native W4A2/W5A2 requires per-channel weight scales")
    if args.native_aa_mode != "disabled" and torch.device(args.device).type != "cuda":
        raise ValueError("native AA requires a CUDA --device")
    if args.native_qkv_stbif and args.native_aa_mode == "disabled":
        raise ValueError("native QKV ST-BIF requires --native-aa-mode")
    fused_bitpack_flags = {
        "--native-dyht-stbif": args.native_dyht_stbif,
        "--native-aa-output-pack": args.native_aa_output_pack,
        "--native-w4-fc1-stbif": args.native_w4_fc1_stbif,
        "--native-w4-proj-residual-dyht-stbif": (
            args.native_w4_proj_residual_dyht_stbif
        ),
    }
    enabled_fused_flags = [
        name for name, enabled in fused_bitpack_flags.items() if enabled
    ]
    if enabled_fused_flags and not args.native_stbif_pack:
        raise ValueError(
            ", ".join(enabled_fused_flags)
            + " require --native-stbif-pack"
        )
    if args.native_aa_output_pack and not (
        args.native_aa_mode == "imma" and args.native_qkv_stbif
    ):
        raise ValueError(
            "--native-aa-output-pack requires --native-aa-mode imma and "
            "--native-qkv-stbif"
        )
    w4_only_fused = (
        args.native_w4_fc1_stbif
        or args.native_w4_proj_residual_dyht_stbif
    )
    if w4_only_fused and (
        args.weight_bits != 4 or args.bitpack_backend != "native_w4a2"
    ):
        raise ValueError(
            "W4 FC1/projection fusions require W4 weights and "
            "--bitpack-backend native_w4a2"
        )
    native_cache_backend = (
        args.native_aa_mode != "disabled"
        or args.native_stbif_pack
        or (
            args.bitpack_backend in ("native_w4a2", "native_w5a2", "native_w5a1")
            and any("bitpack" in variant for variant in args.variants)
        )
    )
    if native_cache_backend and args.latency_warmup < 1:
        raise ValueError("native deploy backends require latency-warmup >= 1")
    if args.native_stbif_pack:
        if args.bitpack_backend not in (
            "native_w4a2",
            "native_w5a2",
            "native_w5a1",
        ):
            raise ValueError(
                "native ST-BIF pack requires a native W4A2/W5A2 backend"
            )
        if not any("bitpack" in variant for variant in args.variants):
            raise ValueError("native ST-BIF pack requires a selected bit-pack variant")


def jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return jsonable(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(value), handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)
    return digest.hexdigest()


def hash_indices(indices: Iterable[int]) -> str:
    payload = ",".join(str(index) for index in indices).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def git_revision() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=WORKSPACE_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def implementation_provenance() -> dict:
    status = ""
    try:
        status = subprocess.run(
            ["git", "status", "--short", "--untracked-files=all"],
            cwd=WORKSPACE_DIR,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "git_revision": git_revision(),
        "git_dirty_or_untracked": bool(status.strip()),
        "git_status_entries": len(status.splitlines()),
        "git_status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
        "source_files": [
            {
                "path": str(path.relative_to(WORKSPACE_DIR)),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in IMPLEMENTATION_PATHS
        ],
    }


def nvidia_smi_snapshot() -> list[dict]:
    fields = (
        "index",
        "uuid",
        "name",
        "driver_version",
        "pstate",
        "clocks_sm_mhz",
        "clocks_memory_mhz",
        "power_draw_w",
        "temperature_gpu_c",
    )
    query = (
        "index,uuid,name,driver_version,pstate,clocks.sm,clocks.mem,"
        "power.draw,temperature.gpu"
    )
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = []
    for line in output.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == len(fields):
            rows.append(dict(zip(fields, values)))
    return rows


def spec_dict(spec: Any) -> dict:
    value = jsonable(spec)
    if isinstance(value, dict):
        return value
    result = {}
    for name in (
        "name",
        "uses_sparsity",
        "use_sparsity",
        "uses_bitpack",
        "use_bitpack",
        "native_packed_compute",
        "release_eligible",
        "backend",
        "description",
    ):
        if hasattr(spec, name):
            result[name] = jsonable(getattr(spec, name))
    return result or {"value": value}


def get_bool(mapping: Mapping[str, Any], *keys: str, default: bool = False) -> bool:
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if isinstance(value, str):
                return value.lower() in ("1", "true", "yes")
            return bool(value)
    return default


def runtime_snapshot(runtime: Any) -> dict:
    result: Dict[str, Any] = {}
    for name in ("metadata", "describe", "manifest", "snapshot"):
        member = getattr(runtime, name, None)
        if callable(member):
            try:
                result[name] = jsonable(member())
            except TypeError:
                continue
        elif member is not None:
            result[name] = jsonable(member)
    for name in ("counters", "stats", "backend_counters"):
        member = getattr(runtime, name, None)
        if member is not None:
            result[name] = jsonable(member() if callable(member) else member)
    return result


def load_runtime_api():
    from deploy_runtime import (  # pylint: disable=import-outside-toplevel
        DeployRuntime,
        SNN_VARIANT_NAMES,
        VARIANT_SPECS,
        get_variant_spec,
    )

    if tuple(SNN_VARIANT_NAMES) != VARIANT_NAMES:
        raise RuntimeError(
            "deploy_runtime.SNN_VARIANT_NAMES does not match the benchmark schema: "
            f"{tuple(SNN_VARIANT_NAMES)!r}"
        )
    return DeployRuntime, VARIANT_SPECS, get_variant_spec


def load_eval_api():
    import eval_snn_timesteps as evaluation  # pylint: disable=import-outside-toplevel

    return evaluation


def load_quantized_qann(args: argparse.Namespace, evaluation, output_dir: Path):
    compact_path = Path(args.quantized_checkpoint).expanduser().resolve()
    source_path = Path(args.source_checkpoint).expanduser().resolve()
    if compact_path.is_file():
        model = evaluation.load_quantized_checkpoint(compact_path)
        quantization = getattr(model, "_deploy_checkpoint_metadata", None)
        if not isinstance(quantization, dict):
            raise RuntimeError("compact checkpoint loader did not expose its contract")
        checkpoint_info = {
            "kind": "compact_quantized_checkpoint_v2",
            "path": str(compact_path),
            "sha256": sha256_file(compact_path),
            "source_sha256": evaluation.CHECKPOINT_SHA256,
            "weight_bits": quantization["bits"],
            "weight_granularity": quantization["granularity"],
            "weight_scope": quantization["scope"],
            "quantization_contract": quantization,
        }
        if (
            args.weight_bits,
            args.weight_granularity,
            args.weight_scope,
        ) != (
            quantization["bits"],
            quantization["granularity"],
            quantization["scope"],
        ):
            raise ValueError(
                "the compact checkpoint quantization contract does not match "
                "--weight-bits/--weight-granularity/--weight-scope"
            )
        return model, checkpoint_info

    if not source_path.is_file():
        raise FileNotFoundError(
            f"neither compact checkpoint {compact_path} nor source checkpoint "
            f"{source_path} exists"
        )
    source_hash = sha256_file(source_path)
    checkpoint = torch.load(
        source_path, map_location="cpu", weights_only=False, mmap=True
    )
    contract = evaluation.checkpoint_contract(
        checkpoint, source_hash if args.verify_sha256 else None
    )
    contract["sha256"] = source_hash
    contract["sha256_verified"] = bool(args.verify_sha256)
    model = evaluation.load_qann(checkpoint)
    del checkpoint
    weight_report, _ = evaluation.quantize_weights_(
        model,
        bits=args.weight_bits,
        granularity=args.weight_granularity,
        scope=args.weight_scope,
        keep_bundle=False,
    )
    write_json(output_dir / "weight_quantization.json", weight_report)
    checkpoint_info = {
        "kind": "source_checkpoint_quantized_in_memory",
        "path": str(source_path),
        "sha256": source_hash,
        "sha256_verified": bool(args.verify_sha256),
        "contract": contract,
        "weight_bits": args.weight_bits,
        "weight_granularity": args.weight_granularity,
        "weight_scope": args.weight_scope,
    }
    return model, checkpoint_info


def construct_models(
    qann,
    args: argparse.Namespace,
    evaluation,
    deploy_runtime_class,
    device: torch.device,
):
    qann.to(device).eval()
    runtimes = {}
    snns = {}
    for variant in args.variants:
        bitpack_backend = (
            args.bitpack_backend if "bitpack" in variant else "transport"
        )
        native_stbif_pack = (
            args.native_stbif_pack
            and bitpack_backend
            in ("native_w4a2", "native_w5a2", "native_w5a1")
        )
        runtime = deploy_runtime_class(
            variant,
            bitpack_backend=bitpack_backend,
            native_aw_sparse_policy=args.native_aw_sparse_policy,
            native_aa_mode=args.native_aa_mode,
            native_stbif_pack=native_stbif_pack,
            native_dyht_stbif=(
                args.native_dyht_stbif and native_stbif_pack
            ),
            native_aa_output_pack=(
                args.native_aa_output_pack and native_stbif_pack
            ),
            native_w4_fc1_stbif=(
                args.native_w4_fc1_stbif and native_stbif_pack
            ),
            native_w4_proj_residual_dyht_stbif=(
                args.native_w4_proj_residual_dyht_stbif
                and native_stbif_pack
            ),
            native_qkv_stbif=args.native_qkv_stbif,
            validate_native_inputs=(
                args.validate_native_inputs
                and bitpack_backend
                in ("native_w4a2", "native_w5a2", "native_w5a1")
            ),
        )
        snn = evaluation.SNNQViT(
            qann=qann,
            timesteps=args.timesteps,
            realization_steps=args.realization_steps,
            encoding=args.encoding,
            runtime=runtime,
            name=variant,
        ).to(device)
        snn.eval()
        runtimes[variant] = runtime
        snns[variant] = snn
    return runtimes, snns


def new_diff_stats() -> dict:
    return {
        "samples": 0,
        "logit_elements": 0,
        "absolute_logit_error_sum": 0.0,
        "max_abs_logit_diff": 0.0,
        "top1_agreement_correct": 0,
    }


def update_diff_stats(stats: dict, actual: torch.Tensor, expected: torch.Tensor) -> None:
    difference = actual - expected
    stats["samples"] += actual.shape[0]
    stats["logit_elements"] += difference.numel()
    stats["absolute_logit_error_sum"] += difference.abs().sum().item()
    stats["max_abs_logit_diff"] = max(
        stats["max_abs_logit_diff"], difference.abs().max().item()
    )
    stats["top1_agreement_correct"] += int(
        actual.argmax(dim=1).eq(expected.argmax(dim=1)).sum()
    )


def finalize_diff_stats(stats: dict, atol: float) -> dict:
    result = dict(stats)
    elements = result["logit_elements"]
    samples = result["samples"]
    result["mean_abs_logit_diff"] = (
        result["absolute_logit_error_sum"] / elements if elements else None
    )
    result["top1_agreement"] = (
        100.0 * result["top1_agreement_correct"] / samples if samples else None
    )
    result["atol"] = atol
    result["passed"] = bool(
        elements and result["max_abs_logit_diff"] <= atol
    )
    return result


@torch.inference_mode()
def evaluate_accuracy(
    qann,
    snns: Mapping[str, Any],
    loader,
    device: torch.device,
    timesteps: int,
    check_batches: int,
    exactness_atol: float,
    weight_bits: int = 5,
):
    totals = {
        "qann_dense": [[0, 0]],
        **{variant: [[0, 0] for _ in range(timesteps)] for variant in snns},
    }
    elapsed = defaultdict(float)
    samples = 0
    variant_diffs = {
        (variant, timestep): new_diff_stats()
        for variant in snns
        if variant != "snn_dense"
        for timestep in range(1, timesteps + 1)
    }
    qann_diffs = {
        variant: new_diff_stats() for variant in snns
    }
    prediction_agreement = {
        (variant, timestep): {"samples": 0, "correct": 0}
        for variant in snns
        if variant != "snn_dense"
        for timestep in range(1, timesteps + 1)
    }

    execution_order = sorted(snns, key=lambda name: name != "snn_dense")
    for batch_index, (images, target) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        zero_images = torch.zeros_like(images)

        started = time.perf_counter()
        qann_logits = qann(images)
        correct1, correct5 = _correct_counts(qann_logits, target)
        elapsed["qann_dense"] += time.perf_counter() - started
        totals["qann_dense"][0][0] += correct1
        totals["qann_dense"][0][1] += correct5

        dense_logits = []
        dense_predictions = []
        for variant in execution_order:
            snn = snns[variant]
            started = time.perf_counter()
            snn.reset()
            accumulated = torch.zeros(
                (images.shape[0], 1000), device=device, dtype=images.dtype
            )
            for timestep in range(timesteps):
                accumulated = accumulated + snn.forward_step(
                    images, zero_images, timestep
                )
                correct1, correct5 = _correct_counts(accumulated, target)
                totals[variant][timestep][0] += correct1
                totals[variant][timestep][1] += correct5
                if variant == "snn_dense":
                    dense_predictions.append(
                        accumulated.argmax(dim=1).detach().clone()
                    )
                    if batch_index < check_batches:
                        dense_logits.append(accumulated.detach().clone())
                else:
                    if dense_predictions:
                        agreement = prediction_agreement[(variant, timestep + 1)]
                        agreement["samples"] += images.shape[0]
                        agreement["correct"] += int(
                            accumulated.argmax(dim=1)
                            .eq(dense_predictions[timestep])
                            .sum()
                        )
                    if batch_index < check_batches and dense_logits:
                        update_diff_stats(
                            variant_diffs[(variant, timestep + 1)],
                            accumulated,
                            dense_logits[timestep],
                        )
            if batch_index < check_batches:
                update_diff_stats(qann_diffs[variant], accumulated, qann_logits)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed[variant] += time.perf_counter() - started
            # Recurrent state is per request, not model state that needs to
            # survive into the next variant. Release it here so four B=8
            # variants do not retain four full state graphs simultaneously.
            snn.reset()
        samples += target.numel()
        print(
            f"ACCURACY samples={samples}/{len(loader.dataset)}",
            flush=True,
        )

    rows = []
    qann_correct1, qann_correct5 = totals["qann_dense"][0]
    rows.append(
        _accuracy_row(
            "qann_dense",
            "point",
            0,
            samples,
            qann_correct1,
            qann_correct5,
            elapsed["qann_dense"],
            weight_bits=weight_bits,
        )
    )
    for variant in snns:
        for timestep, (correct1, correct5) in enumerate(totals[variant], start=1):
            rows.append(
                _accuracy_row(
                    variant,
                    "curve",
                    timestep,
                    samples,
                    correct1,
                    correct5,
                    elapsed[variant],
                    weight_bits=weight_bits,
                )
            )

    check_results = {
        "dense_variant_present": "snn_dense" in snns,
        "comparisons_to_snn_dense": {
            f"{variant}:t{timestep}": finalize_diff_stats(stats, exactness_atol)
            for (variant, timestep), stats in variant_diffs.items()
        },
        "full_prediction_agreement_to_snn_dense": {
            f"{variant}:t{timestep}": {
                **counts,
                "agreement": (
                    100.0 * counts["correct"] / counts["samples"]
                    if counts["samples"]
                    else None
                ),
                "passed": bool(
                    counts["samples"] and counts["correct"] == counts["samples"]
                ),
            }
            for (variant, timestep), counts in prediction_agreement.items()
        },
        "final_timestep_comparisons_to_qann": {
            variant: finalize_diff_stats(stats, exactness_atol)
            for variant, stats in qann_diffs.items()
        },
    }
    return rows, check_results


def _correct_counts(logits: torch.Tensor, target: torch.Tensor):
    predictions = logits.topk(5, dim=1).indices
    matches = predictions.eq(target[:, None])
    return int(matches[:, :1].any(dim=1).sum()), int(matches.any(dim=1).sum())


def _accuracy_row(
    variant: str,
    point_kind: str,
    timestep: int,
    samples: int,
    correct1: int,
    correct5: int,
    elapsed_s: float,
    *,
    weight_bits: int = 5,
) -> dict:
    return {
        "variant": variant,
        "display_name": display_name(variant, weight_bits),
        "point_kind": point_kind,
        "timestep": timestep,
        "samples": samples,
        "correct1": correct1,
        "correct5": correct5,
        "top1_accuracy": 100.0 * correct1 / samples,
        "top5_accuracy": 100.0 * correct5 / samples,
        "eval_elapsed_s": elapsed_s,
    }


def preload_latency_cohort(
    evaluation,
    data_path: Path,
    count: int,
    seed: int,
    workers: int,
    device: torch.device,
):
    dataset, source_indices = evaluation.build_dataset(data_path, count, seed)
    loader = evaluation.make_loader(dataset, 1, min(workers, 2), device)
    cohort = []
    shared_zero_images = None
    for position, (images, target) in enumerate(loader):
        resident_images = images.to(device, non_blocking=True)
        if shared_zero_images is None:
            shared_zero_images = torch.zeros_like(resident_images)
        cohort.append(
            {
                "position": position,
                "image_id": source_indices[position],
                "images": resident_images,
                "zero_images": shared_zero_images,
                "target": int(target.item()),
            }
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return cohort, source_indices


@torch.inference_mode()
def timed_qann_once(qann, sample: dict, device: torch.device) -> dict:
    start_event = end_event = None
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
    wall_started = time.perf_counter_ns()
    if start_event is not None:
        start_event.record()
    logits = qann(sample["images"])
    prediction_tensor = logits.argmax(dim=1)
    if end_event is not None:
        end_event.record()
        torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
    cuda_ms = start_event.elapsed_time(end_event) if start_event is not None else None
    return {
        "wall_ms": wall_ms,
        "cuda_ms": cuda_ms,
        "prediction": int(prediction_tensor.item()),
    }


@torch.inference_mode()
def timed_snn_once(snn, sample: dict, horizon: int, device: torch.device) -> dict:
    start_event = end_event = None
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
    wall_started = time.perf_counter_ns()
    if start_event is not None:
        start_event.record()
    snn.reset()
    accumulated = torch.zeros(
        (sample["images"].shape[0], 1000),
        device=device,
        dtype=sample["images"].dtype,
    )
    for timestep in range(horizon):
        accumulated = accumulated + snn.forward_step(
            sample["images"], sample["zero_images"], timestep
        )
    prediction_tensor = accumulated.argmax(dim=1)
    if end_event is not None:
        end_event.record()
        torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
    cuda_ms = start_event.elapsed_time(end_event) if start_event is not None else None
    return {
        "wall_ms": wall_ms,
        "cuda_ms": cuda_ms,
        "prediction": int(prediction_tensor.item()),
    }


def activity_snapshot(snn: Optional[Any]) -> dict[str, int]:
    runtime = getattr(snn, "runtime", None) if snn is not None else None
    counters = getattr(runtime, "counters", {})
    if not isinstance(counters, Mapping):
        counters = {}
    return {
        field: int(counters.get(field, 0))
        for field in ACTIVITY_COUNTER_FIELDS
    }


def activity_delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict:
    return {
        field: int(after.get(field, 0)) - int(before.get(field, 0))
        for field in ACTIVITY_COUNTER_FIELDS
    }


@torch.inference_mode()
def benchmark_latency(
    qann,
    snns: Mapping[str, Any],
    cohort: Sequence[dict],
    timesteps: int,
    warmup: int,
    rounds: int,
    seed: int,
    device: torch.device,
) -> list[dict]:
    for warmup_index in range(warmup):
        sample = cohort[warmup_index % len(cohort)]
        timed_qann_once(qann, sample, device)
        for snn in snns.values():
            for horizon in range(1, timesteps + 1):
                timed_snn_once(snn, sample, horizon, device)
    for snn in snns.values():
        runtime = getattr(snn, "runtime", None)
        if runtime is not None and hasattr(runtime, "seal_native_caches"):
            runtime.seal_native_caches()

    rows = []
    for round_index in range(rounds):
        jobs = [
            ("qann_dense", 0, sample_index)
            for sample_index in range(len(cohort))
        ]
        jobs.extend(
            (variant, horizon, sample_index)
            for variant in snns
            for horizon in range(1, timesteps + 1)
            for sample_index in range(len(cohort))
        )
        random.Random(seed + 10_000 + round_index).shuffle(jobs)
        for order, (variant, horizon, sample_index) in enumerate(jobs):
            sample = cohort[sample_index]
            snn = None if variant == "qann_dense" else snns[variant]
            activity_before = activity_snapshot(snn)
            if variant == "qann_dense":
                result = timed_qann_once(qann, sample, device)
            else:
                result = timed_snn_once(snn, sample, horizon, device)
            activity = activity_delta(
                activity_before, activity_snapshot(snn)
            )
            rows.append(
                {
                    "round": round_index,
                    "order": order,
                    "image_position": sample["position"],
                    "image_id": sample["image_id"],
                    "target": sample["target"],
                    "variant": variant,
                    "timestep": horizon,
                    "wall_ms": result["wall_ms"],
                    "cuda_ms": result["cuda_ms"],
                    "prediction": result["prediction"],
                    "top1_correct": int(result["prediction"] == sample["target"]),
                    **activity,
                }
            )
        print(f"LATENCY round={round_index + 1}/{rounds}", flush=True)
    return rows


@torch.inference_mode()
def probe_native_sparse_tiles(
    snns: Mapping[str, Any], sample: dict, device: torch.device
) -> dict[str, dict]:
    """Collect one synchronizing model-input tile probe outside latency rows."""

    probes = {}
    for variant, snn in snns.items():
        runtime = getattr(snn, "runtime", None)
        metadata = getattr(runtime, "metadata", {})
        if not isinstance(metadata, Mapping):
            continue
        if not (
            get_bool(metadata, "native_packed_compute", default=False)
            and not get_bool(metadata, "native_stbif_pack", default=False)
            and get_bool(
                metadata,
                "uses_sparsity",
                "use_sparsity",
                "sparsity",
                default=False,
            )
            and hasattr(runtime, "set_collect_native_sparse_stats")
        ):
            continue

        policy = str(metadata.get("native_aw_sparse_policy") or "always")
        if policy == "never":
            continue
        probe_timestep = 6 if policy == "profiled_t7_t8" else 0

        snn.reset()
        for timestep in range(probe_timestep):
            snn.forward_step(sample["images"], sample["zero_images"], timestep)
        before = activity_snapshot(snn)
        runtime.set_collect_native_sparse_stats(True)
        try:
            snn.forward_step(
                sample["images"], sample["zero_images"], probe_timestep
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        finally:
            runtime.set_collect_native_sparse_stats(False)
            snn.reset()
        activity = activity_delta(before, activity_snapshot(snn))
        active = int(activity.get("native_sparse_active_tiles", 0))
        total = int(activity.get("native_sparse_total_tiles", 0))
        calls = int(activity.get("native_sparse_stats_calls", 0))
        probes[variant] = {
            "image_position": sample["position"],
            "image_id": sample["image_id"],
            "timestep": probe_timestep + 1,
            "active_tiles": active,
            "total_tiles": total,
            "active_fraction": active / total if total else None,
            "stats_calls": calls,
            "passed": bool(calls > 0 and total > 0 and 0 <= active <= total),
            "scope": "non-timed synchronizing evidence pass after latency",
        }
    return probes


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def latency_summary(rows: Sequence[dict]) -> dict[tuple[str, int], dict]:
    grouped = defaultdict(list)
    cuda_grouped = defaultdict(list)
    image_grouped = defaultdict(lambda: defaultdict(list))
    for row_index, row in enumerate(rows):
        key = (row["variant"], int(row["timestep"]))
        grouped[key].append(float(row["wall_ms"]))
        image_id = row.get("image_id", ("row", row_index))
        image_grouped[key][image_id].append(float(row["wall_ms"]))
        if row["cuda_ms"] is not None:
            cuda_grouped[key].append(float(row["cuda_ms"]))
    result = {}
    for key, values in grouped.items():
        mean = statistics.fmean(values)
        image_means = [
            statistics.fmean(image_values)
            for image_values in image_grouped[key].values()
        ]
        standard_error = (
            statistics.stdev(image_means) / math.sqrt(len(image_means))
            if len(image_means) > 1
            else 0.0
        )
        margin = 1.96 * standard_error
        cuda_values = cuda_grouped[key]
        result[key] = {
            "latency_samples": len(values),
            "latency_image_clusters": len(image_means),
            "avg_wall_time_ms": mean,
            "ci95_low_ms": mean - margin,
            "ci95_high_ms": mean + margin,
            "median_wall_time_ms": statistics.median(values),
            "p05_wall_time_ms": percentile(values, 0.05),
            "p95_wall_time_ms": percentile(values, 0.95),
            "min_wall_time_ms": min(values),
            "max_wall_time_ms": max(values),
            "avg_cuda_time_ms": (
                statistics.fmean(cuda_values) if cuda_values else None
            ),
            "ci95_method": "normal interval over per-image round means",
        }
    return result


def static_release_eligible(spec: Mapping[str, Any]) -> bool:
    return get_bool(spec, "release_eligible", default=False)


def validate_latency_backend_evidence(
    rows: Sequence[dict], specs: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["variant"]].append(row)

    evidence = {}
    for variant, variant_rows in grouped.items():
        spec = specs[variant]
        uses_sparsity = get_bool(
            spec, "uses_sparsity", "use_sparsity", "sparsity", default=False
        )
        uses_bitpack = get_bool(
            spec, "uses_bitpack", "use_bitpack", "bitpack", default=False
        )
        native_packed = get_bool(spec, "native_packed_compute", default=False)
        native_aa_mode = str(spec.get("native_aa_mode") or "disabled")
        native_aa = native_aa_mode != "disabled"
        native_stbif = get_bool(spec, "native_stbif_pack", default=False)
        native_qkv_stbif = get_bool(spec, "native_qkv_stbif", default=False)
        native_dyht_stbif = get_bool(
            spec, "native_dyht_stbif", default=False
        )
        native_aa_output_pack = get_bool(
            spec, "native_aa_output_pack", default=False
        )
        native_w4_fc1_stbif = get_bool(
            spec, "native_w4_fc1_stbif", default=False
        )
        native_w4_proj_residual_dyht_stbif = get_bool(
            spec,
            "native_w4_proj_residual_dyht_stbif",
            default=False,
        )
        failed = []
        for row in variant_rows:
            failures = []
            if variant == "qann_dense":
                if any(int(row.get(field, 0)) for field in ACTIVITY_COUNTER_FIELDS):
                    failures.append("unexpected_snn_runtime_activity")
            else:
                for field in ("linear_calls", "qk_calls", "av_calls", "spike_calls"):
                    if int(row.get(field, 0)) <= 0:
                        failures.append(f"missing_{field}")
                if native_packed:
                    sparse_aw_calls = int(
                        row.get("native_sparse_aw_linear_calls", 0)
                    )
                    dense_aw_calls = int(
                        row.get("native_dense_aw_linear_calls", 0)
                    )
                    policy_skips = int(row.get("native_sparse_policy_skips", 0))
                    if native_stbif:
                        policy = str(
                            spec.get("native_aw_sparse_policy") or "always"
                        )
                        horizon = int(row["timestep"])
                        expect_sparse_aw = policy == "always" or (
                            policy == "profiled_t7_t8" and horizon >= 7
                        )
                        signaware_calls = int(
                            row.get("native_stbif_signaware_consumer_calls", 0)
                        )
                        aw_policy_work = (
                            signaware_calls > 0 and sparse_aw_calls > 0
                            if expect_sparse_aw
                            else signaware_calls == 0
                            and sparse_aw_calls == 0
                            and dense_aw_calls > 0
                            and policy_skips > 0
                        )
                    else:
                        policy = str(
                            spec.get("native_aw_sparse_policy") or "always"
                        )
                        horizon = int(row["timestep"])
                        expect_sparse_aw = policy == "always" or (
                            policy == "profiled_t7_t8" and horizon >= 7
                        )
                        aw_policy_work = (
                            sparse_aw_calls > 0
                            if expect_sparse_aw
                            else sparse_aw_calls == 0
                            and dense_aw_calls > 0
                            and policy_skips > 0
                        )
                    sparse_work = (
                        aw_policy_work
                        and (
                            native_aa
                            or (
                                int(row.get("sparse_bmm_calls", 0)) > 0
                                and int(row.get("sparse_conversions", 0)) > 0
                                and int(row.get("sparse_dense_elements", 0)) > 0
                            )
                        )
                    )
                else:
                    sparse_work = (
                        int(row.get("sparse_linear_calls", 0)) > 0
                        and int(row.get("sparse_conversions", 0)) > 0
                        and int(row.get("sparse_dense_elements", 0)) > 0
                        and (
                            native_aa
                            or int(row.get("sparse_bmm_calls", 0)) > 0
                        )
                    )
                if uses_sparsity != sparse_work:
                    failures.append("sparse_backend_activity_mismatch")
                if native_packed:
                    if native_stbif:
                        fused_calls = int(row.get("native_stbif_calls", 0))
                        specialized_calls = sum(
                            int(row.get(field, 0))
                            for field in (
                                "native_dyht_stbif_calls",
                                "native_aa_output_pack_calls",
                                "native_w4_fc1_stbif_calls",
                                "native_w4_proj_residual_dyht_stbif_calls",
                            )
                        )
                        generic_producer_work = (
                            (
                                int(
                                    row.get(
                                        "native_stbif_producer_launches", 0
                                    )
                                )
                                == fused_calls
                                and int(
                                    row.get("native_stbif_cache_stores", 0)
                                )
                                == fused_calls
                                and int(
                                    row.get("native_stbif_cache_hits", 0)
                                )
                                == fused_calls
                                and int(
                                    row.get("native_stbif_dense_writes", 0)
                                )
                                == 0
                                and int(
                                    row.get(
                                        "native_stbif_dense_writes_elided", 0
                                    )
                                )
                                > 0
                                and int(
                                    row.get(
                                        "native_stbif_state_reset_calls", 0
                                    )
                                )
                                > 0
                            )
                            if fused_calls > 0
                            else (
                                int(
                                    row.get(
                                        "native_stbif_producer_launches", 0
                                    )
                                )
                                == 0
                                and int(
                                    row.get("native_stbif_cache_stores", 0)
                                )
                                == 0
                                and int(
                                    row.get("native_stbif_cache_hits", 0)
                                )
                                == 0
                                and int(
                                    row.get("native_stbif_dense_writes", 0)
                                )
                                == 0
                                and int(
                                    row.get(
                                        "native_stbif_dense_writes_elided", 0
                                    )
                                )
                                == 0
                            )
                        )
                        packed_work = (
                            fused_calls + specialized_calls > 0
                            and generic_producer_work
                            and int(row.get("native_stbif_cache_misses", 0)) == 0
                            and int(
                                row.get("native_stbif_coarse_metadata_calls", 0)
                            )
                            == 0
                            and int(
                                row.get("native_stbif_state_allocations", 0)
                            )
                            == 0
                            and int(
                                row.get("native_stbif_workspace_allocations", 0)
                            )
                            == 0
                            and int(row.get("native_stbif_allocated_bytes", 0))
                            == 0
                            and int(row.get("native_aw_linear_calls", 0)) > 0
                            and int(row.get("native_activation_pack_calls", 0))
                            > 0
                            and int(row.get("native_activation_packed_bytes", 0))
                            > 0
                            and int(row.get("native_weight_cache_hits", 0)) > 0
                            and int(row.get("native_dense_fallback_calls", 0)) > 0
                            and int(row.get("native_bitpack_boundary_calls", 0))
                            > 0
                            and int(row.get("bitpack_input_elements", 0)) > 0
                            and int(row.get("bitpack_bytes", 0)) > 0
                        )
                    else:
                        packed_work = (
                            int(row.get("native_aw_linear_calls", 0)) > 0
                            and int(row.get("native_activation_pack_calls", 0)) > 0
                            and int(row.get("native_activation_packed_bytes", 0)) > 0
                            and int(row.get("native_weight_cache_hits", 0)) > 0
                            and int(row.get("native_dense_fallback_calls", 0)) > 0
                            and int(row.get("native_bitpack_boundary_calls", 0)) > 0
                            and int(row.get("bitpack_input_elements", 0)) > 0
                            and int(row.get("bitpack_bytes", 0)) > 0
                        )
                    if int(row.get("native_weight_pack_calls", 0)) > 0:
                        failures.append("static_weight_pack_inside_timed_sample")
                    if int(row.get("native_weight_cache_misses", 0)) > 0:
                        failures.append("native_weight_cache_miss_inside_timed_sample")
                    if int(row.get("native_sparse_stats_calls", 0)) > 0:
                        failures.append(
                            "synchronizing_sparse_stats_inside_timed_sample"
                        )
                else:
                    packed_work = (
                        int(row.get("bitpack_roundtrips", 0)) > 0
                        and int(row.get("bitpack_input_elements", 0)) > 0
                        and int(row.get("bitpack_bytes", 0)) > 0
                    )
                if uses_bitpack != packed_work:
                    failures.append("bitpack_backend_activity_mismatch")

                native_stbif_fields = (
                    "native_stbif_calls",
                    "native_stbif_producer_launches",
                    "native_stbif_dense_writes",
                    "native_stbif_dense_writes_elided",
                    "native_stbif_fine_metadata_calls",
                    "native_stbif_coarse_metadata_calls",
                    "native_stbif_state_allocations",
                    "native_stbif_workspace_allocations",
                    "native_stbif_allocated_bytes",
                    "native_stbif_state_reset_calls",
                    "native_stbif_cache_stores",
                    "native_stbif_cache_hits",
                    "native_stbif_cache_misses",
                    "native_stbif_dense_consumer_calls",
                    "native_stbif_signaware_consumer_calls",
                )
                if native_stbif:
                    fine_calls = int(
                        row.get("native_stbif_fine_metadata_calls", 0)
                    )
                    signaware_calls = int(
                        row.get("native_stbif_signaware_consumer_calls", 0)
                    )
                    policy = str(spec.get("native_aw_sparse_policy") or "always")
                    horizon = int(row["timestep"])
                    expect_fine = uses_sparsity and (
                        policy == "always"
                        or (policy == "profiled_t7_t8" and horizon >= 7)
                    )
                    if expect_fine:
                        if fine_calls <= 0 or fine_calls != signaware_calls:
                            failures.append(
                                "native_stbif_fine_metadata_activity_mismatch"
                            )
                    elif fine_calls != 0 or signaware_calls != 0:
                        failures.append("unexpected_native_stbif_signaware_activity")
                elif any(
                    int(row.get(field, 0)) for field in native_stbif_fields
                ):
                    failures.append("unexpected_native_stbif_activity")

                native_aa_fields = (
                    "native_aa_calls",
                    "native_aa_cumulative_calls",
                    "native_aa_incremental_calls",
                    "native_aa_imma_calls",
                    "native_aa_code_input_calls",
                    "native_aa_t1_calls",
                    "native_aa_state_reset_calls",
                    "native_aa_state_allocations",
                    "native_aa_state_allocated_bytes",
                    "native_aa_cache_hits",
                    "native_aa_cache_misses",
                    "native_aa_output_workspace_allocations",
                    "native_aa_output_workspace_allocated_bytes",
                    "native_aa_fused_scale_restore_calls",
                    "native_aa_fused_scale_restore_elements",
                    "native_aa_qk_products",
                    "native_aa_av_products",
                    "native_aa_zero_terms_skipped",
                    "native_aa_frame_cast_elements",
                    "native_aa_scale_restore_elements",
                    "native_aa_validation_calls",
                    "native_aa_preupdated_qkv_calls",
                    "native_aa_qkv_state_update_launches_elided",
                )
                if native_aa:
                    active_mode_field = f"native_aa_{native_aa_mode}_calls"
                    required_positive = (
                        "native_aa_calls",
                        active_mode_field,
                        "native_aa_code_input_calls",
                        "native_aa_t1_calls",
                        "native_aa_state_reset_calls",
                        "native_aa_cache_hits",
                        "native_aa_qk_products",
                        "native_aa_av_products",
                        "native_aa_zero_terms_skipped",
                        "native_aa_scale_restore_elements",
                    )
                    invalid_mode = native_aa_mode not in (
                        "cumulative",
                        "incremental",
                        "imma",
                    )
                    missing_work = any(
                        int(row.get(field, 0)) <= 0
                        for field in required_positive
                    )
                    wrong_mode_work = any(
                        int(row.get(f"native_aa_{mode}_calls", 0)) != 0
                        for mode in ("cumulative", "incremental", "imma")
                        if mode != native_aa_mode
                    )
                    if invalid_mode or missing_work or wrong_mode_work:
                        failures.append("native_aa_backend_activity_mismatch")
                    if int(row.get("native_aa_validation_calls", 0)) != 0:
                        failures.append(
                            "synchronizing_native_aa_validation_inside_timed_sample"
                        )
                    if (
                        int(row.get("native_aa_state_allocations", 0)) != 0
                        or int(row.get("native_aa_state_allocated_bytes", 0)) != 0
                        or int(row.get("native_aa_output_workspace_allocations", 0))
                        != 0
                        or int(
                            row.get("native_aa_output_workspace_allocated_bytes", 0)
                        )
                        != 0
                    ):
                        failures.append(
                            "native_aa_state_allocation_inside_timed_sample"
                        )
                    if int(row.get("native_aa_cache_misses", 0)) != 0:
                        failures.append("native_aa_cache_miss_inside_timed_sample")
                    frame_cast_elements = int(
                        row.get("native_aa_frame_cast_elements", 0)
                    )
                    if native_qkv_stbif:
                        if frame_cast_elements != 0:
                            failures.append("unexpected_native_qkv_float_cast")
                    elif frame_cast_elements <= 0:
                        failures.append("missing_native_aa_float_cast")
                    fused_calls = int(
                        row.get("native_aa_fused_scale_restore_calls", 0)
                    )
                    fused_elements = int(
                        row.get("native_aa_fused_scale_restore_elements", 0)
                    )
                    if native_aa_mode == "imma":
                        if (
                            fused_calls != int(row.get("native_aa_calls", 0))
                            or fused_elements
                            != int(row.get("native_aa_scale_restore_elements", 0))
                        ):
                            failures.append("imma_fused_scale_restore_mismatch")
                    elif fused_calls != 0 or fused_elements != 0:
                        failures.append("unexpected_fused_scale_restore_activity")
                elif any(int(row.get(field, 0)) for field in native_aa_fields):
                    failures.append("unexpected_native_aa_activity")

                native_qkv_fields = (
                    "native_qkv_stbif_calls",
                    "native_qkv_stbif_producer_launches",
                    "native_qkv_stbif_state_reset_calls",
                    "native_qkv_stbif_state_allocations",
                    "native_qkv_stbif_workspace_allocations",
                    "native_qkv_stbif_allocated_bytes",
                    "native_qkv_stbif_cache_hits",
                    "native_qkv_stbif_cache_misses",
                    "native_qkv_stbif_code_elements",
                    "native_qkv_stbif_python_neuron_bypasses",
                )
                if native_qkv_stbif:
                    calls = int(row.get("native_qkv_stbif_calls", 0))
                    qkv_work = (
                        calls > 0
                        and int(row.get("native_qkv_stbif_producer_launches", 0))
                        == calls
                        and int(row.get("native_qkv_stbif_state_reset_calls", 0)) > 0
                        and int(row.get("native_qkv_stbif_cache_hits", 0)) > 0
                        and int(row.get("native_qkv_stbif_cache_misses", 0)) == 0
                        and int(row.get("native_qkv_stbif_code_elements", 0)) > 0
                        and int(
                            row.get("native_qkv_stbif_python_neuron_bypasses", 0)
                        )
                        == 3 * calls
                        and int(row.get("native_qkv_stbif_state_allocations", 0)) == 0
                        and int(row.get("native_qkv_stbif_workspace_allocations", 0))
                        == 0
                        and int(row.get("native_qkv_stbif_allocated_bytes", 0)) == 0
                    )
                    if not qkv_work:
                        failures.append("native_qkv_stbif_activity_mismatch")
                elif any(int(row.get(field, 0)) for field in native_qkv_fields):
                    failures.append("unexpected_native_qkv_stbif_activity")

                fused_activity_contracts = (
                    (
                        "native_dyht_stbif",
                        native_dyht_stbif,
                        (
                            "native_dyht_stbif_calls",
                            "native_dyht_stbif_state_allocations",
                            "native_dyht_stbif_workspace_allocations",
                            "native_dyht_stbif_cache_hits",
                            "native_dyht_stbif_cache_misses",
                            "native_dyht_stbif_allocated_bytes",
                            "native_dyht_baseline_launches_subsumed",
                        ),
                        (
                            "native_dyht_stbif_calls",
                            "native_dyht_stbif_cache_hits",
                            "native_dyht_baseline_launches_subsumed",
                        ),
                        (
                            "native_dyht_stbif_state_allocations",
                            "native_dyht_stbif_workspace_allocations",
                            "native_dyht_stbif_cache_misses",
                            "native_dyht_stbif_allocated_bytes",
                        ),
                    ),
                    (
                        "native_aa_output_pack",
                        native_aa_output_pack,
                        (
                            "native_aa_output_pack_calls",
                            "native_aa_output_pack_state_allocations",
                            "native_aa_output_pack_workspace_allocations",
                            "native_aa_output_pack_allocated_bytes",
                            "native_aa_output_pack_cache_hits",
                            "native_aa_output_pack_cache_misses",
                            "native_aa_output_pack_generic_launches_elided",
                            "native_aa_output_pack_dense_writes_elided",
                        ),
                        (
                            "native_aa_output_pack_calls",
                            "native_aa_output_pack_cache_hits",
                            "native_aa_output_pack_generic_launches_elided",
                            "native_aa_output_pack_dense_writes_elided",
                        ),
                        (
                            "native_aa_output_pack_state_allocations",
                            "native_aa_output_pack_workspace_allocations",
                            "native_aa_output_pack_allocated_bytes",
                            "native_aa_output_pack_cache_misses",
                        ),
                    ),
                    (
                        "native_w4_fc1_stbif",
                        native_w4_fc1_stbif,
                        (
                            "native_w4_fc1_stbif_calls",
                            "native_w4_fc1_stbif_state_allocations",
                            "native_w4_fc1_stbif_workspace_allocations",
                            "native_w4_fc1_stbif_allocated_bytes",
                            "native_w4_fc1_stbif_cache_hits",
                            "native_w4_fc1_stbif_cache_misses",
                            "native_w4_fc1_stbif_generic_launches_elided",
                            "native_w4_fc1_stbif_dense_writes_elided",
                        ),
                        (
                            "native_w4_fc1_stbif_calls",
                            "native_w4_fc1_stbif_cache_hits",
                            "native_w4_fc1_stbif_generic_launches_elided",
                            "native_w4_fc1_stbif_dense_writes_elided",
                        ),
                        (
                            "native_w4_fc1_stbif_state_allocations",
                            "native_w4_fc1_stbif_workspace_allocations",
                            "native_w4_fc1_stbif_allocated_bytes",
                            "native_w4_fc1_stbif_cache_misses",
                        ),
                    ),
                    (
                        "native_w4_proj_residual_dyht_stbif",
                        native_w4_proj_residual_dyht_stbif,
                        (
                            "native_w4_proj_residual_dyht_stbif_calls",
                            "native_w4_proj_residual_dyht_stbif_state_allocations",
                            "native_w4_proj_residual_dyht_stbif_workspace_allocations",
                            "native_w4_proj_residual_dyht_stbif_allocated_bytes",
                            "native_w4_proj_residual_dyht_stbif_cache_hits",
                            "native_w4_proj_residual_dyht_stbif_cache_misses",
                            "native_w4_proj_residual_dyht_stbif_baseline_launches_subsumed",
                            "native_w4_proj_residual_dyht_stbif_generic_launches_elided",
                            "native_w4_proj_residual_dyht_stbif_projection_dense_writes_elided",
                            "native_w4_proj_residual_dyht_stbif_residual_dense_writes",
                        ),
                        (
                            "native_w4_proj_residual_dyht_stbif_calls",
                            "native_w4_proj_residual_dyht_stbif_cache_hits",
                            "native_w4_proj_residual_dyht_stbif_baseline_launches_subsumed",
                            "native_w4_proj_residual_dyht_stbif_generic_launches_elided",
                            "native_w4_proj_residual_dyht_stbif_projection_dense_writes_elided",
                            "native_w4_proj_residual_dyht_stbif_residual_dense_writes",
                        ),
                        (
                            "native_w4_proj_residual_dyht_stbif_state_allocations",
                            "native_w4_proj_residual_dyht_stbif_workspace_allocations",
                            "native_w4_proj_residual_dyht_stbif_allocated_bytes",
                            "native_w4_proj_residual_dyht_stbif_cache_misses",
                        ),
                    ),
                )
                for (
                    contract_name,
                    enabled,
                    contract_fields,
                    required_positive,
                    required_zero,
                ) in fused_activity_contracts:
                    if enabled:
                        valid = all(
                            int(row.get(field, 0)) > 0
                            for field in required_positive
                        ) and all(
                            int(row.get(field, 0)) == 0
                            for field in required_zero
                        )
                        if not valid:
                            failures.append(
                                f"{contract_name}_activity_mismatch"
                            )
                    elif any(
                        int(row.get(field, 0)) for field in contract_fields
                    ):
                        failures.append(
                            f"unexpected_{contract_name}_activity"
                        )
            if failures:
                failed.append(
                    {
                        "round": row.get("round"),
                        "image_id": row.get("image_id"),
                        "timestep": row["timestep"],
                        "failures": failures,
                    }
                )
        evidence[variant] = {
            "passed": not failed,
            "samples": len(variant_rows),
            "failed_samples": failed,
            "scope": "every measured fixed-horizon latency sample",
        }
    return evidence


def make_frontier(
    accuracy_rows: Sequence[dict],
    timing_rows: Sequence[dict],
    specs: Mapping[str, dict],
    accuracy_checks: dict,
    backend_evidence: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> list[dict]:
    timing = latency_summary(timing_rows)
    comparisons = accuracy_checks["comparisons_to_snn_dense"]
    prediction_comparisons = accuracy_checks.get(
        "full_prediction_agreement_to_snn_dense", {}
    )
    frontier = []
    for accuracy in accuracy_rows:
        variant = accuracy["variant"]
        timestep = int(accuracy["timestep"])
        spec = specs[variant]
        semantic_pass = True
        if variant not in ("qann_dense", "snn_dense"):
            comparison = comparisons.get(f"{variant}:t{timestep}")
            semantic_pass = bool(comparison and comparison["passed"])
            prediction_comparison = prediction_comparisons.get(
                f"{variant}:t{timestep}"
            )
            if prediction_comparison is not None:
                semantic_pass = semantic_pass and bool(
                    prediction_comparison["passed"]
                )
        evidence_pass = (
            bool(backend_evidence[variant]["passed"])
            if backend_evidence is not None and variant in backend_evidence
            else backend_evidence is None
        )
        eligible = (
            static_release_eligible(spec) and semantic_pass and evidence_pass
        )
        row = {
            **accuracy,
            **timing[(variant, timestep)],
            "uses_sparsity": get_bool(
                spec,
                "uses_sparsity",
                "use_sparsity",
                "sparsity",
                default=False,
            ),
            "uses_bitpack": get_bool(
                spec,
                "uses_bitpack",
                "use_bitpack",
                "bitpack",
                default=False,
            ),
            "native_packed_compute": get_bool(
                spec, "native_packed_compute", default=False
            ),
            "semantic_check_passed": semantic_pass,
            "backend_evidence_passed": evidence_pass,
            "release_eligible": eligible,
            "backend": spec.get("backend", spec.get("description", "unknown")),
        }
        frontier.append(row)
    return frontier


def environment(evaluation, device: torch.device) -> dict:
    result = evaluation.environment_manifest(device)
    result.update(
        {
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "git_revision": git_revision(),
            "cudnn_version": torch.backends.cudnn.version(),
            "nvidia_smi_start_snapshot": nvidia_smi_snapshot(),
        }
    )
    return result


def main() -> None:
    args = parse_args()
    validate_args(args)
    evaluation = load_eval_api()
    deploy_runtime_class, variant_specs, get_variant_spec = load_runtime_api()

    data_path = Path(args.data).expanduser().resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(data_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)

    backend_tag = args.bitpack_backend.replace("_", "-")
    aa_tag = args.native_aa_mode.replace("_", "-")
    stbif_tag = "stbif-pack" if args.native_stbif_pack else "stbif-pytorch"
    qkv_tag = "qkv-native" if args.native_qkv_stbif else "qkv-pytorch"
    fusion_tags = [
        tag
        for enabled, tag in (
            (args.native_dyht_stbif, "dyht"),
            (args.native_aa_output_pack, "aa-out"),
            (args.native_w4_fc1_stbif, "fc1"),
            (
                args.native_w4_proj_residual_dyht_stbif,
                "proj-residual",
            ),
        )
        if enabled
    ]
    fusion_tag = "fused-" + ("-".join(fusion_tags) if fusion_tags else "none")
    run_name = (
        time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        + f"-w{args.weight_bits}-{backend_tag}-aa-{aa_tag}-{stbif_tag}-"
        + f"{qkv_tag}-{fusion_tag}-deploy-frontier"
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (REPO_DIR / "results" / "deploy_frontier" / run_name).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    qann, checkpoint_info = load_quantized_qann(args, evaluation, output_dir)
    specs = {
        "qann_dense": {
            "name": "qann_dense",
            "uses_sparsity": False,
            "uses_bitpack": False,
            "native_packed_compute": False,
            "release_eligible": True,
            "backend": f"dense PyTorch W{args.weight_bits}-dequant QANN reference",
        }
    }
    for variant in args.variants:
        spec = get_variant_spec(variant)
        specs[variant] = spec_dict(spec)
        if variant in variant_specs and not specs[variant]:
            specs[variant] = spec_dict(variant_specs[variant])

    runtime_objects, snns = construct_models(
        qann, args, evaluation, deploy_runtime_class, device
    )
    for variant, runtime in runtime_objects.items():
        metadata = getattr(runtime, "metadata", None)
        if isinstance(metadata, Mapping):
            specs[variant].update(jsonable(metadata))
        specs[variant].update(
            {
                "activation_contract": "A2_ternary_signed",
                "observable_state_transitions_per_step": 1,
                "temporal_merge": False,
                "future_input": False,
            }
        )
    accuracy_dataset, accuracy_indices = evaluation.build_dataset(
        data_path, args.accuracy_limit, args.seed
    )
    accuracy_loader = evaluation.make_loader(
        accuracy_dataset,
        args.accuracy_batch_size,
        args.workers,
        device,
    )
    env = environment(evaluation, device)
    manifest = {
        "schema_version": 1,
        "run_name": run_name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "implementation": implementation_provenance(),
        "checkpoint": checkpoint_info,
        "variants": specs,
        "backend_selection": {
            "bitpack_backend": args.bitpack_backend,
            "native_aw_sparse_policy": args.native_aw_sparse_policy,
            "native_aa_mode": args.native_aa_mode,
            "native_stbif_pack": args.native_stbif_pack,
            "native_qkv_stbif": args.native_qkv_stbif,
            "native_dyht_stbif": args.native_dyht_stbif,
            "native_aa_output_pack": args.native_aa_output_pack,
            "native_w4_fc1_stbif": args.native_w4_fc1_stbif,
            "native_w4_proj_residual_dyht_stbif": (
                args.native_w4_proj_residual_dyht_stbif
            ),
            "validate_native_inputs": args.validate_native_inputs,
            "native_scope": (
                f"W{args.weight_bits} Transformer block Linear operators"
                if args.bitpack_backend
                in ("native_w4a2", "native_w5a2", "native_w5a1")
                else None
            ),
        },
        "conversion": {
            "timesteps": args.timesteps,
            "realization_steps": args.realization_steps,
            "encoding": args.encoding,
            "readout": "cumulative_delta_logits",
            "activation_contract": "A2_ternary_signed",
            "timestep_execution": "strict_sequential",
            "observable_state_transitions_per_step": 1,
            "temporal_merge": False,
            "future_input": False,
        },
        "accuracy_dataset": {
            "path": str(data_path),
            "samples": len(accuracy_dataset),
            "selection": "full" if args.accuracy_limit == 0 else "stratified",
            "seed": args.seed,
            "selected_indices_sha256": hash_indices(accuracy_indices),
        },
        "latency_protocol": {
            "metric": "arithmetic mean fixed-horizon wall time",
            "batch_size": 1,
            "rounds": args.latency_rounds,
            "warmup": args.latency_warmup,
            "images": args.latency_images,
            "included": [
                "model reset",
                "dynamic sparse metadata and activation bit packing",
                "native BMMA launches and packed-output scaling when selected",
                "native AA frame casts, state updates, and scale restoration when selected",
                "all timestep launches and state updates",
                "cumulative-logit readout and device argmax",
                "device synchronization",
            ],
            "excluded": [
                "image decode and preprocessing",
                "host-to-device input transfer",
                "model construction and static weight preparation",
                f"offline W{args.weight_bits} weight bit-plane packing",
            ],
            "ordering": "deterministically shuffled variant/horizon/image jobs per round",
            "timestep_execution": "strict_sequential",
            "observable_state_transitions_per_step": 1,
            "temporal_merge": False,
            "future_input": False,
        },
        "environment_file": "environment.json",
    }
    write_json(output_dir / "environment.json", env)
    write_json(output_dir / "manifest.json", manifest)

    accuracy_rows, accuracy_checks = evaluate_accuracy(
        qann,
        snns,
        accuracy_loader,
        device,
        args.timesteps,
        args.check_batches,
        args.exactness_atol,
        args.weight_bits,
    )
    write_csv(
        output_dir / "accuracy_counts.csv",
        accuracy_rows,
        (
            "variant",
            "display_name",
            "point_kind",
            "timestep",
            "samples",
            "correct1",
            "correct5",
            "top1_accuracy",
            "top5_accuracy",
            "eval_elapsed_s",
        ),
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    cohort, latency_indices = preload_latency_cohort(
        evaluation,
        data_path,
        args.latency_images,
        args.seed + 1,
        args.workers,
        device,
    )
    manifest["latency_dataset"] = {
        "path": str(data_path),
        "samples": len(cohort),
        "selection": "stratified",
        "seed": args.seed + 1,
        "selected_indices_sha256": hash_indices(latency_indices),
        "input_residency": str(device),
    }
    write_json(output_dir / "manifest.json", manifest)
    timing_rows = benchmark_latency(
        qann,
        snns,
        cohort,
        args.timesteps,
        args.latency_warmup,
        args.latency_rounds,
        args.seed,
        device,
    )
    native_sparse_tile_probes = probe_native_sparse_tiles(
        snns, cohort[0], device
    )
    manifest["native_sparse_tile_probes"] = native_sparse_tile_probes
    write_json(output_dir / "manifest.json", manifest)
    env["nvidia_smi_end_snapshot"] = nvidia_smi_snapshot()
    write_json(output_dir / "environment.json", env)
    write_csv(
        output_dir / "latency_samples.csv",
        timing_rows,
        (
            "round",
            "order",
            "image_position",
            "image_id",
            "target",
            "variant",
            "timestep",
            "wall_ms",
            "cuda_ms",
            "prediction",
            "top1_correct",
            *ACTIVITY_COUNTER_FIELDS,
        ),
    )

    timing_summary_map = latency_summary(timing_rows)
    timing_summary_rows = [
        {
            "variant": variant,
            "display_name": display_name(variant, args.weight_bits),
            "point_kind": "point" if variant == "qann_dense" else "curve",
            "timestep": timestep,
            **values,
        }
        for (variant, timestep), values in sorted(
            timing_summary_map.items(),
            key=lambda item: (
                0 if item[0][0] == "qann_dense" else 1,
                item[0][0],
                item[0][1],
            ),
        )
    ]
    write_csv(
        output_dir / "latency_summary.csv",
        timing_summary_rows,
        (
            "variant",
            "display_name",
            "point_kind",
            "timestep",
            "latency_samples",
            "latency_image_clusters",
            "avg_wall_time_ms",
            "ci95_low_ms",
            "ci95_high_ms",
            "median_wall_time_ms",
            "p05_wall_time_ms",
            "p95_wall_time_ms",
            "min_wall_time_ms",
            "max_wall_time_ms",
            "avg_cuda_time_ms",
            "ci95_method",
        ),
    )

    backend_evidence = validate_latency_backend_evidence(timing_rows, specs)
    for variant, probe in native_sparse_tile_probes.items():
        if variant not in backend_evidence:
            continue
        backend_evidence[variant]["native_sparse_tile_probe"] = probe
        if not probe["passed"]:
            backend_evidence[variant]["passed"] = False
            backend_evidence[variant]["failed_samples"].append(
                {
                    "round": None,
                    "image_id": probe["image_id"],
                    "timestep": probe["timestep"],
                    "failures": ["native_sparse_tile_probe_failed"],
                }
            )
    frontier = make_frontier(
        accuracy_rows,
        timing_rows,
        specs,
        accuracy_checks,
        backend_evidence=backend_evidence,
    )
    frontier_fields = (
        "variant",
        "display_name",
        "point_kind",
        "timestep",
        "samples",
        "correct1",
        "correct5",
        "top1_accuracy",
        "top5_accuracy",
        "latency_samples",
        "latency_image_clusters",
        "avg_wall_time_ms",
        "ci95_low_ms",
        "ci95_high_ms",
        "median_wall_time_ms",
        "p05_wall_time_ms",
        "p95_wall_time_ms",
        "min_wall_time_ms",
        "max_wall_time_ms",
        "avg_cuda_time_ms",
        "ci95_method",
        "uses_sparsity",
        "uses_bitpack",
        "native_packed_compute",
        "semantic_check_passed",
        "backend_evidence_passed",
        "release_eligible",
        "backend",
    )
    write_csv(output_dir / "frontier.csv", frontier, frontier_fields)

    expected_points = 1 + len(args.variants) * args.timesteps
    comparison_results = accuracy_checks["comparisons_to_snn_dense"]
    prediction_comparison_results = accuracy_checks[
        "full_prediction_agreement_to_snn_dense"
    ]
    failed_semantic_checks = sorted(
        {
            key
            for key, value in comparison_results.items()
            if not value["passed"]
        }
        | {
            key
            for key, value in prediction_comparison_results.items()
            if not value["passed"]
        }
    )
    backend_snapshots = {
        variant: runtime_snapshot(runtime)
        for variant, runtime in runtime_objects.items()
    }
    failed_backend_evidence = sorted(
        variant
        for variant, result in backend_evidence.items()
        if not result["passed"]
    )
    checks = {
        **accuracy_checks,
        "frontier_point_count": {
            "expected": expected_points,
            "actual": len(frontier),
            "passed": len(frontier) == expected_points,
        },
        "accuracy_sample_count": {
            "expected": len(accuracy_dataset),
            "values": sorted({row["samples"] for row in accuracy_rows}),
            "passed": {row["samples"] for row in accuracy_rows}
            == {len(accuracy_dataset)},
        },
        "latency_sample_count": {
            "expected_rows": args.latency_rounds
            * len(cohort)
            * (1 + len(args.variants) * args.timesteps),
            "actual_rows": len(timing_rows),
            "passed": len(timing_rows)
            == args.latency_rounds
            * len(cohort)
            * (1 + len(args.variants) * args.timesteps),
        },
        "failed_semantic_checks": failed_semantic_checks,
        "failed_backend_evidence": failed_backend_evidence,
        "latency_backend_evidence": backend_evidence,
        "native_sparse_tile_probes": native_sparse_tile_probes,
        "runtime_backend_snapshots": backend_snapshots,
        "release_eligible_points": sum(
            bool(row["release_eligible"]) for row in frontier
        ),
    }
    write_json(output_dir / "checks.json", checks)
    summary = {
        "manifest": manifest,
        "artifacts": {
            "environment": "environment.json",
            "accuracy_counts": "accuracy_counts.csv",
            "latency_samples": "latency_samples.csv",
            "latency_summary": "latency_summary.csv",
            "frontier": "frontier.csv",
            "checks": "checks.json",
        },
        "frontier": frontier,
        "checks": checks,
    }
    write_json(output_dir / "summary.json", summary)

    if args.strict_checks and (failed_semantic_checks or failed_backend_evidence):
        raise RuntimeError(
            "strict checks failed: "
            + "; ".join(
                part
                for part in (
                    "semantic=" + ",".join(failed_semantic_checks)
                    if failed_semantic_checks
                    else "",
                    "backend=" + ",".join(failed_backend_evidence)
                    if failed_backend_evidence
                    else "",
                )
                if part
            )
        )
    print(f"ARTIFACT_DIR {output_dir}", flush=True)


if __name__ == "__main__":
    main()
