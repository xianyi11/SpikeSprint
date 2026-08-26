#!/usr/bin/env python3
"""Validate and atomically publish the canonical deploy-frontier best run.

The default destination is ``results/deploy_frontier/newest/best``. Candidate
runs are comparable only when checkpoint, accuracy/latency cohorts, and
inference protocols are identical. The default score lexicographically
minimizes the primary ``snn_sparse_bitpack`` T4, T3, T2, T1 wall-time vector,
then the ``snn_bitpack`` vector, and finally prefers the newest ``created_utc``.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import stat
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
DEFAULT_OUTPUT_DIR = (
    REPO_DIR / "results" / "deploy_frontier" / "newest" / "best"
)
DEFAULT_DISCOVERY_ROOT = REPO_DIR / "results" / "deploy_frontier"
CANONICAL_CHECKPOINT_SHA256 = (
    "3a8d6be9b86eadf73f28da33d2d92127bb33f2812e454169c882fb0c33eb1185"
)
CANONICAL_SOURCE_CHECKPOINT_SHA256 = (
    "792e45dfb6d065cac46f1de65299167ee6a81918c420caa6352905ce5cada164"
)
CANONICAL_ACCURACY_INDICES_SHA256 = (
    "7f54e39fd0f2a668d5a8292a8d72bb59128a18c1d4f72de2c780e15c9fe13700"
)
CANONICAL_LATENCY_INDICES_SHA256 = (
    "0cf4211a8248974669c2fdbc154e0cd4aaf0e08132e07dd495d02f19441b95e4"
)

CORE_FILES = (
    "frontier.csv",
    "manifest.json",
    "checks.json",
    "summary.json",
    "environment.json",
    "accuracy_counts.csv",
    "latency_samples.csv",
    "latency_summary.csv",
)
QANN_VARIANT = "qann_dense"
SNN_VARIANTS = (
    "snn_dense",
    "snn_sparse",
    "snn_bitpack",
    "snn_sparse_bitpack",
)
ALL_VARIANTS = (QANN_VARIANT, *SNN_VARIANTS)
VARIANT_FEATURES = {
    "qann_dense": (False, False),
    "snn_dense": (False, False),
    "snn_sparse": (True, False),
    "snn_bitpack": (False, True),
    "snn_sparse_bitpack": (True, True),
}
FRONTIER_COLUMNS = {
    "variant",
    "timestep",
    "samples",
    "correct1",
    "correct5",
    "latency_samples",
    "latency_image_clusters",
    "top1_accuracy",
    "top5_accuracy",
    "avg_wall_time_ms",
    "uses_sparsity",
    "uses_bitpack",
    "native_packed_compute",
    "semantic_check_passed",
    "backend_evidence_passed",
    "release_eligible",
    "backend",
}
HEX_DIGITS = frozenset("0123456789abcdef")
RESERVED_PUBLICATION_PATHS = {"BEST.json", "README.md"}
DIAGNOSTIC_GATES = (
    "transport_is_bit_exact",
    "native_fused_is_direct_bit_exact",
    "native_integer_planes_are_exact",
    "same_input_stbif_is_exact_at_first_boundary",
)
SPARSE_DIAGNOSTIC_GATES = (
    "coverage_is_exactly_snn_sparse_t1_through_t8",
    "divergence_is_fp32_reduction_order_not_dropped_work",
    "first_strict_threshold_flip_located",
    "first_strict_threshold_values_consistent",
    "implementation_source_stable_during_run",
    "native_attention_same_input_exact",
    "operator_matches_dense_within_fp32_tolerance",
    "python_stbif_actual_kernel_replay_exact",
    "same_input_stbif_exact_at_first_boundary",
    "sparse_structure_lossless",
)


class ContractError(ValueError):
    """Raised when a run or publication violates the canonical contract."""


@dataclass(frozen=True)
class DiagnosticEvidence:
    name: str
    path: Path
    sha256: str
    coverage: tuple[str, ...]
    plot_path: Path | None
    plot_sha256: str | None


@dataclass(frozen=True)
class ValidatedRun:
    path: Path
    manifest: dict[str, Any]
    checks: dict[str, Any]
    summary: dict[str, Any]
    environment: dict[str, Any]
    frontier_rows: tuple[dict[str, Any], ...]
    source_files: dict[str, dict[str, Any]]
    diagnostics: tuple[DiagnosticEvidence, ...]
    comparison_group: dict[str, Any]
    comparison_group_sha256: str
    wall_time_vector_ms: tuple[float, float, float, float]
    bitpack_wall_time_vector_ms: tuple[float, float, float, float]
    created_utc: str
    created_timestamp: float
    publication_status: str

    @property
    def rank_key(self) -> tuple[Any, ...]:
        return (
            *self.wall_time_vector_ms,
            *self.bitpack_wall_time_vector_ms,
            -self.created_timestamp,
            str(self.path),
        )


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("ascii")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in HEX_DIGITS for character in value)
    )


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{label} must be a JSON object")
    return value


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{label} must be a JSON boolean")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{label} must be a positive integer")
    return value


def _parse_csv_bool(value: str, label: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ContractError(f"{label} must be True or False, got {value!r}")


def _parse_positive_float(value: str, label: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ContractError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ContractError(f"{label} must be finite and positive")
    return parsed


def _parse_nonnegative_float(value: str, label: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ContractError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ContractError(f"{label} must be finite and nonnegative")
    return parsed


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read valid {label}: {path}: {error}") from error
    return _require_mapping(value, label)


def _parse_created_utc(value: Any) -> tuple[str, float]:
    if not isinstance(value, str):
        raise ContractError("manifest.created_utc must be a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"invalid manifest.created_utc: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ContractError("manifest.created_utc must include the UTC timezone")
    return value, parsed.timestamp()


def _iter_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ContractError(f"run directories may not contain symlinks: {relative}")
        if path.is_file():
            if relative.as_posix() in RESERVED_PUBLICATION_PATHS:
                raise ContractError(f"source uses reserved publication path: {relative}")
            if relative.parts and relative.parts[0] == "diagnostics":
                raise ContractError("source uses reserved publication directory: diagnostics")
            files.append(path)
    return files


def _file_manifest(root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in _iter_source_files(root):
        relative = path.relative_to(root).as_posix()
        result[relative] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return result


def _reject_smoke_or_aborted(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    aborted = [path for path in run_dir.rglob("ABORTED.md") if path.is_file()]
    if aborted:
        raise ContractError(f"ABORTED run is not publishable: {aborted[0]}")
    smoke_text = " ".join(
        str(value)
        for value in (
            run_dir.name,
            manifest.get("run_name", ""),
            manifest.get("command", ""),
        )
    ).lower()
    if "smoke" in smoke_text:
        raise ContractError("smoke runs are not publishable")


def _validate_cohort(
    manifest: Mapping[str, Any], name: str
) -> dict[str, Any]:
    cohort = _require_mapping(manifest.get(name), f"manifest.{name}")
    samples = _require_positive_int(cohort.get("samples"), f"manifest.{name}.samples")
    if name == "accuracy_dataset" and samples < 1000:
        raise ContractError("formal accuracy cohort requires at least 1000 samples")
    if name == "latency_dataset" and samples < 3:
        raise ContractError("formal latency cohort requires at least 3 images")
    digest = cohort.get("selected_indices_sha256")
    if not _is_sha256(digest):
        raise ContractError(
            f"manifest.{name}.selected_indices_sha256 must be lowercase SHA256"
        )
    selection = cohort.get("selection")
    if not isinstance(selection, str) or not selection:
        raise ContractError(f"manifest.{name}.selection must be nonempty")
    seed = cohort.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError(f"manifest.{name}.seed must be an integer")
    path = cohort.get("path")
    if not isinstance(path, str) or not path:
        raise ContractError(f"manifest.{name}.path must be nonempty")
    result = {
        "path": path,
        "samples": samples,
        "seed": seed,
        "selection": selection,
        "selected_indices_sha256": digest,
    }
    if name == "latency_dataset":
        residency = cohort.get("input_residency")
        if not isinstance(residency, str) or not residency:
            raise ContractError(
                "manifest.latency_dataset.input_residency must be nonempty"
            )
        # GPU ordinal is scheduling metadata, not a protocol difference.
        result["input_residency"] = (
            "cuda" if residency == "cuda" or residency.startswith("cuda:") else residency
        )
    return result


def _validate_checkpoint(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint = _require_mapping(manifest.get("checkpoint"), "manifest.checkpoint")
    digest = checkpoint.get("sha256")
    if not _is_sha256(digest):
        raise ContractError("manifest.checkpoint.sha256 must be lowercase SHA256")
    path_value = checkpoint.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise ContractError("manifest.checkpoint.path must be nonempty")
    path = Path(path_value)
    possible_paths = [path] if path.is_absolute() else [run_dir / path, REPO_DIR / path]
    existing = next((candidate for candidate in possible_paths if candidate.is_file()), None)
    if existing is None:
        raise ContractError(
            "checkpoint file is unavailable; canonical publication requires "
            f"hash verification: {path_value}"
        )
    if sha256_file(existing) != digest:
        raise ContractError(
            f"checkpoint hash does not match manifest.checkpoint.sha256: {existing}"
        )
    return {
        key: checkpoint.get(key)
        for key in (
            "sha256",
            "source_sha256",
            "kind",
            "weight_bits",
            "weight_granularity",
            "weight_scope",
        )
    }


def _validate_environment(
    run_dir: Path, manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    environment_file = manifest.get("environment_file")
    if environment_file != "environment.json":
        raise ContractError("manifest.environment_file must be environment.json")
    environment = _load_json(run_dir / "environment.json", "environment.json")
    gpu = _require_mapping(environment.get("gpu"), "environment.gpu")
    gpu_name = gpu.get("name")
    capability = gpu.get("compute_capability")
    torch_version = environment.get("torch")
    cuda_runtime = environment.get("cuda_runtime")
    tf32 = environment.get("tf32")
    if not isinstance(gpu_name, str) or not gpu_name:
        raise ContractError("environment.gpu.name must be nonempty")
    if not isinstance(capability, (str, list, tuple)) or not capability:
        raise ContractError("environment.gpu.compute_capability is required")
    if not isinstance(torch_version, str) or not torch_version:
        raise ContractError("environment.torch is required")
    if not isinstance(cuda_runtime, str) or not cuda_runtime:
        raise ContractError("environment.cuda_runtime is required")
    if not isinstance(tf32, bool):
        raise ContractError("environment.tf32 must be a boolean")

    driver_versions: set[str] = set()
    for snapshot_name in ("nvidia_smi_start_snapshot", "nvidia_smi_end_snapshot"):
        snapshot = environment.get(snapshot_name)
        if not isinstance(snapshot, list):
            continue
        for raw in snapshot:
            if not isinstance(raw, Mapping):
                continue
            driver = raw.get("driver_version")
            if isinstance(driver, str) and driver:
                driver_versions.add(driver)
    direct_driver = environment.get("driver_version")
    if isinstance(direct_driver, str) and direct_driver:
        driver_versions.add(direct_driver)
    fingerprint = {
        "gpu": {
            "compute_capability": capability,
            "name": gpu_name,
            "total_memory_bytes": gpu.get("total_memory_bytes"),
        },
        "software": {
            "cuda_runtime": cuda_runtime,
            "cudnn_version": environment.get("cudnn_version"),
            "driver_versions": sorted(driver_versions),
            "platform": environment.get("platform"),
            "python": environment.get("python"),
            "tf32": tf32,
            "torch": torch_version,
            "torchvision": environment.get("torchvision"),
        },
    }
    return environment, fingerprint


def _read_frontier(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            missing = sorted(FRONTIER_COLUMNS - fields)
            if missing:
                raise ContractError(
                    "frontier.csv is missing columns: " + ", ".join(missing)
                )
            rows = list(reader)
    except OSError as error:
        raise ContractError(f"cannot read frontier.csv: {error}") from error
    if not rows:
        raise ContractError("frontier.csv is empty")

    parsed_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=2):
        label = f"frontier.csv row {index}"
        variant = row["variant"]
        try:
            timestep = int(row["timestep"])
            samples = int(row["samples"])
            correct1 = int(row["correct1"])
            correct5 = int(row["correct5"])
            latency_samples = int(row["latency_samples"])
            latency_image_clusters = int(row["latency_image_clusters"])
        except ValueError as error:
            raise ContractError(f"{label} has invalid integer fields") from error
        parsed_rows.append(
            {
                **row,
                "variant": variant,
                "timestep": timestep,
                "samples": samples,
                "correct1": correct1,
                "correct5": correct5,
                "latency_samples": latency_samples,
                "latency_image_clusters": latency_image_clusters,
                "top1_accuracy": _parse_nonnegative_float(
                    row["top1_accuracy"], f"{label} top1_accuracy"
                ),
                "top5_accuracy": _parse_nonnegative_float(
                    row["top5_accuracy"], f"{label} top5_accuracy"
                ),
                "avg_wall_time_ms": _parse_positive_float(
                    row["avg_wall_time_ms"], f"{label} avg_wall_time_ms"
                ),
                "uses_sparsity": _parse_csv_bool(
                    row["uses_sparsity"], f"{label} uses_sparsity"
                ),
                "uses_bitpack": _parse_csv_bool(
                    row["uses_bitpack"], f"{label} uses_bitpack"
                ),
                "native_packed_compute": _parse_csv_bool(
                    row["native_packed_compute"], f"{label} native_packed_compute"
                ),
                "semantic_check_passed": _parse_csv_bool(
                    row["semantic_check_passed"],
                    f"{label} semantic_check_passed",
                ),
                "backend_evidence_passed": _parse_csv_bool(
                    row["backend_evidence_passed"],
                    f"{label} backend_evidence_passed",
                ),
                "release_eligible": _parse_csv_bool(
                    row["release_eligible"], f"{label} release_eligible"
                ),
            }
        )
    return parsed_rows


def _validate_complete_frontier(
    rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    accuracy_samples: int,
) -> tuple[int, dict[tuple[str, int], Mapping[str, Any]]]:
    conversion = _require_mapping(manifest.get("conversion"), "manifest.conversion")
    if conversion.get("encoding") not in {"analog", "rate"}:
        raise ContractError("conversion.encoding must be analog or rate")
    if conversion.get("activation_contract") != "A2_ternary_signed":
        raise ContractError(
            "conversion.activation_contract must be A2_ternary_signed"
        )
    if conversion.get("realization_steps") != 2:
        raise ContractError("current canonical checkpoint requires realization_steps=2")
    if conversion.get("observable_state_transitions_per_step") != 1:
        raise ContractError(
            "conversion must declare one observable state transition per step"
        )
    if conversion.get("temporal_merge") is not False:
        raise ContractError("conversion.temporal_merge must be false")
    if conversion.get("future_input") is not False:
        raise ContractError("conversion.future_input must be false")
    if conversion.get("timestep_execution") != "strict_sequential":
        raise ContractError(
            "conversion.timestep_execution must be strict_sequential"
        )
    timesteps = _require_positive_int(
        conversion.get("timesteps"), "manifest.conversion.timesteps"
    )
    if timesteps < 4:
        raise ContractError("canonical frontier requires at least T1-T4")
    variants = _require_mapping(manifest.get("variants"), "manifest.variants")
    if set(variants) != set(ALL_VARIANTS):
        raise ContractError(
            "manifest.variants must contain exactly: " + ", ".join(ALL_VARIANTS)
        )
    backend_selection = _require_mapping(
        manifest.get("backend_selection"), "manifest.backend_selection"
    )
    selected_bitpack_backend = backend_selection.get("bitpack_backend")
    if (
        not isinstance(selected_bitpack_backend, str)
        or not selected_bitpack_backend
        or selected_bitpack_backend in {"disabled", "transport"}
    ):
        raise ContractError(
            "manifest.backend_selection.bitpack_backend must name native compute"
        )

    expected_points = {(QANN_VARIANT, 0)}
    expected_points.update(
        (variant, timestep)
        for variant in SNN_VARIANTS
        for timestep in range(1, timesteps + 1)
    )
    by_point: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["variant"]), int(row["timestep"]))
        if key in by_point:
            raise ContractError(f"frontier.csv has duplicate point {key}")
        by_point[key] = row
        if row["samples"] != accuracy_samples:
            raise ContractError(
                f"{key} samples={row['samples']} does not match cohort "
                f"samples={accuracy_samples}"
            )
        if not isinstance(row.get("backend"), str) or not row["backend"]:
            raise ContractError(f"{key} has no backend identity")

    missing = sorted(expected_points - set(by_point))
    extra = sorted(set(by_point) - expected_points)
    if missing or extra:
        raise ContractError(
            f"incomplete frontier points; missing={missing}, extra={extra}"
        )

    for variant, spec in variants.items():
        spec = _require_mapping(spec, f"manifest.variants.{variant}")
        expected_sparse, expected_bitpack = VARIANT_FEATURES[variant]
        if variant != QANN_VARIANT:
            if spec.get("activation_contract") != "A2_ternary_signed":
                raise ContractError(
                    f"manifest.variants.{variant} must declare A2_ternary_signed"
                )
            if spec.get("observable_state_transitions_per_step") != 1:
                raise ContractError(
                    f"manifest.variants.{variant} must be strict single-step"
                )
            if spec.get("temporal_merge") is not False:
                raise ContractError(
                    f"manifest.variants.{variant}.temporal_merge must be false"
                )
            if spec.get("future_input") is not False:
                raise ContractError(
                    f"manifest.variants.{variant}.future_input must be false"
                )
            if spec.get("timestep_execution") != "strict_sequential":
                raise ContractError(
                    f"manifest.variants.{variant}.timestep_execution must be "
                    "strict_sequential"
                )
        for field, expected in (
            ("uses_sparsity", expected_sparse),
            ("uses_bitpack", expected_bitpack),
        ):
            if spec.get(field) is not expected:
                raise ContractError(
                    f"manifest.variants.{variant}.{field} must be {expected}"
                )
        points = [by_point[(variant, 0)]] if variant == QANN_VARIANT else [
            by_point[(variant, timestep)] for timestep in range(1, timesteps + 1)
        ]
        manifest_native = _require_bool(
            spec.get("native_packed_compute"),
            f"manifest.variants.{variant}.native_packed_compute",
        )
        manifest_release = _require_bool(
            spec.get("release_eligible"),
            f"manifest.variants.{variant}.release_eligible",
        )
        for row in points:
            if row["uses_sparsity"] is not expected_sparse:
                raise ContractError(f"{variant} frontier sparsity flag is inconsistent")
            if row["uses_bitpack"] is not expected_bitpack:
                raise ContractError(f"{variant} frontier bitpack flag is inconsistent")
            if row["native_packed_compute"] is not manifest_native:
                raise ContractError(
                    f"{variant} native_packed_compute disagrees with manifest"
                )
            if row["release_eligible"] is not manifest_release:
                raise ContractError(
                    f"{variant} release_eligible disagrees with manifest"
                )

    for variant in ("snn_bitpack", "snn_sparse_bitpack"):
        bitpack = variants[variant]
        if bitpack.get("native_packed_compute") is not True:
            raise ContractError(
                f"{variant} must prove native_packed_compute=true"
            )
        if not all(
            by_point[(variant, timestep)]["native_packed_compute"]
            for timestep in range(1, timesteps + 1)
        ):
            raise ContractError(
                f"all {variant} frontier points must use native compute"
            )
    return timesteps, by_point


def _read_evidence_csv(
    path: Path, required_columns: set[str], label: str
) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            missing = sorted(required_columns - fields)
            if missing:
                raise ContractError(
                    f"{label} is missing columns: " + ", ".join(missing)
                )
            rows = list(reader)
    except OSError as error:
        raise ContractError(f"cannot read {label}: {error}") from error
    if not rows:
        raise ContractError(f"{label} is empty")
    return rows


def _validate_raw_evidence(
    run_dir: Path,
    by_point: Mapping[tuple[str, int], Mapping[str, Any]],
    *,
    latency_images: int,
    latency_rounds: int,
) -> int:
    accuracy_rows = _read_evidence_csv(
        run_dir / "accuracy_counts.csv",
        {
            "variant",
            "timestep",
            "samples",
            "correct1",
            "correct5",
            "top1_accuracy",
            "top5_accuracy",
        },
        "accuracy_counts.csv",
    )
    accuracy_by_point: dict[tuple[str, int], dict[str, Any]] = {}
    for index, raw in enumerate(accuracy_rows, start=2):
        try:
            key = (raw["variant"], int(raw["timestep"]))
            samples = int(raw["samples"])
            correct1 = int(raw["correct1"])
            correct5 = int(raw["correct5"])
            top1 = float(raw["top1_accuracy"])
            top5 = float(raw["top5_accuracy"])
        except ValueError as error:
            raise ContractError(
                f"accuracy_counts.csv row {index} has invalid numeric fields"
            ) from error
        if key in accuracy_by_point:
            raise ContractError(f"accuracy_counts.csv has duplicate point {key}")
        if not (0 <= correct1 <= correct5 <= samples):
            raise ContractError(f"accuracy counts are invalid for {key}")
        expected_top1 = 100.0 * correct1 / samples
        expected_top5 = 100.0 * correct5 / samples
        if not math.isclose(top1, expected_top1, rel_tol=0.0, abs_tol=1e-12):
            raise ContractError(f"accuracy_counts.csv top1 is inconsistent for {key}")
        if not math.isclose(top5, expected_top5, rel_tol=0.0, abs_tol=1e-12):
            raise ContractError(f"accuracy_counts.csv top5 is inconsistent for {key}")
        accuracy_by_point[key] = {
            "samples": samples,
            "correct1": correct1,
            "correct5": correct5,
            "top1_accuracy": top1,
            "top5_accuracy": top5,
        }
    if set(accuracy_by_point) != set(by_point):
        raise ContractError("accuracy_counts.csv point set is incomplete")
    for key, frontier in by_point.items():
        accuracy = accuracy_by_point[key]
        for field in (
            "samples",
            "correct1",
            "correct5",
            "top1_accuracy",
            "top5_accuracy",
        ):
            if accuracy[field] != frontier[field]:
                raise ContractError(
                    f"accuracy_counts.csv and frontier.csv disagree for {key}.{field}"
                )

    latency_rows = _read_evidence_csv(
        run_dir / "latency_samples.csv",
        {"round", "image_id", "variant", "timestep", "wall_ms"},
        "latency_samples.csv",
    )
    latency_by_point: dict[
        tuple[str, int], list[tuple[int, str, float]]
    ] = {}
    for index, raw in enumerate(latency_rows, start=2):
        try:
            key = (raw["variant"], int(raw["timestep"]))
            round_index = int(raw["round"])
            wall_ms = float(raw["wall_ms"])
        except ValueError as error:
            raise ContractError(
                f"latency_samples.csv row {index} has invalid numeric fields"
            ) from error
        if key not in by_point:
            raise ContractError(f"latency_samples.csv has unknown point {key}")
        if (
            round_index < 0
            or round_index >= latency_rounds
            or not math.isfinite(wall_ms)
            or wall_ms <= 0.0
        ):
            raise ContractError(f"latency sample is invalid for {key}")
        latency_by_point.setdefault(key, []).append(
            (round_index, raw["image_id"], wall_ms)
        )
    if set(latency_by_point) != set(by_point):
        raise ContractError("latency_samples.csv point set is incomplete")

    expected_per_point = latency_rounds * latency_images
    raw_means: dict[tuple[str, int], float] = {}
    for key, samples in latency_by_point.items():
        if len(samples) != expected_per_point:
            raise ContractError(
                f"latency_samples.csv count for {key} must be {expected_per_point}"
            )
        pairs = [(round_index, image_id) for round_index, image_id, _ in samples]
        if len(set(pairs)) != expected_per_point:
            raise ContractError(f"latency_samples.csv has duplicate jobs for {key}")
        if {round_index for round_index, _image_id, _wall in samples} != set(
            range(latency_rounds)
        ):
            raise ContractError(f"latency_samples.csv rounds are incomplete for {key}")
        image_ids = {image_id for _round, image_id, _wall in samples}
        if len(image_ids) != latency_images:
            raise ContractError(f"latency image cohort is incomplete for {key}")
        mean = statistics.fmean(
            wall for _round, _image, wall in samples
        )
        raw_means[key] = mean
        frontier = by_point[key]
        if frontier["latency_samples"] != expected_per_point:
            raise ContractError(f"frontier latency sample count is wrong for {key}")
        if frontier["latency_image_clusters"] != latency_images:
            raise ContractError(f"frontier latency image count is wrong for {key}")
        if not math.isclose(
            frontier["avg_wall_time_ms"],
            mean,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ContractError(
                f"latency_samples.csv and frontier.csv disagree for {key}"
            )

    summary_rows = _read_evidence_csv(
        run_dir / "latency_summary.csv",
        {
            "variant",
            "timestep",
            "latency_samples",
            "latency_image_clusters",
            "avg_wall_time_ms",
        },
        "latency_summary.csv",
    )
    summary_by_point: dict[tuple[str, int], dict[str, Any]] = {}
    for index, raw in enumerate(summary_rows, start=2):
        try:
            key = (raw["variant"], int(raw["timestep"]))
            summary = {
                "latency_samples": int(raw["latency_samples"]),
                "latency_image_clusters": int(raw["latency_image_clusters"]),
                "avg_wall_time_ms": float(raw["avg_wall_time_ms"]),
            }
        except ValueError as error:
            raise ContractError(
                f"latency_summary.csv row {index} has invalid numeric fields"
            ) from error
        if key in summary_by_point:
            raise ContractError(f"latency_summary.csv has duplicate point {key}")
        summary_by_point[key] = summary
    if set(summary_by_point) != set(by_point):
        raise ContractError("latency_summary.csv point set is incomplete")
    for key, summary in summary_by_point.items():
        if summary["latency_samples"] != expected_per_point:
            raise ContractError(f"latency_summary.csv count is wrong for {key}")
        if summary["latency_image_clusters"] != latency_images:
            raise ContractError(f"latency_summary.csv image count is wrong for {key}")
        if not math.isclose(
            summary["avg_wall_time_ms"],
            raw_means[key],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ContractError(
                f"latency_summary.csv and raw samples disagree for {key}"
            )
    return len(latency_rows)


def _validate_check_count(
    checks: Mapping[str, Any], key: str, expected: int | None = None
) -> None:
    value = _require_mapping(checks.get(key), f"checks.{key}")
    if value.get("passed") is not True:
        raise ContractError(f"checks.{key}.passed must be true")
    if expected is not None:
        if key == "accuracy_sample_count":
            if value.get("expected") != expected or value.get("values") != [expected]:
                raise ContractError(f"checks.{key} does not match the accuracy cohort")
        elif key == "frontier_point_count":
            if value.get("expected") != expected or value.get("actual") != expected:
                raise ContractError(f"checks.{key} does not match frontier.csv")


def _resolve_evidence_path(run_dir: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} must be a nonempty path")
    path = Path(value)
    if not path.is_absolute():
        path = run_dir / path
    path = path.resolve()
    if not path.is_file():
        raise ContractError(f"{label} does not exist: {path}")
    return path


def _validate_diagnostics(
    run_dir: Path,
    checks: Mapping[str, Any],
    checkpoint_sha256: str,
    timesteps: int,
    failed_semantic: set[str],
    *,
    required: bool,
) -> tuple[DiagnosticEvidence, ...]:
    raw = checks.get("semantic_diagnostics")
    if raw is None:
        if required:
            raise ContractError(
                "validated_experimental publication requires "
                "checks.semantic_diagnostics"
            )
        return ()
    diagnostics = _require_mapping(raw, "checks.semantic_diagnostics")
    if not diagnostics and required:
        raise ContractError("validated_experimental diagnostics map is empty")
    validated: list[DiagnosticEvidence] = []
    covered: set[str] = set()
    for name, raw_reference in sorted(diagnostics.items()):
        reference = _require_mapping(
            raw_reference, f"checks.semantic_diagnostics.{name}"
        )
        if reference.get("passed") is not True:
            raise ContractError(f"{name} reference must pass")
        digest = reference.get("sha256")
        if not _is_sha256(digest):
            raise ContractError(f"{name} requires lowercase SHA256")
        path = _resolve_evidence_path(
            run_dir, reference.get("path"), f"{name}.path"
        )
        if sha256_file(path) != digest:
            raise ContractError(f"{name} hash mismatch")
        diagnostic = _load_json(path, f"{name} diagnostic")
        diagnostic_checkpoint = _require_mapping(
            diagnostic.get("checkpoint"), f"{name}.checkpoint"
        )
        if diagnostic_checkpoint.get("sha256") != checkpoint_sha256:
            raise ContractError(f"{name} checkpoint does not match the run")
        configuration = _require_mapping(
            diagnostic.get("configuration"), f"{name}.configuration"
        )
        if configuration.get("timesteps") != timesteps:
            raise ContractError(f"{name} timestep protocol does not match the run")

        raw_coverage = reference.get("covers_failed_semantic_checks", [])
        if not isinstance(raw_coverage, list) or not all(
            isinstance(value, str) for value in raw_coverage
        ):
            raise ContractError(f"{name} semantic coverage must be a string list")
        coverage = tuple(sorted(set(raw_coverage)))
        if name == "dense_bitpack_semantic_audit":
            unsupported = [
                value
                for value in coverage
                if not value.startswith("snn_bitpack:t")
            ]
            if unsupported:
                raise ContractError(
                    "dense bitpack diagnostic cannot cover: "
                    + ", ".join(unsupported)
                )
            expected_coverage = {
                f"snn_bitpack:t{timestep}"
                for timestep in range(1, timesteps + 1)
            }
            if not set(coverage) <= expected_coverage:
                raise ContractError(
                    "dense bitpack diagnostic coverage has invalid timesteps"
                )
            if configuration.get("realization_steps") != 2:
                raise ContractError(
                    "dense bitpack diagnostic must use realization_steps=2"
                )
            if configuration.get("tf32") is not False:
                raise ContractError("dense bitpack diagnostic must disable TF32")
            if configuration.get("bitpack_backend") != "native_w4a2":
                raise ContractError(
                    "dense bitpack diagnostic must audit native_w4a2"
                )
            gates = _require_mapping(
                diagnostic.get("conclusion_gates"),
                "dense_bitpack_semantic_audit.conclusion_gates",
            )
            failed_gates = [
                gate for gate in DIAGNOSTIC_GATES if gates.get(gate) is not True
            ]
            if failed_gates:
                raise ContractError(
                    "dense_bitpack_semantic_audit failed gates: "
                    + ", ".join(failed_gates)
                )
            if (
                gates.get(
                    "dense_and_native_share_identical_numerical_trajectory"
                )
                is not False
            ):
                raise ContractError(
                    "dense_bitpack_semantic_audit must explicitly document "
                    "trajectory divergence before experimental publication"
                )
        elif name == "sparse_dense_semantic_audit":
            unsupported = [
                value
                for value in coverage
                if not value.startswith("snn_sparse:t")
            ]
            if unsupported:
                raise ContractError(
                    "sparse dense diagnostic cannot cover: "
                    + ", ".join(unsupported)
                )
            expected_coverage = {
                f"snn_sparse:t{timestep}"
                for timestep in range(1, timesteps + 1)
            }
            diagnostic_coverage = diagnostic.get("coverage_keys")
            if (
                not isinstance(diagnostic_coverage, list)
                or set(diagnostic_coverage) != expected_coverage
            ):
                raise ContractError(
                    "sparse_dense_semantic_audit coverage_keys must exactly "
                    "cover snn_sparse T1 through the run horizon"
                )
            if not set(coverage) <= expected_coverage:
                raise ContractError(
                    "sparse dense diagnostic coverage has invalid timesteps"
                )
            strict_configuration = {
                "activation_contract": "A2_ternary_signed_{-1,0,+1}",
                "bitpack": False,
                "dense_variant": "snn_dense",
                "future_input": False,
                "native_aa_mode": "imma",
                "native_qkv_stbif": True,
                "observable_state_transitions_per_step": 1,
                "realization_steps": 2,
                "sparse_variant": "snn_sparse",
                "temporal_merge": False,
                "timestep_execution": "strict_sequential",
            }
            for field, expected in strict_configuration.items():
                if configuration.get(field) != expected:
                    raise ContractError(
                        "sparse_dense_semantic_audit configuration "
                        f"{field} must equal {expected!r}"
                    )
            if (
                configuration.get("tf32_matmul") is not False
                or configuration.get("tf32_cudnn") is not False
            ):
                raise ContractError(
                    "sparse_dense_semantic_audit must disable TF32"
                )
            gates = _require_mapping(
                diagnostic.get("conclusion_gates"),
                "sparse_dense_semantic_audit.conclusion_gates",
            )
            failed_gates = [
                gate
                for gate in SPARSE_DIAGNOSTIC_GATES
                if gates.get(gate) is not True
            ]
            if failed_gates:
                raise ContractError(
                    "sparse_dense_semantic_audit failed gates: "
                    + ", ".join(failed_gates)
                )
        else:
            raise ContractError(
                f"unsupported semantic diagnostic contract: {name}; "
                "add an explicit validator before accepting its coverage"
            )

        plot_path = None
        plot_sha256 = None
        plot_value = diagnostic.get("plot")
        if plot_value is not None:
            plot_path = _resolve_evidence_path(
                path.parent, plot_value, f"{name}.plot"
            )
            plot_sha256 = sha256_file(plot_path)
        validated.append(
            DiagnosticEvidence(
                name=name,
                path=path,
                sha256=digest,
                coverage=coverage,
                plot_path=plot_path,
                plot_sha256=plot_sha256,
            )
        )
        covered.update(coverage)
    # The combined path composes the independently audited sparse FP32
    # reduction and native bit-pack mechanisms. It is covered only when both
    # primitive paths have evidence for the same timestep.
    for timestep in range(1, timesteps + 1):
        if {
            f"snn_sparse:t{timestep}",
            f"snn_bitpack:t{timestep}",
        } <= covered:
            covered.add(f"snn_sparse_bitpack:t{timestep}")
    uncovered = sorted(failed_semantic - covered)
    if uncovered:
        raise ContractError(
            "failed semantic checks lack diagnostic coverage: "
            + ", ".join(uncovered)
        )
    return tuple(validated)


def _validate_checks(
    run_dir: Path,
    checks: Mapping[str, Any],
    by_point: Mapping[tuple[str, int], Mapping[str, Any]],
    timesteps: int,
    accuracy_samples: int,
    checkpoint_sha256: str,
    latency_images: int,
    latency_rounds: int,
    raw_latency_rows: int,
) -> tuple[str, tuple[DiagnosticEvidence, ...]]:
    expected_points = 1 + len(SNN_VARIANTS) * timesteps
    _validate_check_count(checks, "accuracy_sample_count", accuracy_samples)
    _validate_check_count(checks, "frontier_point_count", expected_points)
    _validate_check_count(checks, "latency_sample_count")
    latency_count = _require_mapping(
        checks.get("latency_sample_count"), "checks.latency_sample_count"
    )
    if (
        latency_count.get("actual_rows") != raw_latency_rows
        or latency_count.get("expected_rows") != raw_latency_rows
    ):
        raise ContractError(
            "checks.latency_sample_count does not match latency_samples.csv"
        )
    if checks.get("dense_variant_present") is not True:
        raise ContractError("checks.dense_variant_present must be true")

    failed_backend = checks.get("failed_backend_evidence")
    if failed_backend != []:
        raise ContractError("checks.failed_backend_evidence must be empty")
    backend_evidence = _require_mapping(
        checks.get("latency_backend_evidence"),
        "checks.latency_backend_evidence",
    )
    if set(backend_evidence) != set(ALL_VARIANTS):
        raise ContractError("backend evidence must cover every variant")
    for variant, raw in backend_evidence.items():
        evidence = _require_mapping(raw, f"backend evidence for {variant}")
        if evidence.get("passed") is not True:
            raise ContractError(f"backend evidence failed for {variant}")
        evidence_samples = _require_positive_int(
            evidence.get("samples"), f"backend evidence {variant}.samples"
        )
        expected_samples = latency_images * latency_rounds
        if variant != QANN_VARIANT:
            expected_samples *= timesteps
        if evidence_samples != expected_samples:
            raise ContractError(
                f"backend evidence sample count is wrong for {variant}: "
                f"{evidence_samples} != {expected_samples}"
            )
    if not all(row["backend_evidence_passed"] for row in by_point.values()):
        raise ContractError("every frontier point must pass backend evidence")

    raw_failed_semantic = checks.get("failed_semantic_checks")
    if not isinstance(raw_failed_semantic, list) or not all(
        isinstance(value, str) for value in raw_failed_semantic
    ):
        raise ContractError("checks.failed_semantic_checks must be a string list")
    failed_semantic = set(raw_failed_semantic)
    expected_semantic_keys = {
        f"{variant}:t{timestep}"
        for variant in SNN_VARIANTS
        if variant != "snn_dense"
        for timestep in range(1, timesteps + 1)
    }
    if not failed_semantic <= expected_semantic_keys:
        raise ContractError("checks.failed_semantic_checks contains unknown points")
    semantic_comparisons = _require_mapping(
        checks.get("comparisons_to_snn_dense"),
        "checks.comparisons_to_snn_dense",
    )
    prediction_agreements = _require_mapping(
        checks.get("full_prediction_agreement_to_snn_dense"),
        "checks.full_prediction_agreement_to_snn_dense",
    )
    if set(semantic_comparisons) != expected_semantic_keys:
        raise ContractError(
            "checks.comparisons_to_snn_dense must cover every non-dense SNN point"
        )
    if set(prediction_agreements) != expected_semantic_keys:
        raise ContractError(
            "checks.full_prediction_agreement_to_snn_dense must cover every "
            "non-dense SNN point"
        )
    evidence_failures: set[str] = set()
    for key in sorted(expected_semantic_keys):
        comparison = _require_mapping(
            semantic_comparisons[key], f"semantic comparison {key}"
        )
        prediction = _require_mapping(
            prediction_agreements[key], f"prediction agreement {key}"
        )
        comparison_passed = _require_bool(
            comparison.get("passed"), f"semantic comparison {key}.passed"
        )
        prediction_passed = _require_bool(
            prediction.get("passed"), f"prediction agreement {key}.passed"
        )
        if not (comparison_passed and prediction_passed):
            evidence_failures.add(key)
    if evidence_failures != failed_semantic:
        raise ContractError(
            "failed_semantic_checks does not match detailed semantic evidence"
        )
    for variant in SNN_VARIANTS:
        for timestep in range(1, timesteps + 1):
            row = by_point[(variant, timestep)]
            key = f"{variant}:t{timestep}"
            if variant == "snn_dense":
                if not row["semantic_check_passed"]:
                    raise ContractError("snn_dense semantic reference must pass")
            elif row["semantic_check_passed"] == (key in failed_semantic):
                raise ContractError(
                    f"frontier semantic flag and failed list disagree for {key}"
                )
    if not by_point[(QANN_VARIANT, 0)]["semantic_check_passed"]:
        raise ContractError("qann_dense semantic reference must pass")

    all_release_eligible = all(
        bool(row["release_eligible"]) for row in by_point.values()
    )
    status = (
        "release_eligible"
        if all_release_eligible and not failed_semantic
        else "validated_experimental"
    )
    diagnostics = _validate_diagnostics(
        run_dir,
        checks,
        checkpoint_sha256,
        timesteps,
        failed_semantic,
        required=status == "validated_experimental",
    )
    return status, diagnostics


def _validate_summary(
    run_dir: Path,
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    checks: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if summary.get("manifest") != manifest:
        raise ContractError("summary.json manifest snapshot does not match manifest.json")
    if summary.get("checks") != checks:
        raise ContractError("summary.json checks snapshot does not match checks.json")
    summary_rows = summary.get("frontier")
    if not isinstance(summary_rows, list) or len(summary_rows) != len(rows):
        raise ContractError("summary.json frontier snapshot is incomplete")
    summary_points: dict[tuple[str, int], Mapping[str, Any]] = {}
    for raw in summary_rows:
        row = _require_mapping(raw, "summary.frontier row")
        key = (str(row.get("variant")), int(row.get("timestep", -1)))
        if key in summary_points:
            raise ContractError(f"summary.json has duplicate frontier point {key}")
        summary_points[key] = row
    for row in rows:
        key = (str(row["variant"]), int(row["timestep"]))
        snapshot = summary_points.get(key)
        if snapshot is None:
            raise ContractError(f"summary.json is missing frontier point {key}")
        for field in (
            "samples",
            "correct1",
            "correct5",
            "top1_accuracy",
            "top5_accuracy",
            "latency_samples",
            "latency_image_clusters",
            "avg_wall_time_ms",
            "semantic_check_passed",
            "backend_evidence_passed",
            "release_eligible",
        ):
            if snapshot.get(field) != row[field]:
                raise ContractError(
                    f"summary.json frontier {key} disagrees on {field}"
                )
    artifacts = _require_mapping(summary.get("artifacts"), "summary.artifacts")
    if artifacts.get("frontier") != "frontier.csv":
        raise ContractError("summary.artifacts.frontier must name frontier.csv")
    if artifacts.get("checks") != "checks.json":
        raise ContractError("summary.artifacts.checks must name checks.json")
    for label, value in artifacts.items():
        if not isinstance(value, str) or not value:
            raise ContractError(f"summary.artifacts.{label} must be a path")
        path = (run_dir / value).resolve()
        try:
            path.relative_to(run_dir)
        except ValueError as error:
            raise ContractError(f"summary artifact escapes run directory: {value}") from error
        if not path.is_file():
            raise ContractError(f"summary artifact is missing: {value}")


def _validate_plots(run_dir: Path, frontier_sha256: str, expected_points: int) -> None:
    images = sorted(run_dir.glob("*.png"))
    if not images:
        raise ContractError("completed runs require at least one frontier plot")
    sidecars = sorted(run_dir.glob("*.png.json"))
    expected_sidecars = {Path(f"{image}.json") for image in images}
    if set(sidecars) != expected_sidecars:
        raise ContractError("every frontier plot must have exactly one .png.json sidecar")
    complete_plot = False
    for image, sidecar_path in zip(images, sidecars):
        if image.stat().st_size <= 8:
            raise ContractError(f"frontier plot is empty or truncated: {image.name}")
        sidecar = _load_json(sidecar_path, f"plot sidecar {sidecar_path.name}")
        if sidecar.get("frontier_sha256") != frontier_sha256:
            raise ContractError(f"{sidecar_path.name} has stale frontier SHA256")
        variants = sidecar.get("variants")
        if (
            isinstance(variants, list)
            and set(variants) == set(SNN_VARIANTS)
            and sidecar.get("selected_points") == expected_points
        ):
            complete_plot = True
    if not complete_plot:
        raise ContractError("no plot sidecar covers the complete canonical frontier")


def _comparison_group(
    manifest: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    accuracy_cohort: Mapping[str, Any],
    latency_cohort: Mapping[str, Any],
    environment_fingerprint: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "checkpoint": dict(checkpoint),
        "accuracy_cohort": dict(accuracy_cohort),
        "latency_cohort": dict(latency_cohort),
        "protocol": {
            "conversion": manifest["conversion"],
            "latency_protocol": manifest.get("latency_protocol"),
        },
        "environment": dict(environment_fingerprint),
        "variants": list(ALL_VARIANTS),
    }


def validate_run(run_dir: Path) -> ValidatedRun:
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise ContractError(f"deploy-frontier run directory does not exist: {run_dir}")
    for name in CORE_FILES:
        if not (run_dir / name).is_file():
            raise ContractError(f"required artifact is missing: {name}")

    manifest = _load_json(run_dir / "manifest.json", "manifest.json")
    checks = _load_json(run_dir / "checks.json", "checks.json")
    summary = _load_json(run_dir / "summary.json", "summary.json")
    environment, environment_fingerprint = _validate_environment(run_dir, manifest)
    _reject_smoke_or_aborted(run_dir, manifest)
    created_utc, created_timestamp = _parse_created_utc(manifest.get("created_utc"))
    accuracy_cohort = _validate_cohort(manifest, "accuracy_dataset")
    latency_cohort = _validate_cohort(manifest, "latency_dataset")
    latency_protocol = _require_mapping(
        manifest.get("latency_protocol"), "manifest.latency_protocol"
    )
    if latency_protocol.get("metric") != "arithmetic mean fixed-horizon wall time":
        raise ContractError("unsupported latency metric for canonical comparison")
    for field, expected in (
        ("activation_contract", "A2_ternary_signed"),
        ("observable_state_transitions_per_step", 1),
        ("temporal_merge", False),
        ("future_input", False),
        ("timestep_execution", "strict_sequential"),
    ):
        if latency_protocol.get(field) != expected:
            raise ContractError(
                f"latency protocol {field} must equal {expected!r}"
            )
    if latency_protocol.get("batch_size") != 1:
        raise ContractError("formal latency protocol requires batch_size=1")
    latency_images = _require_positive_int(
        latency_protocol.get("images"), "manifest.latency_protocol.images"
    )
    latency_rounds = _require_positive_int(
        latency_protocol.get("rounds"), "manifest.latency_protocol.rounds"
    )
    latency_warmup = _require_positive_int(
        latency_protocol.get("warmup"), "manifest.latency_protocol.warmup"
    )
    if latency_images < 3 or latency_rounds < 5 or latency_warmup < 1:
        raise ContractError(
            "formal latency protocol requires images>=3, rounds>=5, warmup>=1"
        )
    if latency_images != latency_cohort["samples"]:
        raise ContractError(
            "latency protocol images must equal latency_dataset.samples"
        )

    rows = _read_frontier(run_dir / "frontier.csv")
    timesteps, by_point = _validate_complete_frontier(
        rows, manifest, accuracy_cohort["samples"]
    )
    raw_latency_rows = _validate_raw_evidence(
        run_dir,
        by_point,
        latency_images=latency_images,
        latency_rounds=latency_rounds,
    )
    checkpoint = _validate_checkpoint(run_dir, manifest)
    status, diagnostics = _validate_checks(
        run_dir,
        checks,
        by_point,
        timesteps,
        accuracy_cohort["samples"],
        str(checkpoint["sha256"]),
        latency_images,
        latency_rounds,
        raw_latency_rows,
    )
    _validate_summary(run_dir, summary, manifest, checks, rows)
    frontier_sha256 = sha256_file(run_dir / "frontier.csv")
    _validate_plots(
        run_dir,
        frontier_sha256,
        1 + len(SNN_VARIANTS) * timesteps,
    )
    vector = tuple(
        float(by_point[("snn_sparse_bitpack", timestep)]["avg_wall_time_ms"])
        for timestep in (4, 3, 2, 1)
    )
    bitpack_vector = tuple(
        float(by_point[("snn_bitpack", timestep)]["avg_wall_time_ms"])
        for timestep in (4, 3, 2, 1)
    )
    group = _comparison_group(
        manifest,
        checkpoint,
        accuracy_cohort,
        latency_cohort,
        environment_fingerprint,
    )
    return ValidatedRun(
        path=run_dir,
        manifest=manifest,
        checks=checks,
        summary=summary,
        environment=environment,
        frontier_rows=tuple(dict(row) for row in rows),
        source_files=_file_manifest(run_dir),
        diagnostics=diagnostics,
        comparison_group=group,
        comparison_group_sha256=_sha256_bytes(_json_bytes(group)),
        wall_time_vector_ms=vector,
        bitpack_wall_time_vector_ms=bitpack_vector,
        created_utc=created_utc,
        created_timestamp=created_timestamp,
        publication_status=status,
    )


def choose_best(candidates: Sequence[ValidatedRun]) -> ValidatedRun:
    if not candidates:
        raise ContractError("at least one candidate is required")
    group_digest = candidates[0].comparison_group_sha256
    incompatible = [
        str(candidate.path)
        for candidate in candidates
        if candidate.comparison_group_sha256 != group_digest
    ]
    if incompatible:
        raise ContractError(
            "candidates are not comparable: checkpoint/cohort/protocol differs: "
            + ", ".join(incompatible)
        )
    return min(candidates, key=lambda candidate: candidate.rank_key)


def _unique_validated(paths: Sequence[Path]) -> list[ValidatedRun]:
    unique: list[ValidatedRun] = []
    seen: set[Path] = set()
    for raw in paths:
        path = raw.resolve()
        if path in seen:
            continue
        seen.add(path)
        unique.append(validate_run(path))
    return unique


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _assert_no_symlink_chain(path: Path, label: str) -> Path:
    absolute = Path(os.path.abspath(os.fspath(path.expanduser())))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current /= part
        if current.is_symlink():
            raise ContractError(f"{label} may not traverse a symlink: {current}")
    return absolute


def discover_candidates(
    selected: ValidatedRun,
    explicit_candidates: Sequence[ValidatedRun],
    discovery_root: Path,
    output_dir: Path,
) -> list[ValidatedRun]:
    discovery_root = _assert_no_symlink_chain(
        discovery_root, "discovery root"
    ).resolve()
    if not discovery_root.is_dir():
        raise ContractError(f"candidate discovery root does not exist: {discovery_root}")
    output_resolved = output_dir.resolve(strict=False)
    candidates: dict[Path, ValidatedRun] = {selected.path: selected}
    for candidate in explicit_candidates:
        candidates[candidate.path] = candidate
    # Explicit cross-group candidates are caller errors, not discovery noise.
    choose_best(list(candidates.values()))

    for child in sorted(discovery_root.iterdir()):
        if child.name == "newest" or child.is_symlink() or not child.is_dir():
            continue
        child = child.resolve()
        if child in candidates:
            continue
        if child == output_resolved or _is_within(output_resolved, child):
            continue
        if not all((child / name).is_file() for name in CORE_FILES):
            continue
        try:
            candidate = validate_run(child)
        except ContractError:
            continue
        if candidate.comparison_group_sha256 != selected.comparison_group_sha256:
            continue
        candidates[candidate.path] = candidate
    return sorted(candidates.values(), key=lambda candidate: str(candidate.path))


def _relative_to_publication(path: Path, publication_dir: Path) -> str:
    return Path(os.path.relpath(path, start=publication_dir)).as_posix()


def _frontier_summary(run: ValidatedRun) -> dict[str, Any]:
    timesteps = int(run.manifest["conversion"]["timesteps"])
    by_point = {
        (row["variant"], row["timestep"]): row for row in run.frontier_rows
    }
    return {
        "point_count": len(run.frontier_rows),
        "variants": list(ALL_VARIANTS),
        "timesteps": timesteps,
        "accuracy_samples": run.manifest["accuracy_dataset"]["samples"],
        "accuracy_selected_indices_sha256": run.manifest["accuracy_dataset"][
            "selected_indices_sha256"
        ],
        "snn_bitpack_t1_t4": {
            f"t{timestep}": {
                "avg_wall_time_ms": by_point[
                    ("snn_bitpack", timestep)
                ]["avg_wall_time_ms"],
                "top1_accuracy": by_point[
                    ("snn_bitpack", timestep)
                ]["top1_accuracy"],
            }
            for timestep in range(1, 5)
        },
        "snn_sparse_bitpack_t1_t4": {
            f"t{timestep}": {
                "avg_wall_time_ms": by_point[
                    ("snn_sparse_bitpack", timestep)
                ]["avg_wall_time_ms"],
                "top1_accuracy": by_point[
                    ("snn_sparse_bitpack", timestep)
                ]["top1_accuracy"],
            }
            for timestep in range(1, 5)
        },
    }


def _diagnostic_metadata(
    selected: ValidatedRun, output_dir: Path
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for diagnostic in selected.diagnostics:
        published_path = (
            Path("diagnostics") / diagnostic.name / "diagnostic.json"
        ).as_posix()
        item = {
            "name": diagnostic.name,
            "source_relative_path": _relative_to_publication(
                diagnostic.path, output_dir
            ),
            "published_path": published_path,
            "sha256": diagnostic.sha256,
            "covers_failed_semantic_checks": list(diagnostic.coverage),
        }
        if diagnostic.plot_path is not None:
            item["plot_source_relative_path"] = _relative_to_publication(
                diagnostic.plot_path, output_dir
            )
            item["plot_published_path"] = (
                Path("diagnostics")
                / diagnostic.name
                / diagnostic.plot_path.name
            ).as_posix()
            item["plot_sha256"] = diagnostic.plot_sha256
        result.append(item)
    return result


def _selection_rule() -> dict[str, Any]:
    return {
        "primary_metric": "snn_sparse_bitpack avg_wall_time_ms",
        "secondary_metric": "snn_bitpack avg_wall_time_ms",
        "order": [
            "snn_sparse_bitpack:T4",
            "snn_sparse_bitpack:T3",
            "snn_sparse_bitpack:T2",
            "snn_sparse_bitpack:T1",
            "snn_bitpack:T4",
            "snn_bitpack:T3",
            "snn_bitpack:T2",
            "snn_bitpack:T1",
            "created_utc",
        ],
        "direction": {
            "wall_time": "ascending",
            "created_utc": "descending (newest wins exact time ties)",
        },
        "method": "lexicographic",
    }


def _build_best_core(
    selected: ValidatedRun,
    candidates: Sequence[ValidatedRun],
    output_dir: Path,
    published_utc: str,
) -> dict[str, Any]:
    selection_candidates = [
        {
            "created_utc": candidate.created_utc,
            "relative_path": _relative_to_publication(
                candidate.path, output_dir
            ),
            "wall_time_vector_ms": list(candidate.wall_time_vector_ms),
            "bitpack_wall_time_vector_ms": list(
                candidate.bitpack_wall_time_vector_ms
            ),
        }
        for candidate in sorted(candidates, key=lambda item: str(item.path))
    ]
    return {
        "schema_version": 1,
        "publication": {
            "published_utc": published_utc,
            "status": selected.publication_status,
        },
        "source": {
            "created_utc": selected.created_utc,
            "relative_path": _relative_to_publication(
                selected.path, output_dir
            ),
            "files": selected.source_files,
        },
        "selection": {
            "rule": _selection_rule(),
            "selected": {
                "created_utc": selected.created_utc,
                "wall_time_vector_ms": list(selected.wall_time_vector_ms),
                "bitpack_wall_time_vector_ms": list(
                    selected.bitpack_wall_time_vector_ms
                ),
            },
            "candidates": selection_candidates,
        },
        "comparison_group": selected.comparison_group,
        "comparison_group_sha256": selected.comparison_group_sha256,
        "frontier_summary": _frontier_summary(selected),
        "semantic_evidence": {
            "failed_semantic_checks": selected.checks[
                "failed_semantic_checks"
            ],
            "failed_backend_evidence": [],
            "diagnostics": _diagnostic_metadata(selected, output_dir),
        },
    }


def _expected_published_files(
    selected: ValidatedRun, best_core: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    result = {
        relative: {
            "bytes": metadata["bytes"],
            "origin": "run",
            "sha256": metadata["sha256"],
        }
        for relative, metadata in selected.source_files.items()
    }
    for diagnostic in selected.diagnostics:
        diagnostic_path = (
            Path("diagnostics") / diagnostic.name / "diagnostic.json"
        ).as_posix()
        result[diagnostic_path] = {
            "bytes": diagnostic.path.stat().st_size,
            "origin": "semantic_diagnostic",
            "sha256": diagnostic.sha256,
        }
        if diagnostic.plot_path is not None:
            plot_path = (
                Path("diagnostics")
                / diagnostic.name
                / diagnostic.plot_path.name
            ).as_posix()
            result[plot_path] = {
                "bytes": diagnostic.plot_path.stat().st_size,
                "origin": "semantic_diagnostic_plot",
                "sha256": diagnostic.plot_sha256,
            }
    readme = _readme_text(best_core).encode("ascii")
    result["README.md"] = {
        "bytes": len(readme),
        "origin": "generated",
        "sha256": _sha256_bytes(readme),
    }
    return result


def _readme_text(best: Mapping[str, Any]) -> str:
    status = best["publication"]["status"]
    warning = (
        "This artifact is release eligible."
        if status == "release_eligible"
        else (
            "This artifact is validated experimental, not release eligible. "
            "Native integer execution is internally exact, while the referenced "
            "diagnostic documents threshold-boundary trajectory divergence from "
            "dense FP32 accumulation."
        )
    )
    score = best["selection"]["selected"]["wall_time_vector_ms"]
    diagnostics = best["semantic_evidence"]["diagnostics"]
    diagnostic_lines = (
        "\n".join(
            f"- `{item['published_path']}`: `{item['sha256']}`"
            for item in diagnostics
        )
        if diagnostics
        else "- None required."
    )
    return (
        "# Canonical Best Deploy Frontier\n\n"
        f"- Status: `{status}`\n"
        f"- Published UTC: `{best['publication']['published_utc']}`\n"
        f"- Source: `{best['source']['relative_path']}`\n"
        f"- Checkpoint SHA256: `{best['comparison_group']['checkpoint']['sha256']}`\n"
        f"- Primary combined selection vector `(T4,T3,T2,T1)`: `{score}` ms\n"
        f"- Secondary bitpack vector `(T4,T3,T2,T1)`: "
        f"`{best['selection']['selected']['bitpack_wall_time_vector_ms']}` ms\n\n"
        f"{warning}\n\n"
        "## Validation Evidence\n\n"
        "- Backend failures: none.\n"
        f"- Failed dense-reference semantic checks: "
        f"`{best['semantic_evidence']['failed_semantic_checks']}`\n"
        "- Canonical checks snapshot: `checks.json`\n"
        f"{diagnostic_lines}\n\n"
        "See `BEST.json` for per-file hashes, the comparison group, and the "
        "complete selection rule.\n"
    )


def _copy_file_verified(
    source: Path,
    destination: Path,
    expected_sha256: str,
    origin: str,
    published_files: dict[str, dict[str, Any]],
    staging: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    actual = sha256_file(destination)
    if actual != expected_sha256:
        raise ContractError(f"copied file hash mismatch: {source}")
    relative = destination.relative_to(staging).as_posix()
    if relative in published_files:
        raise ContractError(f"duplicate publication path: {relative}")
    published_files[relative] = {
        "bytes": destination.stat().st_size,
        "origin": origin,
        "sha256": actual,
    }


@contextmanager
def _publication_lock(
    output_dir: Path,
    *,
    exclusive: bool,
    blocking: bool = True,
):
    lock_path = output_dir.parent / f".{output_dir.name}.publish.lock"
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as error:
        raise ContractError(f"cannot open publication lock: {lock_path}") from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ContractError(f"publication lock is not a regular file: {lock_path}")
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        if not blocking:
            operation |= fcntl.LOCK_NB
        try:
            fcntl.flock(descriptor, operation)
        except BlockingIOError as error:
            raise ContractError(f"publication is locked: {lock_path}") from error
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _atomic_install(staging: Path, output_dir: Path) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise ContractError("publication destination exists and is not a directory")
    if not output_dir.exists():
        os.replace(staging, output_dir)
        return
    backup = output_dir.parent / f".{output_dir.name}.previous-{os.getpid()}"
    if os.path.lexists(backup):
        raise ContractError(f"stale publication backup exists: {backup}")
    os.replace(output_dir, backup)
    try:
        os.replace(staging, output_dir)
    except BaseException:
        os.replace(backup, output_dir)
        raise
    shutil.rmtree(backup)


def _publish_unlocked(
    selected: ValidatedRun,
    candidates: Sequence[ValidatedRun] = (),
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    discovery_root: Path = DEFAULT_DISCOVERY_ROOT,
    now: datetime | None = None,
) -> dict[str, Any]:
    output_dir = _assert_no_symlink_chain(
        output_dir, "publication destination"
    ).resolve(strict=False)
    if output_dir.exists() and not output_dir.is_dir():
        raise ContractError("publication destination exists and is not a directory")
    if _is_within(output_dir, selected.path) or _is_within(
        selected.path, output_dir
    ):
        raise ContractError(
            "publication destination and source may not contain one another"
        )
    candidates = discover_candidates(
        selected,
        candidates,
        discovery_root,
        output_dir,
    )
    winner = choose_best(candidates)
    if winner.path != selected.path:
        raise ContractError(
            f"requested source is not best; winner is {winner.path}"
        )
    published_utc = (now or datetime.now(timezone.utc)).astimezone(
        timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    best = _build_best_core(
        selected, candidates, output_dir, published_utc
    )
    expected_published_files = _expected_published_files(selected, best)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=output_dir.parent,
        )
    )
    try:
        published_files: dict[str, dict[str, Any]] = {}
        for relative, metadata in selected.source_files.items():
            _copy_file_verified(
                selected.path / relative,
                staging / relative,
                metadata["sha256"],
                "run",
                published_files,
                staging,
            )

        for diagnostic in selected.diagnostics:
            destination = (
                staging / "diagnostics" / diagnostic.name / "diagnostic.json"
            )
            _copy_file_verified(
                diagnostic.path,
                destination,
                diagnostic.sha256,
                "semantic_diagnostic",
                published_files,
                staging,
            )
            if diagnostic.plot_path is not None:
                plot_destination = destination.parent / diagnostic.plot_path.name
                assert diagnostic.plot_sha256 is not None
                _copy_file_verified(
                    diagnostic.plot_path,
                    plot_destination,
                    diagnostic.plot_sha256,
                    "semantic_diagnostic_plot",
                    published_files,
                    staging,
                )
        readme_path = staging / "README.md"
        readme_path.write_bytes(_readme_text(best).encode("ascii"))
        published_files["README.md"] = {
            "bytes": readme_path.stat().st_size,
            "origin": "generated",
            "sha256": sha256_file(readme_path),
        }
        if published_files != expected_published_files:
            raise ContractError("staged publication manifest is not deterministic")
        best["published_files"] = expected_published_files
        best_path = staging / "BEST.json"
        best_path.write_bytes(_json_bytes(best))
        _atomic_install(staging, output_dir)
        return best
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def publish(
    selected: ValidatedRun,
    candidates: Sequence[ValidatedRun] = (),
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    discovery_root: Path = DEFAULT_DISCOVERY_ROOT,
    now: datetime | None = None,
) -> dict[str, Any]:
    output_dir = _assert_no_symlink_chain(
        output_dir, "publication destination"
    ).resolve(strict=False)
    if output_dir.exists() and not output_dir.is_dir():
        raise ContractError("publication destination exists and is not a directory")
    if _is_within(output_dir, selected.path) or _is_within(
        selected.path, output_dir
    ):
        raise ContractError(
            "publication destination and source may not contain one another"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with _publication_lock(output_dir, exclusive=True):
        _assert_no_symlink_chain(output_dir, "publication destination")
        return _publish_unlocked(
            selected,
            candidates,
            output_dir,
            discovery_root=discovery_root,
            now=now,
        )


def _verify_file_manifest(
    root: Path,
    expected: Mapping[str, Any],
    *,
    exclude: set[str] | None = None,
) -> None:
    exclude = exclude or set()
    actual_paths: set[str] = set()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ContractError(f"publication contains symlink: {path}")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            if relative not in exclude:
                actual_paths.add(relative)
    if actual_paths != set(expected):
        raise ContractError(
            "file set changed; "
            f"missing={sorted(set(expected) - actual_paths)}, "
            f"extra={sorted(actual_paths - set(expected))}"
        )
    for relative, raw in expected.items():
        metadata = _require_mapping(raw, f"file manifest {relative}")
        path = root / relative
        if path.stat().st_size != metadata.get("bytes"):
            raise ContractError(f"file size changed: {relative}")
        if sha256_file(path) != metadata.get("sha256"):
            raise ContractError(f"file hash changed: {relative}")


def _check_publication_unlocked(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    candidate_paths: Sequence[Path] = (),
    *,
    discovery_root: Path = DEFAULT_DISCOVERY_ROOT,
) -> dict[str, Any]:
    output_dir = _assert_no_symlink_chain(
        output_dir, "publication destination"
    ).resolve(strict=False)
    if not output_dir.is_dir():
        raise ContractError(f"publication directory does not exist: {output_dir}")
    best = _load_json(output_dir / "BEST.json", "BEST.json")
    if best.get("schema_version") != 1:
        raise ContractError("unsupported BEST.json schema_version")

    source = _require_mapping(best.get("source"), "BEST.source")
    relative_source = source.get("relative_path")
    if not isinstance(relative_source, str) or not relative_source:
        raise ContractError("BEST.source.relative_path is invalid")
    source_path = (output_dir / relative_source).resolve()
    if _is_within(output_dir, source_path) or _is_within(
        source_path, output_dir
    ):
        raise ContractError(
            "publication destination and source may not contain one another"
        )
    selected = validate_run(source_path)
    if source.get("files") != selected.source_files:
        raise ContractError("source run is stale relative to the publication")
    semantic_evidence = _require_mapping(
        best.get("semantic_evidence"), "BEST.semantic_evidence"
    )
    if semantic_evidence.get("diagnostics") != _diagnostic_metadata(
        selected, output_dir
    ):
        raise ContractError(
            "semantic diagnostic or diagnostic plot source is stale"
        )
    explicit = _unique_validated(candidate_paths)
    candidates = discover_candidates(
        selected,
        explicit,
        discovery_root,
        output_dir,
    )
    winner = choose_best(candidates)
    if winner.path != selected.path:
        raise ContractError(
            f"publication is not best among candidates; winner is {winner.path}"
        )
    publication = _require_mapping(best.get("publication"), "BEST.publication")
    published_utc, _timestamp = _parse_created_utc(
        publication.get("published_utc")
    )
    expected = _build_best_core(
        selected,
        candidates,
        output_dir,
        published_utc,
    )
    expected["published_files"] = _expected_published_files(selected, expected)
    if best != expected:
        differing = sorted(
            key
            for key in set(best) | set(expected)
            if best.get(key) != expected.get(key)
        )
        raise ContractError(
            "BEST.json does not match source-derived canonical metadata: "
            + ", ".join(differing)
        )
    _verify_file_manifest(
        output_dir,
        expected["published_files"],
        exclude={"BEST.json"},
    )
    return {
        "candidate_count": len(candidates),
        "publication": str(output_dir),
        "source": str(selected.path),
        "status": selected.publication_status,
        "valid": True,
        "wall_time_vector_ms": list(selected.wall_time_vector_ms),
    }


def check_publication(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    candidate_paths: Sequence[Path] = (),
    *,
    discovery_root: Path = DEFAULT_DISCOVERY_ROOT,
) -> dict[str, Any]:
    output_dir = _assert_no_symlink_chain(
        output_dir, "publication destination"
    ).resolve(strict=False)
    if not output_dir.is_dir():
        raise ContractError(f"publication directory does not exist: {output_dir}")
    with _publication_lock(output_dir, exclusive=False):
        _assert_no_symlink_chain(output_dir, "publication destination")
        return _check_publication_unlocked(
            output_dir,
            candidate_paths,
            discovery_root=discovery_root,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        help="completed deploy-frontier run to publish; in --check mode, a candidate",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        type=Path,
        help="comparable candidate; repeat to define the candidate set",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"canonical destination (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--discovery-root",
        type=Path,
        default=DEFAULT_DISCOVERY_ROOT,
        help=(
            "scan every valid direct child for comparable candidates "
            f"(default: {DEFAULT_DISCOVERY_ROOT})"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify hashes, source freshness, and best-candidate selection",
    )
    args = parser.parse_args(argv)
    if not args.check and args.run_dir is None:
        parser.error("run_dir is required unless --check is used")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.check:
            candidates = list(args.candidate)
            if args.run_dir is not None:
                candidates.insert(0, args.run_dir)
            result = check_publication(
                args.output_dir,
                candidates,
                discovery_root=args.discovery_root,
            )
        else:
            selected = validate_run(args.run_dir)
            candidates = _unique_validated(
                [selected.path, *args.candidate]
            )
            result = publish(
                selected,
                candidates,
                args.output_dir,
                discovery_root=args.discovery_root,
            )
    except ContractError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
