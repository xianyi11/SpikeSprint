#!/usr/bin/env python3
"""Merge variant-parallel accuracy runs with one deployment timing run.

The merger deliberately treats the input artifacts as immutable evidence.  It
does not infer missing variants or recompute accuracy from percentages: every
selected accuracy row and semantic check must be present in its declared
source, while latency and backend evidence must come from the timing run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import benchmark_deploy_frontier as benchmark  # noqa: E402


BASELINE_VARIANTS = ("qann_dense", "snn_dense")
ACCURACY_FIELDS = (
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
)
LATENCY_SUMMARY_FIELDS = (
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
)
FRONTIER_FIELDS = (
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


@dataclass(frozen=True)
class RunArtifacts:
    path: Path
    manifest: dict[str, Any]
    checks: dict[str, Any]
    accuracy_rows: tuple[dict[str, Any], ...]

    @property
    def label(self) -> str:
        return str(self.path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge full-cohort variant accuracy with a single raw deployment "
            "timing run"
        )
    )
    parser.add_argument(
        "--timing-run",
        required=True,
        help="run directory that owns latency_samples.csv and backend evidence",
    )
    parser.add_argument(
        "--accuracy-source",
        action="append",
        default=[],
        metavar="VARIANT=DIR",
        help=(
            "accuracy owner for one SNN variant; repeat for every accelerated "
            "variant in the timing run (snn_dense may be supplied explicitly)"
        ),
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required artifact is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _read_csv(path: Path, *, required: bool = True) -> list[dict[str, str]]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"required artifact is missing: {path}")
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def _required_keys(
    value: Mapping[str, Any], keys: Iterable[str], *, context: str
) -> None:
    missing = sorted(set(keys) - set(value))
    if missing:
        raise ValueError(f"{context} is missing fields: {', '.join(missing)}")


def _integer(value: Any, *, context: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must be an integer, got {value!r}") from error
    if str(value).strip() not in (str(parsed), f"+{parsed}"):
        try:
            if float(value) != parsed:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context} must be an integer, got {value!r}"
            ) from error
    return parsed


def _floating(value: Any, *, context: str, optional: bool = False) -> float | None:
    if optional and (value is None or str(value).strip() == ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must be numeric, got {value!r}") from error
    if not math.isfinite(parsed):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return parsed


def _normalise_accuracy_rows(
    rows: Sequence[Mapping[str, Any]], source: Path
) -> tuple[dict[str, Any], ...]:
    normalised: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for row_number, row in enumerate(rows, start=2):
        context = f"{source}/accuracy_counts.csv row {row_number}"
        _required_keys(row, ACCURACY_FIELDS, context=context)
        variant = str(row["variant"])
        timestep = _integer(row["timestep"], context=f"{context} timestep")
        key = (variant, timestep)
        if key in seen:
            raise ValueError(f"duplicate accuracy point {variant}:t{timestep} in {source}")
        seen.add(key)
        samples = _integer(row["samples"], context=f"{context} samples")
        correct1 = _integer(row["correct1"], context=f"{context} correct1")
        correct5 = _integer(row["correct5"], context=f"{context} correct5")
        if samples <= 0:
            raise ValueError(f"{context} samples must be positive")
        if not (0 <= correct1 <= correct5 <= samples):
            raise ValueError(
                f"{context} requires 0 <= correct1 <= correct5 <= samples"
            )
        top1 = _floating(row["top1_accuracy"], context=f"{context} top1")
        top5 = _floating(row["top5_accuracy"], context=f"{context} top5")
        expected_top1 = 100.0 * correct1 / samples
        expected_top5 = 100.0 * correct5 / samples
        if not math.isclose(top1, expected_top1, rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"{context} top1_accuracy is inconsistent with counts")
        if not math.isclose(top5, expected_top5, rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"{context} top5_accuracy is inconsistent with counts")
        point_kind = str(row["point_kind"])
        expected_kind = "point" if variant == "qann_dense" else "curve"
        if point_kind != expected_kind:
            raise ValueError(
                f"{context} point_kind must be {expected_kind!r}, got {point_kind!r}"
            )
        normalised.append(
            {
                "variant": variant,
                "display_name": str(row["display_name"]),
                "point_kind": point_kind,
                "timestep": timestep,
                "samples": samples,
                "correct1": correct1,
                "correct5": correct5,
                "top1_accuracy": top1,
                "top5_accuracy": top5,
                "eval_elapsed_s": _floating(
                    row["eval_elapsed_s"],
                    context=f"{context} eval_elapsed_s",
                ),
            }
        )
    return tuple(normalised)


def load_run(path: Path, *, require_accuracy: bool) -> RunArtifacts:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {path}")
    # The timing run may contain a small smoke-only accuracy cohort.  It is not
    # an accuracy owner and must never enter cross-run accuracy validation.
    raw_rows = (
        _read_csv(path / "accuracy_counts.csv") if require_accuracy else []
    )
    rows = _normalise_accuracy_rows(raw_rows, path) if raw_rows else ()
    return RunArtifacts(
        path=path,
        manifest=_read_json(path / "manifest.json"),
        checks=_read_json(path / "checks.json"),
        accuracy_rows=rows,
    )


def parse_accuracy_sources(values: Sequence[str]) -> dict[str, Path]:
    if not values:
        raise ValueError("at least one --accuracy-source VARIANT=DIR is required")
    parsed: dict[str, Path] = {}
    allowed = set(benchmark.VARIANT_NAMES)
    for value in values:
        variant, separator, directory = value.partition("=")
        variant = variant.strip()
        directory = directory.strip()
        if not separator or not variant or not directory:
            raise ValueError(
                f"invalid --accuracy-source {value!r}; expected VARIANT=DIR"
            )
        if variant not in allowed:
            raise ValueError(
                f"unsupported accuracy variant {variant!r}; "
                f"expected one of {sorted(allowed)}"
            )
        if variant in parsed:
            raise ValueError(f"duplicate --accuracy-source for {variant}")
        parsed[variant] = Path(directory).expanduser().resolve()
    return parsed


def _sha256_contract(value: Any, *, context: str) -> str:
    text = str(value or "").lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{context} must contain a 64-character SHA256")
    return text


def checkpoint_hash(run: RunArtifacts) -> str:
    checkpoint = run.manifest.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"{run.label} manifest has no checkpoint object")
    return _sha256_contract(
        checkpoint.get("sha256"), context=f"{run.label} checkpoint.sha256"
    )


def conversion_contract(run: RunArtifacts) -> dict[str, Any]:
    conversion = run.manifest.get("conversion")
    if not isinstance(conversion, dict) or not conversion:
        raise ValueError(f"{run.label} manifest has no conversion contract")
    _required_keys(
        conversion,
        ("timesteps", "realization_steps", "encoding", "readout"),
        context=f"{run.label} conversion contract",
    )
    if _integer(conversion["timesteps"], context="conversion.timesteps") <= 0:
        raise ValueError(f"{run.label} conversion.timesteps must be positive")
    return conversion


def accuracy_dataset_contract(run: RunArtifacts) -> dict[str, Any] | None:
    value = run.manifest.get("accuracy_dataset")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{run.label} accuracy_dataset must be an object")
    _required_keys(
        value,
        ("samples", "seed", "selected_indices_sha256"),
        context=f"{run.label} accuracy_dataset",
    )
    samples = _integer(value["samples"], context=f"{run.label} accuracy samples")
    seed = _integer(value["seed"], context=f"{run.label} accuracy seed")
    if samples <= 0:
        raise ValueError(f"{run.label} accuracy_dataset.samples must be positive")
    return {
        "samples": samples,
        "seed": seed,
        "selected_indices_sha256": _sha256_contract(
            value["selected_indices_sha256"],
            context=f"{run.label} accuracy selected_indices_sha256",
        ),
    }


def _assert_same_contract(
    runs: Sequence[RunArtifacts], extractor, *, name: str, allow_missing: bool = False
) -> Any:
    canonical: Any = None
    canonical_run: RunArtifacts | None = None
    for run in runs:
        value = extractor(run)
        if value is None and allow_missing:
            continue
        if canonical_run is None:
            canonical = value
            canonical_run = run
        elif value != canonical:
            raise ValueError(
                f"{name} mismatch between {canonical_run.label} and {run.label}: "
                f"{canonical!r} != {value!r}"
            )
    if canonical_run is None:
        raise ValueError(f"no source exposes the required {name}")
    return canonical


def _require_variant_rows(
    run: RunArtifacts, variant: str, expected_timesteps: set[int], samples: int
) -> list[dict[str, Any]]:
    rows = [row for row in run.accuracy_rows if row["variant"] == variant]
    actual = {row["timestep"] for row in rows}
    if actual != expected_timesteps:
        raise ValueError(
            f"{run.label} has invalid {variant} timesteps: "
            f"expected {sorted(expected_timesteps)}, got {sorted(actual)}"
        )
    if any(row["samples"] != samples for row in rows):
        raise ValueError(
            f"{run.label} {variant} accuracy counts do not match manifest sample count {samples}"
        )
    return sorted(rows, key=lambda row: row["timestep"])


def _count_signature(rows: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, int, int, int], ...]:
    return tuple(
        (
            int(row["timestep"]),
            int(row["samples"]),
            int(row["correct1"]),
            int(row["correct5"]),
        )
        for row in rows
    )


def _check_object(run: RunArtifacts, group: str, key: str) -> dict[str, Any]:
    values = run.checks.get(group)
    if not isinstance(values, Mapping) or key not in values:
        raise ValueError(f"{run.label} checks.json is missing {group}.{key}")
    result = values[key]
    if not isinstance(result, dict) or "passed" not in result:
        raise ValueError(f"{run.label} {group}.{key} is not a complete check object")
    return result


def _normalise_timing_rows(rows: Sequence[Mapping[str, Any]], source: Path) -> list[dict[str, Any]]:
    required = ("variant", "timestep", "wall_ms", "cuda_ms")
    normalised: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows, start=2):
        context = f"{source}/latency_samples.csv row {row_number}"
        _required_keys(row, required, context=context)
        converted = dict(row)
        converted["variant"] = str(row["variant"])
        converted["timestep"] = _integer(
            row["timestep"], context=f"{context} timestep"
        )
        converted["wall_ms"] = _floating(
            row["wall_ms"], context=f"{context} wall_ms"
        )
        converted["cuda_ms"] = _floating(
            row["cuda_ms"], context=f"{context} cuda_ms", optional=True
        )
        normalised.append(converted)
    if not normalised:
        raise ValueError(f"{source}/latency_samples.csv has no samples")
    return normalised


def _display_name(variant: str, spec: Mapping[str, Any]) -> str:
    return benchmark.DISPLAY_NAMES.get(
        variant, str(spec.get("display_name", variant))
    )


def _summary_rows(
    timing_rows: Sequence[dict[str, Any]], specs: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    summary = benchmark.latency_summary(timing_rows)
    return [
        {
            "variant": variant,
            "display_name": _display_name(variant, specs[variant]),
            "point_kind": "point" if variant == "qann_dense" else "curve",
            "timestep": timestep,
            **values,
        }
        for (variant, timestep), values in sorted(
            summary.items(),
            key=lambda item: (
                0 if item[0][0] == "qann_dense" else 1,
                item[0][0],
                item[0][1],
            ),
        )
    ]


def _compare_latency_summary(
    generated: Sequence[Mapping[str, Any]], source_rows: Sequence[Mapping[str, str]], source: Path
) -> None:
    source_by_key: dict[tuple[str, int], Mapping[str, str]] = {}
    for row_number, row in enumerate(source_rows, start=2):
        context = f"{source}/latency_summary.csv row {row_number}"
        _required_keys(row, LATENCY_SUMMARY_FIELDS, context=context)
        key = (
            str(row["variant"]),
            _integer(row["timestep"], context=f"{context} timestep"),
        )
        if key in source_by_key:
            raise ValueError(f"duplicate latency summary point {key} in {source}")
        source_by_key[key] = row
    generated_by_key = {
        (str(row["variant"]), int(row["timestep"])): row for row in generated
    }
    if source_by_key.keys() != generated_by_key.keys():
        raise ValueError(
            f"{source}/latency_summary.csv points do not match latency_samples.csv"
        )
    integer_fields = ("latency_samples", "latency_image_clusters")
    float_fields = (
        "avg_wall_time_ms",
        "ci95_low_ms",
        "ci95_high_ms",
        "median_wall_time_ms",
        "p05_wall_time_ms",
        "p95_wall_time_ms",
        "min_wall_time_ms",
        "max_wall_time_ms",
        "avg_cuda_time_ms",
    )
    for key, expected in generated_by_key.items():
        actual = source_by_key[key]
        for field in integer_fields:
            if _integer(actual[field], context=f"{source} {key} {field}") != expected[field]:
                raise ValueError(f"{source} latency summary mismatch at {key} field {field}")
        for field in float_fields:
            parsed = _floating(
                actual[field],
                context=f"{source} {key} {field}",
                optional=field == "avg_cuda_time_ms",
            )
            if parsed is None or expected[field] is None:
                equal = parsed is None and expected[field] is None
            else:
                equal = math.isclose(
                    parsed, float(expected[field]), rel_tol=1e-10, abs_tol=1e-9
                )
            if not equal:
                raise ValueError(f"{source} latency summary mismatch at {key} field {field}")
        if str(actual["ci95_method"]) != str(expected["ci95_method"]):
            raise ValueError(f"{source} latency summary mismatch at {key} field ci95_method")


def _artifact_hashes(path: Path, filenames: Iterable[str]) -> dict[str, str]:
    result = {}
    for filename in filenames:
        artifact = path / filename
        if artifact.is_file():
            result[filename] = benchmark.sha256_file(artifact)
    return result


def _copy_with_hash(source: Path, destination: Path) -> dict[str, Any]:
    source_hash = benchmark.sha256_file(source)
    shutil.copyfile(source, destination)
    output_hash = benchmark.sha256_file(destination)
    if output_hash != source_hash:
        raise RuntimeError(f"copy hash mismatch for {source} -> {destination}")
    return {
        "source": str(source),
        "source_sha256": source_hash,
        "output": destination.name,
        "output_sha256": output_hash,
        "byte_for_byte_copy": True,
    }


def _ensure_output_directory(path: Path, source_paths: Iterable[Path]) -> None:
    resolved = path.expanduser().resolve()
    if resolved in set(source_paths):
        raise ValueError("--output-dir must differ from every input run directory")
    if resolved.exists() and (not resolved.is_dir() or any(resolved.iterdir())):
        raise FileExistsError(f"output directory must be absent or empty: {resolved}")


def merge_runs(
    timing_dir: Path,
    accuracy_source_paths: Mapping[str, Path],
    output_dir: Path,
    *,
    command: str | None = None,
) -> Path:
    timing_run = load_run(Path(timing_dir), require_accuracy=False)
    source_runs = {
        variant: load_run(Path(path), require_accuracy=True)
        for variant, path in accuracy_source_paths.items()
    }
    if not source_runs:
        raise ValueError("at least one accuracy source is required")

    unique_runs: list[RunArtifacts] = [timing_run]
    seen_paths = {timing_run.path}
    for run in source_runs.values():
        if run.path not in seen_paths:
            unique_runs.append(run)
            seen_paths.add(run.path)

    checkpoint_sha256 = _assert_same_contract(
        unique_runs, checkpoint_hash, name="checkpoint SHA256"
    )
    conversion = _assert_same_contract(
        unique_runs, conversion_contract, name="conversion contract"
    )
    timesteps = int(conversion["timesteps"])

    accuracy_runs = list({run.path: run for run in source_runs.values()}.values())
    accuracy_contract = _assert_same_contract(
        accuracy_runs,
        accuracy_dataset_contract,
        name="accuracy dataset contract (samples/seed/selected-indices hash)",
    )
    accuracy_samples = int(accuracy_contract["samples"])

    raw_specs = timing_run.manifest.get("variants")
    if not isinstance(raw_specs, Mapping):
        raise ValueError(f"{timing_run.label} manifest has no variants object")
    specs = {
        str(variant): dict(spec)
        for variant, spec in raw_specs.items()
        if isinstance(spec, Mapping)
    }
    if set(BASELINE_VARIANTS) - set(specs):
        raise ValueError("timing run must contain qann_dense and snn_dense specs")
    accelerated = set(specs) - set(BASELINE_VARIANTS)
    supplied_accelerated = set(source_runs) - {"snn_dense"}
    if supplied_accelerated != accelerated:
        missing = sorted(accelerated - supplied_accelerated)
        extra = sorted(supplied_accelerated - accelerated)
        details = []
        if missing:
            details.append("missing accuracy sources: " + ", ".join(missing))
        if extra:
            details.append("variants absent from timing run: " + ", ".join(extra))
        raise ValueError("accuracy-source coverage mismatch; " + "; ".join(details))
    output_variants = {"qann_dense", "snn_dense", *accelerated}

    for variant, run in source_runs.items():
        expected = set(range(1, timesteps + 1))
        _require_variant_rows(run, variant, expected, accuracy_samples)
        _require_variant_rows(run, "qann_dense", {0}, accuracy_samples)
        _require_variant_rows(
            run, "snn_dense", set(range(1, timesteps + 1)), accuracy_samples
        )
        if run.checks.get("dense_variant_present") is not True:
            raise ValueError(
                f"{run.label} must evaluate snn_dense alongside {variant}"
            )

    if "snn_dense" in source_runs:
        canonical_run = source_runs["snn_dense"]
    else:
        canonical_run = next(iter(source_runs.values()))
    canonical_qann = _require_variant_rows(
        canonical_run, "qann_dense", {0}, accuracy_samples
    )
    canonical_dense = _require_variant_rows(
        canonical_run,
        "snn_dense",
        set(range(1, timesteps + 1)),
        accuracy_samples,
    )
    baseline_signatures = {
        "qann_dense": _count_signature(canonical_qann),
        "snn_dense": _count_signature(canonical_dense),
    }
    compared_baselines: dict[str, list[str]] = {
        "qann_dense": [],
        "snn_dense": [],
    }
    for run in accuracy_runs:
        for variant, expected in baseline_signatures.items():
            rows = [row for row in run.accuracy_rows if row["variant"] == variant]
            if not rows:
                continue
            rows.sort(key=lambda row: row["timestep"])
            if _count_signature(rows) != expected:
                raise ValueError(
                    f"{variant} correct counts mismatch between "
                    f"{canonical_run.label} and {run.label}"
                )
            compared_baselines[variant].append(run.label)

    selected_accuracy = [*canonical_qann, *canonical_dense]
    comparisons: dict[str, Any] = {}
    prediction_comparisons: dict[str, Any] = {}
    final_qann_comparisons: dict[str, Any] = {
        "snn_dense": _check_object(
            canonical_run,
            "final_timestep_comparisons_to_qann",
            "snn_dense",
        )
    }
    for variant in sorted(accelerated):
        run = source_runs[variant]
        selected_accuracy.extend(
            _require_variant_rows(
                run, variant, set(range(1, timesteps + 1)), accuracy_samples
            )
        )
        for timestep in range(1, timesteps + 1):
            key = f"{variant}:t{timestep}"
            comparisons[key] = _check_object(
                run, "comparisons_to_snn_dense", key
            )
            prediction_comparisons[key] = _check_object(
                run, "full_prediction_agreement_to_snn_dense", key
            )
        final_qann_comparisons[variant] = _check_object(
            run, "final_timestep_comparisons_to_qann", variant
        )
    selected_accuracy.sort(
        key=lambda row: (
            0 if row["variant"] == "qann_dense" else 1,
            row["variant"],
            row["timestep"],
        )
    )
    accuracy_checks = {
        "dense_variant_present": True,
        "comparisons_to_snn_dense": comparisons,
        "full_prediction_agreement_to_snn_dense": prediction_comparisons,
        "final_timestep_comparisons_to_qann": final_qann_comparisons,
    }

    latency_path = timing_run.path / "latency_samples.csv"
    raw_timing_rows = _read_csv(latency_path)
    timing_rows = _normalise_timing_rows(raw_timing_rows, timing_run.path)
    timing_variants = {row["variant"] for row in timing_rows}
    if timing_variants != output_variants:
        raise ValueError(
            "latency_samples.csv variants do not match timing manifest variants: "
            f"{sorted(timing_variants)} != {sorted(output_variants)}"
        )
    expected_points = {("qann_dense", 0)} | {
        (variant, timestep)
        for variant in output_variants - {"qann_dense"}
        for timestep in range(1, timesteps + 1)
    }
    actual_points = {(row["variant"], row["timestep"]) for row in timing_rows}
    if actual_points != expected_points:
        raise ValueError(
            "latency_samples.csv point coverage mismatch: "
            f"missing={sorted(expected_points - actual_points)}, "
            f"extra={sorted(actual_points - expected_points)}"
        )

    timing_summary_rows = _summary_rows(timing_rows, specs)
    source_latency_summary = _read_csv(timing_run.path / "latency_summary.csv")
    _compare_latency_summary(
        timing_summary_rows, source_latency_summary, timing_run.path
    )

    raw_backend_evidence = timing_run.checks.get("latency_backend_evidence")
    if not isinstance(raw_backend_evidence, Mapping):
        raise ValueError(
            f"{timing_run.label} checks.json has no latency_backend_evidence"
        )
    backend_evidence: dict[str, dict[str, Any]] = {}
    for variant in sorted(output_variants):
        evidence = raw_backend_evidence.get(variant)
        if not isinstance(evidence, dict) or "passed" not in evidence:
            raise ValueError(
                f"{timing_run.label} has no complete backend evidence for {variant}"
            )
        expected_samples = sum(
            row["variant"] == variant for row in timing_rows
        )
        if _integer(
            evidence.get("samples"), context=f"backend evidence {variant} samples"
        ) != expected_samples:
            raise ValueError(
                f"backend evidence sample count mismatch for {variant}: "
                f"expected {expected_samples}, got {evidence.get('samples')!r}"
            )
        backend_evidence[variant] = evidence

    frontier = benchmark.make_frontier(
        selected_accuracy,
        timing_rows,
        specs,
        accuracy_checks,
        backend_evidence=backend_evidence,
    )
    expected_frontier_points = 1 + (len(output_variants) - 1) * timesteps
    if len(frontier) != expected_frontier_points:
        raise RuntimeError(
            f"generated frontier has {len(frontier)} points, expected {expected_frontier_points}"
        )

    output_dir = Path(output_dir).expanduser().resolve()
    _ensure_output_directory(output_dir, (run.path for run in unique_runs))
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = {
        "latency_samples.csv": _copy_with_hash(
            latency_path, output_dir / "latency_samples.csv"
        ),
        "environment.json": _copy_with_hash(
            timing_run.path / "environment.json", output_dir / "environment.json"
        ),
        "timing_source_latency_summary.csv": _copy_with_hash(
            timing_run.path / "latency_summary.csv",
            output_dir / "timing_source_latency_summary.csv",
        ),
        "timing_source_summary.json": _copy_with_hash(
            timing_run.path / "summary.json",
            output_dir / "timing_source_summary.json",
        ),
    }

    benchmark.write_csv(
        output_dir / "accuracy_counts.csv", selected_accuracy, ACCURACY_FIELDS
    )
    benchmark.write_csv(
        output_dir / "latency_summary.csv",
        timing_summary_rows,
        LATENCY_SUMMARY_FIELDS,
    )
    benchmark.write_csv(output_dir / "frontier.csv", frontier, FRONTIER_FIELDS)

    failed_semantic_checks = sorted(
        key
        for group in (comparisons, prediction_comparisons)
        for key, value in group.items()
        if not bool(value["passed"])
    )
    failed_backend_evidence = sorted(
        variant
        for variant, evidence in backend_evidence.items()
        if not bool(evidence["passed"])
    )
    native_probes = timing_run.checks.get("native_sparse_tile_probes", {})
    runtime_snapshots = timing_run.checks.get("runtime_backend_snapshots", {})
    checks = {
        **accuracy_checks,
        "merge_contracts": {
            "checkpoint_sha256": checkpoint_sha256,
            "conversion": conversion,
            "accuracy_dataset": accuracy_contract,
            "accuracy_dataset_scope": "accuracy sources only",
            "timing_run_accuracy_dataset_used": False,
            "passed": True,
        },
        "baseline_correct_count_consistency": {
            "passed": True,
            "canonical_source": canonical_run.label,
            "compared_sources": compared_baselines,
            "signatures": {
                variant: [list(item) for item in signature]
                for variant, signature in baseline_signatures.items()
            },
        },
        "frontier_point_count": {
            "expected": expected_frontier_points,
            "actual": len(frontier),
            "passed": len(frontier) == expected_frontier_points,
        },
        "accuracy_sample_count": {
            "expected": accuracy_samples,
            "values": sorted({row["samples"] for row in selected_accuracy}),
            "passed": {row["samples"] for row in selected_accuracy}
            == {accuracy_samples},
        },
        "latency_sample_count": {
            "actual_rows": len(timing_rows),
            "source_check": timing_run.checks.get("latency_sample_count"),
            "passed": True,
        },
        "failed_semantic_checks": sorted(set(failed_semantic_checks)),
        "failed_backend_evidence": failed_backend_evidence,
        "latency_backend_evidence": backend_evidence,
        "native_sparse_tile_probes": {
            variant: native_probes[variant]
            for variant in output_variants
            if isinstance(native_probes, Mapping) and variant in native_probes
        },
        "runtime_backend_snapshots": {
            variant: runtime_snapshots[variant]
            for variant in output_variants
            if isinstance(runtime_snapshots, Mapping) and variant in runtime_snapshots
        },
        "release_eligible_points": sum(
            bool(row["release_eligible"]) for row in frontier
        ),
    }
    benchmark.write_json(output_dir / "checks.json", checks)

    timing_source_files = (
        "manifest.json",
        "checks.json",
        "summary.json",
        "environment.json",
        "accuracy_counts.csv",
        "latency_samples.csv",
        "latency_summary.csv",
    )
    accuracy_source_files = (
        "manifest.json",
        "checks.json",
        "summary.json",
        "accuracy_counts.csv",
    )
    provenance = {
        "timing_run": {
            "path": timing_run.label,
            "files": _artifact_hashes(timing_run.path, timing_source_files),
        },
        "accuracy_sources": {
            variant: {
                "path": run.label,
                "files": _artifact_hashes(run.path, accuracy_source_files),
            }
            for variant, run in sorted(source_runs.items())
        },
        "copied_artifacts": copied,
        "generated_artifacts": {
            "accuracy_counts.csv": {
                "source_variants": {
                    "qann_dense": canonical_run.label,
                    "snn_dense": canonical_run.label,
                    **{
                        variant: source_runs[variant].label
                        for variant in sorted(accelerated)
                    },
                }
            },
            "latency_summary.csv": {
                "input": "latency_samples.csv",
                "input_sha256": copied["latency_samples.csv"]["output_sha256"],
                "helper": "benchmark_deploy_frontier.latency_summary",
            },
            "frontier.csv": {
                "helper": "benchmark_deploy_frontier.make_frontier"
            },
        },
    }
    manifest = {
        "schema_version": 1,
        "artifact_kind": "merged_variant_parallel_deploy_frontier",
        "run_name": output_dir.name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command or "",
        "checkpoint": timing_run.manifest["checkpoint"],
        "conversion": conversion,
        "accuracy_dataset": accuracy_runs[0].manifest["accuracy_dataset"],
        "latency_dataset": timing_run.manifest.get("latency_dataset"),
        "latency_protocol": timing_run.manifest.get("latency_protocol"),
        "backend_selection": timing_run.manifest.get("backend_selection"),
        "variants": specs,
        "environment_file": "environment.json",
        "merge": {
            "canonical_accuracy_source": canonical_run.label,
            "output_variants": sorted(output_variants),
            "accuracy_ownership": {
                "qann_dense": canonical_run.label,
                "snn_dense": canonical_run.label,
                **{
                    variant: source_runs[variant].label
                    for variant in sorted(accelerated)
                },
            },
            "contract_validation": (
                "checkpoint SHA256, conversion object, accuracy sample count, "
                "accuracy seed, selected-indices SHA256, and QANN/dense correct counts"
            ),
        },
        "provenance": provenance,
        "dataset_provenance": {
            "accuracy": {
                "contract": accuracy_contract,
                "sources": sorted(run.label for run in accuracy_runs),
                "scope": "validated across accuracy sources only",
                "timing_run_accuracy_dataset_used": False,
            },
            "latency": {
                "contract": timing_run.manifest.get("latency_dataset"),
                "source": timing_run.label,
                "scope": "timing run only",
            },
        },
    }
    benchmark.write_json(output_dir / "manifest.json", manifest)
    artifacts = {
        "environment": "environment.json",
        "accuracy_counts": "accuracy_counts.csv",
        "latency_samples": "latency_samples.csv",
        "latency_summary": "latency_summary.csv",
        "frontier": "frontier.csv",
        "checks": "checks.json",
        "timing_source_latency_summary": "timing_source_latency_summary.csv",
        "timing_source_summary": "timing_source_summary.json",
    }
    summary = {
        "manifest": manifest,
        "artifacts": artifacts,
        "frontier": frontier,
        "checks": checks,
    }
    benchmark.write_json(output_dir / "summary.json", summary)
    return output_dir


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sources = parse_accuracy_sources(args.accuracy_source)
    command_argv = sys.argv if argv is None else [Path(__file__).name, *argv]
    output = merge_runs(
        Path(args.timing_run),
        sources,
        Path(args.output_dir),
        command=shlex.join(str(value) for value in command_argv),
    )
    print(f"ARTIFACT_DIR {output}", flush=True)


if __name__ == "__main__":
    main()
