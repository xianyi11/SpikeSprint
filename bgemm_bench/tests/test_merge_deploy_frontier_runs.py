from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_deploy_frontier as benchmark  # noqa: E402
import merge_deploy_frontier_runs as merger  # noqa: E402


TIMESTEPS = 2
CHECKPOINT_HASH = "a" * 64
INDICES_HASH = "b" * 64
VARIANTS = ("qann_dense", "snn_dense", "snn_sparse", "snn_bitpack")


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict], fields=None) -> None:
    fieldnames = list(fields or rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _accuracy_row(variant: str, timestep: int, offset: int = 0) -> dict:
    samples = 20
    if variant == "qann_dense":
        correct1, correct5 = 16, 19
        point_kind = "point"
    elif variant == "snn_dense":
        correct1, correct5 = 10 + timestep, 16 + timestep
        point_kind = "curve"
    else:
        correct1, correct5 = 10 + timestep + offset, 16 + timestep
        point_kind = "curve"
    return {
        "variant": variant,
        "display_name": benchmark.DISPLAY_NAMES[variant],
        "point_kind": point_kind,
        "timestep": timestep,
        "samples": samples,
        "correct1": correct1,
        "correct5": correct5,
        "top1_accuracy": 100.0 * correct1 / samples,
        "top5_accuracy": 100.0 * correct5 / samples,
        "eval_elapsed_s": 1.0 + timestep,
    }


def _baseline_rows() -> list[dict]:
    return [_accuracy_row("qann_dense", 0)] + [
        _accuracy_row("snn_dense", timestep)
        for timestep in range(1, TIMESTEPS + 1)
    ]


def _manifest(variants: tuple[str, ...]) -> dict:
    return {
        "schema_version": 1,
        "checkpoint": {
            "kind": "synthetic",
            "sha256": CHECKPOINT_HASH,
            "weight_bits": 5,
        },
        "conversion": {
            "timesteps": TIMESTEPS,
            "realization_steps": 2,
            "encoding": "analog",
            "readout": "cumulative_delta_logits",
        },
        "accuracy_dataset": {
            "path": "/synthetic/imagenet",
            "samples": 20,
            "seed": 7,
            "selected_indices_sha256": INDICES_HASH,
        },
        "latency_dataset": {
            "samples": 1,
            "seed": 8,
            "selected_indices_sha256": "c" * 64,
        },
        "latency_protocol": {"rounds": 1, "images": 1},
        "variants": {
            variant: {
                "uses_sparsity": "sparse" in variant,
                "uses_bitpack": "bitpack" in variant,
                "native_packed_compute": "bitpack" in variant,
                "release_eligible": True,
                "backend": f"synthetic_{variant}",
            }
            for variant in variants
        },
    }


def _semantic_check(passed: bool = True) -> dict:
    return {
        "passed": passed,
        "samples": 20,
        "max_abs_logit_diff": 0.0 if passed else 1.0,
    }


def _accuracy_checks(variant: str) -> dict:
    comparisons = {}
    predictions = {}
    if variant not in ("qann_dense", "snn_dense"):
        for timestep in range(1, TIMESTEPS + 1):
            key = f"{variant}:t{timestep}"
            passed = not (variant == "snn_bitpack" and timestep == TIMESTEPS)
            comparisons[key] = _semantic_check(passed)
            predictions[key] = {
                "passed": True,
                "samples": 20,
                "correct": 20,
            }
    return {
        "dense_variant_present": True,
        "comparisons_to_snn_dense": comparisons,
        "full_prediction_agreement_to_snn_dense": predictions,
        "final_timestep_comparisons_to_qann": {
            "snn_dense": _semantic_check(False),
            **(
                {variant: _semantic_check(False)}
                if variant not in ("qann_dense", "snn_dense")
                else {}
            ),
        },
    }


def _make_accuracy_run(root: Path, name: str, variant: str) -> Path:
    run = root / name
    run.mkdir()
    rows = _baseline_rows()
    if variant != "snn_dense":
        offset = 1 if variant == "snn_sparse" else 0
        rows.extend(
            _accuracy_row(variant, timestep, offset)
            for timestep in range(1, TIMESTEPS + 1)
        )
    _write_json(run / "manifest.json", _manifest(tuple({*VARIANTS, variant})))
    _write_json(run / "checks.json", _accuracy_checks(variant))
    _write_csv(run / "accuracy_counts.csv", rows, merger.ACCURACY_FIELDS)
    _write_json(run / "summary.json", {"source": variant})
    return run


def _timing_rows() -> list[dict]:
    rows = []
    points = [("qann_dense", 0)] + [
        (variant, timestep)
        for variant in VARIANTS
        if variant != "qann_dense"
        for timestep in range(1, TIMESTEPS + 1)
    ]
    for order, (variant, timestep) in enumerate(points):
        rows.append(
            {
                "round": 0,
                "order": order,
                "image_position": 0,
                "image_id": 100,
                "target": 1,
                "variant": variant,
                "timestep": timestep,
                "wall_ms": 2.0 + order,
                "cuda_ms": 1.5 + order,
                "prediction": 1,
                "top1_correct": 1,
            }
        )
    return rows


def _make_timing_run(root: Path) -> Path:
    run = root / "timing"
    run.mkdir()
    manifest = _manifest(VARIANTS)
    _write_json(run / "manifest.json", manifest)
    _write_csv(run / "accuracy_counts.csv", _baseline_rows(), merger.ACCURACY_FIELDS)
    timing_rows = _timing_rows()
    _write_csv(run / "latency_samples.csv", timing_rows)
    specs = manifest["variants"]
    summary_rows = merger._summary_rows(timing_rows, specs)
    _write_csv(
        run / "latency_summary.csv",
        summary_rows,
        merger.LATENCY_SUMMARY_FIELDS,
    )
    evidence = {}
    for variant in VARIANTS:
        evidence[variant] = {
            "passed": True,
            "samples": sum(row["variant"] == variant for row in timing_rows),
            "failed_samples": [],
            "scope": "synthetic",
        }
    checks = {
        **_accuracy_checks("snn_dense"),
        "latency_backend_evidence": evidence,
        "latency_sample_count": {
            "actual_rows": len(timing_rows),
            "expected_rows": len(timing_rows),
            "passed": True,
        },
        "runtime_backend_snapshots": {
            variant: {"variant": variant} for variant in VARIANTS[1:]
        },
    }
    _write_json(run / "checks.json", checks)
    _write_json(run / "environment.json", {"gpu": "synthetic"})
    _write_json(run / "summary.json", {"source": "timing"})
    return run


def _make_sources(tmp_path: Path):
    timing = _make_timing_run(tmp_path)
    dense = _make_accuracy_run(tmp_path, "accuracy_dense", "snn_dense")
    sparse = _make_accuracy_run(tmp_path, "accuracy_sparse", "snn_sparse")
    bitpack = _make_accuracy_run(tmp_path, "accuracy_bitpack", "snn_bitpack")
    return timing, dense, sparse, bitpack


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_merge_builds_one_qann_point_and_all_snn_curves(tmp_path):
    timing, dense, sparse, bitpack = _make_sources(tmp_path)
    output = merger.merge_runs(
        timing,
        {
            "snn_dense": dense,
            "snn_sparse": sparse,
            "snn_bitpack": bitpack,
        },
        tmp_path / "merged",
        command="synthetic merge",
    )

    accuracy = _read_rows(output / "accuracy_counts.csv")
    assert len(accuracy) == 1 + 3 * TIMESTEPS
    assert sum(row["variant"] == "qann_dense" for row in accuracy) == 1
    sparse_t1 = next(
        row
        for row in accuracy
        if row["variant"] == "snn_sparse" and row["timestep"] == "1"
    )
    assert sparse_t1["correct1"] == "12"

    frontier = _read_rows(output / "frontier.csv")
    assert len(frontier) == len(accuracy)
    failed_bitpack = next(
        row
        for row in frontier
        if row["variant"] == "snn_bitpack" and row["timestep"] == "2"
    )
    assert failed_bitpack["semantic_check_passed"] == "False"
    assert failed_bitpack["release_eligible"] == "False"

    assert (output / "latency_samples.csv").read_bytes() == (
        timing / "latency_samples.csv"
    ).read_bytes()
    assert (output / "environment.json").read_bytes() == (
        timing / "environment.json"
    ).read_bytes()
    assert (output / "timing_source_latency_summary.csv").read_bytes() == (
        timing / "latency_summary.csv"
    ).read_bytes()

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    copied = manifest["provenance"]["copied_artifacts"]
    assert copied["latency_samples.csv"]["byte_for_byte_copy"] is True
    assert (
        copied["latency_samples.csv"]["source_sha256"]
        == benchmark.sha256_file(timing / "latency_samples.csv")
    )
    assert manifest["merge"]["canonical_accuracy_source"] == str(dense.resolve())

    checks = json.loads((output / "checks.json").read_text(encoding="utf-8"))
    assert checks["merge_contracts"]["passed"] is True
    assert checks["baseline_correct_count_consistency"]["passed"] is True
    assert checks["failed_semantic_checks"] == ["snn_bitpack:t2"]


def test_timing_smoke_accuracy_cohort_is_not_an_accuracy_contract_source(tmp_path):
    timing, dense, sparse, bitpack = _make_sources(tmp_path)
    timing_manifest_path = timing / "manifest.json"
    timing_manifest = json.loads(timing_manifest_path.read_text(encoding="utf-8"))
    timing_manifest["accuracy_dataset"].update(
        {
            "samples": 10,
            "seed": 1234,
            "selected_indices_sha256": "f" * 64,
        }
    )
    _write_json(timing_manifest_path, timing_manifest)

    output = merger.merge_runs(
        timing,
        {
            "snn_dense": dense,
            "snn_sparse": sparse,
            "snn_bitpack": bitpack,
        },
        tmp_path / "merged-different-timing-accuracy",
    )

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    datasets = manifest["dataset_provenance"]
    assert datasets["accuracy"]["contract"] == {
        "samples": 20,
        "seed": 7,
        "selected_indices_sha256": INDICES_HASH,
    }
    assert datasets["accuracy"]["timing_run_accuracy_dataset_used"] is False
    assert datasets["latency"]["source"] == str(timing.resolve())
    assert datasets["latency"]["contract"] == timing_manifest["latency_dataset"]

    checks = json.loads((output / "checks.json").read_text(encoding="utf-8"))
    assert checks["merge_contracts"]["accuracy_dataset_scope"] == (
        "accuracy sources only"
    )
    assert checks["merge_contracts"]["timing_run_accuracy_dataset_used"] is False


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("checkpoint", "checkpoint SHA256 mismatch"),
        ("conversion", "conversion contract mismatch"),
        ("samples", "accuracy dataset contract"),
        ("seed", "accuracy dataset contract"),
        ("indices", "accuracy dataset contract"),
        ("baseline", "qann_dense correct counts mismatch"),
    ),
)
def test_merge_rejects_cross_run_contract_or_baseline_mismatch(
    tmp_path, mutation, message
):
    timing, dense, sparse, bitpack = _make_sources(tmp_path)
    if mutation == "baseline":
        rows = _read_rows(sparse / "accuracy_counts.csv")
        rows[0]["correct1"] = "15"
        rows[0]["top1_accuracy"] = "75.0"
        _write_csv(sparse / "accuracy_counts.csv", rows, merger.ACCURACY_FIELDS)
    else:
        manifest_path = sparse / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if mutation == "checkpoint":
            manifest["checkpoint"]["sha256"] = "d" * 64
        elif mutation == "conversion":
            manifest["conversion"]["encoding"] = "rate"
        elif mutation == "samples":
            manifest["accuracy_dataset"]["samples"] = 21
        elif mutation == "seed":
            manifest["accuracy_dataset"]["seed"] = 99
        elif mutation == "indices":
            manifest["accuracy_dataset"]["selected_indices_sha256"] = "e" * 64
        _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match=message):
        merger.merge_runs(
            timing,
            {
                "snn_dense": dense,
                "snn_sparse": sparse,
                "snn_bitpack": bitpack,
            },
            tmp_path / "merged",
        )


def test_merge_rejects_missing_variant_source_and_missing_semantic_check(tmp_path):
    timing, dense, sparse, bitpack = _make_sources(tmp_path)
    with pytest.raises(ValueError, match="missing accuracy sources: snn_bitpack"):
        merger.merge_runs(
            timing,
            {"snn_dense": dense, "snn_sparse": sparse},
            tmp_path / "missing-source",
        )

    checks_path = bitpack / "checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    del checks["comparisons_to_snn_dense"]["snn_bitpack:t2"]
    _write_json(checks_path, checks)
    with pytest.raises(ValueError, match="missing comparisons_to_snn_dense.snn_bitpack:t2"):
        merger.merge_runs(
            timing,
            {
                "snn_dense": dense,
                "snn_sparse": sparse,
                "snn_bitpack": bitpack,
            },
            tmp_path / "missing-check",
        )


def test_accuracy_source_parser_rejects_duplicates_and_bad_variants(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        merger.parse_accuracy_sources(
            [f"snn_dense={tmp_path}", f"snn_dense={tmp_path}"]
        )
    with pytest.raises(ValueError, match="unsupported"):
        merger.parse_accuracy_sources([f"qann_dense={tmp_path}"])
    with pytest.raises(ValueError, match="expected VARIANT=DIR"):
        merger.parse_accuracy_sources(["snn_dense"])
