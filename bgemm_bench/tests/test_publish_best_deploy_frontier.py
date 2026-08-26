from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import publish_best_deploy_frontier as publisher  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_indices(indices: tuple[int, ...]) -> str:
    payload = ",".join(str(index) for index in indices).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_diagnostic(
    root: Path,
    name: str,
    checkpoint_sha256: str,
    timesteps: int,
) -> tuple[Path, Path]:
    directory = root / f"{name}-semantic-evidence"
    directory.mkdir()
    plot = directory / "dense_bitpack_semantic_diffs.png"
    plot.write_bytes(b"\x89PNG\r\n\x1a\nsemantic-fixture")
    diagnostic = {
        "schema_version": 1,
        "checkpoint": {"sha256": checkpoint_sha256},
        "configuration": {
            "bitpack_backend": "native_w4a2",
            "realization_steps": 2,
            "tf32": False,
            "timesteps": timesteps,
        },
        "conclusion_gates": {
            "dense_and_native_share_identical_numerical_trajectory": False,
            "native_fused_is_direct_bit_exact": True,
            "native_integer_planes_are_exact": True,
            "same_input_stbif_is_exact_at_first_boundary": True,
            "transport_is_bit_exact": True,
        },
        "plot": plot.name,
    }
    path = directory / "diagnostic.json"
    _write_json(path, diagnostic)
    return path, plot


def _make_sparse_diagnostic(
    root: Path,
    name: str,
    checkpoint_sha256: str,
    timesteps: int,
) -> tuple[Path, Path]:
    directory = root / f"{name}-sparse-semantic-evidence"
    directory.mkdir()
    plot = directory / "sparse_dense_semantics.png"
    plot.write_bytes(b"\x89PNG\r\n\x1a\nsparse-semantic-fixture")
    diagnostic = {
        "schema_version": 1,
        "checkpoint": {"sha256": checkpoint_sha256},
        "configuration": {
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
            "tf32_cudnn": False,
            "tf32_matmul": False,
            "timestep_execution": "strict_sequential",
            "timesteps": timesteps,
        },
        "conclusion_gates": {
            gate: True for gate in publisher.SPARSE_DIAGNOSTIC_GATES
        },
        "coverage_keys": [
            f"snn_sparse:t{timestep}"
            for timestep in range(1, timesteps + 1)
        ],
        "plot": plot.name,
    }
    path = directory / "diagnostic.json"
    _write_json(path, diagnostic)
    return path, plot


def _frontier_rows(
    wall_times: dict[int, float],
    *,
    combined_wall_times: dict[int, float] | None,
    samples: int,
    timesteps: int,
    experimental: bool,
    failed_semantic: set[str],
    latency_samples: int,
    latency_images: int,
) -> list[dict]:
    rows = []
    for variant in publisher.ALL_VARIANTS:
        points = (0,) if variant == "qann_dense" else range(1, timesteps + 1)
        sparse, bitpack = publisher.VARIANT_FEATURES[variant]
        for timestep in points:
            key = f"{variant}:t{timestep}"
            if variant == "qann_dense":
                wall_time = 7.0
            elif variant == "snn_bitpack":
                wall_time = wall_times[timestep]
            elif variant == "snn_sparse_bitpack" and combined_wall_times is not None:
                wall_time = combined_wall_times[timestep]
            else:
                wall_time = wall_times[timestep] + {
                    "snn_dense": 8.0,
                    "snn_sparse": 12.0,
                    "snn_sparse_bitpack": 1.0,
                }[variant]
            rows.append(
                {
                    "variant": variant,
                    "timestep": timestep,
                    "samples": samples,
                    "correct1": 700 + 10 * timestep,
                    "correct5": 900 + 10 * timestep,
                    "top1_accuracy": 70.0 + timestep,
                    "top5_accuracy": 90.0 + timestep,
                    "latency_samples": latency_samples,
                    "latency_image_clusters": latency_images,
                    "avg_wall_time_ms": wall_time,
                    "uses_sparsity": sparse,
                    "uses_bitpack": bitpack,
                    "native_packed_compute": bitpack,
                    "semantic_check_passed": key not in failed_semantic,
                    "backend_evidence_passed": True,
                    "release_eligible": (
                        True if variant == "qann_dense" else not experimental
                    ),
                    "backend": (
                        "native_tensor_core"
                        if bitpack
                        else f"{variant}_reference"
                    ),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_run(
    root: Path,
    name: str,
    *,
    wall_times: dict[int, float] | None = None,
    combined_wall_times: dict[int, float] | None = None,
    created_utc: str = "2026-07-23T12:00:00Z",
    experimental: bool = True,
    include_diagnostic: bool = True,
    accuracy_hash: str = "a" * 64,
    latency_image_ids: tuple[int, int, int] = (101, 202, 303),
    latency_rounds: int = 5,
    checkpoint_bytes: bytes = b"checkpoint-fixture",
    gpu_name: str = "NVIDIA GeForce RTX 4090",
    tf32: bool = False,
) -> Path:
    timesteps = 4
    samples = 1000
    latency_hash = _hash_indices(latency_image_ids)
    wall_times = wall_times or {1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0}
    run = root / name
    run.mkdir()
    checkpoint = root / f"{name}-checkpoint.pt"
    checkpoint.write_bytes(checkpoint_bytes)
    checkpoint_sha256 = _sha256(checkpoint)
    failed_semantic = (
        {
            "snn_bitpack:t2",
            "snn_sparse:t2",
            "snn_sparse_bitpack:t2",
        }
        if experimental
        else set()
    )
    rows = _frontier_rows(
        wall_times,
        combined_wall_times=combined_wall_times,
        samples=samples,
        timesteps=timesteps,
        experimental=experimental,
        failed_semantic=failed_semantic,
        latency_samples=latency_rounds * 3,
        latency_images=3,
    )
    frontier = run / "frontier.csv"
    _write_csv(frontier, rows)

    variants = {}
    for variant in publisher.ALL_VARIANTS:
        sparse, bitpack = publisher.VARIANT_FEATURES[variant]
        variants[variant] = {
            "backend": "native_tensor_core" if bitpack else f"{variant}_reference",
            "native_packed_compute": bitpack,
            "release_eligible": (
                True if variant == "qann_dense" else not experimental
            ),
            "uses_bitpack": bitpack,
            "uses_sparsity": sparse,
        }
        if variant != "qann_dense":
            variants[variant].update(
                {
                    "activation_contract": "A2_ternary_signed",
                    "future_input": False,
                    "observable_state_transitions_per_step": 1,
                    "temporal_merge": False,
                    "timestep_execution": "strict_sequential",
                }
            )
    manifest = {
        "schema_version": 1,
        "run_name": f"{name}-formal-deploy-frontier",
        "command": "scripts/benchmark_deploy_frontier.py --formal",
        "created_utc": created_utc,
        "environment_file": "environment.json",
        "accuracy_dataset": {
            "path": "/datasets/imagenet/val",
            "samples": samples,
            "seed": 0,
            "selected_indices_sha256": accuracy_hash,
            "selection": "stratified",
        },
        "latency_dataset": {
            "input_residency": "cuda:0",
            "path": "/datasets/imagenet/val",
            "samples": 3,
            "seed": 1,
            "selected_indices_sha256": latency_hash,
            "selection": "stratified",
        },
        "latency_protocol": {
            "activation_contract": "A2_ternary_signed",
            "batch_size": 1,
            "future_input": False,
            "images": 3,
            "metric": "arithmetic mean fixed-horizon wall time",
            "observable_state_transitions_per_step": 1,
            "rounds": latency_rounds,
            "temporal_merge": False,
            "timestep_execution": "strict_sequential",
            "warmup": 1,
        },
        "conversion": {
            "activation_contract": "A2_ternary_signed",
            "encoding": "analog",
            "future_input": False,
            "observable_state_transitions_per_step": 1,
            "readout": "cumulative_delta_logits",
            "realization_steps": 2,
            "temporal_merge": False,
            "timestep_execution": "strict_sequential",
            "timesteps": timesteps,
        },
        "checkpoint": {
            "kind": "compact_quantized_checkpoint_v2",
            "path": str(checkpoint),
            "sha256": checkpoint_sha256,
            "source_sha256": "c" * 64,
            "weight_bits": 4,
            "weight_granularity": "per_channel",
            "weight_scope": "block",
        },
        "backend_selection": {
            "bitpack_backend": "native_w4a2",
            "native_aa_mode": "imma",
        },
        "variants": variants,
    }
    expected_points = len(rows)
    latency_per_point = latency_rounds * 3
    raw_latency_rows = expected_points * latency_per_point
    checks = {
        "accuracy_sample_count": {
            "expected": samples,
            "passed": True,
            "values": [samples],
        },
        "dense_variant_present": True,
        "failed_backend_evidence": [],
        "failed_semantic_checks": sorted(failed_semantic),
        "comparisons_to_snn_dense": {
            f"{variant}:t{timestep}": {
                "passed": f"{variant}:t{timestep}" not in failed_semantic
            }
            for variant in publisher.SNN_VARIANTS
            if variant != "snn_dense"
            for timestep in range(1, timesteps + 1)
        },
        "full_prediction_agreement_to_snn_dense": {
            f"{variant}:t{timestep}": {
                "passed": f"{variant}:t{timestep}" not in failed_semantic
            }
            for variant in publisher.SNN_VARIANTS
            if variant != "snn_dense"
            for timestep in range(1, timesteps + 1)
        },
        "frontier_point_count": {
            "actual": expected_points,
            "expected": expected_points,
            "passed": True,
        },
        "latency_backend_evidence": {
            variant: {
                "failed_samples": [],
                "passed": True,
                "samples": (
                    latency_per_point
                    if variant == "qann_dense"
                    else latency_per_point * timesteps
                ),
            }
            for variant in publisher.ALL_VARIANTS
        },
        "latency_sample_count": {
            "actual_rows": raw_latency_rows,
            "expected_rows": raw_latency_rows,
            "passed": True,
        },
    }
    if experimental and include_diagnostic:
        bitpack_diagnostic, _plot = _make_diagnostic(
            root, name, checkpoint_sha256, timesteps
        )
        sparse_diagnostic, _sparse_plot = _make_sparse_diagnostic(
            root, name, checkpoint_sha256, timesteps
        )
        checks["semantic_diagnostics"] = {
            "dense_bitpack_semantic_audit": {
                "covers_failed_semantic_checks": ["snn_bitpack:t2"],
                "passed": True,
                "path": os.path.relpath(bitpack_diagnostic, start=run),
                "sha256": _sha256(bitpack_diagnostic),
            },
            "sparse_dense_semantic_audit": {
                "covers_failed_semantic_checks": ["snn_sparse:t2"],
                "passed": True,
                "path": os.path.relpath(sparse_diagnostic, start=run),
                "sha256": _sha256(sparse_diagnostic),
            },
        }

    accuracy_rows = [
        {
            field: row[field]
            for field in (
                "variant",
                "timestep",
                "samples",
                "correct1",
                "correct5",
                "top1_accuracy",
                "top5_accuracy",
            )
        }
        for row in rows
    ]
    _write_csv(run / "accuracy_counts.csv", accuracy_rows)
    latency_rows = []
    for row in rows:
        timestep = max(int(row["timestep"]), 1)
        bitpack = bool(row["uses_bitpack"])
        combined = row["variant"] == "snn_sparse_bitpack"
        for round_index in range(latency_rounds):
            for image_position, image_id in enumerate(latency_image_ids):
                native_aw = 48 * timestep if bitpack else 0
                sparse_aw = 12 * timestep if combined else 0
                latency_rows.append(
                    {
                        "round": round_index,
                        "image_position": image_position,
                        "image_id": image_id,
                        "target": image_position + 10,
                        "variant": row["variant"],
                        "timestep": row["timestep"],
                        "wall_ms": row["avg_wall_time_ms"],
                        "linear_calls": 49 * timestep if bitpack else 0,
                        "qk_calls": 12 * timestep if bitpack else 0,
                        "av_calls": 12 * timestep if bitpack else 0,
                        "bitpack_roundtrips": 0,
                        "bitpack_input_elements": 1000 * timestep if bitpack else 0,
                        "bitpack_bytes": 500 * timestep if bitpack else 0,
                        "native_aw_linear_calls": native_aw,
                        "native_sparse_aw_linear_calls": sparse_aw,
                        "native_dense_aw_linear_calls": native_aw - sparse_aw,
                        "native_activation_pack_calls": native_aw,
                        "native_activation_packed_bytes": (
                            500 * timestep if bitpack else 0
                        ),
                        "native_weight_pack_calls": 0,
                        "native_weight_cache_hits": native_aw,
                        "native_weight_cache_misses": 0,
                        "native_dense_fallback_calls": timestep if bitpack else 0,
                        "native_bitpack_boundary_calls": (
                            49 * timestep if bitpack else 0
                        ),
                        "native_aa_calls": 12 * timestep if bitpack else 0,
                        "native_aa_imma_calls": 12 * timestep if bitpack else 0,
                        "native_aa_code_input_calls": (
                            12 * timestep if bitpack else 0
                        ),
                        "native_qkv_stbif_calls": (
                            12 * timestep if bitpack else 0
                        ),
                    }
                )
    _write_csv(run / "latency_samples.csv", latency_rows)
    latency_summary_rows = [
        {
            "variant": row["variant"],
            "timestep": row["timestep"],
            "latency_samples": latency_per_point,
            "latency_image_clusters": 3,
            "avg_wall_time_ms": row["avg_wall_time_ms"],
        }
        for row in rows
    ]
    _write_csv(run / "latency_summary.csv", latency_summary_rows)

    summary = {
        "artifacts": {
            "accuracy_counts": "accuracy_counts.csv",
            "checks": "checks.json",
            "environment": "environment.json",
            "frontier": "frontier.csv",
            "latency_samples": "latency_samples.csv",
            "latency_summary": "latency_summary.csv",
        },
        "checks": checks,
        "frontier": rows,
        "manifest": manifest,
    }
    _write_json(run / "manifest.json", manifest)
    _write_json(run / "checks.json", checks)
    _write_json(run / "summary.json", summary)
    _write_json(
        run / "environment.json",
        {
            "cuda_runtime": "12.1",
            "cudnn_version": 90100,
            "gpu": {
                "compute_capability": "8.9",
                "name": gpu_name,
                "total_memory_bytes": 24_000_000_000,
            },
            "nvidia_smi_start_snapshot": [
                {"driver_version": "535.309.01", "index": "0"}
            ],
            "platform": "Linux-fixture",
            "python": "3.12.9",
            "torch": "2.5.1+cu121",
            "torchvision": "0.20.1+cu121",
            "tf32": tf32,
        },
    )
    (run / "notes.txt").write_text("formal fixture\n", encoding="ascii")
    plot = run / "deploy_frontier.png"
    plot.write_bytes(b"\x89PNG\r\n\x1a\nfrontier-fixture")
    _write_json(
        run / "deploy_frontier.png.json",
        {
            "frontier_sha256": _sha256(frontier),
            "selected_points": expected_points,
            "variants": list(publisher.SNN_VARIANTS),
        },
    )
    return run


def _replace_json(path: Path, callback) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    callback(value)
    _write_json(path, value)


def test_publish_and_check_validated_experimental_fixture(tmp_path):
    run = _make_run(tmp_path, "candidate-a")
    output = tmp_path / "canonical" / "best"
    selected = publisher.validate_run(run)

    assert selected.publication_status == "validated_experimental"
    best = publisher.publish(
        selected,
        [selected],
        output,
        discovery_root=tmp_path,
        now=datetime(2026, 7, 23, 14, 0, tzinfo=timezone.utc),
    )

    assert best["source"]["relative_path"] != str(run)
    assert not Path(best["source"]["relative_path"]).is_absolute()
    assert best["publication"]["status"] == "validated_experimental"
    assert best["selection"]["selected"]["wall_time_vector_ms"] == [
        41.0,
        31.0,
        21.0,
        11.0,
    ]
    assert best["selection"]["selected"]["bitpack_wall_time_vector_ms"] == [
        40.0,
        30.0,
        20.0,
        10.0,
    ]
    assert (output / "BEST.json").is_file()
    assert (output / "README.md").is_file()
    assert (
        output
        / "diagnostics"
        / "dense_bitpack_semantic_audit"
        / "diagnostic.json"
    ).is_file()
    readme = (output / "README.md").read_text(encoding="ascii")
    assert "validated experimental, not release eligible" in readme
    assert publisher.check_publication(
        output, discovery_root=tmp_path
    )["valid"] is True


def test_release_eligible_fixture_needs_no_experimental_diagnostic(tmp_path):
    run = _make_run(
        tmp_path,
        "release-candidate",
        experimental=False,
        include_diagnostic=False,
    )
    validated = publisher.validate_run(run)
    assert validated.publication_status == "release_eligible"


def test_default_score_is_combined_then_bitpack_t4_t1_then_newest(tmp_path):
    slower_t4 = _make_run(
        tmp_path,
        "candidate-slower-t4",
        wall_times={1: 1.0, 2: 2.0, 3: 3.0, 4: 40.0},
    )
    faster_t4 = _make_run(
        tmp_path,
        "candidate-faster-t4",
        wall_times={1: 100.0, 2: 90.0, 3: 80.0, 4: 39.0},
    )
    first = publisher.validate_run(slower_t4)
    second = publisher.validate_run(faster_t4)
    assert publisher.choose_best([first, second]).path == faster_t4.resolve()

    faster_bitpack_slower_combined = _make_run(
        tmp_path,
        "candidate-faster-bitpack-slower-combined",
        wall_times={1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0},
        combined_wall_times={1: 51.0, 2: 61.0, 3: 71.0, 4: 81.0},
    )
    slower_bitpack_faster_combined = _make_run(
        tmp_path,
        "candidate-slower-bitpack-faster-combined",
        wall_times={1: 101.0, 2: 102.0, 3: 103.0, 4: 104.0},
        combined_wall_times={1: 50.0, 2: 60.0, 3: 70.0, 4: 80.0},
    )
    assert publisher.choose_best(
        [
            publisher.validate_run(faster_bitpack_slower_combined),
            publisher.validate_run(slower_bitpack_faster_combined),
        ]
    ).path == slower_bitpack_faster_combined.resolve()

    older = _make_run(
        tmp_path,
        "candidate-older",
        created_utc="2026-07-23T10:00:00Z",
    )
    newer = _make_run(
        tmp_path,
        "candidate-newer",
        created_utc="2026-07-23T11:00:00Z",
    )
    assert publisher.choose_best(
        [publisher.validate_run(older), publisher.validate_run(newer)]
    ).path == newer.resolve()


def test_publish_and_check_reject_non_best_candidate(tmp_path):
    old_best = _make_run(
        tmp_path,
        "candidate-old-best",
        wall_times={1: 10.0, 2: 20.0, 3: 30.0, 4: 39.0},
    )
    slower = _make_run(tmp_path, "candidate-slower")
    old_validated = publisher.validate_run(old_best)
    slower_validated = publisher.validate_run(slower)
    output = tmp_path / "canonical" / "best"

    with pytest.raises(publisher.ContractError, match="requested source is not best"):
        publisher.publish(
            slower_validated,
            [],
            output,
            discovery_root=tmp_path,
        )
    publisher.publish(
        old_validated,
        [old_validated, slower_validated],
        output,
        discovery_root=tmp_path,
    )
    new_best = _make_run(
        tmp_path,
        "candidate-new-best",
        wall_times={1: 10.0, 2: 20.0, 3: 30.0, 4: 38.0},
    )
    with pytest.raises(publisher.ContractError, match="not best among candidates"):
        publisher.check_publication(output, discovery_root=tmp_path)


@pytest.mark.parametrize(
    "difference",
    (
        "checkpoint",
        "accuracy_cohort",
        "latency_cohort",
        "protocol",
        "environment",
        "tf32",
    ),
)
def test_candidates_must_share_checkpoint_cohort_and_protocol(
    tmp_path, difference
):
    baseline = _make_run(tmp_path, "candidate-baseline")
    kwargs = {}
    if difference == "checkpoint":
        kwargs["checkpoint_bytes"] = b"different-checkpoint"
    elif difference == "accuracy_cohort":
        kwargs["accuracy_hash"] = "d" * 64
    elif difference == "latency_cohort":
        # _make_run derives the cohort hash from the image ids, so vary those; passing a
        # `latency_hash` was a TypeError and this parameterization never ran.
        kwargs["latency_image_ids"] = (404, 505, 606)
    elif difference == "protocol":
        kwargs["latency_rounds"] = 7
    elif difference == "environment":
        kwargs["gpu_name"] = "NVIDIA H100 80GB HBM3"
    else:
        kwargs["tf32"] = True
    incompatible = _make_run(tmp_path, f"candidate-{difference}", **kwargs)

    with pytest.raises(publisher.ContractError, match="not comparable"):
        publisher.choose_best(
            [
                publisher.validate_run(baseline),
                publisher.validate_run(incompatible),
            ]
        )


def test_check_detects_publication_tamper_and_source_staleness(tmp_path):
    run = _make_run(tmp_path, "candidate-integrity")
    selected = publisher.validate_run(run)
    output = tmp_path / "canonical" / "best"
    publisher.publish(
        selected, [selected], output, discovery_root=tmp_path
    )

    with (output / "notes.txt").open("a", encoding="ascii") as handle:
        handle.write("tampered\n")
    with pytest.raises(publisher.ContractError, match="file size changed"):
        publisher.check_publication(output, discovery_root=tmp_path)

    publisher.publish(
        publisher.validate_run(run),
        [publisher.validate_run(run)],
        output,
        discovery_root=tmp_path,
    )
    with (run / "notes.txt").open("a", encoding="ascii") as handle:
        handle.write("source changed\n")
    with pytest.raises(publisher.ContractError, match="source run is stale"):
        publisher.check_publication(output, discovery_root=tmp_path)


def test_rejects_smoke_aborted_incomplete_and_backend_failure(tmp_path):
    smoke = _make_run(tmp_path, "candidate-smoke")
    with pytest.raises(publisher.ContractError, match="smoke"):
        publisher.validate_run(smoke)

    aborted = _make_run(tmp_path, "candidate-aborted")
    (aborted / "ABORTED.md").write_text("interrupted\n", encoding="ascii")
    with pytest.raises(publisher.ContractError, match="ABORTED"):
        publisher.validate_run(aborted)

    incomplete = _make_run(tmp_path, "candidate-incomplete")
    rows = list(csv.DictReader((incomplete / "frontier.csv").open()))
    _write_csv(incomplete / "frontier.csv", rows[:-1])
    with pytest.raises(publisher.ContractError, match="incomplete frontier"):
        publisher.validate_run(incomplete)

    failed_backend = _make_run(tmp_path, "candidate-backend-failure")
    _replace_json(
        failed_backend / "checks.json",
        lambda value: value.__setitem__(
            "failed_backend_evidence", ["snn_bitpack"]
        ),
    )
    checks = json.loads((failed_backend / "checks.json").read_text())
    _replace_json(
        failed_backend / "summary.json",
        lambda value: value.__setitem__("checks", checks),
    )
    with pytest.raises(publisher.ContractError, match="failed_backend_evidence"):
        publisher.validate_run(failed_backend)


def test_experimental_requires_hashed_diagnostic_and_gate_coverage(tmp_path):
    missing = _make_run(
        tmp_path,
        "candidate-no-diagnostic",
        include_diagnostic=False,
    )
    with pytest.raises(publisher.ContractError, match="semantic_diagnostics"):
        publisher.validate_run(missing)

    broken = _make_run(tmp_path, "candidate-broken-diagnostic")
    checks = json.loads((broken / "checks.json").read_text())
    reference = checks["semantic_diagnostics"]["dense_bitpack_semantic_audit"]
    diagnostic = (broken / reference["path"]).resolve()
    _replace_json(
        diagnostic,
        lambda value: value["conclusion_gates"].__setitem__(
            "native_integer_planes_are_exact", False
        ),
    )
    reference["sha256"] = _sha256(diagnostic)
    _write_json(broken / "checks.json", checks)
    _replace_json(
        broken / "summary.json",
        lambda value: value.__setitem__("checks", checks),
    )
    with pytest.raises(publisher.ContractError, match="failed gates"):
        publisher.validate_run(broken)

    trajectory = _make_run(tmp_path, "candidate-trajectory-gate")
    checks = json.loads((trajectory / "checks.json").read_text())
    reference = checks["semantic_diagnostics"]["dense_bitpack_semantic_audit"]
    diagnostic = (trajectory / reference["path"]).resolve()
    _replace_json(
        diagnostic,
        lambda value: value["conclusion_gates"].__setitem__(
            "dense_and_native_share_identical_numerical_trajectory", True
        ),
    )
    reference["sha256"] = _sha256(diagnostic)
    _write_json(trajectory / "checks.json", checks)
    _replace_json(
        trajectory / "summary.json",
        lambda value: value.__setitem__("checks", checks),
    )
    with pytest.raises(publisher.ContractError, match="document trajectory divergence"):
        publisher.validate_run(trajectory)


@pytest.mark.parametrize(
    "field",
    (
        "comparison_group",
        "selection_rule",
        "frontier_summary",
        "failed_semantics",
        "diagnostics",
    ),
)
def test_check_rebuilds_all_best_metadata_from_source(tmp_path, field):
    run = _make_run(tmp_path, f"candidate-best-tamper-{field}")
    selected = publisher.validate_run(run)
    output = tmp_path / "canonical" / "best"
    publisher.publish(
        selected, [], output, discovery_root=tmp_path
    )
    best_path = output / "BEST.json"
    best = json.loads(best_path.read_text(encoding="utf-8"))
    if field == "comparison_group":
        best["comparison_group"]["environment"]["gpu"]["name"] = "forged"
    elif field == "selection_rule":
        best["selection"]["rule"]["method"] = "caller-selected"
    elif field == "frontier_summary":
        best["frontier_summary"]["point_count"] = 1
    elif field == "failed_semantics":
        best["semantic_evidence"]["failed_semantic_checks"] = []
    else:
        best["semantic_evidence"]["diagnostics"] = []
    _write_json(best_path, best)

    with pytest.raises(
        publisher.ContractError,
        match="canonical metadata|diagnostic",
    ):
        publisher.check_publication(output, discovery_root=tmp_path)


def test_checkpoint_and_external_diagnostic_plot_must_remain_fresh(tmp_path):
    run = _make_run(tmp_path, "candidate-external-freshness")
    selected = publisher.validate_run(run)
    output = tmp_path / "canonical" / "best"
    publisher.publish(selected, [], output, discovery_root=tmp_path)

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = Path(manifest["checkpoint"]["path"])
    checkpoint.unlink()
    with pytest.raises(publisher.ContractError, match="checkpoint file is unavailable"):
        publisher.check_publication(output, discovery_root=tmp_path)

    checkpoint.write_bytes(b"checkpoint-fixture")
    checks = json.loads((run / "checks.json").read_text(encoding="utf-8"))
    reference = checks["semantic_diagnostics"]["dense_bitpack_semantic_audit"]
    diagnostic_path = (run / reference["path"]).resolve()
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    plot_path = diagnostic_path.parent / diagnostic["plot"]
    plot_path.write_bytes(b"\x89PNG\r\n\x1a\nchanged-semantic-plot")
    with pytest.raises(publisher.ContractError, match="diagnostic plot source is stale"):
        publisher.check_publication(output, discovery_root=tmp_path)


@pytest.mark.parametrize(
    ("variant", "field", "value"),
    (
        ("snn_bitpack", "release_eligible", True),
        ("snn_dense", "native_packed_compute", True),
    ),
)
def test_manifest_variant_flags_must_match_every_frontier_point(
    tmp_path, variant, field, value
):
    run = _make_run(tmp_path, f"candidate-variant-{field}")
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["variants"][variant][field] = value
    _write_json(manifest_path, manifest)
    _replace_json(
        run / "summary.json",
        lambda summary: summary.__setitem__("manifest", manifest),
    )
    with pytest.raises(publisher.ContractError, match=f"{field} disagrees"):
        publisher.validate_run(run)


@pytest.mark.parametrize("variant", ("snn_bitpack", "snn_sparse_bitpack"))
def test_bitpack_variants_must_prove_native_packed_compute(tmp_path, variant):
    run = _make_run(tmp_path, f"candidate-nonnative-{variant}")
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["variants"][variant]["native_packed_compute"] = False
    _write_json(manifest_path, manifest)

    frontier_path = run / "frontier.csv"
    frontier_rows = list(csv.DictReader(frontier_path.open()))
    for row in frontier_rows:
        if row["variant"] == variant:
            row["native_packed_compute"] = "False"
    _write_csv(frontier_path, frontier_rows)

    def update_summary(summary):
        summary["manifest"] = manifest
        for row in summary["frontier"]:
            if row["variant"] == variant:
                row["native_packed_compute"] = False

    _replace_json(run / "summary.json", update_summary)
    with pytest.raises(
        publisher.ContractError,
        match=rf"{variant} must prove native_packed_compute=true",
    ):
        publisher.validate_run(run)


def test_rejects_symlinked_or_nested_publication_paths(tmp_path):
    run = _make_run(tmp_path, "candidate-path-safety")
    selected = publisher.validate_run(run)

    with pytest.raises(publisher.ContractError, match="contain one another"):
        publisher.publish(
            selected,
            [],
            run / "published",
            discovery_root=tmp_path,
        )
    with pytest.raises(publisher.ContractError, match="contain one another"):
        publisher.publish(
            selected,
            [],
            tmp_path,
            discovery_root=tmp_path,
        )

    external = tmp_path / "external-output"
    external.mkdir()
    symlink = tmp_path / "linked-output"
    symlink.symlink_to(external, target_is_directory=True)
    with pytest.raises(publisher.ContractError, match="symlink"):
        publisher.publish(
            selected,
            [],
            symlink / "best",
            discovery_root=tmp_path,
        )

    regular_file = tmp_path / "not-a-directory"
    regular_file.write_text("occupied\n", encoding="ascii")
    with pytest.raises(publisher.ContractError, match="not a directory"):
        publisher.publish(
            selected,
            [],
            regular_file,
            discovery_root=tmp_path,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("temporal_merge", "temporal_merge"),
        ("activation_contract", "activation_contract"),
        ("small_accuracy", "at least 1000"),
        ("small_latency", "at least 3"),
        ("variant_temporal_merge", "temporal_merge"),
        ("latency_temporal_merge", "latency protocol temporal_merge"),
        ("few_rounds", "images>=3, rounds>=5, warmup>=1"),
        ("no_warmup", "positive integer"),
        ("latency_image_mismatch", "must equal latency_dataset.samples"),
    ),
)
def test_formal_a2_single_step_and_sample_locks(tmp_path, mutation, message):
    run = _make_run(tmp_path, f"candidate-contract-{mutation}")
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "temporal_merge":
        manifest["conversion"]["temporal_merge"] = True
    elif mutation == "activation_contract":
        manifest["conversion"]["activation_contract"] = "A1_binary"
    elif mutation == "small_accuracy":
        manifest["accuracy_dataset"]["samples"] = 999
    elif mutation == "small_latency":
        manifest["latency_dataset"]["samples"] = 2
    elif mutation == "latency_temporal_merge":
        manifest["latency_protocol"]["temporal_merge"] = True
    elif mutation == "few_rounds":
        manifest["latency_protocol"]["rounds"] = 4
    elif mutation == "no_warmup":
        manifest["latency_protocol"]["warmup"] = 0
    elif mutation == "latency_image_mismatch":
        manifest["latency_protocol"]["images"] = 4
    else:
        manifest["variants"]["snn_bitpack"]["temporal_merge"] = True
    _write_json(manifest_path, manifest)
    _replace_json(
        run / "summary.json",
        lambda summary: summary.__setitem__("manifest", manifest),
    )
    with pytest.raises(publisher.ContractError, match=message):
        publisher.validate_run(run)


def test_raw_accuracy_latency_and_backend_sample_counts_are_recomputed(tmp_path):
    run = _make_run(tmp_path, "candidate-raw-recompute")
    latency_path = run / "latency_samples.csv"
    latency_rows = list(csv.DictReader(latency_path.open()))
    latency_rows[0]["wall_ms"] = str(float(latency_rows[0]["wall_ms"]) / 10.0)
    _write_csv(latency_path, latency_rows)
    with pytest.raises(publisher.ContractError, match="latency_samples.csv.*disagree"):
        publisher.validate_run(run)

    run = _make_run(tmp_path, "candidate-accuracy-recompute")
    accuracy_path = run / "accuracy_counts.csv"
    accuracy_rows = list(csv.DictReader(accuracy_path.open()))
    accuracy_rows[0]["correct1"] = "699"
    accuracy_rows[0]["top1_accuracy"] = "69.9"
    _write_csv(accuracy_path, accuracy_rows)
    with pytest.raises(publisher.ContractError, match="accuracy_counts.csv.*disagree"):
        publisher.validate_run(run)

    run = _make_run(tmp_path, "candidate-backend-count")
    checks_path = run / "checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    checks["latency_backend_evidence"]["snn_bitpack"]["samples"] = 1
    _write_json(checks_path, checks)
    _replace_json(
        run / "summary.json",
        lambda summary: summary.__setitem__("checks", checks),
    )
    with pytest.raises(publisher.ContractError, match="sample count is wrong"):
        publisher.validate_run(run)

    run = _make_run(tmp_path, "candidate-missing-raw")
    (run / "accuracy_counts.csv").unlink()
    with pytest.raises(publisher.ContractError, match="accuracy_counts.csv"):
        publisher.validate_run(run)


def test_cli_default_destination_and_check_mode_contract():
    args = publisher.parse_args(["some-run"])
    assert args.output_dir == publisher.DEFAULT_OUTPUT_DIR
    assert args.discovery_root == publisher.DEFAULT_DISCOVERY_ROOT
    check_args = publisher.parse_args(["--check", "--candidate", "candidate-a"])
    assert check_args.check is True
    assert check_args.run_dir is None


def test_publish_and_check_share_same_parent_flock(tmp_path):
    output = tmp_path / "canonical" / "best"
    output.parent.mkdir()
    with publisher._publication_lock(output, exclusive=True):
        with pytest.raises(publisher.ContractError, match="publication is locked"):
            with publisher._publication_lock(
                output,
                exclusive=False,
                blocking=False,
            ):
                pass
