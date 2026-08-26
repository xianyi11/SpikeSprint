from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_deploy_frontier as benchmark  # noqa: E402
import plot_deploy_frontier as plotting  # noqa: E402


SNN_VARIANTS = (
    "snn_dense",
    "snn_sparse",
    "snn_bitpack",
    "snn_sparse_bitpack",
)
TIMESTEPS = 3
PLOT_REQUIRED_FIELDS = {
    "variant",
    "point_kind",
    "timestep",
    "top1_accuracy",
    "top5_accuracy",
    "avg_wall_time_ms",
    "ci95_low_ms",
    "ci95_high_ms",
    "release_eligible",
}


def _accuracy_rows() -> list[dict]:
    rows = [
        {
            "variant": "qann_dense",
            "display_name": "QANN dense W5",
            "point_kind": "point",
            "timestep": 0,
            "samples": 100,
            "correct1": 78,
            "correct5": 94,
            "top1_accuracy": 78.0,
            "top5_accuracy": 94.0,
        }
    ]
    for variant_index, variant in enumerate(SNN_VARIANTS):
        for timestep in range(1, TIMESTEPS + 1):
            correct1 = 40 + 10 * timestep + variant_index
            rows.append(
                {
                    "variant": variant,
                    "display_name": variant,
                    "point_kind": "curve",
                    "timestep": timestep,
                    "samples": 100,
                    "correct1": correct1,
                    "correct5": correct1 + 15,
                    "top1_accuracy": float(correct1),
                    "top5_accuracy": float(correct1 + 15),
                }
            )
    return rows


def _timing_rows() -> list[dict]:
    rows = []
    points = [("qann_dense", 0)] + [
        (variant, timestep)
        for variant in SNN_VARIANTS
        for timestep in range(1, TIMESTEPS + 1)
    ]
    for point_index, (variant, timestep) in enumerate(points, start=1):
        for sample_offset in (0.0, 2.0):
            wall_ms = 5.0 * point_index + sample_offset
            rows.append(
                {
                    "variant": variant,
                    "timestep": timestep,
                    "wall_ms": wall_ms,
                    "cuda_ms": wall_ms - 0.5,
                }
            )
    return rows


def _specs() -> dict[str, dict]:
    return {
        "qann_dense": {
            "uses_sparsity": False,
            "uses_bitpack": False,
            "native_packed_compute": False,
            "release_eligible": True,
            "backend": "dense_qann",
        },
        "snn_dense": {
            "uses_sparsity": False,
            "uses_bitpack": False,
            "native_packed_compute": False,
            "release_eligible": True,
            "backend": "dense_snn",
        },
        "snn_sparse": {
            "uses_sparsity": True,
            "uses_bitpack": False,
            "native_packed_compute": False,
            "release_eligible": True,
            "backend": "sparse_snn",
        },
        "snn_bitpack": {
            "uses_sparsity": False,
            "uses_bitpack": True,
            "native_packed_compute": False,
            "release_eligible": False,
            "backend": "bitpack_transport_proxy",
        },
        "snn_sparse_bitpack": {
            "uses_sparsity": True,
            "uses_bitpack": True,
            "native_packed_compute": False,
            "release_eligible": False,
            "backend": "sparse_bitpack_transport_proxy",
        },
    }


def _accuracy_checks() -> dict:
    return {
        "comparisons_to_snn_dense": {
            f"{variant}:t{timestep}": {"passed": True}
            for variant in SNN_VARIANTS
            if variant != "snn_dense"
            for timestep in range(1, TIMESTEPS + 1)
        },
        "full_prediction_agreement_to_snn_dense": {
            f"{variant}:t{timestep}": {"passed": True}
            for variant in SNN_VARIANTS
            if variant != "snn_dense"
            for timestep in range(1, TIMESTEPS + 1)
        },
    }


def _frontier_rows() -> list[dict]:
    return benchmark.make_frontier(
        _accuracy_rows(), _timing_rows(), _specs(), _accuracy_checks()
    )


def _write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    fields = list(fieldnames or rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def test_latency_summary_groups_wall_and_optional_cuda_samples():
    rows = [
        {"variant": "snn_dense", "timestep": 1, "wall_ms": 8.0, "cuda_ms": 7.0},
        {"variant": "snn_dense", "timestep": 1, "wall_ms": 10.0, "cuda_ms": None},
        {"variant": "snn_dense", "timestep": 1, "wall_ms": 12.0, "cuda_ms": 11.0},
        {"variant": "qann_dense", "timestep": 0, "wall_ms": 4.0, "cuda_ms": None},
    ]

    summary = benchmark.latency_summary(rows)
    dense = summary[("snn_dense", 1)]
    assert dense["latency_samples"] == 3
    assert dense["latency_image_clusters"] == 3
    assert dense["avg_wall_time_ms"] == pytest.approx(10.0)
    assert dense["median_wall_time_ms"] == pytest.approx(10.0)
    assert dense["p05_wall_time_ms"] == pytest.approx(8.2)
    assert dense["p95_wall_time_ms"] == pytest.approx(11.8)
    assert dense["ci95_low_ms"] == pytest.approx(10.0 - 1.96 * 2.0 / 3**0.5)
    assert dense["ci95_high_ms"] == pytest.approx(10.0 + 1.96 * 2.0 / 3**0.5)
    assert dense["avg_cuda_time_ms"] == pytest.approx(9.0)
    assert dense["ci95_method"] == "normal interval over per-image round means"

    qann = summary[("qann_dense", 0)]
    assert qann["ci95_low_ms"] == qann["ci95_high_ms"] == 4.0
    assert qann["avg_cuda_time_ms"] is None


def test_make_frontier_has_one_point_four_curves_and_release_evidence():
    rows = _frontier_rows()

    assert len(rows) == 1 + len(SNN_VARIANTS) * TIMESTEPS
    assert sum(row["point_kind"] == "point" for row in rows) == 1
    assert all(PLOT_REQUIRED_FIELDS <= row.keys() for row in rows)
    assert all(row["latency_samples"] == 2 for row in rows)

    by_point = {(row["variant"], row["timestep"]): row for row in rows}
    assert by_point[("qann_dense", 0)]["release_eligible"] is True
    assert by_point[("snn_sparse", 2)]["release_eligible"] is True
    assert by_point[("snn_sparse", 2)]["uses_sparsity"] is True
    assert by_point[("snn_bitpack", 2)]["release_eligible"] is False
    assert by_point[("snn_bitpack", 2)]["uses_bitpack"] is True

    checks = _accuracy_checks()
    checks["comparisons_to_snn_dense"]["snn_sparse:t2"] = {"passed": False}
    failed_rows = benchmark.make_frontier(
        _accuracy_rows(), _timing_rows(), _specs(), checks
    )
    failed = next(
        row
        for row in failed_rows
        if row["variant"] == "snn_sparse" and row["timestep"] == 2
    )
    assert failed["semantic_check_passed"] is False
    assert failed["release_eligible"] is False

    prediction_checks = _accuracy_checks()
    prediction_checks["full_prediction_agreement_to_snn_dense"][
        "snn_sparse:t3"
    ] = {"passed": False}
    prediction_failed_rows = benchmark.make_frontier(
        _accuracy_rows(), _timing_rows(), _specs(), prediction_checks
    )
    prediction_failed = next(
        row
        for row in prediction_failed_rows
        if row["variant"] == "snn_sparse" and row["timestep"] == 3
    )
    assert prediction_failed["semantic_check_passed"] is False


def test_csv_selects_all_or_three_curves_and_enforces_proxy_gate(tmp_path):
    assert plotting.NATIVE_PACKED_LABEL == "native W5A2"

    csv_path = tmp_path / "frontier.csv"
    _write_csv(csv_path, _frontier_rows())
    loaded = plotting.load_frontier(csv_path)

    all_rows = plotting.selected_rows(loaded, SNN_VARIANTS)
    assert len(all_rows) == 1 + 4 * TIMESTEPS
    assert sum(row["variant"] == "qann_dense" for row in all_rows) == 1

    three_variants = ("snn_dense", "snn_sparse", "snn_bitpack")
    three_curve_rows = plotting.selected_rows(loaded, three_variants)
    assert len(three_curve_rows) == 1 + 3 * TIMESTEPS
    assert {row["variant"] for row in three_curve_rows} == {
        "qann_dense",
        *three_variants,
    }

    with pytest.raises(RuntimeError, match="non-release/proxy backends"):
        plotting.enforce_release_gate(three_curve_rows, allow_proxy=False)
    assert plotting.enforce_release_gate(three_curve_rows, allow_proxy=True) is True

    eligible_rows = plotting.selected_rows(loaded, ("snn_dense", "snn_sparse"))
    assert plotting.enforce_release_gate(eligible_rows, allow_proxy=False) is False


def test_w4_frontier_display_name_is_data_driven():
    assert benchmark.display_name("qann_dense", 4) == "QANN dense W4"
    assert benchmark.display_name("snn_bitpack", 4) == "SNN + bit pack"


def test_frontier_csv_rejects_missing_required_field(tmp_path):
    rows = _frontier_rows()
    fields = [field for field in rows[0] if field != "ci95_high_ms"]
    csv_path = tmp_path / "frontier-missing-field.csv"
    _write_csv(csv_path, rows, fields)

    with pytest.raises(ValueError, match="missing columns.*ci95_high_ms"):
        plotting.load_frontier(csv_path)


def test_benchmark_defaults_to_comparable_fp32_contract(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_deploy_frontier.py"])
    args = benchmark.parse_args()
    assert args.tf32 is False
    assert args.bitpack_backend == "native_w5a2"
    assert args.native_aw_sparse_policy == "always"
    assert args.native_aa_mode == "disabled"
    assert args.native_qkv_stbif is False
    assert args.native_dyht_stbif is False
    assert args.native_aa_output_pack is False
    assert args.native_w4_fc1_stbif is False
    assert args.native_w4_proj_residual_dyht_stbif is False
    args.weight_bits = 4
    with pytest.raises(ValueError, match="cannot consume W4"):
        benchmark.validate_args(args)
    args.bitpack_backend = "native_w4a2"
    benchmark.validate_args(args)


def test_frontier_fusion_flags_enforce_same_step_backend_dependencies(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_deploy_frontier.py"])
    args = benchmark.parse_args()
    args.weight_bits = 4
    args.bitpack_backend = "native_w4a2"
    args.native_dyht_stbif = True
    with pytest.raises(ValueError, match="require --native-stbif-pack"):
        benchmark.validate_args(args)

    args.native_stbif_pack = True
    benchmark.validate_args(args)
    args.native_aa_output_pack = True
    with pytest.raises(ValueError, match="native-aa-mode imma"):
        benchmark.validate_args(args)

    args.native_aa_mode = "imma"
    args.native_qkv_stbif = True
    args.native_w4_fc1_stbif = True
    args.native_w4_proj_residual_dyht_stbif = True
    benchmark.validate_args(args)


def test_backend_evidence_is_checked_for_every_latency_point():
    rows = _timing_rows()
    for row in rows:
        row.update({field: 0 for field in benchmark.ACTIVITY_COUNTER_FIELDS})
        if row["variant"] == "qann_dense":
            continue
        row.update(
            {
                "linear_calls": 49,
                "qk_calls": 12,
                "av_calls": 12,
                "spike_calls": 97,
            }
        )
        if "sparse" in row["variant"]:
            row.update(
                {
                    "sparse_linear_calls": 49,
                    "sparse_bmm_calls": 48,
                    "sparse_conversions": 97,
                    "sparse_dense_elements": 1000,
                    "sparse_nnz": 200,
                }
            )
        if "bitpack" in row["variant"]:
            row.update(
                {
                    "bitpack_roundtrips": 97,
                    "bitpack_input_elements": 1000,
                    "bitpack_bytes": 256,
                }
            )

    evidence = benchmark.validate_latency_backend_evidence(rows, _specs())
    assert all(result["passed"] for result in evidence.values())

    broken = next(row for row in rows if row["variant"] == "snn_bitpack")
    broken["bitpack_bytes"] = 0
    evidence = benchmark.validate_latency_backend_evidence(rows, _specs())
    assert evidence["snn_bitpack"]["passed"] is False
    assert evidence["snn_bitpack"]["failed_samples"]

    frontier = benchmark.make_frontier(
        _accuracy_rows(), rows, _specs(), _accuracy_checks(), evidence
    )
    bitpack_rows = [row for row in frontier if row["variant"] == "snn_bitpack"]
    assert all(row["backend_evidence_passed"] is False for row in bitpack_rows)
    assert all(row["release_eligible"] is False for row in bitpack_rows)


def test_native_backend_evidence_distinguishes_runtime_pack_from_static_pack():
    specs = _specs()
    for variant in ("snn_bitpack", "snn_sparse_bitpack"):
        specs[variant] = {
            **specs[variant],
            "native_packed_compute": True,
            "backend": "native_w5a1_tensor_core_linear_hybrid",
        }

    rows = _timing_rows()
    for row in rows:
        row.update({field: 0 for field in benchmark.ACTIVITY_COUNTER_FIELDS})
        if row["variant"] == "qann_dense":
            continue
        row.update(
            {
                "linear_calls": 49,
                "qk_calls": 12,
                "av_calls": 12,
                "spike_calls": 97,
            }
        )
        if row["variant"] == "snn_sparse":
            row.update(
                {
                    "sparse_linear_calls": 49,
                    "sparse_bmm_calls": 48,
                    "sparse_conversions": 97,
                    "sparse_dense_elements": 1000,
                }
            )
        if "bitpack" in row["variant"]:
            row.update(
                {
                    "native_aw_linear_calls": 48,
                    "native_activation_pack_calls": 48,
                    "native_activation_packed_bytes": 4096,
                    "native_weight_cache_hits": 48,
                    "native_dense_fallback_calls": 1,
                    "native_bitpack_boundary_calls": 97,
                    "bitpack_input_elements": 1000,
                    "bitpack_bytes": 4096,
                }
            )
        if row["variant"] == "snn_sparse_bitpack":
            row.update(
                {
                    "native_sparse_aw_linear_calls": 48,
                    "sparse_bmm_calls": 48,
                    "sparse_conversions": 48,
                    "sparse_dense_elements": 1000,
                }
            )

    evidence = benchmark.validate_latency_backend_evidence(rows, specs)
    assert all(result["passed"] for result in evidence.values())

    broken = next(row for row in rows if row["variant"] == "snn_bitpack")
    broken["native_weight_pack_calls"] = 1
    evidence = benchmark.validate_latency_backend_evidence(rows, specs)
    failures = evidence["snn_bitpack"]["failed_samples"][0]["failures"]
    assert "static_weight_pack_inside_timed_sample" in failures


def test_specialized_fused_producers_can_replace_every_generic_stbif_launch():
    specs = {
        "snn_bitpack": {
            "uses_sparsity": False,
            "uses_bitpack": True,
            "native_packed_compute": True,
            "native_stbif_pack": True,
            "native_dyht_stbif": True,
            "native_aa_output_pack": True,
            "native_w4_fc1_stbif": True,
            "native_w4_proj_residual_dyht_stbif": True,
        }
    }
    row = {
        "variant": "snn_bitpack",
        "timestep": 4,
        **{field: 0 for field in benchmark.ACTIVITY_COUNTER_FIELDS},
        "linear_calls": 196,
        "qk_calls": 48,
        "av_calls": 48,
        "spike_calls": 388,
        "native_aw_linear_calls": 192,
        "native_activation_pack_calls": 192,
        "native_activation_packed_bytes": 16_384,
        "native_weight_cache_hits": 192,
        "native_dense_fallback_calls": 4,
        "native_bitpack_boundary_calls": 388,
        "bitpack_input_elements": 4_000,
        "bitpack_bytes": 16_384,
        "native_dyht_stbif_calls": 48,
        "native_dyht_stbif_cache_hits": 48,
        "native_dyht_baseline_launches_subsumed": 624,
        "native_aa_output_pack_calls": 48,
        "native_aa_output_pack_cache_hits": 48,
        "native_aa_output_pack_generic_launches_elided": 48,
        "native_aa_output_pack_dense_writes_elided": 1_000,
        "native_w4_fc1_stbif_calls": 48,
        "native_w4_fc1_stbif_cache_hits": 48,
        "native_w4_fc1_stbif_generic_launches_elided": 48,
        "native_w4_fc1_stbif_dense_writes_elided": 1_000,
        "native_w4_proj_residual_dyht_stbif_calls": 48,
        "native_w4_proj_residual_dyht_stbif_cache_hits": 48,
        "native_w4_proj_residual_dyht_stbif_baseline_launches_subsumed": 624,
        "native_w4_proj_residual_dyht_stbif_generic_launches_elided": 48,
        "native_w4_proj_residual_dyht_stbif_projection_dense_writes_elided": 1_000,
        "native_w4_proj_residual_dyht_stbif_residual_dense_writes": 1_000,
    }

    evidence = benchmark.validate_latency_backend_evidence([row], specs)
    assert evidence["snn_bitpack"]["passed"] is True

    row["native_w4_fc1_stbif_workspace_allocations"] = 1
    evidence = benchmark.validate_latency_backend_evidence([row], specs)
    failures = evidence["snn_bitpack"]["failed_samples"][0]["failures"]
    assert "native_w4_fc1_stbif_activity_mismatch" in failures


@pytest.mark.parametrize("mode", ("cumulative", "incremental"))
def test_native_aa_backend_evidence_excludes_allocations_and_validation(mode):
    specs = {
        "snn_dense": {
            "uses_sparsity": False,
            "uses_bitpack": False,
            "native_packed_compute": False,
            "native_aa_mode": mode,
        }
    }
    row = {
        "variant": "snn_dense",
        "timestep": 8,
        **{field: 0 for field in benchmark.ACTIVITY_COUNTER_FIELDS},
        "linear_calls": 392,
        "qk_calls": 96,
        "av_calls": 96,
        "spike_calls": 776,
        "native_aa_calls": 96,
        f"native_aa_{mode}_calls": 96,
        "native_aa_code_input_calls": 96,
        "native_aa_t1_calls": 12,
        "native_aa_state_reset_calls": 12,
        "native_aa_cache_hits": 96,
        "native_aa_qk_products": 96 if mode == "cumulative" else 180,
        "native_aa_av_products": 96 if mode == "cumulative" else 180,
        "native_aa_zero_terms_skipped": 24,
        "native_aa_frame_cast_elements": 1_000,
        "native_aa_scale_restore_elements": 1_000,
    }

    evidence = benchmark.validate_latency_backend_evidence([row], specs)
    assert evidence["snn_dense"]["passed"] is True

    row["native_aa_validation_calls"] = 1
    row["native_aa_state_allocations"] = 1
    row["native_aa_state_allocated_bytes"] = 1024
    evidence = benchmark.validate_latency_backend_evidence([row], specs)
    failures = evidence["snn_dense"]["failed_samples"][0]["failures"]
    assert "synchronizing_native_aa_validation_inside_timed_sample" in failures
    assert "native_aa_state_allocation_inside_timed_sample" in failures


def test_imma_qkv_backend_evidence_requires_fused_restore_and_zero_allocations():
    specs = {
        "snn_dense": {
            "uses_sparsity": False,
            "uses_bitpack": False,
            "native_packed_compute": False,
            "native_aa_mode": "imma",
            "native_qkv_stbif": True,
        }
    }
    row = {
        "variant": "snn_dense",
        "timestep": 8,
        **{field: 0 for field in benchmark.ACTIVITY_COUNTER_FIELDS},
        "linear_calls": 392,
        "qk_calls": 96,
        "av_calls": 96,
        "spike_calls": 488,
        "native_aa_calls": 96,
        "native_aa_imma_calls": 96,
        "native_aa_code_input_calls": 96,
        "native_aa_t1_calls": 12,
        "native_aa_state_reset_calls": 12,
        "native_aa_cache_hits": 96,
        "native_aa_qk_products": 96,
        "native_aa_av_products": 96,
        "native_aa_zero_terms_skipped": 24,
        "native_aa_scale_restore_elements": 1_000,
        "native_aa_fused_scale_restore_calls": 96,
        "native_aa_fused_scale_restore_elements": 1_000,
        "native_qkv_stbif_calls": 96,
        "native_qkv_stbif_producer_launches": 96,
        "native_qkv_stbif_state_reset_calls": 12,
        "native_qkv_stbif_cache_hits": 96,
        "native_qkv_stbif_code_elements": 3_000,
        "native_qkv_stbif_python_neuron_bypasses": 288,
    }
    evidence = benchmark.validate_latency_backend_evidence([row], specs)
    assert evidence["snn_dense"]["passed"] is True

    row["native_aa_output_workspace_allocations"] = 1
    row["native_qkv_stbif_cache_misses"] = 1
    evidence = benchmark.validate_latency_backend_evidence([row], specs)
    failures = evidence["snn_dense"]["failed_samples"][0]["failures"]
    assert "native_aa_state_allocation_inside_timed_sample" in failures
    assert "native_qkv_stbif_activity_mismatch" in failures


@pytest.mark.parametrize(
    ("policy", "horizon", "sparse_calls", "dense_calls", "policy_skips"),
    [
        ("always", 1, 48, 0, 0),
        ("never", 1, 0, 48, 48),
        ("profiled_t7_t8", 6, 0, 288, 288),
        ("profiled_t7_t8", 7, 48, 288, 288),
    ],
)
def test_native_sparse_policy_evidence(
    policy, horizon, sparse_calls, dense_calls, policy_skips
):
    spec = {
        "snn_sparse_bitpack": {
            "uses_sparsity": True,
            "uses_bitpack": True,
            "native_packed_compute": True,
            "native_aw_sparse_policy": policy,
        }
    }
    row = {
        "variant": "snn_sparse_bitpack",
        "timestep": horizon,
        **{field: 0 for field in benchmark.ACTIVITY_COUNTER_FIELDS},
        "linear_calls": 49 * horizon,
        "qk_calls": 12 * horizon,
        "av_calls": 12 * horizon,
        "spike_calls": 97 * horizon,
        "sparse_bmm_calls": 48 * horizon,
        "sparse_conversions": 48 * horizon,
        "sparse_dense_elements": 1000,
        "native_aw_linear_calls": 48 * horizon,
        "native_sparse_aw_linear_calls": sparse_calls,
        "native_dense_aw_linear_calls": dense_calls,
        "native_sparse_policy_skips": policy_skips,
        "native_activation_pack_calls": 48 * horizon,
        "native_activation_packed_bytes": 4096,
        "native_weight_cache_hits": 48 * horizon,
        "native_dense_fallback_calls": horizon,
        "native_bitpack_boundary_calls": 97 * horizon,
        "bitpack_input_elements": 1000,
        "bitpack_bytes": 4096,
    }

    evidence = benchmark.validate_latency_backend_evidence([row], spec)
    assert evidence["snn_sparse_bitpack"]["passed"] is True
