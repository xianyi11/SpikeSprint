from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from applications.autonomous_driving.dataset import NexarRecord, NexarWindowDataset, discover_records
from applications.robot_collision.dataset import NearCollisionH5Dataset
from spikesprint.metrics.hazard import calibrate_threshold, ttc_metrics
from spikesprint.models.binary_adapter import (
    S111_ACCEPTED_FEATURE_FLAGS,
    S111_ACCEPTED_FEATURE_PROFILES,
    S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES,
    S111_GENERIC_HIGH_RESOLUTION_OVERRIDES,
    S111_HIGH_RESOLUTION_OVERRIDES,
    S111_SPECIALIZED_TOKEN_COUNTS,
    deployment_bias_allocator_keys,
)
from spikesprint.models.conversion_contract import validate_conversion_manifest
from spikesprint.resolution import image_size_from_config, token_geometry
from spikesprint.runtime.spike_state import FeatureHistory


def test_feature_history_commits_only_final_frames() -> None:
    history = FeatureHistory(3, feature_dim=2)
    current = torch.tensor([[3.0, 4.0]])
    assert torch.equal(
        history.context(current),
        torch.tensor([[[0.0, 0.0], [0.0, 0.0], [3.0, 4.0]]]),
    )
    history.commit(torch.tensor([[1.0, 2.0]]))
    assert torch.equal(
        history.context(current),
        torch.tensor([[[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]]]),
    )


def test_validation_threshold_constraints() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.6, 0.9]
    recall_point = calibrate_threshold(labels, scores, target_recall=1.0)
    assert recall_point["recall"] == 1.0
    fpr_point = calibrate_threshold(labels, scores, target_fpr=0.0)
    assert fpr_point["fpr"] == 0.0


def test_ttc_hazard_metrics() -> None:
    metrics = ttc_metrics([0.5, 1.5, 3.0], [0.8, 2.1, 1.0])
    assert metrics["recall_ttc_lt_1s"] == 1.0
    assert metrics["recall_ttc_lt_2s"] == 0.5


def test_near_collision_h5_layout(tmp_path) -> None:
    path = tmp_path / "six.h5"
    with h5py.File(path, "w") as handle:
        handle["rgb"] = np.zeros((2, 6, 16, 24, 3), dtype=np.uint8)
        handle["labels"] = np.asarray([0.5, 2.5], dtype=np.float64)
        handle["Mean"] = 1.5
        handle["Variance"] = 0.25
    dataset = NearCollisionH5Dataset(path)
    sample = dataset[1]
    assert sample["frames"].shape == (6, 3, 224, 224)
    assert sample["ttc"].item() == pytest.approx(2.5)


def test_720p_widescreen_geometry_uses_right_padding_only() -> None:
    image_size = image_size_from_config(
        {"image_height": 720, "image_width": 1080}
    )
    assert image_size == (720, 1080)
    assert token_geometry(image_size) == {
        "content_size": [720, 1080],
        "padded_size": [720, 1088],
        "right_bottom_padding": [8, 0],
        "patch_size": 16,
        "patch_grid": [45, 68],
        "tokens_with_cls": 3061,
    }


def test_640_square_geometry_has_1601_tokens() -> None:
    assert token_geometry((640, 640)) == {
        "content_size": [640, 640],
        "padded_size": [640, 640],
        "right_bottom_padding": [0, 0],
        "patch_size": 16,
        "patch_grid": [40, 40],
        "tokens_with_cls": 1601,
    }


def test_s11_1_resolution_profiles_keep_linear_fusions_in_production() -> None:
    assert S111_SPECIALIZED_TOKEN_COUNTS == {197, 1601, 3061}
    for name in (
        "BGEMM_S7_5_2_FUSED_QKV_STBIF",
        "BGEMM_S7_5_3_FUSED_ENDPOINTS",
        "BGEMM_S10_QKV_TAIL",
        "BGEMM_S10_7_FIXED_SHAPE_BASES",
    ):
        assert name not in S111_HIGH_RESOLUTION_OVERRIDES
        assert S111_GENERIC_HIGH_RESOLUTION_OVERRIDES[name] == "0"
        assert name not in S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES
    assert S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES[
        "BGEMM_S10_3_AA_INT4"
    ] == "0"
    assert S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES[
        "BGEMM_S10_4_AA_COMPACT"
    ] == "0"
    assert S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES[
        "BGEMM_S11_1_DYNAMIC_M_PADDING"
    ] == "1"
    assert set(S111_ACCEPTED_FEATURE_FLAGS) == {
        "BGEMM_S11_1_FC2_PLANE_SEED",
        "BGEMM_S11_1_FC1_INIT_VECTOR_STORE",
        "BGEMM_S11_1_FC1_LATE_VOLTAGE",
    }
    assert S111_ACCEPTED_FEATURE_PROFILES["accepted"] == set(
        S111_ACCEPTED_FEATURE_FLAGS
    )
    assert not S111_ACCEPTED_FEATURE_PROFILES["control"]


def test_nexar_ids_include_class_to_avoid_filename_collisions(tmp_path) -> None:
    for class_name in ("negative", "positive"):
        directory = tmp_path / "train" / class_name
        directory.mkdir(parents=True)
        (directory / "42.mp4").touch()
        (directory / "metadata.csv").write_text(
            "file_name,time_of_event,time_of_alert\n42.mp4,,\n"
        )
    records = discover_records(tmp_path)
    assert {record.video_id for record in records} == {"negative/42", "positive/42"}


def test_nexar_positive_windows_cover_safe_and_hazard_intervals() -> None:
    dataset = NexarWindowDataset.__new__(NexarWindowDataset)
    dataset.history = 16
    dataset.target_fps = 8.0
    dataset.windows_per_video = 4
    record = NexarRecord("positive/1", Path("unused.mp4"), 1, 20.0, 19.0)
    ends = [dataset._window_end(record, 40.0, slot) for slot in range(4)]
    assert all(value < 19.0 for value in ends[:2])
    assert all(19.0 <= value <= 20.0 for value in ends[2:])


def test_s11_deployment_allocator_contract() -> None:
    keys = deployment_bias_allocator_keys()
    assert len(keys) == 183
    assert "blocks.0.attn.qkv.biasAllocator" in keys
    assert "blocks.11.mlp.fc2.0.biasAllocator" in keys
    assert "blocks.0.addition1_quan.biasAllocator" not in keys


def test_conversion_manifest_rejects_float_fallback(tmp_path) -> None:
    qann = tmp_path / "qann.pth"
    integer_qann = tmp_path / "integer-qann.pth"
    integer_snn = tmp_path / "integer-snn.pth"
    for path in (qann, integer_qann, integer_snn):
        path.touch()
    manifest = {
        "task": "vitfly",
        "stage1_fake_qann": str(qann),
        "stage2_integer_qann": str(integer_qann),
        "stage3_integer_snn": str(integer_snn),
        "stage3_conversion_source": "stage2_integer_qann",
        "no_float_middle_fallback": True,
        "input_at_t0": True,
        "input_after_t0": "zeros",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert validate_conversion_manifest(path, qann, "vitfly") == manifest
    manifest["no_float_middle_fallback"] = False
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no_float_middle_fallback"):
        validate_conversion_manifest(path, qann, "vitfly")
