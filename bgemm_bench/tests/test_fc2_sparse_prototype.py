from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from torch_extension.fc2_sparse_prototype import (  # noqa: E402
    active_k_linear,
    activity_sort_permutation,
    apply_hidden_permutation,
    build_event_index,
    compact_active_k,
    dense_s8_linear,
    event_linear,
    k256_tile_occupancy,
    pack_a2_words,
    permute_mlp_hidden_,
    permute_mlp_tensors,
    signature_sort_permutation,
    word_linear,
)
from eval_snn_timesteps import load_quantized_checkpoint  # noqa: E402


QUANTIZED_CHECKPOINT = (
    ROOT
    / "results/snn_eval/w5-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
)
RETAINED_ARTIFACT = (
    ROOT / "results/fc2_sparse_prototype/cal8-heldout4-real-t8"
)


def test_hidden_permutation_preserves_fc2_and_complete_mlp():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(5, 11, generator=generator)
    fc1_weight = torch.randn(32, 11, generator=generator)
    fc1_bias = torch.randn(32, generator=generator)
    fc2_weight = torch.randn(13, 32, generator=generator)
    permutation = torch.randperm(32, generator=generator)

    hidden = F.relu(F.linear(x, fc1_weight, fc1_bias))
    permuted_hidden, permuted_fc2 = apply_hidden_permutation(
        hidden, fc2_weight, permutation
    )
    torch.testing.assert_close(
        F.linear(permuted_hidden, permuted_fc2),
        F.linear(hidden, fc2_weight),
        atol=5e-6,
        rtol=5e-6,
    )

    p_fc1, p_bias, p_fc2 = permute_mlp_tensors(
        fc1_weight, fc1_bias, fc2_weight, permutation
    )
    torch.testing.assert_close(
        F.linear(F.relu(F.linear(x, p_fc1, p_bias)), p_fc2),
        F.linear(hidden, fc2_weight),
        atol=1e-5,
        rtol=1e-5,
    )


def test_inplace_mlp_permutation_updates_deploy_metadata_and_is_integer_exact():
    torch.manual_seed(17)
    fc1 = torch.nn.Linear(16, 32)
    fc2 = torch.nn.Linear(32, 12)
    fc1.register_buffer(
        "_deploy_qweight",
        torch.randint(-16, 16, fc1.weight.shape, dtype=torch.int8),
        persistent=False,
    )
    fc1.register_buffer(
        "_deploy_weight_scale", torch.rand(32), persistent=False
    )
    fc2.register_buffer(
        "_deploy_qweight",
        torch.randint(-16, 16, fc2.weight.shape, dtype=torch.int8),
        persistent=False,
    )
    fc2.register_buffer(
        "_deploy_weight_scale", torch.rand(12), persistent=False
    )
    permutation = torch.randperm(32)
    old_fc1_qweight = fc1._deploy_qweight.clone()
    old_fc1_scale = fc1._deploy_weight_scale.clone()
    old_fc2_qweight = fc2._deploy_qweight.clone()
    codes = torch.randint(-1, 2, (19, 32), dtype=torch.int8)
    expected = codes.int() @ old_fc2_qweight.t().int()

    permute_mlp_hidden_(fc1, fc2, permutation)

    assert torch.equal(fc1._deploy_qweight, old_fc1_qweight[permutation])
    assert torch.equal(fc1._deploy_weight_scale, old_fc1_scale[permutation])
    assert torch.equal(fc2._deploy_qweight, old_fc2_qweight[:, permutation])
    actual = codes[:, permutation].int() @ fc2._deploy_qweight.t().int()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(
    not QUANTIZED_CHECKPOINT.is_file(), reason="compact QANN checkpoint is absent"
)
def test_checkpoint_mlp_hidden_permutation_preserves_complete_mlp_output():
    model = load_quantized_checkpoint(QUANTIZED_CHECKPOINT)
    reference = copy.deepcopy(model.blocks[3].mlp).eval()
    permuted = copy.deepcopy(reference).eval()
    permutation = torch.randperm(permuted.fc1.out_features)
    permute_mlp_hidden_(permuted.fc1, permuted.fc2[0], permutation)
    inputs = torch.randn(2, 7, reference.fc1.in_features)
    with torch.inference_mode():
        expected = reference(inputs)
        actual = permuted(inputs)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_permutation_heuristics_are_valid_and_can_improve_clustering():
    profile = torch.zeros(32, 512, dtype=torch.int8)
    profile[:16, ::2] = 1
    profile[16:, 1::2] = -1
    activity_order = activity_sort_permutation(profile)
    context = profile.ne(0)
    signature_order = signature_sort_permutation(context)
    assert torch.equal(torch.sort(activity_order).values, torch.arange(512))
    assert torch.equal(torch.sort(signature_order).values, torch.arange(512))

    before = k256_tile_occupancy(profile).sum()
    after = k256_tile_occupancy(profile[:, signature_order]).sum()
    assert after < before


def test_k256_occupancy_handles_shape_tails():
    codes = torch.zeros(197, 3072, dtype=torch.int8)
    codes[196, 3071] = -1
    occupancy = k256_tile_occupancy(codes)
    assert occupancy.shape == (13, 12)
    assert int(occupancy.sum()) == 1
    assert bool(occupancy[-1, -1])


@pytest.mark.skipif(
    not (RETAINED_ARTIFACT / "summary.json").is_file(),
    reason="retained FC2 sparse artifact is absent",
)
def test_retained_fc2_sparse_artifact_is_complete_and_source_matched():
    summary = json.loads((RETAINED_ARTIFACT / "summary.json").read_text())
    checks = summary["checks"]
    assert checks["record_count"] == checks["expected_record_count"] == 96
    assert checks["all_integer_sparse_cores_exact"]
    assert checks["hidden_permutation_integer_exact"]
    assert checks["max_integer_abs_error"] == {
        "active_k": 0,
        "event": 0,
        "word": 0,
    }
    assert checks["permutation_generalization_images"] == 12
    with (RETAINED_ARTIFACT / "fc2_records.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 96
    manifest = summary["manifest"]
    for relative, expected in manifest["source_sha256"].items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("density", [0.0, 0.01, 0.25, 1.0])
def test_exact_sparse_fc2_cores_match_dense_s8(density):
    torch.manual_seed(9)
    device = torch.device("cuda")
    rows, in_features, out_features = 197, 3072, 768
    signs = torch.where(
        torch.rand(rows, in_features, device=device) < 0.5,
        torch.tensor(-1, dtype=torch.int8, device=device),
        torch.tensor(1, dtype=torch.int8, device=device),
    )
    active = torch.rand(rows, in_features, device=device) < density
    codes = torch.where(active, signs, torch.zeros_like(signs)).contiguous()
    weight_kn = torch.randint(
        -16,
        16,
        (in_features, out_features),
        dtype=torch.int8,
        device=device,
    )

    expected = dense_s8_linear(codes, weight_kn)
    events = build_event_index(codes)
    words = pack_a2_words(codes)
    torch.testing.assert_close(event_linear(events, weight_kn), expected, atol=0, rtol=0)
    torch.testing.assert_close(word_linear(words, weight_kn), expected, atol=0, rtol=0)
    compact = compact_active_k(codes, weight_kn)
    torch.testing.assert_close(active_k_linear(compact), expected, atol=0, rtol=0)
    assert int(events.counts.sum()) == int(active.sum())
    assert events.capacity_bytes == rows * in_features * 3 + rows * 4
    assert words.packed_bytes == rows * (in_features // 32) * 8
