from __future__ import annotations

import sys
import hashlib
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_qann import Quan  # noqa: E402
from aggregate_snn_shards import (  # noqa: E402
    aggregate_classifier,
    validate_shards,
)
from eval_snn_timesteps import (  # noqa: E402
    DeltaConv2d,
    SNNQViT,
    SpikeQuantizer,
    load_quantized_checkpoint,
    shard_dataset,
    stratified_class_counts,
)
from spike_quan_layer import AttentionMulti, AttentionMulti1  # noqa: E402


def test_spike_quantizer_matches_checkpoint_quantizer_after_tail_steps():
    values = torch.tensor([[-1.2, -0.62, -0.12, 0.12, 0.38, 0.64, 1.2]])
    for symmetric in (True, False):
        quantizer = Quan(sym=symmetric)
        with torch.no_grad():
            quantizer.s.fill_(0.25)
            quantizer.s_max.fill_(10.0)
        spike_quantizer = SpikeQuantizer(
            quantizer, timesteps=8, realization_steps=2
        )
        accumulated = torch.zeros_like(values)
        for timestep in range(8):
            delta = values if timestep == 0 else torch.zeros_like(values)
            accumulated += spike_quantizer(delta)
        torch.testing.assert_close(
            accumulated, quantizer(values), atol=0.0, rtol=0.0
        )


def test_asymmetric_quantizer_still_emits_negative_delta_corrections():
    quantizer = Quan(sym=False)
    with torch.no_grad():
        quantizer.s.fill_(1.0)
        quantizer.s_max.fill_(10.0)
    spike_quantizer = SpikeQuantizer(
        quantizer, timesteps=8, realization_steps=2
    )

    positive = spike_quantizer(torch.tensor([[0.6]]))
    correction = spike_quantizer(torch.tensor([[-0.2]]))

    torch.testing.assert_close(positive, torch.tensor([[1.0]]))
    torch.testing.assert_close(correction, torch.tensor([[-1.0]]))


def test_delta_conv_known_zero_matches_dense_conv_bitwise():
    conv = torch.nn.Conv2d(
        3, 7, kernel_size=3, stride=2, padding=1, bias=True
    ).eval()
    delta = DeltaConv2d(conv, realization_steps=2).eval()
    zeros = torch.zeros(2, 3, 15, 17)

    for timestep in (1, 2, 3):
        expected = delta(zeros, timestep)
        observed = delta.forward_known_zero(zeros, timestep)
        assert torch.equal(observed, expected)
        assert (
            delta.forward_known_zero(zeros, timestep).data_ptr()
            == observed.data_ptr()
        )


def test_nonoverlap_patch_gemm_matches_convolution():
    torch.manual_seed(1701)
    conv = torch.nn.Conv2d(
        3, 8, kernel_size=4, stride=4, padding=0, bias=True
    ).eval()
    delta = DeltaConv2d(conv, realization_steps=2).eval()
    images = torch.randn(2, 3, 16, 20)

    for timestep in (0, 2):
        expected = delta(images, timestep).flatten(2).transpose(1, 2)
        observed = delta.forward_nonoverlap_tokens(images, timestep)
        torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-5)


def test_rate_scaled_patch_gemm_matches_scaled_input():
    torch.manual_seed(1702)
    conv = torch.nn.Conv2d(
        3, 8, kernel_size=4, stride=4, padding=0, bias=True
    ).half().eval()
    delta = DeltaConv2d(conv, realization_steps=2).half().eval()
    images = torch.randn(2, 3, 16, 20).half()

    expected = delta(images / 2, timestep=0).flatten(2).transpose(1, 2)
    observed = delta.forward_nonoverlap_tokens(
        images, timestep=0, rate_scaled=True
    )
    torch.testing.assert_close(observed, expected, atol=0.0, rtol=0.0)


def test_attention_current_prefix_is_precomputed_in_schedule_dtype():
    quantizer = Quan(sym=True)
    with torch.no_grad():
        quantizer.s.fill_(0.25)
        quantizer.s_max.fill_(10.0)
    spike_quantizer = SpikeQuantizer(
        quantizer, timesteps=4, realization_steps=2
    ).half()
    schedule = torch.tensor(
        [[0.25, -0.5], [0.5, 0.25], [-0.25, 0.5], [0.0, -0.25]],
        dtype=torch.float16,
    )
    spike_quantizer.set_current_schedule(schedule)

    for timestep in range(schedule.shape[0]):
        expected = schedule[: timestep + 1].sum(dim=0)
        observed = spike_quantizer.cumulative_current_bias(timestep)
        normalized = spike_quantizer.cumulative_current_bias(
            timestep, normalized_by=spike_quantizer.threshold_value
        )
        assert observed.dtype == torch.float16
        assert normalized.dtype == torch.float16
        assert torch.equal(observed, expected)
        assert torch.equal(normalized, expected / 0.25)


def test_known_zero_embedding_delta_matches_uncached_path_bitwise():
    model = SNNQViT.__new__(SNNQViT)
    torch.nn.Module.__init__(model)
    model.encoding = "analog"
    model.realization_steps = 2
    model.patch_embed = DeltaConv2d(
        torch.nn.Conv2d(3, 8, kernel_size=4, stride=4, bias=True).eval(),
        realization_steps=2,
    )
    model.register_buffer("cls_token", torch.randn(1, 1, 8))
    model.register_buffer("pos_embed", torch.randn(1, 17, 8))
    model.register_buffer(
        "_rate_cls_token", (model.cls_token / 2).contiguous()
    )
    model.register_buffer(
        "_rate_pos_embed", (model.pos_embed / 2).contiguous()
    )
    model._known_zero_embedding_deltas = {}
    zeros = torch.zeros(2, 3, 16, 16)

    patch_delta = model.patch_embed(torch.randn_like(zeros), timestep=0)
    flattened = patch_delta.flatten(2).transpose(1, 2)
    for factor in (0.0, 0.5, 1.0):
        legacy = torch.cat(
            (
                model.cls_token.expand(zeros.shape[0], -1, -1) * factor,
                flattened,
            ),
            dim=1,
        )
        legacy = legacy + model.pos_embed * factor
        optimized = model._assemble_embedding_delta(
            patch_delta,
            batch_size=zeros.shape[0],
            factor=factor,
        )
        assert torch.equal(optimized, legacy)

    observed_pointers = {}
    for timestep in (1, 2, 3):
        expected = model._assemble_embedding_delta(
            model.patch_embed(zeros, timestep),
            batch_size=zeros.shape[0],
            factor=model.embedding_factor(timestep),
        )
        observed = model._known_zero_embedding_delta(zeros, timestep)
        assert torch.equal(observed, expected)
        assert (
            model._known_zero_embedding_delta(zeros, timestep).data_ptr()
            == observed.data_ptr()
        )
        observed_pointers[timestep] = observed.data_ptr()

    assert observed_pointers[2] == observed_pointers[3]


def test_attention_delta_operators_telescope():
    generator = torch.Generator().manual_seed(0)
    q_previous = torch.randn(2, 3, 4, 5, generator=generator)
    q_delta = torch.randn(2, 3, 4, 5, generator=generator)
    k_previous = torch.randn(2, 3, 6, 5, generator=generator)
    k_delta = torch.randn(2, 3, 6, 5, generator=generator)
    qk_delta = AttentionMulti()(
        q_delta, k_delta, q_previous, k_previous
    )
    qk_expected = (q_previous + q_delta) @ (
        k_previous + k_delta
    ).transpose(-2, -1) - q_previous @ k_previous.transpose(-2, -1)
    torch.testing.assert_close(qk_delta, qk_expected)

    attention_previous = torch.randn(2, 3, 4, 6, generator=generator)
    attention_delta = torch.randn(2, 3, 4, 6, generator=generator)
    value_previous = torch.randn(2, 3, 6, 5, generator=generator)
    value_delta = torch.randn(2, 3, 6, 5, generator=generator)
    av_delta = AttentionMulti1()(
        attention_delta,
        value_delta,
        attention_previous,
        value_previous,
    )
    av_expected = (attention_previous + attention_delta) @ (
        value_previous + value_delta
    ) - attention_previous @ value_previous
    torch.testing.assert_close(av_delta, av_expected)


def test_strided_shards_are_disjoint_and_complete():
    dataset = list(range(11))
    source_indices = list(range(100, 111))
    shards = [
        shard_dataset(dataset, source_indices, num_shards=3, shard_index=index)
        for index in range(3)
    ]
    local_positions = [set(shard.indices) for shard, _ in shards]
    assert not (local_positions[0] & local_positions[1])
    assert not (local_positions[0] & local_positions[2])
    assert not (local_positions[1] & local_positions[2])
    assert set.union(*local_positions) == set(range(11))
    assert sorted(index for _, indices in shards for index in indices) == source_indices


def test_small_stratified_cohort_rotates_remainder_classes():
    counts = stratified_class_counts(1000, 10, seed=0)
    selected_classes = [index for index, count in enumerate(counts) if count]
    assert len(selected_classes) == 10
    assert selected_classes != list(range(10))
    assert stratified_class_counts(1000, 1000, seed=0) == [1] * 1000


def _index_hash(values):
    return hashlib.sha256(
        ",".join(str(value) for value in values).encode("ascii")
    ).hexdigest()


def _summary_for_shard(index, result_samples=2, path="/data/ImageNet/val"):
    return {
        "manifest": {
            "checkpoint": {"sha256": "test"},
            "conversion": {"timesteps": 8},
            "environment": {"torch": "test", "device": "cuda:0"},
            "dataset": {
                "path": path,
                "global_samples": 4,
                "samples": 2,
                "selection": "full",
                "seed": 0,
                "transform": "test-transform",
                "num_shards": 2,
                "shard_index": index,
                "selected_indices_sha256": _index_hash(range(index, 4, 2)),
            },
        },
        "weight_quantization": {"bits": 5},
        "results": {
            "qann_fp": {
                "label": "QANN-FP-weight",
                "samples": result_samples,
                "correct1": result_samples,
                "correct5": result_samples,
                "elapsed_s": 1.0,
            }
        },
    }


def test_shard_aggregation_rejects_dataset_contract_drift():
    summaries = [
        _summary_for_shard(0),
        _summary_for_shard(1, path="/different/dataset"),
    ]
    with pytest.raises(ValueError, match="dataset contract differs"):
        validate_shards(summaries)


def test_shard_aggregation_rejects_incomplete_result_counts():
    summaries = [_summary_for_shard(0), _summary_for_shard(1, result_samples=1)]
    _, expected_samples = validate_shards(summaries)
    with pytest.raises(ValueError, match="sample count does not match"):
        aggregate_classifier(summaries, "qann_fp", expected_samples)


QUANTIZED_CHECKPOINT = (
    ROOT
    / "results/snn_eval/w5-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
)


@pytest.mark.skipif(
    not QUANTIZED_CHECKPOINT.is_file(),
    reason="local compact checkpoint artifact is not present",
)
def test_compact_checkpoint_load_is_environment_independent(monkeypatch):
    for name in ("SYMLO", "QKMODE", "VMODE", "AAQ", "NRMQ", "FCNQ"):
        monkeypatch.setenv(name, "asym" if name != "SYMLO" else "0")
    monkeypatch.setenv("DIVN", "1")
    model = load_quantized_checkpoint(QUANTIZED_CHECKPOINT)
    metadata = model._deploy_checkpoint_metadata
    assert metadata["bits"] == 5
    assert metadata["granularity"] == "per_channel"
    assert metadata["scope"] == "block"
    assert (metadata["qmin"], metadata["qmax"]) == (-16, 15)
    assert metadata["rounding"] == "floor(x + 0.5)"
    deploy_weight_modules = [
        module for module in model.modules() if hasattr(module, "_deploy_qweight")
    ]
    assert len(deploy_weight_modules) == 48
    assert all(module._deploy_qweight.dtype == torch.int8 for module in deploy_weight_modules)
    assert all(module._deploy_weight_bits_value == 5 for module in deploy_weight_modules)
    assert len(model.state_dict()) == 371
    quantizers = [module for module in model.modules() if isinstance(module, Quan)]
    assert len(quantizers) == 97
    assert sum((module.lo, module.hi) == (-2, 2) for module in quantizers) == 73
    assert sum((module.lo, module.hi) == (0, 2) for module in quantizers) == 24
    attention_modules = [
        module for module in model.modules() if hasattr(module, "divisor_override")
    ]
    assert len(attention_modules) == 12
    assert all(module.divisor_override is None for module in attention_modules)
