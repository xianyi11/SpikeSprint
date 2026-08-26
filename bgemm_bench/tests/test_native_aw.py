from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="module")
def native_aw():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    major, _minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("native b1 mma.sync requires compute capability 8.0+")

    try:
        module = importlib.import_module("bgemm_bench.torch_extension")
    except Exception as exc:  # pragma: no cover - depends on the CUDA toolchain
        pytest.skip(f"native AW module is unavailable: {exc}")

    try:
        available = module.native_available(build=True)
    except Exception as exc:  # pragma: no cover - depends on the CUDA toolchain
        pytest.skip(f"native AW extension cannot be loaded: {exc}")
    if not available:
        pytest.skip("native AW extension is unavailable")
    return module


def _random_qweight(out_features: int, in_features: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        -16,
        16,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()


def _random_signs(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, shape, generator=generator).cuda().float()


def _integer_oracle(signs: torch.Tensor, qweight: torch.Tensor) -> torch.Tensor:
    """Use fp64 on CPU as an exact integer dot-product oracle."""

    flat = signs.reshape(-1, signs.shape[-1]).cpu().double()
    weights = qweight.cpu().double()
    result = flat @ weights.t()
    return result.reshape(*signs.shape[:-1], qweight.shape[0]).cuda().float()


def _attach_deploy_metadata(
    linear: nn.Linear,
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: float,
) -> None:
    linear.register_buffer("_deploy_qweight", qweight, persistent=False)
    linear.register_buffer("_deploy_weight_scale", weight_scale, persistent=False)
    linear.register_buffer(
        "_deploy_weight_bits",
        torch.tensor(5, dtype=torch.int16, device="cuda"),
        persistent=False,
    )
    linear.register_buffer(
        "_deploy_input_scale",
        torch.tensor(activation_scale, device="cuda"),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 5
    linear._deploy_input_scale_value = activation_scale


def _ceil_multiple(value: int, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def test_pack_w5_layout_and_all_signed_codes(native_aw):
    # Rotating every W5 code through both input and output dimensions catches
    # bit-order errors as well as an incorrect sign-plane coefficient.
    codes = torch.arange(-16, 16, dtype=torch.int8)
    rows = [torch.roll(codes, shifts=index) for index in range(32)]
    qweight = torch.stack(rows).cuda()
    original = qweight.clone()

    packed = native_aw.pack_w5(qweight)
    assert isinstance(packed, native_aw.PackedW5)
    assert packed.in_features == 32
    assert packed.out_features == 32
    assert packed.padded_in_features == 512
    assert packed.padded_out_features == 64
    assert packed.data.is_cuda
    assert packed.data.is_contiguous()
    assert packed.data.dtype == torch.int32
    assert packed.packed_bytes == packed.data.numel() * packed.data.element_size()
    assert packed.packed_bytes == 5 * 64 * (512 // 32) * 4

    # The packed object must own the packed bits rather than alias qweight.
    qweight.zero_()
    inputs = torch.eye(32, device="cuda")
    output = native_aw.w5a1_linear(
        inputs,
        packed,
        torch.ones(32, device="cuda"),
        activation_scale=1.0,
    )
    torch.testing.assert_close(output, original.float().t(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("pattern", ["zero", "positive", "negative", "random"])
def test_w5a1_ternary_patterns_are_integer_exact(native_aw, pattern, sparse):
    m, n, k = 7, 11, 73
    qweight = _random_qweight(n, k, seed=101)
    if pattern == "zero":
        signs = torch.zeros(m, k, device="cuda")
    elif pattern == "positive":
        signs = torch.ones(m, k, device="cuda")
    elif pattern == "negative":
        signs = -torch.ones(m, k, device="cuda")
    else:
        signs = _random_signs((m, k), seed=103)

    packed = native_aw.pack_w5(qweight)
    actual = native_aw.w5a1_linear(
        signs,
        packed,
        torch.ones(n, device="cuda"),
        activation_scale=1.0,
        sparse=sparse,
    )
    expected = _integer_oracle(signs, qweight)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 1, 1),
        (3, 63, 31),
        (129, 65, 33),
        (2, 7, 511),
        (5, 64, 512),
        (3, 65, 513),
    ],
)
def test_internal_padding_preserves_shape_and_values(native_aw, m, n, k):
    qweight = _random_qweight(n, k, seed=m * 10000 + n * 100 + k)
    signs = _random_signs((m, k), seed=k * 100 + n)
    packed = native_aw.pack_w5(qweight)

    assert packed.in_features == k
    assert packed.out_features == n
    assert packed.padded_in_features == _ceil_multiple(k, 512)
    assert packed.padded_out_features == _ceil_multiple(n, 64)

    actual = native_aw.w5a1_linear(
        signs,
        packed,
        torch.ones(n, device="cuda"),
        activation_scale=1.0,
    )
    assert actual.shape == (m, n)
    torch.testing.assert_close(
        actual, _integer_oracle(signs, qweight), rtol=0.0, atol=0.0
    )


def test_per_channel_scale_bias_and_batched_shape_match_linear(native_aw):
    batch_shape, n, k = (2, 3), 9, 257
    activation_scale = 0.375
    signs = _random_signs((*batch_shape, k), seed=211)
    inputs = signs * activation_scale
    qweight = _random_qweight(n, k, seed=223)
    scales = torch.linspace(0.015625, 0.25, n, device="cuda")
    bias = torch.linspace(-0.75, 0.5, n, device="cuda")
    packed = native_aw.pack_w5(qweight)

    actual = native_aw.w5a1_linear(
        inputs,
        packed,
        scales,
        bias=bias,
        activation_scale=activation_scale,
    )
    integer_expected = _integer_oracle(signs, qweight)
    oracle = integer_expected * activation_scale * scales + bias

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        linear_reference = F.linear(
            inputs,
            qweight.float() * scales[:, None],
            bias,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    assert actual.shape == (*batch_shape, n)
    torch.testing.assert_close(actual, oracle, rtol=1e-6, atol=2e-5)
    torch.testing.assert_close(actual, linear_reference, rtol=2e-5, atol=2e-4)

    column_scales = scales[:, None]
    column_result = native_aw.w5a1_linear(
        inputs,
        packed,
        column_scales,
        bias=bias,
        activation_scale=activation_scale,
    )
    torch.testing.assert_close(column_result, actual, rtol=0.0, atol=0.0)


def test_validation_rejects_non_ternary_input_and_out_of_range_weights(native_aw):
    scale = 0.25
    valid = torch.tensor([-scale, 0.0, scale], device="cuda")
    assert native_aw.validate_ternary_input(valid, scale)

    invalid = valid.clone()
    invalid[1] = scale / 2
    assert not native_aw.validate_ternary_input(invalid, scale)

    validation_weights = native_aw.pack_w5(
        torch.ones(1, 3, dtype=torch.int8, device="cuda")
    )
    with pytest.raises((ValueError, RuntimeError), match="ternary|scale"):
        native_aw.w5a1_linear(
            invalid[None, :],
            validation_weights,
            torch.ones(1, device="cuda"),
            activation_scale=scale,
        )

    for bad_value in (-17, 16):
        qweight = torch.tensor([[bad_value]], dtype=torch.int8, device="cuda")
        with pytest.raises((ValueError, RuntimeError), match="W5|range|-16|15"):
            native_aw.pack_w5(qweight, validate=True)

    endpoint_weights = torch.tensor([[-16, 15]], dtype=torch.int8, device="cuda")
    packed = native_aw.pack_w5(endpoint_weights, validate=True)
    output = native_aw.w5a1_linear(
        torch.tensor([[1.0, 1.0]], device="cuda"),
        packed,
        torch.ones(1, device="cuda"),
        activation_scale=1.0,
    )
    torch.testing.assert_close(output, torch.tensor([[-1.0]], device="cuda"))


def test_native_aw_uses_the_current_cuda_stream(native_aw):
    n, k = 13, 129
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        qweight = _random_qweight(n, k, seed=307)
        signs = _random_signs((5, k), seed=311)
        packed = native_aw.pack_w5(qweight)
        actual = native_aw.w5a1_linear(
            signs,
            packed,
            torch.ones(n, device="cuda"),
            activation_scale=1.0,
        )
        expected = _integer_oracle(signs, qweight)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_sparse_tile_activity_counts_padded_tiles(native_aw):
    m, n, k = 129, 3, 513
    qweight = _random_qweight(n, k, seed=401)
    packed = native_aw.pack_w5(qweight)
    scales = torch.ones(n, device="cuda")
    signs = torch.zeros(m, k, device="cuda")

    zero_output, zero_stats = native_aw.w5a1_linear_with_stats(
        signs,
        packed,
        scales,
        activation_scale=1.0,
        sparse=True,
    )
    assert zero_stats.total_tiles == 4  # ceil(129/128) * ceil(513/512)
    assert zero_stats.active_tiles == 0
    assert zero_stats.active_fraction == 0.0
    torch.testing.assert_close(zero_output, torch.zeros_like(zero_output))

    signs[0, 0] = 1.0
    signs[128, 512] = -1.0
    output, stats = native_aw.w5a1_linear_with_stats(
        signs,
        packed,
        scales,
        activation_scale=1.0,
        sparse=True,
    )
    assert stats.total_tiles == 4
    assert stats.active_tiles == 2
    assert stats.active_fraction == 0.5
    torch.testing.assert_close(
        output, _integer_oracle(signs, qweight), rtol=0.0, atol=0.0
    )


def test_w5a2_fused_matches_legacy_on_tail_aware_vit_shapes(native_aw):
    # These are the four DeiT block projections.  M=197 and K=768 exercise
    # both the M16 and K256 logical-tail paths that the legacy M128/K512 kernel
    # computes as padding.
    for index, (n, k) in enumerate(
        ((2304, 768), (768, 768), (3072, 768), (768, 3072))
    ):
        signs = _random_signs((197, k), seed=601 + index)
        qweight = _random_qweight(n, k, seed=701 + index)
        packed = native_aw.pack_w5(qweight)
        scales = torch.ones(n, device="cuda")

        fused = native_aw.w5a2_linear(
            signs, packed, scales, activation_scale=1.0
        )
        legacy = native_aw.w5a2_linear_legacy(
            signs, packed, scales, activation_scale=1.0
        )
        expected = signs @ qweight.float().t()
        torch.testing.assert_close(fused, expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(fused, legacy, rtol=0.0, atol=0.0)


def test_reusable_packed_a2_hierarchy_and_dense_sparse_consumers(native_aw):
    m, n, k = 129, 17, 513
    activation_scale = 0.25
    signs = torch.zeros(1, m, k, device="cuda")
    signs[0, 0, 0] = 1
    signs[0, 17, 300] = -1
    signs[0, 128, 512] = 1
    inputs = signs * activation_scale
    qweight = _random_qweight(n, k, seed=809)
    weights = native_aw.pack_w5(qweight)
    activation = native_aw.pack_a2(inputs, activation_scale)

    assert isinstance(activation, native_aw.PackedA2)
    assert activation.input_shape == (1, m, k)
    assert activation.rows == m
    assert activation.padded_rows == 256
    assert activation.padded_in_features == 1024
    assert tuple(activation.coarse_flags.shape) == (2, 2)
    assert tuple(activation.fine_flags.shape) == (16, 4)
    torch.testing.assert_close(
        activation.coarse_flags.cpu(),
        torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8),
    )
    expected_fine = torch.zeros(16, 4, dtype=torch.uint8)
    expected_fine[0, 0] = 1
    expected_fine[1, 1] = 1
    expected_fine[8, 2] = 1
    torch.testing.assert_close(activation.fine_flags.cpu(), expected_fine)
    expected_positive = torch.zeros_like(expected_fine)
    expected_positive[0, 0] = 1
    expected_positive[8, 2] = 1
    expected_negative = torch.zeros_like(expected_fine)
    expected_negative[1, 1] = 1
    torch.testing.assert_close(
        activation.positive_fine_flags.cpu(), expected_positive
    )
    torch.testing.assert_close(
        activation.negative_fine_flags.cpu(), expected_negative
    )
    assert activation.tile_count.cpu().tolist() == [1, 1]
    assert activation.tile_list[:, 0].cpu().tolist() == [0, 1]

    scales = torch.linspace(0.01, 0.03, n, device="cuda")
    bias = torch.linspace(-0.1, 0.1, n, device="cuda")
    expected = _integer_oracle(signs, qweight) * activation_scale * scales + bias
    dense = native_aw.w5a2_linear_packed(
        activation, weights, scales, bias=bias
    )
    sparse = native_aw.w5a2_linear_packed(
        activation, weights, scales, bias=bias, sparse=True
    )
    fine = native_aw.w5a2_linear_packed(
        activation, weights, scales, bias=bias, sparsity="fine"
    )
    sign_aware = native_aw.w5a2_linear_packed(
        activation, weights, scales, bias=bias, sparsity="sign_aware"
    )
    assert dense.shape == (1, m, n)
    torch.testing.assert_close(dense, expected, rtol=1e-6, atol=2e-5)
    torch.testing.assert_close(sparse, dense, rtol=0.0, atol=0.0)
    torch.testing.assert_close(fine, dense, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sign_aware, dense, rtol=0.0, atol=0.0)


def test_sign_aware_fine_skip_preserves_positive_only_fc2_frame(native_aw):
    m, n, k = 197, 768, 3072
    signs = torch.zeros(m, k, device="cuda")
    signs[:, ::37] = 1.0
    qweight = _random_qweight(n, k, seed=907)
    weights = native_aw.pack_w5(qweight)
    activation = native_aw.pack_a2(signs, 1.0)
    scales = torch.ones(n, device="cuda")

    assert int(activation.negative_fine_flags.sum().item()) == 0
    dense = native_aw.w5a2_linear_packed(activation, weights, scales)
    sign_aware = native_aw.w5a2_linear_packed(
        activation, weights, scales, sparsity="sign_aware"
    )
    torch.testing.assert_close(sign_aware, dense, rtol=0.0, atol=0.0)


def test_fine_skip_preserves_bias_for_empty_m16_groups(native_aw):
    # M=17 and N=67 exercise partial M16 and N64 edge tiles.  Every fine tile
    # is empty, but the sparse epilogue must still materialize the bias.
    m, n, k = 17, 67, 513
    signs = torch.zeros(m, k, device="cuda")
    qweight = _random_qweight(n, k, seed=911)
    weights = native_aw.pack_w5(qweight)
    activation = native_aw.pack_a2(signs, 1.0)
    scales = torch.linspace(0.01, 0.03, n, device="cuda")
    bias = torch.linspace(-0.25, 0.25, n, device="cuda")

    assert int(activation.fine_flags.sum().item()) == 0
    expected = bias.expand(m, -1)
    for mode in ("fine", "sign_aware"):
        actual = native_aw.w5a2_linear_packed(
            activation, weights, scales, bias=bias, sparsity=mode
        )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_deploy_runtime_dispatches_native_aw_and_caches_weights(native_aw):
    from bgemm_bench.deploy_runtime import DeployRuntime

    m, n, k = 5, 13, 129
    activation_scale = 0.25
    qweight = _random_qweight(n, k, seed=503)
    weight_scale = torch.linspace(0.01, 0.03, n, device="cuda")
    bias = torch.linspace(-0.2, 0.2, n, device="cuda")
    signs = _random_signs((m, k), seed=509)
    inputs = signs * activation_scale

    linear = nn.Linear(k, n, bias=False, device="cuda")
    with torch.no_grad():
        linear.weight.copy_(qweight.float() * weight_scale[:, None])
    linear.register_buffer("_deploy_qweight", qweight, persistent=False)
    linear.register_buffer(
        "_deploy_weight_scale", weight_scale, persistent=False
    )
    linear.register_buffer(
        "_deploy_weight_bits",
        torch.tensor(5, dtype=torch.int16, device="cuda"),
        persistent=False,
    )
    linear.register_buffer(
        "_deploy_input_scale",
        torch.tensor(activation_scale, device="cuda"),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 5
    linear._deploy_input_scale_value = activation_scale

    runtime = DeployRuntime(
        "snn_bitpack",
        bitpack_backend="native_w5a1",
        validate_native_inputs=True,
    )
    assert runtime.bitpack_backend == "native_w5a2"
    assert runtime.requested_bitpack_backend == "native_w5a1"
    actual_first = runtime.linear("blocks.0.mlp.fc", linear, inputs, bias)
    actual_second = runtime.linear("blocks.0.mlp.fc", linear, inputs, bias)
    expected = F.linear(inputs, linear.weight, bias)
    torch.testing.assert_close(actual_first, expected, rtol=2e-5, atol=2e-4)
    torch.testing.assert_close(actual_second, actual_first, rtol=0.0, atol=0.0)
    assert runtime.counters["native_aw_linear_calls"] == 2
    assert runtime.counters["native_weight_pack_calls"] == 1
    assert runtime.counters["native_weight_cache_hits"] == 1
    assert runtime.counters["native_activation_pack_calls"] == 2
    assert runtime.counters["native_dense_fallback_calls"] == 0
    assert runtime.metadata["native_packed_compute"] is True

    head = nn.Linear(k, n, device="cuda")
    expected_head = F.linear(inputs, head.weight, head.bias)
    actual_head = runtime.linear("snn_bitpack.head", head, inputs, head.bias)
    torch.testing.assert_close(actual_head, expected_head)
    assert runtime.counters["native_dense_fallback_calls"] == 1


def test_deploy_runtime_dispatches_w4a2_from_checkpoint_metadata(native_aw):
    from bgemm_bench.deploy_runtime import DeployRuntime

    m, n, k = 5, 13, 129
    activation_scale = 0.25
    generator = torch.Generator().manual_seed(1501)
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, dtype=torch.int8
    ).cuda()
    weight_scale = torch.linspace(0.01, 0.03, n, device="cuda")
    bias = torch.linspace(-0.2, 0.2, n, device="cuda")
    signs = _random_signs((m, k), seed=1507)
    inputs = signs * activation_scale

    linear = nn.Linear(k, n, bias=False, device="cuda")
    with torch.no_grad():
        linear.weight.copy_(qweight.float() * weight_scale[:, None])
    _attach_deploy_metadata(linear, qweight, weight_scale, activation_scale)
    linear._deploy_weight_bits.fill_(4)
    linear._deploy_weight_bits_value = 4

    runtime = DeployRuntime(
        "snn_bitpack",
        bitpack_backend="native_w4a2",
        validate_native_inputs=True,
    )
    actual = runtime.linear("blocks.0.mlp.fc", linear, inputs, bias)
    integer = _integer_oracle(signs, qweight)
    expected = integer * activation_scale * weight_scale + bias
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=2e-5)
    assert runtime.native_weight_bits == 4
    assert runtime.metadata["native_weight_bits"] == 4
    assert runtime.metadata["bitpack_backend"] == "native_w4a2_tensor_core"
    assert runtime.counters["native_weight_pack_calls"] == 1


@pytest.mark.parametrize(
    ("policy", "steps", "expected_signaware"),
    [
        ("always", 1, 1),
        ("never", 1, 0),
        ("profiled_t7_t8", 6, 0),
        ("profiled_t7_t8", 7, 1),
    ],
)
@pytest.mark.parametrize("validate_native_inputs", [False, True])
def test_fused_stbif_fc2_uses_same_timestep_policy_on_both_sides(
    native_aw, policy, steps, expected_signaware, validate_native_inputs
):
    from bgemm_bench.deploy_runtime import DeployRuntime

    m, n, k = 3, 17, 129
    threshold = 0.25
    qweight = _random_qweight(n, k, seed=1201)
    weight_scale = torch.linspace(0.01, 0.03, n, device="cuda")
    linear = nn.Linear(k, n, bias=False, device="cuda")
    _attach_deploy_metadata(linear, qweight, weight_scale, threshold)
    runtime = DeployRuntime(
        "snn_sparse_bitpack",
        bitpack_backend="native_w5a2",
        native_stbif_pack=True,
        native_aw_sparse_policy=policy,
        validate_native_inputs=validate_native_inputs,
    )
    assert "persistent_float32_V_T" in runtime.metadata[
        "native_stbif_contract"
    ]
    assert runtime.metadata["native_stbif_tracer_dtype"] == "float32"
    api = runtime._ensure_native_api()
    original_linear_packed = api["linear_packed"]
    observed_validation = []

    def record_validation(*args, **kwargs):
        observed_validation.append(kwargs.get("validate_packed"))
        return original_linear_packed(*args, **kwargs)

    api["linear_packed"] = record_validation
    producer = "snn.blocks.0.mlp.act.1"
    consumer = "snn.blocks.0.mlp.fc2.0"

    for timestep in range(steps):
        delta = torch.randn(m, k, device="cuda") * threshold
        token = runtime.native_stbif_step(
            producer,
            delta,
            threshold=threshold,
            qmin=0,
            qmax=2,
        )
        runtime.linear(consumer, linear, token, None, timestep=timestep)

    state = runtime._native_stbif_slots[producer]["state"]
    assert state.voltage.dtype == torch.float32
    assert state.tracer.dtype == torch.float32
    assert state.voltage.numel() * 8 == (
        state.voltage.numel() * state.voltage.element_size()
        + state.tracer.numel() * state.tracer.element_size()
    )
    assert runtime.counters["native_stbif_signaware_consumer_calls"] == (
        expected_signaware
    )
    assert runtime.counters["native_stbif_fine_metadata_calls"] == (
        expected_signaware
    )
    assert observed_validation == [validate_native_inputs] * steps


def test_fused_stbif_rejects_and_discards_stale_pending_frame(native_aw):
    from bgemm_bench.deploy_runtime import DeployRuntime

    m, n, k = 3, 17, 129
    threshold = 0.25
    qweight = _random_qweight(n, k, seed=1217)
    weight_scale = torch.ones(n, device="cuda")
    linear = nn.Linear(k, n, bias=False, device="cuda")
    _attach_deploy_metadata(linear, qweight, weight_scale, threshold)
    runtime = DeployRuntime(
        "snn_sparse_bitpack",
        bitpack_backend="native_w5a2",
        native_stbif_pack=True,
        native_aw_sparse_policy="profiled_t7_t8",
    )
    producer = "snn.blocks.0.mlp.act.1"
    consumer = "snn.blocks.0.mlp.fc2.0"
    token = runtime.native_stbif_step(
        producer,
        torch.randn(m, k, device="cuda"),
        threshold=threshold,
        qmin=0,
        qmax=2,
    )
    with pytest.raises(RuntimeError, match="timestep mismatch"):
        runtime.linear(consumer, linear, token, None, timestep=1)
    with pytest.raises(RuntimeError, match="no pending frame|requires producer"):
        runtime.linear(consumer, linear, token, None, timestep=0)

    runtime.reset_native_stbif(producer)
    token = runtime.native_stbif_step(
        producer,
        torch.randn(m, k, device="cuda"),
        threshold=threshold,
        qmin=0,
        qmax=2,
    )
    runtime.reset_native_stbif(producer)
    with pytest.raises(RuntimeError, match="no pending frame|requires producer"):
        runtime.linear(consumer, linear, token, None, timestep=0)
