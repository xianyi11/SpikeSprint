from __future__ import annotations

import importlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from bgemm_bench.torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    STBIFState,
    stbif_pack_step,
)

W4_CHECKPOINT = (
    REPO_ROOT
    / "bgemm_bench"
    / "results"
    / "snn_eval"
    / "w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


@pytest.fixture(scope="module")
def native_aw():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    major, _minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("native b1 mma.sync requires compute capability 8.0+")
    module = importlib.import_module("bgemm_bench.torch_extension")
    if not module.native_available(build=True):
        pytest.skip("native AW extension is unavailable")
    return module


def _random_qweight(n: int, k: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 8, (n, k), generator=generator, dtype=torch.int8).cuda()


def _random_a2(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, shape, generator=generator).cuda().float()


def _integer_oracle(a2: torch.Tensor, qweight: torch.Tensor) -> torch.Tensor:
    rows = a2.reshape(-1, a2.shape[-1]).cpu().double()
    result = rows @ qweight.cpu().double().t()
    return result.reshape(*a2.shape[:-1], qweight.shape[0]).cuda().float()


def _fragment_a_offset(row: int, word: int) -> int:
    tile_m, row16 = row >> 4, row & 15
    group, row_half = row16 & 7, row16 >> 3
    k_half, word8 = word >> 3, word & 7
    thread_in_group, word_half = word8 & 3, word8 >> 2
    return (
        (((tile_m * 2 + k_half) * 32) + (group * 4 + thread_in_group)) * 4
        + row_half
        + 2 * word_half
    )


def _pack_s81_activation_fragments(
    a2: torch.Tensor, padded_rows: int
) -> torch.Tensor:
    """Reference fragment-ready [M16,K64,lane,register] INT4 pack."""

    rows, k = a2.shape
    codes = torch.zeros(
        (padded_rows, k), device=a2.device, dtype=torch.int64
    )
    codes[:rows] = a2.to(torch.int64) & 0xF
    tiled = codes.reshape(
        padded_rows // 16, 2, 8, k // 64, 2, 4, 8
    ).permute(0, 3, 2, 5, 4, 1, 6)
    tiled = tiled.reshape(padded_rows // 16, k // 64, 32, 2, 2, 8)
    shifts = torch.arange(8, device=a2.device, dtype=torch.int64) * 4
    words = torch.sum(tiled << shifts, dim=-1).reshape(
        padded_rows // 16, k // 64, 32, 4
    )
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32).contiguous()


def test_pack_w4_all_signed_codes_and_storage_reduction(native_aw):
    codes = torch.arange(-8, 8, dtype=torch.int8)
    qweight = torch.stack([torch.roll(codes, shifts=row) for row in range(16)]).cuda()
    original = qweight.clone()

    packed_w4 = native_aw.pack_w4(qweight)
    packed_w5 = native_aw.pack_w5(qweight)
    assert isinstance(packed_w4, native_aw.PackedW4)
    assert tuple(packed_w4.data.shape) == (4, 64 * (512 // 32))
    assert packed_w4.packed_bytes * 5 == packed_w5.packed_bytes * 4

    # Row 0 / K-word 0 maps to fragment offset 0. Check the physical CUDA
    # words independently of the consumer so a coordinated pack/decode bug
    # cannot hide a reversed plane or an incorrect W4 sign bit.
    raw_words = [int(value) & 0xFFFFFFFF for value in packed_w4.data[:, 0].cpu()]
    expected_words = []
    for plane in range(4):
        word = 0
        for lane, code in enumerate(range(-8, 8)):
            word |= (((code & 0xF) >> plane) & 1) << lane
        expected_words.append(word)
    assert raw_words == expected_words

    # Packing must own its bits and reconstruct every W4 two's-complement code.
    qweight.zero_()
    inputs = torch.eye(16, device="cuda")
    actual = native_aw.w4a2_linear(
        inputs,
        packed_w4,
        torch.ones(16, device="cuda"),
        activation_scale=1.0,
    )
    torch.testing.assert_close(actual, original.float().t(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "coarse_sparse"])
@pytest.mark.parametrize("pattern", ["zero", "positive", "negative", "random"])
def test_w4a2_a2_patterns_are_integer_exact(native_aw, sparse, pattern):
    m, n, k = 7, 11, 73
    qweight = _random_qweight(n, k, seed=101)
    if pattern == "zero":
        a2 = torch.zeros(m, k, device="cuda")
    elif pattern == "positive":
        a2 = torch.ones(m, k, device="cuda")
    elif pattern == "negative":
        a2 = -torch.ones(m, k, device="cuda")
    else:
        a2 = _random_a2((m, k), seed=103)

    actual = native_aw.w4a2_linear(
        a2,
        native_aw.pack_w4(qweight),
        torch.ones(n, device="cuda"),
        sparse=sparse,
    )
    torch.testing.assert_close(actual, _integer_oracle(a2, qweight), rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(1, 1, 1), (3, 63, 31), (129, 65, 33), (3, 65, 513)],
)
def test_w4a2_logical_tails_are_exact(native_aw, m, n, k):
    qweight = _random_qweight(n, k, seed=m * 10000 + n * 100 + k)
    a2 = _random_a2((m, k), seed=k * 100 + n)
    actual = native_aw.w4a2_linear(
        a2, native_aw.pack_w4(qweight), torch.ones(n, device="cuda")
    )
    torch.testing.assert_close(actual, _integer_oracle(a2, qweight), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("m", [63, 64, 65, 197])
def test_w4a2_m64_dense_geometry_is_integer_exact(
    native_aw, monkeypatch, m
):
    n, k = 65, 513
    qweight = _random_qweight(n, k, seed=1701 + m)
    a2 = _random_a2((m, k), seed=1901 + m)
    packed_w4 = native_aw.pack_w4(qweight)
    scales = torch.ones(n, device="cuda")
    expected = _integer_oracle(a2, qweight)

    monkeypatch.setenv("BGEMM_W4A2_M_TILE", "128")
    m128 = native_aw.w4a2_linear(a2, packed_w4, scales)
    monkeypatch.setenv("BGEMM_W4A2_M_TILE", "64")
    m64 = native_aw.w4a2_linear(a2, packed_w4, scales)

    torch.testing.assert_close(m128, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(m64, expected, rtol=0.0, atol=0.0)
    assert torch.equal(m64, m128)


def test_w4a2_m64_prepacked_geometry_matches_m128(native_aw, monkeypatch):
    m, n, k = 197, 129, 768
    qweight = _random_qweight(n, k, seed=2003)
    a2 = _random_a2((m, k), seed=2011)
    packed_a2 = native_aw.pack_a2(a2, 1.0)
    packed_w4 = native_aw.pack_w4(qweight)
    scales = torch.ones(n, device="cuda")

    monkeypatch.setenv("BGEMM_W4A2_M_TILE", "128")
    m128 = native_aw.w4a2_linear_packed(
        packed_a2, packed_w4, scales, validate_packed=False
    )
    monkeypatch.setenv("BGEMM_W4A2_M_TILE", "64")
    m64 = native_aw.w4a2_linear_packed(
        packed_a2, packed_w4, scales, validate_packed=False
    )

    torch.testing.assert_close(
        m64, _integer_oracle(a2, qweight), rtol=0.0, atol=0.0
    )
    assert torch.equal(m64, m128)


def test_w4a2_scale_bias_and_leading_dimensions(native_aw):
    shape, n, k = (2, 3, 257), 9, 257
    activation_scale = 0.375
    a2 = _random_a2(shape, seed=211)
    inputs = a2 * activation_scale
    qweight = _random_qweight(n, k, seed=223)
    scales = torch.linspace(0.015625, 0.25, n, device="cuda")
    bias = torch.linspace(-0.75, 0.5, n, device="cuda")

    actual = native_aw.w4a2_linear(
        inputs,
        native_aw.pack_w4(qweight),
        scales,
        bias=bias,
        activation_scale=activation_scale,
    )
    expected = _integer_oracle(a2, qweight) * activation_scale * scales + bias
    assert actual.shape == (2, 3, n)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=2e-5)


def test_w4a2_prepacked_fp16_epilogue_matches_half_oracle(native_aw):
    m, n, k = 197, 130, 768
    activation_scale = 0.375
    a2 = _random_a2((m, k), seed=229)
    qweight = _random_qweight(n, k, seed=233)
    scales = torch.linspace(
        0.015625, 0.0625, n, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.125, 0.125, n, device="cuda", dtype=torch.float16
    )
    actual = native_aw.w4a2_linear_packed(
        native_aw.pack_a2(a2 * activation_scale, activation_scale),
        native_aw.pack_w4(qweight),
        scales,
        bias,
        sparsity="dense",
        validate_packed=False,
    )
    integer = _integer_oracle(a2, qweight).to(torch.float16)
    combined_scale = (
        torch.tensor(activation_scale, device="cuda", dtype=torch.float16)
        * scales
    )
    expected = integer * combined_scale + bias
    assert actual.dtype == torch.float16
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=4 * float(torch.finfo(torch.float16).eps),
    )


@pytest.mark.parametrize("polarity", ["positive", "negative"])
@pytest.mark.parametrize(("n", "k"), [(768, 768), (768, 3072)])
def test_w4a1_single_plane_matches_w4a2(native_aw, polarity, n, k):
    m = 197
    generator = torch.Generator().manual_seed(9000 + n + k)
    binary = torch.randint(
        0, 2, (m, k), generator=generator, dtype=torch.int8
    ).cuda().float()
    activation = binary if polarity == "positive" else -binary
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, dtype=torch.int8
    ).cuda()
    packed_a2 = native_aw.pack_a2(activation, 1.0)
    packed_w4 = native_aw.pack_w4(qweight)
    scale = torch.linspace(
        0.001, 0.01, n, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.05, 0.05, n, device="cuda", dtype=torch.float16
    )

    actual = native_aw.w4a1_linear_packed(
        packed_a2,
        packed_w4,
        scale,
        bias,
        polarity=polarity,
        validate_packed=False,
    )
    expected = native_aw.w4a2_linear_packed(
        packed_a2,
        packed_w4,
        scale,
        bias,
        validate_packed=False,
    )
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=4 * float(torch.finfo(torch.float16).eps),
    )


def test_w4a1_rejects_mixed_a2_activation(native_aw):
    m, n, k = 197, 64, 768
    activation = _random_a2((m, k), seed=9021)
    packed_a2 = native_aw.pack_a2(activation, 1.0)
    packed_w4 = native_aw.pack_w4(_random_qweight(n, k, seed=9023))
    scale = torch.ones(n, device="cuda", dtype=torch.float16)

    with pytest.raises(ValueError, match="opposite activation plane"):
        native_aw.w4a1_linear_packed(
            packed_a2,
            packed_w4,
            scale,
            polarity="positive",
            validate_packed=False,
        )


@pytest.mark.parametrize(("n", "k"), [(128, 768), (128, 3072), (2304, 768)])
def test_w4a1_dynamic_tags_match_w4a2(native_aw, n, k):
    m = 197
    activation = _random_a2((m, k), seed=9031 + k)
    packed_a2 = native_aw.pack_a2(activation, 1.0)
    packed_w4 = native_aw.pack_w4(_random_qweight(n, k, seed=9041 + k))
    scale = torch.linspace(
        0.001, 0.01, n, device="cuda", dtype=torch.float16
    )
    tags_u8 = (
        packed_a2.positive_fine_flags[:, : (k + 255) // 256]
        + 2 * packed_a2.negative_fine_flags[:, : (k + 255) // 256]
    ).contiguous()
    shifts = torch.arange(
        0, 2 * tags_u8.shape[1], 2, device="cuda", dtype=torch.int32
    )
    tags = torch.sum(tags_u8.to(torch.int32) << shifts, dim=1).to(torch.int32)

    actual = native_aw.w4a1_linear_packed_dynamic(
        packed_a2,
        tags,
        packed_w4,
        scale,
        validate_packed=False,
    )
    adaptive = native_aw.w4a1_linear_packed_adaptive(
        packed_a2,
        tags,
        packed_w4,
        scale,
        validate_packed=False,
    )
    expected = native_aw.w4a2_linear_packed(
        packed_a2,
        packed_w4,
        scale,
        validate_packed=False,
    )
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=4 * float(torch.finfo(torch.float16).eps),
    )
    torch.testing.assert_close(
        adaptive,
        expected,
        rtol=0.0,
        atol=4 * float(torch.finfo(torch.float16).eps),
    )


def test_s9_consumer_local_schedule_matches_aggressive_reference(native_aw):
    m, n, k = 197, 768, 3072
    codes = torch.zeros((m, k), dtype=torch.int8)
    scheduled = codes.clone()
    for k256 in range(k // 256):
        block = torch.zeros((16, 256), dtype=torch.int8)
        flat = block.reshape(-1)
        if k256 % 3 == 0:
            flat[:250] = 1
            flat[250:400] = -1
        elif k256 % 3 == 1:
            flat[:150] = 1
            flat[150:400] = -1
        else:
            flat[:350] = 1
            flat[350:600] = -1
        codes[:16, k256 * 256 : (k256 + 1) * 256] = block
        scheduled[:16, k256 * 256 : (k256 + 1) * 256] = block
        if k256 % 3 == 0:
            scheduled[:16, k256 * 256 : (k256 + 1) * 256].clamp_(min=0)
        elif k256 % 3 == 1:
            scheduled[:16, k256 * 256 : (k256 + 1) * 256].clamp_(max=0)

    activation = native_aw.pack_a2(codes.cuda().float(), 1.0, validate=False)
    reference_activation = native_aw.pack_a2(
        scheduled.cuda().float(), 1.0, validate=False
    )
    generator = torch.Generator().manual_seed(9059)
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda(),
        validate=False,
    )
    scale = torch.full((n,), 0.002, device="cuda", dtype=torch.float16)
    voltage = (torch.full_like(codes, 0.5).cuda() - codes.cuda()).half()
    tracer = codes.cuda().clone()

    actual = native_aw.w4a1_linear_packed_dynamic(
        activation,
        None,
        packed_weight,
        scale,
        binary_only=True,
        local_schedule=True,
        rollback_voltage=voltage,
        rollback_tracer=tracer,
        validate_packed=False,
        validate_tags=False,
    )
    expected = native_aw.w4a2_linear_packed(
        reference_activation,
        packed_weight,
        scale,
        validate_packed=False,
    )
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=4 * float(torch.finfo(torch.float16).eps),
    )
    assert torch.equal(
        voltage,
        (torch.full_like(scheduled, 0.5).cuda() - scheduled.cuda()).half(),
    )
    assert torch.equal(tracer, scheduled.cuda())


def test_s9_batched_rollback_matches_integrated_rollback(native_aw):
    m, n, k = 197, 768, 3072
    generator = torch.Generator().manual_seed(9067)
    codes = torch.randint(
        -1, 2, (m, k), generator=generator, dtype=torch.int8
    ).cuda()
    activation = native_aw.pack_a2(codes.float(), 1.0, validate=False)
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda(),
        validate=False,
    )
    scale = torch.full((n,), 0.002, device="cuda", dtype=torch.float16)
    tags = torch.zeros(
        (activation.padded_rows // 16, k // 256),
        device="cuda",
        dtype=torch.uint8,
    )
    tags[: (m + 15) // 16, 0::2] = 1
    tags[: (m + 15) // 16, 1::2] = 2
    tags[: (m + 15) // 16] |= 4  # suppressed plane is nonempty
    initial_voltage = torch.full((m, k), 0.5, device="cuda", dtype=torch.float16)
    initial_tracer = torch.zeros((m, k), device="cuda", dtype=torch.int8)
    integrated_voltage = initial_voltage.clone()
    integrated_tracer = initial_tracer.clone()
    deferred_voltage = initial_voltage.clone()
    deferred_tracer = initial_tracer.clone()

    integrated = native_aw.w4a1_linear_packed_dynamic(
        activation,
        tags,
        packed_weight,
        scale,
        binary_only=True,
        byte_tags=True,
        rollback_voltage=integrated_voltage,
        rollback_tracer=integrated_tracer,
        validate_packed=False,
        validate_tags=False,
    )
    deferred = native_aw.w4a1_linear_packed_dynamic(
        activation,
        tags,
        packed_weight,
        scale,
        binary_only=True,
        byte_tags=True,
        validate_packed=False,
        validate_tags=False,
    )
    native_aw.s9_rollback_batched_(
        [activation], [tags], [deferred_voltage], [deferred_tracer]
    )

    torch.testing.assert_close(integrated, deferred, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        integrated_voltage, deferred_voltage, rtol=0.0, atol=0.0
    )
    assert torch.equal(integrated_tracer, deferred_tracer)


def test_s81_int4_k64_skip_matches_s72_dense(native_aw, monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8.1")
    m, n, k = 197, 64, 3072
    generator = torch.Generator().manual_seed(8101)
    a2 = torch.randint(
        -1, 2, (m, k), generator=generator, dtype=torch.int8
    ).cuda()
    for m16 in range((m + 15) // 16):
        for k64 in range(k // 64):
            if (m16 + 2 * k64) % 3:
                a2[
                    m16 * 16 : min((m16 + 1) * 16, m),
                    k64 * 64 : (k64 + 1) * 64,
                ] = 0
    packed_a2 = native_aw.pack_a2(a2.float(), 1.0)
    packed_w4 = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda()
    )
    scale = torch.linspace(
        0.00390625, 0.03125, n, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.125, 0.125, n, device="cuda", dtype=torch.float16
    )
    flags = torch.zeros(
        (packed_a2.padded_rows // 16, k // 64),
        device="cuda",
        dtype=torch.uint8,
    )
    for m16 in range((m + 15) // 16):
        chunk = a2[m16 * 16 : min((m16 + 1) * 16, m)]
        flags[m16] = (
            chunk.reshape(chunk.shape[0], k // 64, 64)
            .ne(0)
            .any(dim=(0, 2))
            .to(torch.uint8)
        )
    expected = native_aw.w4a2_linear_packed(
        packed_a2,
        packed_w4,
        scale,
        bias,
        sparsity="dense",
        validate_packed=False,
    )
    output = torch.empty((m, n), device="cuda", dtype=torch.float16)
    fragments = _pack_s81_activation_fragments(
        a2, packed_a2.padded_rows
    )
    actual = native_aw.w4a2_linear_packed_s81_out(
        packed_a2,
        packed_w4,
        scale,
        flags,
        fragments,
        output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(actual, expected)
    assert int(flags.sum()) < flags.numel()


def test_s81_fc1_produces_exact_fixed_coordinate_k64_flags(native_aw, monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8.1")
    m, k, n = 197, 768, 3072
    generator = torch.Generator().manual_seed(8111)
    activation = native_aw.pack_a2(
        torch.randint(
            -1, 2, (m, k), generator=generator, dtype=torch.int8
        ).cuda().float(),
        1.0,
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda()
    )
    state = native_aw.W4A2STBIFState.create(activation, n)
    workspace = native_aw.W4A2STBIFPackWorkspace.create(activation, n)
    frame = native_aw.w4a2_linear_packed_stbif(
        activation,
        packed_weight,
        torch.full(
            (n,), 0.00390625, device="cuda", dtype=torch.float16
        ),
        state,
        workspace,
        torch.zeros(n, device="cuda", dtype=torch.float16),
        threshold=0.125,
        validate_packed=False,
    )
    flags = workspace.s81_k64_flags
    fragments = workspace.s81_int4_fragments
    assert flags is not None
    assert fragments is not None
    assert tuple(fragments.shape) == (16, 48, 32, 4)
    positive = frame.positive.cpu()
    negative = frame.negative.cpu()
    expected = torch.zeros_like(flags, device="cpu")
    words_per_row = n // 32
    k512_tiles = words_per_row // 16
    for global_m16 in range(flags.shape[0]):
        for k64 in range(flags.shape[1]):
            active = False
            for row in range(global_m16 * 16, (global_m16 + 1) * 16):
                for word in range(k64 * 2, k64 * 2 + 2):
                    block = (row >> 7) * k512_tiles + (word >> 4)
                    offset = (
                        block * 2048
                        + _fragment_a_offset(row & 127, word & 15)
                    )
                    active |= (
                        int(positive[offset]) != 0
                        or int(negative[offset]) != 0
                    )
            expected[global_m16, k64] = active
    assert torch.equal(flags.cpu(), expected)
    assert int(flags[(m + 15) // 16 :].sum()) == 0


def test_w4_and_w5_prepacked_strict_and_trusted_modes_are_exact(native_aw):
    m, n, k = 129, 17, 513
    a2 = torch.zeros(1, m, k, device="cuda")
    a2[0, 0, 0] = 1
    a2[0, 17, 300] = -1
    a2[0, 128, 512] = 1
    qweight = _random_qweight(n, k, seed=809)
    packed_a2 = native_aw.pack_a2(a2, 1.0)
    packed_w4 = native_aw.pack_w4(qweight)
    packed_w5 = native_aw.pack_w5(qweight)
    scales = torch.ones(n, device="cuda")
    expected = _integer_oracle(a2, qweight)

    for packed, linear in (
        (packed_w4, native_aw.w4a2_linear_packed),
        (packed_w5, native_aw.w5a2_linear_packed),
    ):
        for mode in ("dense", "coarse", "fine", "sign_aware"):
            strict = linear(packed_a2, packed, scales, sparsity=mode)
            trusted = linear(
                packed_a2,
                packed,
                scales,
                sparsity=mode,
                validate_packed=False,
            )
            torch.testing.assert_close(strict, expected, rtol=0.0, atol=0.0)
            torch.testing.assert_close(trusted, strict, rtol=0.0, atol=0.0)


def test_w4_validation_and_signed_endpoints(native_aw):
    for bad_value in (-9, 8):
        with pytest.raises((ValueError, RuntimeError), match="W4|range|-8|7"):
            native_aw.pack_w4(
                torch.tensor([[bad_value]], dtype=torch.int8, device="cuda")
            )

    qweight = torch.tensor([[-8, 7]], dtype=torch.int8, device="cuda")
    output = native_aw.w4a2_linear(
        torch.tensor([[1.0, 1.0]], device="cuda"),
        native_aw.pack_w4(qweight),
        torch.ones(1, device="cuda"),
    )
    torch.testing.assert_close(output, torch.tensor([[-1.0]], device="cuda"))

    with pytest.raises(TypeError, match="PackedW4"):
        native_aw.w4a2_linear(
            torch.ones(1, 2, device="cuda"),
            native_aw.pack_w5(qweight),
            torch.ones(1, device="cuda"),
        )

    packed_a2 = native_aw.pack_a2(torch.ones(1, 2, device="cuda"), 1.0)
    packed_w4 = native_aw.pack_w4(qweight)
    malformed_w4 = replace(packed_w4, data=packed_w4.data[:3].contiguous())
    with pytest.raises(ValueError, match="four W4 bitplanes"):
        native_aw.w4a2_linear_packed(
            packed_a2, malformed_w4, torch.ones(1, device="cuda")
        )


def test_w4_and_w5_reject_malformed_packed_a2_storage(native_aw):
    m, n, k = 129, 5, 513
    activation = native_aw.pack_a2(torch.zeros(m, k, device="cuda"), 1.0)
    qweight = _random_qweight(n, k, seed=991)
    w4 = native_aw.pack_w4(qweight)
    w5 = native_aw.pack_w5(qweight)
    scales = torch.ones(n, device="cuda")

    malformed = (
        replace(
            activation,
            fine_flags=activation.fine_flags.t().contiguous(),
        ),
        replace(
            activation,
            positive=activation.positive.reshape(2, -1),
        ),
        replace(
            activation,
            tile_count=activation.tile_count.to(torch.int64),
        ),
        replace(activation, input_shape=(m * k, 1)),
    )
    for invalid in malformed:
        with pytest.raises((TypeError, ValueError), match="PackedA2"):
            native_aw.w4a2_linear_packed(invalid, w4, scales)
        with pytest.raises((TypeError, ValueError), match="PackedA2"):
            native_aw.w5a2_linear_packed(invalid, w5, scales)


def test_trusted_packed_a2_keeps_header_guards(native_aw):
    m, n, k = 3, 5, 129
    activation = native_aw.pack_a2(torch.zeros(m, k, device="cuda"), 1.0)
    qweight = _random_qweight(n, k, seed=993)
    scales = torch.ones(n, device="cuda")

    for packed, linear in (
        (native_aw.pack_w4(qweight), native_aw.w4a2_linear_packed),
        (native_aw.pack_w5(qweight), native_aw.w5a2_linear_packed),
    ):
        with pytest.raises(TypeError, match="PackedA2"):
            linear(object(), packed, scales, validate_packed=False)
        with pytest.raises(ValueError, match="feature mismatch"):
            linear(
                replace(activation, in_features=k + 1),
                packed,
                scales,
                validate_packed=False,
            )
        with pytest.raises(ValueError, match="representable as float32"):
            linear(
                replace(activation, activation_scale=1e300),
                packed,
                scales,
                validate_packed=False,
            )


def test_native_a2_scale_must_be_representable_as_float32(native_aw):
    inputs = torch.zeros(1, 2, device="cuda")
    qweight = torch.zeros(1, 2, dtype=torch.int8, device="cuda")
    scales = torch.ones(1, device="cuda")
    with pytest.raises(ValueError, match="representable as float32"):
        native_aw.pack_a2(inputs, 1e300, validate=False)
    for packed, linear in (
        (native_aw.pack_w4(qweight), native_aw.w4a2_linear),
        (native_aw.pack_w5(qweight), native_aw.w5a2_linear),
    ):
        with pytest.raises(ValueError, match="representable as float32"):
            linear(
                inputs,
                packed,
                scales,
                activation_scale=1e300,
                validate_input=False,
            )


def test_coarse_kernel_bounds_untrusted_tile_metadata(native_aw):
    m, n, k = 129, 5, 513
    activation = native_aw.pack_a2(torch.zeros(m, k, device="cuda"), 1.0)
    invalid_metadata = replace(
        activation,
        tile_list=torch.full_like(activation.tile_list, -1),
        tile_count=torch.full_like(activation.tile_count, 1 << 20),
    )
    scales = torch.ones(n, device="cuda")
    bias = torch.linspace(-0.5, 0.5, n, device="cuda")
    expected = bias.expand(m, -1)
    qweight = _random_qweight(n, k, seed=997)
    for packed, linear in (
        (native_aw.pack_w4(qweight), native_aw.w4a2_linear_packed),
        (native_aw.pack_w5(qweight), native_aw.w5a2_linear_packed),
    ):
        actual = linear(
            invalid_metadata,
            packed,
            scales,
            bias=bias,
            sparsity="coarse",
        )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def _real_fc1_checkpoint_tensors():
    if not W4_CHECKPOINT.exists():
        pytest.skip(f"missing W4 checkpoint: {W4_CHECKPOINT}")
    bundle = torch.load(W4_CHECKPOINT, map_location="cpu", weights_only=True)
    quantized = bundle["weights"]["blocks.0.mlp.fc1"]
    return {
        "qweight": quantized["qweight"].cuda(),
        "weight_scale": quantized["scale"].cuda(),
        "bias": bundle["float_state"]["blocks.0.mlp.fc1.bias"].cuda(),
        "input_scale": float(
            bundle["activation_quantizers"]["blocks.0.norm2.1"]["threshold"]
        ),
        "threshold": float(
            bundle["activation_quantizers"]["blocks.0.mlp.act.1"]["threshold"]
        ),
    }


def test_w4_fc1_stbif_pack_real_checkpoint_t1_t4_is_bitwise_exact(native_aw):
    tensors = _real_fc1_checkpoint_tensors()
    m, k = 197, 768
    qweight = tensors["qweight"]
    n = int(qweight.shape[0])
    assert tuple(qweight.shape) == (3072, k)
    packed_weight = native_aw.pack_w4(qweight, validate=False)

    generator = torch.Generator().manual_seed(3701)
    inputs = [
        torch.randint(-1, 2, (m, k), generator=generator).cuda().float()
        * tensors["input_scale"]
        for _ in range(4)
    ]
    packed_inputs = [
        native_aw.pack_a2(value, tensors["input_scale"], validate=False)
        for value in inputs
    ]

    output_like = torch.empty((m, n), device="cuda")
    reference_state = STBIFState.create(output_like)
    reference_workspace = STBIFPackWorkspace.create(output_like)
    fused_state = native_aw.W4A2STBIFState.create(packed_inputs[0], n)
    fused_workspace = native_aw.W4A2STBIFPackWorkspace.create(
        packed_inputs[0], n
    )
    fused_state.voltage.fill_(float("nan"))
    fused_state.tracer.fill_(float("nan"))

    for timestep, packed_input in enumerate(packed_inputs):
        step_bias = tensors["bias"] / 2.0 if timestep < 2 else None
        dense = native_aw.w4a2_linear_packed(
            packed_input,
            packed_weight,
            tensors["weight_scale"],
            bias=step_bias,
            validate_packed=False,
        )
        reference = stbif_pack_step(
            dense,
            reference_state,
            threshold=tensors["threshold"],
            qmin=0,
            qmax=2,
            workspace=reference_workspace,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
        )
        actual = native_aw.w4a2_linear_packed_stbif(
            packed_input,
            packed_weight,
            tensors["weight_scale"],
            fused_state,
            fused_workspace,
            bias=step_bias,
            threshold=tensors["threshold"],
            validate_packed=False,
        )

        assert fused_state.current_step == timestep + 1
        assert torch.equal(fused_state.voltage, reference_state.voltage)
        assert torch.equal(fused_state.tracer, reference_state.tracer)
        assert torch.equal(actual.positive, reference.packed.positive)
        assert torch.equal(actual.negative, reference.packed.negative)


def test_w4_fc1_stbif_pack_cuda_graph_reuses_fixed_addresses(native_aw):
    tensors = _real_fc1_checkpoint_tensors()
    m, k, n = 197, 768, 512
    generator = torch.Generator().manual_seed(3907)
    inputs = (
        torch.randint(-1, 2, (m, k), generator=generator).cuda().float()
        * tensors["input_scale"]
    )
    activation = native_aw.pack_a2(
        inputs, tensors["input_scale"], validate=False
    )
    packed_weight = native_aw.pack_w4(
        tensors["qweight"][:n].contiguous(), validate=False
    )
    weight_scale = tensors["weight_scale"][:n].contiguous()
    bias = (tensors["bias"][:n] / 2.0).contiguous()
    state = native_aw.W4A2STBIFState.create(activation, n)
    workspace = native_aw.W4A2STBIFPackWorkspace.create(activation, n)
    state.current_step = 1
    initial_voltage = torch.rand_like(state.voltage)
    initial_tracer = torch.randint(
        0, 3, state.tracer.shape, device="cuda"
    ).float()
    state.voltage.copy_(initial_voltage)
    state.tracer.copy_(initial_tracer)
    addresses = (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        workspace.positive.data_ptr(),
        workspace.negative.data_ptr(),
    )

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        native_aw.w4a2_linear_packed_stbif(
            activation,
            packed_weight,
            weight_scale,
            state,
            workspace,
            bias=bias,
            threshold=tensors["threshold"],
            validate_packed=False,
        )

    reference_state = native_aw.W4A2STBIFState(
        voltage=initial_voltage.clone(),
        tracer=initial_tracer.clone(),
        current_step=1,
    )
    reference_workspace = native_aw.W4A2STBIFPackWorkspace.create(
        activation, n
    )
    reference = native_aw.w4a2_linear_packed_stbif(
        activation,
        packed_weight,
        weight_scale,
        reference_state,
        reference_workspace,
        bias=bias,
        threshold=tensors["threshold"],
        validate_packed=False,
    )

    state.voltage.copy_(initial_voltage)
    state.tracer.copy_(initial_tracer)
    graph.replay()
    torch.cuda.synchronize()

    assert addresses == (
        state.voltage.data_ptr(),
        state.tracer.data_ptr(),
        workspace.positive.data_ptr(),
        workspace.negative.data_ptr(),
    )
    assert torch.equal(state.voltage, reference_state.voltage)
    assert torch.equal(state.tracer, reference_state.tracer)
    assert torch.equal(workspace.positive, reference.positive)
    assert torch.equal(workspace.negative, reference.negative)


def test_w4_fc1_s3_fp16_transpose_matches_half_reference(
    native_aw, monkeypatch
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S3")
    generator = torch.Generator().manual_seed(4013)
    m, n, k = 33, 512, 129
    activation_scale = 0.125
    threshold = 0.25
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, dtype=torch.int8
    ).cuda()
    # Powers of two make the independent PyTorch half reference insensitive
    # to compiler contraction while still exercising scale, bias, and state.
    weight_scale = torch.full(
        (n,), 0.03125, device="cuda", dtype=torch.float16
    )
    bias = torch.full(
        (n,), 0.03125, device="cuda", dtype=torch.float16
    )
    packed_weight = native_aw.pack_w4(qweight)
    inputs = [
        torch.randint(
            -1, 2, (m, k), generator=generator, dtype=torch.int8
        ).cuda()
        for _ in range(2)
    ]
    activations = [
        native_aw.pack_a2(
            value.float() * activation_scale,
            activation_scale,
            validate=False,
        )
        for value in inputs
    ]
    state = native_aw.W4A2STBIFState.create(activations[0], n)
    workspace = native_aw.W4A2STBIFPackWorkspace.create(
        activations[0], n
    )
    assert state.voltage.dtype == torch.float16
    assert state.tracer.dtype == torch.int8
    fp32_state = native_aw.W4A2STBIFState.create(
        activations[0], n, voltage_dtype=torch.float32
    )
    assert fp32_state.voltage.dtype == torch.float32
    assert fp32_state.tracer.dtype == torch.int8

    reference_voltage = torch.full(
        (m, n), 0.5, device="cuda", dtype=torch.float16
    )
    reference_tracer = torch.zeros(
        (m, n), device="cuda", dtype=torch.int8
    )
    activation_scale_half = torch.tensor(
        activation_scale, device="cuda", dtype=torch.float16
    )
    inverse_threshold_half = torch.tensor(
        1.0 / threshold, device="cuda", dtype=torch.float16
    )
    scale = activation_scale_half * weight_scale

    for timestep, (input_codes, activation) in enumerate(
        zip(inputs, activations)
    ):
        accumulator = (
            input_codes.float() @ qweight.float().transpose(0, 1)
        ).to(torch.float16)
        input_delta = accumulator * scale
        if timestep < 2:
            input_delta = input_delta + bias
        accumulated = (
            reference_voltage + input_delta * inverse_threshold_half
        )
        positive = (accumulated >= 1) & (reference_tracer < 2)
        negative = (accumulated < 0) & (reference_tracer > 0)
        codes = positive.to(torch.int8) - negative.to(torch.int8)
        reference_voltage = accumulated - codes.to(torch.float16)
        reference_tracer = reference_tracer + codes
        padded_codes = torch.zeros(
            (128, n), device="cuda", dtype=torch.float32
        )
        padded_codes[:m].copy_(codes)
        reference_packed = native_aw.pack_a2(
            padded_codes, 1.0, validate=False
        )

        actual = native_aw.w4a2_linear_packed_stbif(
            activation,
            packed_weight,
            weight_scale,
            state,
            workspace,
            bias=bias,
            threshold=threshold,
            validate_packed=False,
        )

        assert torch.equal(state.tracer, reference_tracer)
        assert torch.equal(actual.positive, reference_packed.positive)
        assert torch.equal(actual.negative, reference_packed.negative)
        torch.testing.assert_close(
            state.voltage,
            reference_voltage,
            rtol=0.0,
            atol=float(torch.finfo(torch.float16).eps),
        )


@pytest.mark.parametrize(
    ("in_features", "out_features"),
    [(768, 2304), (768, 768), (3072, 768)],
    ids=["qkv", "projection", "fc2"],
)
def test_s6_production_linear_shapes_are_bit_exact(
    native_aw, monkeypatch, in_features, out_features
):
    generator = torch.Generator().manual_seed(in_features + out_features)
    activation = native_aw.pack_a2(
        torch.randint(
            -1,
            2,
            (1, 197, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda().float(),
        1.0,
        validate=False,
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8,
            8,
            (out_features, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        validate=False,
    )
    weight_scale = torch.linspace(
        0.01, 0.03, out_features, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.01, 0.01, out_features, device="cuda", dtype=torch.float16
    )

    outputs = {}
    for variant in ("S5", "S6"):
        monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", variant)
        outputs[variant] = native_aw.w4a2_linear_packed(
            activation,
            packed_weight,
            weight_scale,
            bias,
            sparsity="dense",
            validate_packed=False,
        )
    assert torch.equal(outputs["S5"], outputs["S6"])


def test_s6_production_fused_fc1_is_bit_exact(native_aw, monkeypatch):
    generator = torch.Generator().manual_seed(6191)
    activation = native_aw.pack_a2(
        torch.randint(
            -1, 2, (1, 197, 768), generator=generator, dtype=torch.int8
        ).cuda().float(),
        1.0,
        validate=False,
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8,
            8,
            (3072, 768),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        validate=False,
    )
    weight_scale = torch.linspace(
        0.01, 0.03, 3072, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.01, 0.01, 3072, device="cuda", dtype=torch.float16
    )
    variants = {}
    for variant in ("S5", "S6"):
        monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", variant)
        state = native_aw.W4A2STBIFState.create(activation, 3072)
        workspace = native_aw.W4A2STBIFPackWorkspace.create(
            activation, 3072
        )
        for _ in range(4):
            output = native_aw.w4a2_linear_packed_stbif(
                activation,
                packed_weight,
                weight_scale,
                state,
                workspace,
                bias=bias,
                threshold=0.25,
                validate_packed=False,
            )
        variants[variant] = (
            output.positive.clone(),
            output.negative.clone(),
            state.voltage.clone(),
            state.tracer.clone(),
        )

    for baseline, candidate in zip(variants["S5"], variants["S6"]):
        assert torch.equal(baseline, candidate)


def test_s74_shared_alias_and_fc2_weight_pipeline_are_bit_exact(
    native_aw, monkeypatch
):
    monkeypatch.setenv("BGEMM_W4A2_M_TILE", "32")
    monkeypatch.setenv("BGEMM_S6_DUAL_A2_ACCUM", "1")
    monkeypatch.setenv("BGEMM_S6_FIXED_K_TILES", "1")
    monkeypatch.setenv("BGEMM_S7_2_K256_PIPELINE", "1")
    generator = torch.Generator().manual_seed(6194)
    cases = ((768, 2304), (768, 768), (3072, 768))
    for in_features, out_features in cases:
        activation = native_aw.pack_a2(
            torch.randint(
                -1,
                2,
                (1, 197, in_features),
                generator=generator,
                dtype=torch.int8,
            ).cuda().float(),
            1.0,
            validate=False,
        )
        packed_weight = native_aw.pack_w4(
            torch.randint(
                -8,
                8,
                (out_features, in_features),
                generator=generator,
                dtype=torch.int8,
            ).cuda(),
            validate=False,
        )
        weight_scale = torch.linspace(
            0.01, 0.03, out_features, device="cuda", dtype=torch.float16
        )
        bias = torch.linspace(
            -0.01, 0.01, out_features, device="cuda", dtype=torch.float16
        )
        configs = {
            "S7.3": ("S7.3", "0", "0"),
            "S7.4_direct": ("S7.4", "0", "0"),
            "S7.5": ("S7.5", "2cta", "0"),
        }
        if (in_features, out_features) == (768, 2304):
            configs.update(
                {
                    "S7.4_qkv_default": ("S7.4", None, "0"),
                    "S7.4_qkv_transpose_2cta": ("S7.4", "2cta", "0"),
                    "S7.4_qkv_transpose_3cta": ("S7.4", "3cta", "0"),
                }
            )
        elif (in_features, out_features) == (3072, 768):
            configs["S7.4_fc2_weight_3_stage"] = ("S7.4", "0", "1")
        outputs = {}
        for name, (variant, qkv_mode, fc2_weight_3_stage) in configs.items():
            monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", variant)
            monkeypatch.setenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE", "1")
            monkeypatch.setenv("BGEMM_S7_5_ORDINARY_A_REUSE", "1")
            monkeypatch.setenv("BGEMM_S7_5_FC2_A_REUSE", "1")
            monkeypatch.setenv("BGEMM_S7_5_FC1_A_REUSE", "1")
            monkeypatch.setenv("BGEMM_S7_5_FC1_STEADY_A_REUSE", "1")
            monkeypatch.setenv("BGEMM_S7_4_TRANSPOSE_ALIAS", "1")
            if qkv_mode is None:
                monkeypatch.delenv(
                    "BGEMM_S7_4_QKV_TRANSPOSE_MODE", raising=False
                )
            else:
                monkeypatch.setenv(
                    "BGEMM_S7_4_QKV_TRANSPOSE_MODE", qkv_mode
                )
            monkeypatch.setenv(
                "BGEMM_S7_4_FC2_WEIGHT_3_STAGE", fc2_weight_3_stage
            )
            outputs[name] = native_aw.w4a2_linear_packed(
                activation,
                packed_weight,
                weight_scale,
                bias,
                sparsity="dense",
                validate_packed=False,
            )
        for name, output in outputs.items():
            assert torch.equal(outputs["S7.3"], output), name

    activation = native_aw.pack_a2(
        torch.randint(
            -1, 2, (1, 197, 768), generator=generator, dtype=torch.int8
        ).cuda().float(),
        1.0,
        validate=False,
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8,
            8,
            (3072, 768),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        validate=False,
    )
    weight_scale = torch.linspace(
        0.01, 0.03, 3072, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.01, 0.01, 3072, device="cuda", dtype=torch.float16
    )
    fused = {}
    for variant in ("S7.3", "S7.4", "S7.5"):
        monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", variant)
        monkeypatch.setenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE", "1")
        monkeypatch.setenv("BGEMM_S7_5_ORDINARY_A_REUSE", "1")
        monkeypatch.setenv("BGEMM_S7_5_FC2_A_REUSE", "1")
        monkeypatch.setenv("BGEMM_S7_5_FC1_A_REUSE", "1")
        monkeypatch.setenv("BGEMM_S7_5_FC1_STEADY_A_REUSE", "1")
        state = native_aw.W4A2STBIFState.create(activation, 3072)
        workspace = native_aw.W4A2STBIFPackWorkspace.create(
            activation, 3072
        )
        for _ in range(4):
            output = native_aw.w4a2_linear_packed_stbif(
                activation,
                packed_weight,
                weight_scale,
                state,
                workspace,
                bias=bias,
                threshold=0.25,
                validate_packed=False,
            )
        fused[variant] = (
            output.positive.clone(),
            output.negative.clone(),
            state.voltage.clone(),
            state.tracer.clone(),
        )
    for variant in ("S7.4", "S7.5"):
        for baseline, candidate in zip(fused["S7.3"], fused[variant]):
            assert torch.equal(baseline, candidate), variant


def test_s8_transposed_8x1_slots_and_fc2_are_bit_exact(
    native_aw, monkeypatch
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8")
    generator = torch.Generator().manual_seed(8001)
    m, n, k = 17, 64, 512
    codes = torch.zeros((m, k), device="cuda", dtype=torch.int8)
    active = (
        torch.rand((m, k), generator=generator) < 0.08
    ).cuda()
    signs = torch.randint(
        0, 2, (m, k), generator=generator, dtype=torch.int8
    ).cuda()
    codes[active] = signs[active] * 2 - 1
    activation = native_aw.pack_a2(
        codes.float() * 0.25, 0.25, validate=False
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda(),
        validate=False,
    )
    assert packed_weight.s8_data is not None
    assert packed_weight.s8_int4_data is not None

    groups = (m + 7) // 8
    counts = torch.empty((groups,), device="cuda", dtype=torch.int32)
    entries = torch.empty((groups, k), device="cuda", dtype=torch.int32)
    native_aw.load_native_extension().encode_a2_s8_out(
        activation.positive,
        activation.negative,
        counts,
        entries,
        m,
        k,
    )

    reconstructed = torch.zeros_like(codes).cpu()
    counts_cpu = counts.cpu()
    entries_cpu = entries.cpu()
    for token_group in range(groups):
        for raw_entry in entries_cpu[
            token_group, : int(counts_cpu[token_group])
        ].tolist():
            column = raw_entry & 0x0FFF
            positive = (raw_entry >> 12) & 0xFF
            negative = (raw_entry >> 20) & 0xFF
            for row_in_group in range(8):
                row = token_group * 8 + row_in_group
                if row < m:
                    reconstructed[row, column] = (
                        (positive >> row_in_group) & 1
                    ) - ((negative >> row_in_group) & 1)
    assert torch.equal(reconstructed, codes.cpu())

    scale = torch.linspace(
        0.00390625, 0.03125, n, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.0625, 0.0625, n, device="cuda", dtype=torch.float16
    )
    expected = native_aw.w4a2_linear_packed(
        activation,
        packed_weight,
        scale,
        bias,
        sparsity="dense",
        validate_packed=False,
    )
    output = torch.empty((m, n), device="cuda", dtype=torch.float16)
    actual = native_aw.w4a2_linear_packed_s8_out(
        activation,
        packed_weight,
        scale,
        counts,
        entries,
        output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(actual, expected)
    monkeypatch.setenv("BGEMM_S8_FC2_KERNEL", "bmma")
    bmma_output = torch.empty_like(output)
    native_aw.w4a2_linear_packed_s8_out(
        activation,
        packed_weight,
        scale,
        counts,
        entries,
        bmma_output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(bmma_output, expected)

    segments = k // 32
    segment_counts = torch.empty(
        (groups, segments), device="cuda", dtype=torch.int32
    )
    segment_entries = torch.empty(
        (groups, segments, 32), device="cuda", dtype=torch.int32
    )
    native_aw.load_native_extension().encode_a2_s8_segmented_out(
        activation.positive,
        activation.negative,
        segment_counts,
        segment_entries,
        counts,
        entries,
        m,
        k,
    )
    segmented_output = torch.empty_like(output)
    native_aw.w4a2_linear_packed_s8_segments_out(
        activation,
        packed_weight,
        scale,
        segment_counts,
        segment_entries,
        segmented_output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(segmented_output, expected)

    csr_row_ptr = torch.empty(
        (groups + 1,), device="cuda", dtype=torch.int32
    )
    csr_entries = torch.empty(
        (groups * k,), device="cuda", dtype=torch.int32
    )
    csr_output = torch.empty_like(output)
    native_aw.w4a2_linear_packed_s8_csr_out(
        activation,
        packed_weight,
        scale,
        segment_counts,
        segment_entries,
        csr_row_ptr,
        csr_entries,
        csr_output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(csr_output, expected)
    expected_row_counts = segment_counts.sum(dim=1).cpu()
    row_ptr_cpu = csr_row_ptr.cpu()
    assert int(row_ptr_cpu[0]) == 0
    assert torch.equal(row_ptr_cpu[1:] - row_ptr_cpu[:-1], expected_row_counts)
    valid_entries = csr_entries[: int(row_ptr_cpu[-1])].cpu()
    assert bool((((valid_entries >> 12) & 0xFF) != 0).logical_or(
        ((valid_entries >> 20) & 0xFF) != 0
    ).all())
    for token_group in range(groups):
        begin = int(row_ptr_cpu[token_group])
        end = int(row_ptr_cpu[token_group + 1])
        columns = valid_entries[begin:end] & 0x0FFF
        assert bool((columns[1:] > columns[:-1]).all())

    monkeypatch.setenv("BGEMM_S8_FC2_KERNEL", "s4")
    s4_output = torch.empty_like(output)
    native_aw.w4a2_linear_packed_s8_segments_out(
        activation,
        packed_weight,
        scale,
        segment_counts,
        segment_entries,
        s4_output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(s4_output, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s8_csr_vit_b_specialization_is_bit_exact(native_aw, monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8")
    monkeypatch.setenv("BGEMM_S8_FC2_KERNEL", "s4")
    generator = torch.Generator().manual_seed(8096)
    m, n, k = 197, 64, 3072
    codes = torch.zeros((m, k), dtype=torch.int8)
    active = torch.rand((m, k), generator=generator) < 0.012
    signs = torch.randint(
        0, 2, (m, k), generator=generator, dtype=torch.int8
    )
    codes[active] = signs[active] * 2 - 1
    codes = codes.cuda()
    activation = native_aw.pack_a2(
        codes.float() * 0.125, 0.125, validate=False
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda(),
        validate=False,
    )
    scale = torch.linspace(
        0.00390625, 0.03125, n, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.0625, 0.0625, n, device="cuda", dtype=torch.float16
    )
    expected = native_aw.w4a2_linear_packed(
        activation,
        packed_weight,
        scale,
        bias,
        sparsity="dense",
        validate_packed=False,
    )

    groups = (m + 7) // 8
    segments = k // 32
    segment_counts = torch.empty(
        (groups, segments), device="cuda", dtype=torch.int32
    )
    segment_entries = torch.empty(
        (groups, segments, 32), device="cuda", dtype=torch.int32
    )
    scratch_counts = torch.empty(
        (groups,), device="cuda", dtype=torch.int32
    )
    scratch_entries = torch.empty(
        (groups, k), device="cuda", dtype=torch.int32
    )
    native_aw.load_native_extension().encode_a2_s8_segmented_out(
        activation.positive,
        activation.negative,
        segment_counts,
        segment_entries,
        scratch_counts,
        scratch_entries,
        m,
        k,
    )
    row_ptr = torch.empty(
        (groups + 1,), device="cuda", dtype=torch.int32
    )
    csr_entries = torch.empty(
        (groups * k,), device="cuda", dtype=torch.int32
    )
    actual = torch.empty((m, n), device="cuda", dtype=torch.float16)
    native_aw.w4a2_linear_packed_s8_csr_out(
        activation,
        packed_weight,
        scale,
        segment_counts,
        segment_entries,
        row_ptr,
        csr_entries,
        actual,
        bias,
        validate_packed=False,
    )
    assert torch.equal(actual, expected)
    assert int(row_ptr[0]) == 0
    assert torch.equal(
        row_ptr[1:] - row_ptr[:-1], segment_counts.sum(dim=1)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s83_m32_union_metadata_and_consumers_are_bit_exact(
    native_aw, monkeypatch
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S8.3")
    monkeypatch.setenv("BGEMM_S83_CTA_N", "64")
    generator = torch.Generator().manual_seed(8317)
    m, n, k = 37, 64, 512
    codes = torch.zeros((m, k), dtype=torch.int8)
    active = torch.rand((m, k), generator=generator) < 0.05
    signs = torch.randint(
        0, 2, (m, k), generator=generator, dtype=torch.int8
    )
    codes[active] = signs[active] * 2 - 1
    codes = codes.cuda()
    activation = native_aw.pack_a2(
        codes.float() * 0.125, 0.125, validate=False
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda(),
        validate=False,
    )
    assert packed_weight.s8_int4_data is not None

    groups = (m + 31) // 32
    headers = torch.zeros((groups,), device="cuda", dtype=torch.int32)
    k_indices = torch.empty(
        (groups, k), device="cuda", dtype=torch.int16
    )
    masks = torch.empty((groups, k), device="cuda", dtype=torch.int64)
    native_aw.load_native_extension().encode_a2_s83_out(
        activation.positive,
        activation.negative,
        headers,
        k_indices,
        masks,
        m,
        k,
    )

    counts = (headers & 0xFFFF).cpu()
    indices_cpu = k_indices.cpu()
    masks_cpu = masks.cpu()
    reconstructed = torch.zeros_like(codes, device="cpu")
    for group in range(groups):
        for slot in range(int(counts[group])):
            column = int(indices_cpu[group, slot])
            packed_masks = int(masks_cpu[group, slot]) & ((1 << 64) - 1)
            for tile in range(4):
                positive = (packed_masks >> (tile * 16)) & 0xFF
                negative = (packed_masks >> (tile * 16 + 8)) & 0xFF
                for row_in_tile in range(8):
                    row = group * 32 + tile * 8 + row_in_tile
                    if row < m:
                        reconstructed[row, column] = (
                            (positive >> row_in_tile) & 1
                        ) - ((negative >> row_in_tile) & 1)
    assert torch.equal(reconstructed, codes.cpu())

    scale = torch.linspace(
        0.00390625, 0.03125, n, device="cuda", dtype=torch.float16
    )
    bias = torch.linspace(
        -0.0625, 0.0625, n, device="cuda", dtype=torch.float16
    )
    expected = native_aw.w4a2_linear_packed(
        activation,
        packed_weight,
        scale,
        bias,
        sparsity="dense",
        validate_packed=False,
    )
    output = torch.empty((m, n), device="cuda", dtype=torch.float16)
    native_aw.w4a2_linear_packed_s83_rowslab_out(
        activation,
        packed_weight,
        scale,
        headers,
        k_indices,
        masks,
        output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(output, expected)

    headers.copy_(counts.cuda())
    monkeypatch.setenv("BGEMM_S83_CONSUMER_WARPS", "4")
    four_warp_output = torch.empty_like(output)
    native_aw.w4a2_linear_packed_s83_rowslab_out(
        activation,
        packed_weight,
        scale,
        headers,
        k_indices,
        masks,
        four_warp_output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(four_warp_output, expected)

    headers.copy_(counts.cuda())
    monkeypatch.setenv("BGEMM_S83_CONSUMER_WARPS", "8")
    monkeypatch.setenv("BGEMM_S83_CTA_N", "32")
    n32_output = torch.empty_like(output)
    native_aw.w4a2_linear_packed_s83_rowslab_out(
        activation,
        packed_weight,
        scale,
        headers,
        k_indices,
        masks,
        n32_output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(n32_output, expected)

    headers.copy_(counts.cuda())
    monkeypatch.setenv("BGEMM_S83_CTA_N", "64")
    partial = torch.empty(
        (2, groups * 32, n), device="cuda", dtype=torch.int32
    )
    native_aw.w4a2_linear_packed_s83_splitk_out(
        activation,
        packed_weight,
        scale,
        headers,
        k_indices,
        masks,
        partial,
        output,
        bias,
        validate_packed=False,
    )
    assert torch.equal(output, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("output_layout", ["identity", "heads_to_channels"])
def test_s9_aggressive_scheduler_matches_reference(native_aw, output_layout):
    rows, k, n = 197, 768, 64
    codes = torch.zeros((1, rows, k), dtype=torch.int8)
    blocks = (
        (0, 400, 300, 100),
        (1, 600, 400, 200),
        (2, 400, 100, 300),
    )
    scheduled = codes.clone()
    for k256, nonzero, positive, negative in blocks:
        block = torch.zeros((16, 256), dtype=torch.int8)
        flat = block.reshape(-1)
        flat[:positive] = 1
        flat[positive : positive + negative] = -1
        assert positive + negative == nonzero
        codes[0, :16, k256 * 256 : (k256 + 1) * 256] = block
        scheduled[0, :16, k256 * 256 : (k256 + 1) * 256] = block
    # The two binary blocks retain only their majority polarity.
    scheduled[0, :16, :256].clamp_(min=0)
    scheduled[0, :16, 512:].clamp_(max=0)

    raw = codes.cuda().float()
    expected = scheduled.cuda().float()
    activation = native_aw.pack_a2(raw, 1.0, validate=False)
    tags = torch.empty((16,), device="cuda", dtype=torch.int32)
    voltage = (torch.full_like(raw, 0.5) - raw).half()
    tracer = raw.to(torch.int8)
    kwargs = {}
    if output_layout == "heads_to_channels":
        voltage = voltage.reshape(1, rows, 12, 64).transpose(1, 2).contiguous()
        tracer = tracer.reshape(1, rows, 12, 64).transpose(1, 2).contiguous()
        kwargs = {"heads": 12, "tokens": rows, "head_dim": 64}

    native_aw.s9_schedule_packed_(
        activation,
        tags,
        voltage=voltage,
        tracer=tracer,
        output_layout=output_layout,
        binary_count=512,
        **kwargs,
    )
    expected_voltage = (torch.full_like(expected, 0.5) - expected).half()
    expected_tracer = expected.to(torch.int8)
    if output_layout == "heads_to_channels":
        expected_voltage = (
            expected_voltage.reshape(1, rows, 12, 64)
            .transpose(1, 2)
            .contiguous()
        )
        expected_tracer = (
            expected_tracer.reshape(1, rows, 12, 64)
            .transpose(1, 2)
            .contiguous()
        )
    assert int(tags[0]) == (1 | (3 << 2) | (2 << 4))
    assert torch.count_nonzero(tags[1:]) == 0
    assert torch.equal(voltage, expected_voltage)
    assert torch.equal(tracer, expected_tracer)

    generator = torch.Generator().manual_seed(9009)
    packed_weight = native_aw.pack_w4(
        torch.randint(-8, 8, (n, k), generator=generator, dtype=torch.int8).cuda(),
        validate=False,
    )
    scale = torch.ones((n,), device="cuda", dtype=torch.float16)
    actual = native_aw.w4a2_linear_packed(
        activation, packed_weight, scale, validate_packed=False
    )
    reference = native_aw.w4a2_linear_packed(
        native_aw.pack_a2(expected, 1.0, validate=False),
        packed_weight,
        scale,
        validate_packed=False,
    )
    assert torch.equal(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s9_fused_fc1_emits_strict_m16_k256_tags(native_aw, monkeypatch):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.2")
    monkeypatch.setenv("BGEMM_S9_ENABLE", "1")
    m, k, n = 197, 768, 3072
    generator = torch.Generator().manual_seed(9017)
    activation = native_aw.pack_a2(
        torch.randint(
            -1, 2, (m, k), generator=generator, dtype=torch.int8
        ).cuda().float(),
        1.0,
        validate=False,
    )
    packed_weight = native_aw.pack_w4(
        torch.randint(
            -8, 8, (n, k), generator=generator, dtype=torch.int8
        ).cuda(),
        validate=False,
    )
    state = native_aw.W4A2STBIFState.create(activation, n)
    workspace = native_aw.W4A2STBIFPackWorkspace.create(activation, n)
    frame = native_aw.w4a2_linear_packed_stbif(
        activation,
        packed_weight,
        torch.full((n,), 0.002, device="cuda", dtype=torch.float16),
        state,
        workspace,
        torch.linspace(-0.5, 0.5, n, device="cuda", dtype=torch.float16),
        threshold=1.0,
        validate_packed=False,
    )

    positive = frame.positive.cpu()
    negative = frame.negative.cpu()
    expected = torch.zeros_like(workspace.s9_density_tags, device="cpu")
    k512_tiles = n // 512
    for global_m16 in range(expected.shape[0]):
        for k256 in range(n // 256):
            positive_count = 0
            negative_count = 0
            for row in range(global_m16 * 16, (global_m16 + 1) * 16):
                for word in range(k256 * 8, k256 * 8 + 8):
                    block = (row >> 7) * k512_tiles + (word >> 4)
                    offset = (
                        block * 2048
                        + _fragment_a_offset(row & 127, word & 15)
                    )
                    positive_count += (int(positive[offset]) & 0xFFFFFFFF).bit_count()
                    negative_count += (int(negative[offset]) & 0xFFFFFFFF).bit_count()
            nonzero = positive_count + negative_count
            tag = (
                0
                if nonzero == 0
                else (
                    1 if positive_count >= negative_count else 2
                )
                if nonzero < 512
                else 3
            )
            expected[global_m16, k256] = tag

    assert torch.equal(workspace.s9_density_tags.cpu(), expected)
    tags = [int(tag) for tag in expected.flatten()]
    assert 3 in tags
    assert any(tag in (0, 1, 2) for tag in tags)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s9_deferred_state_commit_matches_integrated_rollback(
    native_aw, monkeypatch
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.2")
    monkeypatch.setenv("BGEMM_S9_ENABLE", "1")
    m, input_features, hidden_features, output_features = 197, 768, 3072, 768
    generator = torch.Generator().manual_seed(9029)
    activation = native_aw.pack_a2(
        torch.randint(
            -1,
            2,
            (m, input_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda().float(),
        1.0,
        validate=False,
    )
    fc1_weight = native_aw.pack_w4(
        torch.randint(
            -8,
            8,
            (hidden_features, input_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        validate=False,
    )
    fc2_weight = native_aw.pack_w4(
        torch.randint(
            -8,
            8,
            (output_features, hidden_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda(),
        validate=False,
    )
    fc1_scale = torch.zeros(
        (hidden_features,), device="cuda", dtype=torch.float16
    )
    fc2_scale = torch.full(
        (output_features,), 0.002, device="cuda", dtype=torch.float16
    )
    bias = torch.zeros(
        (hidden_features,), device="cuda", dtype=torch.float16
    )
    # Exercise both binary tags with a non-empty suppressed plane. The raw
    # direct-byte tags are 5 (positive selected) and 6 (negative selected).
    for k256 in range(hidden_features // 256):
        base = k256 * 256
        if k256 % 2 == 0:
            bias[base] = 0.625
            bias[base + 1] = -0.625
        else:
            bias[base] = 0.625
            bias[base + 1 : base + 3] = -0.625
    initial_voltage = torch.full(
        (m, hidden_features), 0.5, dtype=torch.float16
    )
    for m16 in range((m + 15) // 16):
        row_start = 16 * m16
        row_end = min(row_start + 16, m)
        for k256 in range(hidden_features // 256):
            block = torch.full(
                ((row_end - row_start) * 256,), 0.5, dtype=torch.float16
            )
            positive_count = (17 * m16 + 13 * k256) % 400
            negative_count = (11 * m16 + 19 * k256) % 300
            block[:positive_count] = 1.25
            block[
                positive_count : positive_count + negative_count
            ] = -0.25
            initial_voltage[
                row_start:row_end, k256 * 256 : (k256 + 1) * 256
            ] = block.view(row_end - row_start, 256)

    def run(deferred: bool, lazy: bool = False, gated: bool = False):
        monkeypatch.setenv(
            "BGEMM_S9_DEFER_STATE_COMMIT", "1" if deferred else "0"
        )
        monkeypatch.setenv(
            "BGEMM_S9_LAZY_RETAINED_COMMIT", "1" if lazy else "0"
        )
        monkeypatch.setenv(
            "BGEMM_S9_FC1_GATED_COMMIT", "1" if gated else "0"
        )
        state = native_aw.W4A2STBIFState.create(activation, hidden_features)
        state.voltage.copy_(initial_voltage)
        state.tracer.fill_(1)
        state.current_step = 1
        workspace = native_aw.W4A2STBIFPackWorkspace.create(
            activation, hidden_features
        )
        outputs = []
        frames = []
        tags = []
        for _ in range(4):
            frame = native_aw.w4a2_linear_packed_stbif(
                activation,
                fc1_weight,
                fc1_scale,
                state,
                workspace,
                bias,
                threshold=1.0,
                validate_packed=False,
            )
            output = native_aw.w4a1_linear_packed_dynamic(
                frame,
                workspace.s9_density_tags,
                fc2_weight,
                fc2_scale,
                binary_only=True,
                byte_tags=True,
                rollback_voltage=None if gated else state.voltage,
                rollback_tracer=None if gated else state.tracer,
                validate_packed=False,
                validate_tags=False,
            )
            outputs.append(output.clone())
            frames.append((frame.positive.clone(), frame.negative.clone()))
            tags.append(workspace.s9_density_tags.clone())
        torch.cuda.synchronize()
        return outputs, state, frames, tags

    rollback_output, rollback_state, rollback_frame, rollback_tags = run(False)
    deferred_output, deferred_state, deferred_frame, deferred_tags = run(True)
    lazy_output, lazy_state, lazy_frame, lazy_tags = run(True, lazy=True)
    gated_output, gated_state, gated_frame, gated_tags = run(True, gated=True)

    for rollback_planes, deferred_planes, lazy_planes in zip(
        rollback_frame, deferred_frame, lazy_frame
    ):
        assert torch.equal(rollback_planes[0], deferred_planes[0])
        assert torch.equal(rollback_planes[1], deferred_planes[1])
        assert torch.equal(rollback_planes[0], lazy_planes[0])
        assert torch.equal(rollback_planes[1], lazy_planes[1])
    for rollback_tag, deferred_tag, lazy_tag in zip(
        rollback_tags, deferred_tags, lazy_tags
    ):
        assert torch.equal(rollback_tag, deferred_tag)
        assert torch.equal(rollback_tag, lazy_tag)
    for rollback_value, deferred_value, lazy_value in zip(
        rollback_output, deferred_output, lazy_output
    ):
        assert torch.equal(rollback_value, deferred_value)
        assert torch.equal(rollback_value, lazy_value)
    first_tags = set(torch.unique(rollback_tags[0]).cpu().tolist())
    assert {0, 5, 6}.issubset(first_tags)
    assert first_tags.issubset({0, 3, 5, 6})
    assert torch.equal(rollback_state.voltage, deferred_state.voltage)
    assert torch.equal(rollback_state.tracer, deferred_state.tracer)
    assert torch.equal(rollback_state.voltage, gated_state.voltage)
    assert torch.equal(rollback_state.tracer, gated_state.tracer)
    for reference_tag, gated_tag in zip(rollback_tags, gated_tags):
        assert torch.equal(reference_tag & 3, gated_tag & 3)
    for reference_value, gated_value in zip(rollback_output, gated_output):
        assert torch.equal(reference_value, gated_value)

    # The gated producer materializes only retained spikes. Its packed frame
    # can differ from the candidate frame, but every suppressed bit is zero.
    for (positive, negative), tag_tensor in zip(gated_frame, gated_tags):
        assert torch.count_nonzero(tag_tensor & ~3) == 0

    # Lazy commit intentionally leaves only the final timestep's retained
    # spike pending because inference resets the state after readout. Apply
    # that logical commit once and compare the canonical state as well.
    final_positive = lazy_frame[-1][0].cpu().flatten()
    final_negative = lazy_frame[-1][1].cpu().flatten()
    final_tags = lazy_tags[-1].cpu()
    retained = torch.zeros((m, hidden_features), dtype=torch.int8)
    k512_tiles = hidden_features // 512
    for row in range(m):
        for word in range(hidden_features // 32):
            block = (row >> 7) * k512_tiles + (word >> 4)
            offset = block * 2048 + _fragment_a_offset(row & 127, word & 15)
            tag = int(final_tags[row >> 4, word >> 3]) & 3
            positive_word = int(final_positive[offset]) & 0xFFFFFFFF
            negative_word = int(final_negative[offset]) & 0xFFFFFFFF
            for bit in range(32):
                code = 0
                if tag in (1, 3):
                    code += (positive_word >> bit) & 1
                if tag in (2, 3):
                    code -= (negative_word >> bit) & 1
                retained[row, word * 32 + bit] = code
    retained = retained.cuda()
    canonical_lazy_voltage = lazy_state.voltage - retained.to(torch.float16)
    canonical_lazy_tracer = lazy_state.tracer + retained
    assert torch.equal(rollback_state.voltage, canonical_lazy_voltage)
    assert torch.equal(rollback_state.tracer, canonical_lazy_tracer)
    for rollback_step, deferred_step in zip(rollback_output, deferred_output):
        torch.testing.assert_close(
            rollback_step,
            deferred_step,
            rtol=0.0,
            atol=4 * float(torch.finfo(torch.float16).eps),
        )
