from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torch_extension import p4_w4a4


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="P4 kernels require CUDA"
)


def _pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    encoded = (values.to(torch.int16) & 0xF).to(torch.uint8)
    return (
        encoded[..., 0::2] | (encoded[..., 1::2] << 4)
    ).contiguous()


@pytest.mark.parametrize("backend", ["cutlass", "atom"])
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (200, 2304, 768),
        (200, 768, 768),
        (200, 3072, 768),
        (200, 768, 3072),
        (200, 200, 64),
        (200, 64, 224),
    ],
)
def test_p4_gemm_matches_integer_reference(
    backend: str, m: int, n: int, k: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1701)
    a = torch.randint(
        -8, 8, (m, k), dtype=torch.int8, device="cuda", generator=generator
    )
    b = torch.randint(
        -8, 8, (n, k), dtype=torch.int8, device="cuda", generator=generator
    )
    output = torch.empty((m, n), dtype=torch.int32, device="cuda")
    p4_w4a4.gemm_out(
        _pack_signed_int4(a),
        _pack_signed_int4(b),
        output,
        backend=backend,
    )
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # These bounded integer sums are exactly representable in FP32.  CUDA
        # does not expose an int32 torch.matmul reference implementation.
        reference = (a.float() @ b.float().t()).to(torch.int32)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_repository_bitblas_runtime_matches_cutlass() -> None:
    runtime = (
        Path(__file__).resolve().parents[1]
        / "third_party"
        / "p4"
        / "BitBLAS"
        / "3rdparty"
        / "tilelang"
        / "build"
        / "libtilelang.so"
    )
    if not runtime.is_file():
        pytest.skip("run scripts/install_p4_bitblas.sh first")
    generator = torch.Generator(device="cuda").manual_seed(1701)
    a = torch.randint(
        -8, 8, (32, 64), dtype=torch.int8, device="cuda", generator=generator
    )
    b = torch.randint(
        -8, 8, (64, 64), dtype=torch.int8, device="cuda", generator=generator
    )
    packed_a = _pack_signed_int4(a)
    packed_b = _pack_signed_int4(b)
    reference = torch.empty((32, 64), dtype=torch.int32, device="cuda")
    output = torch.empty_like(reference)
    p4_w4a4.gemm_out(packed_a, packed_b, reference, backend="cutlass")
    p4_w4a4.gemm_out(packed_a, packed_b, output, backend="bitblas")
    torch.testing.assert_close(output, reference, rtol=0, atol=0)


@pytest.mark.parametrize("transform_mode", [0, 1, 2])
def test_p3_aligned_pipeline_tail_matches_separate_kernels(
    transform_mode: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1911)
    rows, padded_rows, features = 197, 200, 768
    accumulator = torch.randint(
        -4096,
        4096,
        (padded_rows, features),
        dtype=torch.int32,
        device="cuda",
        generator=generator,
    )
    weight_scale = torch.rand(
        features, dtype=torch.float32, device="cuda", generator=generator
    ) * 0.02
    bias = torch.randn(
        features, dtype=torch.float32, device="cuda", generator=generator
    ) * 0.1
    residual = torch.randn(
        rows, features, dtype=torch.float16, device="cuda", generator=generator
    )
    output_reference = torch.empty_like(residual)
    output_fused = torch.empty_like(residual)
    packed_reference = torch.empty(
        padded_rows * features // 2, dtype=torch.uint8, device="cuda"
    )
    packed_fused = torch.empty_like(packed_reference)
    thresholds = torch.tensor(
        [-0.75, -0.25, 0.25, 0.75], dtype=torch.float16, device="cuda"
    )
    alpha = torch.linspace(
        0.75, 1.25, features, dtype=torch.float16, device="cuda"
    )
    beta = torch.linspace(
        -0.1, 0.1, features, dtype=torch.float16, device="cuda"
    )
    gamma = torch.tensor([0.875], dtype=torch.float16, device="cuda")
    extension = p4_w4a4.load_p4_w4a4_extension()
    extension.epilogue_out_fp16(
        accumulator,
        weight_scale,
        bias,
        residual,
        output_reference,
        0.125,
    )
    p4_w4a4.pack_out_fp16(
        output_reference,
        packed_reference,
        thresholds,
        alpha if transform_mode == 1 else None,
        beta if transform_mode == 1 else None,
        gamma if transform_mode == 1 else None,
        qmin=-2,
        qmax=2,
        transform_mode=transform_mode,
    )
    extension.pipeline_epilogue_out_fp16(
        accumulator,
        weight_scale,
        bias,
        residual,
        output_fused,
        packed_fused,
        thresholds,
        alpha if transform_mode == 1 else None,
        beta if transform_mode == 1 else None,
        gamma if transform_mode == 1 else None,
        0.125,
        -2,
        2,
        transform_mode,
    )
    assert torch.equal(output_fused, output_reference)
    assert torch.equal(packed_fused, packed_reference)


def test_repository_bitblas_fixed_batch_matches_cutlass(monkeypatch) -> None:
    runtime = (
        Path(__file__).resolve().parents[1]
        / "third_party"
        / "p4"
        / "BitBLAS"
        / "3rdparty"
        / "tilelang"
        / "build"
        / "libtilelang.so"
    )
    if not runtime.is_file():
        pytest.skip("run scripts/install_p4_bitblas.sh first")
    monkeypatch.setenv("BGEMM_QANN_P4_P3_ALIGNED", "1")
    generator = torch.Generator(device="cuda").manual_seed(2027)
    a = torch.randint(
        -8, 8, (12, 200, 64), dtype=torch.int8, device="cuda",
        generator=generator,
    )
    b = torch.randint(
        -8, 8, (12, 200, 64), dtype=torch.int8, device="cuda",
        generator=generator,
    )
    packed_a = _pack_signed_int4(a)
    packed_b = _pack_signed_int4(b)
    reference = torch.empty((12, 200, 200), dtype=torch.int32, device="cuda")
    output = torch.empty_like(reference)
    p4_w4a4.gemm_out(packed_a, packed_b, reference, backend="cutlass")
    p4_w4a4.gemm_out(packed_a, packed_b, output, backend="bitblas")
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
