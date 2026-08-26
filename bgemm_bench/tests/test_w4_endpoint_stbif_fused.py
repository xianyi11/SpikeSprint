from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from bgemm_bench.torch_extension.dyht_stbif_pack import (  # noqa: E402
    DyHTEndpointSTBIFPackState,
    dyht_endpoint_stbif_pack_step,
    load_dyht_stbif_pack_extension,
)
from bgemm_bench.torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    load_stbif_pack_extension,
)


@pytest.fixture(scope="module")
def native_aw():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    major, _minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("native b1 mma.sync requires compute capability 8.0+")
    module = importlib.import_module("bgemm_bench.torch_extension")
    module.load_native_extension()
    load_stbif_pack_extension()
    load_dyht_stbif_pack_extension()
    return module


def _assert_zero_padding(frame) -> None:
    words_per_row = frame.padded_in_features // 32
    logical_words = frame.in_features // 32
    offsets = []
    for row in range(frame.padded_rows):
        first_word = logical_words if row < frame.rows else 0
        for word in range(first_word, words_per_row):
            local_row, local_word = row & 127, word & 15
            tile_m, row16 = local_row >> 4, local_row & 15
            group, row_half = row16 & 7, row16 >> 3
            k_half, word8 = local_word >> 3, local_word & 7
            thread_in_group, word_half = word8 & 3, word8 >> 2
            fragment_offset = (
                (((tile_m * 2 + k_half) * 32)
                  + (group * 4 + thread_in_group))
                * 4
                + row_half
                + 2 * word_half
            )
            coarse_block = (row >> 7) * (words_per_row // 16) + (word >> 4)
            offsets.append(coarse_block * (128 * 16) + fragment_offset)
    padding_offsets = torch.tensor(offsets, device="cuda", dtype=torch.long)
    for plane in (frame.positive, frame.negative):
        assert not bool(plane[padding_offsets].count_nonzero().item())


@pytest.mark.parametrize("in_features", [768, 3072], ids=["projection", "fc2"])
@pytest.mark.parametrize(
    "s10_init_specialization", [False, True], ids=["runtime-state", "init-only"]
)
def test_s753_w4_endpoint_matches_unfused_t1_t8(
    native_aw, monkeypatch, in_features, s10_init_specialization
):
    monkeypatch.setenv("BGEMM_SNN_OPT_VARIANT", "S7.5")
    monkeypatch.setenv("BGEMM_S7_4_TRANSPOSE_ALIAS", "1")
    monkeypatch.setenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE", "1")
    monkeypatch.setenv("BGEMM_S7_5_ORDINARY_A_REUSE", "1")
    monkeypatch.setenv("BGEMM_S7_5_FC2_A_REUSE", "1")
    monkeypatch.setenv(
        "BGEMM_S10_FUSED_STBIF_VEC4",
        "1" if s10_init_specialization else "0",
    )
    monkeypatch.setenv("BGEMM_S10_QKV_TAIL", "0")
    monkeypatch.setenv("BGEMM_S10_ENDPOINT_VEC4", "0")

    rows, out_features = 197, 768
    input_scale = 0.125
    output_threshold = 0.25
    generator = torch.Generator().manual_seed(7530 + in_features)
    qweight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).cuda()
    packed_weight = native_aw.pack_w4(qweight, validate=False)
    weight_scale = torch.linspace(
        0.001953125,
        0.015625,
        out_features,
        device="cuda",
        dtype=torch.float16,
    ).contiguous()
    linear_bias = torch.linspace(
        -0.0625,
        0.0625,
        out_features,
        device="cuda",
        dtype=torch.float16,
    ).contiguous()
    endpoint_scale = torch.linspace(
        0.25,
        1.0,
        out_features,
        device="cuda",
        dtype=torch.float16,
    ).contiguous()
    endpoint_bias = (
        0.5
        + torch.randn(
            (8, out_features),
            generator=generator,
            dtype=torch.float16,
        ).cuda()
        * 0.015625
    ).contiguous()

    input_like = torch.empty(
        (1, rows, out_features), device="cuda", dtype=torch.float16
    )
    reference_state = DyHTEndpointSTBIFPackState.create(input_like)
    fused_state = DyHTEndpointSTBIFPackState.create(input_like)
    reference_workspace = STBIFPackWorkspace.create(input_like)
    fused_workspace = STBIFPackWorkspace.create(input_like)
    reference_residual = torch.empty_like(input_like)
    fused_residual = fused_workspace.spike
    fused_state.cumulative_input.fill_(float("nan"))
    fused_state.tracer.fill_(127)
    fused_workspace.positive.fill_(-1)
    fused_workspace.negative.fill_(-1)

    for timestep in range(8):
        codes = torch.randint(
            -1,
            2,
            (1, rows, in_features),
            generator=generator,
            dtype=torch.int8,
        ).cuda()
        activation = native_aw.pack_a2(
            codes.float() * input_scale,
            input_scale,
            validate=False,
        )
        residual = (
            torch.randn(
                input_like.shape,
                generator=generator,
                dtype=torch.float16,
            ).cuda()
            * 0.0625
        ).contiguous()
        step_bias = linear_bias / 2 if timestep < 2 else None
        dense = native_aw.w4a2_linear_packed(
            activation,
            packed_weight,
            weight_scale,
            bias=step_bias,
            validate_packed=False,
        )
        reference = dyht_endpoint_stbif_pack_step(
            dense,
            endpoint_scale,
            endpoint_bias,
            reference_state,
            threshold=output_threshold,
            qmin=-2,
            qmax=2,
            workspace=reference_workspace,
            emit_dense=False,
            emit_fine=False,
            build_coarse=False,
            residual_in=residual,
            residual_out=reference_residual,
        )
        actual = native_aw.w4a2_linear_packed_endpoint_stbif(
            activation,
            packed_weight,
            weight_scale,
            residual,
            fused_residual,
            endpoint_scale,
            endpoint_bias,
            fused_state,
            fused_workspace,
            step_bias,
            threshold=output_threshold,
            qmin=-2,
            qmax=2,
            validate_packed=False,
        )

        assert reference_state.current_step == timestep + 1
        assert fused_state.current_step == timestep + 1
        assert torch.equal(fused_residual, reference_residual)
        assert torch.equal(
            fused_state.cumulative_input, reference_state.cumulative_input
        )
        assert torch.equal(fused_state.tracer, reference_state.tracer)
        assert torch.equal(actual.positive, reference.packed.positive)
        assert torch.equal(actual.negative, reference.packed.negative)
        _assert_zero_padding(actual)
