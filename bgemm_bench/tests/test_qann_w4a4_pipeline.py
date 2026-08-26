from __future__ import annotations

import sys
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bgemm_bench" / "scripts"))

from bgemm_bench.torch_extension.qann_w4a4 import (  # noqa: E402
    W4A4Linear,
    convert_qann_to_w4a4_,
    load_qann_w4a4_extension,
)
import eval_snn_timesteps as evaluation  # noqa: E402


CHECKPOINT = (
    REPO_ROOT
    / "bgemm_bench"
    / "results"
    / "snn_eval"
    / "w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


class Quantizer(nn.Module):
    def __init__(self, scale: float, qmin: int, qmax: int):
        super().__init__()
        self.s = nn.Parameter(torch.tensor(scale))
        self.s_max = nn.Parameter(
            torch.tensor(1000.0), requires_grad=False
        )
        self.lo = qmin
        self.hi = qmax


class DyHT(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.linspace(0.75, 1.25, channels))
        self.beta = nn.Parameter(torch.linspace(-0.1, 0.1, channels))
        self.gamma = nn.Parameter(torch.tensor([0.875]))


def make_linear(n: int, k: int, seed: int) -> nn.Linear:
    generator = torch.Generator().manual_seed(seed)
    qweight = torch.randint(
        -8, 8, (n, k), generator=generator, dtype=torch.int8
    )
    weight_scale = torch.linspace(0.001, 0.02, n)
    bias = torch.linspace(-0.25, 0.5, n)
    linear = nn.Linear(k, n).cuda().half()
    with torch.no_grad():
        linear.weight.copy_(
            qweight.cuda().half() * weight_scale.cuda().half()[:, None]
        )
        linear.bias.copy_(bias.cuda().half())
    linear.register_buffer(
        "_deploy_qweight", qweight.cuda().contiguous(), persistent=False
    )
    linear.register_buffer(
        "_deploy_weight_scale",
        weight_scale.cuda().contiguous(),
        persistent=False,
    )
    linear._deploy_weight_bits_value = 4
    return linear


@pytest.fixture(scope="module", autouse=True)
def require_s4_tensor_cores():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("signed-s4 Tensor Cores require sm80+")
    load_qann_w4a4_extension()


def make_chain() -> list[W4A4Linear]:
    q_signed = Quantizer(0.125, -2, 2).cuda().half()
    q_unsigned = Quantizer(0.125, 0, 2).cuda().half()
    return [
        W4A4Linear(make_linear(768, 768, 11), q_signed),
        W4A4Linear(
            make_linear(3072, 768, 12),
            q_signed,
            input_dyht=DyHT(768).cuda().half(),
        ),
        W4A4Linear(
            make_linear(768, 3072, 13),
            q_unsigned,
            relu_input=True,
        ),
        W4A4Linear(
            make_linear(2304, 768, 14),
            q_signed,
            input_dyht=DyHT(768).cuda().half(),
        ),
    ]


def test_fp16_producer_epilogue_pipeline_is_bit_exact():
    reference = make_chain()
    pipeline = make_chain()
    for ref, piped in zip(reference, pipeline):
        piped.packed_weight.copy_(ref.packed_weight)
        piped.weight_scale.copy_(ref.weight_scale)
        piped.bias.copy_(ref.bias)
        if ref.dyht_alpha is not None:
            piped.dyht_alpha.copy_(ref.dyht_alpha)
            piped.dyht_beta.copy_(ref.dyht_beta)
            piped.dyht_gamma.copy_(ref.dyht_gamma)
    for producer, consumer in zip(pipeline, pipeline[1:]):
        producer.pipeline_to(consumer)

    generator = torch.Generator().manual_seed(1701)
    x = torch.randn((1, 7, 768), generator=generator).cuda().half()
    residual0 = torch.randn(
        (1, 7, 768), generator=generator
    ).cuda().half()
    residual2 = torch.randn(
        (1, 7, 768), generator=generator
    ).cuda().half()

    with torch.inference_mode():
        ref0 = reference[0](x, residual=residual0).clone()
        ref1 = reference[1](ref0).clone()
        ref2 = reference[2](ref1, residual=residual2).clone()
        ref3 = reference[3](ref2).clone()

        out0 = pipeline[0](x, residual=residual0).clone()
        out1 = pipeline[1](out0).clone()
        out2 = pipeline[2](out1, residual=residual2).clone()
        out3 = pipeline[3](out2).clone()

    for expected, actual in zip(
        (ref0, ref1, ref2, ref3), (out0, out1, out2, out3)
    ):
        assert torch.equal(expected, actual)
    for ref, piped in zip(reference[1:], pipeline[1:]):
        assert torch.equal(
            ref._packed_activation, piped._packed_activation
        )


def test_full_qann_pipeline_is_bit_exact_at_every_block():
    previous = os.environ.get("BGEMM_QANN_W4A4_PIPELINE_PACK")
    try:
        os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = "0"
        reference = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(reference)
        os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = "1"
        pipeline = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(pipeline)
    finally:
        if previous is None:
            os.environ.pop("BGEMM_QANN_W4A4_PIPELINE_PACK", None)
        else:
            os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = previous

    reference_blocks = []
    pipeline_blocks = []
    handles = []
    for block in reference.blocks:
        handles.append(
            block.register_forward_hook(
                lambda _module, _inputs, output:
                reference_blocks.append(output.clone())
            )
        )
    for block in pipeline.blocks:
        handles.append(
            block.register_forward_hook(
                lambda _module, _inputs, output:
                pipeline_blocks.append(output.clone())
            )
        )
    images = torch.randn(
        (1, 3, 224, 224), generator=torch.Generator().manual_seed(8177)
    ).cuda().half()
    with torch.inference_mode():
        expected = reference(images).clone()
        actual = pipeline(images).clone()
    for handle in handles:
        handle.remove()

    assert len(reference_blocks) == len(pipeline_blocks) == 12
    for expected_block, actual_block in zip(
        reference_blocks, pipeline_blocks
    ):
        assert torch.equal(expected_block, actual_block)
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("output_pack", [False, True])
def test_full_native_int4_attention_is_bit_exact_at_every_block(
    output_pack: bool,
):
    previous_pipeline = os.environ.get("BGEMM_QANN_W4A4_PIPELINE_PACK")
    previous_attention = os.environ.get(
        "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"
    )
    previous_output_pack = os.environ.get(
        "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"
    )
    try:
        os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"] = "0"
        reference = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(reference)
        os.environ["BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"] = "1"
        os.environ["BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"] = (
            "1" if output_pack else "0"
        )
        native_int4 = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(native_int4)
    finally:
        if previous_pipeline is None:
            os.environ.pop("BGEMM_QANN_W4A4_PIPELINE_PACK", None)
        else:
            os.environ[
                "BGEMM_QANN_W4A4_PIPELINE_PACK"
            ] = previous_pipeline
        if previous_attention is None:
            os.environ.pop("BGEMM_QANN_W4A4_NATIVE_INT4_ATTN", None)
        else:
            os.environ[
                "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"
            ] = previous_attention
        if previous_output_pack is None:
            os.environ.pop(
                "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK", None
            )
        else:
            os.environ[
                "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"
            ] = previous_output_pack

    reference_blocks = []
    native_int4_blocks = []
    handles = []
    for block in reference.blocks:
        handles.append(
            block.register_forward_hook(
                lambda _module, _inputs, output:
                reference_blocks.append(output.clone())
            )
        )
    for block in native_int4.blocks:
        handles.append(
            block.register_forward_hook(
                lambda _module, _inputs, output:
                native_int4_blocks.append(output.clone())
            )
        )
    images = torch.randn(
        (1, 3, 224, 224), generator=torch.Generator().manual_seed(8177)
    ).cuda().half()
    with torch.inference_mode():
        expected = reference(images).clone()
        actual = native_int4(images).clone()
    for handle in handles:
        handle.remove()

    assert len(reference_blocks) == len(native_int4_blocks) == 12
    for index, (expected_block, actual_block) in enumerate(
        zip(reference_blocks, native_int4_blocks)
    ):
        difference = (
            expected_block.float() - actual_block.float()
        ).abs()
        assert torch.equal(expected_block, actual_block), (
            index,
            int(torch.count_nonzero(difference).item()),
            float(difference.max().item()),
        )
    difference = (expected.float() - actual.float()).abs()
    assert torch.equal(expected, actual), (
        int(torch.count_nonzero(difference).item()),
        float(difference.max().item()),
    )


def test_full_p2_m32n64_is_bit_exact_at_every_block():
    names = (
        "BGEMM_QANN_W4A4_PIPELINE_PACK",
        "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN",
        "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK",
        "BGEMM_QANN_W4A4_P2_M32N64",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"] = "1"
        os.environ["BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_P2_M32N64"] = "0"
        model = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(model)

        reference_blocks = []
        p2_blocks = []
        handles = [
            block.register_forward_hook(
                lambda _module, _inputs, output:
                reference_blocks.append(output.clone())
            )
            for block in model.blocks
        ]
        images = torch.randn(
            (1, 3, 224, 224),
            generator=torch.Generator().manual_seed(9137),
        ).cuda().half()
        with torch.inference_mode():
            expected = model(images).clone()
        for handle in handles:
            handle.remove()

        os.environ["BGEMM_QANN_W4A4_P2_M32N64"] = "1"
        handles = [
            block.register_forward_hook(
                lambda _module, _inputs, output:
                p2_blocks.append(output.clone())
            )
            for block in model.blocks
        ]
        with torch.inference_mode():
            actual = model(images).clone()
        for handle in handles:
            handle.remove()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    assert len(reference_blocks) == len(p2_blocks) == 12
    for index, (expected_block, actual_block) in enumerate(
        zip(reference_blocks, p2_blocks)
    ):
        difference = (
            expected_block.float() - actual_block.float()
        ).abs()
        assert torch.equal(expected_block, actual_block), (
            index,
            int(torch.count_nonzero(difference).item()),
            float(difference.max().item()),
        )
    difference = (expected.float() - actual.float()).abs()
    assert torch.equal(expected, actual), (
        int(torch.count_nonzero(difference).item()),
        float(difference.max().item()),
    )


def test_full_p3_modes_are_bit_exact_to_p2_at_every_block():
    names = (
        "BGEMM_QANN_W4A4_PIPELINE_PACK",
        "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN",
        "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK",
        "BGEMM_QANN_W4A4_P2_M32N64",
        "BGEMM_QANN_W4A4_P3_MODE",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"] = "1"
        os.environ["BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_P2_M32N64"] = "1"
        os.environ["BGEMM_QANN_W4A4_P3_MODE"] = "0"
        model = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(model)
        images = torch.randn(
            (1, 3, 224, 224),
            generator=torch.Generator().manual_seed(10103),
        ).cuda().half()

        reference_blocks = []
        handles = [
            block.register_forward_hook(
                lambda _module, _inputs, output:
                reference_blocks.append(output.clone())
            )
            for block in model.blocks
        ]
        with torch.inference_mode():
            expected = model(images).clone()
        for handle in handles:
            handle.remove()

        for mode in (2, 3, 4, 5):
            os.environ["BGEMM_QANN_W4A4_P3_MODE"] = str(mode)
            candidate_blocks = []
            handles = [
                block.register_forward_hook(
                    lambda _module, _inputs, output:
                    candidate_blocks.append(output.clone())
                )
                for block in model.blocks
            ]
            with torch.inference_mode():
                actual = model(images).clone()
            for handle in handles:
                handle.remove()

            assert len(reference_blocks) == len(candidate_blocks) == 12
            for index, (expected_block, actual_block) in enumerate(
                zip(reference_blocks, candidate_blocks)
            ):
                difference = (
                    expected_block.float() - actual_block.float()
                ).abs()
                assert torch.equal(expected_block, actual_block), (
                    mode,
                    index,
                    int(torch.count_nonzero(difference).item()),
                    float(difference.max().item()),
                )
            difference = (expected.float() - actual.float()).abs()
            assert torch.equal(expected, actual), (
                mode,
                int(torch.count_nonzero(difference).item()),
                float(difference.max().item()),
            )
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_full_p5_orin_modes_are_bit_exact_to_p3_at_every_block():
    names = (
        "BGEMM_QANN_W4A4_PIPELINE_PACK",
        "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN",
        "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK",
        "BGEMM_QANN_W4A4_P2_M32N64",
        "BGEMM_QANN_W4A4_P3_MODE",
        "BGEMM_QANN_W4A4_P5_ORIN_M32N64",
        "BGEMM_QANN_W4A4_P5_PROJ_MODE",
        "BGEMM_QANN_W4A4_P5_FC2_MODE",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ["BGEMM_QANN_W4A4_PIPELINE_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_NATIVE_INT4_ATTN"] = "1"
        os.environ["BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK"] = "1"
        os.environ["BGEMM_QANN_W4A4_P2_M32N64"] = "1"
        os.environ["BGEMM_QANN_W4A4_P3_MODE"] = "5"
        os.environ["BGEMM_QANN_W4A4_P5_ORIN_M32N64"] = "0"
        model = (
            evaluation.load_quantized_checkpoint(CHECKPOINT)
            .eval()
            .cuda()
            .half()
        )
        convert_qann_to_w4a4_(model)
        images = torch.randn(
            (1, 3, 224, 224),
            generator=torch.Generator().manual_seed(12037),
        ).cuda().half()

        reference_blocks = []
        handles = [
            block.register_forward_hook(
                lambda _module, _inputs, output:
                reference_blocks.append(output.clone())
            )
            for block in model.blocks
        ]
        with torch.inference_mode():
            expected = model(images).clone()
        for handle in handles:
            handle.remove()

        os.environ["BGEMM_QANN_W4A4_P5_ORIN_M32N64"] = "1"
        for mode in (2, 3, 4, 5, 6, 7):
            os.environ["BGEMM_QANN_W4A4_P5_PROJ_MODE"] = str(mode)
            os.environ["BGEMM_QANN_W4A4_P5_FC2_MODE"] = str(min(mode, 5))
            candidate_blocks = []
            handles = [
                block.register_forward_hook(
                    lambda _module, _inputs, output:
                    candidate_blocks.append(output.clone())
                )
                for block in model.blocks
            ]
            with torch.inference_mode():
                actual = model(images).clone()
            for handle in handles:
                handle.remove()

            assert len(reference_blocks) == len(candidate_blocks) == 12
            for index, (expected_block, actual_block) in enumerate(
                zip(reference_blocks, candidate_blocks)
            ):
                difference = (
                    expected_block.float() - actual_block.float()
                ).abs()
                assert torch.equal(expected_block, actual_block), (
                    mode,
                    index,
                    int(torch.count_nonzero(difference).item()),
                    float(difference.max().item()),
                )
            difference = (expected.float() - actual.float()).abs()
            assert torch.equal(expected, actual), (
                mode,
                int(torch.count_nonzero(difference).item()),
                float(difference.max().item()),
            )
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
