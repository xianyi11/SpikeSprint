#!/usr/bin/env python3
"""Launch one production S7.5.3/S10 linear kernel for Nsight Compute.

The profiler markers contain exactly one target launch.  Stateful operations
force their init/steady selector before every invocation, so the warmup loop
cannot silently advance an init profile onto the steady-state specialization.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Callable

import torch

import benchmark_snn_s6_linears as bench
from torch_extension import (
    pack_a2,
    pack_w4,
    w4a2_linear_packed_endpoint_stbif,
)
from torch_extension.dyht_stbif_pack import DyHTEndpointSTBIFPackState
from torch_extension.native_qkv_stbif import (
    empty_qkv_stbif_state,
    make_qkv_stbif_config,
    w4a2_qkv_stbif_step_,
)
from torch_extension.stbif_pack import STBIFPackWorkspace


@dataclass(frozen=True)
class ProfileOperation:
    operation: Callable[[], object]
    keepalive: object
    expected_kernel: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=(
            "qkv_init",
            "qkv_steady",
            "projection_endpoint_init",
            "projection_endpoint_steady",
            "fc1_init",
            "fc1_steady",
            "fc2_endpoint_init",
            "fc2_endpoint_steady",
            "fc2_tail",
        ),
        required=True,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--variant",
        choices=("s753", "s10", "s101", "s106", "s107", "s11", "s111"),
        default="s753",
        help="select the production dispatch flags; shapes stay identical",
    )
    return parser.parse_args()


def configure_s753() -> None:
    os.environ.update(
        {
            # S7.5.3 is a logical graph variant built on the S7.5 kernel family.
            "BGEMM_SNN_OPT_VARIANT": "S7.5",
            "BGEMM_W4A2_M_TILE": "32",
            "BGEMM_W4A2_FC1_M_TILE": "32",
            "BGEMM_S6_FC2_M_TILE": "32",
            "BGEMM_S6_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FC1_DUAL_A2_ACCUM": "1",
            "BGEMM_S6_FIXED_K_TILES": "1",
            "BGEMM_S7_2_K256_PIPELINE": "1",
            "BGEMM_S6_FC1_STATE_PREFETCH": "0",
            "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
            "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
            "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
            "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
            "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
            "BGEMM_S7_5_FC2_A_REUSE": "1",
            "BGEMM_S7_5_FC1_A_REUSE": "1",
            "BGEMM_S7_5_FC1_STEADY_A_REUSE": "1",
            "BGEMM_S7_5_2_FUSED_QKV_STBIF": "1",
            "BGEMM_S7_5_3_FUSED_ENDPOINTS": "1",
            "BGEMM_S7_5_3_FUSE_PROJECTION": "1",
            "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1": "1",
        }
    )


def configure_variant(variant: str) -> None:
    configure_s753()
    if variant in {"s10", "s101", "s106", "s107", "s11", "s111"}:
        os.environ.update(
            {
                "BGEMM_S10_QKV_TAIL": "1",
                "BGEMM_S10_FUSED_STBIF_VEC4": "1",
                # These two measured-negative candidates are not production S10.
                "BGEMM_S10_FC1_VEC4": "0",
                "BGEMM_S10_ENDPOINT_VEC4": "0",
                "BGEMM_S10_1_INDEX_OPT": "1" if variant == "s101" else "0",
            }
        )
    else:
        os.environ.update(
            {
                "BGEMM_S10_QKV_TAIL": "0",
                "BGEMM_S10_FUSED_STBIF_VEC4": "0",
                "BGEMM_S10_FC1_VEC4": "0",
                "BGEMM_S10_ENDPOINT_VEC4": "0",
                "BGEMM_S10_1_INDEX_OPT": "0",
            }
        )
    if variant in {"s10", "s106", "s107", "s11", "s111"}:
        # S10.6 compares CHUNKED against the mature FULL-prefetch path; keep
        # the S10 reference on that same FC1 state-prefetch contract.
        os.environ["BGEMM_S6_FC1_STATE_PREFETCH"] = "1"
    if variant in {"s106", "s107", "s11", "s111"}:
        os.environ.update(
            {
                # End-to-end S10.6 inherits the S10.3/S10.4 AA path.  This
                # changes QKV state mode from 1/2 to 3/4 so the fused tail also
                # emits the Q/K/V INT4 consumer layouts.
                "BGEMM_S10_3_AA_INT4": "1",
                "BGEMM_S10_4_AA_COMPACT": "1",
                "BGEMM_S6_FC1_STATE_PREFETCH": "1",
                "BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1",
                "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "1",
                "BGEMM_S10_6_TRACE_STORE_SKIP": "1",
                "BGEMM_S10_6_FC1_PREFETCH": "CHUNKED",
                "BGEMM_S10_6_FC1_PAIR_BARRIER": "0",
                "BGEMM_S10_6_QKV_V_DIRECT_PACK": "0",
                "BGEMM_S10_6_FC1_INIT_STATE_ELIDE": "0",
                "BGEMM_S10_7_FIXED_SHAPE_BASES": (
                    "1" if variant in {"s107", "s11", "s111"} else "0"
                ),
                "BGEMM_S10_7_ENDPOINT_HALF4_IO": (
                    "0"
                ),
                "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH": (
                    "0"
                ),
                "BGEMM_S10_7_REGISTER_OWNER": (
                    "1" if variant in {"s107", "s11", "s111"} else "0"
                ),
                "BGEMM_S10_7_FC1_REGISTER_OWNER": (
                    "1" if variant in {"s107", "s11", "s111"} else "0"
                ),
                "BGEMM_S11_CUSTOM_OWNER": (
                    "1" if variant in {"s11", "s111"} else "0"
                ),
                "BGEMM_S11_FC1_INIT_OWNER": "0",
                "BGEMM_S11_PROJECTION_OWNER": (
                    "1" if variant in {"s11", "s111"} else "0"
                ),
                "BGEMM_S11_QKV_OWNER": "0",
                "BGEMM_S11_1_FC2_PLANE_SEED": (
                    "1" if variant == "s111" else "0"
                ),
                "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": (
                    "1" if variant == "s111" else "0"
                ),
                "BGEMM_S11_1_FC1_LATE_VOLTAGE": (
                    "1" if variant == "s111" else "0"
                ),
                "BGEMM_S11_1_QKV_WORD_SCRATCH": "0",
                "BGEMM_S11_1_ENDPOINT_HALF2": "0",
                "BGEMM_S11_1_ADDRESS32": "0",
            }
        )
    else:
        os.environ.update(
            {
                "BGEMM_S10_3_AA_INT4": "0",
                "BGEMM_S10_4_AA_COMPACT": "0",
                "BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "0",
                "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "0",
                "BGEMM_S10_6_TRACE_STORE_SKIP": "0",
                "BGEMM_S10_6_FC1_PREFETCH": "FULL",
                "BGEMM_S10_6_FC1_PAIR_BARRIER": "0",
                "BGEMM_S10_6_QKV_V_DIRECT_PACK": "0",
                "BGEMM_S10_6_FC1_INIT_STATE_ELIDE": "0",
                "BGEMM_S10_7_FIXED_SHAPE_BASES": "0",
                "BGEMM_S10_7_ENDPOINT_HALF4_IO": "0",
                "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH": "0",
                "BGEMM_S10_7_REGISTER_OWNER": "0",
                "BGEMM_S10_7_FC1_REGISTER_OWNER": "0",
                "BGEMM_S11_CUSTOM_OWNER": "0",
                "BGEMM_S11_FC1_INIT_OWNER": "0",
                "BGEMM_S11_PROJECTION_OWNER": "0",
                "BGEMM_S11_QKV_OWNER": "0",
                "BGEMM_S11_1_FC2_PLANE_SEED": "0",
                "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "0",
                "BGEMM_S11_1_FC1_LATE_VOLTAGE": "0",
                "BGEMM_S11_1_QKV_WORD_SCRATCH": "0",
                "BGEMM_S11_1_ENDPOINT_HALF2": "0",
                "BGEMM_S11_1_ADDRESS32": "0",
            }
        )


def make_qkv_case(device: torch.device, phase: str) -> ProfileOperation:
    generator = torch.Generator().manual_seed(75321)
    rows, in_features, out_features = 197, 768, 2304
    input_scale = 0.125
    input_codes = torch.randint(
        -1,
        2,
        (1, rows, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device=device, dtype=torch.float32)
    activation = pack_a2(
        input_codes * input_scale, input_scale, validate=False
    )
    weight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    packed_weight = pack_w4(weight, validate=False)
    weight_scale = torch.linspace(
        0.001953125,
        0.015625,
        out_features,
        device=device,
        dtype=torch.float16,
    ).contiguous()
    # T1 and T2 both use the allocated half-bias schedule.  Keeping it here
    # isolates the init/steady state difference instead of changing has_bias.
    bias = (
        torch.linspace(
            -0.0625,
            0.0625,
            out_features,
            device=device,
            dtype=torch.float16,
        )
        / 2
    ).contiguous()
    config = make_qkv_stbif_config(
        thresholds=(0.25, 0.25, 0.25),
        maxima=(2, 2, 2),
        minima=(-2, -2, -2),
    )
    state = empty_qkv_stbif_state(
        1, 12, rows, 64, config, device=device
    )
    state.cumulative_bundle.zero_()
    state.code_bundle.zero_()
    phase_step = 0 if phase == "init" else 1

    def operation() -> object:
        state.timestep = phase_step
        return w4a2_qkv_stbif_step_(
            activation,
            packed_weight,
            weight_scale,
            state,
            bias=bias,
            validate_packed=False,
            emit_aux=False,
        )

    keepalive = {
        "input_codes": input_codes,
        "activation": activation,
        "weight": weight,
        "packed_weight": packed_weight,
        "weight_scale": weight_scale,
        "bias": bias,
        "state": state,
    }
    return ProfileOperation(
        operation,
        keepalive,
        "wna2_fused_linear_kernel<FUSE_QKV_STBIF>",
    )


def make_endpoint_case(
    device: torch.device, phase: str, *, in_features: int
) -> ProfileOperation:
    generator = torch.Generator().manual_seed(75330 + in_features)
    rows, out_features = 197, 768
    input_scale = 0.125
    input_codes = torch.randint(
        -1,
        2,
        (1, rows, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device=device, dtype=torch.float32)
    activation = pack_a2(
        input_codes * input_scale, input_scale, validate=False
    )
    weight = torch.randint(
        -8,
        8,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    packed_weight = pack_w4(weight, validate=False)
    weight_scale = torch.linspace(
        0.001953125,
        0.015625,
        out_features,
        device=device,
        dtype=torch.float16,
    ).contiguous()
    bias = (
        torch.linspace(
            -0.0625,
            0.0625,
            out_features,
            device=device,
            dtype=torch.float16,
        )
        / 2
    ).contiguous()
    residual = (
        torch.randn(
            (1, rows, out_features),
            generator=generator,
            dtype=torch.float16,
        ).to(device)
        * 0.0625
    ).contiguous()
    endpoint_scale = torch.linspace(
        0.25,
        1.0,
        out_features,
        device=device,
        dtype=torch.float16,
    ).contiguous()
    endpoint_bias = (
        0.5
        + torch.randn(
            (2, out_features),
            generator=generator,
            dtype=torch.float16,
        ).to(device)
        * 0.015625
    ).contiguous()
    state = DyHTEndpointSTBIFPackState.create(residual)
    workspace = STBIFPackWorkspace.create(residual, output_layout="identity")
    state.cumulative_input.zero_()
    state.tracer.zero_()
    phase_step = 0 if phase == "init" else 1

    def operation() -> object:
        state.current_step = phase_step
        return w4a2_linear_packed_endpoint_stbif(
            activation,
            packed_weight,
            weight_scale,
            residual,
            workspace.spike,
            endpoint_scale,
            endpoint_bias,
            state,
            workspace,
            bias,
            threshold=0.25,
            qmin=-2,
            qmax=2,
            validate_packed=False,
        )

    keepalive = {
        "input_codes": input_codes,
        "activation": activation,
        "weight": weight,
        "packed_weight": packed_weight,
        "weight_scale": weight_scale,
        "bias": bias,
        "residual": residual,
        "endpoint_scale": endpoint_scale,
        "endpoint_bias": endpoint_bias,
        "state": state,
        "workspace": workspace,
    }
    fixed_k_tiles = 2 if in_features == 768 else 6
    return ProfileOperation(
        operation,
        keepalive,
        f"wna2_fused_linear_kernel<FUSE_DYHT_ENDPOINT_STBIF,K{fixed_k_tiles}>",
    )


def make_case(
    name: str, device: torch.device
) -> ProfileOperation:
    if name in {"qkv_init", "qkv_steady"}:
        return make_qkv_case(
            device, "init" if name.endswith("_init") else "steady"
        )
    if name in {"projection_endpoint_init", "projection_endpoint_steady"}:
        return make_endpoint_case(
            device,
            "init" if name.endswith("_init") else "steady",
            in_features=768,
        )
    if name in {"fc2_endpoint_init", "fc2_endpoint_steady"}:
        return make_endpoint_case(
            device,
            "init" if name.endswith("_init") else "steady",
            in_features=3072,
        )
    if name in {"fc1_init", "fc1_steady"}:
        tensors = bench.make_fc1_case(device)
        operation, state, workspace = bench.fc1_direct_operation(
            tensors, initialize_state=name == "fc1_init"
        )
        return ProfileOperation(
            operation,
            (tensors, state, workspace),
            "wna2_fused_linear_kernel<FUSE_STBIF>",
        )
    if name == "fc2_tail":
        operation, keepalive = bench.make_linear_case(
            "fc2", 3072, 768, device
        )
        return ProfileOperation(
            operation,
            keepalive,
            "wna2_fused_linear_kernel<ordinary-FC2>",
        )
    raise AssertionError(f"unhandled profile case {name!r}")


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.warmup < 1:
        raise ValueError("--warmup must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for S7.5.3 kernel profiling")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must select a CUDA device")

    configure_variant(args.variant)
    with torch.cuda.device(device):
        profile = make_case(args.case, device)
        for _ in range(args.warmup):
            profile.operation()
        torch.cuda.synchronize(device)

        torch.cuda.cudart().cudaProfilerStart()
        output = profile.operation()
        torch.cuda.cudart().cudaProfilerStop()
        torch.cuda.synchronize(device)

    print(
        f"case={args.case} variant={args.variant} "
        f"output={type(output).__name__} "
        f"expected_kernel={profile.expected_kernel} "
        f"keepalive={bool(profile.keepalive)}"
    )


if __name__ == "__main__":
    main()
