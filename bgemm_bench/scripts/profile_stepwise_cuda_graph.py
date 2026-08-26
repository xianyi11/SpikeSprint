#!/usr/bin/env python3
"""Profile kernels inside a fixed-horizon SNN CUDA Graph."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.profiler import ProfilerActivity, profile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import FixedHorizonCUDAGraph  # noqa: E402
from torch_extension.native_bgemm import load_native_extension  # noqa: E402


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def is_cuda_kernel_event(name: str) -> bool:
    """Exclude profiler annotations and CUDA API calls from kernel-time sums."""

    return not (
        name.startswith(("aten::", "cuda", "Torch-Compiled"))
        or name in {"CUDAGraph::execute"}
    )


def profile_s8_fc2_phases(
    runtime: object,
    model: torch.nn.Module,
    kernel_us: float,
) -> dict[str, object]:
    """Collect diagnostic-only warp-cycle phases on the current S8 T1 state."""

    s8_kernel = os.environ.get("BGEMM_S8_FC2_KERNEL", "s4").lower()
    if s8_kernel == "s4":
        phase_names = (
            "csr_row_metadata_and_entry_load",
            "dynamic_w4_uint4_gather",
            "activation_pn_to_s4_fragment",
            "weight_s4_fragment_build",
            "int4_tensor_core_mma_and_tile_sync",
            "fp16_scale_bias_store",
        )
        tile_size = 64
    else:
        phase_names = (
            "segment_prefix_scan",
            "slot_compaction_and_sync",
            "activation_pn_pack",
            "weight_gather_transpose",
            "bmma_pn_accumulate_and_sync",
            "fp16_epilogue_store",
        )
        tile_size = 256
    extension = load_native_extension()
    modules = dict(model.named_modules())
    layers = []
    aggregate_mean_cycles = [0.0] * len(phase_names)
    metadata = runtime.metadata["native_w4_fc1_stbif_layers"]
    for producer, producer_metadata in sorted(metadata.items()):
        consumer = producer_metadata["consumer"]
        consumer_suffix = (
            "blocks." + consumer.split(".blocks.", 1)[1]
            if ".blocks." in consumer
            else consumer
        )
        module_suffix = consumer_suffix.removesuffix(".fc2.0") + ".fc2.linear"
        matching_modules = [
            (module_name, module)
            for module_name, module in modules.items()
            if module_name
            and (
                consumer.endswith(module_name)
                or module_name.endswith(module_suffix)
            )
            and isinstance(module, torch.nn.Linear)
        ]
        if not matching_modules:
            raise RuntimeError(f"cannot resolve S8 FC2 module for {consumer!r}")
        longest = max(len(name) for name, _module in matching_modules)
        matching_modules = [
            item for item in matching_modules if len(item[0]) == longest
        ]
        if len(matching_modules) != 1:
            raise RuntimeError(f"ambiguous S8 FC2 module for {consumer!r}")
        module_name, module = matching_modules[0]

        workspace = runtime._native_stbif_slots[producer]["workspace"]
        segment_counts = workspace.s8_segment_counts
        segment_entries = workspace.s8_segment_entries
        row_headers = workspace.s8_row_headers
        row_entries = workspace.s8_row_entries
        uses_rowslab = row_headers is not None and row_entries is not None
        if uses_rowslab and s8_kernel != "s4":
            raise RuntimeError("S8 row-slab supports only the INT4 MMA consumer")
        if not uses_rowslab and (
            segment_counts is None or segment_entries is None
        ):
            raise RuntimeError(
                f"S8 producer {producer!r} lacks sparse activation storage"
            )

        packed_cache = runtime._native_weight_cache.get(module)
        if (
            packed_cache is None
            or packed_cache[1].s8_data is None
            or packed_cache[1].s8_int4_data is None
        ):
            raise RuntimeError(f"S8 packed weight is missing for {consumer!r}")
        packed_weight = packed_cache[1]
        parameter_slots = [
            cached
            for (cached_module, _bias_key), cached
            in runtime._native_s4_linear_parameter_cache.items()
            if cached_module is module
        ]
        if len(parameter_slots) != 1:
            raise RuntimeError(
                f"expected one cached FP16 scale/bias row for {consumer!r}, "
                f"found {len(parameter_slots)}"
            )
        weight_scale, bias = parameter_slots[0][1], parameter_slots[0][2]
        reference = runtime._native_s8_fc2_slots[consumer]["output"]
        output = torch.empty_like(reference)
        rows = reference.numel() // module.out_features
        if s8_kernel == "s4":
            if uses_rowslab:
                # Production leaves the consumed row count in the high half
                # while keeping the low half zero for the next producer. The
                # diagnostic kernel expects a live count in the low half.
                profile_row_headers = (
                    (row_headers.to(torch.int64) >> 16) & 0xFFFF
                ).to(torch.int32)
                cycles = extension.profile_w4a2_linear_packed_s8_rowslab_out(
                    profile_row_headers,
                    row_entries,
                    packed_weight.s8_int4_data,
                    weight_scale,
                    bias,
                    float(module._deploy_input_scale_value),
                    rows,
                    module.in_features,
                    module.out_features,
                    output,
                )
            else:
                csr_row_ptr = workspace.s8_counts
                csr_entries = workspace.s8_entries
                if csr_row_ptr is None or csr_entries is None:
                    raise RuntimeError(
                        f"S8 producer {producer!r} lacks CSR storage"
                    )
                cycles = extension.profile_w4a2_linear_packed_s8_csr_s4_out(
                    csr_row_ptr,
                    csr_entries,
                    packed_weight.s8_int4_data,
                    weight_scale,
                    bias,
                    float(module._deploy_input_scale_value),
                    rows,
                    module.in_features,
                    module.out_features,
                    output,
                )
        else:
            cycles = extension.profile_w4a2_linear_packed_s8_segments_out(
                segment_counts,
                segment_entries,
                packed_weight.s8_data,
                weight_scale,
                bias,
                float(module._deploy_input_scale_value),
                rows,
                module.in_features,
                module.out_features,
                output,
            )
        torch.cuda.synchronize(output.device)
        if not torch.equal(output, reference):
            mismatch = int(torch.count_nonzero(output != reference).item())
            raise RuntimeError(
                f"instrumented S8 FC2 differs at {mismatch} values for "
                f"{consumer!r}"
            )
        mean_cycles = (
            cycles.to(dtype=torch.float64).mean(dim=(0, 1, 2)).cpu().tolist()
        )
        for index, value in enumerate(mean_cycles):
            aggregate_mean_cycles[index] += float(value)
        if s8_kernel == "s4":
            if uses_rowslab:
                group_counts = (
                    (row_headers.detach().cpu().to(torch.int64) >> 16)
                    & 0xFFFF
                )
            else:
                row_ptr_host = csr_row_ptr.detach().cpu()
                group_counts = row_ptr_host[1:] - row_ptr_host[:-1]
        else:
            counts_host = segment_counts.detach().cpu()
            group_counts = counts_host.sum(dim=1)
        active_slots = int(group_counts.sum().item())
        padded_slots = int(
            (((group_counts + tile_size - 1) // tile_size) * tile_size)
            .sum()
            .item()
        )
        layer_total = sum(float(value) for value in mean_cycles)
        layers.append(
            {
                "producer": producer,
                "consumer": consumer,
                "module": module_name,
                "active_slots": active_slots,
                "active_slot_fraction": active_slots
                / (int(group_counts.numel()) * module.in_features),
                "consumer_tile_size": tile_size,
                "consumer_tiles": padded_slots // tile_size,
                "mean_warp_cycles": dict(zip(phase_names, mean_cycles)),
                "phase_percent": {
                    name: float(value) * 100.0 / layer_total
                    for name, value in zip(phase_names, mean_cycles)
                },
                "bit_exact": True,
            }
        )

    aggregate_total = sum(aggregate_mean_cycles)
    return {
        "method": (
            "diagnostic template records clock64 warp cycles for the selected "
            "consumer; production S8 kernel remains uninstrumented"
        ),
        "interpretation": (
            "wall_equivalent_us apportions the exact uninstrumented aggregate "
            "consumer time by diagnostic mean-warp-cycle share"
        ),
        "phase_order": list(phase_names),
        "consumer": (
            (
                "native_s4_mma_direct_rowslab"
                if os.environ.get("BGEMM_S8_FORMAT", "rowslab").lower()
                == "rowslab"
                else "native_s4_mma_direct_csr"
            )
            if s8_kernel == "s4"
            else "bitplane_bmma"
        ),
        "gather_mode": (
            os.environ.get("BGEMM_S8_GATHER_MODE", "cta_async_swizzle")
            if s8_kernel == "s4"
            else None
        ),
        "consumer_kernel_us_per_replay": kernel_us,
        "aggregate_mean_warp_cycles": dict(
            zip(phase_names, aggregate_mean_cycles)
        ),
        "aggregate_phase_percent": {
            name: value * 100.0 / aggregate_total
            for name, value in zip(phase_names, aggregate_mean_cycles)
        },
        "wall_equivalent_us": {
            name: kernel_us * value / aggregate_total
            for name, value in zip(phase_names, aggregate_mean_cycles)
        },
        "layers": layers,
    }


def profile_s83_fc2_phases(
    runtime: object,
    model: torch.nn.Module,
    kernel_us: float,
) -> dict[str, object]:
    """Collect diagnostic warp-cycle phases for the production S8.3 FC2."""

    phase_names = (
        "union_metadata_load",
        "shared_w4_uint4_gather",
        "four_m8_activation_fragments",
        "shared_w4_fragment_build",
        "int4_tensor_core_mma_and_sync",
        "fp16_scale_bias_store",
    )
    extension = load_native_extension()
    modules = dict(model.named_modules())
    layers = []
    aggregate_mean_cycles = [0.0] * len(phase_names)
    metadata = runtime.metadata["native_w4_fc1_stbif_layers"]
    for producer, producer_metadata in sorted(metadata.items()):
        consumer = producer_metadata["consumer"]
        consumer_suffix = (
            "blocks." + consumer.split(".blocks.", 1)[1]
            if ".blocks." in consumer
            else consumer
        )
        module_suffix = consumer_suffix.removesuffix(".fc2.0") + ".fc2.linear"
        matching_modules = [
            (module_name, module)
            for module_name, module in modules.items()
            if module_name
            and (
                consumer.endswith(module_name)
                or module_name.endswith(module_suffix)
            )
            and isinstance(module, torch.nn.Linear)
        ]
        if not matching_modules:
            raise RuntimeError(f"cannot resolve S8.3 FC2 module for {consumer!r}")
        longest = max(len(name) for name, _module in matching_modules)
        matching_modules = [
            item for item in matching_modules if len(item[0]) == longest
        ]
        if len(matching_modules) != 1:
            raise RuntimeError(f"ambiguous S8.3 FC2 module for {consumer!r}")
        module_name, module = matching_modules[0]

        workspace = runtime._native_stbif_slots[producer]["workspace"]
        row_headers = workspace.s83_row_headers
        row_k_indices = workspace.s83_row_k_indices
        row_masks = workspace.s83_row_masks
        if any(
            value is None for value in (row_headers, row_k_indices, row_masks)
        ):
            raise RuntimeError(
                f"S8.3 producer {producer!r} lacks M32-union storage"
            )

        packed_cache = runtime._native_weight_cache.get(module)
        if packed_cache is None or packed_cache[1].s8_int4_data is None:
            raise RuntimeError(f"S8.3 packed weight is missing for {consumer!r}")
        packed_weight = packed_cache[1]
        parameter_slots = [
            cached
            for (cached_module, _bias_key), cached
            in runtime._native_s4_linear_parameter_cache.items()
            if cached_module is module
        ]
        if len(parameter_slots) != 1:
            raise RuntimeError(
                "expected one cached FP16 scale/bias row for "
                f"{consumer!r}, found {len(parameter_slots)}"
            )
        weight_scale, bias = parameter_slots[0][1], parameter_slots[0][2]
        reference = runtime._native_s8_fc2_slots[consumer]["output"]
        output = torch.empty_like(reference)
        rows = reference.numel() // module.out_features
        group_counts = (
            (row_headers.to(torch.int64) >> 16) & 0xFFFF
        ).to(torch.int32)
        profile_headers = group_counts.clone()
        cycles = extension.profile_w4a2_linear_packed_s83_rowslab_out(
            profile_headers,
            row_k_indices,
            row_masks,
            packed_weight.s8_int4_data,
            weight_scale,
            bias,
            float(module._deploy_input_scale_value),
            rows,
            module.in_features,
            module.out_features,
            output,
        )
        torch.cuda.synchronize(output.device)
        if not torch.equal(output, reference):
            mismatch = int(torch.count_nonzero(output != reference).item())
            raise RuntimeError(
                f"instrumented S8.3 FC2 differs at {mismatch} values for "
                f"{consumer!r}"
            )
        mean_cycles = (
            cycles.to(dtype=torch.float64).mean(dim=(0, 1, 2)).cpu().tolist()
        )
        for index, value in enumerate(mean_cycles):
            aggregate_mean_cycles[index] += float(value)
        counts_host = group_counts.cpu()
        active_slots = int(counts_host.sum().item())
        padded_slots = int(
            (((counts_host + 255) // 256) * 256).sum().item()
        )
        layer_total = sum(float(value) for value in mean_cycles)
        layers.append(
            {
                "producer": producer,
                "consumer": consumer,
                "module": module_name,
                "active_union_slots": active_slots,
                "active_slot_fraction": active_slots
                / (int(counts_host.numel()) * module.in_features),
                "consumer_k_tile": 256,
                "consumer_k256_batches": padded_slots // 256,
                "mean_warp_cycles": dict(zip(phase_names, mean_cycles)),
                "phase_percent": {
                    name: float(value) * 100.0 / layer_total
                    for name, value in zip(phase_names, mean_cycles)
                },
                "bit_exact": True,
            }
        )

    aggregate_total = sum(aggregate_mean_cycles)
    return {
        "method": (
            "diagnostic template records clock64 warp cycles for the S8.3 "
            "consumer; the production kernel remains uninstrumented"
        ),
        "interpretation": (
            "wall_equivalent_us apportions exact uninstrumented aggregate "
            "consumer time by diagnostic mean-warp-cycle share"
        ),
        "phase_order": list(phase_names),
        "consumer": "M32xN64_four_M8_union_direct_INT4_MMA",
        "consumer_kernel_us_per_replay": kernel_us,
        "aggregate_mean_warp_cycles": dict(
            zip(phase_names, aggregate_mean_cycles)
        ),
        "aggregate_phase_percent": {
            name: value * 100.0 / aggregate_total
            for name, value in zip(phase_names, aggregate_mean_cycles)
        },
        "wall_equivalent_us": {
            name: kernel_us * value / aggregate_total
            for name, value in zip(phase_names, aggregate_mean_cycles)
        },
        "layers": layers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--snn-checkpoint",
        type=Path,
        help="Optional AsyncT SNN checkpoint supplying audited bias allocation.",
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--backend",
        choices=graph_benchmark.BACKENDS,
        default="snn_sparse_bitpack",
    )
    parser.add_argument("--bitpack-backend", default="native_w4a2")
    parser.add_argument(
        "--snn-state-variant",
        choices=("S0", "S1"),
        default="S1",
        help="S0 uses the frozen flat QKV state kernel; S1 uses vectorized state IO.",
    )
    parser.add_argument(
        "--snn-opt-variant",
        choices=(
            "S1", "S2", "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1",
            "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3",
        ),
        default="S1",
        help=(
            "S2 enables lossless small-kernel/state optimizations; S3 uses "
            "the FP16 shared-transpose FC1 epilogue; S4 extends FP16 through "
            "ordinary W4A2 outputs and transformer state; S4.3 removes the "
            "remaining FP32 model tensors; S6 accelerates W4A2 P/N "
            "accumulation and specializes the production ViT-B shapes."
        ),
    )
    parser.add_argument(
        "--fused-w4-qkv-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the experimental fused W4A2 QKV/ST-BIF producer.",
    )
    parser.add_argument(
        "--s9-enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable S9-Aggressive block scheduling on an S7.2 runtime.",
    )
    parser.add_argument(
        "--s9-version",
        choices=("S9", "S9.2"),
        default="S9",
        help="Select strict rollback S9 or gated retained-update S9.2.",
    )
    parser.add_argument(
        "--s9-commit-mode",
        choices=("immediate", "lazy"),
        default="immediate",
        help="For S9.2, commit gated spikes now or at the next FC1.",
    )
    parser.add_argument(
        "--s9-fc2-blocks",
        default="0",
        help="Comma-separated zero-based FC2 block indices; final S9 uses block 0.",
    )
    parser.add_argument(
        "--s9-timesteps",
        default="*",
        help="'*' schedules every timestep; otherwise use zero-based CSV indices.",
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--model-timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument(
        "--native-dyht-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-aa-output-pack",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-w4-fc1-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-w4-proj-residual-dyht-stbif",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--native-fc2-exact-sparse-t4",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timing-rounds", type=int, default=100)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/profiles/stepwise-t4-kernels.json",
    )
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.snn_checkpoint is not None and not args.snn_checkpoint.is_file():
        raise FileNotFoundError(args.snn_checkpoint)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    if args.horizon <= 0 or args.horizon > args.model_timesteps:
        raise ValueError("horizon must be in [1, model-timesteps]")
    if args.warmup <= 0 or args.timing_rounds <= 0 or args.replays <= 0:
        raise ValueError("warmup, timing-rounds, and replays must be positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA profiling requires a CUDA device")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["BGEMM_SNN_STATE_VARIANT"] = args.snn_state_variant
    os.environ["BGEMM_SNN_OPT_VARIANT"] = args.snn_opt_variant
    if args.s9_enable and args.snn_opt_variant != "S7.2":
        raise ValueError("S9 profiling requires --snn-opt-variant S7.2")
    os.environ["BGEMM_S9_ENABLE"] = "1" if args.s9_enable else "0"
    os.environ["BGEMM_S9_VERSION"] = args.s9_version
    os.environ["BGEMM_S9_LOCAL_CONSUMER"] = "0"
    os.environ["BGEMM_S9_PROFILE"] = "aggressive"
    os.environ["BGEMM_S9_FC2_BLOCKS"] = args.s9_fc2_blocks
    os.environ["BGEMM_S9_TIMESTEPS"] = args.s9_timesteps
    s9_no_rollback = args.s9_enable and args.s9_version == "S9.2"
    os.environ["BGEMM_S9_DEFER_STATE_COMMIT"] = (
        "1" if s9_no_rollback else "0"
    )
    os.environ["BGEMM_S9_LAZY_RETAINED_COMMIT"] = (
        "1" if s9_no_rollback and args.s9_commit_mode == "lazy" else "0"
    )
    os.environ["BGEMM_S9_BATCHED_RETAINED_COMMIT"] = "0"
    os.environ["BGEMM_S9_FC1_GATED_COMMIT"] = (
        "1"
        if s9_no_rollback and args.s9_commit_mode == "immediate"
        else "0"
    )
    os.environ["BGEMM_SNN_FUSED_W4_QKV_STBIF"] = (
        "1" if args.fused_w4_qkv_stbif else "0"
    )

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    runtime_args = SimpleNamespace(
        bitpack_backend=args.bitpack_backend,
        model_timesteps=args.model_timesteps,
        realization_steps=args.realization_steps,
        native_dyht_stbif=args.native_dyht_stbif,
        native_aa_output_pack=args.native_aa_output_pack,
        native_w4_fc1_stbif=args.native_w4_fc1_stbif,
        native_w4_proj_residual_dyht_stbif=(
            args.native_w4_proj_residual_dyht_stbif
        ),
    )
    _runtime, snn = graph_benchmark.make_snn(
        qann,
        args.backend,
        runtime_args,
        device,
        role=f"profile_t{args.horizon}",
    )
    bias_allocation_contract = None
    if args.snn_checkpoint is not None:
        bias_allocation_contract = evaluation.load_asynct_bias_allocation_(
            snn, args.snn_checkpoint
        )
    samples, source_indices = graph_benchmark.load_samples(
        args.data, 1, args.seed, device
    )
    images = samples[0]["images"]
    if args.snn_opt_variant in {
        "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1",
        "S8.3",
    }:
        images = images.to(dtype=torch.float16)
    runner = FixedHorizonCUDAGraph.capture(
        snn, images, args.horizon, warmup_requests=args.warmup
    )
    for _ in range(args.warmup):
        runner.replay(horizon=args.horizon)
    torch.cuda.synchronize(device)

    timing_values = []
    for _ in range(args.timing_rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        runner.replay(horizon=args.horizon)
        end.record()
        end.synchronize()
        timing_values.append(float(start.elapsed_time(end)))

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.replays):
            runner.replay(horizon=args.horizon)
        torch.cuda.synchronize(device)

    rows = []
    for event in prof.key_averages():
        device_us = float(
            getattr(
                event,
                "self_device_time_total",
                getattr(event, "self_cuda_time_total", 0.0),
            )
        )
        if device_us <= 0.0:
            continue
        rows.append(
            {
                "kernel": event.key,
                "calls": int(event.count),
                "self_device_total_us": device_us,
                "self_device_us_per_replay": device_us / args.replays,
            }
        )
    rows.sort(key=lambda row: row["self_device_total_us"], reverse=True)
    s8_fc2_phase_breakdown = None
    s83_fc2_phase_breakdown = None
    if args.snn_opt_variant == "S8":
        s8_kernel = os.environ.get("BGEMM_S8_FC2_KERNEL", "s4").lower()
        consumer_symbol = (
            "w4a2_sparse_fc2_s4_kernel"
            if s8_kernel == "s4"
            else "w4a2_sparse_fc2_kernel"
        )
        sparse_fc2_us = sum(
            row["self_device_us_per_replay"]
            for row in rows
            if consumer_symbol in row["kernel"]
        )
        if sparse_fc2_us <= 0.0:
            raise RuntimeError("S8 profiler did not observe the sparse FC2 kernel")
        csr_builder_us = sum(
            row["self_device_us_per_replay"]
            for row in rows
            if "s8_segments_to_csr_kernel" in row["kernel"]
        )
        s8_fc2_phase_breakdown = profile_s8_fc2_phases(
            _runtime, snn, sparse_fc2_us
        )
        total_sparse_us = csr_builder_us + sparse_fc2_us
        s8_fc2_phase_breakdown["csr_builder_us_per_replay"] = csr_builder_us
        s8_fc2_phase_breakdown["combined_us_per_replay"] = total_sparse_us
        s8_fc2_phase_breakdown["csr_builder_fraction"] = (
            csr_builder_us / total_sparse_us
            if total_sparse_us > 0.0
            else 0.0
        )
        full_breakdown = {
            "csr_builder": csr_builder_us,
            **s8_fc2_phase_breakdown["wall_equivalent_us"],
        }
        s8_fc2_phase_breakdown["full_fc2_wall_equivalent_us"] = (
            full_breakdown
        )
        s8_fc2_phase_breakdown["full_fc2_percent"] = {
            name: value * 100.0 / total_sparse_us
            for name, value in full_breakdown.items()
        }
        if s8_kernel == "s4":
            s8_fc2_phase_breakdown["consumer_instruction"] = (
                "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32"
            )
    elif args.snn_opt_variant == "S8.3":
        sparse_fc2_us = sum(
            row["self_device_us_per_replay"]
            for row in rows
            if "w4a2_sparse_fc2_s83_kernel" in row["kernel"]
        )
        if sparse_fc2_us <= 0.0:
            raise RuntimeError("S8.3 profiler did not observe its FC2 kernel")
        s83_fc2_phase_breakdown = profile_s83_fc2_phases(
            _runtime, snn, sparse_fc2_us
        )
        s83_fc2_phase_breakdown["consumer_instruction"] = (
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32"
        )
    artifact = {
        "schema_version": 1,
        "experiment": "fixed_horizon_snn_cuda_graph_kernel_profile",
        "backend": args.backend,
        "snn_state_variant": args.snn_state_variant,
        "snn_opt_variant": args.snn_opt_variant,
        "s9_enabled": args.s9_enable,
        "s9_version": args.s9_version if args.s9_enable else None,
        "s9_fc2_blocks": args.s9_fc2_blocks,
        "s9_timesteps_zero_based": args.s9_timesteps,
        "s9_deferred_state_commit": s9_no_rollback,
        "s9_lazy_retained_commit": (
            s9_no_rollback and args.s9_commit_mode == "lazy"
        ),
        "fused_w4_qkv_stbif": args.fused_w4_qkv_stbif,
        "snn_checkpoint": (
            str(args.snn_checkpoint.resolve())
            if args.snn_checkpoint is not None
            else None
        ),
        "bias_allocation_contract": bias_allocation_contract,
        "horizon": args.horizon,
        "replays": args.replays,
        "sample_source_index": source_indices[0],
        "timing": {
            "rounds": len(timing_values),
            "median_ms": statistics.median(timing_values),
            "mean_ms": statistics.mean(timing_values),
            "minimum_ms": min(timing_values),
            "maximum_ms": max(timing_values),
            "stdev_ms": statistics.pstdev(timing_values),
        },
        "profile_device_time_sum_us_per_replay": sum(
            row["self_device_us_per_replay"] for row in rows
        ),
        "profile_cuda_kernel_time_sum_us_per_replay": sum(
            row["self_device_us_per_replay"]
            for row in rows
            if is_cuda_kernel_event(row["kernel"])
        ),
        "cuda_graph_contract": runner.contract.to_dict(),
        "kernels": rows,
        "s8_fc2_phase_breakdown": s8_fc2_phase_breakdown,
        "s83_fc2_phase_breakdown": s83_fc2_phase_breakdown,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"WROTE {args.output}")
    print(
        f"T{args.horizon} median={artifact['timing']['median_ms']:.6f} ms "
        "profile_device_sum="
        f"{artifact['profile_device_time_sum_us_per_replay']:.3f} us"
    )
    for row in rows[:20]:
        print(
            f"{row['self_device_us_per_replay']:9.3f} us/replay "
            f"{row['calls']:5d} calls {row['kernel']}"
        )


if __name__ == "__main__":
    main()
