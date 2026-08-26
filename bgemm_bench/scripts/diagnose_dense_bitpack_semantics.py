#!/usr/bin/env python3
"""Factorial dense-vs-native semantic audit for the WnA2 SNN path.

This is a correctness diagnostic, not a latency benchmark.  It separates four
questions that an end-to-end accuracy comparison otherwise conflates:

* dense transport bit-pack preserves A2 values exactly;
* native direct-pack and fused ST-BIF producer paths agree with each other;
* the native bit-plane dot product agrees with an exact integer oracle; and
* FP32 dequantized-weight GEMM follows the same threshold trajectory as the
  integer-dot/late-scale deploy contract.

No epsilon is applied to ST-BIF decisions.  Boundary flips are reported with
the strict ``h >= 1`` / ``h < 0`` values that caused them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_snn_timesteps as evaluation  # noqa: E402
from deploy_runtime import (  # noqa: E402
    DeployRuntime,
    native_stbif_consumer,
)
from torch_extension.stbif_pack import (  # noqa: E402
    STBIFPackWorkspace,
    STBIFState,
    stbif_pack_step,
)


DEFAULT_CHECKPOINT = REPO_DIR / (
    "results/snn_eval/w5-block-pc-quantized-checkpoint/"
    "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantized-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset-limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument(
        "--bitpack-backend",
        choices=("native_w4a2", "native_w5a2"),
        default="native_w5a2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "results/dense_bitpack_semantic_audit",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _required_linear_metadata(linear: nn.Linear) -> bool:
    return all(
        hasattr(linear, field)
        for field in (
            "_deploy_qweight",
            "_deploy_weight_scale",
            "_deploy_input_scale_value",
        )
    )


def integer_epilogue_linear(
    linear: nn.Linear,
    x_delta: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """PyTorch oracle for exact A2 x integer-weight dot then late FP32 scale."""

    if not _required_linear_metadata(linear):
        return F.linear(x_delta, linear.weight, bias)
    activation_scale = float(linear._deploy_input_scale_value)
    codes = torch.round(x_delta / activation_scale)
    reconstructed = codes * activation_scale
    if not torch.equal(reconstructed, x_delta):
        residual = float((reconstructed - x_delta).abs().max().item())
        raise ValueError(
            "integer epilogue oracle requires exact A2 input; "
            f"maximum reconstruction residual is {residual}"
        )
    if bool(((codes < -1) | (codes > 1)).any().item()):
        raise ValueError("integer epilogue oracle received a code outside {-1,0,+1}")
    integer_output = F.linear(codes, linear._deploy_qweight.float(), None)
    output = integer_output * (activation_scale * linear._deploy_weight_scale)
    return output if bias is None else output + bias


class IntegerEpilogueRuntime(DeployRuntime):
    """Unpacked oracle with the native integer-dot/late-scale arithmetic order."""

    def __init__(self) -> None:
        super().__init__("snn_dense")

    def linear(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        del timestep
        self._count("linear_calls", name)
        return integer_epilogue_linear(linear, x_delta, bias)


class NativeIntegerAuditRuntime(DeployRuntime):
    """Native direct-pack runtime that checks every real AW call against oracles."""

    def __init__(self, bitpack_backend: str) -> None:
        super().__init__("snn_bitpack", bitpack_backend=bitpack_backend)
        self.audit_rows: List[dict] = []

    def _native_linear(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        timestep: Optional[int],
    ) -> torch.Tensor:
        output = super()._native_linear(name, linear, x_delta, bias, timestep)
        if not _required_linear_metadata(linear):
            return output

        activation_scale = float(linear._deploy_input_scale_value)
        codes = torch.round(x_delta / activation_scale)
        reconstruction = codes * activation_scale
        reconstruction_diff = reconstruction - x_delta
        integer_oracle = F.linear(codes, linear._deploy_qweight.float(), None)

        api = self._ensure_native_api()
        packed_weight = self._native_weight_cache[linear][1]
        native_integer = api["linear"](
            codes,
            packed_weight,
            torch.ones_like(linear._deploy_weight_scale),
            None,
            activation_scale=1.0,
            validate_input=False,
        )
        integer_diff = native_integer - integer_oracle
        scaled_oracle = integer_oracle * (
            activation_scale * linear._deploy_weight_scale
        )
        if bias is not None:
            scaled_oracle = scaled_oracle + bias
        epilogue_diff = output - scaled_oracle
        self.audit_rows.append(
            {
                "name": name,
                "timestep": timestep,
                "elements": output.numel(),
                "positive_codes": int((codes > 0).sum().item()),
                "negative_codes": int((codes < 0).sum().item()),
                "input_reconstruction_max_abs": float(
                    reconstruction_diff.abs().max().item()
                ),
                "integer_max_abs_diff": float(integer_diff.abs().max().item()),
                "integer_mismatch_elements": int(torch.count_nonzero(integer_diff)),
                "scaled_epilogue_max_abs_diff": float(
                    epilogue_diff.abs().max().item()
                ),
                "scaled_epilogue_mean_abs_diff": float(
                    epilogue_diff.abs().mean().item()
                ),
            }
        )
        return output


def make_snn(
    qann: nn.Module,
    runtime: DeployRuntime,
    name: str,
    args: argparse.Namespace,
) -> nn.Module:
    return evaluation.SNNQViT(
        qann=qann,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding="analog",
        runtime=runtime,
        name=name,
    ).to(args.device).eval()


@torch.inference_mode()
def run_curve(
    qann: nn.Module,
    runtime: DeployRuntime,
    name: str,
    images: torch.Tensor,
    zero_images: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    model = make_snn(qann, runtime, name, args)
    model.reset()
    cumulative = torch.zeros(
        (images.shape[0], 1000), device=images.device, dtype=images.dtype
    )
    curve = []
    for timestep in range(args.timesteps):
        cumulative = cumulative + model.forward_step(images, zero_images, timestep)
        curve.append(cumulative.detach().cpu())
    if images.device.type == "cuda":
        torch.cuda.synchronize(images.device)
    model.reset()
    del model
    return torch.stack(curve)


def compare_curves(actual: torch.Tensor, expected: torch.Tensor) -> List[dict]:
    if actual.shape != expected.shape:
        raise ValueError("curve shapes differ")
    rows = []
    for timestep, (actual_step, expected_step) in enumerate(
        zip(actual, expected), start=1
    ):
        difference = actual_step - expected_step
        predictions = actual_step.argmax(dim=1)
        expected_predictions = expected_step.argmax(dim=1)
        rows.append(
            {
                "timestep": timestep,
                "elements": difference.numel(),
                "bit_exact": bool(torch.equal(actual_step, expected_step)),
                "mismatch_elements": int(torch.count_nonzero(difference)),
                "max_abs_logit_diff": float(difference.abs().max().item()),
                "mean_abs_logit_diff": float(difference.abs().mean().item()),
                "prediction_agreement": float(
                    predictions.eq(expected_predictions).float().mean().mul(100).item()
                ),
                "actual_predictions": predictions.tolist(),
                "expected_predictions": expected_predictions.tolist(),
            }
        )
    return rows


def summarize_native_integer_audit(rows: Sequence[Mapping[str, Any]]) -> dict:
    if not rows:
        raise ValueError("native integer audit produced no AW rows")
    return {
        "calls": len(rows),
        "all_inputs_exact_a2": all(
            row["input_reconstruction_max_abs"] == 0.0 for row in rows
        ),
        "positive_codes": sum(int(row["positive_codes"]) for row in rows),
        "negative_codes": sum(int(row["negative_codes"]) for row in rows),
        "integer_mismatch_calls": sum(
            int(row["integer_mismatch_elements"] != 0) for row in rows
        ),
        "integer_mismatch_elements": sum(
            int(row["integer_mismatch_elements"]) for row in rows
        ),
        "integer_max_abs_diff": max(
            float(row["integer_max_abs_diff"]) for row in rows
        ),
        "scaled_epilogue_max_abs_diff": max(
            float(row["scaled_epilogue_max_abs_diff"]) for row in rows
        ),
        "scaled_epilogue_mean_abs_diff_max": max(
            float(row["scaled_epilogue_mean_abs_diff"]) for row in rows
        ),
    }


def _semantic_suffix(name: str) -> str:
    return name.split(".", 1)[1] if "." in name else name


@torch.inference_mode()
def find_t1_aw_state_divergence(
    qann: nn.Module,
    images: torch.Tensor,
    zero_images: torch.Tensor,
    args: argparse.Namespace,
) -> Tuple[Optional[dict], dict]:
    dense_runtime = DeployRuntime(
        "snn_dense", native_aa_mode="imma", native_qkv_stbif=True
    )
    native_runtime = DeployRuntime(
        "snn_bitpack",
        bitpack_backend=args.bitpack_backend,
        native_stbif_pack=True,
        native_aa_mode="imma",
        native_qkv_stbif=True,
    )
    dense = make_snn(qann, dense_runtime, "dense", args)
    native = make_snn(qann, native_runtime, "native", args)
    dense.reset()
    native.reset()
    dense_logits = dense.forward_step(images, zero_images, 0)
    native_logits = native.forward_step(images, zero_images, 0)

    mismatch_rows = []
    for _path, module in dense.named_modules():
        if not isinstance(module, evaluation.SpikeQuantizer):
            continue
        suffix = _semantic_suffix(module.name)
        native_slot = native_runtime._native_stbif_slots.get(f"native.{suffix}")
        if native_slot is None:
            continue
        dense_voltage = module.neuron.v_state.reshape_as(
            native_slot["state"].voltage
        )
        dense_tracer = module.neuron.t_state.reshape_as(
            native_slot["state"].tracer
        )
        voltage_diff = dense_voltage - native_slot["state"].voltage
        tracer_diff = dense_tracer - native_slot["state"].tracer
        mismatch_rows.append(
            {
                "layer": suffix,
                "voltage_mismatch_elements": int(torch.count_nonzero(voltage_diff)),
                "voltage_max_abs_diff": float(voltage_diff.abs().max().item()),
                "tracer_mismatch_elements": int(torch.count_nonzero(tracer_diff)),
            }
        )

    first = next(
        (row for row in mismatch_rows if row["tracer_mismatch_elements"]), None
    )

    qkv_rows = []
    for dense_name, dense_slot in dense_runtime._native_qkv_stbif_slots.items():
        suffix = _semantic_suffix(dense_name)
        native_slot = native_runtime._native_qkv_stbif_slots[f"native.{suffix}"]
        code_diff = (
            dense_slot["state"].code_bundle - native_slot["state"].code_bundle
        )
        tracer_diff = dense_slot["state"].tracer - native_slot["state"].tracer
        qkv_rows.append(
            {
                "layer": suffix,
                "code_mismatch_elements": int(torch.count_nonzero(code_diff)),
                "tracer_mismatch_elements": int(torch.count_nonzero(tracer_diff)),
            }
        )

    aa_fields = (
        "q_tracer",
        "k_tracer",
        "v_tracer",
        "attention_tracer",
        "attention_frame",
        "av_accumulator",
    )
    aa_rows = []
    for dense_name, dense_state in dense_runtime._native_aa_states.items():
        suffix = _semantic_suffix(dense_name)
        native_state = native_runtime._native_aa_states[f"native.{suffix}"]
        field_mismatches = {
            field: int(
                torch.count_nonzero(
                    getattr(dense_state, field) - getattr(native_state, field)
                )
            )
            for field in aa_fields
        }
        aa_rows.append({"layer": suffix, "field_mismatches": field_mismatches})

    summary = {
        "compared_aw_layers": len(mismatch_rows),
        "voltage_mismatch_layers": sum(
            bool(row["voltage_mismatch_elements"]) for row in mismatch_rows
        ),
        "tracer_mismatch_layers": sum(
            bool(row["tracer_mismatch_elements"]) for row in mismatch_rows
        ),
        "tracer_mismatch_elements": sum(
            int(row["tracer_mismatch_elements"]) for row in mismatch_rows
        ),
        "qkv_first_code_mismatch": next(
            (row for row in qkv_rows if row["code_mismatch_elements"]), None
        ),
        "aa_first_integer_state_mismatch": next(
            (
                row
                for row in aa_rows
                if any(row["field_mismatches"].values())
            ),
            None,
        ),
        "t1_logit_diff": compare_curves(
            native_logits[None].cpu(), dense_logits[None].cpu()
        )[0],
    }
    dense.reset()
    native.reset()
    del dense, native
    return first, summary


def _find_quantizer(model: nn.Module, suffix: str) -> evaluation.SpikeQuantizer:
    for module in model.modules():
        if isinstance(module, evaluation.SpikeQuantizer) and _semantic_suffix(
            module.name
        ) == suffix:
            return module
    raise KeyError(f"SpikeQuantizer {suffix!r} was not found")


@torch.inference_mode()
def diagnose_t1_boundary(
    qann: nn.Module,
    images: torch.Tensor,
    zero_images: torch.Tensor,
    layer_suffix: str,
    args: argparse.Namespace,
) -> dict:
    dense_runtime = DeployRuntime(
        "snn_dense", native_aa_mode="imma", native_qkv_stbif=True
    )
    native_runtime = DeployRuntime(
        "snn_bitpack",
        bitpack_backend=args.bitpack_backend,
        native_stbif_pack=True,
        native_aa_mode="imma",
        native_qkv_stbif=True,
    )
    dense = make_snn(qann, dense_runtime, "dense", args)
    native = make_snn(qann, native_runtime, "native", args)
    dense_quantizer = _find_quantizer(dense, layer_suffix)
    native_quantizer = _find_quantizer(native, layer_suffix)
    capture: Dict[str, torch.Tensor] = {}
    handles = [
        dense_quantizer.register_forward_pre_hook(
            lambda _module, inputs: capture.update(
                dense_input=inputs[0].detach().clone()
            )
        ),
        dense_quantizer.register_forward_hook(
            lambda _module, _inputs, output: capture.update(
                dense_output=output.detach().clone()
            )
        ),
        native_quantizer.register_forward_pre_hook(
            lambda _module, inputs: capture.update(
                native_input=inputs[0].detach().clone()
            )
        ),
    ]
    dense.reset()
    native.reset()
    dense.forward_step(images, zero_images, 0)
    native.forward_step(images, zero_images, 0)
    for handle in handles:
        handle.remove()

    threshold = dense_quantizer.threshold_value
    dense_codes = torch.round(capture["dense_output"] / threshold)
    slot = native_runtime._native_stbif_slots[f"native.{layer_suffix}"]
    native_codes = slot["state"].tracer

    same_input_state = STBIFState.create(capture["dense_input"])
    same_input_workspace = STBIFPackWorkspace.create(capture["dense_input"])
    same_input = stbif_pack_step(
        capture["dense_input"],
        same_input_state,
        threshold=threshold,
        qmin=dense_quantizer.qmin,
        qmax=dense_quantizer.qmax,
        workspace=same_input_workspace,
        emit_dense=True,
        emit_fine=False,
        build_coarse=False,
    )
    same_input_codes = torch.round(same_input.spike / threshold)
    mismatch_indices = (dense_codes != native_codes).nonzero()
    if not mismatch_indices.numel():
        raise RuntimeError(f"expected a T1 tracer mismatch at {layer_suffix!r}")
    index = tuple(int(value) for value in mismatch_indices[0].tolist())
    # Keep this arithmetic on CUDA float32: these are the actual strict-boundary
    # values seen by the producer, not a Python-float re-evaluation.
    dense_h = float(
        (capture["dense_input"][index] / threshold + 0.5).item()
    )
    native_h = float(
        (capture["native_input"][index] / threshold + 0.5).item()
    )
    result = {
        "layer": layer_suffix,
        "index": list(index),
        "threshold": threshold,
        "dense_code": int(dense_codes[index].item()),
        "native_code": int(native_codes[index].item()),
        "dense_input": float(capture["dense_input"][index].item()),
        "native_input": float(capture["native_input"][index].item()),
        "native_minus_dense_input": float(
            (capture["native_input"][index] - capture["dense_input"][index]).item()
        ),
        "dense_normalized_membrane": dense_h,
        "native_normalized_membrane": native_h,
        "dense_distance_to_zero": abs(dense_h),
        "native_distance_to_zero": abs(native_h),
        "actual_code_mismatch_elements": int(mismatch_indices.shape[0]),
        "same_input_native_code_mismatch_elements": int(
            torch.count_nonzero(dense_codes - same_input_codes)
        ),
        "decision_contract": {
            "positive": "h >= 1 and tracer < qmax",
            "negative": "h < 0 and tracer > qmin",
            "epsilon": None,
        },
    }
    dense.reset()
    native.reset()
    del dense, native
    return result


def plot_comparisons(comparisons: Mapping[str, Sequence[Mapping[str, Any]]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
    for (label, rows), color in zip(comparisons.items(), colors):
        timesteps = [int(row["timestep"]) for row in rows]
        mean_error = [max(float(row["mean_abs_logit_diff"]), 1e-12) for row in rows]
        agreement = [float(row["prediction_agreement"]) for row in rows]
        left.plot(timesteps, mean_error, marker="o", label=label, color=color)
        right.plot(timesteps, agreement, marker="o", label=label, color=color)
    left.set_yscale("log")
    left.set_xlabel("Timestep")
    left.set_ylabel("Mean absolute cumulative-logit difference")
    left.grid(True, alpha=0.25)
    right.set_xlabel("Timestep")
    right.set_ylabel("Top-1 prediction agreement (%)")
    right.set_ylim(0, 101)
    right.grid(True, alpha=0.25)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Dense / integer / bit-pack semantic factorial")
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _runtime_curve(
    qann: nn.Module,
    runtime: DeployRuntime,
    name: str,
    images: torch.Tensor,
    zero_images: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    curve = run_curve(qann, runtime, name, images, zero_images, args)
    if images.device.type == "cuda":
        torch.cuda.empty_cache()
    return curve


def main() -> None:
    args = parse_args()
    if args.timesteps < 1 or args.realization_steps < 1:
        raise ValueError("timesteps and realization_steps must be positive")
    if args.timesteps < args.realization_steps:
        raise ValueError("timesteps must be >= realization_steps")
    if args.batch_size < 1 or args.dataset_limit < args.batch_size:
        raise ValueError("dataset-limit must be >= batch-size >= 1")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("native semantic audit requires a CUDA device")
    args.device = device
    torch.backends.cuda.matmul.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(
        args.quantized_checkpoint, map_location="cpu"
    ).to(device).eval()
    observed_bits = sorted(
        {
            int(module._deploy_weight_bits_value)
            for module in qann.modules()
            if hasattr(module, "_deploy_weight_bits_value")
        }
    )
    expected_bits = 4 if args.bitpack_backend == "native_w4a2" else 5
    if observed_bits != [expected_bits]:
        raise ValueError(
            f"{args.bitpack_backend} requires W{expected_bits}, checkpoint has {observed_bits}"
        )

    dataset, selected_indices = evaluation.build_dataset(
        args.data, args.dataset_limit, args.seed
    )
    loader = evaluation.make_loader(
        dataset, args.batch_size, args.workers, device
    )
    images, targets = next(iter(loader))
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    zero_images = torch.zeros_like(images)

    dense_transport = _runtime_curve(
        qann, DeployRuntime("snn_dense"), "dense_transport", images, zero_images, args
    )
    transport = _runtime_curve(
        qann,
        DeployRuntime("snn_bitpack", bitpack_backend="transport"),
        "transport",
        images,
        zero_images,
        args,
    )
    integer_oracle = _runtime_curve(
        qann, IntegerEpilogueRuntime(), "integer_oracle", images, zero_images, args
    )
    native_direct_pytorch_aa = _runtime_curve(
        qann,
        DeployRuntime("snn_bitpack", bitpack_backend=args.bitpack_backend),
        "native_direct_reference",
        images,
        zero_images,
        args,
    )
    native_direct = _runtime_curve(
        qann,
        DeployRuntime(
            "snn_bitpack",
            bitpack_backend=args.bitpack_backend,
            native_aa_mode="imma",
            native_qkv_stbif=True,
        ),
        "native_direct",
        images,
        zero_images,
        args,
    )
    native_fused = _runtime_curve(
        qann,
        DeployRuntime(
            "snn_bitpack",
            bitpack_backend=args.bitpack_backend,
            native_stbif_pack=True,
            native_aa_mode="imma",
            native_qkv_stbif=True,
        ),
        "native_fused",
        images,
        zero_images,
        args,
    )
    dense_final = _runtime_curve(
        qann,
        DeployRuntime("snn_dense", native_aa_mode="imma", native_qkv_stbif=True),
        "dense_final",
        images,
        zero_images,
        args,
    )

    comparisons = {
        "transport vs dense": compare_curves(transport, dense_transport),
        "native fused vs direct": compare_curves(native_fused, native_direct),
        "native vs integer oracle": compare_curves(
            native_direct_pytorch_aa, integer_oracle
        ),
        "native fused vs dense": compare_curves(native_fused, dense_final),
    }

    audit_runtime = NativeIntegerAuditRuntime(args.bitpack_backend)
    audit_model = make_snn(qann, audit_runtime, "integer_audit", args)
    audit_model.reset()
    with torch.inference_mode():
        audit_model.forward_step(images[:1], zero_images[:1], 0)
    native_integer_summary = summarize_native_integer_audit(
        audit_runtime.audit_rows
    )
    audit_model.reset()
    del audit_model

    first_state, state_summary = find_t1_aw_state_divergence(
        qann, images, zero_images, args
    )
    boundary = None
    if first_state is not None:
        boundary = diagnose_t1_boundary(
            qann, images, zero_images, str(first_state["layer"]), args
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = args.output_dir / "dense_bitpack_semantic_diffs.png"
    plot_comparisons(comparisons, plot_path)
    artifact = {
        "schema_version": 1,
        "checkpoint": {
            "path": str(args.quantized_checkpoint.resolve()),
            "sha256": sha256_file(args.quantized_checkpoint),
            "weight_bits": expected_bits,
        },
        "cohort": {
            "data": str(args.data.resolve()),
            "dataset_limit": args.dataset_limit,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "source_indices": selected_indices[: args.batch_size],
            "targets": targets.cpu().tolist(),
        },
        "configuration": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "timesteps": args.timesteps,
            "realization_steps": args.realization_steps,
            "bitpack_backend": args.bitpack_backend,
            "tf32": False,
            "st_bif_single_step_backend": (
                f"{evaluation.spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.__module__}."
                f"{evaluation.spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.__name__}"
            ),
        },
        "implementation": {
            "script": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "comparisons": comparisons,
        "native_integer_operator_audit": {
            "summary": native_integer_summary,
            "rows": audit_runtime.audit_rows,
        },
        "t1_aw_state_comparison": {
            "first_tracer_mismatch": first_state,
            "summary": state_summary,
        },
        "t1_boundary_diagnosis": boundary,
        "conclusion_gates": {
            "transport_is_bit_exact": all(
                row["bit_exact"] for row in comparisons["transport vs dense"]
            ),
            "native_fused_is_direct_bit_exact": all(
                row["bit_exact"]
                for row in comparisons["native fused vs direct"]
            ),
            "native_integer_planes_are_exact": (
                native_integer_summary["integer_mismatch_elements"] == 0
            ),
            "same_input_stbif_is_exact_at_first_boundary": bool(
                boundary is not None
                and boundary["same_input_native_code_mismatch_elements"] == 0
            ),
            "dense_and_native_share_identical_numerical_trajectory": all(
                row["bit_exact"]
                for row in comparisons["native fused vs dense"]
            ),
        },
        "plot": plot_path.name,
    }
    output_path = args.output_dir / "diagnostic.json"
    write_json(output_path, artifact)
    print(json.dumps(artifact["conclusion_gates"], sort_keys=True))
    print(f"wrote {output_path}")
    print(f"wrote {plot_path}")


if __name__ == "__main__":
    main()
