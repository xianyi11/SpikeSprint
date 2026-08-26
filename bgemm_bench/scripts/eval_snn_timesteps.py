#!/usr/bin/env python3
"""Quantize the level-6 QANN checkpoint and evaluate its SNN conversion.

The conversion follows the legacy wrapper's inference contract while keeping
the checkpoint's newer activation ranges:

* signed WN uses two's-complement container codes
  ``[-2**(N-1), 2**(N-1)-1]``;
* level-6 activations use [-2, 2] or [0, 2] from the checkpoint graph;
* ST-BIF starts at V=0.5*threshold and emits at most one spike per wave;
* static affine terms are split over ``realization_steps`` waves;
* QK and AV products use the telescoping AttentionMulti operators;
* classifier logits are deltas and the anytime readout is their cumulative sum.

This is a PyTorch correctness/measurement harness. It does not claim that the
Python Linear/Conv calls use the standalone BGEMM CUDA kernels yet.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import spike_quan_layer as spike_quan_ops  # noqa: E402
from eval_qann import DyHT, QAttn, QViT, Quan  # noqa: E402
from spike_quan_layer import (  # noqa: E402
    AttentionMulti,
    AttentionMulti1,
    ST_BIFNeuron_SS,
)


CHECKPOINT_SHA256 = (
    "792e45dfb6d065cac46f1de65299167ee6a81918c420caa6352905ce5cada164"
)
ASYNCT_BIASALLOC_CHECKPOINTS = {
    "48f2882e4f347e7b622322175a1434eedd1cc626ae8d588a0aa27ff46477e8d8": (
        "refined_bias_allocation"
    ),
    "9bef284471184ff58bb2751f04d1e8c6b3249bfcf6a910eebb47f775dff66a4a": (
        "initial_bias_allocation"
    ),
}
EXPECTED_MODEL_KEYS = 371
EXPECTED_WEIGHT_MODULES = 50
EXPECTED_BLOCK_WEIGHT_MODULES = 48
EXPECTED_ACT_QUANTIZERS = 97
WEIGHT_ROUNDING = "floor(x + 0.5)"
WEIGHT_GRANULARITIES = (
    "per_channel",
    "per_channel_mse",
    "legacy_lsq_init_proxy",
)


def weight_scale_selection(granularity: str) -> str:
    selections = {
        "per_channel": "per_channel",
        "per_channel_mse": "per_output_channel_mse_grid",
        "legacy_lsq_init_proxy": "legacy_lsq_init_proxy",
    }
    try:
        return selections[granularity]
    except KeyError as error:
        raise ValueError(f"unsupported weight granularity: {granularity}") from error
# Weight-only PTQ search.  The baseline 1.0 ratio is evaluated first, and a
# candidate replaces it only on a strict MSE improvement, making ties stable.
PER_CHANNEL_MSE_CLIP_RATIOS = tuple(
    value / 100.0 for value in range(95, 49, -5)
)
EXPECTED_CHECKPOINT_ARGS = {
    "model": "vit_base_patch16",
    "level": 6,
    "NormType": "dyht",
    "remove_softmax": True,
    "global_pool": True,
    "weight_quantization_bit": 32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WN QANN to SNN per-timestep latency/accuracy evaluator"
    )
    parser.add_argument(
        "--ckpt", default="/data/QANN-dyht-6level-78.66.pth"
    )
    parser.add_argument("--data", default="/data/ImageNet/val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weight-bits", type=int, default=5)
    parser.add_argument(
        "--weight-granularity",
        choices=WEIGHT_GRANULARITIES + ("legacy_tensor",),
        default="per_channel",
        help=(
            "per_channel is the max-abs mixed-precision PTQ path; "
            "per_channel_mse searches deterministic per-output-channel "
            "clipping scales without calibration data; "
            "legacy_lsq_init_proxy reproduces only the old wrapper's initial "
            "per-tensor LSQ scale (legacy_tensor is an alias)"
        ),
    )
    parser.add_argument(
        "--weight-scope",
        choices=("block", "all"),
        default="block",
        help=(
            "block quantizes the 48 Transformer linears and leaves patch/head "
            "FP32; all reproduces the old recursive wrapper coverage"
        ),
    )
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument(
        "--encoding", choices=("analog", "rate"), default="analog"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--qann-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="stratified ImageNet subset size; 0 evaluates all 50K images",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="split the selected accuracy dataset into disjoint strided shards",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--skip-fp", action="store_true")
    parser.add_argument("--skip-qann", action="store_true")
    parser.add_argument("--skip-snn-accuracy", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--latency-warmup", type=int, default=3)
    parser.add_argument("--latency-repeats", type=int, default=20)
    parser.add_argument("--latency-batch-size", type=int, default=1)
    parser.add_argument("--equivalence-batches", type=int, default=2)
    parser.add_argument(
        "--min-final-agreement",
        type=float,
        default=90.0,
        help="minimum sampled t=T SNN/QANN top-1 agreement; set 0 to disable",
    )
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-sha256", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--save-quantized-checkpoint",
        action="store_true",
        help="save a standalone compact PyTorch-reference int8+scale checkpoint",
    )
    parser.add_argument(
        "--save-weight-bundle",
        action="store_true",
        help="deprecated alias for --save-quantized-checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="default: results/snn_eval/<timestamp>-w<bits>-<scope>-<granularity>",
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


def round_half_up(x: torch.Tensor) -> torch.Tensor:
    return torch.floor(x + 0.5)


def weight_quantization_bounds(bits: int) -> Tuple[int, int]:
    """Return the signed two's-complement code bounds for ``bits``."""

    if not isinstance(bits, int) or isinstance(bits, bool) or bits < 2 or bits > 8:
        raise ValueError("weight bits must be an integer in [2, 8]")
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def quantize_weight_tensor(
    weight: torch.Tensor,
    bits: int,
    granularity: str,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Quantize one output-major weight tensor without calibration data.

    ``per_channel`` uses ``absmax / qmax``. ``per_channel_mse`` starts from
    that exact baseline and searches fixed clipping ratios independently for
    every output channel. Both paths use the checkpoint quantizer's
    ``floor(x + 0.5)`` rule, including its tie-toward-positive-infinity
    behavior for negative values. Returned codes use an int8 container; the
    scale retains broadcast dimensions so dequantization is unambiguous.
    """

    qmin, qmax = weight_quantization_bounds(bits)
    if not weight.is_floating_point() or weight.ndim < 2:
        raise ValueError("weight must be a floating-point output-major tensor")
    if not torch.isfinite(weight).all():
        raise ValueError("weight contains non-finite values")
    if granularity not in WEIGHT_GRANULARITIES:
        raise ValueError(f"unsupported granularity: {granularity}")

    if granularity == "legacy_lsq_init_proxy":
        scale_value = (
            2.0 * weight.abs().mean() / math.sqrt(float(qmax))
        ).clamp_min(torch.finfo(weight.dtype).eps)
        scale = scale_value.reshape(*([1] * weight.ndim))
        search = {
            "strategy": "legacy_lsq_init_proxy",
            "candidate_count": 1,
        }
    else:
        reduce_dims = tuple(range(1, weight.ndim))
        absmax = weight.abs().amax(dim=reduce_dims, keepdim=True)
        scale = absmax.clamp_min(torch.finfo(weight.dtype).eps) / qmax
        search = {
            "strategy": "absmax" if granularity == "per_channel" else "mse_grid",
            "candidate_count": 1,
            "clip_ratios": [1.0],
            "selected_clip_ratio_min": 1.0,
            "selected_clip_ratio_mean": 1.0,
            "selected_clip_ratio_max": 1.0,
            "selected_clipped_channel_fraction": 0.0,
        }
        if granularity == "per_channel_mse":
            baseline_codes = round_half_up(weight / scale).clamp(qmin, qmax)
            best_mse = (baseline_codes * scale - weight).square().mean(
                dim=reduce_dims, keepdim=True
            )
            selected_ratio = torch.ones_like(scale)
            for ratio in PER_CHANNEL_MSE_CLIP_RATIOS:
                candidate_scale = scale * ratio
                candidate_codes = round_half_up(weight / candidate_scale).clamp(
                    qmin, qmax
                )
                candidate_mse = (
                    (candidate_codes * candidate_scale - weight)
                    .square()
                    .mean(dim=reduce_dims, keepdim=True)
                )
                better = candidate_mse < best_mse
                best_mse = torch.where(better, candidate_mse, best_mse)
                selected_ratio = torch.where(
                    better,
                    torch.full_like(selected_ratio, ratio),
                    selected_ratio,
                )
            scale = scale * selected_ratio
            search = {
                "strategy": "mse_grid",
                "candidate_count": 1 + len(PER_CHANNEL_MSE_CLIP_RATIOS),
                "clip_ratios": [1.0, *PER_CHANNEL_MSE_CLIP_RATIOS],
                "selected_clip_ratio_min": selected_ratio.min().item(),
                "selected_clip_ratio_mean": selected_ratio.mean().item(),
                "selected_clip_ratio_max": selected_ratio.max().item(),
                "selected_clipped_channel_fraction": (
                    selected_ratio < 1.0
                ).float().mean().item(),
            }

    qweight = round_half_up(weight / scale).clamp(qmin, qmax).to(torch.int8)
    return qweight, scale, search


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def json_dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def csv_dump(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_contract(checkpoint: dict, checkpoint_hash: Optional[str]) -> dict:
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("checkpoint must be a dict containing a 'model' state_dict")
    state_dict = checkpoint["model"]
    if len(state_dict) != EXPECTED_MODEL_KEYS:
        raise ValueError(
            f"expected {EXPECTED_MODEL_KEYS} model tensors, found {len(state_dict)}"
        )

    args = checkpoint.get("args")
    actual = {}
    for key, expected in EXPECTED_CHECKPOINT_ARGS.items():
        value = getattr(args, key, None)
        actual[key] = value
        if value != expected:
            raise ValueError(
                f"checkpoint contract mismatch for {key}: "
                f"expected {expected!r}, found {value!r}"
            )
    if checkpoint_hash is not None and checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError(
            f"checkpoint SHA256 mismatch: expected {CHECKPOINT_SHA256}, "
            f"found {checkpoint_hash}"
        )

    return {
        "sha256": checkpoint_hash,
        "epoch": checkpoint.get("epoch"),
        "model_tensors": len(state_dict),
        "args": actual,
        "mean": list(getattr(args, "mean", (0.5, 0.5, 0.5))),
        "std": list(getattr(args, "std", (0.5, 0.5, 0.5))),
        "attention": "softmax_free_div_N",
    }


def canonical_activation_bounds(name: str) -> Tuple[int, int]:
    if name.endswith(".attn.attn_quan") or name.endswith(".mlp.act.1"):
        return 0, 2
    return -2, 2


def enforce_qann_inference_contract(
    model: nn.Module, saved_activations: Optional[dict] = None
) -> None:
    quantizers = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, Quan)
    }
    if len(quantizers) != EXPECTED_ACT_QUANTIZERS:
        raise RuntimeError(
            f"expected {EXPECTED_ACT_QUANTIZERS} activation quantizers, "
            f"found {len(quantizers)}"
        )
    if saved_activations is not None and set(saved_activations) != set(quantizers):
        raise ValueError("saved activation quantizer names do not match the model")
    for name, module in quantizers.items():
        expected_lo, expected_hi = canonical_activation_bounds(name)
        if saved_activations is not None:
            saved = saved_activations[name]
            if (saved["qmin"], saved["qmax"]) != (expected_lo, expected_hi):
                raise ValueError(f"invalid activation bounds for {name}")
        module.lo = expected_lo
        module.hi = expected_hi
    for module in model.modules():
        if isinstance(module, QAttn):
            module.divisor_override = None


def load_qann(checkpoint: dict) -> QViT:
    model = QViT()
    enforce_qann_inference_contract(model)
    result = model.load_state_dict(checkpoint["model"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"strict checkpoint load failed: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )
    model.eval()
    return model


def selected_weight_modules(
    model: nn.Module, scope: str
) -> List[Tuple[str, nn.Module]]:
    modules = []
    all_weight_modules = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            all_weight_modules.append((name, module))
            if scope == "all" or name.startswith("blocks."):
                modules.append((name, module))
    if len(all_weight_modules) != EXPECTED_WEIGHT_MODULES:
        raise RuntimeError(
            f"expected {EXPECTED_WEIGHT_MODULES} Conv/Linear modules, "
            f"found {len(all_weight_modules)}"
        )
    expected = (
        EXPECTED_BLOCK_WEIGHT_MODULES if scope == "block" else EXPECTED_WEIGHT_MODULES
    )
    if len(modules) != expected:
        raise RuntimeError(
            f"expected {expected} selected weight modules for scope={scope}, "
            f"found {len(modules)}"
        )
    return modules


def attach_deploy_weight_metadata_(
    module: nn.Module,
    qweight: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
) -> None:
    """Keep exact quantized weights available to optional deploy backends.

    These buffers deliberately remain outside ``state_dict`` because the
    compact checkpoint already owns their serialization schema.  Registering
    them as buffers still makes device transfers follow the containing model.
    """

    device = module.weight.device
    deploy_qweight = qweight.detach().to(device=device, dtype=torch.int8).contiguous()
    metadata = {
        "_deploy_qweight": deploy_qweight,
        "_deploy_weight_scale": scale.detach()
        .to(device=device, dtype=torch.float32)
        .reshape(-1)
        .contiguous(),
        "_deploy_weight_bits": torch.tensor(
            bits, dtype=torch.int16, device=device
        ),
    }
    for name, value in metadata.items():
        if name in module._buffers:
            setattr(module, name, value)
        elif hasattr(module, name):
            raise RuntimeError(
                f"cannot attach deploy quantization metadata: {name} already exists"
            )
        else:
            module.register_buffer(name, value, persistent=False)
    module._deploy_weight_bits_value = int(bits)


def activation_threshold(quantizer: Quan) -> torch.Tensor:
    """Return the scalar magnitude emitted by a checkpoint quantizer."""

    return torch.minimum(
        quantizer.s.detach().abs(),
        quantizer.s_max.detach().reshape(-1).min().abs(),
    ).reshape(())


def attach_deploy_input_scale_(
    linear: nn.Linear, scale: Optional[Union[float, torch.Tensor]]
) -> None:
    """Annotate a Linear with its statically known ternary input magnitude."""

    if scale is None:
        return
    scale_tensor = torch.as_tensor(
        scale, device=linear.weight.device, dtype=torch.float32
    ).detach().reshape(())
    scale_value = float(scale_tensor.item())
    if not math.isfinite(scale_value) or scale_value <= 0:
        raise ValueError("deploy input scale must be finite and positive")
    if "_deploy_input_scale" in linear._buffers:
        linear._deploy_input_scale = scale_tensor
    elif hasattr(linear, "_deploy_input_scale"):
        raise RuntimeError(
            "cannot attach deploy input scale: _deploy_input_scale already exists"
        )
    else:
        linear.register_buffer(
            "_deploy_input_scale", scale_tensor, persistent=False
        )
    # The extension accepts a host scalar. Keeping it here avoids a device
    # synchronization in every timed Linear call.
    linear._deploy_input_scale_value = scale_value


def quantize_weights_(
    model: nn.Module,
    bits: int,
    granularity: str,
    scope: str,
    keep_bundle: bool,
) -> Tuple[dict, Optional[dict]]:
    qmin, qmax = weight_quantization_bounds(bits)
    reports = []
    bundle_weights = {} if keep_bundle else None

    with torch.no_grad():
        for name, module in selected_weight_modules(model, scope):
            weight = module.weight.detach()
            source = weight.clone()
            qweight, scale, scale_search = quantize_weight_tensor(
                weight, bits, granularity
            )
            rounded = round_half_up(weight / scale)
            clipping_fraction = (
                ((rounded < qmin) | (rounded > qmax)).float().mean().item()
            )
            dequantized = qweight.to(weight.dtype) * scale
            module.weight.copy_(dequantized)
            attach_deploy_weight_metadata_(module, qweight, scale, bits)

            error = dequantized - source
            source_power = source.square().mean().item()
            mse = error.square().mean().item()
            reports.append(
                {
                    "name": name,
                    "type": type(module).__name__,
                    "shape": list(weight.shape),
                    "numel": weight.numel(),
                    "scale_count": scale.numel(),
                    "scale_min": scale.min().item(),
                    "scale_max": scale.max().item(),
                    "mse": mse,
                    "nmse": mse / source_power if source_power else 0.0,
                    "endpoint_fraction": (
                        ((qweight == qmin) | (qweight == qmax)).float().mean().item()
                    ),
                    "clipping_fraction": clipping_fraction,
                    "code_min": int(qweight.min().item()),
                    "code_max": int(qweight.max().item()),
                    "zero_fraction": (qweight == 0).float().mean().item(),
                    "scale_search": scale_search,
                }
            )
            if bundle_weights is not None:
                scale_flat = scale.reshape(scale.shape[0]) if scale.numel() > 1 else scale.reshape(1)
                bundle_weights[name] = {
                    "qweight": qweight.cpu(),
                    "scale": scale_flat.float().cpu(),
                }

    total_numel = sum(item["numel"] for item in reports)
    report = {
        "bits": bits,
        "qmin": qmin,
        "qmax": qmax,
        "rounding": WEIGHT_ROUNDING,
        "scale_selection": weight_scale_selection(granularity),
        "granularity": granularity,
        "scope": scope,
        "module_count": len(reports),
        "weight_numel": total_numel,
        "weighted_mse": sum(item["mse"] * item["numel"] for item in reports)
        / total_numel,
        "weighted_endpoint_fraction": sum(
            item["endpoint_fraction"] * item["numel"] for item in reports
        )
        / total_numel,
        "weighted_clipping_fraction": sum(
            item["clipping_fraction"] * item["numel"] for item in reports
        )
        / total_numel,
        "observed_code_min": min(item["code_min"] for item in reports),
        "observed_code_max": max(item["code_max"] for item in reports),
        "modules": reports,
    }
    bundle = None
    if bundle_weights is not None:
        bundle = {
            "format": "binary_neuron_quantized_qann_v2",
            "bits": bits,
            "qmin": qmin,
            "qmax": qmax,
            "rounding": WEIGHT_ROUNDING,
            "scale_selection": report["scale_selection"],
            "granularity": granularity,
            "scope": scope,
            "weights": bundle_weights,
        }
    return report, bundle


def finalize_quantized_checkpoint(
    model: nn.Module,
    bundle: dict,
    source_checkpoint_sha256: Optional[str],
    model_contract: dict,
    activations: dict,
    weight_report: dict,
) -> dict:
    quantized_keys = {f"{name}.weight" for name in bundle["weights"]}
    float_state = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key not in quantized_keys
    }
    if len(float_state) + len(quantized_keys) != EXPECTED_MODEL_KEYS:
        raise RuntimeError("quantized and floating checkpoint state is incomplete")
    bundle.update(
        {
            "source_checkpoint_sha256": source_checkpoint_sha256,
            "expected_source_checkpoint_sha256": CHECKPOINT_SHA256,
            "model_contract": model_contract,
            "model_tensors": EXPECTED_MODEL_KEYS,
            "float_state": float_state,
            "activation_quantizers": activations,
            "weight_quantization": {
                key: value
                for key, value in weight_report.items()
                if key != "modules"
            },
        }
    )
    return bundle


def load_quantized_checkpoint(path: Path, map_location="cpu") -> QViT:
    bundle = torch.load(path, map_location=map_location, weights_only=True)
    if bundle.get("format") != "binary_neuron_quantized_qann_v2":
        raise ValueError(f"unsupported quantized checkpoint: {bundle.get('format')}")
    contract = bundle.get("model_contract", {})
    if contract.get("args") != EXPECTED_CHECKPOINT_ARGS:
        raise ValueError("quantized checkpoint model arguments do not match")
    if contract.get("attention") != "softmax_free_div_N":
        raise ValueError("quantized checkpoint attention contract does not match")
    if contract.get("mean") != [0.5, 0.5, 0.5] or contract.get("std") != [0.5, 0.5, 0.5]:
        raise ValueError("quantized checkpoint preprocessing contract does not match")
    if bundle.get("source_checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("quantized checkpoint source SHA256 is unverified or incorrect")
    if contract.get("sha256") != CHECKPOINT_SHA256:
        raise ValueError("model contract source SHA256 does not match")

    bits = bundle.get("bits")
    try:
        expected_qmin, expected_qmax = weight_quantization_bounds(bits)
    except ValueError as error:
        raise ValueError("invalid weight bit width") from error
    if (bundle.get("qmin"), bundle.get("qmax")) != (
        expected_qmin,
        expected_qmax,
    ):
        raise ValueError("weight code bounds do not match the bit width")
    if bundle.get("rounding") != WEIGHT_ROUNDING:
        raise ValueError("unsupported weight rounding contract")
    granularity = bundle.get("granularity")
    if granularity not in WEIGHT_GRANULARITIES:
        raise ValueError("unsupported weight granularity")
    expected_scale_selection = weight_scale_selection(granularity)
    saved_scale_selection = bundle.get("scale_selection")
    if granularity == "per_channel_mse":
        if saved_scale_selection != expected_scale_selection:
            raise ValueError("MSE scale-selection contract is missing or incorrect")
    elif saved_scale_selection not in (None, expected_scale_selection):
        raise ValueError("weight scale-selection contract is incorrect")
    if bundle.get("scope") not in ("block", "all"):
        raise ValueError("unsupported weight scope")
    weight_contract = bundle.get("weight_quantization")
    if not isinstance(weight_contract, dict):
        raise ValueError("quantized checkpoint has no weight contract")
    for key, expected in (
        ("bits", bits),
        ("qmin", expected_qmin),
        ("qmax", expected_qmax),
        ("rounding", WEIGHT_ROUNDING),
        ("granularity", granularity),
        ("scope", bundle["scope"]),
    ):
        if weight_contract.get(key) != expected:
            raise ValueError(f"embedded weight contract differs for {key}")
    embedded_scale_selection = weight_contract.get("scale_selection")
    if granularity == "per_channel_mse" and embedded_scale_selection is None:
        raise ValueError(
            "embedded MSE scale-selection contract is missing or incorrect"
        )
    canonical_embedded_scale_selection = (
        expected_scale_selection
        if embedded_scale_selection is None
        else embedded_scale_selection
    )
    canonical_saved_scale_selection = (
        expected_scale_selection
        if saved_scale_selection is None
        else saved_scale_selection
    )
    if canonical_embedded_scale_selection != canonical_saved_scale_selection:
        raise ValueError("embedded weight contract differs for scale_selection")

    model = QViT()
    enforce_qann_inference_contract(model, bundle.get("activation_quantizers"))
    model_state = model.state_dict()
    expected_weights = {
        name for name, _ in selected_weight_modules(model, bundle["scope"])
    }
    if set(bundle.get("weights", {})) != expected_weights:
        raise ValueError("quantized weight module names do not match the scope")
    quantized_keys = {f"{name}.weight" for name in expected_weights}
    expected_float_keys = set(model_state) - quantized_keys
    if set(bundle.get("float_state", {})) != expected_float_keys:
        raise ValueError("floating checkpoint tensor names do not match the schema")

    state_dict = dict(bundle["float_state"])
    deploy_metadata = {}
    for name, values in bundle["weights"].items():
        qweight = values["qweight"]
        scale = values["scale"]
        weight_key = f"{name}.weight"
        if qweight.dtype != torch.int8 or qweight.shape != model_state[weight_key].shape:
            raise ValueError(f"invalid quantized weight tensor for {name}")
        if qweight.numel() and (
            qweight.min().item() < expected_qmin
            or qweight.max().item() > expected_qmax
        ):
            raise ValueError(f"weight codes are out of range for {name}")
        if (
            scale.dtype != torch.float32
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError(f"invalid weight scale for {name}")
        if bundle["granularity"] == "legacy_lsq_init_proxy":
            if scale.numel() != 1:
                raise ValueError(f"expected one per-tensor scale for {name}")
            scale_shape = [1] * qweight.ndim
        else:
            if scale.numel() != qweight.shape[0]:
                raise ValueError(f"invalid per-channel scale for {name}")
            scale_shape = [qweight.shape[0]] + [1] * (qweight.ndim - 1)
        state_dict[weight_key] = qweight.float() * scale.reshape(scale_shape)
        deploy_metadata[name] = (qweight, scale)
    if len(state_dict) != EXPECTED_MODEL_KEYS or bundle.get("model_tensors") != EXPECTED_MODEL_KEYS:
        raise ValueError("reconstructed quantized checkpoint has missing tensors")
    model.load_state_dict(state_dict, strict=True)
    named_modules = dict(model.named_modules())
    for name, (qweight, scale) in deploy_metadata.items():
        attach_deploy_weight_metadata_(
            named_modules[name], qweight, scale, bits
        )
    restored_activations = activation_contract(model)
    for name, saved in bundle["activation_quantizers"].items():
        restored = restored_activations[name]
        if restored["qmin"] != saved["qmin"] or restored["qmax"] != saved["qmax"]:
            raise ValueError(f"activation bounds changed while loading {name}")
        if not math.isclose(
            restored["threshold"], saved["threshold"], rel_tol=0.0, abs_tol=1e-7
        ):
            raise ValueError(f"activation threshold changed while loading {name}")
    model._deploy_checkpoint_metadata = {
        "format": bundle["format"],
        "bits": bits,
        "granularity": granularity,
        "scope": bundle["scope"],
        "qmin": expected_qmin,
        "qmax": expected_qmax,
        "rounding": bundle["rounding"],
        "scale_selection": canonical_saved_scale_selection,
        "source_checkpoint_sha256": bundle["source_checkpoint_sha256"],
    }
    model.eval()
    return model


def activation_contract(model: nn.Module) -> dict:
    quantizers = {}
    for name, module in model.named_modules():
        if isinstance(module, Quan):
            threshold = torch.minimum(
                module.s.detach().abs(), module.s_max.detach().reshape(-1).min().abs()
            )
            quantizers[name] = {
                "threshold": threshold.item(),
                "qmin": int(module.lo),
                "qmax": int(module.hi),
            }
    if len(quantizers) != EXPECTED_ACT_QUANTIZERS:
        raise RuntimeError(
            f"expected {EXPECTED_ACT_QUANTIZERS} activation quantizers, "
            f"found {len(quantizers)}"
        )
    return quantizers


class DeltaLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        realization_steps: int,
        runtime: Optional[Any] = None,
        name: str = "linear",
        input_scale: Optional[Union[float, torch.Tensor]] = None,
    ):
        super().__init__()
        self.linear = linear
        self.realization_steps = realization_steps
        self.runtime = runtime
        self.name = name
        attach_deploy_input_scale_(linear, input_scale)
        # The realized bias b / R is a constant, so precompute it once instead of
        # firing a divide kernel on every t < R call. Profiling put that recompute at
        # 110.7 us/replay across 99 calls, second only to the fused kernels; this
        # removes it while staying bit-identical (same operands, same dtype/device).
        # The t >= R path must keep passing None -- a zero tensor would flip the
        # runtime's has_bias template branch and change which kernel runs.
        if linear.bias is not None:
            self.register_buffer(
                "_realized_bias",
                (linear.bias.detach() / realization_steps).contiguous(),
                persistent=False,
            )
        else:
            self._realized_bias = None
        self.register_buffer("_bias_schedule", None, persistent=False)

    def set_bias_schedule(self, schedule: torch.Tensor) -> None:
        if self.linear.bias is None:
            raise ValueError(f"{self.name} cannot accept a bias schedule")
        expected = (schedule.shape[0], self.linear.out_features)
        if schedule.ndim != 2 or tuple(schedule.shape) != expected:
            raise ValueError(
                f"{self.name} bias schedule must have shape [T,"
                f"{self.linear.out_features}]"
            )
        self._bias_schedule = schedule.to(
            device=self.linear.weight.device,
            dtype=self.linear.weight.dtype,
        )
        self._bias_schedule = self._bias_schedule.contiguous()

    def bias_for_timestep(self, timestep: int) -> Optional[torch.Tensor]:
        if self._bias_schedule is not None:
            if timestep >= self._bias_schedule.shape[0]:
                return None
            return self._bias_schedule[timestep]
        if self._realized_bias is not None and timestep < self.realization_steps:
            return self._realized_bias
        return None

    def forward(self, x_delta: torch.Tensor, timestep: int) -> torch.Tensor:
        bias = self.bias_for_timestep(timestep)
        if self.runtime is not None:
            return self.runtime.linear(
                self.name, self.linear, x_delta, bias, timestep=timestep
            )
        return F.linear(x_delta, self.linear.weight, bias)


class DeltaConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, realization_steps: int):
        super().__init__()
        self.conv = conv
        self.realization_steps = realization_steps
        self._known_zero_outputs: Dict[
            Tuple[Tuple[int, ...], torch.device, torch.dtype, bool], torch.Tensor
        ] = {}
        # Same constant-bias precompute as DeltaLinear; the patch-embed conv only runs
        # at t=0, so this is minor, but it keeps the two Delta modules consistent.
        if conv.bias is not None:
            self.register_buffer(
                "_realized_bias",
                (conv.bias.detach() / realization_steps).contiguous(),
                persistent=False,
            )
        else:
            self._realized_bias = None
        self.register_buffer(
            "_rate_weight",
            (conv.weight.detach() / realization_steps).contiguous(),
            persistent=False,
        )

    def forward(
        self,
        x_delta: torch.Tensor,
        timestep: int,
        *,
        rate_scaled: bool = False,
    ) -> torch.Tensor:
        bias = None
        if self._realized_bias is not None and timestep < self.realization_steps:
            bias = self._realized_bias
        weight = self._rate_weight if rate_scaled else self.conv.weight
        return F.conv2d(
            x_delta,
            weight,
            bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )

    def forward_nonoverlap_tokens(
        self,
        x_delta: torch.Tensor,
        timestep: int,
        *,
        rate_scaled: bool = False,
    ) -> torch.Tensor:
        """Evaluate a non-overlapping patch convolution as one token GEMM."""

        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        if (
            self.conv.padding != (0, 0)
            or self.conv.dilation != (1, 1)
            or self.conv.groups != 1
            or (stride_h, stride_w) != (kernel_h, kernel_w)
            or x_delta.shape[-2] % kernel_h != 0
            or x_delta.shape[-1] % kernel_w != 0
        ):
            raise ValueError(
                "token GEMM requires a non-overlapping, ungrouped patch convolution"
            )
        batch, channels, height, width = x_delta.shape
        output_h = height // kernel_h
        output_w = width // kernel_w
        patches = (
            x_delta.reshape(
                batch,
                channels,
                output_h,
                kernel_h,
                output_w,
                kernel_w,
            )
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, output_h * output_w, -1)
        )
        bias = None
        if self._realized_bias is not None and timestep < self.realization_steps:
            bias = self._realized_bias
        weight = self._rate_weight if rate_scaled else self.conv.weight
        return F.linear(patches, weight.flatten(1), bias)

    def forward_known_zero(
        self, x_delta: torch.Tensor, timestep: int
    ) -> torch.Tensor:
        """Return the exact constant convolution result for a known-zero input."""

        if x_delta.ndim != 4:
            raise ValueError("known-zero convolution input must be NCHW")
        has_bias = (
            self.conv.bias is not None and timestep < self.realization_steps
        )
        key = (tuple(x_delta.shape), x_delta.device, x_delta.dtype, has_bias)
        cached = self._known_zero_outputs.get(key)
        if cached is not None:
            return cached

        height, width = x_delta.shape[-2:]
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        padding_h, padding_w = self.conv.padding
        dilation_h, dilation_w = self.conv.dilation
        output_h = (
            height
            + 2 * padding_h
            - dilation_h * (kernel_h - 1)
            - 1
        ) // stride_h + 1
        output_w = (
            width
            + 2 * padding_w
            - dilation_w * (kernel_w - 1)
            - 1
        ) // stride_w + 1
        shape = (x_delta.shape[0], self.conv.out_channels, output_h, output_w)
        if has_bias:
            assert self._realized_bias is not None
            cached = self._realized_bias.reshape(1, -1, 1, 1).expand(shape)
        else:
            cached = torch.zeros(shape, device=x_delta.device, dtype=x_delta.dtype)
        self._known_zero_outputs[key] = cached
        return cached


class SpikeQuantizer(nn.Module):
    """Checkpoint-configured ST-BIF wrapper around SpikeQuanLayer's SS op."""

    def __init__(
        self,
        quantizer: Quan,
        timesteps: int,
        realization_steps: int,
        runtime: Optional[Any] = None,
        name: str = "spike",
    ):
        super().__init__()
        threshold = activation_threshold(quantizer).item()
        self.neuron = ST_BIFNeuron_SS(
            q_threshold=threshold,
            level=6,
            sym=quantizer.lo < 0,
            need_spike_tracer=True,
            T=timesteps,
            C=1,
            step=realization_steps,
        )
        self.neuron.pos_max.fill_(int(quantizer.hi))
        self.neuron.neg_min.fill_(int(quantizer.lo))
        self.neuron.prefire.zero_()
        quantizer_prefire = getattr(quantizer, "prefire", None)
        if torch.is_tensor(quantizer_prefire):
            if quantizer_prefire.numel() != 1:
                raise ValueError(f"{name} quantizer prefire must be scalar")
            self.neuron.prefire.copy_(quantizer_prefire.detach().reshape(()))
        quantizer_bias = getattr(quantizer, "bias_channel", None)
        if torch.is_tensor(quantizer_bias):
            if quantizer_bias.numel() != self.neuron.bias_channel.numel():
                raise ValueError(f"{name} quantizer bias_channel shape changed")
            self.neuron.bias_channel.copy_(
                quantizer_bias.detach().reshape_as(self.neuron.bias_channel)
            )
        self.neuron.q_threshold.fill_(threshold)
        self.runtime = runtime
        self.name = name
        self.threshold_value = float(threshold)
        self.qmin = int(quantizer.lo)
        self.qmax = int(quantizer.hi)
        self.register_buffer("_current_schedule", None, persistent=False)
        self.register_buffer(
            "_cumulative_current_schedule", None, persistent=False
        )
        self.register_buffer(
            "_normalized_cumulative_current_schedule",
            None,
            persistent=False,
        )
        if self.runtime is not None and bool(
            getattr(self.runtime, "native_stbif_should_fuse", lambda _name: False)(
                self.name
            )
        ):
            self.assert_native_bypass_contract(allow_prefire=False)

    def set_current_schedule(self, schedule: torch.Tensor) -> None:
        if schedule.ndim != 2:
            raise ValueError(f"{self.name} current schedule must have shape [T,C]")
        self._current_schedule = schedule.to(
            device=self.neuron.q_threshold.device,
            dtype=self.neuron.q_threshold.dtype,
        )
        self._current_schedule = self._current_schedule.contiguous()
        self._cumulative_current_schedule = torch.stack(
            [
                self._current_schedule[: timestep + 1].sum(dim=0)
                for timestep in range(self._current_schedule.shape[0])
            ],
            dim=0,
        ).contiguous()
        self._normalized_cumulative_current_schedule = (
            self._cumulative_current_schedule / self.threshold_value
        ).contiguous()

    def current_bias(
        self,
        timestep: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        if (
            self._current_schedule is None
            or timestep >= self._current_schedule.shape[0]
        ):
            return None
        value = self._current_schedule[timestep]
        if device is not None or dtype is not None:
            value = value.to(
                device=value.device if device is None else device,
                dtype=value.dtype if dtype is None else dtype,
            )
        return value

    def cumulative_current_bias(
        self,
        timestep: int,
        *,
        normalized_by: Optional[float] = None,
    ) -> Optional[torch.Tensor]:
        if (
            self._current_schedule is None
            or timestep >= self._current_schedule.shape[0]
        ):
            return None
        if normalized_by is None:
            return self._cumulative_current_schedule[timestep]
        if not math.isclose(
            float(normalized_by),
            self.threshold_value,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"{self.name} only precomputes normalization by its threshold"
            )
        return self._normalized_cumulative_current_schedule[timestep]

    def assert_native_bypass_contract(self, *, allow_prefire: bool) -> None:
        """Synchronously reject neuron semantics absent from native producers."""

        if bool(getattr(spike_quan_ops, "block_sparsity_hard_mask", False)):
            raise ValueError(
                f"native ST-BIF producer for {self.name!r} does not support "
                "block_sparsity_hard_mask"
            )
        bias_channel = self.neuron.bias_channel.detach()
        if bool(torch.count_nonzero(bias_channel).item()):
            raise ValueError(
                f"native ST-BIF producer for {self.name!r} requires zero "
                "bias_channel"
            )
        prefire = float(self.neuron.prefire.detach().reshape(()).item())
        if not allow_prefire and prefire != 0.0:
            raise ValueError(
                f"native AW ST-BIF producer for {self.name!r} requires zero prefire"
            )

    def reset(self) -> None:
        self.neuron.reset()
        if self.runtime is not None and hasattr(
            self.runtime, "reset_native_stbif"
        ):
            self.runtime.reset_native_stbif(self.name)

    def forward(
        self, x_delta: torch.Tensor, timestep: Optional[int] = None
    ) -> torch.Tensor:
        if self._current_schedule is not None:
            if timestep is None:
                raise ValueError(
                    f"{self.name} requires a timestep for bias allocation"
                )
            bias = self.current_bias(
                timestep, device=x_delta.device, dtype=x_delta.dtype
            )
            if bias is not None:
                if bias.numel() != x_delta.shape[-1]:
                    if (
                        x_delta.ndim == 4
                        and bias.numel()
                        == x_delta.shape[1] * x_delta.shape[-1]
                    ):
                        bias = bias.reshape(
                            1, x_delta.shape[1], 1, x_delta.shape[-1]
                        )
                    else:
                        raise ValueError(
                            f"{self.name} cannot broadcast {bias.numel()} "
                            f"allocator channels to {tuple(x_delta.shape)}"
                        )
                x_delta = x_delta + bias
        if self.runtime is not None and bool(
            getattr(self.runtime, "native_stbif_should_fuse", lambda _name: False)(
                self.name
            )
        ):
            return self.runtime.native_stbif_step(
                self.name,
                x_delta,
                threshold=self.threshold_value,
                qmin=self.qmin,
                qmax=self.qmax,
            )
        output_delta = self.neuron(x_delta)
        if self.runtime is not None:
            return self.runtime.spike(
                self.name, output_delta, self.neuron.q_threshold
            )
        return output_delta


class DeltaDyHTQuant(nn.Module):
    """Exact delta of DyHT followed by a checkpoint-configured ST-BIF."""

    def __init__(
        self,
        norm: DyHT,
        quantizer: Quan,
        timesteps: int,
        realization_steps: int,
        runtime: Optional[Any] = None,
        name: str = "norm",
    ):
        super().__init__()
        self.norm = norm
        self.runtime = runtime
        self.name = name
        self.timesteps = int(timesteps)
        self.quantizer = SpikeQuantizer(
            quantizer,
            timesteps=timesteps,
            realization_steps=realization_steps,
            runtime=runtime,
            name=f"{name}.1",
        )
        self.cumulative_input: Optional[torch.Tensor] = None
        self.previous_output: Optional[torch.Tensor] = None
        # Fixed-address residual stream written by the fused producer; kept across
        # reset() on purpose — a CUDA graph capture requires stable addresses and
        # the t=0 producer pass overwrites the contents.
        self._residual_stream: Optional[torch.Tensor] = None
        self.register_buffer(
            "_allocated_current_scale", None, persistent=False
        )
        self.register_buffer(
            "_allocated_current_bias", None, persistent=False
        )
        self.register_buffer("_endpoint_scale", None, persistent=False)
        self.register_buffer("_endpoint_bias", None, persistent=False)
        self._set_endpoint_schedule()

    def _set_endpoint_schedule(
        self,
        dyht_schedule: Optional[torch.Tensor] = None,
        neuron_schedule: Optional[torch.Tensor] = None,
    ) -> None:
        """Canonicalize old and allocated-current checkpoints for S7.

        The old checkpoint is represented by an impulse DyHT-beta current at
        t=0. Learned bias allocation supplies the same two current schedules
        explicitly. Both become one affine endpoint table consumed by the
        identical CUDA recurrence.
        """

        channels = max(
            int(self.norm.alpha.numel()),
            int(self.norm.beta.numel()),
            int(self.norm.gamma.numel()),
        )
        device = self.norm.gamma.device
        dtype = self.norm.gamma.dtype
        alpha = self.norm.alpha.detach().to(device=device, dtype=dtype)
        beta = self.norm.beta.detach().to(device=device, dtype=dtype)
        gamma = self.norm.gamma.detach().to(device=device, dtype=dtype)
        if bool((gamma <= 0).any().item()):
            raise ValueError(f"{self.name} S7 requires positive DyHT gamma")

        if dyht_schedule is None:
            dyht_current = torch.zeros(
                (self.timesteps, channels), device=device, dtype=dtype
            )
            dyht_current[0].fill_(1.0)
            neuron_current = torch.zeros_like(dyht_current)
            source = "implicit_t0_dyht_beta_impulse"
        else:
            if neuron_schedule is None:
                raise ValueError(
                    f"{self.name} requires both DyHT and neuron schedules"
                )
            expected = (dyht_schedule.shape[0], channels)
            if (
                dyht_schedule.ndim != 2
                or tuple(dyht_schedule.shape) != expected
                or tuple(neuron_schedule.shape) != expected
            ):
                raise ValueError(
                    f"{self.name} endpoint schedules must have shape "
                    f"[T,{channels}]"
                )
            if dyht_schedule.shape[0] > self.timesteps:
                raise ValueError(
                    f"{self.name} has {dyht_schedule.shape[0]} allocated steps "
                    f"but the SNN horizon is {self.timesteps}"
                )
            dyht_current = torch.zeros(
                (self.timesteps, channels), device=device, dtype=dtype
            )
            neuron_current = torch.zeros_like(dyht_current)
            active_steps = int(dyht_schedule.shape[0])
            dyht_current[:active_steps].copy_(
                dyht_schedule.detach().to(device=device, dtype=dtype)
            )
            neuron_current[:active_steps].copy_(
                neuron_schedule.detach().to(device=device, dtype=dtype)
            )
            source = "checkpoint_allocated_current"

        threshold = float(self.quantizer.threshold_value)
        clip_capacity = float(gamma.abs().min().item())
        required_capacity = max(
            -self.quantizer.qmin * threshold,
            self.quantizer.qmax * threshold,
        )
        if clip_capacity + 1e-6 < required_capacity:
            raise ValueError(
                f"{self.name} cannot elide DyHT clip: |gamma|={clip_capacity} "
                f"is smaller than the ST-BIF range {required_capacity}"
            )

        scale = alpha * gamma / threshold
        step_bias = dyht_current * (beta * gamma) + neuron_current
        endpoint_bias = 0.5 + step_bias.cumsum(dim=0) / threshold
        self._endpoint_scale = scale.contiguous()
        self._endpoint_bias = endpoint_bias.contiguous()
        self._endpoint_schedule_source = source

    def set_allocated_current_schedule(
        self,
        dyht_schedule: torch.Tensor,
        neuron_schedule: torch.Tensor,
    ) -> None:
        self._set_endpoint_schedule(dyht_schedule, neuron_schedule)
        channels = max(
            int(self.norm.alpha.numel()),
            int(self.norm.beta.numel()),
            int(self.norm.gamma.numel()),
        )
        expected = (dyht_schedule.shape[0], channels)
        if (
            dyht_schedule.ndim != 2
            or tuple(dyht_schedule.shape) != expected
            or tuple(neuron_schedule.shape) != expected
        ):
            raise ValueError(
                f"{self.name} allocated-current schedules must have shape "
                f"[T,{channels}]"
        )
        endpoint_fused = self.runtime is not None and bool(
            getattr(
                self.runtime,
                "native_dyht_endpoint_stbif_should_fuse",
                lambda _name: False,
            )(self.quantizer.name)
        )
        if endpoint_fused:
            # S7 consumes only the endpoint table. Do not retain the legacy
            # allocated-current tensors, which otherwise create unused FP32
            # model buffers and can select the older recurrence.
            self._allocated_current_scale = None
            self._allocated_current_bias = None
            return
        device = self.norm.gamma.device
        native_pack = self.runtime is not None and bool(
            getattr(
                self.runtime,
                "native_stbif_should_fuse",
                lambda _name: False,
            )(self.quantizer.name)
        )
        dtype = torch.float32 if native_pack else self.norm.gamma.dtype
        scale = (
            self.norm.alpha.float() * self.norm.gamma.float()
            if native_pack
            else self.norm.alpha * self.norm.gamma
        ).detach()
        bias = (
            dyht_schedule.to(device=device, dtype=dtype)
            * (
                self.norm.beta.float() * self.norm.gamma.float()
                if native_pack
                else self.norm.beta * self.norm.gamma
            ).detach()
            + neuron_schedule.to(device=device, dtype=dtype)
        )
        self._allocated_current_scale = scale.to(
            device=device, dtype=dtype
        ).contiguous()
        self._allocated_current_bias = bias.contiguous()

    def reset(self) -> None:
        self.cumulative_input = None
        self.previous_output = None
        self.quantizer.reset()

    def forward_residual_mean(
        self,
        residual: torch.Tensor,
        branch: torch.Tensor,
        *,
        timestep: int,
    ) -> torch.Tensor:
        """Run the specialized S7.3 classifier-tail endpoint."""

        if self.runtime is None or getattr(
            self.runtime, "snn_opt_variant", None
        ) not in {"S7.3", "S7.4", "S7.5"}:
            raise RuntimeError(
                "forward_residual_mean is exclusive to S7.3/S7.4/S7.5"
            )
        return self.runtime.native_dyht_endpoint_residual_mean_step(
            self.quantizer.name,
            residual,
            branch,
            scale_over_threshold=self._endpoint_scale,
            endpoint_bias=self._endpoint_bias,
            threshold=self.quantizer.threshold_value,
            qmin=self.quantizer.qmin,
            qmax=self.quantizer.qmax,
            timestep=timestep,
            schedule_source=self._endpoint_schedule_source,
        )

    def forward(
        self,
        x_delta: torch.Tensor,
        branch_delta: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
    ):
        """One DyHT/ST-BIF step; optionally fusing the preceding residual add.

        With ``branch_delta`` the input is the unsummed pair
        (residual stream, branch output). The fused producer forms the sum
        in-kernel — the same single fp32 add the standalone ``at::add``
        performed, so it is bit-exact — and this returns
        ``(spike_output, residual_stream)`` where the stream tensor is a
        persistent fixed-address buffer (CUDA-graph safe). Without
        ``branch_delta`` the behavior and return type are unchanged.
        """
        endpoint_fused = self.runtime is not None and bool(
            getattr(
                self.runtime,
                "native_dyht_endpoint_stbif_should_fuse",
                lambda _name: False,
            )(self.quantizer.name)
        )
        if endpoint_fused:
            if timestep is None:
                raise ValueError(
                    f"{self.name} requires a timestep for the S7 endpoint path"
                )
            if branch_delta is None:
                return self.runtime.native_dyht_endpoint_stbif_step(
                    self.quantizer.name,
                    x_delta,
                    scale_over_threshold=self._endpoint_scale,
                    endpoint_bias=self._endpoint_bias,
                    threshold=self.quantizer.threshold_value,
                    qmin=self.quantizer.qmin,
                    qmax=self.quantizer.qmax,
                    timestep=timestep,
                    schedule_source=self._endpoint_schedule_source,
                )
            if (
                self._residual_stream is None
                or self._residual_stream.shape != x_delta.shape
                or self._residual_stream.device != x_delta.device
                or self._residual_stream.dtype != x_delta.dtype
            ):
                self._residual_stream = torch.empty_like(x_delta)
            token = self.runtime.native_dyht_endpoint_stbif_step(
                self.quantizer.name,
                branch_delta,
                scale_over_threshold=self._endpoint_scale,
                endpoint_bias=self._endpoint_bias,
                threshold=self.quantizer.threshold_value,
                qmin=self.quantizer.qmin,
                qmax=self.quantizer.qmax,
                timestep=timestep,
                schedule_source=self._endpoint_schedule_source,
                residual_in=x_delta,
                residual_out=self._residual_stream,
            )
            return token, self._residual_stream

        if self._allocated_current_scale is not None:
            if timestep is None:
                raise ValueError(
                    f"{self.name} requires a timestep for bias allocation"
                )
            if branch_delta is not None:
                x_delta = x_delta + branch_delta
            bias = (
                None
                if timestep >= self._allocated_current_bias.shape[0]
                else self._allocated_current_bias[timestep]
            )
            current = (
                x_delta.to(dtype=self._allocated_current_scale.dtype)
                * self._allocated_current_scale
            )
            if bias is not None:
                current = current + bias
            result = self.quantizer(current, timestep)
            if branch_delta is not None:
                return result, x_delta
            return result

        fused = self.runtime is not None and bool(
            getattr(
                self.runtime,
                "native_dyht_stbif_should_fuse",
                lambda _name: False,
            )(self.quantizer.name)
        )
        if fused:
            if branch_delta is None:
                return self.runtime.native_dyht_stbif_step(
                    self.quantizer.name,
                    x_delta,
                    alpha=self.norm.alpha,
                    beta=self.norm.beta,
                    gamma=self.norm.gamma,
                    threshold=self.quantizer.threshold_value,
                    qmin=self.quantizer.qmin,
                    qmax=self.quantizer.qmax,
                )
            if (
                self._residual_stream is None
                or self._residual_stream.shape != x_delta.shape
                or self._residual_stream.device != x_delta.device
            ):
                self._residual_stream = torch.empty_like(x_delta)
            token = self.runtime.native_dyht_stbif_step(
                self.quantizer.name,
                branch_delta,
                alpha=self.norm.alpha,
                beta=self.norm.beta,
                gamma=self.norm.gamma,
                threshold=self.quantizer.threshold_value,
                qmin=self.quantizer.qmin,
                qmax=self.quantizer.qmax,
                residual_in=x_delta,
                residual_out=self._residual_stream,
            )
            return token, self._residual_stream
        if branch_delta is not None:
            # Eager fallback keeps the exact op order of the fused kernel:
            # one fp32 add of (residual, branch), then the normal chain.
            x_delta = x_delta + branch_delta
        if self.cumulative_input is None:
            self.cumulative_input = x_delta
        else:
            self.cumulative_input = self.cumulative_input + x_delta
        output = self.norm(self.cumulative_input)
        output_delta = (
            output
            if self.previous_output is None
            else output - self.previous_output
        )
        self.previous_output = output
        result = self.quantizer(output_delta, timestep)
        if branch_delta is not None:
            return result, x_delta
        return result


class SNNLinearAttention(nn.Module):
    def __init__(
        self,
        attention: nn.Module,
        timesteps: int,
        realization_steps: int,
        runtime: Optional[Any] = None,
        name: str = "attention",
        input_scale: Optional[Union[float, torch.Tensor]] = None,
    ):
        super().__init__()
        self.runtime = runtime
        self.name = name
        self.num_heads = attention.h
        self.head_dim = attention.dh
        self.scale = self.head_dim ** -0.5
        self.q_threshold_value = float(
            activation_threshold(attention.quan_q).item()
        )
        self.k_threshold_value = float(
            activation_threshold(attention.quan_k).item()
        )
        self.v_threshold_value = float(
            activation_threshold(attention.quan_v).item()
        )
        self.attention_threshold_value = float(
            activation_threshold(attention.attn_quan).item()
        )
        self._native_aa_ratio_cache: Dict[int, Tuple[int, int]] = {}
        self.qkv = DeltaLinear(
            attention.qkv,
            realization_steps,
            runtime=runtime,
            name=f"{name}.qkv",
            input_scale=input_scale,
        )
        self.proj = DeltaLinear(
            attention.proj,
            realization_steps,
            runtime=runtime,
            name=f"{name}.proj",
            input_scale=activation_threshold(attention.after_attn_quan),
        )
        self.q_quant = SpikeQuantizer(
            attention.quan_q,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.quan_q",
        )
        self.k_quant = SpikeQuantizer(
            attention.quan_k,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.quan_k",
        )
        self.v_quant = SpikeQuantizer(
            attention.quan_v,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.quan_v",
        )
        self.native_qkv_stbif_enabled = bool(
            runtime is not None
            and getattr(runtime, "native_qkv_stbif_enabled", False)
        )
        self.native_w4_qkv_stbif_enabled = bool(
            self.native_qkv_stbif_enabled
            and getattr(runtime, "native_w4_qkv_stbif_enabled", False)
        )
        if self.native_qkv_stbif_enabled:
            for quantizer in (self.q_quant, self.k_quant, self.v_quant):
                quantizer.assert_native_bypass_contract(allow_prefire=True)
            self.native_qkv_thresholds = tuple(
                quantizer.threshold_value
                for quantizer in (self.q_quant, self.k_quant, self.v_quant)
            )
            self.native_qkv_minima = tuple(
                int(quantizer.neuron.neg_min.detach().reshape(()).item())
                for quantizer in (self.q_quant, self.k_quant, self.v_quant)
            )
            self.native_qkv_maxima = tuple(
                int(quantizer.neuron.pos_max.detach().reshape(()).item())
                for quantizer in (self.q_quant, self.k_quant, self.v_quant)
            )
            self.native_qkv_prefire = tuple(
                float(quantizer.neuron.prefire.detach().reshape(()).item())
                for quantizer in (self.q_quant, self.k_quant, self.v_quant)
            )
        self.attn_quant = SpikeQuantizer(
            attention.attn_quan,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.attn_quan",
        )
        if runtime is not None and bool(
            getattr(runtime, "native_aa_enabled", False)
        ):
            self.attn_quant.assert_native_bypass_contract(allow_prefire=False)
            if self.attn_quant.qmin != 0 or self.attn_quant.qmax != 2:
                raise ValueError(
                    f"native AA for {name!r} requires attention tracer bounds [0,2]; "
                    f"got [{self.attn_quant.qmin},{self.attn_quant.qmax}]"
                )
        self.output_quant = SpikeQuantizer(
            attention.after_attn_quan,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.after_attn_quan",
        )
        self.qk_delta = AttentionMulti()
        self.av_delta = AttentionMulti1()
        self.q_sum: Optional[torch.Tensor] = None
        self.k_sum: Optional[torch.Tensor] = None
        self.v_sum: Optional[torch.Tensor] = None
        self.attn_sum: Optional[torch.Tensor] = None

    def reset(self) -> None:
        if self.native_qkv_stbif_enabled:
            self.runtime.reset_native_qkv_stbif(self.name)
        else:
            self.q_quant.reset()
            self.k_quant.reset()
            self.v_quant.reset()
        self.attn_quant.reset()
        self.output_quant.reset()
        self.q_sum = None
        self.k_sum = None
        self.v_sum = None
        self.attn_sum = None
        if self.runtime is not None and hasattr(
            self.runtime, "reset_native_aa"
        ):
            self.runtime.reset_native_aa(self.name)

    def native_aa_score_ratio(self, tokens: int) -> Tuple[int, int]:
        cached = self._native_aa_ratio_cache.get(tokens)
        if cached is not None:
            return cached
        ratio = (
            self.q_threshold_value
            * self.k_threshold_value
            * self.scale
            / (tokens * self.attention_threshold_value)
        )
        fraction = Fraction(ratio).limit_denominator(1_000_000_000)
        if fraction.numerator > 1_000_000_000:
            raise ValueError("native AA score ratio exceeds the int64 contract")
        result = (fraction.numerator, fraction.denominator)
        self._native_aa_ratio_cache[tokens] = result
        return result

    @staticmethod
    def previous_or_zero(
        state: Optional[torch.Tensor], delta: torch.Tensor
    ) -> torch.Tensor:
        return torch.zeros_like(delta) if state is None else state

    def projection_input(self, output_delta: torch.Tensor) -> torch.Tensor:
        if self.runtime is not None and bool(
            getattr(self.runtime, "native_stbif_pack", False)
        ):
            return self.runtime.native_stbif_linear_token(self.proj.name)
        batch, heads, tokens, head_dim = output_delta.shape
        return output_delta.transpose(1, 2).reshape(
            batch, tokens, heads * head_dim
        )

    def forward(
        self,
        x_delta: torch.Tensor,
        timestep: int,
        *,
        defer_projection: bool = False,
    ) -> torch.Tensor:
        batch, tokens, channels = x_delta.shape
        if self.native_qkv_stbif_enabled:
            if self.native_w4_qkv_stbif_enabled and (
                timestep == 0
                or getattr(self.runtime, "s75_fused_qkv_all_steps", False)
            ):
                bias = self.qkv.bias_for_timestep(timestep)
                produced = self.runtime.native_w4_qkv_stbif_step(
                    self.name,
                    self.qkv.name,
                    self.qkv.linear,
                    x_delta,
                    bias,
                    batch=batch,
                    heads=self.num_heads,
                    tokens=tokens,
                    head_dim=self.head_dim,
                    thresholds=self.native_qkv_thresholds,
                    minima=self.native_qkv_minima,
                    maxima=self.native_qkv_maxima,
                    prefire=self.native_qkv_prefire,
                    timestep=timestep,
                )
                qkv_dtype = x_delta.dtype
            else:
                qkv = self.qkv(x_delta, timestep)
                produced = self.runtime.native_qkv_stbif_step(
                    self.name,
                    qkv.contiguous(),
                    batch=batch,
                    heads=self.num_heads,
                    tokens=tokens,
                    head_dim=self.head_dim,
                    thresholds=self.native_qkv_thresholds,
                    minima=self.native_qkv_minima,
                    maxima=self.native_qkv_maxima,
                    prefire=self.native_qkv_prefire,
                    timestep=timestep,
                )
                qkv_dtype = qkv.dtype
            score_scale_num, score_scale_den = self.native_aa_score_ratio(tokens)
            fuse_output_pack = bool(
                getattr(
                    self.runtime,
                    "native_aa_output_pack_should_fuse",
                    lambda _name: False,
                )(self.output_quant.name)
            )
            output_delta = self.runtime.native_aa_codes_step(
                self.name,
                produced.q_codes,
                produced.k_codes,
                produced.v_codes,
                batch=batch,
                heads=self.num_heads,
                # S4 retains the original FP32 AA output workspace/state.
                # S4.3 allocates those floating tensors in FP16 as well.
                output_dtype=(
                    torch.float32
                    if getattr(self.runtime, "snn_opt_variant", None) == "S4"
                    else qkv_dtype
                ),
                q_threshold=self.native_qkv_thresholds[0],
                k_threshold=self.native_qkv_thresholds[1],
                v_threshold=self.native_qkv_thresholds[2],
                attention_threshold=self.attention_threshold_value,
                score_scale_num=score_scale_num,
                score_scale_den=score_scale_den,
                timestep=timestep,
                preupdated_qkv=(
                    produced.cumulative_bundle
                    if (
                        self.runtime.native_aa_mode == "imma"
                        and not getattr(
                            self.runtime, "s10_3_aa_int4_enabled", False
                        )
                    )
                    else None
                ),
                preupdated_qkv_s4=(
                    (
                        produced.cumulative_qk_s4,
                        produced.cumulative_v_s4_t,
                    )
                    if getattr(self.runtime, "s10_3_aa_int4_enabled", False)
                    else None
                ),
                after_attn_name=(
                    self.output_quant.name if fuse_output_pack else None
                ),
                after_attn_threshold=(
                    self.output_quant.threshold_value
                    if fuse_output_pack
                    else None
                ),
                after_attn_qmin=(
                    self.output_quant.qmin if fuse_output_pack else None
                ),
                after_attn_qmax=(
                    self.output_quant.qmax if fuse_output_pack else None
                ),
                attention_bias_prefix=self.attn_quant.cumulative_current_bias(
                    timestep,
                    normalized_by=self.attention_threshold_value,
                ),
                after_attn_bias=self.output_quant.current_bias(timestep),
            )
            if not fuse_output_pack:
                output_delta = self.output_quant(output_delta, timestep)
            output_delta = self.projection_input(output_delta)
            if defer_projection:
                return output_delta
            return self.proj(output_delta, timestep)
        qkv = self.qkv(x_delta, timestep)
        qkv = qkv.reshape(
            batch, tokens, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q_delta, k_delta, v_delta = qkv.unbind(0)
        q_delta = self.q_quant(q_delta, timestep)
        k_delta = self.k_quant(k_delta, timestep)
        v_delta = self.v_quant(v_delta, timestep)

        if self.runtime is not None and bool(
            getattr(self.runtime, "native_aa_enabled", False)
        ):
            score_scale_num, score_scale_den = self.native_aa_score_ratio(tokens)
            output_delta = self.runtime.native_aa_step(
                self.name,
                q_delta,
                k_delta,
                v_delta,
                q_threshold=self.q_threshold_value,
                k_threshold=self.k_threshold_value,
                v_threshold=self.v_threshold_value,
                attention_threshold=self.attention_threshold_value,
                score_scale_num=score_scale_num,
                score_scale_den=score_scale_den,
                timestep=timestep,
            )
            output_delta = self.output_quant(output_delta, timestep)
            output_delta = self.projection_input(output_delta)
            if defer_projection:
                return output_delta
            return self.proj(output_delta, timestep)

        q_previous = self.previous_or_zero(self.q_sum, q_delta)
        k_previous = self.previous_or_zero(self.k_sum, k_delta)
        if self.runtime is None:
            if timestep == 0:
                raw_attn_delta = (q_delta * self.scale) @ k_delta.transpose(
                    -2, -1
                )
            else:
                raw_attn_delta = self.qk_delta(
                    q_delta * self.scale,
                    k_delta,
                    q_previous * self.scale,
                    k_previous,
                )
        else:
            raw_attn_delta = self.runtime.qk(
                f"{self.name}.qk",
                q_delta * self.scale,
                k_delta,
                q_previous * self.scale,
                k_previous,
                timestep=timestep,
            )
        raw_attn_delta = raw_attn_delta / tokens
        attn_delta = self.attn_quant(raw_attn_delta, timestep)

        v_previous = self.previous_or_zero(self.v_sum, v_delta)
        attn_previous = self.previous_or_zero(self.attn_sum, attn_delta)
        if self.runtime is None:
            if timestep == 0:
                output_delta = attn_delta @ v_delta
            else:
                output_delta = self.av_delta(
                    attn_delta, v_delta, attn_previous, v_previous
                )
        else:
            output_delta = self.runtime.av(
                f"{self.name}.av",
                attn_delta,
                v_delta,
                attn_previous,
                v_previous,
                timestep=timestep,
            )
        output_delta = self.output_quant(output_delta, timestep)

        self.q_sum = q_previous + q_delta
        self.k_sum = k_previous + k_delta
        self.v_sum = v_previous + v_delta
        self.attn_sum = attn_previous + attn_delta

        output_delta = self.projection_input(output_delta)
        if defer_projection:
            return output_delta
        return self.proj(output_delta, timestep)


class SNNMlp(nn.Module):
    def __init__(
        self,
        mlp: nn.Module,
        timesteps: int,
        realization_steps: int,
        runtime: Optional[Any] = None,
        name: str = "mlp",
        input_scale: Optional[Union[float, torch.Tensor]] = None,
    ):
        super().__init__()
        self.runtime = runtime
        self.name = name
        self.fc1 = DeltaLinear(
            mlp.fc1,
            realization_steps,
            runtime=runtime,
            name=f"{name}.fc1",
            input_scale=input_scale,
        )
        self.activation_quant = SpikeQuantizer(
            mlp.act[1],
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.act.1",
        )
        self.fc2 = DeltaLinear(
            mlp.fc2[0],
            realization_steps,
            runtime=runtime,
            name=f"{name}.fc2.0",
            input_scale=activation_threshold(mlp.act[1]),
        )

    def reset(self) -> None:
        self.activation_quant.reset()

    def forward_fc2_input(
        self, x_delta: torch.Tensor, timestep: int
    ) -> torch.Tensor:
        """Produce the FC2 input while preserving the fused-FC1 contract."""

        if self.runtime is not None and bool(
            getattr(
                self.runtime,
                "native_w4_fc1_stbif_should_fuse",
                lambda _linear, _producer: False,
            )(self.fc1.name, self.activation_quant.name)
        ):
            bias = self.fc1.bias_for_timestep(timestep)
            hidden_delta = self.runtime.native_w4_fc1_stbif_step(
                self.fc1.name,
                self.fc1.linear,
                x_delta,
                bias,
                timestep=timestep,
                output_name=self.activation_quant.name,
                threshold=self.activation_quant.threshold_value,
                qmin=self.activation_quant.qmin,
                qmax=self.activation_quant.qmax,
            )
            return hidden_delta
        hidden_delta = self.fc1(x_delta, timestep)
        # The following quantizer has qmin=0, so it folds the checkpoint ReLU.
        return self.activation_quant(hidden_delta, timestep)

    def forward(self, x_delta: torch.Tensor, timestep: int) -> torch.Tensor:
        return self.fc2(self.forward_fc2_input(x_delta, timestep), timestep)


@dataclass(frozen=True)
class DeferredFC2Boundary:
    """An FC2 branch consumed by the following block's fused norm1."""

    residual: torch.Tensor
    activation: torch.Tensor
    fc2: DeltaLinear
    timestep: int


class SNNBlock(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        timesteps: int,
        realization_steps: int,
        runtime: Optional[Any] = None,
        name: str = "block",
    ):
        super().__init__()
        self.runtime = runtime
        self.name = name
        self.norm1 = DeltaDyHTQuant(
            block.norm1[0],
            block.norm1[1],
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.norm1",
        )
        self.attention = SNNLinearAttention(
            block.attn,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.attn",
            input_scale=activation_threshold(block.norm1[1]),
        )
        self.norm2 = DeltaDyHTQuant(
            block.norm2[0],
            block.norm2[1],
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.norm2",
        )
        self.mlp = SNNMlp(
            block.mlp,
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{name}.mlp",
            input_scale=activation_threshold(block.norm2[1]),
        )

    def reset(self) -> None:
        self.norm1.reset()
        self.attention.reset()
        self.norm2.reset()
        self.mlp.reset()

    def forward(self, x_delta, timestep: int):
        """x_delta is a tensor, or an unsummed (residual, branch) pair from the
        previous block; the pair's add is fused into this block's norm1 producer.
        Returns an unsummed (residual, mlp_out) pair for the next consumer."""
        if isinstance(x_delta, DeferredFC2Boundary):
            if self.runtime is None or x_delta.timestep != timestep:
                raise RuntimeError(
                    "a deferred FC2 boundary requires the matching S7.5.3 "
                    "runtime timestep"
                )
            fc2_bias = x_delta.fc2.bias_for_timestep(timestep)
            x_delta = self.runtime.native_s753_w4_endpoint_stbif_step(
                x_delta.fc2.name,
                x_delta.fc2.linear,
                x_delta.activation,
                x_delta.residual,
                fc2_bias,
                timestep=timestep,
                output_name=self.norm1.quantizer.name,
                output_consumer=self.attention.qkv.name,
                scale_over_threshold=self.norm1._endpoint_scale,
                endpoint_bias=self.norm1._endpoint_bias,
                threshold=self.norm1.quantizer.threshold_value,
                qmin=self.norm1.quantizer.qmin,
                qmax=self.norm1.quantizer.qmax,
                schedule_source=self.norm1._endpoint_schedule_source,
                boundary_kind="fc2_next_norm1",
            )
            norm1_delta = self.runtime.native_stbif_linear_token(
                self.attention.qkv.name
            )
        elif isinstance(x_delta, tuple):
            residual, branch = x_delta
            norm1_result = self.norm1(
                residual, branch, timestep=timestep
            )
            if isinstance(norm1_result, tuple):
                norm1_delta, x_delta = norm1_result
            else:  # non-fused module returned only the output; sum eagerly
                norm1_delta = norm1_result
                x_delta = residual + branch
        else:
            norm1_delta = self.norm1(x_delta, timestep=timestep)
        fuse_projection_boundary = (
            self.runtime is not None
            and bool(
                getattr(
                    self.runtime,
                    "native_w4_proj_residual_dyht_stbif_should_fuse",
                    lambda _linear, _output, _consumer: False,
                )(
                    self.attention.proj.name,
                    self.norm2.quantizer.name,
                    self.mlp.fc1.name,
                )
            )
        )
        if fuse_projection_boundary:
            projection_input = self.attention(
                norm1_delta,
                timestep,
                defer_projection=True,
            )
            projection_bias = self.attention.proj.bias_for_timestep(timestep)
            if bool(getattr(self.runtime, "s753_fused_endpoints", False)):
                x_delta = self.runtime.native_s753_w4_endpoint_stbif_step(
                    self.attention.proj.name,
                    self.attention.proj.linear,
                    projection_input,
                    x_delta,
                    projection_bias,
                    timestep=timestep,
                    output_name=self.norm2.quantizer.name,
                    output_consumer=self.mlp.fc1.name,
                    scale_over_threshold=self.norm2._endpoint_scale,
                    endpoint_bias=self.norm2._endpoint_bias,
                    threshold=self.norm2.quantizer.threshold_value,
                    qmin=self.norm2.quantizer.qmin,
                    qmax=self.norm2.quantizer.qmax,
                    schedule_source=self.norm2._endpoint_schedule_source,
                    boundary_kind="projection",
                )
            else:
                x_delta = (
                    self.runtime.native_w4_proj_residual_dyht_stbif_step(
                        self.attention.proj.name,
                        self.attention.proj.linear,
                        projection_input,
                        x_delta,
                        projection_bias,
                        timestep=timestep,
                        output_name=self.norm2.quantizer.name,
                        output_consumer=self.mlp.fc1.name,
                        alpha=self.norm2.norm.alpha,
                        beta=self.norm2.norm.beta,
                        gamma=self.norm2.norm.gamma,
                        threshold=self.norm2.quantizer.threshold_value,
                        qmin=self.norm2.quantizer.qmin,
                        qmax=self.norm2.quantizer.qmax,
                    )
                )
            norm2_delta = self.runtime.native_stbif_linear_token(
                self.mlp.fc1.name
            )
        else:
            attention_delta = self.attention(norm1_delta, timestep)
            norm2_result = self.norm2(
                x_delta, attention_delta, timestep=timestep
            )
            if isinstance(norm2_result, tuple):
                norm2_delta, x_delta = norm2_result
            else:
                norm2_delta = norm2_result
                x_delta = x_delta + attention_delta

        fc2_input = self.mlp.forward_fc2_input(norm2_delta, timestep)
        defer_fc2 = self.runtime is not None and bool(
            getattr(
                self.runtime,
                "native_w4_fc2_next_norm1_should_defer",
                lambda _name: False,
            )(self.mlp.fc2.name)
        )
        if defer_fc2:
            return DeferredFC2Boundary(
                residual=x_delta,
                activation=fc2_input,
                fc2=self.mlp.fc2,
                timestep=timestep,
            )
        return x_delta, self.mlp.fc2(fc2_input, timestep)


class SNNQViT(nn.Module):
    def __init__(
        self,
        qann: QViT,
        timesteps: int,
        realization_steps: int,
        encoding: str,
        runtime: Optional[Any] = None,
        name: str = "",
    ):
        super().__init__()
        if timesteps < realization_steps:
            raise ValueError("timesteps must be >= realization_steps")
        self.timesteps = timesteps
        self.realization_steps = realization_steps
        self.encoding = encoding
        self.runtime = runtime
        self.name = name
        prefix = f"{name}." if name else ""
        self.patch_embed = DeltaConv2d(
            qann.patch_embed.proj, realization_steps
        )
        self.image_size = tuple(
            getattr(qann.patch_embed, "image_size", (224, 224))
        )
        self.padded_image_size = tuple(
            getattr(qann.patch_embed, "padded_size", self.image_size)
        )
        self.blocks = nn.ModuleList(
            [
                SNNBlock(
                    block,
                    timesteps,
                    realization_steps,
                    runtime=runtime,
                    name=f"{prefix}blocks.{index}",
                )
                for index, block in enumerate(qann.blocks)
            ]
        )
        self.fc_norm = DeltaDyHTQuant(
            qann.fc_norm[0],
            qann.fc_norm[1],
            timesteps,
            realization_steps,
            runtime=runtime,
            name=f"{prefix}fc_norm",
        )
        self.head = DeltaLinear(
            qann.head,
            realization_steps,
            runtime=runtime,
            name=f"{prefix}head",
            input_scale=activation_threshold(qann.fc_norm[1]),
        )
        self.register_buffer("cls_token", qann.cls_token.detach().clone())
        self.register_buffer("pos_embed", qann.pos_embed.detach().clone())
        self.register_buffer(
            "_rate_cls_token",
            (qann.cls_token.detach() / realization_steps).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "_rate_pos_embed",
            (qann.pos_embed.detach() / realization_steps).contiguous(),
            persistent=False,
        )
        self._known_zero_embedding_deltas: Dict[
            Tuple[int, torch.device, torch.dtype, bool, float], torch.Tensor
        ] = {}
        self._rate_patch_delta: Optional[torch.Tensor] = None
        self._next_stream_timestep = 0
        if (
            self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None)
            in {"S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
        ):
            # S4.3 makes FP16 the model storage and ingress contract. Integer
            # deploy buffers retain their original dtype under Module.half().
            self.half()

    def reset(self) -> None:
        for block in self.blocks:
            block.reset()
        self.fc_norm.reset()
        self._rate_patch_delta = None
        self._next_stream_timestep = 0

    def input_delta(
        self, images: torch.Tensor, zero_images: torch.Tensor, timestep: int
    ) -> torch.Tensor:
        if self.encoding == "analog":
            return images if timestep == 0 else zero_images
        if timestep < self.realization_steps:
            # The rate factor is folded into DeltaConv2d._rate_weight.
            return images
        return zero_images

    def _pad_patch_input(self, images: torch.Tensor) -> torch.Tensor:
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(
                f"expected image size {self.image_size}, got {tuple(images.shape[-2:])}"
            )
        pad_h = self.padded_image_size[0] - self.image_size[0]
        pad_w = self.padded_image_size[1] - self.image_size[1]
        return F.pad(images, (0, pad_w, 0, pad_h)) if pad_h or pad_w else images

    def embedding_factor(self, timestep: int) -> float:
        if self.encoding == "analog":
            return 1.0 if timestep == 0 else 0.0
        return (
            1.0 / self.realization_steps
            if timestep < self.realization_steps
            else 0.0
        )

    def _assemble_embedding_delta(
        self,
        patch_delta: torch.Tensor,
        *,
        batch_size: int,
        factor: float,
    ) -> torch.Tensor:
        if patch_delta.ndim == 4:
            patch_delta = patch_delta.flatten(2).transpose(1, 2)
        elif patch_delta.ndim != 3:
            raise ValueError("patch embedding delta must be NCHW or token-major")
        rate_factor = 1.0 / self.realization_steps
        use_rate_buffers = (
            factor == rate_factor and hasattr(self, "_rate_cls_token")
        )
        if use_rate_buffers:
            cls_delta = self._rate_cls_token.expand(batch_size, -1, -1)
            position_delta = self._rate_pos_embed
        else:
            cls_delta = self.cls_token.expand(batch_size, -1, -1)
            position_delta = self.pos_embed
        if factor != 1.0 and not use_rate_buffers:
            cls_delta = cls_delta * factor
            position_delta = position_delta * factor
        patch_delta = torch.cat((cls_delta, patch_delta), dim=1)
        return patch_delta + position_delta

    def _known_zero_embedding_delta(
        self,
        zero_images: torch.Tensor,
        timestep: int,
    ) -> torch.Tensor:
        factor = self.embedding_factor(timestep)
        has_patch_bias = (
            self.patch_embed.conv.bias is not None
            and timestep < self.realization_steps
        )
        key = (
            zero_images.shape[0],
            zero_images.device,
            zero_images.dtype,
            has_patch_bias,
            factor,
        )
        cached = self._known_zero_embedding_deltas.get(key)
        if cached is not None:
            return cached

        patch_delta = self.patch_embed.forward_known_zero(
            zero_images, timestep
        )
        cached = self._assemble_embedding_delta(
            patch_delta,
            batch_size=zero_images.shape[0],
            factor=factor,
        )
        self._known_zero_embedding_deltas[key] = cached
        return cached

    def forward_step(
        self,
        images: torch.Tensor,
        zero_images: torch.Tensor,
        timestep: int,
        *,
        return_head_input: bool = False,
    ) -> torch.Tensor:
        self._next_stream_timestep = timestep + 1
        images = self._pad_patch_input(images)
        zero_images = self._pad_patch_input(zero_images)
        x_delta = self.input_delta(images, zero_images, timestep)
        if (
            self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None)
            in {"S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
            and x_delta.dtype != torch.float16
        ):
            raise TypeError("S4.3 requires FP16 image and zero-image inputs")
        known_zero_input = (
            (self.encoding == "analog" and timestep > 0)
            or (
                self.encoding != "analog"
                and timestep >= self.realization_steps
            )
        )
        if known_zero_input:
            x_delta = self._known_zero_embedding_delta(
                x_delta, timestep
            )
        else:
            rate_scaled = (
                self.encoding != "analog"
                and timestep < self.realization_steps
            )
            if rate_scaled and timestep > 0:
                if self._rate_patch_delta is None:
                    raise RuntimeError(
                        "rate encoding requires timestep 0 before later steps"
                    )
                x_delta = self._rate_patch_delta
            elif (
                self.runtime is not None
                and getattr(self.runtime, "snn_opt_variant", None)
                in {"S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
            ):
                # cuDNN's batch-1 FP16 16x16/stride-16 convolution is much
                # slower than the FP32 path on Ada. The patches do not overlap,
                # so flattening them and using one FP16 GEMM is algebraically
                # equivalent and lets cuBLAS use Tensor Cores.
                x_delta = self.patch_embed.forward_nonoverlap_tokens(
                    x_delta,
                    timestep,
                    rate_scaled=rate_scaled,
                )
            else:
                x_delta = self.patch_embed(
                    x_delta,
                    timestep,
                    rate_scaled=rate_scaled,
                )
            if rate_scaled and timestep == 0:
                self._rate_patch_delta = x_delta
            x_delta = self._assemble_embedding_delta(
                x_delta,
                batch_size=images.shape[0],
                factor=self.embedding_factor(timestep),
            )
        if (
            self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None) == "S4"
        ):
            # S4 keeps the complete transformer residual/state stream in FP16.
            # Patch embedding remains the explicit FP32 ingress boundary.
            x_delta = x_delta.to(dtype=torch.float16)

        for block in self.blocks:
            x_delta = block(x_delta, timestep)
        if self.runtime is not None and hasattr(
            self.runtime, "finalize_s9_rollback"
        ):
            self.runtime.finalize_s9_rollback()
        if (
            isinstance(x_delta, tuple)
            and self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None) in {"S7.3", "S7.4", "S7.5"}
        ):
            x_delta = self.fc_norm.forward_residual_mean(
                x_delta[0], x_delta[1], timestep=timestep
            )
        else:
            if isinstance(x_delta, tuple):
                # 24 per-block residual adds collapse into this single one.
                x_delta = x_delta[0] + x_delta[1]
            x_delta = x_delta[:, 1:, :].mean(dim=1)
            x_delta = self.fc_norm(x_delta, timestep=timestep)
        if return_head_input:
            if (
                self.runtime is None
                or getattr(self.runtime, "s73_head_accumulation", None)
                != "custom_gemv"
            ):
                raise RuntimeError(
                    "raw classifier features are only exposed to the "
                    "S7.3 custom GEMV experiment"
                )
            return x_delta
        return self.head(x_delta, timestep)

    def forward_stream_step(
        self,
        diff_images: torch.Tensor,
        zero_images: torch.Tensor,
        inject: bool,
    ) -> torch.Tensor:
        """One no-reset streaming timestep (VISTREAM-style DiffEncode).

        ``inject=True`` drives ``diff_images`` (frame_k - frame_{k-1}) through
        the patch embed; ``inject=False`` is a zero-settle step. Bias, cls and
        pos-embed charges were delivered once by the cold-start frame, so every
        module runs at a timestep past the realization window: no bias branch,
        embedding factor zero, and neuron states advance without ever seeing an
        initialize_state overwrite. Charge conservation makes the cumulative
        logits converge to the QANN of the current frame at equilibrium.
        """

        # The native runtime cross-checks the consumer timestep against each
        # producer state's step counter, so streaming must present the true
        # steps-since-reset count (always past the realization window here).
        timestep = self._next_stream_timestep
        if timestep < self.realization_steps:
            raise RuntimeError(
                "forward_stream_step requires a completed cold-start frame "
                f"(got stream timestep {timestep}, need >= "
                f"{self.realization_steps} forward_step calls since reset)"
            )
        self._next_stream_timestep = timestep + 1
        diff_images = self._pad_patch_input(diff_images)
        zero_images = self._pad_patch_input(zero_images)
        if (
            self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None)
            in {"S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
            and (
                diff_images.dtype != torch.float16
                or zero_images.dtype != torch.float16
            )
        ):
            raise TypeError("S4.3 streaming inputs must use FP16")
        if inject:
            if (
                self.runtime is not None
                and getattr(self.runtime, "snn_opt_variant", None)
                in {"S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
            ):
                x_delta = self.patch_embed.forward_nonoverlap_tokens(
                    diff_images, timestep
                )
            else:
                x_delta = self.patch_embed(diff_images, timestep)
            x_delta = self._assemble_embedding_delta(
                x_delta,
                batch_size=diff_images.shape[0],
                factor=0.0,
            )
        else:
            x_delta = self._known_zero_embedding_delta(zero_images, timestep)
        if (
            self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None) == "S4"
        ):
            x_delta = x_delta.to(dtype=torch.float16)
        for block in self.blocks:
            x_delta = block(x_delta, timestep)
        if self.runtime is not None and hasattr(
            self.runtime, "finalize_s9_rollback"
        ):
            self.runtime.finalize_s9_rollback()
        if (
            isinstance(x_delta, tuple)
            and self.runtime is not None
            and getattr(self.runtime, "snn_opt_variant", None) in {"S7.3", "S7.4", "S7.5"}
        ):
            x_delta = self.fc_norm.forward_residual_mean(
                x_delta[0], x_delta[1], timestep=timestep
            )
        else:
            if isinstance(x_delta, tuple):
                x_delta = x_delta[0] + x_delta[1]
            x_delta = x_delta[:, 1:, :].mean(dim=1)
            x_delta = self.fc_norm(x_delta, timestep=timestep)
        return self.head(x_delta, timestep)


def _active_bias_schedule(
    tail: torch.Tensor,
    *,
    total: float,
    timesteps: int,
) -> torch.Tensor:
    """Reconstruct AsyncT's implicit first allocator row and zero-pad it."""

    if tail.ndim != 2 or tail.shape[0] not in (1, 3):
        raise ValueError(
            f"unsupported AsyncT bias allocator shape {tuple(tail.shape)}"
        )
    first = torch.full_like(tail[:1], total) - tail.sum(dim=0, keepdim=True)
    schedule = torch.cat((first, tail), dim=0)
    if schedule.shape[0] > timesteps:
        raise ValueError(
            f"allocator has {schedule.shape[0]} active rows for T={timesteps}"
        )
    if schedule.shape[0] < timesteps:
        schedule = torch.cat(
            (
                schedule,
                torch.zeros(
                    timesteps - schedule.shape[0],
                    schedule.shape[1],
                    dtype=schedule.dtype,
                    device=schedule.device,
                ),
            ),
            dim=0,
        )
    return schedule.contiguous()


def load_asynct_bias_allocation_(
    snn: SNNQViT,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Attach the audited AsyncT T4 bias-allocation contract to a deploy SNN.

    The W4 compact checkpoint remains the weight source. The referenced AsyncT
    checkpoint has the same block Linear weights, but contributes learned
    per-timestep allocations for Linear bias, DyHT beta, and ST-BIF current.
    """

    checkpoint_path = checkpoint_path.resolve()
    checkpoint_hash = sha256_file(checkpoint_path)
    checkpoint_role = ASYNCT_BIASALLOC_CHECKPOINTS.get(checkpoint_hash)
    if checkpoint_role is None:
        raise ValueError(
            "unverified AsyncT bias-allocation checkpoint: "
            f"{checkpoint_hash}"
        )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    state = checkpoint.get("model")
    if not isinstance(state, dict) or len(state) != 905:
        raise ValueError("AsyncT checkpoint must contain exactly 905 model tensors")
    args = checkpoint.get("args")
    expected_args = {
        "model": "vit_base_patch16",
        "time_step": 4,
        "snn_step": 2,
        "level": 6,
        "NormType": "dyht",
        "remove_softmax": True,
        "no_dyht_softmax": True,
        "global_pool": True,
        "weight_quantization_bit": 32,
        "apply_bias_allocation_forward": True,
    }
    mismatches = {
        name: (getattr(args, name, None), expected)
        for name, expected in expected_args.items()
        if getattr(args, name, None) != expected
    }
    if mismatches:
        raise ValueError(
            f"AsyncT bias-allocation argument contract differs: {mismatches}"
        )
    if snn.realization_steps != 2 or snn.timesteps < 4:
        raise ValueError("AsyncT allocator requires realization_steps=2 and T>=4")

    allocator_keys = {
        key for key in state if key.endswith(".biasAllocator")
    }
    if len(allocator_keys) != 183:
        raise ValueError(
            f"expected 183 bias allocators, found {len(allocator_keys)}"
        )
    consumed: set[str] = set()

    def allocator(key: str, *, total: float) -> torch.Tensor:
        try:
            tail = state[key]
        except KeyError as error:
            raise KeyError(f"missing AsyncT allocator {key!r}") from error
        if not torch.is_tensor(tail):
            raise TypeError(f"AsyncT allocator {key!r} is not a tensor")
        consumed.add(key)
        return _active_bias_schedule(
            tail.detach(), total=total, timesteps=snn.timesteps
        )

    def linear_schedule(module: DeltaLinear, key: str) -> torch.Tensor:
        coefficients = allocator(key, total=1.0)
        if module.linear.bias is None:
            raise ValueError(f"{module.name} unexpectedly has no bias")
        if coefficients.shape[1] != module.linear.out_features:
            raise ValueError(f"{key} channel count differs from {module.name}")
        return coefficients * module.linear.bias.detach().cpu()

    for index, block in enumerate(snn.blocks):
        prefix = f"blocks.{index}"

        for norm_name, norm in (
            ("norm1", block.norm1),
            ("norm2", block.norm2),
        ):
            dyht = allocator(
                f"{prefix}.{norm_name}.0.biasAllocator", total=1.0
            )
            neuron = allocator(
                f"{prefix}.{norm_name}.1.biasAllocator", total=0.0
            )
            norm.set_allocated_current_schedule(dyht, neuron)

        q_schedule = allocator(
            f"{prefix}.attn.q_IF.biasAllocator", total=0.0
        )
        k_schedule = allocator(
            f"{prefix}.attn.k_IF.biasAllocator", total=0.0
        )
        v_schedule = allocator(
            f"{prefix}.attn.v_IF.biasAllocator", total=0.0
        )
        qkv_schedule = linear_schedule(
            block.attention.qkv,
            f"{prefix}.attn.qkv.biasAllocator",
        )
        qkv_schedule = qkv_schedule + torch.cat(
            (q_schedule, k_schedule, v_schedule), dim=1
        )
        block.attention.qkv.set_bias_schedule(qkv_schedule)
        block.attention.proj.set_bias_schedule(
            linear_schedule(
                block.attention.proj,
                f"{prefix}.attn.proj.biasAllocator",
            )
        )

        block.attention.attn_quant.set_current_schedule(
            allocator(
                f"{prefix}.attn.attn_IF.biasAllocator", total=0.0
            )
        )
        block.attention.output_quant.set_current_schedule(
            allocator(
                f"{prefix}.attn.after_attn_IF.biasAllocator", total=0.0
            )
        )

        activation_schedule = allocator(
            f"{prefix}.mlp.act.1.biasAllocator", total=0.0
        )
        fc1_schedule = linear_schedule(
            block.mlp.fc1,
            f"{prefix}.mlp.fc1.biasAllocator",
        )
        block.mlp.fc1.set_bias_schedule(
            fc1_schedule + activation_schedule
        )
        block.mlp.fc2.set_bias_schedule(
            linear_schedule(
                block.mlp.fc2,
                f"{prefix}.mlp.fc2.0.biasAllocator",
            )
        )

        feature_key = f"{prefix}.attn.feature_IF.biasAllocator"
        feature = allocator(feature_key, total=0.0)
        if bool(torch.count_nonzero(feature).item()):
            raise ValueError(
                f"unused AsyncT feature_IF allocator {feature_key!r} is nonzero"
            )

    fc_norm_dyht = allocator("fc_norm.0.biasAllocator", total=1.0)
    fc_norm_neuron = allocator("fc_norm.1.biasAllocator", total=0.0)
    snn.fc_norm.set_allocated_current_schedule(
        fc_norm_dyht, fc_norm_neuron
    )
    snn.head.set_bias_schedule(
        linear_schedule(snn.head, "head.biasAllocator")
    )

    unconsumed = sorted(allocator_keys - consumed)
    if unconsumed:
        raise RuntimeError(
            f"unmapped AsyncT bias allocators: {unconsumed[:8]}"
        )
    snn.encoding = "rate"
    if snn.runtime is not None:
        # Both audited checkpoints share the existing S7 FP16 AA/FC1 kernels.
        # Schedules were cast once when attached; no graph-time dtype bridge is
        # permitted by this deployment contract.
        snn.runtime.asynct_bias_allocation_fp32_aa = False
        snn.runtime.asynct_bias_allocation_fp32_fc1 = False
    contract = {
        "checkpoint": str(checkpoint_path),
        "sha256": checkpoint_hash,
        "checkpoint_role": checkpoint_role,
        "strict_model_tensors": len(state),
        "bias_allocators": len(consumed),
        "active_timesteps": 4,
        "realization_steps": 2,
        "encoding": "rate",
        "dyht_semantics": "allocated_current",
        "aa_recurrent_state": "float16",
        "fc1_recurrent_state": "float16",
        "dyht_endpoint_tables": "float16",
        "attention_bias_prefix": "precomputed_float16",
        "rate_encoding": "precomputed_float16",
        "fc1_bias_cache": "per_timestep",
        "linear_neuron_folding": ["qkv", "fc1"],
        "unused_zero_allocator": "feature_IF",
    }
    snn.asynct_bias_allocation_contract = contract
    if snn.runtime is not None:
        snn.runtime.metadata["asynct_bias_allocation"] = contract
    return contract


def stratified_class_counts(
    num_classes: int, limit: int, seed: int
) -> List[int]:
    base, remainder = divmod(limit, num_classes)
    class_order = list(range(num_classes))
    if remainder:
        random.Random(seed ^ 0x5EEDC1A5).shuffle(class_order)
    extra_classes = set(class_order[:remainder])
    return [
        base + (1 if class_id in extra_classes else 0)
        for class_id in range(num_classes)
    ]


def build_dataset(data_path: Path, limit: int, seed: int):
    transform = transforms.Compose(
        [
            transforms.Resize(248, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    # A deliberately incomplete ImageNet benchmark may still preserve the
    # canonical 1000-class directory layout so classifier targets do not get
    # renumbered.  Require an explicit marker before accepting empty classes;
    # normal/full ImageNet evaluations retain the strict validation.
    allow_empty = (data_path / ".allow_empty_imagenet_classes").is_file()
    dataset = datasets.ImageFolder(
        str(data_path), transform=transform, allow_empty=allow_empty
    )
    if len(dataset.classes) != 1000:
        raise ValueError(
            f"expected 1000 ImageNet classes, found {len(dataset.classes)}"
        )
    if limit <= 0 or limit >= len(dataset):
        return dataset, list(range(len(dataset)))

    by_class: Dict[int, List[int]] = defaultdict(list)
    for index, target in enumerate(dataset.targets):
        by_class[int(target)].append(index)
    rng = random.Random(seed)
    for indices in by_class.values():
        rng.shuffle(indices)
    selected = []
    if allow_empty:
        # Distribute a partial-set limit over classes that actually have an
        # image while retaining their canonical 1000-way target IDs.
        available_classes = sorted(by_class)
        counts = stratified_class_counts(len(available_classes), limit, seed)
        for class_id, count in zip(available_classes, counts):
            selected.extend(by_class[class_id][:count])
    else:
        counts = stratified_class_counts(len(dataset.classes), limit, seed)
        for class_id, count in enumerate(counts):
            selected.extend(by_class[class_id][:count])
    rng.shuffle(selected)
    if len(selected) != limit:
        raise RuntimeError(
            f"stratified selection requested {limit} samples, got {len(selected)}"
        )
    return Subset(dataset, selected), selected


def shard_dataset(dataset, selected_indices, num_shards: int, shard_index: int):
    if num_shards == 1:
        return dataset, selected_indices
    local_positions = list(range(shard_index, len(dataset), num_shards))
    local_indices = selected_indices[shard_index::num_shards]
    if len(local_positions) != len(local_indices):
        raise RuntimeError("dataset shard positions and source indices diverged")
    return Subset(dataset, local_positions), local_indices


def make_loader(
    dataset,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=False,
    )


def correct_counts(logits: torch.Tensor, target: torch.Tensor) -> Tuple[int, int]:
    predictions = logits.topk(5, dim=1).indices
    matches = predictions.eq(target[:, None])
    return int(matches[:, :1].any(dim=1).sum()), int(matches.any(dim=1).sum())


@torch.inference_mode()
def evaluate_qann(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    label: str,
) -> dict:
    model.eval()
    correct1 = 0
    correct5 = 0
    samples = 0
    started = time.perf_counter()
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(images)
        batch_correct1, batch_correct5 = correct_counts(logits, target)
        correct1 += batch_correct1
        correct5 += batch_correct5
        samples += target.numel()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    result = {
        "label": label,
        "samples": samples,
        "correct1": correct1,
        "correct5": correct5,
        "top1": 100.0 * correct1 / samples,
        "top5": 100.0 * correct5 / samples,
        "elapsed_s": elapsed,
        "images_per_s": samples / elapsed,
    }
    print(
        f"RESULT {label}: top1={result['top1']:.3f}% "
        f"top5={result['top5']:.3f}% samples={samples} elapsed={elapsed:.2f}s",
        flush=True,
    )
    return result


@torch.inference_mode()
def evaluate_snn(
    snn: SNNQViT,
    qann: QViT,
    loader: DataLoader,
    device: torch.device,
    equivalence_batches: int,
) -> Tuple[List[dict], dict]:
    snn.eval()
    qann.eval()
    correct1 = [0] * snn.timesteps
    correct5 = [0] * snn.timesteps
    samples = 0
    max_abs_diff = 0.0
    abs_diff_sum = 0.0
    diff_elements = 0
    agreement = 0
    agreement_samples = 0
    started = time.perf_counter()

    for batch_index, (images, target) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        zero_images = torch.zeros_like(images)
        snn.reset()
        accumulated_logits = torch.zeros(
            (images.shape[0], 1000), device=device, dtype=images.dtype
        )
        for timestep in range(snn.timesteps):
            accumulated_logits = accumulated_logits + snn.forward_step(
                images, zero_images, timestep
            )
            batch_correct1, batch_correct5 = correct_counts(
                accumulated_logits, target
            )
            correct1[timestep] += batch_correct1
            correct5[timestep] += batch_correct5

        if batch_index < equivalence_batches:
            qann_logits = qann(images)
            difference = accumulated_logits - qann_logits
            max_abs_diff = max(max_abs_diff, difference.abs().max().item())
            abs_diff_sum += difference.abs().sum().item()
            diff_elements += difference.numel()
            agreement += int(
                accumulated_logits.argmax(dim=1)
                .eq(qann_logits.argmax(dim=1))
                .sum()
            )
            agreement_samples += images.shape[0]
        samples += target.numel()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    rows = []
    for timestep in range(snn.timesteps):
        row = {
            "timestep": timestep + 1,
            "samples": samples,
            "correct1": correct1[timestep],
            "correct5": correct5[timestep],
            "top1": 100.0 * correct1[timestep] / samples,
            "top5": 100.0 * correct5[timestep] / samples,
        }
        rows.append(row)
        print(
            f"SNN t={timestep + 1}: top1={row['top1']:.3f}% "
            f"top5={row['top5']:.3f}%",
            flush=True,
        )
    equivalence = {
        "batches": min(equivalence_batches, len(loader)),
        "samples": agreement_samples,
        "top1_agreement_correct": agreement,
        "logit_elements": diff_elements,
        "absolute_logit_error_sum": abs_diff_sum,
        "max_abs_logit_diff": max_abs_diff,
        "mean_abs_logit_diff": (
            abs_diff_sum / diff_elements if diff_elements else None
        ),
        "top1_agreement": (
            100.0 * agreement / agreement_samples if agreement_samples else None
        ),
        "eval_elapsed_s": elapsed,
        "wall_images_per_s_including_metrics_and_equivalence": samples / elapsed,
    }
    return rows, equivalence


@torch.inference_mode()
def benchmark_snn_latency(
    snn: SNNQViT,
    sample_images: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> Tuple[List[dict], dict, List[dict]]:
    if device.type != "cuda":
        raise ValueError("CUDA events are required for per-timestep latency")
    snn.eval()
    zero_images = torch.zeros_like(sample_images)
    stream = torch.cuda.current_stream(device)

    for _ in range(warmup):
        snn.reset()
        accumulated_logits = torch.zeros(
            (sample_images.shape[0], 1000),
            device=device,
            dtype=sample_images.dtype,
        )
        for timestep in range(snn.timesteps):
            accumulated_logits.add_(
                snn.forward_step(sample_images, zero_images, timestep)
            )
    torch.cuda.synchronize(device)

    samples_by_timestep = [[] for _ in range(snn.timesteps)]
    cumulative_samples = [[] for _ in range(snn.timesteps)]
    raw_rows = []
    for repeat in range(repeats):
        snn.reset()
        accumulated_logits = torch.zeros(
            (sample_images.shape[0], 1000),
            device=device,
            dtype=sample_images.dtype,
        )
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(snn.timesteps)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(snn.timesteps)]
        for timestep in range(snn.timesteps):
            starts[timestep].record(stream)
            accumulated_logits.add_(
                snn.forward_step(sample_images, zero_images, timestep)
            )
            ends[timestep].record(stream)
        torch.cuda.synchronize(device)
        elapsed = [
            starts[timestep].elapsed_time(ends[timestep])
            for timestep in range(snn.timesteps)
        ]
        cumulative = 0.0
        for timestep, value in enumerate(elapsed):
            samples_by_timestep[timestep].append(value)
            cumulative += value
            cumulative_samples[timestep].append(cumulative)
            raw_rows.append(
                {
                    "repeat": repeat,
                    "timestep": timestep + 1,
                    "step_ms": value,
                    "cumulative_ms": cumulative,
                }
            )

    rows = []
    for timestep, values in enumerate(samples_by_timestep):
        row = {
            "timestep": timestep + 1,
            "samples": len(values),
            "batch_size": sample_images.shape[0],
            "median_ms": statistics.median(values),
            "mean_ms": statistics.fmean(values),
            "min_ms": min(values),
            "p05_ms": percentile(values, 0.05),
            "p95_ms": percentile(values, 0.95),
            "max_ms": max(values),
            "cumulative_median_ms": statistics.median(
                cumulative_samples[timestep]
            ),
        }
        rows.append(row)
        print(
            f"LATENCY t={timestep + 1}: median={row['median_ms']:.3f}ms "
            f"p95={row['p95_ms']:.3f}ms "
            f"cumulative={row['cumulative_median_ms']:.3f}ms",
            flush=True,
        )
    summary = {
        "batch_size": sample_images.shape[0],
        "warmup_sequences": warmup,
        "measured_sequences": repeats,
        "first_timestep_median_ms": rows[0]["median_ms"],
        "all_timesteps_cumulative_median_ms": rows[-1][
            "cumulative_median_ms"
        ],
        "measurement": "CUDA event: forward_step plus cumulative logit add",
        "excludes": "topk, early-stop policy, host launch overhead",
    }
    return rows, summary, raw_rows


@torch.inference_mode()
def benchmark_qann_latency(
    model: nn.Module,
    sample_images: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
    weight_bits: Optional[int] = None,
) -> Tuple[dict, List[dict]]:
    model.eval()
    stream = torch.cuda.current_stream(device)
    for _ in range(warmup):
        model(sample_images)
    torch.cuda.synchronize(device)
    values = []
    for repeat in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        model(sample_images)
        end.record(stream)
        end.synchronize()
        values.append({"repeat": repeat, "latency_ms": start.elapsed_time(end)})
    samples = [row["latency_ms"] for row in values]
    summary = {
        "label": (
            f"dequantized W{weight_bits} QANN PyTorch reference"
            if weight_bits is not None
            else "dequantized QANN PyTorch reference"
        ),
        "batch_size": sample_images.shape[0],
        "warmup_forwards": warmup,
        "measured_forwards": repeats,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "p05_ms": percentile(samples, 0.05),
        "p95_ms": percentile(samples, 0.95),
        "max_ms": max(samples),
        "measurement": "CUDA event: model forward to logits",
        "excludes": "topk and host launch overhead",
    }
    print(
        f"QANN LATENCY: median={summary['median_ms']:.3f}ms "
        f"p95={summary['p95_ms']:.3f}ms",
        flush=True,
    )
    return summary, values


def environment_manifest(device: torch.device) -> dict:
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_runtime": torch.version.cuda,
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "device": str(device),
        "st_bif_single_step_backend": (
            f"{spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.__module__}."
            f"{spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.__name__}"
        ),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["gpu"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": props.total_memory,
        }
    return result


def main() -> None:
    args = parse_args()
    if args.weight_granularity == "legacy_tensor":
        args.weight_granularity = "legacy_lsq_init_proxy"
    weight_quantization_bounds(args.weight_bits)
    if args.timesteps <= 0:
        raise ValueError("timesteps must be positive")
    if args.realization_steps <= 0:
        raise ValueError("realization-steps must be positive")
    if args.timesteps < args.realization_steps:
        raise ValueError("timesteps must be >= realization-steps")
    if args.limit < 0:
        raise ValueError("limit cannot be negative")
    if args.num_shards <= 0:
        raise ValueError("num-shards must be positive")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    if args.latency_warmup < 0 or args.latency_repeats <= 0:
        raise ValueError("latency-warmup must be nonnegative and repeats positive")
    if args.latency_batch_size <= 0:
        raise ValueError("latency-batch-size must be positive")
    if args.equivalence_batches < 0:
        raise ValueError("equivalence-batches cannot be negative")
    if not 0.0 <= args.min_final_agreement <= 100.0:
        raise ValueError("min-final-agreement must be in [0, 100]")
    if (
        args.save_quantized_checkpoint or args.save_weight_bundle
    ) and not args.verify_sha256:
        raise ValueError("quantized checkpoint export requires SHA256 verification")

    checkpoint_path = Path(args.ckpt).resolve()
    data_path = Path(args.data).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not data_path.is_dir():
        raise FileNotFoundError(data_path)

    run_name = (
        f"{time.strftime('%Y%m%d-%H%M%S')}-w{args.weight_bits}-"
        f"{args.weight_scope}-{args.weight_granularity}"
    )
    if args.num_shards > 1:
        run_name += f"-shard{args.shard_index:02d}of{args.num_shards:02d}"
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (REPO_DIR / "results" / "snn_eval" / run_name).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)

    checkpoint_hash = sha256_file(checkpoint_path) if args.verify_sha256 else None
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    contract = checkpoint_contract(checkpoint, checkpoint_hash)
    model = load_qann(checkpoint)
    del checkpoint

    dataset, selected_indices = build_dataset(data_path, args.limit, args.seed)
    global_samples = len(dataset)
    global_selected_indices_sha256 = hashlib.sha256(
        ",".join(str(index) for index in selected_indices).encode("ascii")
    ).hexdigest()
    dataset, selected_indices = shard_dataset(
        dataset, selected_indices, args.num_shards, args.shard_index
    )
    qann_loader = make_loader(
        dataset, args.qann_batch_size, args.workers, device
    )
    snn_loader = make_loader(dataset, args.batch_size, args.workers, device)

    manifest = {
        "run_name": run_name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "checkpoint": contract,
        "dataset": {
            "path": str(data_path),
            "samples": len(dataset),
            "global_samples": global_samples,
            "selection": "full" if args.limit <= 0 else "stratified",
            "seed": args.seed,
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
            "global_selected_indices_sha256": global_selected_indices_sha256,
            "selected_indices_sha256": hashlib.sha256(
                ",".join(str(index) for index in selected_indices).encode("ascii")
            ).hexdigest(),
            "transform": "Resize(248,bicubic)->CenterCrop(224)->Normalize(0.5,0.5)",
        },
        "conversion": {
            "weight_bits": args.weight_bits,
            "weight_granularity": args.weight_granularity,
            "weight_scope": args.weight_scope,
            "weight_precision": (
                f"W{args.weight_bits} Transformer blocks + FP32 patch/head"
                if args.weight_scope == "block"
                else f"W{args.weight_bits} all Conv/Linear"
            ),
            "timesteps": args.timesteps,
            "realization_steps": args.realization_steps,
            "encoding": args.encoding,
            "activation_ranges": "sym[-2,2],asym[0,2]",
            "readout": "cumulative_delta_logits",
            "attention": "AttentionMulti/AttentionMulti1, divide_by_tokens",
            "temporal_schedule": (
                "reference schedule; affine bias split over realization_steps, "
                "analog image/cls/position injected at t0"
            ),
            "legacy_temporal_schedule_reproduction": False,
            "backend": (
                "dense PyTorch Linear/Conv/matmul reference; "
                "no standalone BGEMM binding"
            ),
        },
        "environment": environment_manifest(device),
    }
    json_dump(output_dir / "manifest.json", manifest)

    summary = {"manifest": manifest, "results": {}}
    if not args.skip_fp:
        model.to(device)
        summary["results"]["qann_fp"] = evaluate_qann(
            model, qann_loader, device, "QANN-FP-weight"
        )
        model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    weight_report, weight_bundle = quantize_weights_(
        model,
        bits=args.weight_bits,
        granularity=args.weight_granularity,
        scope=args.weight_scope,
        keep_bundle=(
            args.save_quantized_checkpoint or args.save_weight_bundle
        ),
    )
    json_dump(output_dir / "weight_quantization.json", weight_report)
    activations = activation_contract(model)
    json_dump(output_dir / "activation_quantization.json", activations)
    if weight_bundle is not None:
        weight_bundle = finalize_quantized_checkpoint(
            model,
            weight_bundle,
            checkpoint_hash,
            contract,
            activations,
            weight_report,
        )
        checkpoint_name = (
            f"quantized_checkpoint_w{args.weight_bits}_{args.weight_scope}_"
            f"{args.weight_granularity}"
        )
        if args.weight_scope == "block":
            checkpoint_name += "_fp32_io"
        torch.save(weight_bundle, output_dir / f"{checkpoint_name}.pt")

    model.to(device)
    if not args.skip_qann:
        summary["results"]["qann_quantized"] = evaluate_qann(
            model,
            qann_loader,
            device,
            f"QANN-W{args.weight_bits}-{args.weight_scope}-{args.weight_granularity}",
        )

    snn = SNNQViT(
        model,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding=args.encoding,
    ).to(device)
    snn.eval()

    if not args.skip_snn_accuracy:
        accuracy_rows, equivalence = evaluate_snn(
            snn,
            model,
            snn_loader,
            device,
            args.equivalence_batches,
        )
        csv_dump(
            output_dir / "accuracy_per_timestep.csv",
            accuracy_rows,
            ("timestep", "samples", "correct1", "correct5", "top1", "top5"),
        )
        summary["results"]["snn_accuracy"] = accuracy_rows
        summary["results"]["equivalence"] = equivalence
        agreement = equivalence["top1_agreement"]
        if (
            agreement is not None
            and args.min_final_agreement > 0
            and agreement < args.min_final_agreement
        ):
            raise RuntimeError(
                f"final SNN/QANN agreement {agreement:.3f}% is below "
                f"the required {args.min_final_agreement:.3f}%"
            )

    if not args.skip_latency:
        latency_dataset, _ = build_dataset(
            data_path, args.latency_batch_size, args.seed + 1
        )
        latency_loader = make_loader(
            latency_dataset,
            args.latency_batch_size,
            min(args.workers, 2),
            device,
        )
        sample_images, _ = next(iter(latency_loader))
        sample_images = sample_images.to(device, non_blocking=True)
        latency_rows, latency_summary, latency_raw_rows = benchmark_snn_latency(
            snn,
            sample_images,
            device,
            args.latency_warmup,
            args.latency_repeats,
        )
        csv_dump(
            output_dir / "latency_snn_raw.csv",
            latency_raw_rows,
            ("repeat", "timestep", "step_ms", "cumulative_ms"),
        )
        qann_latency, qann_latency_raw = benchmark_qann_latency(
            model,
            sample_images,
            device,
            args.latency_warmup,
            args.latency_repeats,
            args.weight_bits,
        )
        csv_dump(
            output_dir / "latency_qann_raw.csv",
            qann_latency_raw,
            ("repeat", "latency_ms"),
        )
        csv_dump(
            output_dir / "latency_per_timestep.csv",
            latency_rows,
            (
                "timestep",
                "samples",
                "batch_size",
                "median_ms",
                "mean_ms",
                "min_ms",
                "p05_ms",
                "p95_ms",
                "max_ms",
                "cumulative_median_ms",
            ),
        )
        summary["results"]["snn_latency"] = latency_summary
        summary["results"]["qann_latency"] = qann_latency

    summary["weight_quantization"] = {
        key: value for key, value in weight_report.items() if key != "modules"
    }
    json_dump(output_dir / "summary.json", summary)
    print(f"ARTIFACT_DIR {output_dir}", flush=True)


if __name__ == "__main__":
    main()
