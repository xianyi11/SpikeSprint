#!/usr/bin/env python
"""Validate LoCC and profile terminal-only temporal folding on a real checkpoint.

This diagnostic intentionally separates three contracts:

1. local ST-BIF charge conservation, which must hold after every update;
2. equilibrium decoding, which is checked only after a zero-spike drain wave;
3. FP32 whole-network equivalence, which can fail at a strict quantizer boundary
   even when the first two mathematical contracts hold.

The temporal-folding rows describe an exact integer-code candidate for a future
endpoint executor.  They do not claim that folding preserves the existing T1-T8
trajectory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Subset


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import deploy_runtime  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402


SCHEMA_VERSION = 1
DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
FOLD_BLOCK_SHAPES = ((128, 512), (16, 256))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantized-checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--data", default="/data/ImageNet/val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--images", type=int, default=1)
    parser.add_argument("--source-index", action="append", type=int, default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--max-terminal-waves", type=int, default=320)
    parser.add_argument(
        "--schedules",
        nargs="+",
        choices=("analog", "rate"),
        default=("analog", "rate"),
    )
    parser.add_argument(
        "--output-dir",
        default="results/locc_validation/w4-source33896",
    )
    args = parser.parse_args(argv)
    if args.images <= 0:
        parser.error("--images must be positive")
    if args.timesteps < args.realization_steps:
        parser.error("--timesteps must be >= --realization-steps")
    if args.max_terminal_waves < args.timesteps:
        parser.error("--max-terminal-waves must be >= --timesteps")
    if len(set(args.schedules)) != len(args.schedules):
        parser.error("--schedules must not contain duplicates")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _scalar_zero(reference: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros((), device=reference.device, dtype=dtype)


def _block_occupancy(
    codes: torch.Tensor, block_rows: int, block_columns: int
) -> tuple[torch.Tensor, int]:
    columns = int(codes.shape[-1])
    rows = codes.numel() // columns
    padded_rows = math.ceil(rows / block_rows) * block_rows
    padded_columns = math.ceil(columns / block_columns) * block_columns
    occupied = codes.detach().reshape(rows, columns).ne(0)
    occupied = F.pad(
        occupied,
        (0, padded_columns - columns, 0, padded_rows - rows),
        value=False,
    )
    active = occupied.reshape(
        padded_rows // block_rows,
        block_rows,
        padded_columns // block_columns,
        block_columns,
    ).any(dim=(1, 3))
    return active.count_nonzero(), active.numel()


def _magnitude_bits(value: int) -> int:
    return 0 if value <= 0 else value.bit_length()


@dataclass
class FoldAccumulator:
    linear: torch.nn.Linear
    scale: float
    cumulative_codes: torch.Tensor
    streamed_nonzero: torch.Tensor
    streamed_l1: torch.Tensor
    a2_violations: torch.Tensor
    reconstruction_max: torch.Tensor
    streamed_active_tiles: dict[str, torch.Tensor]
    streamed_tiles: dict[str, int]
    calls: int = 0


class TemporalFoldRuntime(deploy_runtime.DeployRuntime):
    """Dense runtime that accumulates exact activation codes across waves."""

    def __init__(self) -> None:
        super().__init__("snn_dense")
        self.accumulators: dict[str, FoldAccumulator] = {}

    def reset_sample(self) -> None:
        self.accumulators = {}

    def linear(self, name, linear, x_delta, bias, timestep=None):
        result = super().linear(name, linear, x_delta, bias, timestep=timestep)
        scale = getattr(linear, "_deploy_input_scale_value", None)
        if scale is None:
            raise RuntimeError(f"{name!r} lacks the discrete input scale contract")

        normalized = x_delta.detach() / float(scale)
        codes = torch.round(normalized).to(torch.int16)
        accumulator = self.accumulators.get(name)
        if accumulator is None:
            streamed_active_tiles = {
                f"{rows}x{columns}": _scalar_zero(codes, torch.int64)
                for rows, columns in FOLD_BLOCK_SHAPES
            }
            accumulator = FoldAccumulator(
                linear=linear,
                scale=float(scale),
                cumulative_codes=torch.zeros_like(codes, dtype=torch.int16),
                streamed_nonzero=_scalar_zero(codes, torch.int64),
                streamed_l1=_scalar_zero(codes, torch.int64),
                a2_violations=_scalar_zero(codes, torch.int64),
                reconstruction_max=_scalar_zero(codes, torch.float32),
                streamed_active_tiles=streamed_active_tiles,
                streamed_tiles={key: 0 for key in streamed_active_tiles},
            )
            self.accumulators[name] = accumulator
        elif accumulator.cumulative_codes.shape != codes.shape:
            raise RuntimeError(f"{name!r} activation shape changed within one sample")

        accumulator.cumulative_codes.add_(codes)
        accumulator.streamed_nonzero.add_(codes.count_nonzero())
        accumulator.streamed_l1.add_(codes.abs().to(torch.int64).sum())
        accumulator.a2_violations.add_((codes.abs() > 1).count_nonzero())
        reconstruction_error = (
            x_delta.detach() - codes.to(x_delta.dtype) * float(scale)
        ).abs().max()
        accumulator.reconstruction_max.copy_(
            torch.maximum(accumulator.reconstruction_max, reconstruction_error.float())
        )
        for block_rows, block_columns in FOLD_BLOCK_SHAPES:
            key = f"{block_rows}x{block_columns}"
            active, total = _block_occupancy(codes, block_rows, block_columns)
            accumulator.streamed_active_tiles[key].add_(active)
            accumulator.streamed_tiles[key] += total
        accumulator.calls += 1
        return result

    def snapshot(
        self,
        *,
        sample_position: int,
        source_index: int,
        schedule: str,
        horizon: str,
    ) -> list[dict]:
        rows = []
        for name, accumulator in sorted(self.accumulators.items()):
            codes = accumulator.cumulative_codes
            streamed_nonzero = int(accumulator.streamed_nonzero.item())
            streamed_l1 = int(accumulator.streamed_l1.item())
            net_nonzero = int(codes.count_nonzero().item())
            net_l1 = int(codes.abs().to(torch.int64).sum().item())
            positive_max = int(codes.clamp_min(0).max().item())
            negative_max = int((-codes.clamp_max(0)).max().item())
            activation_planes = _magnitude_bits(positive_max) + _magnitude_bits(
                negative_max
            )
            weight_bits = getattr(
                accumulator.linear, "_deploy_weight_bits_value", None
            )
            row = {
                "sample_position": sample_position,
                "source_index": source_index,
                "schedule": schedule,
                "horizon": horizon,
                "operator": name,
                "shape": "x".join(str(value) for value in codes.shape),
                "calls": accumulator.calls,
                "scale": accumulator.scale,
                "streamed_nonzero_events": streamed_nonzero,
                "streamed_l1_units": streamed_l1,
                "folded_nonzero_coordinates": net_nonzero,
                "folded_l1_units": net_l1,
                "opposite_sign_cancellation_fraction": (
                    1.0 - net_l1 / streamed_l1 if streamed_l1 else 0.0
                ),
                "coordinate_compaction_fraction": (
                    1.0 - net_nonzero / streamed_nonzero
                    if streamed_nonzero
                    else 0.0
                ),
                "endpoint_code_min": int(codes.min().item()),
                "endpoint_code_max": int(codes.max().item()),
                "positive_magnitude_bits": _magnitude_bits(positive_max),
                "negative_magnitude_bits": _magnitude_bits(negative_max),
                "endpoint_activation_planes": activation_planes,
                "a2_contract_violations": int(
                    accumulator.a2_violations.item()
                ),
                "code_reconstruction_max_abs_error": float(
                    accumulator.reconstruction_max.item()
                ),
                "weight_bits": weight_bits,
                "streamed_bmma_plane_pairs": (
                    accumulator.calls * 2 * weight_bits
                    if weight_bits is not None
                    else None
                ),
                "folded_bmma_plane_pairs": (
                    activation_planes * weight_bits
                    if weight_bits is not None
                    else None
                ),
            }
            for block_rows, block_columns in FOLD_BLOCK_SHAPES:
                key = f"{block_rows}x{block_columns}"
                net_active, net_total = _block_occupancy(
                    codes, block_rows, block_columns
                )
                streamed_active = int(
                    accumulator.streamed_active_tiles[key].item()
                )
                streamed_total = accumulator.streamed_tiles[key]
                row[f"streamed_active_tiles_{key}"] = streamed_active
                row[f"streamed_tiles_{key}"] = streamed_total
                row[f"streamed_empty_tile_fraction_{key}"] = (
                    1.0 - streamed_active / streamed_total
                )
                row[f"folded_active_tiles_{key}"] = int(net_active.item())
                row[f"folded_tiles_{key}"] = net_total
                row[f"folded_empty_tile_fraction_{key}"] = (
                    1.0 - int(net_active.item()) / net_total
                )
            rows.append(row)
        return rows


@dataclass
class QuantAccumulator:
    module: evaluation.SpikeQuantizer
    cumulative_input: torch.Tensor
    calls: int
    a2_violations: torch.Tensor
    output_reconstruction_max: torch.Tensor


class LoCCTracker:
    """Forward hooks for real ST-BIF conservation and terminal decoding."""

    def __init__(self, snn: evaluation.SNNQViT) -> None:
        self.modules = {
            name: module
            for name, module in snn.named_modules()
            if isinstance(module, evaluation.SpikeQuantizer)
        }
        if len(self.modules) != evaluation.EXPECTED_ACT_QUANTIZERS:
            raise RuntimeError(
                f"expected {evaluation.EXPECTED_ACT_QUANTIZERS} SpikeQuantizers, "
                f"found {len(self.modules)}"
            )
        self.accumulators: dict[str, QuantAccumulator] = {}
        self.step_events: torch.Tensor | None = None
        self.handles = []
        for name, module in self.modules.items():
            self.handles.append(
                module.register_forward_pre_hook(
                    lambda current, inputs, key=name: self._pre_hook(
                        key, current, inputs
                    )
                )
            )
            self.handles.append(
                module.register_forward_hook(
                    lambda current, inputs, output, key=name: self._post_hook(
                        key, current, output
                    )
                )
            )

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def reset_sample(self) -> None:
        self.accumulators = {}
        self.step_events = None

    def begin_step(self, reference: torch.Tensor) -> None:
        self.step_events = _scalar_zero(reference, torch.int64)

    def end_step(self) -> int:
        if self.step_events is None:
            raise RuntimeError("LoCC step was not initialized")
        return int(self.step_events.item())

    def _pre_hook(self, name, module, inputs) -> None:
        input_delta = inputs[0].detach()
        normalized = input_delta / module.threshold_value
        accumulator = self.accumulators.get(name)
        if accumulator is None:
            accumulator = QuantAccumulator(
                module=module,
                cumulative_input=torch.zeros_like(normalized),
                calls=0,
                a2_violations=_scalar_zero(normalized, torch.int64),
                output_reconstruction_max=_scalar_zero(
                    normalized, torch.float32
                ),
            )
            self.accumulators[name] = accumulator
        elif accumulator.cumulative_input.shape != normalized.shape:
            raise RuntimeError(f"{name!r} quantizer shape changed within one sample")
        accumulator.cumulative_input.add_(normalized)
        accumulator.calls += 1

    def _post_hook(self, name, module, output) -> None:
        if self.step_events is None:
            raise RuntimeError("LoCC step was not initialized")
        accumulator = self.accumulators[name]
        normalized = output.detach() / module.threshold_value
        codes = torch.round(normalized)
        accumulator.a2_violations.add_((codes.abs() > 1).count_nonzero())
        error = (normalized - codes).abs().max().float()
        accumulator.output_reconstruction_max.copy_(
            torch.maximum(accumulator.output_reconstruction_max, error)
        )
        self.step_events.add_(codes.count_nonzero())

    def snapshot(
        self,
        *,
        sample_position: int,
        source_index: int,
        schedule: str,
        horizon: str,
    ) -> list[dict]:
        rows = []
        for name, accumulator in sorted(self.accumulators.items()):
            module = accumulator.module
            neuron = module.neuron
            cumulative = accumulator.cumulative_input
            voltage = neuron.v_state.view_as(cumulative)
            tracer = neuron.t_state.view_as(cumulative)
            initial_voltage = 0.5 + float(neuron.prefire.item())
            residual = (
                voltage
                + tracer
                - initial_voltage
                - cumulative
            )
            conserved_scale = torch.maximum(
                (initial_voltage + cumulative).abs().max(),
                (voltage + tracer).abs().max(),
            ).clamp_min(1.0)
            locc_tolerance = (
                64.0 * torch.finfo(cumulative.dtype).eps * conserved_scale
            )
            target = torch.floor(initial_voltage + cumulative).clamp(
                module.qmin, module.qmax
            )
            positive_pending = (voltage >= 1.0) & (tracer < module.qmax)
            negative_pending = (voltage < 0.0) & (tracer > module.qmin)
            pending = positive_pending | negative_pending
            rows.append(
                {
                    "sample_position": sample_position,
                    "source_index": source_index,
                    "schedule": schedule,
                    "horizon": horizon,
                    "quantizer": name,
                    "shape": "x".join(str(value) for value in cumulative.shape),
                    "elements": cumulative.numel(),
                    "calls": accumulator.calls,
                    "threshold": module.threshold_value,
                    "qmin": module.qmin,
                    "qmax": module.qmax,
                    "locc_residual_max_abs": float(residual.abs().max().item()),
                    "locc_fp_error_bound": float(locc_tolerance.item()),
                    "locc_within_fp_error_bound": bool(
                        (residual.abs().max() <= locc_tolerance).item()
                    ),
                    "terminal_decoder_mismatches": int(
                        tracer.ne(target).count_nonzero().item()
                    ),
                    "terminal_decoder_l1_distance": float(
                        (tracer - target).abs().sum().item()
                    ),
                    "pending_positive": int(
                        positive_pending.count_nonzero().item()
                    ),
                    "pending_negative": int(
                        negative_pending.count_nonzero().item()
                    ),
                    "silent": not bool(pending.any().item()),
                    "a2_contract_violations": int(
                        accumulator.a2_violations.item()
                    ),
                    "output_code_max_abs_error": float(
                        accumulator.output_reconstruction_max.item()
                    ),
                }
            )
        return rows


@dataclass
class QANNActivation:
    input_value: torch.Tensor
    output_codes: torch.Tensor
    threshold: float


class QANNActivationTracker:
    """Capture static QANN quantizer endpoints for SNN terminal comparison."""

    def __init__(self, qann: torch.nn.Module) -> None:
        self.modules = {
            name: module
            for name, module in qann.named_modules()
            if isinstance(module, evaluation.Quan)
        }
        if len(self.modules) != evaluation.EXPECTED_ACT_QUANTIZERS:
            raise RuntimeError(
                f"expected {evaluation.EXPECTED_ACT_QUANTIZERS} QANN quantizers, "
                f"found {len(self.modules)}"
            )
        self.records: dict[str, QANNActivation] = {}
        self.handles = []
        for name, module in self.modules.items():
            self.handles.append(
                module.register_forward_hook(
                    lambda current, inputs, output, key=name: self._hook(
                        key, current, inputs, output
                    )
                )
            )

    def reset_sample(self) -> None:
        self.records = {}

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _hook(self, name, module, inputs, output) -> None:
        threshold = float(evaluation.activation_threshold(module).item())
        output_codes = torch.round(output.detach() / threshold).to(torch.int8)
        self.records[name] = QANNActivation(
            input_value=inputs[0].detach().clone(),
            output_codes=output_codes,
            threshold=threshold,
        )

    def compare_terminal(
        self,
        snn_tracker: LoCCTracker,
        *,
        sample_position: int,
        source_index: int,
        schedule: str,
    ) -> list[dict]:
        qann_names = list(self.modules)
        snn_names = list(snn_tracker.modules)
        if len(qann_names) != len(snn_names):
            raise RuntimeError("QANN/SNN quantizer counts changed")
        rows = []
        for order, (qann_name, snn_name) in enumerate(
            zip(qann_names, snn_names)
        ):
            record = self.records.get(qann_name)
            accumulator = snn_tracker.accumulators.get(snn_name)
            if record is None or accumulator is None:
                raise RuntimeError(
                    f"missing QANN/SNN activation record at order {order}"
                )
            module = accumulator.module
            snn_codes = module.neuron.t_state.view_as(
                accumulator.cumulative_input
            )
            qann_codes = record.output_codes
            if qann_codes.shape != snn_codes.shape:
                raise RuntimeError(
                    f"QANN/SNN activation shape mismatch at {qann_name!r}"
                )
            mismatch = qann_codes.ne(snn_codes)
            mismatch_count = int(mismatch.count_nonzero().item())
            row = {
                "sample_position": sample_position,
                "source_index": source_index,
                "schedule": schedule,
                "order": order,
                "qann_quantizer": qann_name,
                "snn_quantizer": snn_name,
                "shape": "x".join(str(value) for value in qann_codes.shape),
                "threshold": record.threshold,
                "mismatch_elements": mismatch_count,
                "max_abs_code_diff": int(
                    (
                        qann_codes.to(torch.int16)
                        - snn_codes.to(torch.int16)
                    )
                    .abs()
                    .max()
                    .item()
                ),
            }
            if mismatch_count:
                flat_index = int(
                    mismatch.reshape(-1).nonzero(as_tuple=False)[0].item()
                )
                index = tuple(
                    int(value)
                    for value in torch.unravel_index(
                        torch.tensor(flat_index, device=mismatch.device),
                        mismatch.shape,
                    )
                )
                qann_input = float(record.input_value[index].item())
                snn_normalized = float(
                    accumulator.cumulative_input[index].item()
                )
                initial_voltage = 0.5 + float(
                    module.neuron.prefire.item()
                )
                threshold_tensor = record.input_value.new_tensor(
                    record.threshold
                )
                qann_floor_argument = float(
                    (
                        record.input_value[index] / threshold_tensor + 0.5
                    ).item()
                )
                snn_physical_input = float(
                    (
                        accumulator.cumulative_input[index]
                        * threshold_tensor
                    ).item()
                )
                row.update(
                    {
                        "first_mismatch_flat_index": flat_index,
                        "first_mismatch_index": "x".join(
                            str(value) for value in index
                        ),
                        "first_qann_code": int(qann_codes[index].item()),
                        "first_snn_code": int(snn_codes[index].item()),
                        "first_qann_input": qann_input,
                        "first_snn_cumulative_input": snn_physical_input,
                        "first_physical_input_diff": (
                            snn_physical_input - qann_input
                        ),
                        "first_qann_floor_argument": qann_floor_argument,
                        "first_snn_floor_argument": (
                            snn_normalized + initial_voltage
                        ),
                    }
                )
            rows.append(row)
        return rows


def _select_dataset(args, device: torch.device):
    if args.source_index:
        full_dataset, _ = evaluation.build_dataset(Path(args.data), 0, args.seed)
        for index in args.source_index:
            if index < 0 or index >= len(full_dataset):
                raise ValueError(f"source index outside dataset: {index}")
        dataset = Subset(full_dataset, args.source_index)
        selected_indices = list(args.source_index)
    else:
        dataset, selected_indices = evaluation.build_dataset(
            Path(args.data), args.images, args.seed
        )
    loader = evaluation.make_loader(
        dataset, batch_size=1, workers=args.workers, device=device
    )
    return dataset, selected_indices, loader


def _aggregate_quantizer_checks(rows: Sequence[dict], horizon: str) -> dict:
    selected = [row for row in rows if row["horizon"] == horizon]
    return {
        "rows": len(selected),
        "max_locc_residual": max(
            row["locc_residual_max_abs"] for row in selected
        ),
        "locc_fp_bound_violations": sum(
            not row["locc_within_fp_error_bound"] for row in selected
        ),
        "terminal_decoder_mismatches": sum(
            row["terminal_decoder_mismatches"] for row in selected
        ),
        "terminal_decoder_l1_distance": sum(
            row["terminal_decoder_l1_distance"] for row in selected
        ),
        "non_silent_quantizers": sum(not row["silent"] for row in selected),
        "a2_contract_violations": sum(
            row["a2_contract_violations"] for row in selected
        ),
        "max_output_code_error": max(
            row["output_code_max_abs_error"] for row in selected
        ),
    }


def _aggregate_fold(rows: Sequence[dict], horizon: str) -> dict:
    selected = [
        row
        for row in rows
        if row["horizon"] == horizon and row["weight_bits"] is not None
    ]
    streamed_events = sum(row["streamed_nonzero_events"] for row in selected)
    streamed_l1 = sum(row["streamed_l1_units"] for row in selected)
    folded_nonzero = sum(row["folded_nonzero_coordinates"] for row in selected)
    folded_l1 = sum(row["folded_l1_units"] for row in selected)
    streamed_pairs = sum(row["streamed_bmma_plane_pairs"] for row in selected)
    folded_pairs = sum(row["folded_bmma_plane_pairs"] for row in selected)
    result = {
        "operators": len(selected),
        "streamed_nonzero_events": streamed_events,
        "streamed_l1_units": streamed_l1,
        "folded_nonzero_coordinates": folded_nonzero,
        "folded_l1_units": folded_l1,
        "opposite_sign_cancellation_fraction": (
            1.0 - folded_l1 / streamed_l1 if streamed_l1 else 0.0
        ),
        "coordinate_compaction_fraction": (
            1.0 - folded_nonzero / streamed_events if streamed_events else 0.0
        ),
        "streamed_bmma_plane_pairs": streamed_pairs,
        "folded_bmma_plane_pairs": folded_pairs,
        "bmma_plane_pair_reduction": (
            1.0 - folded_pairs / streamed_pairs if streamed_pairs else 0.0
        ),
        "a2_contract_violations": sum(
            row["a2_contract_violations"] for row in selected
        ),
        "max_code_reconstruction_error": max(
            row["code_reconstruction_max_abs_error"] for row in selected
        ),
    }
    for block_rows, block_columns in FOLD_BLOCK_SHAPES:
        key = f"{block_rows}x{block_columns}"
        streamed_active = sum(
            row[f"streamed_active_tiles_{key}"] for row in selected
        )
        streamed_total = sum(
            row[f"streamed_tiles_{key}"] for row in selected
        )
        folded_active = sum(
            row[f"folded_active_tiles_{key}"] for row in selected
        )
        folded_total = sum(row[f"folded_tiles_{key}"] for row in selected)
        result[f"streamed_empty_tile_fraction_{key}"] = (
            1.0 - streamed_active / streamed_total
        )
        result[f"folded_empty_tile_fraction_{key}"] = (
            1.0 - folded_active / folded_total
        )
    return result


@torch.inference_mode()
def run(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("real-checkpoint LoCC validation requires CUDA")
    checkpoint_path = Path(args.quantized_checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qann = evaluation.load_quantized_checkpoint(checkpoint_path).to(device).eval()
    runtime = TemporalFoldRuntime()
    snn = evaluation.SNNQViT(
        qann=qann,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding=args.schedules[0],
        runtime=runtime,
    ).to(device).eval()
    tracker = LoCCTracker(snn)
    qann_tracker = QANNActivationTracker(qann)
    dataset, selected_indices, loader = _select_dataset(args, device)

    quantizer_rows: list[dict] = []
    qann_equivalence_rows: list[dict] = []
    fold_rows: list[dict] = []
    sample_rows: list[dict] = []
    schedule_outputs: dict[tuple[int, str], torch.Tensor] = {}
    try:
        for sample_position, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            source_index = int(selected_indices[sample_position])
            qann_tracker.reset_sample()
            qann_logits = qann(images)
            qann_prediction = int(qann_logits.argmax(dim=1).item())
            zero_images = torch.zeros_like(images)

            for schedule in args.schedules:
                snn.encoding = schedule
                snn.reset()
                runtime.reset_sample()
                tracker.reset_sample()
                accumulated_logits = torch.zeros_like(qann_logits)
                t8_logits = None
                t8_events = None
                terminal_wave = None

                for timestep in range(args.max_terminal_waves):
                    tracker.begin_step(images)
                    logits_delta = snn.forward_step(
                        images, zero_images, timestep
                    )
                    accumulated_logits.add_(logits_delta)
                    events = tracker.end_step()
                    wave = timestep + 1
                    if wave == args.timesteps:
                        t8_logits = accumulated_logits.clone()
                        t8_events = events
                        quantizer_rows.extend(
                            tracker.snapshot(
                                sample_position=sample_position,
                                source_index=source_index,
                                schedule=schedule,
                                horizon=f"t{args.timesteps}",
                            )
                        )
                        fold_rows.extend(
                            runtime.snapshot(
                                sample_position=sample_position,
                                source_index=source_index,
                                schedule=schedule,
                                horizon=f"t{args.timesteps}",
                            )
                        )
                    if wave >= args.timesteps and events == 0:
                        terminal_wave = wave
                        break

                if terminal_wave is None:
                    raise RuntimeError(
                        f"{schedule} schedule did not quiesce within "
                        f"{args.max_terminal_waves} waves"
                    )
                if t8_logits is None or t8_events is None:
                    raise RuntimeError("T horizon snapshot was not reached")

                quantizer_rows.extend(
                    tracker.snapshot(
                        sample_position=sample_position,
                        source_index=source_index,
                        schedule=schedule,
                        horizon="terminal",
                    )
                )
                qann_equivalence_rows.extend(
                    qann_tracker.compare_terminal(
                        tracker,
                        sample_position=sample_position,
                        source_index=source_index,
                        schedule=schedule,
                    )
                )
                fold_rows.extend(
                    runtime.snapshot(
                        sample_position=sample_position,
                        source_index=source_index,
                        schedule=schedule,
                        horizon="terminal",
                    )
                )
                terminal_difference = accumulated_logits - qann_logits
                t8_difference = t8_logits - qann_logits
                terminal_prediction = int(
                    accumulated_logits.argmax(dim=1).item()
                )
                t8_prediction = int(t8_logits.argmax(dim=1).item())
                schedule_outputs[(sample_position, schedule)] = (
                    accumulated_logits.detach().cpu()
                )
                sample_rows.append(
                    {
                        "sample_position": sample_position,
                        "source_index": source_index,
                        "target": int(targets.item()),
                        "schedule": schedule,
                        "t8_wave_events": t8_events,
                        "terminal_wave": terminal_wave,
                        "qann_prediction": qann_prediction,
                        "t8_prediction": t8_prediction,
                        "terminal_prediction": terminal_prediction,
                        "qann_correct": qann_prediction == int(targets.item()),
                        "t8_correct": t8_prediction == int(targets.item()),
                        "terminal_correct": terminal_prediction
                        == int(targets.item()),
                        "t8_qann_max_abs_logit_diff": float(
                            t8_difference.abs().max().item()
                        ),
                        "t8_qann_mean_abs_logit_diff": float(
                            t8_difference.abs().mean().item()
                        ),
                        "terminal_qann_max_abs_logit_diff": float(
                            terminal_difference.abs().max().item()
                        ),
                        "terminal_qann_mean_abs_logit_diff": float(
                            terminal_difference.abs().mean().item()
                        ),
                        "terminal_qann_bit_exact": bool(
                            accumulated_logits.equal(qann_logits)
                        ),
                        "terminal_qann_prediction_agreement": (
                            terminal_prediction == qann_prediction
                        ),
                    }
                )
                print(
                    f"LOCC sample={sample_position} index={source_index} "
                    f"schedule={schedule} terminal_wave={terminal_wave} "
                    f"qann_pred={qann_prediction} terminal_pred={terminal_prediction} "
                    f"max_diff={terminal_difference.abs().max().item():.9g}",
                    flush=True,
                )
    finally:
        tracker.close()
        qann_tracker.close()

    schedule_comparisons = []
    if "analog" in args.schedules and "rate" in args.schedules:
        for sample_position, source_index in enumerate(selected_indices):
            analog = schedule_outputs[(sample_position, "analog")]
            rate = schedule_outputs[(sample_position, "rate")]
            difference = analog - rate
            schedule_comparisons.append(
                {
                    "sample_position": sample_position,
                    "source_index": int(source_index),
                    "max_abs_logit_diff": float(difference.abs().max().item()),
                    "mean_abs_logit_diff": float(difference.abs().mean().item()),
                    "bit_exact": bool(analog.equal(rate)),
                    "prediction_agreement": int(analog.argmax(dim=1).item())
                    == int(rate.argmax(dim=1).item()),
                }
            )

    write_csv(output_dir / "quantizer_locc.csv", quantizer_rows)
    write_csv(
        output_dir / "qann_terminal_equivalence.csv",
        qann_equivalence_rows,
    )
    write_csv(output_dir / "temporal_fold.csv", fold_rows)
    write_csv(output_dir / "samples.csv", sample_rows)
    if schedule_comparisons:
        write_csv(
            output_dir / "schedule_comparisons.csv", schedule_comparisons
        )

    t_horizon = f"t{args.timesteps}"
    t_checks = _aggregate_quantizer_checks(quantizer_rows, t_horizon)
    terminal_checks = _aggregate_quantizer_checks(
        quantizer_rows, "terminal"
    )
    t_fold = _aggregate_fold(fold_rows, t_horizon)
    terminal_fold = _aggregate_fold(fold_rows, "terminal")
    mismatching_equivalence_rows = [
        row
        for row in qann_equivalence_rows
        if row["mismatch_elements"]
    ]
    first_qann_divergence = (
        min(
            mismatching_equivalence_rows,
            key=lambda row: (row["sample_position"], row["schedule"], row["order"]),
        )
        if mismatching_equivalence_rows
        else None
    )
    max_schedule_diff = (
        max(row["max_abs_logit_diff"] for row in schedule_comparisons)
        if schedule_comparisons
        else None
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": {
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": sha256_file(checkpoint_path),
                "metadata": getattr(qann, "_deploy_checkpoint_metadata", None),
            },
            "dataset": {
                "path": str(Path(args.data).resolve()),
                "samples": len(dataset),
                "source_indices": [int(value) for value in selected_indices],
                "source_indices_sha256": hashlib.sha256(
                    json.dumps(
                        [int(value) for value in selected_indices],
                        separators=(",", ":"),
                    ).encode("ascii")
                ).hexdigest(),
            },
            "conversion": {
                "timesteps": args.timesteps,
                "realization_steps": args.realization_steps,
                "schedules": list(args.schedules),
                "max_terminal_waves": args.max_terminal_waves,
                "activation_contract": "A2 {-1,0,+1} per wave",
                "terminal_contract": (
                    "drain until one complete zero-spike wave; terminal only"
                ),
                "temporal_fold_contract": (
                    "sum integer A2 codes between terminal barriers; does not "
                    "preserve intermediate timestep outputs"
                ),
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "device": str(device),
                "gpu": torch.cuda.get_device_name(device),
                "tf32": False,
                "st_bif_single_step_backend": (
                    f"{evaluation.spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.__module__}."
                    f"{evaluation.spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.__name__}"
                ),
            },
        },
        "checks": {
            t_horizon: t_checks,
            "terminal": terminal_checks,
            "local_locc_pass": (
                terminal_checks["locc_fp_bound_violations"] == 0
            ),
            "terminal_decoder_pass": (
                terminal_checks["terminal_decoder_mismatches"] == 0
            ),
            "terminal_quiescence_pass": (
                terminal_checks["non_silent_quantizers"] == 0
            ),
            "a2_contract_pass": (
                terminal_checks["a2_contract_violations"] == 0
            ),
            "whole_network_qann_bit_exact": all(
                row["terminal_qann_bit_exact"] for row in sample_rows
            ),
            "whole_network_qann_prediction_agreement": all(
                row["terminal_qann_prediction_agreement"]
                for row in sample_rows
            ),
            "qann_terminal_mismatching_quantizers": len(
                mismatching_equivalence_rows
            ),
            "qann_terminal_unique_mismatching_quantizers": len(
                {
                    row["qann_quantizer"]
                    for row in mismatching_equivalence_rows
                }
            ),
            "qann_terminal_mismatch_elements": sum(
                row["mismatch_elements"]
                for row in mismatching_equivalence_rows
            ),
            "first_qann_terminal_divergence": first_qann_divergence,
            "schedule_bit_exact": (
                all(row["bit_exact"] for row in schedule_comparisons)
                if schedule_comparisons
                else None
            ),
            "schedule_prediction_agreement": (
                all(row["prediction_agreement"] for row in schedule_comparisons)
                if schedule_comparisons
                else None
            ),
            "max_schedule_logit_diff": max_schedule_diff,
            "accuracy_preserving_reordering_release_eligible": False,
            "release_blocker": (
                "FP32 operation reordering is not a canonical bit-exact charge "
                "contract; require fixed-point/integer endpoint gates before "
                "deploying terminal folding"
            ),
        },
        "temporal_fold_profile": {
            t_horizon: t_fold,
            "terminal": terminal_fold,
            "interpretation": (
                "plane-pair counts are logical W4 bitplane work estimates, not "
                "measured wall time; only exactly zero folded tiles are skipped"
            ),
        },
        "samples": sample_rows,
        "schedule_comparisons": schedule_comparisons,
        "files": {
            "quantizer_locc": "quantizer_locc.csv",
            "qann_terminal_equivalence": "qann_terminal_equivalence.csv",
            "temporal_fold": "temporal_fold.csv",
            "samples": "samples.csv",
            "schedule_comparisons": (
                "schedule_comparisons.csv" if schedule_comparisons else None
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"ARTIFACT_DIR {output_dir}", flush=True)
    return output_dir


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
