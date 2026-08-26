#!/usr/bin/env python
"""Profile exact SNN delta sparsity at deploy-relevant granularities.

This is an untimed diagnostic. It deliberately synchronizes while counting
activity and must never be inserted into the latency hot path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import deploy_runtime  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402


PROFILE_SCHEMA_VERSION = 1
AW_BLOCKS = ((128, 512), (16, 256), (16, 64), (1, 32))
COUNT_FIELDS = (
    "elements",
    "positive",
    "negative",
    "nonzero",
    "rows",
    "zero_rows",
    "matrix_blocks_16x16",
    "empty_matrix_blocks_16x16",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quantized-checkpoint",
        default=(
            "results/snn_eval/w5-block-pc-quantized-checkpoint/"
            "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
        ),
    )
    parser.add_argument("--data", default="/data/ImageNet/val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--images", type=int, default=10)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--output-dir", default="results/sparsity_profile/w5a2-stratified10-t8"
    )
    args = parser.parse_args(argv)
    if args.images <= 0:
        parser.error("--images must be positive")
    if args.timesteps < args.realization_steps:
        parser.error("--timesteps must be >= --realization-steps")
    return args


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _int(value: torch.Tensor) -> int:
    return int(value.item())


def plane_block_stats(
    tensor: torch.Tensor, block_shapes: Iterable[tuple[int, int]] = AW_BLOCKS
) -> dict[str, int]:
    """Count signed activity after flattening all leading dimensions to rows."""

    if tensor.ndim < 1:
        raise ValueError("profile tensor must have at least one dimension")
    columns = int(tensor.shape[-1])
    rows = tensor.numel() // columns
    flat = tensor.detach().reshape(rows, columns)
    positive = flat > 0
    negative = flat < 0
    union = positive | negative
    result = {
        "elements": flat.numel(),
        "positive": _int(positive.sum()),
        "negative": _int(negative.sum()),
        "nonzero": _int(union.sum()),
        "rows": rows,
        "zero_rows": _int((~union.any(dim=1)).sum()),
    }
    for block_rows, block_columns in block_shapes:
        padded_rows = _round_up(rows, block_rows)
        padded_columns = _round_up(columns, block_columns)
        key = f"{block_rows}x{block_columns}"
        for plane_name, plane in (
            ("union", union),
            ("positive", positive),
            ("negative", negative),
        ):
            padded = F.pad(
                plane,
                (0, padded_columns - columns, 0, padded_rows - rows),
                value=False,
            )
            blocks = padded.reshape(
                padded_rows // block_rows,
                block_rows,
                padded_columns // block_columns,
                block_columns,
            )
            active = blocks.any(dim=(1, 3))
            result[f"blocks_{key}_{plane_name}"] = active.numel()
            result[f"empty_blocks_{key}_{plane_name}"] = _int((~active).sum())

        channel_blocks = union
        if padded_rows != rows:
            channel_blocks = F.pad(
                channel_blocks, (0, 0, 0, padded_rows - rows), value=False
            )
        channel_blocks = channel_blocks.reshape(
            padded_rows // block_rows, block_rows, columns
        )
        active_channels = channel_blocks.any(dim=1).sum(dim=1)
        result[f"active_channel_union_{block_rows}_sum"] = _int(
            active_channels.sum()
        )
        result[f"active_channel_union_{block_rows}_groups"] = int(
            active_channels.numel()
        )
    return result


def matrix_block_stats(tensor: torch.Tensor, block: int = 16) -> dict[str, int]:
    """Count all-zero blocks independently for every leading-dimension matrix."""

    if tensor.ndim < 2:
        raise ValueError("matrix profile tensor must have at least two dimensions")
    matrices = tensor.detach().reshape(-1, tensor.shape[-2], tensor.shape[-1])
    matrix_rows, matrix_columns = matrices.shape[-2:]
    padded_rows = _round_up(matrix_rows, block)
    padded_columns = _round_up(matrix_columns, block)
    occupied = matrices != 0
    occupied = F.pad(
        occupied,
        (0, padded_columns - matrix_columns, 0, padded_rows - matrix_rows),
        value=False,
    )
    occupied = occupied.reshape(
        matrices.shape[0],
        padded_rows // block,
        block,
        padded_columns // block,
        block,
    )
    active = occupied.any(dim=(2, 4))
    return {
        f"matrix_blocks_{block}x{block}": active.numel(),
        f"empty_matrix_blocks_{block}x{block}": _int((~active).sum()),
    }


class SparsityProfilerRuntime(deploy_runtime.DeployRuntime):
    """Dense reference runtime with synchronizing activity instrumentation."""

    def __init__(self) -> None:
        super().__init__("snn_dense")
        self.rows: list[dict] = []
        self.timestep = 0
        self.sample_position = -1
        self.image_id = -1
        self.target = -1

    def set_context(
        self, *, timestep: int, sample_position: int, image_id: int, target: int
    ) -> None:
        self.timestep = timestep
        self.sample_position = sample_position
        self.image_id = image_id
        self.target = target

    def _record(
        self, kind: str, operator: str, operand: str, tensor: torch.Tensor
    ) -> None:
        stats = plane_block_stats(tensor, AW_BLOCKS if kind == "aw" else ())
        if kind == "aa":
            stats.update(matrix_block_stats(tensor))
        self.rows.append(
            {
                "sample_position": self.sample_position,
                "image_id": self.image_id,
                "target": self.target,
                "timestep": self.timestep,
                "kind": kind,
                "operator": operator,
                "operand": operand,
                "shape": "x".join(str(value) for value in tensor.shape),
                **stats,
            }
        )

    def linear(self, name, linear, x_delta, bias, timestep=None):
        self._record("aw", name, "activation_delta", x_delta)
        return super().linear(name, linear, x_delta, bias, timestep=timestep)

    def qk(
        self, name, q_delta, k_delta, q_previous, k_previous, timestep=None
    ):
        self._record("aa", name, "q_delta", q_delta)
        self._record("aa", name, "k_delta", k_delta)
        return super().qk(
            name,
            q_delta,
            k_delta,
            q_previous,
            k_previous,
            timestep=timestep,
        )

    def av(
        self,
        name,
        attention_delta,
        value_delta,
        attention_previous,
        value_previous,
        timestep=None,
    ):
        self._record("aa", name, "attention_delta", attention_delta)
        self._record("aa", name, "value_delta", value_delta)
        return super().av(
            name,
            attention_delta,
            value_delta,
            attention_previous,
            value_previous,
            timestep=timestep,
        )


def aggregate_rows(rows: Sequence[dict]) -> list[dict]:
    grouped: dict[tuple, dict] = defaultdict(dict)
    dynamic_count_fields = sorted(
        {
            key
            for row in rows
            for key in row
            if key.startswith("blocks_")
            or key.startswith("empty_blocks_")
            or key.startswith("active_channel_union_")
        }
    )
    sum_fields = (*COUNT_FIELDS, *dynamic_count_fields)
    for row in rows:
        key = (row["kind"], row["operator"], row["operand"], row["timestep"])
        target = grouped[key]
        if not target:
            target.update(
                {
                    "kind": row["kind"],
                    "operator": row["operator"],
                    "operand": row["operand"],
                    "timestep": row["timestep"],
                    "calls": 0,
                }
            )
            for field in sum_fields:
                target[field] = 0
        target["calls"] += 1
        for field in sum_fields:
            target[field] += int(row.get(field, 0))

    output = []
    for target in grouped.values():
        elements = target["elements"]
        rows_count = target["rows"]
        target["nonzero_fraction"] = target["nonzero"] / elements
        target["positive_fraction"] = target["positive"] / elements
        target["negative_fraction"] = target["negative"] / elements
        target["zero_row_fraction"] = target["zero_rows"] / rows_count
        for field in dynamic_count_fields:
            if not field.startswith("empty_blocks_"):
                continue
            total_field = field.replace("empty_blocks_", "blocks_", 1)
            total = target.get(total_field, 0)
            target[f"{field}_fraction"] = target[field] / total if total else None
        for block_rows, _ in AW_BLOCKS:
            total = target.get(f"active_channel_union_{block_rows}_groups", 0)
            if total:
                target[f"active_channel_union_{block_rows}_mean"] = (
                    target[f"active_channel_union_{block_rows}_sum"] / total
                )
        output.append(target)
    return sorted(
        output,
        key=lambda row: (
            row["kind"],
            row["operator"],
            row["operand"],
            row["timestep"],
        ),
    )


def operator_family(row: dict) -> str:
    if row["kind"] == "aa":
        return str(row["operand"])
    name = str(row["operator"])
    for suffix, family in (
        (".attn.qkv", "qkv"),
        (".attn.proj", "proj"),
        (".mlp.fc1", "fc1"),
        (".mlp.fc2.0", "fc2"),
    ):
        if name.endswith(suffix):
            return family
    return "head" if name.endswith("head") else "other"


def rollup_rows(rows: Sequence[dict]) -> list[dict]:
    family_rows = []
    for row in rows:
        family = operator_family(row)
        family_rows.append({**row, "operator": family})
    output = aggregate_rows(family_rows)
    for row in output:
        row["operator_family"] = row.pop("operator")
    return output


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def run(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("the retained sparsity profile requires CUDA")
    checkpoint_path = Path(args.quantized_checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    qann = evaluation.load_quantized_checkpoint(checkpoint_path).to(device).eval()
    runtime = SparsityProfilerRuntime()
    snn = evaluation.SNNQViT(
        qann=qann,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding="analog",
        runtime=runtime,
    ).to(device)
    snn.eval()
    dataset, selected_indices = evaluation.build_dataset(
        Path(args.data), args.images, args.seed
    )
    loader = evaluation.make_loader(
        dataset, batch_size=1, workers=args.workers, device=device
    )

    predictions = []
    for sample_position, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        target = int(targets.item())
        zero_images = torch.zeros_like(images)
        snn.reset()
        logits = torch.zeros((1, 1000), device=device)
        for timestep in range(args.timesteps):
            runtime.set_context(
                timestep=timestep + 1,
                sample_position=sample_position,
                image_id=int(selected_indices[sample_position]),
                target=target,
            )
            logits += snn.forward_step(images, zero_images, timestep)
            predictions.append(
                {
                    "sample_position": sample_position,
                    "image_id": int(selected_indices[sample_position]),
                    "target": target,
                    "timestep": timestep + 1,
                    "prediction": int(logits.argmax(dim=1).item()),
                }
            )
        print(f"PROFILE samples={sample_position + 1}/{len(dataset)}", flush=True)

    summary_rows = aggregate_rows(runtime.rows)
    rollup = rollup_rows(runtime.rows)
    write_csv(output_dir / "sparsity_raw.csv", runtime.rows)
    write_csv(output_dir / "sparsity_summary.csv", summary_rows)
    write_csv(output_dir / "sparsity_rollup.csv", rollup)
    write_csv(output_dir / "predictions.csv", predictions)
    selected_hash = hashlib.sha256(
        json.dumps(selected_indices, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    manifest = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "weight_bits": 5,
            "activation_contract": "A2 ternary positive/negative planes",
        },
        "dataset": {
            "path": str(Path(args.data).resolve()),
            "samples": len(dataset),
            "seed": args.seed,
            "selected_indices_sha256": selected_hash,
        },
        "timesteps": args.timesteps,
        "realization_steps": args.realization_steps,
        "device": str(device),
        "aw_block_shapes": [list(shape) for shape in AW_BLOCKS],
        "warning": "diagnostic only; synchronizing counts are excluded from latency",
        "files": {
            "raw": "sparsity_raw.csv",
            "summary": "sparsity_summary.csv",
            "rollup": "sparsity_rollup.csv",
            "predictions": "predictions.csv",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"ARTIFACT_DIR {output_dir}", flush=True)
    return output_dir


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
