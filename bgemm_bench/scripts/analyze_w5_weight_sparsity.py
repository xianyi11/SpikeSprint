#!/usr/bin/env python3
"""Analyze exact static sparsity opportunities in an exported W4/W5 checkpoint.

The report uses the N8 x K256 weight tile consumed by one logical BMMA
fragment.  It checks value sparsity, bit-plane sparsity, and exact plane
identity/complement relationships.  This is an offline diagnostic and is not
part of the inference timing path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w5-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w5_block_per_channel_fp32_io.pt"
)
DEFAULT_OUTPUT = REPO_DIR / "results/w5_weight_sparsity.json"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-tile", type=int, default=8)
    parser.add_argument("--k-tile", type=int, default=256)
    args = parser.parse_args(argv)
    if args.n_tile <= 0 or args.k_tile <= 0:
        parser.error("tile dimensions must be positive")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def operator_family(name: str) -> str:
    if ".qkv" in name:
        return "qkv"
    if ".proj" in name:
        return "proj"
    if ".fc1" in name:
        return "fc1"
    if ".fc2" in name:
        return "fc2"
    return "other"


def analyze_qweight(
    qweight: torch.Tensor,
    *,
    weight_bits: int = 5,
    n_tile: int = 8,
    k_tile: int = 256,
) -> dict[str, object]:
    """Return exact signed-Wn value and bit-plane structure for one Linear."""

    if qweight.ndim != 2 or qweight.dtype != torch.int8:
        raise TypeError("qweight must be a two-dimensional int8 tensor")
    if qweight.numel() == 0:
        raise ValueError("qweight must be nonempty")
    minimum = int(qweight.min().item())
    maximum = int(qweight.max().item())
    if weight_bits not in (4, 5):
        raise ValueError("weight_bits must be 4 or 5")
    qmin = -(1 << (weight_bits - 1))
    qmax = (1 << (weight_bits - 1)) - 1
    if minimum < qmin or maximum > qmax:
        raise ValueError(
            f"qweight is outside signed W{weight_bits} range: "
            f"[{minimum}, {maximum}]"
        )

    outputs, inputs = map(int, qweight.shape)
    padded_outputs = (outputs + n_tile - 1) // n_tile * n_tile
    padded_inputs = (inputs + k_tile - 1) // k_tile * k_tile
    weight = F.pad(
        qweight.to(torch.int16),
        (0, padded_inputs - inputs, 0, padded_outputs - outputs),
        value=0,
    )
    planes = torch.stack(
        [(weight & (1 << bit)).ne(0) for bit in range(weight_bits)]
    )
    tiles = planes.reshape(
        weight_bits,
        padded_outputs // n_tile,
        n_tile,
        padded_inputs // k_tile,
        k_tile,
    ).permute(1, 3, 0, 2, 4).reshape(-1, weight_bits, n_tile * k_tile)
    value_tiles = weight.ne(0).reshape(
        padded_outputs // n_tile,
        n_tile,
        padded_inputs // k_tile,
        k_tile,
    ).permute(0, 2, 1, 3).reshape(-1, n_tile * k_tile)

    empty_by_plane = (~tiles.any(dim=2)).sum(dim=0)
    full_by_plane = tiles.all(dim=2).sum(dim=0)
    identity_pairs = 0
    complement_pairs = 0
    for left in range(weight_bits):
        for right in range(left + 1, weight_bits):
            identity_pairs += int(tiles[:, left].eq(tiles[:, right]).all(dim=1).sum())
            complement_pairs += int(tiles[:, left].ne(tiles[:, right]).all(dim=1).sum())

    logical = qweight.to(torch.int16)
    k_slabs = weight.reshape(padded_outputs, padded_inputs // k_tile, k_tile)
    groups_4 = F.pad(logical, (0, (-inputs) % 4), value=0).ne(0).reshape(
        outputs, -1, 4
    ).sum(dim=2)
    groups_4_compliant = groups_4.le(2)
    return {
        "shape": [outputs, inputs],
        "weight_bits": weight_bits,
        "elements": qweight.numel(),
        "zero_values": int(logical.eq(0).sum()),
        "zero_output_rows": int(logical.ne(0).any(dim=1).logical_not().sum()),
        "zero_k_slabs_all_outputs": int(k_slabs.ne(0).any(dim=(0, 2)).logical_not().sum()),
        "groups_4": groups_4.numel(),
        "groups_4_at_most_2_nonzero": int(groups_4_compliant.sum()),
        "output_rows_2_4_compliant": int(groups_4_compliant.all(dim=1).sum()),
        "matrix_2_4_compliant": bool(groups_4_compliant.all()),
        "tiles": int(tiles.shape[0]),
        "empty_value_tiles": int(value_tiles.any(dim=1).logical_not().sum()),
        "empty_plane_tiles": [int(value) for value in empty_by_plane],
        "full_plane_tiles": [int(value) for value in full_by_plane],
        "identical_plane_pairs": identity_pairs,
        "complementary_plane_pairs": complement_pairs,
        "plane_pair_opportunities": int(tiles.shape[0]) * (
            weight_bits * (weight_bits - 1) // 2
        ),
        "bit_ones": [
            int(planes[bit, :outputs, :inputs].sum())
            for bit in range(weight_bits)
        ],
        "code_histogram": {
            str(code): count
            for code, count in sorted(Counter(qweight.reshape(-1).tolist()).items())
        },
    }


def aggregate_modules(modules: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    bit_widths = {int(module["weight_bits"]) for module in modules}
    if len(bit_widths) != 1:
        raise ValueError("all analyzed modules must share one weight bit width")
    weight_bits = bit_widths.pop()
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for module in modules:
        grouped[str(module["operator"])].append(module)

    result: dict[str, dict[str, object]] = {}
    for operator, rows in grouped.items():
        elements = sum(int(row["elements"]) for row in rows)
        tiles = sum(int(row["tiles"]) for row in rows)
        pair_opportunities = sum(int(row["plane_pair_opportunities"]) for row in rows)
        groups_4 = sum(int(row["groups_4"]) for row in rows)
        empty_planes = [
            sum(int(row["empty_plane_tiles"][bit]) for row in rows)  # type: ignore[index]
            for bit in range(weight_bits)
        ]
        full_planes = [
            sum(int(row["full_plane_tiles"][bit]) for row in rows)  # type: ignore[index]
            for bit in range(weight_bits)
        ]
        result[operator] = {
            "modules": len(rows),
            "elements": elements,
            "zero_values": sum(int(row["zero_values"]) for row in rows),
            "zero_output_rows": sum(int(row["zero_output_rows"]) for row in rows),
            "zero_k_slabs_all_outputs": sum(
                int(row["zero_k_slabs_all_outputs"]) for row in rows
            ),
            "groups_4": groups_4,
            "groups_4_at_most_2_nonzero": sum(
                int(row["groups_4_at_most_2_nonzero"]) for row in rows
            ),
            "groups_4_at_most_2_nonzero_fraction": (
                sum(int(row["groups_4_at_most_2_nonzero"]) for row in rows)
                / groups_4
            ),
            "output_rows_2_4_compliant": sum(
                int(row["output_rows_2_4_compliant"]) for row in rows
            ),
            "matrices_2_4_compliant": sum(
                int(bool(row["matrix_2_4_compliant"])) for row in rows
            ),
            "zero_fraction": (
                sum(int(row["zero_values"]) for row in rows) / elements
            ),
            "tiles": tiles,
            "empty_value_tiles": sum(int(row["empty_value_tiles"]) for row in rows),
            "empty_value_tile_fraction": (
                sum(int(row["empty_value_tiles"]) for row in rows) / tiles
            ),
            "empty_plane_tiles": empty_planes,
            "empty_plane_tile_fractions": [value / tiles for value in empty_planes],
            "full_plane_tiles": full_planes,
            "full_plane_tile_fractions": [value / tiles for value in full_planes],
            "identical_plane_pairs": sum(int(row["identical_plane_pairs"]) for row in rows),
            "complementary_plane_pairs": sum(
                int(row["complementary_plane_pairs"]) for row in rows
            ),
            "plane_pair_opportunities": pair_opportunities,
        }
    return result


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("weights"), dict):
        raise ValueError("checkpoint does not contain an exported weights mapping")
    weight_bits = checkpoint.get("bits")
    if weight_bits not in (4, 5):
        raise ValueError("checkpoint must declare signed W4 or W5 weights")

    modules = []
    for name, payload in checkpoint["weights"].items():
        if not isinstance(payload, dict) or not torch.is_tensor(payload.get("qweight")):
            raise ValueError(f"invalid exported W{weight_bits} payload for {name!r}")
        row = analyze_qweight(
            payload["qweight"],
            weight_bits=weight_bits,
            n_tile=args.n_tile,
            k_tile=args.k_tile,
        )
        row.update({"name": name, "operator": operator_family(name)})
        modules.append(row)

    summary = aggregate_modules(modules)
    all_rows = [row for rows in summary.values() for row in [rows]]
    total_elements = sum(int(row["elements"]) for row in all_rows)
    total_zeros = sum(int(row["zero_values"]) for row in all_rows)
    total_tiles = sum(int(row["tiles"]) for row in all_rows)
    zero_output_rows = sum(int(row["zero_output_rows"]) for row in all_rows)
    zero_k_slabs = sum(int(row["zero_k_slabs_all_outputs"]) for row in all_rows)
    groups_4 = sum(int(row["groups_4"]) for row in all_rows)
    compliant_groups_4 = sum(
        int(row["groups_4_at_most_2_nonzero"]) for row in all_rows
    )
    total_plane_tiles = total_tiles * weight_bits
    empty_plane_tiles = sum(sum(row["empty_plane_tiles"]) for row in all_rows)  # type: ignore[arg-type]
    full_plane_tiles = sum(sum(row["full_plane_tiles"]) for row in all_rows)  # type: ignore[arg-type]
    identical_pairs = sum(int(row["identical_plane_pairs"]) for row in all_rows)
    complementary_pairs = sum(int(row["complementary_plane_pairs"]) for row in all_rows)
    pair_opportunities = sum(int(row["plane_pair_opportunities"]) for row in all_rows)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "script_sha256": sha256(Path(__file__)),
        "weight_bits": weight_bits,
        "tile_contract": {
            "n": args.n_tile,
            "k": args.k_tile,
            "planes": weight_bits,
        },
        "global": {
            "modules": len(modules),
            "elements": total_elements,
            "zero_values": total_zeros,
            "zero_fraction": total_zeros / total_elements,
            "zero_output_rows": zero_output_rows,
            "zero_k_slabs_all_outputs": zero_k_slabs,
            "groups_4": groups_4,
            "groups_4_at_most_2_nonzero": compliant_groups_4,
            "groups_4_at_most_2_nonzero_fraction": compliant_groups_4 / groups_4,
            "output_rows_2_4_compliant": sum(
                int(row["output_rows_2_4_compliant"]) for row in all_rows
            ),
            "matrices_2_4_compliant": sum(
                int(row["matrices_2_4_compliant"]) for row in all_rows
            ),
            "tiles": total_tiles,
            "plane_tiles": total_plane_tiles,
            "empty_plane_tiles": empty_plane_tiles,
            "empty_plane_tile_fraction": empty_plane_tiles / total_plane_tiles,
            "full_plane_tiles": full_plane_tiles,
            "full_plane_tile_fraction": full_plane_tiles / total_plane_tiles,
            "identical_plane_pairs": identical_pairs,
            "complementary_plane_pairs": complementary_pairs,
            "plane_pair_opportunities": pair_opportunities,
        },
        "by_operator": summary,
        "modules": modules,
        "decision": (
            f"no_static_w{weight_bits}_tile_or_plane_skip_at_n8_k256"
            if empty_plane_tiles == 0
            and full_plane_tiles == 0
            and identical_pairs == 0
            and complementary_pairs == 0
            else f"static_w{weight_bits}_structure_requires_followup"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **report["global"], "decision": report["decision"]}, indent=2))


if __name__ == "__main__":
    main()
