#!/usr/bin/env python3
"""Strictly reload and evaluate an AsyncT SNN training checkpoint.

The original AsyncT entry point intentionally uses ``strict=False`` when
resuming.  That is useful during research iteration, but it can silently hide
an incompatible checkpoint.  This wrapper restores the saved command-line
configuration, forces a strict load for the converted SNN state, and records a
machine-readable ImageNet evaluation summary.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch


ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
if str(ASYNCT_ROOT) not in sys.path:
    sys.path.insert(0, str(ASYNCT_ROOT))

import engine_finetune  # noqa: E402
import main_finetune_distill  # noqa: E402


SNN_STATE_MARKER = "blocks.0.attn.q_IF.q_threshold"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, default=Path("/data/ImageNet"))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def state_schema(state: dict[str, Any]) -> dict[str, Any]:
    tensors = {
        name: value
        for name, value in state.items()
        if isinstance(value, torch.Tensor)
    }
    dtype_counts: dict[str, int] = {}
    for value in tensors.values():
        dtype = str(value.dtype)
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
    return {
        "tensor_count": len(tensors),
        "numel": sum(value.numel() for value in tensors.values()),
        "dtype_counts": dtype_counts,
        "bias_allocator_tensors": sum(
            "biasAllocator" in name for name in tensors
        ),
        "neuron_threshold_tensors": sum(
            name.endswith("q_threshold") for name in tensors
        ),
    }


def make_runtime_args(
    checkpoint_args: argparse.Namespace,
    checkpoint: Path,
    data_path: Path,
    output_dir: Path,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        parents=[main_finetune_distill.get_args_parser()]
    )
    args = parser.parse_args([])
    for name, value in vars(checkpoint_args).items():
        setattr(args, name, value)

    args.eval = True
    args.resume = str(checkpoint)
    args.data_path = str(data_path)
    args.output_dir = str(output_dir)
    args.log_dir = str(output_dir)
    args.device = "cuda"
    args.dist_eval = True
    # The full resume below restores these tensors.  Avoid an unnecessary load
    # of the preceding bias-allocation stage during model construction.
    args.bias_allocation_init_checkpoint = ""
    return args


def main() -> None:
    cli = parse_args()
    checkpoint = cli.checkpoint.expanduser().resolve()
    data_path = cli.data_path.expanduser().resolve()
    output_dir = cli.output_dir.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (data_path / "val").is_dir():
        raise FileNotFoundError(data_path / "val")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_sha256 = sha256_file(checkpoint)
    saved = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    if not isinstance(saved, dict) or not isinstance(saved.get("model"), dict):
        raise ValueError("checkpoint must contain a model state_dict")
    if not isinstance(saved.get("args"), argparse.Namespace):
        raise ValueError("checkpoint must contain its argparse Namespace")
    if SNN_STATE_MARKER not in saved["model"]:
        raise ValueError(
            f"checkpoint is not a converted AsyncT SNN: missing {SNN_STATE_MARKER}"
        )
    runtime_args = make_runtime_args(
        saved["args"], checkpoint, data_path, output_dir
    )
    checkpoint_schema = state_schema(saved["model"])
    del saved

    strict_load_records: list[dict[str, Any]] = []
    original_load_state_dict = torch.nn.Module.load_state_dict
    original_torch_load = torch.load

    def load_for_evaluation(path, *args, **kwargs):
        loaded = original_torch_load(path, *args, **kwargs)
        try:
            loaded_path = Path(path).expanduser().resolve()
        except TypeError:
            return loaded
        if (
            loaded_path == checkpoint
            and isinstance(loaded, dict)
            and isinstance(loaded.get("args"), argparse.Namespace)
        ):
            # AsyncT resume replaces the live Namespace with the training-time
            # Namespace, including eval=False.  Preserve the checkpoint values
            # while reapplying only the evaluation/runtime overrides.
            loaded = dict(loaded)
            loaded_args = copy.deepcopy(loaded["args"])
            loaded_args.eval = True
            loaded_args.data_path = str(data_path)
            loaded_args.output_dir = str(output_dir)
            loaded_args.log_dir = str(output_dir)
            loaded_args.device = "cuda"
            loaded_args.dist_eval = True
            loaded_args.bias_allocation_init_checkpoint = ""
            loaded["args"] = loaded_args
        return loaded

    def strict_snn_load(
        module: torch.nn.Module,
        state_dict: dict[str, Any],
        strict: bool = True,
        assign: bool = False,
    ):
        if SNN_STATE_MARKER not in state_dict:
            return original_load_state_dict(
                module, state_dict, strict=strict, assign=assign
            )

        expected = module.state_dict()
        missing = sorted(set(expected) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(expected))
        shape_mismatches = sorted(
            (
                name,
                list(expected[name].shape),
                list(state_dict[name].shape),
            )
            for name in set(expected) & set(state_dict)
            if expected[name].shape != state_dict[name].shape
        )
        record = {
            "module": type(module).__name__,
            "requested_strict": bool(strict),
            "enforced_strict": True,
            "expected_keys": len(expected),
            "checkpoint_keys": len(state_dict),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "shape_mismatches": shape_mismatches,
        }
        strict_load_records.append(record)
        if missing or unexpected or shape_mismatches:
            raise RuntimeError(
                "strict AsyncT SNN checkpoint schema mismatch: "
                f"missing={len(missing)}, unexpected={len(unexpected)}, "
                f"shape_mismatches={len(shape_mismatches)}"
            )
        return original_load_state_dict(
            module, state_dict, strict=True, assign=assign
        )

    torch.nn.Module.load_state_dict = strict_snn_load
    torch.load = load_for_evaluation

    original_evaluate = engine_finetune.evaluate

    def evaluate_and_record(*args, **kwargs):
        result = original_evaluate(*args, **kwargs)
        data_loader = args[0]
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        payload = {
            "kind": "asynct_native_snn_imagenet_evaluation",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint": {
                "path": str(checkpoint),
                "sha256": checkpoint_sha256,
                "schema": checkpoint_schema,
            },
            "load_contract": strict_load_records,
            "evaluation": {
                "dataset": str(data_path / "val"),
                "samples": len(data_loader.dataset),
                "rank": rank,
                "world_size": world_size,
                "metrics": {name: float(value) for name, value in result.items()},
            },
            "runtime": {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
            },
        }
        json_dump(output_dir / f"rank-{rank:02d}.json", payload)
        if rank == 0:
            summary = dict(payload)
            summary["evaluation"] = dict(payload["evaluation"])
            summary["evaluation"].pop("rank")
            json_dump(output_dir / "summary.json", summary)
        return result

    engine_finetune.evaluate = evaluate_and_record
    main_finetune_distill.evaluate = evaluate_and_record

    try:
        main_finetune_distill.main(runtime_args)
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    finally:
        torch.nn.Module.load_state_dict = original_load_state_dict
        torch.load = original_torch_load
        engine_finetune.evaluate = original_evaluate
        main_finetune_distill.evaluate = original_evaluate


if __name__ == "__main__":
    main()
