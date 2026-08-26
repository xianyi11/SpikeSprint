#!/usr/bin/env python3
"""Export and self-validate a compact weight-PTQ QANN checkpoint."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_snn_timesteps import (  # noqa: E402
    CHECKPOINT_SHA256,
    WEIGHT_GRANULARITIES,
    activation_contract,
    checkpoint_contract,
    finalize_quantized_checkpoint,
    json_dump,
    load_qann,
    load_quantized_checkpoint,
    quantize_weights_,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a compact signed-WN PTQ checkpoint without training or a "
            "dataset dependency"
        )
    )
    parser.add_argument("--ckpt", default="/data/QANN-dyht-6level-78.66.pth")
    parser.add_argument("--weight-bits", type=int, default=4)
    parser.add_argument(
        "--weight-granularity",
        choices=WEIGHT_GRANULARITIES,
        default="per_channel",
    )
    parser.add_argument(
        "--weight-scope", choices=("block", "all"), default="block"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="quantization device; CUDA is useful for per_channel_mse",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="default: results/snn_eval/w<bits>-<scope>-<granularity>-checkpoint",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def checkpoint_filename(bits: int, scope: str, granularity: str) -> str:
    stem = f"quantized_checkpoint_w{bits}_{scope}_{granularity}"
    if scope == "block":
        stem += "_fp32_io"
    return f"{stem}.pt"


def assert_roundtrip_equal(reference: torch.nn.Module, restored: torch.nn.Module) -> dict:
    reference_state = reference.state_dict()
    restored_state = restored.state_dict()
    if set(reference_state) != set(restored_state):
        raise RuntimeError("round-trip state_dict keys changed")
    for name, expected in reference_state.items():
        actual = restored_state[name]
        if not torch.equal(expected.cpu(), actual.cpu()):
            raise RuntimeError(f"round-trip tensor changed: {name}")

    deploy_modules = [
        module
        for module in restored.modules()
        if hasattr(module, "_deploy_qweight")
    ]
    if not deploy_modules:
        raise RuntimeError("round-trip model has no deploy weight metadata")
    return {
        "state_tensors_bit_exact": len(reference_state),
        "deploy_weight_modules": len(deploy_modules),
        "deploy_codes_dtype": "int8",
        "passed": True,
    }


def main() -> None:
    args = parse_args()
    source_path = Path(args.ckpt).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (
            REPO_DIR
            / "results"
            / "snn_eval"
            / (
                f"w{args.weight_bits}-{args.weight_scope}-"
                f"{args.weight_granularity}-checkpoint"
            )
        ).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / checkpoint_filename(
        args.weight_bits, args.weight_scope, args.weight_granularity
    )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {output_path}")

    source_sha256 = sha256_file(source_path)
    if source_sha256 != CHECKPOINT_SHA256:
        raise ValueError(
            f"source SHA256 mismatch: expected {CHECKPOINT_SHA256}, "
            f"found {source_sha256}"
        )
    checkpoint = torch.load(
        source_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    contract = checkpoint_contract(checkpoint, source_sha256)
    model = load_qann(checkpoint).to(device)
    del checkpoint

    weight_report, bundle = quantize_weights_(
        model,
        bits=args.weight_bits,
        granularity=args.weight_granularity,
        scope=args.weight_scope,
        keep_bundle=True,
    )
    assert bundle is not None
    activations = activation_contract(model)
    bundle = finalize_quantized_checkpoint(
        model,
        bundle,
        source_sha256,
        contract,
        activations,
        weight_report,
    )

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(bundle, temporary_path)
    temporary_path.replace(output_path)
    del bundle

    model.cpu()
    restored = load_quantized_checkpoint(output_path)
    validation = assert_roundtrip_equal(model, restored)
    artifact_sha256 = sha256_file(output_path)
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "source_checkpoint": {
            "path": str(source_path),
            "sha256": source_sha256,
        },
        "artifact": {
            "path": str(output_path),
            "bytes": output_path.stat().st_size,
            "sha256": artifact_sha256,
            "format": "binary_neuron_quantized_qann_v2",
            "storage": "int8 codes plus FP32 scales; not bit-packed",
        },
        "weight_quantization": {
            key: value for key, value in weight_report.items() if key != "modules"
        },
        "activation_quantizers": len(activations),
        "roundtrip_validation": validation,
    }
    json_dump(output_dir / "manifest.json", manifest)
    json_dump(output_dir / "weight_quantization.json", weight_report)
    json_dump(output_dir / "activation_quantization.json", activations)
    json_dump(output_dir / "summary.json", manifest)
    print(f"CHECKPOINT {output_path}")
    print(f"SHA256 {artifact_sha256}")
    print(
        f"W{args.weight_bits} [{weight_report['qmin']},"
        f"{weight_report['qmax']}] modules={weight_report['module_count']} "
        f"weighted_mse={weight_report['weighted_mse']:.9g}"
    )


if __name__ == "__main__":
    main()
