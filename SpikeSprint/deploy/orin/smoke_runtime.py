#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile and smoke-test P3/S11.1 on Jetson Orin")
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--model", default="nexar_224")
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.timesteps < 2:
        raise ValueError("S11.1 requires timesteps >= realization_steps (2)")

    root = (
        args.bundle_root.expanduser().resolve()
        if args.bundle_root is not None
        else Path(__file__).resolve().parents[3]
    )
    registry = json.loads((root / "models" / "model_registry.json").read_text())
    try:
        model = registry["models"][args.model]
    except KeyError as error:
        raise ValueError(
            f"unknown model {args.model!r}; choose from {sorted(registry['models'])}"
        ) from error

    os.environ.setdefault("SPIKESPRINT_BGEMM_ROOT", str(root / "bgemm_bench"))
    os.environ.setdefault(
        "SPIKESPRINT_W4_CACHE",
        str(root / registry["shared_artifacts"]["w4_cache"]),
    )
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(root / ".cache" / "torch_extensions"))
    os.environ.setdefault("MAX_JOBS", "2")
    sys.path[:0] = [str(root), str(root / "SpikeSprint"), str(root / "bgemm_bench")]

    import torch
    from spikesprint.models.binary_adapter import (
        build_s11_1_runners,
        load_binary_qann_from_application,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    major, minor = torch.cuda.get_device_capability(args.device)
    if (major, minor) < (8, 0):
        raise RuntimeError(f"P3/S11.1 require compute capability >= 8.0, got {major}.{minor}")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")

    qann_path = root / model["qann_checkpoint"]
    bias_path = root / model["bias_checkpoint"]
    device = torch.device(args.device)
    started = time.perf_counter()
    with torch.inference_mode():
        qann, _task_state, weight_report = load_binary_qann_from_application(
            qann_path, device=device
        )
        height, width = model["content_size"]
        example = torch.zeros((1, 3, height, width), dtype=torch.float16, device=device)
        qann_runner, snn_runner, runtime, bias_report = build_s11_1_runners(
            qann,
            example,
            timesteps=args.timesteps,
            bias_checkpoint=bias_path,
        )
        torch.cuda.synchronize(device)
        compile_seconds = time.perf_counter() - started

        qann_runner.stage_input_(example)
        qann_feature, _ = qann_runner.replay()
        snn_runner.stage_input_(example)
        snn_feature, _, _ = snn_runner.replay_step(1)
        torch.cuda.synchronize(device)
    result = {
        "model": args.model,
        "device": torch.cuda.get_device_name(device),
        "compute_capability": f"{major}.{minor}",
        "compile_and_capture_seconds": compile_seconds,
        "qann_feature": {"shape": list(qann_feature.shape), "dtype": str(qann_feature.dtype)},
        "snn_t1_feature": {"shape": list(snn_feature.shape), "dtype": str(snn_feature.dtype)},
        "w4_cache_hit": weight_report.get("cache", {}).get("hit"),
        "bias_allocator_count": bias_report["allocator_count"],
        "snn_variant": runtime.metadata["logical_snn_variant"],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
