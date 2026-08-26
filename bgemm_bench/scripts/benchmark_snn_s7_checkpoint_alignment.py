#!/usr/bin/env python3
"""Benchmark audited old/new AsyncT checkpoints on one shared FP16 S7 path."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import benchmark_snn_s4_3 as benchmark  # noqa: E402
import benchmark_snn_s4_early_exit as early_exit  # noqa: E402
import benchmark_snn_s5 as harness  # noqa: E402
from cuda_graph_inference import DeviceTailEarlyExitCUDAGraph  # noqa: E402


OLD = "old_checkpoint"
NEW = "new_checkpoint"
DEFAULT_OLD_CHECKPOINT = Path(
    "/home/kang_you/AsyncT/outputs/accuracy_first/"
    "biasallocation_noschedule_t1_t4_i12000/"
    "noschedule-biasalloc-ms-t4-target-t1-i12000-run1_"
    "vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_"
    "NormTypedyht/checkpoint-best.pth"
)
DEFAULT_NEW_CHECKPOINT = Path(
    "/home/kang_you/AsyncT/outputs/accuracy_first/"
    "biasallocation_noschedule_t1_refine_i4000_blr2e-5/"
    "noschedule-biasalloc-ms-t4-target-t1-refine-i4000-blr2e-5-run1_"
    "vit_base_patch16_imagenet_relu_SNN_act6_weightbit32_"
    "NormTypedyht/checkpoint-best.pth"
)
DEFAULT_OUTPUT = (
    REPO_DIR / "results/snn_s7_old_new_fp16_alignment_gpu0_20260807.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=early_exit.DEFAULT_CHECKPOINT
    )
    parser.add_argument(
        "--old-snn-checkpoint", type=Path, default=DEFAULT_OLD_CHECKPOINT
    )
    parser.add_argument(
        "--new-snn-checkpoint", type=Path, default=DEFAULT_NEW_CHECKPOINT
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--candidate-mode", type=int, choices=range(11), default=8)
    parser.add_argument(
        "--candidate-elide-auxiliary",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--maximum-gap-percent", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.samples <= 0 or args.warmup < 0 or args.rounds <= 0:
        raise ValueError("samples/rounds must be positive and warmup nonnegative")
    if args.maximum_gap_percent < 0.0:
        raise ValueError("maximum-gap-percent must be nonnegative")
    for path in (
        args.checkpoint,
        args.old_snn_checkpoint,
        args.new_snn_checkpoint,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("checkpoint alignment benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    capture_input = samples[0]["images"].to(dtype=torch.float16)

    benchmark.S4_2 = OLD
    benchmark.S4_3 = NEW
    benchmark.variant_input = lambda images, _variant: images.to(
        dtype=torch.float16
    )

    checkpoint_paths = {
        OLD: args.old_snn_checkpoint,
        NEW: args.new_snn_checkpoint,
    }
    runtimes = {}
    models = {}
    runners = {}
    for name in (OLD, NEW):
        runtime, model = harness.make_variant(
            args.checkpoint,
            device,
            "S7",
            args.candidate_mode,
            args.candidate_elide_auxiliary,
            checkpoint_paths[name],
        )
        runner = DeviceTailEarlyExitCUDAGraph.capture(
            model, capture_input, 8, warmup_requests=5
        )
        runtimes[name] = runtime
        models[name] = model
        runners[name] = runner

    dtype_audits = {
        name: benchmark.dtype_audit(
            runtimes[name], models[name], runners[name]
        )
        for name in (OLD, NEW)
    }
    nonzero_fp32 = {
        name: audit["network_fp32_elements"]
        for name, audit in dtype_audits.items()
        if audit["network_fp32_elements"] != 0
    }
    if nonzero_fp32:
        raise RuntimeError(f"FP32 network tensors remain: {nonzero_fp32}")

    fixed = benchmark.fixed_horizon_benchmark(
        runners,
        {OLD: capture_input, NEW: capture_input},
        args.warmup,
        args.rounds,
    )
    accuracy = benchmark.accuracy_benchmark(runners, samples)

    alignment = []
    for row in fixed:
        comparison = row.pop("S4.3_vs_S4.2")
        old_ms = float(row["timing"][OLD]["median_ms"])
        new_ms = float(row["timing"][NEW]["median_ms"])
        gap_percent = (new_ms - old_ms) / old_ms * 100.0
        row["new_vs_old"] = comparison
        alignment.append(
            {
                "horizon": row["horizon"],
                "old_median_ms": old_ms,
                "new_median_ms": new_ms,
                "signed_gap_percent": gap_percent,
                "absolute_gap_percent": abs(gap_percent),
                "passes": abs(gap_percent) <= args.maximum_gap_percent,
            }
        )
    accuracy["new_vs_old"] = accuracy.pop("S4.3_vs_S4.2")
    all_horizons_pass = all(row["passes"] for row in alignment)

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_old_new_shared_fp16_checkpoint_alignment",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "snn_checkpoints": {
            name: {
                "path": str(checkpoint_paths[name].resolve()),
                "contract": models[name].asynct_bias_allocation_contract,
            }
            for name in (OLD, NEW)
        },
        "data": str(args.data.resolve()),
        "samples": args.samples,
        "source_indices": source_indices,
        "timing_contract": {
            "runner": "DeviceTailEarlyExitCUDAGraph",
            "same_process": True,
            "same_gpu": True,
            "alternating_order": True,
            "shared_variant": "S7",
            "network_dtype": "float16",
            "external_input_conversion_and_staging_excluded": True,
            "captured_ingress_d2d_included": True,
        },
        "acceptance": {
            "maximum_absolute_median_gap_percent": args.maximum_gap_percent,
            "all_horizons_pass": all_horizons_pass,
            "horizons": alignment,
        },
        "fixed_horizons": fixed,
        "accuracy": accuracy,
        "dtype_audit": dtype_audits,
        "contracts": {
            name: runners[name].contract.to_dict() for name in (OLD, NEW)
        },
        "invariants": {
            name: runners[name].validate_replay_invariants()
            for name in (OLD, NEW)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"WROTE {args.output}")
    for row in alignment:
        print(
            f"T{row['horizon']}: old={row['old_median_ms']:.6f} ms "
            f"new={row['new_median_ms']:.6f} ms "
            f"gap={row['signed_gap_percent']:+.3f}% "
            f"pass={row['passes']}"
        )
    print(f"network FP32 elements: old=0 new=0")
    if not all_horizons_pass:
        raise RuntimeError(
            "old/new checkpoint latency gap exceeds "
            f"{args.maximum_gap_percent:.3f}%"
        )


if __name__ == "__main__":
    main()
