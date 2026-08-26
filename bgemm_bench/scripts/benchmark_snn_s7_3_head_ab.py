#!/usr/bin/env python3
"""Same-process A/B of the two S7.3 cumulative-logit fusion locations."""

from __future__ import annotations

import argparse
import json
import os
import statistics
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
import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import DeviceTailEarlyExitCUDAGraph  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=early_exit.DEFAULT_CHECKPOINT)
    parser.add_argument("--snn-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/snn_s7_3_head_ab_gpu0.json",
    )
    return parser.parse_args()


def make_runner(
    checkpoint: Path,
    snn_checkpoint: Path,
    device: torch.device,
    images: torch.Tensor,
    mode: str,
) -> DeviceTailEarlyExitCUDAGraph:
    os.environ["BGEMM_S73_HEAD_ACCUMULATION"] = mode
    runtime, model = benchmark.make_variant(checkpoint, device, "S7.3")
    evaluation.load_asynct_bias_allocation_(model, snn_checkpoint)
    if runtime.s73_head_accumulation != mode:
        raise RuntimeError("S7.3 head accumulation mode was not retained")
    return DeviceTailEarlyExitCUDAGraph.capture(
        model, images, 8, warmup_requests=5
    )


def summarize(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "samples": len(values),
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "minimum_ms": ordered[0],
        "maximum_ms": ordered[-1],
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.rounds <= 0:
        raise ValueError("warmup must be nonnegative and rounds positive")
    for path in (args.checkpoint, args.snn_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("S7.3 head A/B requires CUDA")
    torch.cuda.set_device(device)
    samples, _indices = graph_benchmark.load_samples(
        args.data, 1, args.seed, device
    )
    images = samples[0]["images"].to(dtype=torch.float16)
    runners = {
        mode: make_runner(
            args.checkpoint, args.snn_checkpoint, device, images, mode
        )
        for mode in ("decision", "custom_gemv")
    }

    rows = []
    for horizon in range(1, 9):
        for _ in range(args.warmup):
            for runner in runners.values():
                benchmark.time_request(runner, images, horizon)
        timings = {mode: [] for mode in runners}
        logits: dict[str, torch.Tensor] = {}
        for round_index in range(args.rounds):
            order = (
                ("decision", "custom_gemv")
                if round_index % 2 == 0
                else ("custom_gemv", "decision")
            )
            for mode in order:
                elapsed, output = benchmark.time_request(
                    runners[mode], images, horizon
                )
                timings[mode].append(elapsed)
                logits[mode] = output
        decision = summarize(timings["decision"])
        custom = summarize(timings["custom_gemv"])
        difference = (logits["decision"] - logits["custom_gemv"]).abs()
        rows.append(
            {
                "horizon": horizon,
                "decision": decision,
                "custom_gemv": custom,
                "custom_saved_us": 1000.0
                * (decision["median_ms"] - custom["median_ms"]),
                "maximum_absolute_logit_error": float(difference.max()),
                "mean_absolute_logit_error": float(difference.float().mean()),
                "prediction_agrees": bool(
                    torch.equal(
                        logits["decision"].argmax(dim=1),
                        logits["custom_gemv"].argmax(dim=1),
                    )
                ),
            }
        )

    payload = {
        "schema_version": 1,
        "experiment": "snn_s7_3_head_accumulation_same_process_ab",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "snn_checkpoint": str(args.snn_checkpoint.resolve()),
        "timing_contract": "DeviceTail replay wall time; staged input excluded",
        "rounds": args.rounds,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {args.output}")
    for row in rows:
        print(
            "T{} decision={:.6f} custom={:.6f} ms saved={:+.3f} us "
            "max_error={:.7g}".format(
                row["horizon"],
                row["decision"]["median_ms"],
                row["custom_gemv"]["median_ms"],
                row["custom_saved_us"],
                row["maximum_absolute_logit_error"],
            )
        )


if __name__ == "__main__":
    main()
