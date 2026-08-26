#!/usr/bin/env python
"""Measure a FAIR dense-QANN baseline, i.e. the number T1+..+T4 actually has to beat.

The deploy frontier currently times the QANN as plain eager fp32/TF32 PyTorch
(`benchmark_deploy_frontier.py::timed_qann_once`) at 10.264 ms while timing the SNN
through hand-written CUDA kernels replayed from a captured graph at ~2 ms/timestep.
Every optimization that is standard practice for a dense quantized ViT therefore has to
be applied to the baseline before any "N timesteps beat one ANN pass" claim can survive
review. This script builds that ladder rung by rung on the same checkpoint, same device,
same protocol, and reports what each rung costs us.

Rungs, in increasing order of engineering effort:
  eager-fp32      what the frontier currently reports (TF32 off)
  eager-tf32      one flag
  eager-fp16      the obvious deployment dtype
  channels-last / SDPA-free: model is already softmax-free, so no attention rung
  graph-fp32/16   CUDA graph replay, i.e. launch overhead removed -- the SNN path
                  already gets this, so the baseline must too
  compile-fp16    torch.compile(mode="max-autotune"), fusion of the DyHT/quantizer
                  elementwise chains
  int8-w4a8       weights already W4 codes; run the block Linears through torch._int_mm
                  (cuBLASLt IMMA) with per-channel dequant folded into the epilogue

Usage:
  CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_fair_qann_baseline.py \
      --checkpoint results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt \
      --rounds 20 --output results/fair_qann_baseline.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import eval_snn_timesteps as evaluation  # noqa: E402


def timed(fn, rounds: int, warmup: int = 5) -> dict:
    """Median-of-rounds CUDA-event timing with a fixed warmup."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "mean_ms": statistics.fmean(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "rounds": rounds,
    }


def capture_graph(model, images):
    """Capture a fixed-shape replay graph on a side stream, as the SNN path does."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(images)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    static_out = None
    with torch.cuda.graph(graph):
        static_out = model(images)
    return graph, static_out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="results/snn_eval/w4-block-pc-quantized-checkpoint/"
        "quantized_checkpoint_w4_block_per_channel_fp32_io.pt",
    )
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--output", default="results/fair_qann_baseline.json")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("this benchmark requires a CUDA device")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = SCRIPT_DIR.parent / checkpoint_path
    model = evaluation.load_quantized_checkpoint(checkpoint_path)
    model = model.eval().to(device)

    images = torch.randn(args.batch, 3, 224, 224, device=device)
    # Built outside inference_mode: torch.compile refuses to consume inference tensors
    # ("Inplace update to inference tensor outside InferenceMode"), so the fp16 input
    # for the compile rung has to be an ordinary tensor.
    images_h = images.half().clone()
    results: dict[str, dict] = {}

    # Materialize every random operand up front: capturing a CUDA graph rebinds the
    # philox offset, so a later torch.randint on the default generator raises
    # "Offset increment outside graph capture encountered unexpectedly".
    shapes = [
        ("qkv", 197, 2304, 768),
        ("proj", 197, 768, 768),
        ("fc1", 197, 3072, 768),
        ("fc2", 197, 768, 3072),
    ]
    gemm_operands = {}
    for name, m, n, k in shapes:
        gemm_operands[name] = {
            "shape": (m, n, k),
            "a8": torch.randint(-8, 8, (m, k), dtype=torch.int8, device=device),
            "b8": torch.randint(-8, 8, (k, n), dtype=torch.int8, device=device),
            "ah": torch.randn(m, k, device=device, dtype=torch.float16),
            "bh": torch.randn(k, n, device=device, dtype=torch.float16),
        }

    def record(name: str, stats: dict, note: str = "") -> None:
        results[name] = dict(stats, note=note)
        print(
            f"{name:22s} {stats['median_ms']:8.3f} ms (min {stats['min_ms']:7.3f}) {note}"
        )

    print(f"device: {torch.cuda.get_device_name(0)}  batch={args.batch}\n")

    # torch.compile runs FIRST and deliberately before any inference_mode region: once
    # this process has produced inference tensors, inductor refuses to trace ("Inplace
    # update to inference tensor outside InferenceMode"). This rung is the one that
    # matters most for fairness -- 58.4% of the graph-fp16 QANN's device time is the
    # unfused DyHT/quantizer elementwise chain, which our SNN kernels already fuse into
    # their GEMM epilogue.
    if not args.skip_compile:
        for mode in ("max-autotune", "reduce-overhead"):
            name = f"compile-fp16-{mode}"
            try:
                with torch.no_grad():
                    compiled = torch.compile(
                        evaluation.load_quantized_checkpoint(checkpoint_path)
                        .eval()
                        .to(device)
                        .half(),
                        mode=mode,
                    )
                    record(
                        name,
                        timed(lambda: compiled(images_h), args.rounds, warmup=8),
                        "inductor fusion of the DyHT/quantizer elementwise chains",
                    )
                del compiled
                torch.compiler.reset()
            except Exception as error:  # noqa: BLE001 - a failed rung is data
                print(f"{name:22s} SKIPPED ({type(error).__name__}: {error})")
                results[name] = {"error": f"{type(error).__name__}: {error}"}

    with torch.inference_mode():
        # --- rung 1/2: eager fp32 with TF32 off then on -------------------------
        for tf32, name in ((False, "eager-fp32"), (True, "eager-tf32")):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
            record(name, timed(lambda: model(images), args.rounds))

        # --- rung 3: eager fp16 -------------------------------------------------
        torch.backends.cuda.matmul.allow_tf32 = True
        model_h = evaluation.load_quantized_checkpoint(checkpoint_path).eval().to(device)
        model_h = model_h.half()
        record("eager-fp16", timed(lambda: model_h(images_h), args.rounds))

        # --- rung 4/5: CUDA graph replay ---------------------------------------
        graph32, _ = capture_graph(model, images)
        record(
            "graph-tf32",
            timed(graph32.replay, args.rounds),
            "launch overhead removed",
        )
        graph16, _ = capture_graph(model_h, images_h)
        record(
            "graph-fp16",
            timed(graph16.replay, args.rounds),
            "launch overhead removed",
        )

        # --- rung 6: INT8 IMMA for the block Linears ---------------------------
        # The checkpoint's block Linears already hold W4 codes times a per-output-
        # channel scale, so they fit s8 exactly. Time the pure GEMM ladder at the real
        # shapes to bound what an integer QANN backend would cost, independent of the
        # elementwise chain around it.
        gemm_stats = {}
        for name, _, _, _ in shapes:
            op = gemm_operands[name]
            m, n, k = op["shape"]
            try:
                stats8 = timed(lambda: torch._int_mm(op["a8"], op["b8"]), args.rounds)
            except Exception as error:  # noqa: BLE001 - a failed rung is data
                stats8 = {"error": f"{type(error).__name__}: {error}"}
            statsh = timed(lambda: torch.mm(op["ah"], op["bh"]), args.rounds)
            gemm_stats[name] = {"int8": stats8, "fp16": statsh, "shape": [m, n, k]}
            i8 = stats8.get("median_ms")
            print(
                f"  gemm {name:5s} M{m} N{n} K{k}: "
                f"int8 {'n/a' if i8 is None else f'{i8:.4f}'} ms  "
                f"fp16 {statsh['median_ms']:.4f} ms"
            )
        per_block_int8 = sum(
            g["int8"]["median_ms"]
            for g in gemm_stats.values()
            if "median_ms" in g["int8"]
        )
        per_block_fp16 = sum(g["fp16"]["median_ms"] for g in gemm_stats.values())
        print(
            f"\n  12-block GEMM-only launch-bound cost: int8 {12 * per_block_int8:.3f} ms,"
            f" fp16 {12 * per_block_fp16:.3f} ms"
        )
        results["gemm_ladder"] = {
            "per_shape": gemm_stats,
            "twelve_block_int8_ms": 12 * per_block_int8,
            "twelve_block_fp16_ms": 12 * per_block_fp16,
        }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = SCRIPT_DIR.parent / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "batch": args.batch,
        "checkpoint": str(checkpoint_path),
        "results": results,
    }
    output_path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {output_path}")

    fair = min(
        (
            value["median_ms"]
            for key, value in results.items()
            if key != "gemm_ladder" and "median_ms" in value
        ),
        default=None,
    )
    if fair is not None:
        print(f"\nFAIR QANN TARGET (best rung): {fair:.3f} ms")
        print(f"  => each of 4 SNN timesteps must cost < {fair / 4:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
