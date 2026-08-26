#!/usr/bin/env python
"""Calibrate the project's bytes -> time exchange rate on a real end-to-end A/B.

Every remaining optimization argument in docs/T4_BEATS_QANN_PLAN.md is denominated in
DRAM bytes: WS-2 claims ~460-506 -> ~286 MB/step and converts that to ~150-250 us/step.
But the profile shows achieved bandwidth tracking CTA count almost linearly (48 CTA ->
163-194 GB/s, 1872 CTA -> 1045 GB/s), which is the signature of memory-level-parallelism
starvation rather than a saturated DRAM. Under starvation, removing bytes from a kernel
that is already short on parallelism buys far less than the byte ratio suggests.

The AA auxiliary outputs are the ideal probe: `emit_auxiliary_outputs=False` is already
implemented and already selected by the deploy path (deploy_runtime.py:2342), it removes
a large, exactly known number of bytes (the int32 score accumulator and the int8
attention frame) and it changes nothing else -- same kernel, same geometry, same CTA
count, same math. Yet every retained profile in results/profiles/ was captured with
aux=true, so the end-to-end effect has never actually been measured.

The slope this prints (us saved per MB/step removed) is the number every later byte
argument must be multiplied by. If it comes out far below the DRAM-rate expectation,
WS-2's projected gain has to be revised down before any kernel is written for it.

  CUDA_VISIBLE_DEVICES=5 python scripts/benchmark_aa_aux_bytes_calibration.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
import torch_extension.imma_aa as imma_aa  # noqa: E402
from cuda_graph_inference import FixedHorizonCUDAGraph  # noqa: E402

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def force_aux(enabled: bool):
    """Wrap the AA step so the deploy path's hardcoded flag is overridden.

    Returns a restore callable. This only ever touches the benchmark process: the deploy
    contract at deploy_runtime.py:2342 keeps passing False.
    """
    original = imma_aa.imma_aa_after_attn_pack_step_

    def wrapper(*args, **kwargs):
        kwargs["emit_auxiliary_outputs"] = enabled
        return original(*args, **kwargs)

    imma_aa.imma_aa_after_attn_pack_step_ = wrapper
    return lambda: setattr(imma_aa, "imma_aa_after_attn_pack_step_", original)


def aux_bytes_per_step(runtime) -> dict:
    """Sum the byte footprint of the auxiliary tensors actually allocated per timestep."""
    totals = {"score": 0, "attention_frame": 0, "blocks": 0}
    slots = getattr(runtime, "_native_aa_states", None) or {}
    for state in slots.values():
        inner = getattr(state, "state", state)
        for field, key in (("score_accumulator", "score"),
                           ("attention_frame", "attention_frame")):
            tensor = getattr(inner, field, None)
            if torch.is_tensor(tensor):
                totals[key] += tensor.numel() * tensor.element_size()
        totals["blocks"] += 1
    totals["total"] = totals["score"] + totals["attention_frame"]
    return totals


def time_replay(runner, horizon: int, rounds: int, warmup: int = 5) -> dict:
    for _ in range(warmup):
        runner.replay(horizon=horizon)
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        runner.replay(horizon=horizon)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def build(checkpoint: Path, horizon: int, device, seed: int, data: Path):
    qann = evaluation.load_quantized_checkpoint(checkpoint).to(device).eval()
    runtime_args = SimpleNamespace(
        bitpack_backend="native_w4a2",
        model_timesteps=8,
        realization_steps=2,
        native_dyht_stbif=True,
        native_aa_output_pack=True,
        native_w4_fc1_stbif=True,
        native_w4_proj_residual_dyht_stbif=False,
    )
    runtime, snn = graph_benchmark.make_snn(
        qann, "snn_sparse_bitpack", runtime_args, device, role="aux_calibration"
    )
    samples, _ = graph_benchmark.load_samples(data, 1, seed, device)
    runner = FixedHorizonCUDAGraph.capture(
        snn, samples[0]["images"], horizon, warmup_requests=5
    )
    return runtime, runner


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/aa_aux_bytes_calibration.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Both graphs are captured up front; the aux flag is baked in at capture time, so
    # after this point the two arms differ only in which kernels the replay runs.
    restore = force_aux(False)
    try:
        runtime_off, runner_off = build(
            args.checkpoint, args.horizon, device, args.seed, args.data)
    finally:
        restore()
    restore = force_aux(True)
    try:
        runtime_on, runner_on = build(
            args.checkpoint, args.horizon, device, args.seed, args.data)
    finally:
        restore()

    # Paired, interleaved sampling. The first attempt used three sequential blocks and
    # the two aux-off blocks disagreed by 222 us -- more than the effect being measured --
    # because the clocks drift over the run. Alternating within a pair and differencing
    # each pair removes that drift instead of averaging over it.
    for _ in range(20):
        runner_off.replay(horizon=args.horizon)
        runner_on.replay(horizon=args.horizon)
    torch.cuda.synchronize()

    def one(runner):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        runner.replay(horizon=args.horizon)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    off_samples, on_samples, diffs = [], [], []
    for index in range(args.rounds):
        # swap order every other pair so any first-in-pair bias cancels
        if index % 2 == 0:
            a, b = one(runner_off), one(runner_on)
        else:
            b, a = one(runner_on), one(runner_off)
        off_samples.append(a)
        on_samples.append(b)
        diffs.append(b - a)

    mean_diff = statistics.fmean(diffs)
    sem = (statistics.stdev(diffs) / len(diffs) ** 0.5) if len(diffs) > 1 else 0.0
    results = {
        "aux-off": {"median_ms": statistics.median(off_samples),
                    "min_ms": min(off_samples),
                    "stdev_ms": statistics.stdev(off_samples)},
        "aux-on": {"median_ms": statistics.median(on_samples),
                   "min_ms": min(on_samples),
                   "stdev_ms": statistics.stdev(on_samples)},
        "paired_delta_ms": {"mean": mean_diff, "sem": sem, "n": len(diffs)},
    }
    byte_report = {"aux-on": aux_bytes_per_step(runtime_on),
                   "aux-off": aux_bytes_per_step(runtime_off)}
    print(f"{'aux-off':20s} T{args.horizon} {results['aux-off']['median_ms']:8.4f} ms "
          f"(min {results['aux-off']['min_ms']:.4f}, sd {results['aux-off']['stdev_ms']:.4f})")
    print(f"{'aux-on':20s} T{args.horizon} {results['aux-on']['median_ms']:8.4f} ms "
          f"(min {results['aux-on']['min_ms']:.4f}, sd {results['aux-on']['stdev_ms']:.4f})")
    print(f"\npaired delta (on - off): {mean_diff * 1000:+.1f} +- {sem * 1000:.1f} us "
          f"over T{args.horizon}, n={len(diffs)} pairs")

    off = results["aux-off"]["median_ms"]
    on = results["aux-on"]["median_ms"]
    drift = sem            # the paired SEM is now the honest uncertainty
    delta_ms = mean_diff
    # aux-off still ALLOCATES the tensors; it just does not write them. The traffic
    # delta is therefore the written footprint, which is the attention frame only --
    # the int32 score accumulator is persistent AA state and is written either way.
    delta_mb_per_step = byte_report["aux-on"]["attention_frame"] / 1e6
    delta_mb_total = delta_mb_per_step * args.horizon
    significant = abs(mean_diff) > 2 * sem

    print(f"aux traffic removed: {delta_mb_per_step:.2f} MB/step "
          f"-> {delta_mb_total:.2f} MB over T{args.horizon}")
    print(f"  (allocation is identical in both arms: "
          f"{byte_report['aux-off']['total'] / 1e6:.2f} MB resident either way)")
    if not significant:
        print(f"\nRESULT: NOT SIGNIFICANT (|delta| {abs(mean_diff) * 1000:.1f} us "
              f"< 2 SEM = {2 * sem * 1000:.1f} us).")
        print("The aux writes are below this harness's resolution, which is itself the "
              "finding: removing ~5.6 MB/step from a starved kernel buys no measurable "
              "time. Byte-denominated projections for low-CTA kernels should be "
              "discounted to ~0.")
        slope = None
    else:
        slope = delta_ms * 1000 / delta_mb_total
        dram = 1000.0 / 955.0
        print(f"\nMEASURED SLOPE:      {slope:.3f} us per MB")
        print(f"DRAM-rate slope:     {dram:.3f} us per MB (955 GB/s)")
        print(f"realization:         {100 * slope / dram:.1f}% of the DRAM-rate expectation")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1,
        "experiment": "aa_auxiliary_output_bytes_to_time_calibration",
        "horizon": args.horizon,
        "rounds": args.rounds,
        "timings_ms": results,
        "aux_tensor_bytes": byte_report,
        "aux_mb_per_step": delta_mb_per_step,
        "delta_ms_total": delta_ms,
        "paired_sem_ms": sem,
        "significant_at_2sem": significant,
        "us_per_mb": slope,
        "dram_us_per_mb": 1000.0 / 955.0,
    }, indent=2) + "\n")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
