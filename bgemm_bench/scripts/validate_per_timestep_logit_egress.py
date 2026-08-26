#!/usr/bin/env python
"""Verify the per-timestep logit contract: correct, and free.

The elastic-inference claim rests on each timestep emitting an observable answer. Until
now `_fixed_horizon_static_forward_` accumulated into a single buffer and reduced once at
the end, so a T-step replay never materialized l_1..l_{T-1}: the published T1..T4 points
were four independent fixed-horizon captures, which is not the same thing and would not
survive review.

The fix writes a [horizon, batch, classes] series instead. Two things have to be true for
it to be admissible, and both are checked here rather than asserted:

  1. every row equals what a separate capture at that horizon produces, bit for bit --
     otherwise the series is a different computation than the one previously published;
  2. it costs approximately nothing -- the plan's own go/no-go is that the contract must
     not add more than 20 us, or every downstream number has to absorb it.

  CUDA_VISIBLE_DEVICES=5 python scripts/validate_per_timestep_logit_egress.py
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
from cuda_graph_inference import FixedHorizonCUDAGraph  # noqa: E402

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def build(checkpoint: Path, horizon: int, device, images):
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
    _runtime, snn = graph_benchmark.make_snn(
        qann, "snn_sparse_bitpack", runtime_args, device, role=f"egress_t{horizon}"
    )
    return FixedHorizonCUDAGraph.capture(snn, images, horizon, warmup_requests=5)


def timed(runner, horizon: int, rounds: int, warmup: int = 20) -> list[float]:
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
    return samples


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/per_timestep_logit_egress.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    samples, source_indices = graph_benchmark.load_samples(args.data, 1, args.seed, device)
    images = samples[0]["images"]

    # The T-horizon runner now exposes every row; a runner captured at horizon t is the
    # independent reference for row t.
    full = build(args.checkpoint, args.horizon, device, images)
    full.replay(horizon=args.horizon)
    torch.cuda.synchronize()
    series = [full.logits_at(t).clone() for t in range(1, args.horizon + 1)]

    rows = []
    all_exact = True
    for t in range(1, args.horizon + 1):
        runner = build(args.checkpoint, t, device, images)
        reference, _ = runner.replay(horizon=t)
        torch.cuda.synchronize()
        reference = reference.clone()
        exact = bool(torch.equal(series[t - 1], reference))
        max_abs = float((series[t - 1] - reference).abs().max())
        agree = int(series[t - 1].argmax(1).item() == reference.argmax(1).item())
        all_exact &= exact
        rows.append({"timestep": t, "bitwise_exact": exact,
                     "max_abs_diff": max_abs, "argmax_agrees": bool(agree)})
        print(f"  t={t}: bitwise_exact={exact}  max|diff|={max_abs:.3e}  "
              f"argmax agrees={bool(agree)}")
        del runner
        torch.cuda.empty_cache()

    # Cost: compare the series-writing runner against one that accumulates in place,
    # which is what the code did before. Paired and interleaved, because the effect is
    # expected to be near zero and a sequential A/B drifts by more than that (see
    # results/aa_aux_bytes_calibration.json).
    import cuda_graph_inference as cgi

    original = cgi._fixed_horizon_static_forward_

    def accumulate_in_place(snn, ingress, execution, zero, logit_series, prediction, h):
        execution.copy_(ingress)
        snn.reset()
        target = logit_series[h - 1]
        target.copy_(snn.forward_step(execution, zero, 0))
        for timestep in range(1, h):
            target.add_(snn.forward_step(execution, zero, timestep))
        torch.argmax(target, dim=1, out=prediction)

    cgi._fixed_horizon_static_forward_ = accumulate_in_place
    try:
        old_runner = build(args.checkpoint, args.horizon, device, images)
    finally:
        cgi._fixed_horizon_static_forward_ = original

    for _ in range(20):
        full.replay(horizon=args.horizon)
        old_runner.replay(horizon=args.horizon)
    torch.cuda.synchronize()

    def one(runner):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        runner.replay(horizon=args.horizon)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    diffs, new_s, old_s = [], [], []
    for index in range(args.rounds):
        if index % 2 == 0:
            b, a = one(old_runner), one(full)
        else:
            a, b = one(full), one(old_runner)
        new_s.append(a)
        old_s.append(b)
        diffs.append(a - b)
    mean = statistics.fmean(diffs)
    sem = statistics.stdev(diffs) / len(diffs) ** 0.5

    print(f"\naccumulate-in-place (old): {statistics.median(old_s):8.4f} ms")
    print(f"per-timestep series (new): {statistics.median(new_s):8.4f} ms")
    print(f"paired cost of the contract: {mean * 1000:+.1f} +- {sem * 1000:.1f} us "
          f"over T{args.horizon}, n={len(diffs)}")
    verdict = "PASS" if abs(mean) * 1000 < 20 else "FAIL"
    print(f"\ncontract correctness: {'PASS' if all_exact else 'FAIL'} "
          f"(all {args.horizon} rows bitwise equal to an independent capture)")
    print(f"contract cost gate  : {verdict} (plan's go/no-go is < 20 us)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1,
        "experiment": "per_timestep_logit_egress",
        "horizon": args.horizon,
        "source_index": source_indices[0],
        "rows": rows,
        "all_rows_bitwise_exact": all_exact,
        "old_median_ms": statistics.median(old_s),
        "new_median_ms": statistics.median(new_s),
        "paired_cost_ms": mean,
        "paired_sem_ms": sem,
        "cost_gate_pass": verdict == "PASS",
    }, indent=2) + "\n")
    print(f"WROTE {args.output}")
    return 0 if (all_exact and verdict == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
