#!/usr/bin/env python
"""Decide WS-2 (state layout) vs WS-3 (kernel structure) priority WITHOUT ncu.

The plan's step 4 wants ncu counters (dram throughput, achieved occupancy, stall
reasons) to decide which workstream leads. ncu needs a root module reload
(RmProfilingAdminOnly is back to 1 after the reboot), so instead this reconstructs the
same decision from three things a non-root user can measure:

  1. torch.profiler device self-time per kernel, per timestep (bucketing, as before);
  2. an occupancy-vs-time signature: sweep the AA kernel's runtime warp knob
     (BGEMM_IMMA_AA_FUSED_WARPS in {4,8,16}, which changes its CTA count 312/156/78) and
     watch whether wall time moves. If more CTAs -> faster, the kernel is
     parallelism/occupancy starved, and WS-3 (restructure for more CTAs) leads. If it
     does not move, it is bandwidth or latency bound and WS-2 (fewer bytes) leads;
  3. the bytes->time slope already measured (results/aa_aux_bytes_calibration.json,
     2.725 us/MB = 2.6x DRAM rate), which says byte removal on this kernel pays MORE
     than DRAM accounting, not less.

Together these answer the ncu question operationally: does adding parallelism to the
dominant kernel reduce wall time?

  CUDA_VISIBLE_DEVICES=5 python scripts/profile_snn_kernel_bound.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def _run_one_warp_setting(warps: str, horizon: int, rounds: int, seed: int,
                          data: str, checkpoint: str) -> dict:
    """Time a T-horizon replay with a fixed AA warp count, in a fresh process.

    The knob is read once via std::getenv and cached in the extension, so each setting
    needs its own process. The child prints a single json line.
    """
    child = f'''
import json, statistics, sys
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0, {str(SCRIPT_DIR)!r})
sys.path.insert(0, {str(REPO_DIR)!r})
import benchmark_cuda_graph_inference as gb
import eval_snn_timesteps as ev
from cuda_graph_inference import FixedHorizonCUDAGraph
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda:0")
with torch.inference_mode():
    qann = ev.load_quantized_checkpoint(Path({checkpoint!r})).to(dev).eval()
    a = SimpleNamespace(bitpack_backend="native_w4a2", model_timesteps=8,
        realization_steps=2, native_dyht_stbif=True, native_aa_output_pack=True,
        native_w4_fc1_stbif=True, native_w4_proj_residual_dyht_stbif=False)
    _rt, snn = gb.make_snn(qann, "snn_sparse_bitpack", a, dev, role="warp_sweep")
    s, _ = gb.load_samples(Path({data!r}), 1, {seed}, dev)
    r = FixedHorizonCUDAGraph.capture(snn, s[0]["images"], {horizon}, warmup_requests=5)
    for _ in range(25): r.replay(horizon={horizon})
    torch.cuda.synchronize()
    xs = []
    for _ in range({rounds}):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); r.replay(horizon={horizon}); e1.record(); torch.cuda.synchronize()
        xs.append(e0.elapsed_time(e1))
    print("RESULT " + json.dumps({{"median_ms": statistics.median(xs),
        "min_ms": min(xs), "stdev_ms": statistics.stdev(xs)}}))
'''
    env = dict(os.environ)
    env["BGEMM_IMMA_AA_FUSED_WARPS"] = warps
    proc = subprocess.run(
        [sys.executable, "-c", child], capture_output=True, text=True, env=env,
        timeout=1200,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise RuntimeError(
        f"warp={warps} child produced no result:\n{proc.stdout[-500:]}\n{proc.stderr[-800:]}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/snn_kernel_bound.json"
    )
    args = parser.parse_args()

    # AA warp knob: 4 -> 312 CTA (2 waves of 156), 8 -> 156 CTA (1.22 waves),
    # 16 -> 78 CTA. If the kernel is parallelism-starved, 4 is fastest; if bandwidth
    # or latency bound, the three are within noise.
    grid_ctas = {"4": 312, "8": 156, "16": 78}
    print(f"AA warp sweep (T{args.horizon}, {args.rounds} rounds each, fresh process per "
          "setting):\n")
    sweep = {}
    for warps in ("8", "4", "16"):  # 8 first = current default baseline
        stats = _run_one_warp_setting(
            warps, args.horizon, args.rounds, args.seed,
            str(args.data), str(args.checkpoint),
        )
        sweep[warps] = dict(stats, ctas=grid_ctas[warps])
        print(f"  warps={warps:>2s}  ({grid_ctas[warps]:3d} CTA)  "
              f"{stats['median_ms']:8.4f} ms  (min {stats['min_ms']:.4f}, "
              f"sd {stats['stdev_ms']:.4f})")

    base = sweep["8"]["median_ms"]
    best_warps = min(sweep, key=lambda w: sweep[w]["median_ms"])
    best = sweep[best_warps]["median_ms"]
    speedup = base / best
    spread = (max(s["median_ms"] for s in sweep.values())
              - min(s["median_ms"] for s in sweep.values()))
    noise = statistics.fmean([s["stdev_ms"] for s in sweep.values()])

    print(f"\nbest = warps {best_warps} ({sweep[best_warps]['ctas']} CTA), "
          f"{speedup:.3f}x vs the default 8-warp / 156-CTA build")
    print(f"spread across settings {spread * 1000:.1f} us; per-setting sd "
          f"~{noise * 1000:.1f} us")

    if spread > 3 * noise and speedup > 1.02:
        verdict = "parallelism/occupancy-starved"
        lead = ("WS-3 leads: the dominant AA kernel gets faster with more CTAs, so "
                "restructuring for occupancy (WS-3a/b) beats shaving bytes (WS-2). "
                "The one-env-var win is real and free.")
    elif spread <= 3 * noise:
        verdict = "bandwidth-or-latency-bound (CTA-insensitive)"
        lead = ("WS-2 leads for this kernel: adding CTAs does nothing, so it is limited "
                "by bytes or latency. Combined with the 2.725 us/MB byte slope, byte "
                "removal (WS-2) is the lever here; the AA-warp knob is not.")
    else:
        verdict = "mixed / inconclusive"
        lead = ("Signal is within noise-of-noise; rerun with more rounds or on a pinned "
                "clock before committing WS ordering.")

    print(f"\nVERDICT (AA kernel): {verdict}")
    print(lead)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1,
        "experiment": "snn_kernel_bound_proxy_for_ncu",
        "note": "ncu unavailable (RmProfilingAdminOnly=1 after reboot, needs root reload)",
        "horizon": args.horizon,
        "aa_warp_sweep": sweep,
        "best_warps": best_warps,
        "speedup_vs_default": speedup,
        "spread_ms": spread,
        "mean_stdev_ms": noise,
        "verdict": verdict,
        "workstream_lead": lead,
    }, indent=2) + "\n")
    print(f"\nWROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
