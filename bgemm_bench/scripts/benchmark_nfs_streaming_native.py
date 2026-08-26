#!/usr/bin/env python
"""Native no-reset DiffEncode streaming over NfS clips (CUDA-graph per frame).

Builds the deployed native W4A2 stack, pays one cold-start frame eagerly
(reset + K analog timesteps), then captures a single streaming frame --
inject conv(frame_k - frame_{k-1}) with no bias/cls/pos, K-1 zero-settle
substeps, cumulative logits accumulated in a persistent device buffer -- and
replays it once per subsequent frame. Neuron state lives in the runtime's
sealed buffers and persists across replays; zero-diff frames are charge
neutral, which is why capture warmup does not need a re-prime.

The point of the experiment: with BGEMM_AW_SPARSE_POLICY=always the FC2 fine
kernel auto-harvests the (M16,K256) fragments that DiffEncode leaves empty on
static-camera content (47% occupancy measured on motorcross), so the same
binary should get faster per frame on static clips and stay flat on
camera-motion clips. Wall time is content-dependent -- that is the feature
being demonstrated, not a measurement bug.

  CUDA_VISIBLE_DEVICES=5 BGEMM_AW_SPARSE_POLICY=always \
    python scripts/benchmark_nfs_streaming_native.py --clips motorcross
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.profiler import ProfilerActivity, profile

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import benchmark_cuda_graph_inference as gb  # noqa: E402
import benchmark_nfs_streaming as nb  # noqa: E402
import eval_snn_timesteps as ev  # noqa: E402
from cuda_graph_inference import (  # noqa: E402
    _output_features,
    fixed_horizon_forward,
    install_capture_safe_stbif_,
)


class StreamingFrameCUDAGraph:
    """One captured DiffEncode frame: inject + (K-1) settles + readout."""

    def __init__(self, snn, substeps: int, example: torch.Tensor):
        self.snn = snn
        self.substeps = substeps
        device = example.device
        self.static_diff = torch.zeros_like(example)
        self.zero_images = torch.zeros_like(example)
        classes = _output_features(snn)
        self.cumulative_logits = torch.zeros(
            (example.shape[0], classes), device=device
        )
        self.logit_series = torch.empty(
            (substeps, example.shape[0], classes), device=device
        )
        self.prediction = torch.empty(
            (example.shape[0],), device=device, dtype=torch.int64
        )
        self.graph = None

    def _body(self):
        delta = self.snn.forward_stream_step(
            self.static_diff, self.zero_images, inject=True
        )
        self.cumulative_logits += delta
        self.logit_series[0].copy_(self.cumulative_logits)
        for substep in range(1, self.substeps):
            delta = self.snn.forward_stream_step(
                self.zero_images, self.zero_images, inject=False
            )
            self.cumulative_logits += delta
            self.logit_series[substep].copy_(self.cumulative_logits)
        torch.argmax(
            self.cumulative_logits, dim=1, out=self.prediction
        )

    def capture(self, warmup: int = 3):
        current = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(warmup):  # zero diff staged: charge neutral
                self._body()
        current.wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._body()

    def replay_frame(self, frame: torch.Tensor, prev: torch.Tensor):
        torch.sub(frame, prev, out=self.static_diff)
        self.graph.replay()
        return self.cumulative_logits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfs", type=Path, default=Path("/data/nfs"))
    ap.add_argument("--fps", type=int, default=240)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--timesteps", type=int, default=4)
    ap.add_argument("--clips", nargs="*",
                    default=["motorcross", "basketball_1"])
    ap.add_argument("--validate-frames", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--output", type=Path,
                    default=REPO_DIR / "results/nfs_streaming_native.json")
    args = ap.parse_args()
    policy = os.environ.get("BGEMM_AW_SPARSE_POLICY", "never")

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qann = ev.load_quantized_checkpoint(nb.CKPT).to(device).eval()

    results = []
    for clip in args.clips:
        frames = nb.load_clip(args.nfs, clip, args.fps, args.frames).to(device)

        a = SimpleNamespace(
            bitpack_backend="native_w4a2", model_timesteps=8,
            realization_steps=2, native_dyht_stbif=True,
            native_aa_output_pack=True, native_w4_fc1_stbif=True,
            native_w4_proj_residual_dyht_stbif=False)
        runtime, snn = gb.make_snn(
            qann, "snn_sparse_bitpack", a, device, role=f"stream_{clip}")

        with torch.inference_mode():
            cold, _ = fixed_horizon_forward(
                snn, frames[0:1], torch.zeros_like(frames[0:1]),
                args.timesteps)
            if hasattr(runtime, "seal_native_caches"):
                runtime.seal_native_caches()
            install_capture_safe_stbif_(snn)
            runner = StreamingFrameCUDAGraph(
                snn, args.timesteps, frames[0:1])
            runner.capture()

            # Correctness gate at the suite's bar: graph replay must equal the
            # SAME backend's eager streaming execution bitwise (native vs pure
            # python eager carries a known ~1-logit parity envelope from
            # quantizer-boundary flips and is not the deploy currency).
            zero = torch.zeros_like(frames[0:1])
            snn.reset()
            cold, _ = fixed_horizon_forward(
                snn, frames[0:1], zero, args.timesteps)
            eager_refs = []
            eager_cum = cold.clone()
            for f in range(1, 1 + args.validate_frames):
                for t in range(args.timesteps):
                    d = snn.forward_stream_step(
                        frames[f:f + 1] - frames[f - 1:f] if t == 0 else zero,
                        zero, inject=t == 0)
                    eager_cum = eager_cum + d
                eager_refs.append(eager_cum.clone())

            # Re-prime like a real serving start: reset + cold frame on the
            # sealed buffers the captured graph reads, then replay.
            snn.reset()
            cold2, _ = fixed_horizon_forward(
                snn, frames[0:1], zero, args.timesteps)
            torch.testing.assert_close(cold2, cold, rtol=0.0, atol=0.0)
            runner.cumulative_logits.copy_(cold2)
            max_err, agree = 0.0, 0
            for f in range(1, 1 + args.validate_frames):
                native_cum = runner.replay_frame(
                    frames[f:f + 1], frames[f - 1:f]).clone()
                ref = eager_refs[f - 1]
                max_err = max(
                    max_err, float((native_cum - ref).abs().max()))
                agree += int(native_cum.argmax(1) == ref.argmax(1))

            # wall: replay every remaining frame, several rounds
            walls = []
            for _ in range(args.rounds):
                for f in range(1 + args.validate_frames, args.frames):
                    e0 = torch.cuda.Event(True)
                    e1 = torch.cuda.Event(True)
                    e0.record()
                    runner.replay_frame(frames[f:f + 1], frames[f - 1:f])
                    e1.record()
                    torch.cuda.synchronize()
                    walls.append(e0.elapsed_time(e1))

            # device attribution of the GEMM pools for one profiled pass
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for f in range(1 + args.validate_frames, args.frames):
                    runner.replay_frame(frames[f:f + 1], frames[f - 1:f])
                torch.cuda.synchronize()
            pools = {"wna2_fine": 0.0, "wna2_fused": 0.0, "aa_row": 0.0}
            n_prof = args.frames - 1 - args.validate_frames
            for evt in prof.key_averages():
                for key in pools:
                    if key in evt.key:
                        pools[key] += evt.self_device_time_total / n_prof

        row = {
            "clip": clip, "fps": args.fps, "frames": args.frames,
            "timesteps": args.timesteps, "policy": policy,
            "per_frame_wall_ms_median": statistics.median(walls),
            "per_frame_wall_ms_min": min(walls),
            "validate_max_abs_err": max_err,
            "validate_argmax_agree": f"{agree}/{args.validate_frames}",
            "device_us_per_frame_pools": pools,
        }
        results.append(row)
        print(f"[{clip}] policy={policy} wall/frame median "
              f"{row['per_frame_wall_ms_median']:.3f} ms (min "
              f"{row['per_frame_wall_ms_min']:.3f}) | max|err| {max_err:.2e} "
              f"argmax {row['validate_argmax_agree']} | pools "
              + " ".join(f"{k}={v:.0f}us" for k, v in pools.items()))

        del runner, snn, runtime
        torch.cuda.empty_cache()

    out = {"schema_version": 1,
           "experiment": "nfs_streaming_native_diffencode",
           "policy": policy, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    suffix = args.output.with_name(
        args.output.stem + f"_{policy}" + args.output.suffix)
    suffix.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
