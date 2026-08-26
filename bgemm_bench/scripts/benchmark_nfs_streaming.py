#!/usr/bin/env python
"""NfS streaming benchmark: QANN vs SNN-now vs SNN no-reset frame-diff (VISTREAM-style).

Per clip (240fps Need-for-Speed sequences), three setups over the same frames:

  qann      one full forward per frame (fp16 CUDA-graph replay; the canonical
            compile-fp16 number 1.124 ms is reported alongside for reference);
  snn_now   the current deploy contract: per frame reset + T analog timesteps
            (wall from the native fixed-horizon graph replayed on real frames;
            sparsity from the eager reference with hooks);
  snn_diff  VISTREAM DiffEncode: state is NEVER reset after the first frame;
            each new frame injects (frame_k - frame_{k-1}) through the patch
            embed with no bias / no cls / no pos re-injection (those charges
            were delivered once at cold start), followed by K-1 zero-settle
            steps. Charge conservation makes the cumulative logits converge to
            the QANN of the current frame at equilibrium.

Stats reported per clip:
  1. per-frame average wall time (graph replay for qann/snn_now; snn_diff runs
     the identical kernel schedule as snn_now minus the captured reset, so its
     graph wall is the same number -- stated, not re-measured);
  2. per-timestep activation sparsity (zero fraction of every block-Linear
     input, element-weighted), split cold-start frame vs steady-state frames.

  CUDA_VISIBLE_DEVICES=5 python scripts/benchmark_nfs_streaming.py --frames 16
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision.transforms as T
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import benchmark_cuda_graph_inference as gb  # noqa: E402
import eval_snn_timesteps as ev  # noqa: E402
from cuda_graph_inference import (  # noqa: E402
    FixedHorizonCUDAGraph,
    QANNCUDAGraph,
)

CKPT = (REPO_DIR / "results/snn_eval/w4-block-pc-quantized-checkpoint"
        / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt")
CLIPS = ["airboard_1", "basketball_1", "airplane_landing", "dog_1",
         "motorcross", "soccer_ball"]
SETTLE_T = 7  # any t >= realization_steps: no bias, no cls/pos re-injection


def load_clip(root: Path, name: str, fps: int, frames: int) -> torch.Tensor:
    seq = root / name / str(fps) / name
    files = sorted(seq.glob("*.jpg"))[:frames]
    if len(files) < frames:
        raise FileNotFoundError(f"{seq}: only {len(files)} frames")
    tf = T.Compose([T.Resize(248, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(224), T.ToTensor(),
                    T.Normalize((0.5,) * 3, (0.5,) * 3)])
    return torch.stack([tf(Image.open(f).convert("RGB")) for f in files])


class SparsityMeter:
    def __init__(self):
        self.acc = {}   # (frame, step) -> [nonzero, total]

    def hook(self, name, frame, step, x):
        key = (frame, step)
        entry = self.acc.setdefault(key, [0, 0])
        entry[0] += int((x != 0).sum())
        entry[1] += x.numel()

    def table(self):
        return {k: 1.0 - (v[0] / v[1]) for k, v in sorted(self.acc.items())}


def run_snn_modes(qann, images_cpu, timesteps, device, meter_now, meter_diff):
    """Eager reference (runtime=None) for both SNN modes; returns predictions."""
    frames = images_cpu.shape[0]
    snn = ev.SNNQViT(qann, timesteps=max(frames * timesteps + 8, 16),
                     realization_steps=2, encoding="analog", runtime=None,
                     name="").to(device).eval()
    state = {"meter": None, "frame": 0, "step": 0}
    orig = ev.DeltaLinear.forward

    def instrumented(self, x_delta, timestep):
        if state["meter"] is not None and self.name.startswith("blocks."):
            state["meter"].hook(self.name, state["frame"], state["step"], x_delta)
        return orig(self, x_delta, timestep)

    ev.DeltaLinear.forward = instrumented
    preds = {"snn_now": [], "snn_diff": []}
    try:
        with torch.inference_mode():
            # ---- snn_now: reset per frame, T analog steps -----------------
            state["meter"] = meter_now
            for f in range(frames):
                img = images_cpu[f:f + 1].to(device)
                zero = torch.zeros_like(img)
                snn.reset()
                cum = None
                for t in range(timesteps):
                    state["frame"], state["step"] = f, t
                    d = snn.forward_step(img, zero, t)
                    cum = d if cum is None else cum + d
                preds["snn_now"].append(int(cum.argmax(1)))

            # ---- snn_diff: reset once; frame k>0 injects the pixel diff ----
            state["meter"] = meter_diff
            snn.reset()
            cum = None
            prev = None
            for f in range(frames):
                img = images_cpu[f:f + 1].to(device)
                zero = torch.zeros_like(img)
                for t in range(timesteps):
                    state["frame"], state["step"] = f, t
                    if f == 0:
                        d = snn.forward_step(img, zero, t)
                    else:
                        # DiffEncode: inject conv(frame_k - frame_{k-1}) on the
                        # first substep, zero-settle afterwards (see
                        # SNNQViT.forward_stream_step for the charge argument).
                        d = snn.forward_stream_step(
                            img - prev if t == 0 else zero, zero, inject=t == 0
                        )
                    cum = d if cum is None else cum + d
                preds["snn_diff"].append(int(cum.argmax(1)))
                prev = img
    finally:
        ev.DeltaLinear.forward = orig
    del snn
    torch.cuda.empty_cache()
    return preds


def timed_replays(runner, frames_gpu, horizon, rounds=3):
    walls = []
    with torch.inference_mode():
        for _ in range(2):
            runner.replay(images=frames_gpu[0:1], horizon=horizon)
        torch.cuda.synchronize()
        for _ in range(rounds):
            for f in range(frames_gpu.shape[0]):
                e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
                e0.record()
                runner.replay(images=frames_gpu[f:f + 1], horizon=horizon)
                e1.record(); torch.cuda.synchronize()
                walls.append(e0.elapsed_time(e1))
    return statistics.median(walls), statistics.mean(walls)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nfs", type=Path, default=Path("/data/nfs"))
    ap.add_argument("--fps", type=int, default=240)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--timesteps", type=int, default=4)
    ap.add_argument("--clips", nargs="*", default=CLIPS)
    ap.add_argument("--output", type=Path,
                    default=REPO_DIR / "results/nfs_streaming.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qann = ev.load_quantized_checkpoint(CKPT).to(device).eval()

    # QANN fp16 graph (same capture machinery as the fair-baseline harness).
    qann_h = ev.load_quantized_checkpoint(CKPT).to(device).eval().half()
    with torch.inference_mode():
        qgraph = QANNCUDAGraph.capture(
            qann_h,
            torch.zeros(1, 3, 224, 224, device=device, dtype=torch.half),
            warmup_requests=3,
        )

    # SNN native fixed-horizon graph (reset inside; wall for snn_now).
    a = SimpleNamespace(bitpack_backend="native_w4a2", model_timesteps=8,
                        realization_steps=2, native_dyht_stbif=True,
                        native_aa_output_pack=True, native_w4_fc1_stbif=True,
                        native_w4_proj_residual_dyht_stbif=False)
    _rt, snn_native = gb.make_snn(qann, "snn_sparse_bitpack", a, device,
                                  role="nfs")
    seed_img = torch.zeros(1, 3, 224, 224, device=device)
    runner = FixedHorizonCUDAGraph.capture(snn_native, seed_img,
                                           args.timesteps, warmup_requests=5)

    results = []
    for clip in args.clips:
        try:
            frames_cpu = load_clip(args.nfs, clip, args.fps, args.frames)
        except FileNotFoundError as e:
            print(f"skip {clip}: {e}")
            continue
        frames_gpu = frames_cpu.to(device)

        # 1) wall times on real frames
        frames_half = frames_gpu.half()
        with torch.inference_mode():
            qw = []
            for _ in range(2):
                qgraph.replay(images=frames_half[0:1])
            torch.cuda.synchronize()
            for r in range(3):
                for f in range(frames_cpu.shape[0]):
                    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
                    e0.record()
                    qgraph.replay(images=frames_half[f:f + 1])
                    e1.record()
                    torch.cuda.synchronize()
                    qw.append(e0.elapsed_time(e1))
        qann_wall = statistics.median(qw)
        snn_wall, _ = timed_replays(runner, frames_gpu, args.timesteps)

        # 2) sparsity from the eager reference
        meter_now, meter_diff = SparsityMeter(), SparsityMeter()
        preds = run_snn_modes(qann, frames_cpu, args.timesteps, device,
                              meter_now, meter_diff)

        def per_step(meter, frame_sel):
            out = {}
            for (f, t), z in meter.table().items():
                if frame_sel(f):
                    out.setdefault(t, []).append(z)
            return {t: statistics.mean(v) for t, v in sorted(out.items())}

        row = {
            "clip": clip, "fps": args.fps, "frames": frames_cpu.shape[0],
            "timesteps": args.timesteps,
            "qann_wall_ms_graph_fp16": qann_wall,
            "qann_wall_ms_compile_fp16_reference": 1.1242,
            "snn_now_wall_ms": snn_wall,
            "snn_diff_wall_ms_note":
                "identical kernel schedule to snn_now (reset is a captured t0 "
                "overwrite, not a separate cost); dense kernels are content-"
                "independent so wall == snn_now until sparsity is exploited",
            "sparsity_now_per_step": per_step(meter_now, lambda f: True),
            "sparsity_diff_cold_per_step": per_step(meter_diff, lambda f: f == 0),
            "sparsity_diff_steady_per_step":
                per_step(meter_diff, lambda f: f >= 1),
            "pred_agreement_now_vs_diff": statistics.mean(
                int(a == b) for a, b in
                zip(preds["snn_now"], preds["snn_diff"])),
        }
        results.append(row)
        sn = row["sparsity_now_per_step"]
        sd = row["sparsity_diff_steady_per_step"]
        print(f"\n[{clip}] qann {qann_wall:.3f} ms | snn_now(T{args.timesteps}) "
              f"{snn_wall:.3f} ms | pred-agree {row['pred_agreement_now_vs_diff']:.2f}")
        print("  step      :", "  ".join(f"t{t+1}" for t in sn))
        print("  now  zero%:", "  ".join(f"{100*z:.1f}" for z in sn.values()))
        print("  diff zero%:", "  ".join(f"{100*z:.1f}" for z in sd.values()),
              "(steady, frames>=2)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"schema_version": 1, "experiment": "nfs_streaming_three_setups",
         "results": results}, indent=2) + "\n")
    print(f"\nWROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
