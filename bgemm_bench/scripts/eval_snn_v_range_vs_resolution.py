#!/usr/bin/env python
"""Separate the two things my earlier state-precision test conflated.

`eval_snn_state_precision.py` fixed the fixed-point RANGE at +-1152 theta and then cut
bits, which made the QUANTUM coarse (int14 -> 0.14 theta). It broke on resolution, not on
range, yet I read it as "V needs 16 bits". That is wrong: a 6-level quantizer only needs
fine resolution in the [0,1) theta firing band; the huge V/theta excursions are saturated
neurons whose exact value does not affect the output.

This sweeps the two knobs independently:
  RANGE R  -- clamp V/theta to [-R, R]. Small R only hurts if a clamped (saturated)
              neuron later un-saturates within the horizon, which is rare.
  BITS n   -- quantize the clamped V to n bits over [-R, R], quantum = 2R / 2**n.

The cell that matters: does (small R, few bits) -- e.g. R=8, 8 bits, quantum 0.06 theta,
1 byte/neuron -- preserve top-1? If yes, V fits in ~1 byte, the working set drops under
L2, and the 4.3x margin I declared dead is alive again.

Reference for a real integer executor: it keeps exact int32 charge and derives V, which
is lossless; rounding V directly (here) is strictly more damaging, so a pass here is a
safe lower bound.

  CUDA_VISIBLE_DEVICES=2 python scripts/eval_snn_v_range_vs_resolution.py --images 32
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import eval_snn_timesteps as evaluation  # noqa: E402

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
NEURONS = 23_739_648
L2_MB = 75.5
WEIGHT_MB = 42.5


class VPolicy:
    """Clamp V/theta to [-range, range] and optionally round to `bits` over that span."""

    def __init__(self, vrange: float | None, bits: int | None) -> None:
        self.vrange = vrange
        self.bits = bits

    def apply(self, neuron) -> None:
        # v_state is ALREADY V/theta: spike_quan_layer normalizes the input by
        # q_threshold (line 717) and runs the kernel with v_th=1.0, so the stored
        # membrane is in threshold units. The earlier version divided by theta AGAIN,
        # measuring V/theta^2 and inflating the range from +-65 to +-1074. Operate on
        # v_state directly.
        v = getattr(neuron, "v_state", None)
        if not torch.is_tensor(v):
            return
        if self.vrange is not None:
            v = v.clamp(-self.vrange, self.vrange)
        if self.bits is not None:
            span = self.vrange if self.vrange is not None else 64.0
            quantum = 2.0 * span / (2 ** self.bits)
            v = torch.round(v / quantum) * quantum
        neuron.v_state = v


def bytes_per_neuron(vrange: float | None, bits: int | None) -> float:
    """V bits (rounded up to a plausible storage width) + a 4-bit packed tracer."""
    if bits is None:
        v_bytes = 4.0  # fp32 within the clamped range
    else:
        v_bytes = bits / 8.0
    return v_bytes + 0.5


def run(snn, images, timesteps):
    snn.reset()
    zero = torch.zeros_like(images)
    cum = None
    out = []
    for t in range(timesteps):
        d = snn.forward_step(images, zero, t)
        cum = d if cum is None else cum + d
        out.append(cum.clone())
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--images", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--confirm", action="store_true",
                        help="only the decisive cells, for an N>=1000 T1-T4 recheck")
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/snn_v_range_vs_resolution.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    snn = (
        evaluation.SNNQViT(
            qann, timesteps=args.timesteps, realization_steps=2, encoding="analog",
            runtime=None, name="",
        ).to(device).eval()
    )
    dataset, source_indices = evaluation.build_dataset(args.data, args.images, args.seed)

    current = {"policy": VPolicy(None, None)}
    original = evaluation.SpikeQuantizer.forward

    def instrumented(self, x):
        out = original(self, x)
        current["policy"].apply(self.neuron)
        return out

    evaluation.SpikeQuantizer.forward = instrumented

    # Stage 1: isolate RANGE at fp32 resolution. Stage 2: the (range, bits) grid.
    if args.confirm:
        # the cells that held T1-T4 at 32 images, for an N>=1000 recheck (T1-T4 only)
        grid = [
            ("fp32 V (reference)", None, None),
            ("R=64   8-bit", 64.0, 8),    # 78.1 MB, quantum 0.5theta, safe
            ("R=32   7-bit", 32.0, 7),    # 75.1 MB, fits L2, quantum 0.5theta
            ("R=16   6-bit", 16.0, 6),    # 72.2 MB, fits L2, quantum 0.5theta
        ]
    else:
        # V/theta is now correctly bounded to +-65 (96.9% < 16). Sweep the real range.
        grid = [
            ("fp32 V (reference)", None, None),
            ("clamp R=64  fp32", 64.0, None),
            ("clamp R=32  fp32", 32.0, None),
            ("clamp R=16  fp32", 16.0, None),
            ("R=64   8-bit", 64.0, 8),
            ("R=64   7-bit", 64.0, 7),
            ("R=64   6-bit", 64.0, 6),
            ("R=32   8-bit", 32.0, 8),
            ("R=32   7-bit", 32.0, 7),
            ("R=32   6-bit", 32.0, 6),
            ("R=16   8-bit", 16.0, 8),
            ("R=16   6-bit", 16.0, 6),
        ]

    rows = []
    reference_acc = None
    reference_logits: dict[int, list] = {}
    try:
        with torch.inference_mode():
            for label, vrange, bits in grid:
                current["policy"] = VPolicy(vrange, bits)
                correct = [0] * args.timesteps
                drift = [0.0] * args.timesteps
                total = 0
                for position in range(len(dataset)):
                    image, target = dataset[position]
                    images = image.unsqueeze(0).contiguous().to(device)
                    target = int(target)
                    out = run(snn, images, args.timesteps)
                    for t in range(args.timesteps):
                        correct[t] += int(out[t].argmax(1).item() == target)
                    if label.startswith("fp32 V"):
                        reference_logits[position] = [o.clone() for o in out]
                    else:
                        for t in range(args.timesteps):
                            drift[t] += float(
                                (out[t] - reference_logits[position][t]).abs().max()
                            )
                    total += 1
                acc = [100.0 * c / total for c in correct]
                if reference_acc is None:
                    reference_acc = acc
                bpn = bytes_per_neuron(vrange, bits)
                state_mb = NEURONS * bpn / 1e6
                ws = state_mb + WEIGHT_MB
                quantum = (
                    "-" if bits is None
                    else f"{2 * (vrange if vrange else 1152.0) / 2 ** bits:.3f}"
                )
                rows.append({
                    "label": label, "range": vrange, "bits": bits,
                    "quantum_theta": quantum, "bytes_per_neuron": bpn,
                    "state_mb": state_mb, "working_set_mb": ws, "fits_l2": ws <= L2_MB,
                    "top1_per_timestep": acc,
                    "mean_max_logit_drift": [d / total for d in drift],
                })
                fit = "L2" if ws <= L2_MB else "HBM"
                print(
                    f"{label:22s} q={quantum:>6s}θ  ws {ws:6.1f}MB({fit})  "
                    f"T3 {acc[2]:5.2f}  T4 {acc[3]:5.2f}  T8 {acc[-1]:5.2f}  "
                    f"dT4 {acc[3] - reference_acc[3]:+6.2f}"
                )
    finally:
        evaluation.SpikeQuantizer.forward = original

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1,
        "experiment": "snn_v_range_vs_resolution",
        "images": args.images, "timesteps": args.timesteps,
        "source_indices": [int(i) for i in source_indices],
        "l2_mb": L2_MB, "weight_mb": WEIGHT_MB, "grid": rows,
    }, indent=2) + "\n")
    print(f"\nWROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
