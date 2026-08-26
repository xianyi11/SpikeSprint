#!/usr/bin/env python
"""End-to-end validation of charge-deferred 2:4 sparsification.

The mechanism, in one line: at each timestep every group of 4 consecutive K slots may
deliver at most 2 nonzero spikes to the GEMM; the surplus is not discarded but held in a
per-edge pending buffer and delivered at the next timestep. Nothing leaves the system,
so by the law of charge conservation the accumulated input to every downstream ST-BIF
neuron converges to exactly the undeferred one, and the terminal state is unchanged --
while every individual timestep now satisfies the pattern Ada's `mma.sp` needs (measured
2623 TOPS for s4 sparse vs 1314 dense, src/mma_sp_rate.cu).

The dense QANN cannot do this: it has no next timestep, so enforcing the same pattern is
plain magnitude pruning, measured at -8.65 top-1 (scripts/eval_qann_24_pruning.py).

Three things have to be true for the idea to survive, and this script measures all of
them rather than assuming any:
  1. the backlog drains -- deferred spikes must not pile up faster than they are
     delivered, or T_eq diverges and the terminal is never reached;
  2. the anytime curve is not wrecked -- 19-24% of spikes get deferred at T1/T2
     (results/spike_structure.json), which is far above what an iid model predicts;
  3. the terminal output actually matches the undeferred run.

  CUDA_VISIBLE_DEVICES=1 python scripts/eval_snn_charge_deferred_24.py --images 64 --timesteps 8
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


class ChargeDeferrer:
    """Holds one pending-charge buffer per deferring layer.

    `deliver` splits the total pending charge into the part the 2:4 pattern can carry now
    and the remainder, which stays in the buffer. The split is by magnitude: the largest
    contributions go first, which is also the schedule that makes the early logits as
    good as possible for a given per-step budget.
    """

    def __init__(self, keep: int = 2, group: int = 4) -> None:
        self.keep = keep
        self.group = group
        self.pending: dict[str, torch.Tensor] = {}
        self.deferred_charge = 0.0
        self.total_charge = 0.0
        self.backlog_per_timestep: dict[int, float] = {}

    def reset(self) -> None:
        self.pending.clear()

    def deliver(self, name: str, x: torch.Tensor, timestep: int) -> torch.Tensor:
        k = x.shape[-1]
        if k % self.group != 0:
            return x
        held = self.pending.get(name)
        total = x if held is None else x + held

        grouped = total.reshape(-1, k // self.group, self.group)
        index = grouped.abs().topk(self.keep, dim=2).indices
        mask = torch.zeros_like(grouped, dtype=torch.bool)
        mask.scatter_(2, index, True)
        sent = (grouped * mask).reshape(x.shape)
        rest = total - sent

        self.pending[name] = rest
        self.total_charge += float(total.abs().sum())
        self.deferred_charge += float(rest.abs().sum())
        self.backlog_per_timestep[timestep] = self.backlog_per_timestep.get(
            timestep, 0.0
        ) + float(rest.abs().sum())
        return sent

    def flush(self, name: str) -> torch.Tensor | None:
        return self.pending.pop(name, None)


def run_model(snn, images, timesteps: int, deferrer: ChargeDeferrer | None):
    """Runs the strict G=1 loop and returns cumulative logits after each timestep."""
    snn.reset()
    if deferrer is not None:
        deferrer.reset()
    zero_images = torch.zeros_like(images)
    cumulative = None
    per_timestep = []
    for timestep in range(timesteps):
        delta = snn.forward_step(images, zero_images, timestep)
        cumulative = delta if cumulative is None else cumulative + delta
        per_timestep.append(cumulative.clone())
    return per_timestep


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--keep", type=int, default=2)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "results/snn_charge_deferred_24.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    qann = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    snn = (
        evaluation.SNNQViT(
            qann,
            timesteps=args.timesteps,
            realization_steps=2,
            encoding="analog",
            runtime=None,
            name="",
        )
        .to(device)
        .eval()
    )

    dataset, source_indices = evaluation.build_dataset(args.data, args.images, args.seed)

    deferrer = ChargeDeferrer(keep=args.keep, group=args.group)
    active = {"on": False}
    original_forward = evaluation.DeltaLinear.forward

    def instrumented(self, x_delta: torch.Tensor, timestep: int):
        if active["on"] and self.name.startswith("blocks."):
            x_delta = deferrer.deliver(self.name, x_delta, timestep)
        return original_forward(self, x_delta, timestep)

    evaluation.DeltaLinear.forward = instrumented

    baseline_correct = [0] * args.timesteps
    deferred_correct = [0] * args.timesteps
    logit_gap = [0.0] * args.timesteps
    total = 0

    try:
        with torch.inference_mode():
            for position in range(len(dataset)):
                image, target = dataset[position]
                images = image.unsqueeze(0).contiguous().to(device)
                target = int(target)

                active["on"] = False
                base = run_model(snn, images, args.timesteps, None)

                active["on"] = True
                defer = run_model(snn, images, args.timesteps, deferrer)

                for t in range(args.timesteps):
                    baseline_correct[t] += int(base[t].argmax(dim=1).item() == target)
                    deferred_correct[t] += int(defer[t].argmax(dim=1).item() == target)
                    logit_gap[t] += float((base[t] - defer[t]).abs().max())
                total += 1
    finally:
        evaluation.DeltaLinear.forward = original_forward
        active["on"] = False

    print(f"\nimages: {total}   keep={args.keep}:{args.group}   timesteps: {args.timesteps}\n")
    print(f"{'t':>3} {'baseline top1':>14} {'deferred top1':>14} {'delta':>8} "
          f"{'max|logit gap|':>15}")
    rows = []
    for t in range(args.timesteps):
        b = 100.0 * baseline_correct[t] / total
        d = 100.0 * deferred_correct[t] / total
        gap = logit_gap[t] / total
        rows.append(
            {"timestep": t + 1, "baseline_top1": b, "deferred_top1": d,
             "delta_top1": d - b, "mean_max_abs_logit_gap": gap}
        )
        print(f"{t + 1:3d} {b:14.2f} {d:14.2f} {d - b:+8.2f} {gap:15.6f}")

    deferred_fraction = (
        deferrer.deferred_charge / deferrer.total_charge
        if deferrer.total_charge
        else 0.0
    )
    print(f"\ncharge held back across the whole run: {100 * deferred_fraction:.2f}%")
    print("backlog (sum |pending| after each timestep, all layers, all images):")
    for t in sorted(deferrer.backlog_per_timestep):
        print(f"  t={t + 1}: {deferrer.backlog_per_timestep[t]:.1f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "snn_charge_deferred_n_of_4",
                "keep": args.keep,
                "group": args.group,
                "images": total,
                "source_indices": [int(i) for i in source_indices],
                "per_timestep": rows,
                "deferred_charge_fraction": deferred_fraction,
                "backlog_per_timestep": {
                    str(k + 1): v for k, v in sorted(deferrer.backlog_per_timestep.items())
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
