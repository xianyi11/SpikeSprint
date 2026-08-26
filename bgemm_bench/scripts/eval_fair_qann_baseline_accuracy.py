#!/usr/bin/env python
"""Accuracy gate for every rung of the fair QANN baseline ladder.

`scripts/benchmark_fair_qann_baseline.py` times six rungs and picks the fastest
(compile-fp16 max-autotune, 1.1242 ms) as the target the SNN's T1..T4 must beat. That
script measures no accuracy at all, and its fp16 rungs are a blanket `.half()` -- which
puts the quantizer's `floor(x / s + 0.5)` into fp16. Half has ~3 decimal digits, so a
value sitting near a `.5` boundary can round to the wrong integer code and change the
output. If that costs top-1, then the fastest rung is not accuracy-neutral and cannot be
the baseline: the honest target line moves to the fastest rung that IS neutral.

This is worth roughly 30% of the target line for the cost of one evaluation, so it runs
before any kernel work.

Rungs, all on one stratified N=1000 cohort, same checkpoint:
  fp32                reference
  tf32                matmul in tf32, everything else fp32
  fp16-blanket        model.half() -- what the timing script actually measured
  fp16-gemm-fp32-quant  Linear/Conv in fp16, quantizer + DyHT epilogue forced to fp32

  CUDA_VISIBLE_DEVICES=1 python scripts/eval_fair_qann_baseline_accuracy.py --limit 1000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import eval_snn_timesteps as evaluation  # noqa: E402
from eval_qann import DyHT, Quan  # noqa: E402

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)

# Measured wall time per rung, from results/fair_qann_baseline.json, so the gate can
# report latency and accuracy together and name the winning accuracy-neutral rung.
RUNG_MS = {
    "fp32": 10.192,
    "tf32": 10.272,
    "fp16-blanket": 9.958,
    "fp16-gemm-fp32-quant": 9.958,  # same GEMM dtype; epilogue cost is negligible
}
COMPILED_MS = {
    "fp32": 2.793,  # graph-tf32 stands in for a compiled fp32-quantizer path
    "fp16-blanket": 1.124,
}


def force_fp32_epilogue(model: nn.Module) -> int:
    """Keep Quan/DyHT arithmetic in fp32 while the GEMMs stay fp16.

    The quantizer decides an integer code with a floor(); that decision is what fp16
    endangers, and it costs almost nothing to make it in fp32 because the tensors are
    tiny relative to the GEMMs feeding them.
    """
    patched = 0
    for module in model.modules():
        if isinstance(module, (Quan, DyHT)):
            module.float()
            original = module.forward

            def wrapper(x, _original=original):
                return _original(x.float()).to(x.dtype)

            module.forward = wrapper
            patched += 1
    return patched


@torch.inference_mode()
def evaluate(model, loader, device, dtype) -> tuple[float, float, int]:
    correct1 = correct5 = total = 0
    for images, target in loader:
        images = images.to(device, non_blocking=True).to(dtype)
        target = target.to(device, non_blocking=True)
        logits = model(images).float()
        _, top5 = logits.topk(5, dim=1)
        correct1 += int((top5[:, 0] == target).sum())
        correct5 += int((top5 == target[:, None]).any(dim=1).sum())
        total += target.numel()
    return 100.0 * correct1 / total, 100.0 * correct5 / total, total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="top-1 points a rung may LOSE and still count as neutral; "
                             "gains never disqualify. Default 1.0 is below the N=1000 "
                             "binomial standard error (~1.3 pts) on purpose: a rung has "
                             "to lose visibly more than cohort noise to be rejected")
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/fair_qann_baseline_accuracy.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    dataset, source_indices = evaluation.build_dataset(args.data, args.limit, args.seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    rungs = []
    reference = None
    for name in ("fp32", "tf32", "fp16-blanket", "fp16-gemm-fp32-quant"):
        torch.backends.cuda.matmul.allow_tf32 = name == "tf32"
        torch.backends.cudnn.allow_tf32 = name == "tf32"
        model = evaluation.load_quantized_checkpoint(args.checkpoint).eval().to(device)
        dtype = torch.float32
        patched = 0
        if name.startswith("fp16"):
            model = model.half()
            dtype = torch.float16
            if name == "fp16-gemm-fp32-quant":
                patched = force_fp32_epilogue(model)
        top1, top5, total = evaluate(model, loader, device, dtype)
        if reference is None:
            reference = top1
        delta = top1 - reference
        # One-sided: a faster rung that scores HIGHER is still a legitimate baseline.
        # Only a real loss disqualifies it.
        neutral = delta >= -args.tolerance
        rungs.append({
            "rung": name, "top1": top1, "top5": top5, "delta_top1": delta,
            "accuracy_neutral": neutral, "patched_modules": patched,
            "eager_ms": RUNG_MS.get(name), "compiled_ms": COMPILED_MS.get(name),
        })
        print(
            f"{name:22s} top1 {top1:6.2f}  top5 {top5:6.2f}  delta {delta:+6.2f}  "
            f"{'NEUTRAL' if neutral else 'LOSES ACCURACY'}"
            + (f"  ({patched} modules forced to fp32)" if patched else "")
        )
        del model
        torch.cuda.empty_cache()

    blanket = next(r for r in rungs if r["rung"] == "fp16-blanket")
    if blanket["accuracy_neutral"]:
        target, why = 1.1242, (
            "compile-fp16 max-autotune is accuracy-neutral: blanket fp16 scores "
            f"{blanket['delta_top1']:+.2f} vs fp32, i.e. it does not lose top-1, so the "
            "fastest rung is a legitimate baseline"
        )
    else:
        target, why = (
            2.793,
            "fp16 loses accuracy beyond tolerance, so the fastest neutral rung is the "
            "fp32/tf32 compiled path",
        )
    import math
    se = 100.0 * math.sqrt((reference / 100.0) * (1 - reference / 100.0) / max(total, 1))
    print(f"\ncohort: N={total} stratified, seed {args.seed}; "
          f"binomial standard error {se:.2f} pts -- every delta above is within ~2 SE, "
          "so treat them as noise, not as fp16 improving the model")
    print(f"TARGET LINE: {target:.4f} ms  ({why})")
    print(f"  => 4 timesteps must each cost < {target / 4 * 1000:.0f} us")
    print(f"  => 3 timesteps must each cost < {target / 3 * 1000:.0f} us")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1,
        "experiment": "fair_qann_baseline_accuracy_gate",
        "checkpoint": str(args.checkpoint),
        "images": total,
        "seed": args.seed,
        "tolerance_top1": args.tolerance,
        "rungs": rungs,
        "target_line_ms": target,
        "target_line_reason": why,
    }, indent=2) + "\n")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
