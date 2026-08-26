#!/usr/bin/env python
"""Measure the real range of every MyQuan input, in units of its own scale.

The disagreement: I measured the SNN membrane V/theta spanning [-1074, +877] and concluded
V needs ~10 bits. The user says a 6-level checkpoint should keep V small. The membrane is
V = 0.5 + sum(x/theta) - K, and with analog encoding the whole pre-activation arrives at
t=0, so V_max ~= (x/s)_max of the corresponding QANN quantizer (theta == the quantizer
scale s). So the question reduces to one directly measurable thing on the QANN, with no
SNN in the loop: how large is (x + bias)/s before the clamp to [lo, hi]?

If (x/s) is bounded to a few units, my SNN membrane range is a bug and V really is small.
If it reaches ~1000, the outliers are real and V must hold them. This settles it with the
actual checkpoint rather than a re-implementation of the neuron.

Reported per quantizer TYPE (norm1/norm2/q/k/v/attn/after_attn/mlp-act/fc-norm), because
a huge range concentrated in one operator (e.g. attention) means something different for
deployment than a uniformly large range.

  CUDA_VISIBLE_DEVICES=2 python scripts/measure_qann_quantizer_input_range.py --images 16
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for path in (SCRIPT_DIR, REPO_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import eval_snn_timesteps as evaluation  # noqa: E402
from eval_qann import Quan  # noqa: E402

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def quantizer_kind(name: str) -> str:
    """Bucket a module path to a quantizer role."""
    for key in ("norm1", "norm2", "quan_q", "quan_k", "quan_v", "attn_quan",
                "after_attn_quan", "fc_norm"):
        if key in name:
            return key
    if "mlp" in name and "act" in name:
        return "mlp_act"
    if name.endswith("act.1") or ".act." in name:
        return "mlp_act"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--images", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/qann_quantizer_input_range.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # The QViT re-implementation is the semantically-verified 78.66% model; its Quan uses
    # the same effective scale s = min(|s|, |s_max|) as the checkpoint.
    model = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()

    # per-module and per-kind accumulators of |x/s| (pre-clamp argument magnitude)
    per_module: dict[str, dict] = {}
    per_kind: dict[str, dict] = defaultdict(
        lambda: {"max": 0.0, "count": 0, "over1": 0, "over2": 0, "over8": 0,
                 "over32": 0, "over128": 0, "sum": 0.0}
    )

    named_quans = [(n, m) for n, m in model.named_modules() if isinstance(m, Quan)]
    print(f"{len(named_quans)} MyQuan modules")

    hooks = []
    for name, module in named_quans:
        def hook(mod, inp, out, _name=name):
            x = inp[0]
            s = torch.minimum(mod.s.abs(), mod.s_max.reshape(()).abs())
            arg = (x / s)  # the pre-clamp quantizer argument, before floor(.+0.5)
            a = arg.abs()
            rec = per_module.setdefault(
                _name, {"max": 0.0, "count": 0, "over2": 0, "over32": 0}
            )
            rec["max"] = max(rec["max"], float(a.max()))
            rec["count"] += a.numel()
            rec["over2"] += int((a > 2).sum())
            rec["over32"] += int((a > 32).sum())
            k = per_kind[quantizer_kind(_name)]
            k["max"] = max(k["max"], float(a.max()))
            k["count"] += a.numel()
            k["sum"] += float(a.sum())
            k["over1"] += int((a > 1).sum())
            k["over2"] += int((a > 2).sum())
            k["over8"] += int((a > 8).sum())
            k["over32"] += int((a > 32).sum())
            k["over128"] += int((a > 128).sum())
        hooks.append(module.register_forward_hook(hook))

    dataset, source_indices = evaluation.build_dataset(args.data, args.images, args.seed)
    try:
        with torch.inference_mode():
            for position in range(len(dataset)):
                image, _ = dataset[position]
                model(image.unsqueeze(0).to(device))
    finally:
        for h in hooks:
            h.remove()

    print(f"\n{'quantizer kind':18s} {'max |x/s|':>10} {'mean':>8} "
          f"{'>2':>7} {'>8':>7} {'>32':>7} {'>128':>7}")
    kind_rows = []
    for kind, r in sorted(per_kind.items(), key=lambda kv: -kv[1]["max"]):
        c = r["count"] or 1
        row = {
            "kind": kind, "max_abs_arg": r["max"], "mean_abs_arg": r["sum"] / c,
            "frac_over_2": r["over2"] / c, "frac_over_8": r["over8"] / c,
            "frac_over_32": r["over32"] / c, "frac_over_128": r["over128"] / c,
            "count": r["count"],
        }
        kind_rows.append(row)
        print(f"{kind:18s} {r['max']:10.1f} {r['sum']/c:8.3f} "
              f"{100*r['over2']/c:6.2f}% {100*r['over8']/c:6.2f}% "
              f"{100*r['over32']/c:6.2f}% {100*r['over128']/c:6.3f}%")

    overall_max = max(r["max"] for r in per_kind.values())
    worst_module = max(per_module.items(), key=lambda kv: kv[1]["max"])
    print(f"\noverall max |x/s| = {overall_max:.1f}")
    print(f"worst single module: {worst_module[0]} -> {worst_module[1]['max']:.1f}")
    print("\nverdict:")
    if overall_max < 8:
        print("  x/s is BOUNDED (<8). The SNN membrane V should be small; the earlier")
        print("  [-1074, +877] measurement is an ARTIFACT (scale mismatch or feeding bug).")
        print("  The user is right: V should fit in a 6-level-sized range.")
    else:
        print(f"  x/s genuinely reaches {overall_max:.0f}. The quantizer clamps the OUTPUT")
        print("  to [lo,hi] but the pre-activation is a real GEMM output with outliers, so")
        print("  a saturated neuron's V legitimately holds that value. V range is real.")
        # is it concentrated?
        big = [r for r in kind_rows if r["max_abs_arg"] > 32]
        print(f"  concentration: {len(big)} of {len(kind_rows)} kinds exceed 32 "
              f"({', '.join(r['kind'] for r in big)})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1,
        "experiment": "qann_myquan_input_range",
        "images": args.images, "source_indices": [int(i) for i in source_indices],
        "overall_max_abs_arg": overall_max,
        "worst_module": {"name": worst_module[0], "max": worst_module[1]["max"]},
        "per_kind": kind_rows,
        "per_module_max": {n: r["max"] for n, r in sorted(
            per_module.items(), key=lambda kv: -kv[1]["max"])[:20]},
    }, indent=2) + "\n")
    print(f"\nWROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
