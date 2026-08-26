#!/usr/bin/env python
"""Does 2:4 activation pruning actually cost the dense QANN anything?

This is the go/no-go for the one optimization a dense ANN provably cannot copy.

Ada's `mma.sp` retires 2x the logical K when the A operand holds at most 2 nonzeros per
group of 4 (measured: s4 dense 1314 TOPS vs s4 sparse 2623, see src/mma_sp_rate.cu).
A spiking network can satisfy that pattern *losslessly*: the surplus spikes are not
dropped but deferred to the next timestep, and by charge conservation the terminal state
is unchanged. A dense ANN has no next timestep, so for it the very same transform is
ordinary magnitude pruning -- it throws the values away.

That asymmetry is the whole argument. It only matters if pruning actually hurts the
QANN. If forcing 2:4 on the QANN's activations costs ~0.1% top-1, a reviewer will simply
say "then prune mine too", and the SNN's exactness advantage buys nothing. This script
measures that number on the real checkpoint.

  CUDA_VISIBLE_DEVICES=1 python scripts/eval_qann_24_pruning.py --limit 2000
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

DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)


def prune_2of4(x: torch.Tensor, keep: int = 2) -> torch.Tensor:
    """Zero all but the `keep` largest-magnitude entries in each group of 4 along K.

    Ties are broken by topk's ordering, which is deterministic for a fixed shape. Groups
    already holding <= keep nonzeros are returned untouched, so this only removes values
    the hardware pattern cannot represent.
    """
    original_shape = x.shape
    k = original_shape[-1]
    if k % 4 != 0:
        return x
    grouped = x.reshape(-1, k // 4, 4)
    index = grouped.abs().topk(keep, dim=2).indices
    mask = torch.zeros_like(grouped, dtype=torch.bool)
    mask.scatter_(2, index, True)
    return (grouped * mask).reshape(original_shape)


def install_pruning_hooks(model: nn.Module, keep: int) -> list:
    """Prune the input of every transformer-block Linear, i.e. exactly the tensors the
    SNN would carry as A2 spike frames."""
    handles = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or not name.startswith("blocks."):
            continue

        def hook(_module, args, _name=name):
            (x,) = args
            return (prune_2of4(x, keep),)

        handles.append(module.register_forward_pre_hook(hook))
    return handles


@torch.inference_mode()
def evaluate(model, loader, device) -> tuple[float, float, int]:
    correct1 = correct5 = total = 0
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(images)
        _, top5 = logits.topk(5, dim=1)
        correct1 += int((top5[:, 0] == target).sum())
        correct5 += int((top5 == target[:, None]).any(dim=1).sum())
        total += target.numel()
    return 100.0 * correct1 / total, 100.0 * correct5 / total, total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--output", type=Path, default=REPO_DIR / "results/qann_24_pruning.json"
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model = evaluation.load_quantized_checkpoint(args.checkpoint).to(device).eval()
    dataset, _source_indices = evaluation.build_dataset(args.data, args.limit, args.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    rows = []
    top1, top5, total = evaluate(model, loader, device)
    rows.append({"variant": "dense", "keep": 4, "top1": top1, "top5": top5})
    print(f"{'dense (no pruning)':28s} top1 {top1:6.3f}  top5 {top5:6.3f}  ({total} imgs)")
    reference = top1

    for keep in (2, 1):
        handles = install_pruning_hooks(model, keep)
        try:
            top1, top5, _ = evaluate(model, loader, device)
        finally:
            for handle in handles:
                handle.remove()
        rows.append(
            {
                "variant": f"{keep}:4 pruned activations",
                "keep": keep,
                "top1": top1,
                "top5": top5,
                "delta_top1": top1 - reference,
            }
        )
        print(
            f"{f'{keep}:4 activation pruning':28s} top1 {top1:6.3f}  top5 {top5:6.3f}  "
            f"delta {top1 - reference:+6.3f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment": "qann_nof4_activation_pruning",
                "checkpoint": str(args.checkpoint),
                "images": total,
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWROTE {args.output}")

    drop = reference - next(r["top1"] for r in rows if r["keep"] == 2)
    print(
        "\nGO/NO-GO: 2:4 pruning costs the dense QANN "
        f"{drop:.3f} top-1 points.\n"
        "  < 0.3  -> the SNN's lossless-2:4 advantage is not worth claiming; drop it.\n"
        "  >= 0.3 -> charge-deferred 2:4 is a real, non-transferable advantage."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
