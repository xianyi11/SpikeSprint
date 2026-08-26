#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
for root in (PROJECT_ROOT, ASYNCT_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from depolyable_SNN import prepare_vit_qann_integer_ready, summarize_integer_ready_structure
from depolyable_SNN.integer_only import make_integer_qann, make_integer_snn_from_integer_qann
from spikesprint.models.application_factory import build_application_model, load_application_state
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.resolution import image_size_from_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert application fake-QANN -> integer-QANN -> integer-SNN"
    )
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qann-checkpoint", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, default=ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timesteps", type=int, default=4)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    payload = torch.load(args.qann_checkpoint, map_location="cpu", weights_only=False)
    qann, source_report = load_asynct_qann_backbone(
        args.source_checkpoint,
        device=args.device,
        image_size=image_size_from_config(config),
        train=False,
    )
    application = build_application_model(args.task, QANNFeatureAdapter(qann), config)
    load_application_state(application, payload)
    qann = application.backbone.backbone
    prepare_report = prepare_vit_qann_integer_ready(
        qann,
        level=6,
        align_residual_scales=True,
        dyht_affine_only=True,
        dyht_use_smax_forward=True,
    )
    integer_qann = make_integer_qann(
        qann,
        input_scale=1.0 / 4096.0,
        last_linear_name="head",
        weight_bits=4,
    ).to(args.device).eval()
    # The SNN is intentionally derived from the exact integer-QANN object.
    integer_snn = make_integer_snn_from_integer_qann(
        integer_qann,
        time_step=args.timesteps,
        input_at_t0=True,
    ).to(args.device).eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "application_integer_qann",
            "source_fake_qann": str(args.qann_checkpoint.resolve()),
            "model": integer_qann.state_dict(),
            "task_head": application.head.state_dict(),
            "task": args.task,
        },
        args.output_dir / "integer-qann.pth",
    )
    torch.save(
        {
            "stage": "application_integer_snn_from_integer_qann",
            "source_integer_qann": str((args.output_dir / "integer-qann.pth").resolve()),
            "model": integer_snn.state_dict(),
            "task_head": application.head.state_dict(),
            "task": args.task,
            "timesteps": args.timesteps,
            "input_contract": "image_at_t0_then_zeros",
        },
        args.output_dir / "integer-snn.pth",
    )
    manifest = {
        "task": args.task,
        "stage1_fake_qann": str(args.qann_checkpoint.resolve()),
        "stage2_integer_qann": str((args.output_dir / "integer-qann.pth").resolve()),
        "stage3_integer_snn": str((args.output_dir / "integer-snn.pth").resolve()),
        "stage3_conversion_source": "stage2_integer_qann",
        "no_float_middle_fallback": True,
        "input_at_t0": True,
        "input_after_t0": "zeros",
        "time_steps": args.timesteps,
        "source_load": source_report,
        "prepare_report": prepare_report.as_dict(),
        "integer_qann_structure": summarize_integer_ready_structure(integer_qann),
        "integer_snn_structure": summarize_integer_ready_structure(integer_snn),
    }
    (args.output_dir / "conversion-manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    print(args.output_dir / "conversion-manifest.json")


if __name__ == "__main__":
    main()
