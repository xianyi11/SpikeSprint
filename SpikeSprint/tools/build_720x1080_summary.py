#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "results/720x1080"


def _load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _latency(value: dict) -> dict:
    qann = value["qann"]
    snn = value["s11_1"]
    return {
        "protocol": value["protocol"],
        "p3_w4a4_qann": qann,
        "s11_1": snn,
        "t1_speedup_over_p3": qann["p50_ms"] / snn["T1"]["p50_ms"],
        "t1_response_reduction_ms": qann["p50_ms"] - snn["T1"]["p50_ms"],
    }


def main() -> None:
    nexar_checkpoint = RESULT_ROOT / "nexar/nexar_head_d02_lr1e3/checkpoint-best.pth"
    vitfly_checkpoint = RESULT_ROOT / "vitfly/p3_qann_qat_distilled/checkpoint-best.pth"
    result = {
        "resolution": {
            "content_height": 720,
            "content_width": 1080,
            "model_height": 720,
            "model_width": 1088,
            "padding": "right_8_pixels_only",
            "patch_grid": [45, 68],
            "tokens_including_cls": 3061,
        },
        "nexar": {
            "training": _load(
                RESULT_ROOT / "nexar/nexar_head_d02_lr1e3/training-summary.json"
            ),
            "deployed_quality": _load(
                RESULT_ROOT / "nexar/deployed_quality/summary.json"
            ),
            "latency": _latency(
                _load(RESULT_ROOT / "nexar/p3_s11_1_latency.json")
            ),
            "checkpoint_sha256": _sha256(nexar_checkpoint),
        },
        "vitfly": {
            "training": _load(
                RESULT_ROOT / "vitfly/p3_qann_qat_distilled/training-summary.json"
            ),
            "deployed_quality": _load(
                RESULT_ROOT / "vitfly/deployed_quality/summary.json"
            ),
            "latency": _latency(
                _load(RESULT_ROOT / "vitfly/p3_s11_1_latency.json")
            ),
            "checkpoint_sha256": _sha256(vitfly_checkpoint),
        },
        "nearcollision": _load(
            RESULT_ROOT / "nearcollision/published_vgg_reference.json"
        ),
        "bias_allocation": {
            "high_resolution_retraining": "blocked_by_24gb_cuda_oom",
            "deployment_schedule": "transferred_from_the_corresponding_224_run",
            "test_set_used_for_training": False,
        },
    }
    output = RESULT_ROOT / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
