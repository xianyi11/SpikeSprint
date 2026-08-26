from __future__ import annotations

import json
from pathlib import Path


def validate_conversion_manifest(
    path: str | Path, qann_checkpoint: str | Path, task: str
) -> dict:
    """Reject deployment artifacts that violate the direct Stage-2 to Stage-3 contract."""

    path = Path(path)
    qann_checkpoint = Path(qann_checkpoint)
    manifest = json.loads(path.read_text())
    required = {
        "task": task,
        "stage3_conversion_source": "stage2_integer_qann",
        "no_float_middle_fallback": True,
        "input_at_t0": True,
        "input_after_t0": "zeros",
    }
    mismatches = {
        key: (manifest.get(key), expected)
        for key, expected in required.items()
        if manifest.get(key) != expected
    }
    if Path(manifest.get("stage1_fake_qann", "")).resolve() != qann_checkpoint.resolve():
        mismatches["stage1_fake_qann"] = (
            manifest.get("stage1_fake_qann"),
            str(qann_checkpoint.resolve()),
        )
    for key in ("stage2_integer_qann", "stage3_integer_snn"):
        candidate = Path(manifest.get(key, ""))
        if not candidate.is_file():
            mismatches[key] = (manifest.get(key), "existing checkpoint")
    if mismatches:
        raise ValueError(f"conversion manifest contract mismatch: {mismatches}")
    return manifest
