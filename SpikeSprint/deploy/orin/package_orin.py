#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SPIKESPRINT_ROOT = REPO_ROOT / "SpikeSprint"

SKIP_DIR_NAMES = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
    "results",
    "third_party",
    "data",
    "datasets",
    "feature_cache",
}
SKIP_SUFFIXES = {
    ".a",
    ".avi",
    ".h5",
    ".hdf5",
    ".log",
    ".mp4",
    ".ncu-rep",
    ".o",
    ".pyc",
    ".so",
    ".sqlite",
}
DATA_SUFFIXES = {
    ".avi",
    ".bmp",
    ".h5",
    ".hdf5",
    ".jpeg",
    ".jpg",
    ".mkv",
    ".mp4",
    ".png",
    ".webm",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    task: str
    content_size: tuple[int, int]
    tokens: int
    qann_checkpoint: str
    bias_checkpoint: str
    conversion_manifest: str
    config: str


MODELS = (
    ModelSpec(
        name="nexar_224",
        task="nexar",
        content_size=(224, 224),
        tokens=197,
        qann_checkpoint="SpikeSprint/results/full/nexar/p3_qann_qat_distilled/checkpoint-best.pth",
        bias_checkpoint="SpikeSprint/results/full/nexar/bias_t1_w4_i4000/checkpoint-best.pth",
        conversion_manifest="SpikeSprint/results/full/nexar/integer/conversion-manifest.json",
        config="SpikeSprint/applications/autonomous_driving/configs/qann_qat.yaml",
    ),
    ModelSpec(
        name="vitfly_224",
        task="vitfly",
        content_size=(224, 224),
        tokens=197,
        qann_checkpoint="SpikeSprint/results/full/vitfly/p3_qann_qat_distilled/checkpoint-best.pth",
        bias_checkpoint="SpikeSprint/results/full/vitfly/bias_t1_w4/checkpoint-best.pth",
        conversion_manifest="SpikeSprint/results/full/vitfly/integer_p3/conversion-manifest.json",
        config="SpikeSprint/applications/uav_obstacle/configs/qann_qat.yaml",
    ),
    ModelSpec(
        name="nexar_640",
        task="nexar",
        content_size=(640, 640),
        tokens=1601,
        qann_checkpoint="SpikeSprint/results/640x640/nexar/seed/checkpoint.pth",
        bias_checkpoint="SpikeSprint/results/full/nexar/bias_t1_w4_i4000/checkpoint-best.pth",
        conversion_manifest="SpikeSprint/results/640x640/nexar/integer/conversion-manifest.json",
        config="SpikeSprint/applications/autonomous_driving/configs/qann_qat_640x640.yaml",
    ),
    ModelSpec(
        name="nexar_720x1080",
        task="nexar",
        content_size=(720, 1080),
        tokens=3061,
        qann_checkpoint="SpikeSprint/results/720x1080/nexar/nexar_head_d02_lr1e3/checkpoint-best.pth",
        bias_checkpoint="SpikeSprint/results/full/nexar/bias_t1_w4_i4000/checkpoint-best.pth",
        conversion_manifest="SpikeSprint/results/720x1080/nexar/integer_best/conversion-manifest.json",
        config="SpikeSprint/applications/autonomous_driving/configs/qann_qat_720x1080.yaml",
    ),
    ModelSpec(
        name="vitfly_720x1080",
        task="vitfly",
        content_size=(720, 1080),
        tokens=3061,
        qann_checkpoint="SpikeSprint/results/720x1080/vitfly/p3_qann_qat_distilled/checkpoint-best.pth",
        bias_checkpoint="SpikeSprint/results/full/vitfly/bias_t1_w4/checkpoint-best.pth",
        conversion_manifest="SpikeSprint/results/720x1080/vitfly/integer/conversion-manifest.json",
        config="SpikeSprint/applications/uav_obstacle/configs/qann_qat_720x1080.yaml",
    ),
)

SHARED_W4_CACHE = "SpikeSprint/results/cache/qvit_w4_per_channel_mse_v1.pt"


def sha256(path: Path, memo: dict[Path, str]) -> str:
    path = path.resolve()
    if path in memo:
        return memo[path]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    memo[path] = digest.hexdigest()
    return memo[path]


def should_skip(path: Path) -> bool:
    return any(part in SKIP_DIR_NAMES for part in path.parts) or path.suffix.lower() in SKIP_SUFFIXES


def copy_directory(source: Path, destination: Path) -> None:
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if should_skip(relative):
            continue
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def copy_sources(bundle: Path) -> None:
    bgemm = bundle / "bgemm_bench"
    bgemm.mkdir(parents=True)
    for source in sorted((REPO_ROOT / "bgemm_bench").glob("*.py")):
        shutil.copy2(source, bgemm / source.name)
    for name in ("torch_extension", "src", "scripts", "tests", "docs"):
        copy_directory(REPO_ROOT / "bgemm_bench" / name, bgemm / name)

    spikesprint = bundle / "SpikeSprint"
    spikesprint.mkdir(parents=True)
    for name in ("pyproject.toml", "README_ZH.md"):
        shutil.copy2(SPIKESPRINT_ROOT / name, spikesprint / name)
    for name in ("spikesprint", "applications", "tools", "scripts", "tests", "docs", "deploy"):
        copy_directory(SPIKESPRINT_ROOT / name, spikesprint / name)

    for name in (
        "SpikeSprint_application_deployment_plan.md",
        "CODE_INTRO_ZH.md",
        "W4A4_SNN_OPTIMIZATION_REPORT_ZH.md",
    ):
        source = REPO_ROOT / name
        if source.is_file():
            shutil.copy2(source, bundle / name)


def portable_config(source: Path) -> str:
    text = source.read_text()
    replacements = {
        "/home/kang_you/binary_neuron/SpikeSprint/data/": "data/",
        "/home/kang_you/binary_neuron/SpikeSprint/third_party/vitfly/training/datasets/data": "data/vitfly/raw",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def git_metadata() -> dict:
    def run(*arguments: str) -> str:
        result = subprocess.run(
            arguments,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    return {
        "commit": run("git", "rev-parse", "HEAD") or None,
        "branch": run("git", "branch", "--show-current") or None,
        "dirty": bool(run("git", "status", "--porcelain")),
    }


def build_models(bundle: Path, include_integer_evidence: bool) -> dict:
    models_root = bundle / "models"
    checkpoint_root = models_root / "checkpoints"
    evidence_root = models_root / "conversion_evidence"
    config_root = models_root / "configs"
    cache_root = models_root / "cache"
    for directory in (checkpoint_root, evidence_root, config_root, cache_root):
        directory.mkdir(parents=True, exist_ok=True)

    memo: dict[Path, str] = {}
    embedded_sha256: dict[str, str] = {}
    copied: dict[Path, str] = {}

    def embed(source_relative: str, destination_relative: str) -> str:
        source = (REPO_ROOT / source_relative).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if source in copied:
            return copied[source]
        destination = bundle / destination_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        digest = sha256(source, memo)
        embedded_sha256[destination_relative] = digest
        copied[source] = destination_relative
        return destination_relative

    cache_relative = embed(
        SHARED_W4_CACHE, "models/cache/qvit_w4_per_channel_mse_v1.pt"
    )
    registry_models = {}
    for spec in MODELS:
        qann_relative = embed(
            spec.qann_checkpoint, f"models/checkpoints/{spec.name}_qann.pth"
        )
        bias_key = f"{spec.task}_s11_1_bias.pth"
        bias_relative = embed(
            spec.bias_checkpoint, f"models/checkpoints/{bias_key}"
        )
        source_manifest_path = REPO_ROOT / spec.conversion_manifest
        source_manifest = json.loads(source_manifest_path.read_text())
        stage1 = Path(source_manifest["stage1_fake_qann"]).resolve()
        if stage1 != (REPO_ROOT / spec.qann_checkpoint).resolve():
            raise ValueError(
                f"{spec.name} QANN does not match conversion stage 1: "
                f"{stage1} != {REPO_ROOT / spec.qann_checkpoint}"
            )

        evidence = {
            "format": "spikesprint_detached_integer_conversion_v1",
            "task": source_manifest["task"],
            "stage3_conversion_source": source_manifest["stage3_conversion_source"],
            "no_float_middle_fallback": source_manifest["no_float_middle_fallback"],
            "input_at_t0": source_manifest["input_at_t0"],
            "input_after_t0": source_manifest["input_after_t0"],
            "time_steps": source_manifest.get("time_steps"),
            "source_manifest_sha256": sha256(source_manifest_path, memo),
            "stage1_fake_qann": {
                "embedded": True,
                "path": qann_relative,
                "sha256": embedded_sha256[qann_relative],
            },
        }
        for key, filename in (
            ("stage2_integer_qann", "integer-qann.pth"),
            ("stage3_integer_snn", "integer-snn.pth"),
        ):
            source = Path(source_manifest[key]).resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            item = {
                "embedded": include_integer_evidence,
                "filename": source.name,
                "sha256": sha256(source, memo),
                "bytes": source.stat().st_size,
            }
            if include_integer_evidence:
                relative = embed(
                    str(source.relative_to(REPO_ROOT)),
                    f"models/integer_evidence/{spec.name}/{filename}",
                )
                item["path"] = relative
            evidence[key] = item

        evidence_relative = f"models/conversion_evidence/{spec.name}.json"
        (bundle / evidence_relative).write_text(json.dumps(evidence, indent=2) + "\n")
        embedded_sha256[evidence_relative] = sha256(bundle / evidence_relative, memo)

        config_relative = f"models/configs/{spec.name}.yaml"
        (bundle / config_relative).write_text(
            portable_config(REPO_ROOT / spec.config)
        )
        embedded_sha256[config_relative] = sha256(bundle / config_relative, memo)
        registry_models[spec.name] = {
            "task": spec.task,
            "content_size": list(spec.content_size),
            "tokens": spec.tokens,
            "qann_checkpoint": qann_relative,
            "bias_checkpoint": bias_relative,
            "conversion_evidence": evidence_relative,
            "config": config_relative,
            "runtime": {"qann": "P3", "snn": "S11.1"},
        }

    registry = {
        "format": "spikesprint_orin_model_registry_v1",
        "models": registry_models,
        "shared_artifacts": {"w4_cache": cache_relative},
        "embedded_sha256": dict(sorted(embedded_sha256.items())),
        "integer_evidence_embedded": include_integer_evidence,
        "unavailable_models": {
            "nearcollision": (
                "No leakage-free trained P3/S11.1 checkpoint exists because the "
                "released benchmark lacks the training HDF5."
            ),
            "vitfly_640": "No completed 640x640 task checkpoint exists in the current project.",
        },
    }
    (models_root / "model_registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    return registry


def scan_for_datasets(bundle: Path) -> list[str]:
    violations = []
    for path in bundle.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(bundle)
        if any(part in {"data", "datasets", "raw", "splits", "feature_cache"} for part in relative.parts):
            violations.append(str(relative))
        elif path.suffix.lower() in DATA_SUFFIXES:
            violations.append(str(relative))
    return sorted(violations)


def write_checksums(bundle: Path) -> int:
    lines = []
    count = 0
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.name == "CHECKSUMS.sha256":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.stat().st_size < 16 * 1024 * 1024 else sha256(path, {})
        lines.append(f"{digest}  {path.relative_to(bundle)}")
        count += 1
    (bundle / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
    return count


def create_archive(bundle: Path, output_dir: Path, compression: str) -> Path:
    if compression == "zstd":
        archive = output_dir / f"{bundle.name}.tar.zst"
        command = [
            "tar",
            "-I",
            "zstd -T0 -3",
            "-cf",
            str(archive),
            "-C",
            str(output_dir),
            bundle.name,
        ]
    else:
        archive = output_dir / f"{bundle.name}.tar.gz"
        command = [
            "tar",
            "-I",
            "pigz -3",
            "-cf",
            str(archive),
            "-C",
            str(output_dir),
            bundle.name,
        ]
    subprocess.run(command, check=True)
    archive_hash = sha256(archive, {})
    archive.with_suffix(archive.suffix + ".sha256").write_text(
        f"{archive_hash}  {archive.name}\n"
    )
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a dataset-free SpikeSprint Jetson Orin bundle")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--name", default=f"spikesprint_orin_{datetime.now():%Y%m%d}")
    parser.add_argument("--compression", choices=("zstd", "gzip"), default="zstd")
    parser.add_argument("--include-integer-evidence", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = output_dir / args.name
    if bundle.exists():
        if not args.force:
            raise FileExistsError(f"bundle already exists: {bundle}; pass --force to replace it")
        if bundle.parent != output_dir:
            raise ValueError("refusing to remove a bundle outside the requested output directory")
        shutil.rmtree(bundle)
    bundle.mkdir()

    copy_sources(bundle)
    registry = build_models(bundle, args.include_integer_evidence)
    violations = scan_for_datasets(bundle)
    exclusion_report = {
        "datasets_embedded": False,
        "violations": violations,
        "excluded": [
            "SpikeSprint/data",
            "SpikeSprint/third_party",
            "feature caches",
            "raw videos/images/HDF5",
            "training and validation prediction logs",
        ],
    }
    (bundle / "DATASET_EXCLUSION_REPORT.json").write_text(
        json.dumps(exclusion_report, indent=2) + "\n"
    )
    if violations:
        raise RuntimeError(f"dataset exclusion audit failed: {violations[:20]}")

    info = {
        "format": "spikesprint_jetson_orin_bundle_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": git_metadata(),
        "build_host": {"machine": platform.machine(), "python": platform.python_version()},
        "target": {
            "platform": "NVIDIA Jetson Orin",
            "machine": "aarch64",
            "minimum_compute_capability": "8.0",
            "native_extensions_built_on_target": True,
        },
        "runtime_models": sorted(registry["models"]),
        "integer_evidence_embedded": args.include_integer_evidence,
        "datasets_embedded": False,
    }
    (bundle / "BUNDLE_INFO.json").write_text(json.dumps(info, indent=2) + "\n")
    file_count = write_checksums(bundle)
    archive = create_archive(bundle, output_dir, args.compression)
    result = {
        "bundle": str(bundle),
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "file_count": file_count,
        "models": sorted(registry["models"]),
        "datasets_embedded": False,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
