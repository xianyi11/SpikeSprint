#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_root(argument: Path | None) -> Path:
    if argument is not None:
        return argument.expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def _build_extensions(root: Path) -> list[str]:
    sys.path[:0] = [str(root), str(root / "bgemm_bench")]
    loaders = (
        ("P3 W4A4", "bgemm_bench.torch_extension.qann_w4a4", "load_qann_w4a4_extension"),
        ("SNN W4A2", "bgemm_bench.torch_extension.native_bgemm", "load_native_extension"),
        ("INT4 AA", "bgemm_bench.torch_extension.imma_aa", "load_imma_aa_extension"),
        ("ST-BIF pack", "bgemm_bench.torch_extension.stbif_pack", "load_stbif_pack_extension"),
        ("DyHT ST-BIF", "bgemm_bench.torch_extension.dyht_stbif_pack", "load_dyht_stbif_pack_extension"),
        ("QKV ST-BIF", "bgemm_bench.torch_extension.native_qkv_stbif", "load_native_qkv_stbif_extension"),
        (
            "projection residual ST-BIF",
            "bgemm_bench.torch_extension.w4_residual_dyht_stbif",
            "load_w4_residual_dyht_stbif_extension",
        ),
    )
    built = []
    for label, module_name, function_name in loaders:
        module = __import__(module_name, fromlist=[function_name])
        getattr(module, function_name)(verbose=True)
        built.append(label)
    return built


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a SpikeSprint Jetson Orin bundle")
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--verify-models", action="store_true")
    parser.add_argument("--build-extensions", action="store_true")
    parser.add_argument(
        "--allow-non-orin-host",
        action="store_true",
        help="Permit source/package checks on the x86 build host.",
    )
    args = parser.parse_args()
    root = _bundle_root(args.bundle_root)
    errors: list[str] = []
    warnings: list[str] = []
    report: dict = {
        "bundle_root": str(root),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "checks": {},
    }

    required = (
        root / "bgemm_bench" / "deploy_runtime.py",
        root / "bgemm_bench" / "torch_extension" / "w5a1_bgemm_kernel.cu",
        root / "bgemm_bench" / "torch_extension" / "imma_aa_kernel.cu",
        root / "SpikeSprint" / "spikesprint" / "models" / "binary_adapter.py",
        root / "models" / "model_registry.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        errors.append(f"missing required bundle files: {missing}")
    report["checks"]["required_files"] = not missing

    if platform.machine() != "aarch64" and not args.allow_non_orin_host:
        errors.append(f"expected aarch64 Jetson host, got {platform.machine()}")

    nvcc = shutil.which("nvcc")
    report["checks"]["nvcc"] = nvcc
    if nvcc is None and not args.allow_non_orin_host:
        errors.append("nvcc is missing; install JetPack development components")

    try:
        import torch
    except ImportError as error:
        errors.append(f"PyTorch import failed: {error}")
    else:
        report["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        if not torch.cuda.is_available():
            if not args.allow_non_orin_host:
                errors.append("PyTorch cannot access the Jetson CUDA device")
        else:
            major, minor = torch.cuda.get_device_capability()
            report["torch"].update(
                {
                    "device": torch.cuda.get_device_name(),
                    "compute_capability": f"{major}.{minor}",
                    "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                }
            )
            if (major, minor) < (8, 0):
                errors.append(
                    "native P3/S11.1 kernels require compute capability >= 8.0; "
                    f"detected {major}.{minor}"
                )

    registry_path = root / "models" / "model_registry.json"
    if registry_path.is_file():
        registry = json.loads(registry_path.read_text())
        report["models"] = sorted(registry["models"])
        if args.verify_models:
            verified = []
            for relative_path, expected in registry["embedded_sha256"].items():
                path = root / relative_path
                if not path.is_file():
                    errors.append(f"missing model artifact: {relative_path}")
                    continue
                actual = _sha256(path)
                if actual != expected:
                    errors.append(
                        f"checksum mismatch for {relative_path}: {actual} != {expected}"
                    )
                    continue
                verified.append(relative_path)
            report["checks"]["verified_models"] = verified

    if args.build_extensions and not errors:
        try:
            report["built_extensions"] = _build_extensions(root)
        except Exception as error:
            errors.append(f"native extension build failed: {type(error).__name__}: {error}")

    report["warnings"] = warnings
    report["errors"] = errors
    print(json.dumps(report, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
