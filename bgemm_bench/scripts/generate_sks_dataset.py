#!/usr/bin/env python3
"""Generate and verify the SpikeSprint Kernel Suite (SKS) matrix dataset.

The shape notation is deliberately MxKxN: A is [M, K], W is [K, N], and
the benchmark operation is A @ W.  Dense int8 NPY files are used so a kernel
benchmark can load the logical matrices without inheriting a particular packed
layout.  Packing and device-layout conversion therefore remain benchmark
setup operations and must not silently enter a timed kernel region.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "sks_v1"
WEIGHT_BITS = tuple(range(3, 9))
WORKLOADS = (
    {
        "id": "imagenet_vit_base_projection",
        "suite": "imagenet_vit_base",
        "operator": "projection",
        "m": 197,
        "k": 768,
        "n": 768,
    },
    {
        "id": "imagenet_vit_base_qkv",
        "suite": "imagenet_vit_base",
        "operator": "qkv",
        "m": 197,
        "k": 768,
        "n": 2304,
    },
    {
        "id": "imagenet_vit_base_fc1",
        "suite": "imagenet_vit_base",
        "operator": "fc1",
        "m": 197,
        "k": 768,
        "n": 3072,
    },
    {
        "id": "imagenet_vit_base_fc2",
        "suite": "imagenet_vit_base",
        "operator": "fc2",
        "m": 197,
        "k": 3072,
        "n": 768,
    },
    {
        "id": "coco_vitdet_projection",
        "suite": "coco_vitdet",
        "operator": "projection",
        "m": 1600,
        "k": 768,
        "n": 768,
    },
    {
        "id": "coco_vitdet_qkv",
        "suite": "coco_vitdet",
        "operator": "qkv",
        "m": 1600,
        "k": 768,
        "n": 2304,
    },
    {
        "id": "coco_vitdet_fc1",
        "suite": "coco_vitdet",
        "operator": "fc1",
        "m": 1600,
        "k": 768,
        "n": 3072,
    },
    {
        "id": "coco_vitdet_fc2",
        "suite": "coco_vitdet",
        "operator": "fc2",
        "m": 1600,
        "k": 3072,
        "n": 768,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--spike-sparsity",
        type=float,
        default=0.90,
        help="Probability of a zero spike; binary/ternary share the mask.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory after validating its path.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify manifest, NPY headers, ranges, sizes and SHA-256 hashes.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    if not 0.0 <= args.spike_sparsity < 1.0:
        raise ValueError("--spike-sparsity must satisfy 0 <= s < 1")
    if args.seed < 0:
        raise ValueError("--seed must be non-negative")


def derived_seed(master_seed: int, *parts: object) -> int:
    text = "|".join((str(master_seed), *(str(part) for part in parts)))
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64DXSM(seed))


def sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def matrix_record(
    *,
    root: Path,
    path: Path,
    workload: dict[str, Any],
    repeat: int,
    role: str,
    encoding: str,
    seed: int,
    array: np.ndarray,
    bit_width: int | None = None,
    allowed_values: list[int] | None = None,
    qmin: int | None = None,
    qmax: int | None = None,
) -> dict[str, Any]:
    actual_min = int(array.min())
    actual_max = int(array.max())
    nonzero_count = int(np.count_nonzero(array))
    record: dict[str, Any] = {
        "workload_id": workload["id"],
        "suite": workload["suite"],
        "operator": workload["operator"],
        "m": workload["m"],
        "k": workload["k"],
        "n": workload["n"],
        "repeat": repeat,
        "role": role,
        "encoding": encoding,
        "bit_width": bit_width,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "layout": "row_major_c_contiguous",
        "seed": seed,
        "allowed_values": allowed_values,
        "qmin": qmin,
        "qmax": qmax,
        "actual_min": actual_min,
        "actual_max": actual_max,
        "element_count": int(array.size),
        "nonzero_count": nonzero_count,
        "density": nonzero_count / int(array.size),
        "path": path.relative_to(root).as_posix(),
        "file_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    return record


def generate_spikes(
    root: Path,
    case_dir: Path,
    workload: dict[str, Any],
    repeat: int,
    master_seed: int,
    sparsity: float,
) -> Iterable[dict[str, Any]]:
    shape = (workload["m"], workload["k"])
    activity_seed = derived_seed(master_seed, workload["id"], repeat, "activity")
    sign_seed = derived_seed(master_seed, workload["id"], repeat, "sign")
    activity = rng(activity_seed).random(shape) >= sparsity

    binary = activity.astype(np.int8, copy=False)
    binary_path = case_dir / "spike_binary.npy"
    atomic_save_npy(binary_path, binary)
    yield matrix_record(
        root=root,
        path=binary_path,
        workload=workload,
        repeat=repeat,
        role="spike",
        encoding="binary",
        seed=activity_seed,
        array=binary,
        bit_width=1,
        allowed_values=[0, 1],
    )

    signs = rng(sign_seed).integers(0, 2, size=shape, dtype=np.int8)
    signs = signs * np.int8(2) - np.int8(1)
    ternary = np.where(activity, signs, np.int8(0)).astype(np.int8, copy=False)
    ternary_path = case_dir / "spike_ternary.npy"
    atomic_save_npy(ternary_path, ternary)
    yield matrix_record(
        root=root,
        path=ternary_path,
        workload=workload,
        repeat=repeat,
        role="spike",
        encoding="ternary",
        seed=sign_seed,
        array=ternary,
        bit_width=2,
        allowed_values=[-1, 0, 1],
    )


def generate_weights(
    root: Path,
    case_dir: Path,
    workload: dict[str, Any],
    repeat: int,
    master_seed: int,
) -> Iterable[dict[str, Any]]:
    shape = (workload["k"], workload["n"])
    weight_seed = derived_seed(master_seed, workload["id"], repeat, "weight")
    bit_generator = np.random.PCG64DXSM(weight_seed)
    raw = bit_generator.random_raw(int(np.prod(shape))).reshape(shape)

    for bits in WEIGHT_BITS:
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        # The top b random bits form a uniform b-bit code.  Reusing the same
        # raw stream makes W3..W8 a controlled, nested bitwidth family.
        codes = (raw >> np.uint64(64 - bits)).astype(np.int16, copy=False)
        weight = (codes + np.int16(qmin)).astype(np.int8, copy=False)
        weight_path = case_dir / f"weight_w{bits}.npy"
        atomic_save_npy(weight_path, weight)
        yield matrix_record(
            root=root,
            path=weight_path,
            workload=workload,
            repeat=repeat,
            role="weight",
            encoding=f"signed_int{bits}_twos_complement_range",
            seed=weight_seed,
            array=weight,
            bit_width=bits,
            qmin=qmin,
            qmax=qmax,
        )


def write_csv_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    fields = (
        "workload_id",
        "suite",
        "operator",
        "m",
        "k",
        "n",
        "repeat",
        "role",
        "encoding",
        "bit_width",
        "dtype",
        "shape",
        "seed",
        "actual_min",
        "actual_max",
        "element_count",
        "nonzero_count",
        "density",
        "path",
        "file_bytes",
        "sha256",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in fields})


def write_readme(root: Path, manifest: dict[str, Any]) -> None:
    counts = manifest["counts"]
    content = f"""# SpikeSprint Kernel Suite (SKS) v1

本目录由 `scripts/generate_sks_dataset.py` 生成。shape 统一写成 **M×K×N**：
spike `A` 为 `[M,K]`，weight `W` 为 `[K,N]`，计算合同为 `A @ W -> [M,N]`。

## 当前数据

- 真实 shape：ImageNet ViT-Base 4 个，COCO ViTDet 4 个；
- 每个 shape 的重复矩阵数：{manifest['generation']['repeats']}；
- binary spike：`int8`、取值 `{{0,1}}`；
- ternary spike：`int8`、取值 `{{-1,0,1}}`；
- binary/ternary 使用相同活动掩码，目标零比例为 {manifest['generation']['spike_sparsity']:.4f}；
- weight：W3--W8 的有符号 `int8` 逻辑值，范围为 `[-2^(b-1), 2^(b-1)-1]`；
- 文件数：{counts['matrix_files']}，逻辑数据量：{counts['matrix_payload_bytes']} bytes，磁盘 NPY 数据量：{counts['npy_file_bytes']} bytes。

NPY 保存的是未打包、C-contiguous 的逻辑矩阵。bit-pack、transpose 或设备专用布局应在
benchmark setup 阶段完成；除非专门测量转换成本，否则不要放入 kernel timing region。

## 索引和校验

- `manifest.json`：完整生成合同、逐文件 shape/range/density/SHA-256；
- `manifest.csv`：便于 benchmark 或表格工具读取；
- `sha256sums.txt`：可直接使用 `sha256sum -c sha256sums.txt`；
- `_SUCCESS`：只有全部文件生成并自检通过后才存在。

验证：

```bash
python scripts/generate_sks_dataset.py --output {root} --verify-only
```
"""
    (root / "README.md").write_text(content, encoding="utf-8")


def verify_dataset(root: Path, quiet: bool = False) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {manifest.get('schema_version')}")

    total_bytes = 0
    grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for index, record in enumerate(manifest["matrices"]):
        path = root / record["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != record["file_bytes"]:
            raise ValueError(f"size mismatch: {path}")
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != record["shape"]:
            raise ValueError(f"shape mismatch: {path}")
        if str(array.dtype) != record["dtype"]:
            raise ValueError(f"dtype mismatch: {path}")
        if not array.flags.c_contiguous:
            raise ValueError(f"matrix is not C-contiguous: {path}")
        actual_min = 127
        actual_max = -128
        actual_nonzero = 0
        rows_per_chunk = max(1, (16 << 20) // max(array.shape[-1], 1))
        for row_start in range(0, array.shape[0], rows_per_chunk):
            chunk = array[row_start : row_start + rows_per_chunk]
            actual_min = min(actual_min, int(chunk.min()))
            actual_max = max(actual_max, int(chunk.max()))
            actual_nonzero += int(np.count_nonzero(chunk))
        if actual_min != record["actual_min"] or actual_max != record["actual_max"]:
            raise ValueError(f"recorded min/max mismatch: {path}")
        if actual_nonzero != record["nonzero_count"]:
            raise ValueError(f"recorded nonzero count mismatch: {path}")
        if actual_min < -128 or actual_max > 127:
            raise ValueError(f"value outside int8: {path}")
        if record["role"] == "spike":
            allowed = set(record["allowed_values"])
            if not set(range(actual_min, actual_max + 1)) <= allowed:
                raise ValueError(f"invalid spike range: {path}")
        else:
            if actual_min < record["qmin"] or actual_max > record["qmax"]:
                raise ValueError(f"weight outside declared bit range: {path}")
        group = grouped.setdefault((record["workload_id"], record["repeat"]), {})
        group[record["encoding"]] = record
        total_bytes += path.stat().st_size
        if not quiet and (index + 1) % 40 == 0:
            print(f"verified {index + 1}/{len(manifest['matrices'])} matrices")

    if total_bytes != manifest["counts"]["npy_file_bytes"]:
        raise ValueError("aggregate NPY byte count mismatch")

    expected_group_size = 2 + len(WEIGHT_BITS)
    for (workload_id, repeat), group in grouped.items():
        if len(group) != expected_group_size:
            raise ValueError(f"incomplete matrix group: {workload_id}, repeat={repeat}")
        binary = np.load(root / group["binary"]["path"], mmap_mode="r", allow_pickle=False)
        ternary = np.load(root / group["ternary"]["path"], mmap_mode="r", allow_pickle=False)
        rows_per_chunk = max(1, (16 << 20) // max(binary.shape[-1], 1))
        for row_start in range(0, binary.shape[0], rows_per_chunk):
            row_stop = row_start + rows_per_chunk
            if not np.array_equal(
                binary[row_start:row_stop] != 0,
                ternary[row_start:row_stop] != 0,
            ):
                raise ValueError(
                    f"binary/ternary activity mask mismatch: {workload_id}, repeat={repeat}"
                )

        weight8_record = group["signed_int8_twos_complement_range"]
        weight8 = np.load(root / weight8_record["path"], mmap_mode="r", allow_pickle=False)
        rows_per_chunk = max(1, (16 << 20) // max(weight8.shape[-1], 1))
        for bits in WEIGHT_BITS[:-1]:
            record = group[f"signed_int{bits}_twos_complement_range"]
            weight = np.load(root / record["path"], mmap_mode="r", allow_pickle=False)
            qmin = -(1 << (bits - 1))
            for row_start in range(0, weight.shape[0], rows_per_chunk):
                row_stop = row_start + rows_per_chunk
                code8 = weight8[row_start:row_stop].astype(np.int16) + np.int16(128)
                expected = (code8 >> (8 - bits)) + np.int16(qmin)
                if not np.array_equal(weight[row_start:row_stop], expected):
                    raise ValueError(
                        f"W{bits}/W8 nested-bit mismatch: {workload_id}, repeat={repeat}"
                    )
    return manifest


def prepare_output(root: Path, overwrite: bool) -> None:
    root = root.resolve()
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"output already exists: {root}; use --overwrite")
        if root == Path("/") or len(root.parts) < 4:
            raise ValueError(f"refusing to remove broad path: {root}")
        shutil.rmtree(root)
    root.mkdir(parents=True)


def generate(args: argparse.Namespace) -> dict[str, Any]:
    root = args.output.resolve()
    prepare_output(root, args.overwrite)
    build_marker = root / "_BUILDING.json"
    build_marker.write_text(
        json.dumps({"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )

    records: list[dict[str, Any]] = []
    for workload_index, workload in enumerate(WORKLOADS, start=1):
        shape_name = f"m{workload['m']:04d}_k{workload['k']:04d}_n{workload['n']:04d}"
        for repeat in range(args.repeats):
            case_dir = root / workload["suite"] / shape_name / f"repeat_{repeat:03d}"
            records.extend(
                generate_spikes(
                    root,
                    case_dir,
                    workload,
                    repeat,
                    args.seed,
                    args.spike_sparsity,
                )
            )
            records.extend(generate_weights(root, case_dir, workload, repeat, args.seed))
        print(f"generated workload {workload_index}/{len(WORKLOADS)}: {workload['id']}")

    matrix_payload_bytes = sum(record["element_count"] for record in records)
    npy_file_bytes = sum(record["file_bytes"] for record in records)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "name": "SpikeSprint Kernel Suite",
        "short_name": "SKS",
        "version": "1.0",
        "shape_notation": "MxKxN",
        "gemm_contract": "A[M,K] @ W[K,N] -> C[M,N]",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generation": {
            "generator": "scripts/generate_sks_dataset.py",
            "numpy_version": np.__version__,
            "rng": "numpy.random.PCG64DXSM",
            "master_seed": args.seed,
            "repeats": args.repeats,
            "spike_sparsity": args.spike_sparsity,
            "binary_values": [0, 1],
            "ternary_values": [-1, 0, 1],
            "matched_binary_ternary_activity_mask": True,
            "ternary_nonzero_sign_probability": {"negative": 0.5, "positive": 0.5},
            "weight_bits": list(WEIGHT_BITS),
            "weight_distribution": "uniform signed integer over full b-bit range",
            "weight_cross_bit_control": "same uint64 stream, top b bits",
            "storage_dtype": "int8",
            "storage_layout": "row_major_c_contiguous",
        },
        "workloads": list(WORKLOADS),
        "counts": {
            "suites": 2,
            "workloads": len(WORKLOADS),
            "repeats_per_workload": args.repeats,
            "spike_files": len(WORKLOADS) * args.repeats * 2,
            "weight_files": len(WORKLOADS) * args.repeats * len(WEIGHT_BITS),
            "matrix_files": len(records),
            "matrix_payload_bytes": matrix_payload_bytes,
            "npy_file_bytes": npy_file_bytes,
        },
        "matrices": records,
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_csv_manifest(root / "manifest.csv", records)
    with (root / "sha256sums.txt").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f"{record['sha256']}  {record['path']}\n")
    write_readme(root, manifest)

    verify_dataset(root)
    build_marker.unlink()
    (root / "_SUCCESS").write_text(
        f"SKS v1 verified: {len(records)} matrices\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    args = parse_args()
    validate_args(args)
    if args.verify_only:
        manifest = verify_dataset(args.output.resolve())
        print(
            f"SKS verification PASS: {manifest['counts']['matrix_files']} matrices, "
            f"{manifest['counts']['npy_file_bytes']} NPY bytes"
        )
        return 0

    manifest = generate(args)
    print(
        f"SKS generation PASS: {manifest['counts']['matrix_files']} matrices at "
        f"{args.output.resolve()}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
