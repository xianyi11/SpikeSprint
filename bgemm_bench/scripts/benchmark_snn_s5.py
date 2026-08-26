#!/usr/bin/env python3
"""Benchmark the S5 AA path against S4.3 in one process on one GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import benchmark_cuda_graph_inference as graph_benchmark  # noqa: E402
import benchmark_snn_s4_3 as benchmark  # noqa: E402
import benchmark_snn_s4_early_exit as early_exit  # noqa: E402
import eval_snn_timesteps as evaluation  # noqa: E402
from cuda_graph_inference import DeviceTailEarlyExitCUDAGraph  # noqa: E402


BASELINE = "S4.3"
CANDIDATE = "S5"
DEFAULT_OUTPUT = REPO_DIR / "results/snn_s4_3_s5_gpu0_20260806.json"

S75_RUNTIME_LOGICAL_VARIANTS = frozenset(
    {"S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S10", "S10.3"}
)
S752_FUSED_QKV_LOGICAL_VARIANTS = frozenset(
    {"S7.5.2", "S7.5.3", "S10", "S10.3"}
)
S753_FUSED_ENDPOINT_LOGICAL_VARIANTS = frozenset(
    {"S7.5.3", "S10", "S10.3"}
)

_VARIANT_SCOPED_ENVIRONMENT_KEYS = (
    "BGEMM_S5_AA_MODE",
    "BGEMM_S5_AA_ELIDE_AUX",
    "BGEMM_S10_QKV_TAIL",
    "BGEMM_S10_FUSED_STBIF_VEC4",
    "BGEMM_S10_FC1_VEC4",
    "BGEMM_S10_ENDPOINT_VEC4",
    "BGEMM_S10_3_AA_INT4",
    "BGEMM_S10_4_AA_COMPACT",
)
_VARIANT_CONFIGURATION_KEYS = (
    "BGEMM_SNN_STATE_VARIANT",
    "BGEMM_SNN_OPT_VARIANT",
    "BGEMM_SNN_FUSED_W4_QKV_STBIF",
    "BGEMM_S5_AA_MODE",
    "BGEMM_S5_AA_ELIDE_AUX",
    "BGEMM_S73_HEAD_ACCUMULATION",
    "BGEMM_S7_5_1_UNFUSED_FC1",
    "BGEMM_S7_5_2_FUSED_QKV_STBIF",
    "BGEMM_S7_5_3_FUSED_ENDPOINTS",
    "BGEMM_S7_5_3_FUSE_PROJECTION",
    "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1",
    "BGEMM_S10_QKV_TAIL",
    "BGEMM_S10_FUSED_STBIF_VEC4",
    "BGEMM_S10_FC1_VEC4",
    "BGEMM_S10_ENDPOINT_VEC4",
    "BGEMM_S10_3_AA_INT4",
    "BGEMM_S10_4_AA_COMPACT",
    "BGEMM_S9_ENABLE",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
) -> None:
    """Select graph-capture-time feature flags for one logical variant."""
    os.environ["BGEMM_S5_AA_MODE"] = str(candidate_mode)
    os.environ["BGEMM_S5_AA_ELIDE_AUX"] = (
        "1" if candidate_elide_auxiliary else "0"
    )
    s10_enabled = variant in {"S10", "S10.3"}
    os.environ["BGEMM_S10_QKV_TAIL"] = "1" if s10_enabled else "0"
    os.environ["BGEMM_S10_FUSED_STBIF_VEC4"] = (
        "1" if s10_enabled else "0"
    )
    os.environ["BGEMM_S10_3_AA_INT4"] = "1" if variant == "S10.3" else "0"
    # Standalone rejection benchmarks can opt in to these implementations.
    # Production S10 consistently selects only the measured-positive paths.
    os.environ["BGEMM_S10_FC1_VEC4"] = "0"
    os.environ["BGEMM_S10_ENDPOINT_VEC4"] = "0"


@contextmanager
def variant_environment(
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
):
    """Keep process-global launch flags scoped through runtime graph capture."""
    previous = {
        key: os.environ.get(key) for key in _VARIANT_SCOPED_ENVIRONMENT_KEYS
    }
    configure_variant_environment(
        variant, candidate_mode, candidate_elide_auxiliary
    )
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def snapshot_variant_environment() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in _VARIANT_CONFIGURATION_KEYS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=early_exit.DEFAULT_CHECKPOINT
    )
    parser.add_argument(
        "--snn-checkpoint",
        type=Path,
        help="Optional AsyncT SNN checkpoint supplying audited bias allocation.",
    )
    parser.add_argument("--data", type=Path, default=Path("/data/ImageNet/val"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument(
        "--policy-artifact",
        type=Path,
        default=benchmark.DEFAULT_POLICY,
    )
    parser.add_argument("--early-exit-repeats", type=int, default=3)
    parser.add_argument("--candidate-mode", type=int, choices=range(11), default=8)
    parser.add_argument(
        "--candidate-elide-auxiliary",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--s73-head-accumulation",
        choices=("decision", "custom_gemv"),
        default="decision",
        help="S7.3 head-tail A/B mode; ignored by other variants.",
    )
    parser.add_argument(
        "--skip-early-exit",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--candidate-first-capture",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reverse model allocation/capture order for ABBA bias checks.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def make_variant(
    checkpoint: Path,
    device: torch.device,
    variant: str,
    candidate_mode: int,
    candidate_elide_auxiliary: bool,
    snn_checkpoint: Path | None = None,
):
    configure_variant_environment(
        variant, candidate_mode, candidate_elide_auxiliary
    )
    logical_variant = variant
    runtime_variant = (
        "S7.5"
        if logical_variant in S75_RUNTIME_LOGICAL_VARIANTS
        else logical_variant
    )
    runtime, snn = benchmark.make_variant(
        checkpoint,
        device,
        runtime_variant,
        native_w4_fc1_stbif=logical_variant != "S7.5.1",
        native_w4_qkv_stbif=(
            logical_variant in S752_FUSED_QKV_LOGICAL_VARIANTS
        ),
        native_w4_s753_endpoints=(
            logical_variant in S753_FUSED_ENDPOINT_LOGICAL_VARIANTS
        ),
    )
    runtime.metadata["logical_snn_variant"] = logical_variant
    runtime.metadata["runtime_snn_variant_family"] = runtime_variant
    runtime.metadata["s10_qkv_tail"] = logical_variant in {"S10", "S10.3"}
    runtime.metadata["s10_all_fused_stbif_vec4"] = (
        logical_variant in {"S10", "S10.3"}
    )
    if snn_checkpoint is not None:
        evaluation.load_asynct_bias_allocation_(snn, snn_checkpoint)
    return runtime, snn


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.samples <= 0 or args.warmup < 0 or args.rounds <= 0:
        raise ValueError("samples/rounds must be positive and warmup nonnegative")
    if args.early_exit_repeats <= 0:
        raise ValueError("early-exit-repeats must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.snn_checkpoint is not None and not args.snn_checkpoint.is_file():
        raise FileNotFoundError(args.snn_checkpoint)
    if CANDIDATE in {"S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S8", "S8.1", "S8.3", "S9", "S9.2", "S10", "S10.3"} and args.snn_checkpoint is None:
        raise ValueError(
            f"{CANDIDATE} requires --snn-checkpoint with bias allocation"
        )
    if not args.data.is_dir():
        raise FileNotFoundError(args.data)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"{CANDIDATE} benchmark requires CUDA")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if CANDIDATE in {"S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S10", "S10.3"}:
        os.environ["BGEMM_S73_HEAD_ACCUMULATION"] = (
            args.s73_head_accumulation
        )

    samples, source_indices = graph_benchmark.load_samples(
        args.data, args.samples, args.seed, device
    )
    capture_input = samples[0]["images"].to(dtype=torch.float16)

    # The imported harness is intentionally reused so timing, accuracy, and
    # early-exit contracts stay identical to the published S4.3 experiment.
    benchmark.S4_2 = BASELINE
    benchmark.S4_3 = CANDIDATE
    benchmark.variant_input = lambda images, _variant: images.to(
        dtype=torch.float16
    )

    runtimes = {}
    models = {}
    runners = {}
    variant_environment_snapshots = {}
    capture_order = (
        (CANDIDATE, BASELINE)
        if args.candidate_first_capture
        else (BASELINE, CANDIDATE)
    )
    for variant in capture_order:
        with variant_environment(
            variant,
            args.candidate_mode,
            args.candidate_elide_auxiliary,
        ):
            runtime, model = make_variant(
                args.checkpoint,
                device,
                variant,
                args.candidate_mode,
                args.candidate_elide_auxiliary,
                args.snn_checkpoint,
            )
            runner = DeviceTailEarlyExitCUDAGraph.capture(
                model, capture_input, 8, warmup_requests=5
            )
            variant_environment_snapshots[variant] = (
                snapshot_variant_environment()
            )
        runtimes[variant] = runtime
        models[variant] = model
        runners[variant] = runner

    fixed = benchmark.fixed_horizon_benchmark(
        runners,
        {BASELINE: capture_input, CANDIDATE: capture_input},
        args.warmup,
        args.rounds,
    )
    accuracy = benchmark.accuracy_benchmark(runners, samples)
    comparison_key = f"{CANDIDATE}_vs_{BASELINE}"
    for row in fixed:
        row[comparison_key] = row.pop("S4.3_vs_S4.2")
    accuracy[comparison_key] = accuracy.pop("S4.3_vs_S4.2")

    early_exit_result = None
    policy = None
    if not args.skip_early_exit:
        if not args.policy_artifact.is_file():
            raise FileNotFoundError(args.policy_artifact)
        policy = json.loads(args.policy_artifact.read_text(encoding="utf-8"))
        expected_source_indices = policy["source_indices"]
        if source_indices != expected_source_indices:
            raise RuntimeError(
                "sample order differs from the early-exit policy artifact"
            )
        positions = list(range(len(samples)))
        random.Random(args.seed ^ 0x541).shuffle(positions)
        calibration_count = round(
            len(positions) * float(policy["calibration_split"]["fraction"])
        )
        calibration_positions = set(positions[:calibration_count])
        validation_samples = [
            sample
            for position, sample in enumerate(samples)
            if position not in calibration_positions
        ]
        early_exit_result = benchmark.early_exit_benchmark(
            runners,
            validation_samples,
            float(policy["calibration"]["selected"]["threshold"]),
            args.early_exit_repeats,
            args.warmup,
        )
        early_exit_result[comparison_key] = early_exit_result.pop(
            "S4.3_vs_S4.2"
        )

    s8_slot_snapshot = None
    s9_tag_snapshot = None
    if CANDIDATE == "S8":
        def sparse_structure_stats(
            row_entries: list[torch.Tensor], in_features: int
        ) -> dict[str, object]:
            run_histogram = {
                "1": 0,
                "2": 0,
                "3": 0,
                "4-7": 0,
                "8-15": 0,
                "16+": 0,
            }
            k64_histogram = {str(index): 0 for index in range(65)}
            reuse_occurrence = {str(index): 0 for index in range(1, 5)}
            union_slots = 0
            independent_slots = 0

            row_sets: list[set[int]] = []
            for row in row_entries:
                selected = sorted(
                    int(value) & 0xFFF for value in row.tolist()
                )
                selected_set = set(selected)
                row_sets.append(selected_set)

                if selected:
                    run_length = 1
                    for previous, current in zip(selected, selected[1:]):
                        if current == previous + 1:
                            run_length += 1
                            continue
                        bucket = (
                            str(run_length)
                            if run_length <= 3
                            else (
                                "4-7"
                                if run_length <= 7
                                else ("8-15" if run_length <= 15 else "16+")
                            )
                        )
                        run_histogram[bucket] += 1
                        run_length = 1
                    bucket = (
                        str(run_length)
                        if run_length <= 3
                        else (
                            "4-7"
                            if run_length <= 7
                            else ("8-15" if run_length <= 15 else "16+")
                        )
                    )
                    run_histogram[bucket] += 1

                tile_counts = [0] * ((in_features + 63) // 64)
                for index in selected_set:
                    tile_counts[index // 64] += 1
                for count in tile_counts:
                    k64_histogram[str(count)] += 1

            for first in range(0, len(row_sets), 4):
                rows = row_sets[first : first + 4]
                if not rows:
                    continue
                independent_slots += sum(len(row) for row in rows)
                union_slots += len(set().union(*rows))
                for index in set().union(*rows):
                    reuse_occurrence[str(sum(index in row for row in rows))] += 1

            return {
                "selected_k_run_length_histogram": run_histogram,
                "k64_active_count_histogram": k64_histogram,
                "m32_union_slots": union_slots,
                "m8_independent_slots": independent_slots,
                "m32_union_to_m8_slot_ratio": (
                    union_slots / independent_slots
                    if independent_slots
                    else 0.0
                ),
                "m32_k_reuse_occurrence_histogram": reuse_occurrence,
            }

        def collect_s8_slots() -> list[dict[str, object]]:
            rows = []
            for name, slot in runtimes[CANDIDATE]._native_stbif_slots.items():
                workspace = slot.get("workspace")
                counts = getattr(workspace, "s8_segment_counts", None)
                entries = getattr(workspace, "s8_segment_entries", None)
                row_ptr = getattr(workspace, "s8_counts", None)
                csr_entries = getattr(workspace, "s8_entries", None)
                row_headers = getattr(workspace, "s8_row_headers", None)
                row_slab_entries = getattr(workspace, "s8_row_entries", None)
                uses_rowslab = (
                    row_headers is not None and row_slab_entries is not None
                )
                uses_csr = (
                    counts is not None
                    and entries is not None
                    and row_ptr is not None
                    and csr_entries is not None
                )
                if uses_rowslab == uses_csr:
                    continue
                if uses_rowslab:
                    headers_host = row_headers.detach().cpu().to(torch.int64)
                    entries_host = row_slab_entries.detach().cpu()
                    groups = int(headers_host.numel())
                    in_features = int(entries_host.shape[1])
                    group_counts = (headers_host >> 16) & 0xFFFF
                    active_slots = int(group_counts.sum().item())
                    row_entry_views = [
                        entries_host[group, : int(group_counts[group])]
                        for group in range(groups)
                    ]
                    storage = "producer_direct_row_slab"
                    row_index_dtype = str(row_headers.dtype)
                else:
                    counts_host = counts.detach().cpu()
                    row_ptr_host = row_ptr.detach().cpu()
                    csr_entries_host = csr_entries.detach().cpu()
                    groups = int(counts_host.shape[0])
                    in_features = int(entries.shape[1]) * 32
                    group_counts = row_ptr_host[1:] - row_ptr_host[:-1]
                    active_slots = int(row_ptr_host[-1].item())
                    if not torch.equal(
                        group_counts, counts_host.sum(dim=1)
                    ):
                        raise RuntimeError(
                            f"S8 CSR row_ptr mismatch for producer {name!r}"
                        )
                    row_entry_views = [
                        csr_entries_host[
                            int(row_ptr_host[group]) :
                            int(row_ptr_host[group + 1])
                        ]
                        for group in range(groups)
                    ]
                    storage = "compact_csr"
                    row_index_dtype = str(row_ptr.dtype)
                padded_slots = int(
                    (((group_counts + 63) // 64) * 64).sum().item()
                )
                rows.append(
                    {
                        "producer": name,
                        "groups": groups,
                        "in_features": in_features,
                        "active_slots": active_slots,
                        "active_slot_fraction": active_slots
                        / (groups * in_features),
                        "padded_slots": padded_slots,
                        "int4_k64_tiles": padded_slots // 64,
                        "sparse_storage": storage,
                        "row_index_dtype": row_index_dtype,
                        "structure": sparse_structure_stats(
                            row_entry_views, in_features
                        ),
                    }
                )
            return rows

        by_timestep = []
        for horizon in range(1, 9):
            runners[CANDIDATE].replay_until(
                images=capture_input,
                thresholds=float("inf"),
                min_timestep=horizon,
                max_timestep=horizon,
            )
            by_timestep.append(
                {"timestep": horizon, "layers": collect_s8_slots()}
            )
        slot_rows = by_timestep[-1]["layers"]
        s8_slot_snapshot = {
            "contract": "post_benchmark_device_snapshot_not_in_timing",
            "layers": slot_rows,
            "by_timestep": by_timestep,
            "active_slots": sum(
                row["active_slots"] for row in slot_rows
            ),
            "padded_slots": sum(
                row["padded_slots"] for row in slot_rows
            ),
        }
    elif CANDIDATE == "S8.1":
        def collect_s81_tiles() -> list[dict[str, object]]:
            rows = []
            for name, slot in runtimes[CANDIDATE]._native_stbif_slots.items():
                workspace = slot.get("workspace")
                flags = getattr(workspace, "s81_k64_flags", None)
                if flags is None:
                    continue
                flags_host = flags.detach().cpu().bool()
                logical_m16 = (int(workspace.rows) + 15) // 16
                logical_flags = flags_host[:logical_m16]
                total_tiles = int(logical_flags.numel())
                active_tiles = int(logical_flags.sum().item())
                skipped_tiles = total_tiles - active_tiles
                rows.append(
                    {
                        "producer": name,
                        "rows": int(workspace.rows),
                        "logical_m16_groups": logical_m16,
                        "padded_m16_groups": int(flags_host.shape[0]),
                        "k64_tiles": int(flags_host.shape[1]),
                        "total_m16_k64_tiles": total_tiles,
                        "active_m16_k64_tiles": active_tiles,
                        "skipped_m16_k64_tiles": skipped_tiles,
                        "skipped_m16_k64_fraction": (
                            skipped_tiles / total_tiles if total_tiles else 0.0
                        ),
                        "int4_mma_dense": total_tiles * 96,
                        "int4_mma_executed": active_tiles * 96,
                        "int4_mma_skipped": skipped_tiles * 96,
                        "logical_weight_bytes_skipped": skipped_tiles * 24576,
                        "logical_activation_global_bytes_skipped": (
                            skipped_tiles * 6144
                        ),
                        "producer_fragment_bytes_written": active_tiles * 512,
                    }
                )
            return rows

        def summarize_s81_tiles(
            layers: list[dict[str, object]],
        ) -> dict[str, object]:
            total = sum(int(row["total_m16_k64_tiles"]) for row in layers)
            active = sum(int(row["active_m16_k64_tiles"]) for row in layers)
            skipped = total - active
            return {
                "total_m16_k64_tiles": total,
                "active_m16_k64_tiles": active,
                "skipped_m16_k64_tiles": skipped,
                "skipped_m16_k64_fraction": (
                    skipped / total if total else 0.0
                ),
                "int4_mma_dense": total * 96,
                "int4_mma_executed": active * 96,
                "int4_mma_skipped": skipped * 96,
                "logical_weight_bytes_skipped": skipped * 24576,
                "logical_activation_global_bytes_skipped": skipped * 6144,
                "producer_fragment_bytes_written": active * 512,
            }

        by_timestep = []
        for horizon in range(1, 9):
            runners[CANDIDATE].replay_until(
                images=capture_input,
                thresholds=float("inf"),
                min_timestep=horizon,
                max_timestep=horizon,
            )
            layers = collect_s81_tiles()
            by_timestep.append(
                {
                    "timestep": horizon,
                    "layers": layers,
                    **summarize_s81_tiles(layers),
                }
            )
        s8_slot_snapshot = {
            "contract": "post_benchmark_device_snapshot_not_in_timing",
            "format": "producer_fused_fixed_coordinate_m16_k64_bitmap",
            "consumer": "int4_m16n8k64_m16n64_k256_shared_stage",
            "by_timestep": by_timestep,
            "layers": by_timestep[-1]["layers"],
        }
    elif CANDIDATE == "S8.3":
        def collect_s83_unions() -> list[dict[str, object]]:
            layers = []
            for name, slot in runtimes[CANDIDATE]._native_stbif_slots.items():
                workspace = slot.get("workspace")
                headers = getattr(workspace, "s83_row_headers", None)
                k_indices = getattr(workspace, "s83_row_k_indices", None)
                masks = getattr(workspace, "s83_row_masks", None)
                if headers is None or k_indices is None or masks is None:
                    continue
                headers_host = headers.detach().cpu().to(torch.int64)
                masks_host = masks.detach().cpu()
                counts = (headers_host >> 16) & 0xFFFF
                reuse_histogram = {str(value): 0 for value in range(1, 5)}
                independent_slots = 0
                union_slots = int(counts.sum().item())
                padded_slots = int(
                    (((counts + 255) // 256) * 256).sum().item()
                )
                for group, count in enumerate(counts.tolist()):
                    for signed_word in masks_host[group, : int(count)].tolist():
                        word = int(signed_word) & ((1 << 64) - 1)
                        reuse = sum(
                            ((word >> (subgroup * 16)) & 0xFFFF) != 0
                            for subgroup in range(4)
                        )
                        if reuse:
                            reuse_histogram[str(reuse)] += 1
                            independent_slots += reuse
                layers.append(
                    {
                        "producer": name,
                        "m32_groups": int(headers_host.numel()),
                        "in_features": int(k_indices.shape[1]),
                        "union_slots": union_slots,
                        "independent_m8_slots": independent_slots,
                        "union_to_independent_ratio": (
                            union_slots / independent_slots
                            if independent_slots
                            else 0.0
                        ),
                        "union_capacity_fraction": union_slots
                        / int(k_indices.numel()),
                        "padded_k_slots": padded_slots,
                        "k256_batches": padded_slots // 256,
                        "reuse_occurrence_histogram": reuse_histogram,
                        "metadata_bytes": union_slots * 10,
                        "logical_w4_gather_bytes": union_slots
                        * (768 // 64) * 32,
                    }
                )
            return layers

        by_timestep = []
        for horizon in range(1, 9):
            runners[CANDIDATE].replay_until(
                images=capture_input,
                thresholds=float("inf"),
                min_timestep=horizon,
                max_timestep=horizon,
            )
            by_timestep.append(
                {"timestep": horizon, "layers": collect_s83_unions()}
            )
        final_layers = by_timestep[-1]["layers"]
        s8_slot_snapshot = {
            "contract": "post_benchmark_device_snapshot_not_in_timing",
            "format": "M32_four_M8_union_int16_K_int64_masks",
            "cta": "M32xN64",
            "by_timestep": by_timestep,
            "layers": final_layers,
            "union_slots": sum(row["union_slots"] for row in final_layers),
            "independent_m8_slots": sum(
                row["independent_m8_slots"] for row in final_layers
            ),
        }
    elif CANDIDATE in {"S9", "S9.2"}:
        def collect_s9_tags(horizon: int) -> dict[str, object]:
            histogram = {str(tag): 0 for tag in range(4)}
            pair_histogram = {
                f"{upper}{lower}": 0
                for upper in range(4)
                for lower in range(4)
            }
            layers = []
            runtime = runtimes[CANDIDATE]
            slot_maps = (
                runtime._native_dyht_endpoint_stbif_slots,
                runtime._native_dyht_stbif_slots,
                runtime._native_stbif_slots,
                runtime._native_w4_proj_residual_dyht_stbif_slots,
            )
            for producer, (_key, tag_words) in sorted(
                runtime._s9_tag_slots.items()
            ):
                producer_slot = next(
                    (
                        slots[producer]
                        for slots in slot_maps
                        if producer in slots
                    ),
                    None,
                )
                if producer_slot is None:
                    raise RuntimeError(
                        f"S9 tag snapshot cannot resolve {producer!r}"
                    )
                workspace = producer_slot["workspace"]
                if CANDIDATE == "S9.2":
                    # CUDA Graph capture alternates the two tag buffers. After
                    # T8 capture, the public/current field is the even buffer
                    # and the previous field is the odd buffer.
                    tag_words = (
                        workspace.s9_density_tags
                        if horizon % 2 == 0
                        else workspace.s9_previous_density_tags
                    )
                packed_shape = getattr(workspace, "packed_shape", None)
                if packed_shape is None:
                    packed_shape = getattr(workspace, "input_shape", None)
                if packed_shape is None:
                    packed_shape = getattr(workspace, "output_shape", None)
                if packed_shape is None:
                    raise RuntimeError(
                        f"S9 workspace for {producer!r} has no logical shape"
                    )
                rows = 1
                for dimension in packed_shape[:-1]:
                    rows *= int(dimension)
                columns = int(packed_shape[-1])
                logical_m16 = (rows + 15) // 16
                logical_k256 = (columns + 255) // 256
                words = tag_words[:logical_m16].detach().cpu().tolist()
                byte_tags = tag_words.ndim == 2
                layer_histogram = {str(tag): 0 for tag in range(4)}
                layer_pair_histogram = dict.fromkeys(pair_histogram, 0)
                for word in words:
                    for k256 in range(logical_k256):
                        tag = (
                            int(word[k256]) & 3
                            if byte_tags
                            else (int(word) >> (2 * k256)) & 3
                        )
                        layer_histogram[str(tag)] += 1
                        histogram[str(tag)] += 1
                for m16 in range(0, logical_m16, 2):
                    for k256 in range(logical_k256):
                        first = (
                            int(words[m16][k256]) & 3
                            if byte_tags
                            else (int(words[m16]) >> (2 * k256)) & 3
                        )
                        second = (
                            (int(words[m16 + 1][k256]) & 3)
                            if byte_tags and m16 + 1 < logical_m16
                            else (
                                (int(words[m16 + 1]) >> (2 * k256)) & 3
                                if m16 + 1 < logical_m16
                                else 0
                            )
                        )
                        pair = f"{first}{second}"
                        layer_pair_histogram[pair] += 1
                        pair_histogram[pair] += 1
                layers.append(
                    {
                        "producer": producer,
                        "rows": rows,
                        "columns": columns,
                        "blocks": logical_m16 * logical_k256,
                        "tag_histogram": layer_histogram,
                        "m32_pair_histogram": layer_pair_histogram,
                    }
                )
            total = sum(histogram.values())
            return {
                "layers": layers,
                "tag_histogram": histogram,
                "m32_pair_histogram": pair_histogram,
                "tag_fraction": {
                    key: value / total if total else 0.0
                    for key, value in histogram.items()
                },
                "blocks": total,
            }

        by_timestep = []
        for horizon in range(1, 9):
            runners[CANDIDATE].replay_until(
                images=capture_input,
                thresholds=float("inf"),
                min_timestep=horizon,
                max_timestep=horizon,
            )
            by_timestep.append(
                {
                    "timestep": horizon,
                    "scheduled": (
                        getattr(
                            runtimes[CANDIDATE], "s9_timesteps", None
                        )
                        is None
                        or horizon - 1
                        in runtimes[CANDIDATE].s9_timesteps
                    ),
                    **collect_s9_tags(horizon),
                }
            )
        s9_tag_snapshot = {
            "contract": "post_benchmark_device_snapshot_not_in_timing",
            "profile": "aggressive",
            "tau_skip_count": 0,
            "tau_binary_count": 512,
            "by_timestep": by_timestep,
        }

    s10_provenance = None
    if CANDIDATE in {"S10", "S10.3"}:
        from torch_extension.native_bgemm import load_native_extension

        extension = load_native_extension()
        extension_path = Path(extension.__file__).resolve()
        s10_sources = (
            REPO_DIR / "torch_extension/w5a1_bgemm_kernel.cu",
            REPO_DIR / "torch_extension/stbif_vec4.cuh",
            REPO_DIR / "torch_extension/imma_aa_kernel.cu",
            REPO_DIR / "torch_extension/imma_aa.py",
            REPO_DIR / "torch_extension/w5a1_bgemm.cpp",
            REPO_DIR / "torch_extension/native_qkv_stbif.py",
            REPO_DIR / "deploy_runtime.py",
            REPO_DIR / "scripts/benchmark_snn_s10.py",
            *(
                (REPO_DIR / "scripts/benchmark_snn_s10_3.py",)
                if CANDIDATE == "S10.3"
                else ()
            ),
        )
        s10_provenance = {
            "sources": {
                str(path.relative_to(REPO_DIR)): sha256_file(path)
                for path in s10_sources
            },
            "extension_binary": str(extension_path),
            "extension_sha256": sha256_file(extension_path),
        }

    payload = {
        "schema_version": 1,
        "experiment": f"snn_{BASELINE.lower()}_vs_{CANDIDATE.lower()}",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "snn_checkpoint": (
            str(args.snn_checkpoint.resolve())
            if args.snn_checkpoint is not None
            else None
        ),
        "data": str(args.data.resolve()),
        "s10_provenance": s10_provenance,
        "source_indices": source_indices,
        "candidate": {
            "optimization_mode": (
                14
                if CANDIDATE == "S10.3"
                else 13
                if CANDIDATE == "S10"
                else 12
                if CANDIDATE in {"S7.2", "S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S8", "S8.1", "S8.3", "S9", "S9.2"}
                else (11 if CANDIDATE == "S7.1" else args.candidate_mode)
            ),
            "elide_auxiliary_workspace": args.candidate_elide_auxiliary,
            "attention_bias_math": (
                "integer_cutoff_exact_s7_fp32"
                if CANDIDATE in {"S7.2", "S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S8", "S8.1", "S8.3", "S9", "S9.2", "S10", "S10.3"}
                else ("float16" if CANDIDATE == "S7.1" else "float32")
            ),
            "w4a2_linear": (
                {
                    "dual_PN_accumulator": True,
                    "weight_plane_unroll": True,
                    "fixed_K_tiles": {"K768": 2, "K3072": 6},
                    "FC1_initialize_template": True,
                    "FC1_steady_state_prefetch": False,
                    "FC2_CTA": (
                        "M16xN64" if CANDIDATE == "S8.1" else "M32xN64"
                    ),
                }
                if CANDIDATE in {
                    "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S8", "S8.1", "S8.3", "S9", "S9.2", "S10", "S10.3"
                }
                else None
            ),
            "dyht_endpoint_elimination": (
                {
                    "shared_checkpoint_path": True,
                    "runtime_state": ["cumulative_input_fp16", "tracer_int8"],
                    "elided_state": ["voltage_fp16"],
                    "elided_operations": [
                        "current_DyHT_clip",
                        "previous_DyHT_recompute",
                        "DyHT_delta_subtract",
                        "materialized_allocated_current",
                    ],
                    "endpoint_register_compute": "fp32",
                }
                if CANDIDATE in {"S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S8", "S8.1", "S8.3", "S9", "S9.2", "S10", "S10.3"}
                else None
            ),
            "ordinary_w4a2_pipeline": (
                {
                    "K_stage": 256,
                    "stages": 2,
                    "shared_mib_per_cta": {
                        "qkv_fc2": 20,
                        "projection_with_transpose": (
                            20 if CANDIDATE in {"S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S10", "S10.3"} else 24
                        ),
                    },
                    "target_resident_ctas_per_sm": 3,
                }
                if CANDIDATE in {"S7.2", "S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S8", "S8.1", "S8.3", "S9", "S9.2", "S10", "S10.3"}
                else None
            ),
            "s74_shared_transpose": (
                {
                    "logical_shape": [32, 64],
                    "physical_shape_fp16": [32, 72],
                    "stage_and_transpose_lifetime_alias": True,
                    "dynamic_shared_kib": 20,
                    "qkv_linear": {
                        "shape_mkn": [197, 768, 2304],
                        "epilogue": "aliased_fp16_cooperative_transpose",
                        "resident_cta_contract": 2,
                        "registers_per_thread": 128,
                        "global_store_sectors_direct": 56736,
                        "global_store_sectors_optimized": 28368,
                        "override": (
                            "BGEMM_S7_4_QKV_TRANSPOSE_MODE="
                            "direct|2cta|3cta"
                        ),
                    },
                    "fc2_weight_only_three_stage": {
                        "implemented": True,
                        "default_enabled": False,
                        "reason": "rejected_by_same_process_and_ncu_ab",
                        "override": "BGEMM_S7_4_FC2_WEIGHT_3_STAGE=1",
                    },
                }
                if CANDIDATE in {"S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S10", "S10.3"}
                else None
            ),
            "s75_four_plane_activation_reuse": (
                {
                    "ordinary_k256": {
                        "operators": ["qkv", "projection", "fc2"],
                        "activation_fragment_loads_per_warp_per_k256": {
                            "S7.4": {"LDS.128": 8},
                            "S7.5": {"LDS.128": 2},
                        },
                    },
                    "fused_fc1_k512": {
                        "activation_fragment_loads_per_warp_per_k512": {
                            "S7.4": {"LDS.128": 16},
                            "S7.5": {"LDS.128": 4},
                        },
                        "weight_plane_then_k256_order_preserved": True,
                    },
                    "master_override": "BGEMM_S7_5_FOUR_PLANE_A_REUSE=0|1",
                    "ordinary_override": "BGEMM_S7_5_ORDINARY_A_REUSE=0|1",
                    "fc2_candidate_override": "BGEMM_S7_5_FC2_A_REUSE=0|1",
                    "fc2_default_enabled": True,
                    "fc1_override": "BGEMM_S7_5_FC1_A_REUSE=0|1",
                    "fc1_steady_candidate_override": (
                        "BGEMM_S7_5_FC1_STEADY_A_REUSE=0|1"
                    ),
                    "fc1_steady_default_enabled": True,
                }
                if CANDIDATE in S75_RUNTIME_LOGICAL_VARIANTS
                else None
            ),
            "s751_unfused_fc1": (
                {
                    "runtime_family": "S7.5",
                    "native_w4_fc1_stbif": False,
                    "path": [
                        "ordinary_S7.5_W4A2_FP16_FC1",
                        "standalone_FP16_voltage_INT8_tracer_ST_BIF",
                        "fragment_major_PN_pack",
                        "ordinary_S7.5_W4A2_FC2",
                    ],
                    "qkv_aligned_state_math": True,
                    "extra_kernel_launches_per_block_timestep": 1,
                    "applies_to_all_blocks_and_all_timesteps": True,
                }
                if CANDIDATE == "S7.5.1"
                else None
            ),
            "s752_fused_qkv_stbif": (
                {
                    "runtime_family": "S7.5",
                    "feature": "BGEMM_S7_5_2_FUSED_QKV_STBIF=1",
                    "path": [
                        "S7.5_W4A2_QKV_M32N64_K256_pipeline",
                        "shared_FP16_QKV_tile",
                        "FP16_voltage_INT8_cumulative_ST_BIF",
                    ],
                    "dense_qkv_handoff_elided_bytes_per_block_step": (
                        2 * 197 * 2304 * 2
                    ),
                    "applies_to_all_blocks_and_all_timesteps": True,
                }
                if CANDIDATE in S752_FUSED_QKV_LOGICAL_VARIANTS
                else None
            ),
            "s753_fused_linear_endpoints": (
                {
                    "runtime_family": "S7.5",
                    "feature": "BGEMM_S7_5_3_FUSED_ENDPOINTS=1",
                    "projection_boundaries": 12,
                    "fc2_to_next_norm1_boundaries": 11,
                    "last_fc2": "preserved_for_classifier_tail",
                    "applies_to_all_blocks_and_all_timesteps": True,
                }
                if CANDIDATE in S753_FUSED_ENDPOINT_LOGICAL_VARIANTS
                else None
            ),
            "s10_qkv_tail": (
                {
                    "runtime_family": "S7.5",
                    "inherits": "S7.5.3",
                    "feature": "BGEMM_S10_QKV_TAIL=1",
                    "applies_to_all_blocks_and_all_timesteps": True,
                }
                if CANDIDATE in {"S10", "S10.3"}
                else None
            ),
            "s10_all_fused_stbif_vec4": (
                {
                    "runtime_family": "S7.5",
                    "inherits": "S7.5.3",
                    "master_feature": "BGEMM_S10_FUSED_STBIF_VEC4=1",
                    "production_enabled": [
                        "QKV_fused_STBIF_init_and_steady",
                        "projection_and_FC2_endpoint_init_only_state",
                        "AA_attention_STBIF",
                        "AA_after_attention_STBIF_pack",
                    ],
                    "retained_mature_vector_paths": [
                        "FC1_lane_parallel_STBIF_and_ballot_pack",
                        "projection_endpoint_half2_char4_STBIF_steady",
                        "FC2_endpoint_half2_char4_STBIF_steady",
                    ],
                    "measured_negative_candidates": {
                        "FC1_half2_grouping": "BGEMM_S10_FC1_VEC4=1",
                        "endpoint_packed_byte_predicates": (
                            "BGEMM_S10_ENDPOINT_VEC4=1"
                        ),
                    },
                    "applies_to_all_blocks_and_all_timesteps": True,
                }
                if CANDIDATE in {"S10", "S10.3"}
                else None
            ),
            "s10_3_int4_aa": (
                {
                    "runtime_family": "S7.5",
                    "inherits": "S10",
                    "feature": "BGEMM_S10_3_AA_INT4=1",
                    "producer_handoff": {
                        "Q": "uint8[BH,208,32]_signed_nibble_rowmajor",
                        "K": (
                            "uint8[BH,208,32]_flattened_"
                            "[BH,N8,half,lane,uint32]"
                        ),
                        "V": (
                            "uint8[BH,64,128]_flattened_"
                            "[BH,N8,K64,half,lane,uint32]"
                        ),
                        "standalone_pack_launch": False,
                    },
                    "aa_optimization_mode": 14,
                    "tensor_core_instruction": (
                        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32"
                    ),
                    "applies_to_all_blocks_and_all_timesteps": True,
                }
                if CANDIDATE == "S10.3"
                else None
            ),
            "s73_classifier_tail": (
                {
                    "final_residual_mean_endpoint_fused": True,
                    "device_tail_logit_accumulation": (
                        "fused_into_top2_decision"
                        if args.s73_head_accumulation == "decision"
                        else "fused_into_custom_head_gemv"
                    ),
                    "head_gemv_candidate": args.s73_head_accumulation,
                }
                if CANDIDATE in {"S7.3", "S7.4", "S7.5", "S7.5.1", "S7.5.2", "S7.5.3", "S10", "S10.3"}
                else None
            ),
            "s8_slot_snapshot": s8_slot_snapshot,
            "s9_tag_snapshot": s9_tag_snapshot,
            "s8_csr": (
                {
                    "format": os.environ.get(
                        "BGEMM_S8_FORMAT", "rowslab"
                    ).lower(),
                    "row_ptr_dtype": "int32",
                    "entry_dtype": "int32",
                    "entry_fields": ["K_index", "positive_mask", "negative_mask"],
                    "M_index": "implicit_in_row_ptr_interval",
                    "builder": (
                        "elided_producer_direct_row_slab"
                        if os.environ.get(
                            "BGEMM_S8_FORMAT", "rowslab"
                        ).lower() == "rowslab"
                        else "25_independent_M8_CTAs_no_atomic_no_grid_sync"
                    ),
                    "gather": os.environ.get(
                        "BGEMM_S8_GATHER_MODE", "cta_async_swizzle"
                    ).lower(),
                    "consumer": os.environ.get(
                        "BGEMM_S8_FC2_KERNEL", "s4"
                    ).lower(),
                    "tensor_core_instruction": (
                        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32"
                    ),
                }
                if CANDIDATE == "S8"
                else None
            ),
            "s83_union": (
                {
                    "cta": "M32xN64",
                    "subgroups": 4,
                    "k_index_dtype": "int16",
                    "mask_dtype": "int64",
                    "entry_bytes": 10,
                    "k_batch": 256,
                    "weight_gather": "two_aligned_uint4_per_K_for_N64",
                    "tensor_core_instruction": (
                        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32"
                    ),
                }
                if CANDIDATE == "S8.3"
                else None
            ),
            "s81_int4_k64_bitmap": (
                {
                    "cta": "M16xN64",
                    "bitmap_tile": "M16xK64",
                    "bitmap_dtype": "uint8",
                    "producer": "fused_FC1_STBIF_fragment_ready_INT4_A",
                    "weight_layout": "static_fragment_ready_INT4_B",
                    "k_stage": 256,
                    "activation_shared_bytes": 2048,
                    "inactive_work": "bitmap_read_and_uniform_branch_only",
                    "tensor_core_instruction": (
                        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32"
                    ),
                }
                if CANDIDATE == "S8.1"
                else None
            ),
        },
        "timing_contract": {
            "runner": "DeviceTailEarlyExitCUDAGraph",
            "same_process": True,
            "same_gpu": True,
            "alternating_order": True,
            "capture_order": list(capture_order),
            "input_dtype": "torch.float16",
            "external_input_conversion_and_staging_excluded": True,
            "captured_ingress_d2d_included": True,
            "timer": "perf_counter_ns around replay_until and final sync",
        },
        "variant_environment_snapshots": variant_environment_snapshots,
        "fixed_horizons": fixed,
        "accuracy": accuracy,
        "early_exit": early_exit_result,
        "policy_artifact": (
            str(args.policy_artifact.resolve()) if policy is not None else None
        ),
        "dtype_audit": {
            variant: benchmark.dtype_audit(
                runtimes[variant], models[variant], runners[variant]
            )
            for variant in (BASELINE, CANDIDATE)
        },
        "runtime_counters": {
            variant: {
                key: value
                for key, value in runtimes[variant].counters.items()
                if "aa" in key
                or "qkv" in key
                or "allocated_bytes" in key
                or "s9" in key
                or "s10" in key
            }
            for variant in (BASELINE, CANDIDATE)
        },
        "dyht_runtime_contract": {
            variant: {
                "endpoint_enabled": runtimes[variant].metadata.get(
                    "native_dyht_endpoint_stbif"
                ),
                "endpoint_contract": runtimes[variant].metadata.get(
                    "native_dyht_endpoint_stbif_contract"
                ),
                "layers": runtimes[variant].metadata.get(
                    "native_dyht_endpoint_stbif_layers"
                ),
            }
            for variant in (BASELINE, CANDIDATE)
        },
        "contracts": {
            variant: runners[variant].contract.to_dict()
            for variant in (BASELINE, CANDIDATE)
        },
        "invariants": {
            variant: runners[variant].validate_replay_invariants()
            for variant in (BASELINE, CANDIDATE)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"WROTE {args.output}")
    for row in fixed:
        timing = row["timing"]
        print(
            "T{} {}={:.6f} ms {}={:.6f} ms saved={:+.3f} us".format(
                row["horizon"],
                BASELINE,
                timing[BASELINE]["median_ms"],
                CANDIDATE,
                timing[CANDIDATE]["median_ms"],
                (
                    timing[BASELINE]["median_ms"]
                    - timing[CANDIDATE]["median_ms"]
                )
                * 1000.0,
            )
        )
    print(
        "T8 accuracy {}={:.3f}% {}={:.3f}%".format(
            BASELINE,
            accuracy["curves"][BASELINE][-1]["top1"],
            CANDIDATE,
            accuracy["curves"][CANDIDATE][-1]["top1"],
        )
    )
    if early_exit_result is not None:
        print(
            "early-exit mean {}={:.6f} ms {}={:.6f} ms".format(
                BASELINE,
                early_exit_result["timing"][BASELINE]["mean_ms"],
                CANDIDATE,
                early_exit_result["timing"][CANDIDATE]["mean_ms"],
            )
        )


if __name__ == "__main__":
    main()
