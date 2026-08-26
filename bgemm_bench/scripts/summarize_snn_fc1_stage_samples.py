#!/usr/bin/env python3
"""Summarize NCU source-counter samples for the S2 fused FC1 kernel."""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path


STAGES = ("A", "B", "C", "D", "E", "F")


def _stage_for(file_name: str, line: int | None) -> str | None:
    if file_name == "w5a1_bgemm_kernel.cu":
        if line is not None and 259 <= line <= 343:
            return "A"
        if line is not None and (
            349 <= line <= 398 or 493 <= line <= 542
        ):
            return "B"
        if line is not None and (
            403 <= line <= 491 or 543 <= line <= 544 or line == 59
        ):
            return "C"
        if line is not None and 548 <= line <= 612:
            return "D"
        if line is not None and 613 <= line <= 679:
            return "E"
        if line is not None and 680 <= line <= 695:
            return "F"
        # NVCC maps the out-of-line FP32 division slow path from line 665 to
        # the end of the instantiated kernel.
        if line == 765:
            return "E"
    if file_name.startswith("cuda_pipeline_"):
        return "B"
    if file_name == "bmma.cuh":
        return "C"
    if file_name in {"pack.cuh", "sm_30_intrinsics.hpp"}:
        return "F"
    return None


def _read_report(report: Path) -> Counter[str]:
    command = [
        "ncu",
        "--import",
        str(report),
        "--page",
        "source",
        "--print-source",
        "cuda,sass",
        "--csv",
    ]
    result = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    counts: Counter[str] = Counter()
    file_name = ""
    line: int | None = None
    unknown: list[tuple[str, int | None, str, int]] = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if len(row) == 2 and row[0] in {"File Path", "File Name"}:
            file_name = Path(row[1]).name
            line = None
            continue
        if len(row) < 8:
            continue
        if row[0].isdigit():
            line = int(row[0])
        if not row[2].startswith("0x"):
            continue
        samples = int(row[4]) if row[4].isdigit() else 0
        stage = _stage_for(file_name, line)
        if stage is None:
            if samples:
                unknown.append((file_name, line, row[3], samples))
            continue
        counts[stage] += samples
    if unknown:
        formatted = "\n".join(str(item) for item in unknown)
        raise RuntimeError(
            f"{report} has unclassified nonzero samples:\n{formatted}"
        )
    if sum(counts.values()) == 0:
        raise RuntimeError(f"{report} contains no classified PC samples")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--production-kernel-us",
        type=float,
        default=9.718,
        help="Uninstrumented torch.profiler time per fused FC1 launch.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    per_run = []
    pooled: Counter[str] = Counter()
    for report in args.reports:
        counts = _read_report(report)
        total = sum(counts.values())
        shares = {stage: 100.0 * counts[stage] / total for stage in STAGES}
        per_run.append(
            {
                "report": str(report),
                "samples": total,
                "counts": dict(counts),
                "shares_pct": shares,
            }
        )
        pooled.update(counts)

    pooled_total = sum(pooled.values())
    pooled_shares = {
        stage: 100.0 * pooled[stage] / pooled_total for stage in STAGES
    }
    output = {
        "schema_version": 1,
        "method": "NCU SourceCounters PC sampling, all warp samples",
        "kernel": "S2 fused FC1 W4A2+STBIF+pack, T1, M197 N3072 K768",
        "runs": per_run,
        "pooled_samples": pooled_total,
        "pooled_counts": {stage: pooled[stage] for stage in STAGES},
        "pooled_shares_pct": pooled_shares,
        "run_share_stdev_pct_points": {
            stage: statistics.stdev(
                run["shares_pct"][stage] for run in per_run
            )
            if len(per_run) > 1
            else 0.0
            for stage in STAGES
        },
        "production_kernel_us": args.production_kernel_us,
        "production_equivalent_us": {
            stage: args.production_kernel_us * pooled[stage] / pooled_total
            for stage in STAGES
        },
        "note": (
            "Percentages estimate warp-residency time. Equivalent microseconds "
            "scale those percentages by the uninstrumented production time; "
            "they are not independently timed stage durations."
        ),
    }

    print(
        "stage samples share_pct stdev_pp production_equivalent_us"
    )
    for stage in STAGES:
        print(
            f"{stage} {pooled[stage]:7d} "
            f"{pooled_shares[stage]:9.3f} "
            f"{output['run_share_stdev_pct_points'][stage]:8.3f} "
            f"{output['production_equivalent_us'][stage]:24.3f}"
        )
    print(f"total {pooled_total:7d} {sum(pooled_shares.values()):9.3f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(output, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
