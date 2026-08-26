#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.evaluate_deployed_quality import _summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge deployed-quality shards")
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows: list[dict] = []
    summaries = []
    for rank in range(args.num_shards):
        directory = args.input_root / f"shard{rank:02d}"
        summary_path = directory / "summary.json"
        if summary_path.is_file():
            summaries.append(json.loads(summary_path.read_text()))
        with (directory / "predictions.jsonl").open() as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    if not summaries:
        raise FileNotFoundError("no shard summary is available for protocol metadata")
    protocol = summaries[0]["protocol"]
    protocol["sharding"] = {
        "num_shards": args.num_shards,
        "merged": True,
        "sample_method_rows": len(rows),
    }
    result = {"protocol": protocol, "metrics": _summarize(args.task, rows)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
