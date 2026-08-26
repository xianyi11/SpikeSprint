#!/usr/bin/env python3
"""Aggregate disjoint eval_snn_timesteps.py shards with exact counts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def load_summaries(paths):
    summaries = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["_source"] = str(path.resolve())
        summaries.append(summary)
    return summaries


def validate_shards(summaries):
    if not summaries:
        raise ValueError("at least one shard summary is required")
    first = summaries[0]["manifest"]
    expected_count = first["dataset"]["num_shards"]
    expected_samples = first["dataset"]["global_samples"]
    conversion = first["conversion"]
    checkpoint = first["checkpoint"]
    dataset_contract = {
        key: first["dataset"].get(key)
        for key in (
            "path",
            "global_samples",
            "selection",
            "seed",
            "transform",
            "num_shards",
            "global_selected_indices_sha256",
        )
    }
    environment = dict(first["environment"])
    environment.pop("device", None)
    indices = set()
    selected_hashes = set()
    sample_total = 0
    for summary in summaries:
        manifest = summary["manifest"]
        dataset = manifest["dataset"]
        if manifest["conversion"] != conversion:
            raise ValueError("conversion settings differ between shards")
        if manifest["checkpoint"] != checkpoint:
            raise ValueError("checkpoint contract differs between shards")
        current_dataset_contract = {
            key: dataset.get(key) for key in dataset_contract
        }
        if current_dataset_contract != dataset_contract:
            raise ValueError("dataset contract differs between shards")
        current_environment = dict(manifest["environment"])
        current_environment.pop("device", None)
        if current_environment != environment:
            raise ValueError("runtime environment differs between shards")
        if summary.get("weight_quantization") != summaries[0].get(
            "weight_quantization"
        ):
            raise ValueError("weight quantization report differs between shards")
        if dataset["num_shards"] != expected_count:
            raise ValueError("num_shards differs between shard manifests")
        if dataset["global_samples"] != expected_samples:
            raise ValueError("global sample count differs between shards")
        index = dataset["shard_index"]
        if index in indices:
            raise ValueError(f"duplicate shard index: {index}")
        indices.add(index)
        selected_hash = dataset["selected_indices_sha256"]
        if selected_hash in selected_hashes:
            raise ValueError("duplicate selected-index hash between shards")
        selected_hashes.add(selected_hash)
        if dataset["selection"] == "full":
            expected_indices = range(index, expected_samples, expected_count)
            expected_hash = hashlib.sha256(
                ",".join(str(value) for value in expected_indices).encode("ascii")
            ).hexdigest()
            if selected_hash != expected_hash:
                raise ValueError(f"selected indices do not match full shard {index}")
        sample_total += dataset["samples"]
    if indices != set(range(expected_count)):
        raise ValueError(
            f"expected shard indices 0..{expected_count - 1}, got {sorted(indices)}"
        )
    if sample_total != expected_samples:
        raise ValueError(
            f"shards contain {sample_total} samples, expected {expected_samples}"
        )
    return first, expected_samples


def require_consistent_result_presence(summaries, key):
    presence = [key in summary["results"] for summary in summaries]
    if any(presence) and not all(presence):
        raise ValueError(f"result {key} is missing from some shards")
    return all(presence)


def aggregate_classifier(summaries, key, expected_samples):
    values = []
    for summary in summaries:
        value = summary["results"][key]
        local_samples = summary["manifest"]["dataset"]["samples"]
        if value["samples"] != local_samples:
            raise ValueError(f"{key} sample count does not match its shard manifest")
        if not 0 <= value["correct1"] <= value["correct5"] <= value["samples"]:
            raise ValueError(f"{key} correct counts are invalid")
        values.append(value)
    samples = sum(value["samples"] for value in values)
    if samples != expected_samples:
        raise ValueError(f"{key} aggregated sample count is incomplete")
    correct1 = sum(value["correct1"] for value in values)
    correct5 = sum(value["correct5"] for value in values)
    return {
        "label": values[0]["label"],
        "samples": samples,
        "correct1": correct1,
        "correct5": correct5,
        "top1": 100.0 * correct1 / samples,
        "top5": 100.0 * correct5 / samples,
        "sum_device_elapsed_s": sum(value["elapsed_s"] for value in values),
        "max_shard_elapsed_s": max(value["elapsed_s"] for value in values),
    }


def aggregate_snn_accuracy(summaries, expected_samples):
    shard_rows = [summary["results"]["snn_accuracy"] for summary in summaries]
    timesteps = len(shard_rows[0])
    if any(len(rows) != timesteps for rows in shard_rows):
        raise ValueError("SNN timestep counts differ between shards")
    combined = []
    for position in range(timesteps):
        rows = [values[position] for values in shard_rows]
        timestep = rows[0]["timestep"]
        if any(row["timestep"] != timestep for row in rows):
            raise ValueError("SNN timestep ordering differs between shards")
        for summary, row in zip(summaries, rows):
            local_samples = summary["manifest"]["dataset"]["samples"]
            if row["samples"] != local_samples:
                raise ValueError("SNN sample count does not match its shard manifest")
            if not 0 <= row["correct1"] <= row["correct5"] <= row["samples"]:
                raise ValueError("SNN correct counts are invalid")
        samples = sum(row["samples"] for row in rows)
        if samples != expected_samples:
            raise ValueError("SNN aggregated sample count is incomplete")
        correct1 = sum(row["correct1"] for row in rows)
        correct5 = sum(row["correct5"] for row in rows)
        combined.append(
            {
                "timestep": timestep,
                "samples": samples,
                "correct1": correct1,
                "correct5": correct5,
                "top1": 100.0 * correct1 / samples,
                "top5": 100.0 * correct5 / samples,
            }
        )
    return combined


def aggregate_equivalence(summaries):
    values = [summary["results"]["equivalence"] for summary in summaries]
    for summary, value in zip(summaries, values):
        local_samples = summary["manifest"]["dataset"]["samples"]
        if not 0 <= value["samples"] <= local_samples:
            raise ValueError("equivalence sample count is invalid")
        if not 0 <= value["top1_agreement_correct"] <= value["samples"]:
            raise ValueError("equivalence agreement count is invalid")
        if value["logit_elements"] != value["samples"] * 1000:
            raise ValueError("equivalence logit element count is invalid")
    samples = sum(value["samples"] for value in values)
    agreement = sum(value["top1_agreement_correct"] for value in values)
    elements = sum(value["logit_elements"] for value in values)
    error_sum = sum(value["absolute_logit_error_sum"] for value in values)
    return {
        "samples": samples,
        "top1_agreement_correct": agreement,
        "top1_agreement": 100.0 * agreement / samples if samples else None,
        "logit_elements": elements,
        "mean_abs_logit_diff": error_sum / elements if elements else None,
        "max_abs_logit_diff": max(value["max_abs_logit_diff"] for value in values),
    }


def main() -> None:
    args = parse_args()
    summaries = load_summaries(args.summaries)
    first, expected_samples = validate_shards(summaries)
    results = {}
    for key in ("qann_fp", "qann_quantized"):
        if require_consistent_result_presence(summaries, key):
            results[key] = aggregate_classifier(summaries, key, expected_samples)
    has_snn = require_consistent_result_presence(summaries, "snn_accuracy")
    has_equivalence = require_consistent_result_presence(summaries, "equivalence")
    if has_snn != has_equivalence:
        raise ValueError("SNN accuracy and equivalence must be present together")
    if has_snn:
        results["snn_accuracy"] = aggregate_snn_accuracy(
            summaries, expected_samples
        )
        results["equivalence"] = aggregate_equivalence(summaries)
    output = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_summaries": [summary["_source"] for summary in summaries],
        "checkpoint": first["checkpoint"],
        "conversion": first["conversion"],
        "environment": {
            key: value
            for key, value in first["environment"].items()
            if key != "device"
        },
        "weight_quantization": summaries[0].get("weight_quantization"),
        "dataset": {
            "path": first["dataset"]["path"],
            "samples": expected_samples,
            "transform": first["dataset"]["transform"],
            "num_shards": first["dataset"]["num_shards"],
        },
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if has_snn:
        with (args.output_dir / "accuracy_per_timestep.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fieldnames = (
                "timestep",
                "samples",
                "correct1",
                "correct5",
                "top1",
                "top5",
            )
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results["snn_accuracy"])
    print(f"AGGREGATED {len(summaries)} shards, {expected_samples} samples")
    print(f"ARTIFACT_DIR {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
