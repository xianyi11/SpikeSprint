#!/usr/bin/env python3
"""Build and benchmark the fixed-batch FP16 TensorRT P4 baseline."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
ASYNCT_ROOT = PROJECT_ROOT.parent / "AsyncT"
for path in (ROOT, PROJECT_ROOT, ASYNCT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.benchmark_qann_p1 import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    load_model,
)
from scripts import eval_snn_timesteps as evaluation  # noqa: E402


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, object]:
    return {
        "rounds": len(values),
        "median_ms": statistics.median(values),
        "p10_ms": percentile(values, 0.10),
        "p90_ms": percentile(values, 0.90),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "mean_ms": statistics.fmean(values),
        "stdev_ms": statistics.pstdev(values),
        "samples_ms": values,
    }


def timed_calls(
    function: Callable[[], object], rounds: int, warmup: int, stabilize_ms: int
) -> dict[str, object]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    started = time.perf_counter()
    while (time.perf_counter() - started) * 1000 < stabilize_ms:
        for _ in range(100):
            function()
        torch.cuda.synchronize()
    values = []
    for _ in range(rounds):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        function()
        end.record()
        end.synchronize()
        values.append(float(begin.elapsed_time(end)))
    return summarize(values)


def export_onnx(checkpoint: Path, output: Path, device: torch.device) -> None:
    model = load_model(checkpoint, device)
    image = torch.randn((1, 3, 224, 224), device=device, dtype=torch.float16)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            image,
            output,
            input_names=["images"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
        )


def build_engine(onnx_path: Path, engine_path: Path) -> dict[str, object]:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    ) | (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    started = time.perf_counter()
    blob = builder.build_serialized_network(network, config)
    build_seconds = time.perf_counter() - started
    if blob is None:
        raise RuntimeError("TensorRT failed to build the strongly typed FP16 engine")
    data = bytes(blob)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(data)
    return {
        "onnx_layers": network.num_layers,
        "engine_bytes": len(data),
        "build_seconds": build_seconds,
    }


class TensorRTRunner:
    def __init__(self, engine_path: Path, device: torch.device):
        import tensorrt as trt

        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(
            engine_path.read_bytes()
        )
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize {engine_path}")
        self.context = self.engine.create_execution_context()
        self.input_name = "images"
        self.output_name = "logits"
        self.input = torch.empty(
            (1, 3, 224, 224), device=device, dtype=torch.float16
        )
        self.output = torch.empty((1, 1000), device=device, dtype=torch.float16)
        if not self.context.set_tensor_address(
            self.input_name, self.input.data_ptr()
        ):
            raise RuntimeError("failed to bind TensorRT input")
        if not self.context.set_tensor_address(
            self.output_name, self.output.data_ptr()
        ):
            raise RuntimeError("failed to bind TensorRT output")

    def run(self) -> torch.Tensor:
        stream = torch.cuda.current_stream().cuda_stream
        if not self.context.execute_async_v3(stream):
            raise RuntimeError("TensorRT enqueueV3 failed")
        return self.output


@torch.inference_mode()
def evaluate_accuracy(
    runner: TensorRTRunner,
    reference_model: torch.nn.Module,
    data: Path,
    limit: int,
    workers: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    dataset, indices = evaluation.build_dataset(data, limit, seed)
    loader = evaluation.make_loader(dataset, 1, workers, device)
    trt_top1 = 0
    trt_top5 = 0
    reference_top1 = 0
    reference_top5 = 0
    top1_agreement = 0
    max_abs_difference = 0.0
    absolute_difference_sum = 0.0
    compared_logits = 0
    samples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True).half()
        targets = targets.to(device, non_blocking=True)
        runner.input.copy_(images)
        trt_logits = runner.run().float()
        reference_logits = reference_model(images).float()
        one, five = evaluation.correct_counts(trt_logits, targets)
        trt_top1 += one
        trt_top5 += five
        one, five = evaluation.correct_counts(reference_logits, targets)
        reference_top1 += one
        reference_top5 += five
        top1_agreement += int(
            (trt_logits.argmax(1) == reference_logits.argmax(1)).sum().item()
        )
        difference = (trt_logits - reference_logits).abs()
        max_abs_difference = max(
            max_abs_difference, float(difference.max().item())
        )
        absolute_difference_sum += float(difference.sum().item())
        compared_logits += difference.numel()
        samples += targets.numel()
        if samples % 1000 == 0:
            print(f"accuracy {samples}/{len(dataset)}", flush=True)
    torch.cuda.synchronize(device)
    return {
        "samples": samples,
        "selected_indices": indices,
        "tensorrt_top1_percent": 100.0 * trt_top1 / samples,
        "tensorrt_top5_percent": 100.0 * trt_top5 / samples,
        "pytorch_fp16_top1_percent": 100.0 * reference_top1 / samples,
        "pytorch_fp16_top5_percent": 100.0 * reference_top5 / samples,
        "top1_prediction_agreement_percent": 100.0 * top1_agreement / samples,
        "max_abs_logit_difference": max_abs_difference,
        "mean_abs_logit_difference": (
            absolute_difference_sum / compared_logits
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/qann_p4/p4_tensorrt_fp16.onnx")
    )
    parser.add_argument(
        "--engine", type=Path, default=Path("results/qann_p4/p4_tensorrt_fp16.engine")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/qann_p4/p4_tensorrt_fp16.json")
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--stabilize-ms", type=int, default=1000)
    parser.add_argument(
        "--data", type=Path,
        default=Path("/data/ImageNet/val"),
    )
    parser.add_argument("--accuracy-limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    build = None
    if args.rebuild or not args.onnx.is_file():
        export_onnx(args.checkpoint.resolve(), args.onnx.resolve(), device)
    if args.rebuild or not args.engine.is_file():
        build = build_engine(args.onnx.resolve(), args.engine.resolve())

    runner = TensorRTRunner(args.engine.resolve(), device)
    image = torch.randn((1, 3, 224, 224), device=device, dtype=torch.float16)
    runner.input.copy_(image)
    validation_stream = torch.cuda.Stream(device=device)
    validation_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.inference_mode(), torch.cuda.stream(validation_stream):
        runner.run()
        validation_stream.synchronize()
        trt_output = runner.output.clone()
        reference_model = load_model(args.checkpoint.resolve(), device)
        reference = reference_model(image).clone()
    difference = (trt_output.float() - reference.float()).abs()
    correctness = {
        "finite": bool(torch.isfinite(trt_output).all().item()),
        "bit_exact_to_pytorch_fp16": bool(torch.equal(trt_output, reference)),
        "max_abs_logit_difference": float(difference.max().item()),
        "mean_abs_logit_difference": float(difference.mean().item()),
        "top1_equal": bool(
            torch.equal(trt_output.argmax(1), reference.argmax(1))
        ),
    }
    del reference_model
    torch.cuda.empty_cache()

    benchmark_stream = torch.cuda.Stream(device=device)
    benchmark_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(benchmark_stream):
        timing = timed_calls(
            runner.run, args.rounds, args.warmup, args.stabilize_ms
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(benchmark_stream):
        for _ in range(args.warmup):
            runner.run()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=benchmark_stream):
        runner.run()
    with torch.cuda.stream(benchmark_stream):
        graph.replay()
    torch.cuda.synchronize()
    with torch.cuda.stream(benchmark_stream):
        graph_timing = timed_calls(
            graph.replay, args.rounds, args.warmup, args.stabilize_ms
        )

    inspector = runner.engine.create_engine_inspector()
    layer_json = inspector.get_engine_information(
        runner._trt.LayerInformationFormat.JSON
    )
    try:
        layers = json.loads(layer_json)
    except json.JSONDecodeError:
        layers = []
    accuracy = None
    if args.accuracy_limit:
        reference_model = load_model(args.checkpoint.resolve(), device)
        accuracy = evaluate_accuracy(
            runner,
            reference_model,
            args.data,
            args.accuracy_limit,
            args.workers,
            device,
            args.seed,
        )
        del reference_model
    payload = {
        "schema_version": 1,
        "experiment": "P4-TensorRT-FP16",
        "precision": "FP16 weights and activations",
        "scope": "complete fixed-batch QANN graph, including attention",
        "timing_boundary": "resident GPU input to logits; no H2D or argmax",
        "timing": timing,
        "cuda_graph_timing": graph_timing,
        "correctness": correctness,
        "accuracy": accuracy,
        "build": build,
        "engine": {
            "path": str(args.engine.resolve()),
            "bytes": args.engine.stat().st_size,
            "inspector_layers": len(layers) if isinstance(layers, list) else None,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "tensorrt": runner._trt.__version__,
            "gpu": torch.cuda.get_device_name(device),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"P4-TensorRT-FP16: direct={timing['median_ms']:.6f} ms "
        f"graph={graph_timing['median_ms']:.6f} ms -> {args.output}"
    )


if __name__ == "__main__":
    main()
