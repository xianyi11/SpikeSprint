#!/usr/bin/env python3
"""Audit W4 ``snn_sparse`` against ``snn_dense`` without hiding divergence.

The deploy frontier intentionally treats prediction or logit disagreement as a
failed semantic check.  This diagnostic explains that failure in four separate
layers:

* every dense activation is converted to CSR and reconstructed bit-for-bit;
* every real sparse Linear is compared with ``F.linear`` on the same input;
* the complete dense and sparse trajectories are compared at Linear, native
  QKV ST-BIF, native IMMA AA, Python ST-BIF, and cumulative-logit boundaries;
* the first strict ST-BIF decision flip is reported with its membrane values.

The frontier configuration is preserved: W4 compact checkpoint, A2 signed
spikes, native QKV ST-BIF, native IMMA AA, TF32 disabled, and exactly one
observable state transition per timestep.  No runtime or kernel is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
for search_path in (SCRIPT_DIR, REPO_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

import eval_snn_timesteps as evaluation  # noqa: E402
from deploy_runtime import DeployRuntime  # noqa: E402


DEFAULT_CHECKPOINT = (
    REPO_DIR
    / "results/snn_eval/w4-block-pc-quantized-checkpoint"
    / "quantized_checkpoint_w4_block_per_channel_fp32_io.pt"
)
DEFAULT_DATA = Path("/data/ImageNet/val")
DEFAULT_OUTPUT_DIR = (
    REPO_DIR / "results/sparse_dense_semantic_audit/w4-a2-imma-qkv-t8"
)
FRONTIER_REFERENCE = (
    REPO_DIR
    / "results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final"
)
IMPLEMENTATION_PATHS = (
    REPO_DIR / "deploy_runtime.py",
    REPO_DIR / "spike_quan_layer.py",
    SCRIPT_DIR / "eval_snn_timesteps.py",
    SCRIPT_DIR / "benchmark_deploy_frontier.py",
    SCRIPT_DIR / "diagnose_sparse_dense_semantics.py",
    REPO_DIR / "torch_extension/imma_aa.py",
    REPO_DIR / "torch_extension/imma_aa.cpp",
    REPO_DIR / "torch_extension/imma_aa_kernel.cu",
    REPO_DIR / "torch_extension/native_qkv_stbif.py",
    REPO_DIR / "torch_extension/native_qkv_stbif.cpp",
    REPO_DIR / "torch_extension/native_qkv_stbif_kernel.cu",
)
EXPECTED_COVERAGE_KEYS = tuple(f"snn_sparse:t{step}" for step in range(1, 9))
BLOCK_PATTERN = re.compile(r"(?:^|\.)blocks\.(\d+)\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantized-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=8)
    parser.add_argument("--realization-steps", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--frontier-reference",
        type=Path,
        default=FRONTIER_REFERENCE,
        help="four-curve artifact whose snn_sparse failure keys are explained",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_indices(indices: Iterable[int]) -> str:
    payload = ",".join(str(index) for index in indices).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def semantic_suffix(name: str) -> str:
    return name.split(".", 1)[1] if "." in name else name


def tensor_diff(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    if actual.shape != expected.shape:
        raise ValueError(
            f"tensor shapes differ: actual={tuple(actual.shape)}, "
            f"expected={tuple(expected.shape)}"
        )
    if actual.is_floating_point() or actual.is_complex():
        difference = actual - expected
    else:
        difference = actual.to(torch.int64) - expected.to(torch.int64)
    absolute = difference.abs()
    return {
        "elements": difference.numel(),
        "bit_exact": bool(torch.equal(actual, expected)),
        "mismatch_elements": int(torch.count_nonzero(difference).item()),
        "max_abs_diff": float(absolute.max().item()) if absolute.numel() else 0.0,
        "mean_abs_diff": (
            float(absolute.to(torch.float64).mean().item())
            if absolute.numel()
            else 0.0
        ),
    }


def fp32_reduction_bound(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    reference: torch.Tensor,
) -> torch.Tensor:
    """Conservative elementwise bound for two FP32 dot-product orders.

    Higham's ``gamma_k`` bounds a sequential length-k FP32 dot product.  The
    factor eight covers two independently ordered reductions plus their
    epilogues.  This is intentionally conservative; it is a diagnosis gate,
    not a claim that cuBLAS or cuSPARSE use sequential accumulation.
    """

    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError("FP32 reduction bound requires float32 operands")
    k = int(x.shape[-1])
    epsilon = torch.finfo(torch.float32).eps
    gamma_k = (k * epsilon) / (1.0 - k * epsilon)
    absolute_sum = F.linear(x.abs(), weight.abs(), None)
    epilogue = reference.abs() + 1.0
    if bias is not None:
        view_shape = (1,) * (reference.ndim - 1) + (bias.numel(),)
        epilogue = epilogue + bias.abs().reshape(view_shape)
    return 8.0 * (gamma_k * absolute_sum + epsilon * epilogue)


@torch.inference_mode()
def audit_csr_linear_same_input(
    x: torch.Tensor,
    linear: nn.Linear,
    bias: Optional[torch.Tensor],
    sparse_output: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict]:
    """Run and audit the exact CSR conversion used by ``DeployRuntime``."""

    flat = x.reshape(-1, x.shape[-1])
    csr = flat.to_sparse_csr()
    reconstructed = csr.to_dense()
    values = csr.values()
    if sparse_output is None:
        flat_output = torch.sparse.mm(csr, linear.weight.transpose(0, 1))
        if bias is not None:
            flat_output = flat_output + bias
        sparse_output = flat_output.reshape(*x.shape[:-1], linear.out_features)

    dense_output = F.linear(x, linear.weight, bias)
    difference = (sparse_output - dense_output).abs()
    bound = fp32_reduction_bound(x, linear.weight, bias, dense_output)
    violations = difference > bound
    dense_nonzeros = int(torch.count_nonzero(flat).item())
    csr_nonzeros = int(values.numel())
    structural_exact = bool(
        torch.equal(reconstructed, flat)
        and dense_nonzeros == csr_nonzeros
        and not bool(torch.count_nonzero(values == 0).item())
    )
    ratio = difference / bound.clamp_min(torch.finfo(torch.float32).tiny)
    row = {
        "input_shape": list(x.shape),
        "output_shape": list(sparse_output.shape),
        "dense_elements": flat.numel(),
        "dense_nonzeros": dense_nonzeros,
        "csr_stored_nonzeros": csr_nonzeros,
        "csr_stored_zero_values": int(torch.count_nonzero(values == 0).item()),
        "csr_reconstruction_bit_exact": bool(torch.equal(reconstructed, flat)),
        "csr_reconstruction_mismatch_elements": int(
            torch.count_nonzero(reconstructed - flat).item()
        ),
        "sparse_structure_lossless": structural_exact,
        "operator_bit_exact": bool(torch.equal(sparse_output, dense_output)),
        "operator_mismatch_elements": int(torch.count_nonzero(difference).item()),
        "operator_max_abs_diff": float(difference.max().item()),
        "operator_mean_abs_diff": float(difference.mean().item()),
        "fp32_bound_formula": (
            "8*(gamma_k*sum(abs(x*w)) + eps*(abs(reference)+abs(bias)+1))"
        ),
        "fp32_bound_max": float(bound.max().item()),
        "fp32_bound_violation_elements": int(torch.count_nonzero(violations).item()),
        "fp32_bound_max_observed_ratio": float(ratio.max().item()),
        "operator_within_fp32_tolerance": not bool(
            torch.count_nonzero(violations).item()
        ),
    }
    return sparse_output, row


def strict_stbif_reference(
    x_delta: torch.Tensor,
    voltage: torch.Tensor,
    tracer: torch.Tensor,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One A2 ST-BIF step with the deploy strict comparison contract."""

    normalized = x_delta.reshape_as(voltage) / float(threshold)
    membrane = voltage + normalized
    positive = (membrane >= 1.0) & (tracer < qmax)
    negative = (membrane < 0.0) & (tracer > qmin)
    codes = torch.where(
        positive,
        torch.ones_like(membrane),
        torch.where(negative, -torch.ones_like(membrane), torch.zeros_like(membrane)),
    )
    return codes, membrane - codes, tracer + codes, membrane


def strict_code_from_scalars(
    membrane: float, tracer: int, qmin: int, qmax: int
) -> int:
    if membrane >= 1.0 and tracer < qmax:
        return 1
    if membrane < 0.0 and tracer > qmin:
        return -1
    return 0


@torch.inference_mode()
def replay_python_stbif_kernel(
    x_delta: torch.Tensor,
    voltage: torch.Tensor,
    tracer: torch.Tensor,
    *,
    threshold: float | torch.Tensor,
    qmin: int,
    qmax: int,
    prefire: float,
    current_step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replay the exact single-step backend used by ``ST_BIFNeuron_SS``."""

    device = x_delta.device
    threshold_tensor = torch.as_tensor(
        threshold, device=device, dtype=x_delta.dtype
    )
    normalized = (x_delta / threshold_tensor).flatten(start_dim=1)
    spike, next_voltage, next_tracer = (
        evaluation.spike_quan_ops.ST_BIFNodeATGF_SS_CUDA.apply(
            normalized,
            voltage.clone(),
            tracer.clone(),
            torch.tensor(1.0, device=device, dtype=x_delta.dtype),
            torch.tensor(float(qmax), device=device, dtype=x_delta.dtype),
            torch.tensor(float(qmin), device=device, dtype=x_delta.dtype),
            torch.tensor(float(prefire), device=device, dtype=x_delta.dtype),
            int(current_step),
        )
    )
    return spike, next_voltage, next_tracer


def _initial_python_state(
    module: evaluation.SpikeQuantizer, x_delta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (x_delta.shape[0], x_delta[0].numel())
    voltage = module.neuron.v_state
    tracer = module.neuron.t_state
    if voltage is None or module.neuron.current_step == 0:
        initial = 0.5 + float(module.neuron.prefire.detach().item())
        return (
            torch.full(shape, initial, device=x_delta.device, dtype=x_delta.dtype),
            torch.zeros(shape, device=x_delta.device, dtype=x_delta.dtype),
        )
    assert tracer is not None
    return voltage.detach().clone(), tracer.detach().clone()


class QuantizerCapture:
    """Capture Python ST-BIF inputs and pre/post state in execution order."""

    def __init__(self, model: nn.Module):
        self.rows: list[dict] = []
        self._pending: Dict[int, dict] = {}
        self.handles = []
        for module in model.modules():
            if not isinstance(module, evaluation.SpikeQuantizer):
                continue
            self.handles.append(module.register_forward_pre_hook(self._pre_hook))
            self.handles.append(module.register_forward_hook(self._post_hook))

    def _pre_hook(self, module: evaluation.SpikeQuantizer, inputs) -> None:
        x_delta = inputs[0].detach().clone()
        voltage, tracer = _initial_python_state(module, x_delta)
        row = {
            "name": semantic_suffix(module.name),
            "threshold": module.threshold_value,
            "threshold_tensor": module.neuron.q_threshold.detach().clone(),
            "qmin": module.qmin,
            "qmax": module.qmax,
            "prefire": float(module.neuron.prefire.detach().item()),
            "current_step": int(module.neuron.current_step),
            "input": x_delta,
            "pre_voltage": voltage,
            "pre_tracer": tracer,
        }
        self.rows.append(row)
        self._pending[id(module)] = row

    def _post_hook(self, module: evaluation.SpikeQuantizer, _inputs, output) -> None:
        row = self._pending.pop(id(module))
        row["output"] = output.detach().clone()
        row["post_voltage"] = module.neuron.v_state.detach().clone()
        row["post_tracer"] = module.neuron.t_state.detach().clone()

    def take(self) -> list[dict]:
        if self._pending:
            raise RuntimeError("an ST-BIF pre-hook did not receive a post-hook")
        rows, self.rows = self.rows, []
        return rows

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def block_and_stage(name: str, kind: str) -> tuple[int, int]:
    match = BLOCK_PATTERN.search(name)
    block = int(match.group(1)) if match is not None else 10_000
    if kind == "python_stbif":
        suffixes = (
            (".norm1.1", 0),
            (".attn.after_attn_quan", 3),
            (".norm2.1", 5),
            (".mlp.act.1", 7),
        )
        for suffix, stage in suffixes:
            if name.endswith(suffix):
                return block, stage
    if kind == "native_qkv_stbif":
        return block, 2
    if kind == "native_aa_attention_stbif":
        return block, 3
    return block, 99


class PairCoordinator:
    """Hold one dense step long enough to compare the sparse trajectory."""

    def __init__(self) -> None:
        self.batch_index = 0
        self.source_indices: list[int] = []
        self._dense: Dict[tuple, dict] = {}
        self.linear_trajectory_rows: list[dict] = []
        self.attention_trajectory_rows: list[dict] = []
        self.boundary_candidates: list[dict] = []

    def begin_batch(self, batch_index: int, source_indices: Sequence[int]) -> None:
        if self._dense:
            raise RuntimeError("dense references leaked across batches")
        self.batch_index = batch_index
        self.source_indices = list(source_indices)

    def store(self, kind: str, name: str, timestep: int, payload: dict) -> None:
        key = (kind, semantic_suffix(name), int(timestep))
        if key in self._dense:
            raise RuntimeError(f"duplicate dense reference {key}")
        self._dense[key] = payload

    def pop(self, kind: str, name: str, timestep: int) -> dict:
        key = (kind, semantic_suffix(name), int(timestep))
        try:
            return self._dense.pop(key)
        except KeyError as error:
            raise RuntimeError(f"missing dense reference {key}") from error

    def finish_step(self) -> None:
        if self._dense:
            raise RuntimeError(
                f"unconsumed dense trajectory references: {sorted(self._dense)[:4]}"
            )

    def compare_linear(
        self,
        name: str,
        timestep: int,
        sparse_input: torch.Tensor,
        sparse_output: torch.Tensor,
    ) -> None:
        reference = self.pop("linear", name, timestep)
        row = {
            "batch_index": self.batch_index,
            "source_indices": self.source_indices,
            "timestep": timestep + 1,
            "operator": semantic_suffix(name),
            "input_trajectory_diff": tensor_diff(sparse_input, reference["input"]),
            "output_trajectory_diff": tensor_diff(sparse_output, reference["output"]),
        }
        self.linear_trajectory_rows.append(row)

    def compare_qkv(
        self,
        name: str,
        timestep: int,
        sparse_payload: dict,
        same_input_shadow: dict,
    ) -> None:
        reference = self.pop("native_qkv", name, timestep)
        qkv_diff = tensor_diff(sparse_payload["input"], reference["input"])
        code_diff = tensor_diff(sparse_payload["codes"], reference["codes"])
        row = {
            "batch_index": self.batch_index,
            "source_indices": self.source_indices,
            "timestep": timestep + 1,
            "operator": semantic_suffix(name),
            "kind": "native_qkv_stbif",
            "input_trajectory_diff": qkv_diff,
            "code_trajectory_diff": code_diff,
            "same_input_shadow_code_diff": same_input_shadow,
        }
        self.attention_trajectory_rows.append(row)
        if code_diff["mismatch_elements"]:
            mismatch = (sparse_payload["codes"] != reference["codes"]).nonzero()[0]
            index = tuple(int(item) for item in mismatch.tolist())
            route, batch_head, token, channel = index
            heads = int(sparse_payload["heads"])
            head_dim = int(sparse_payload["head_dim"])
            batch = batch_head // heads
            head = batch_head % heads
            source_channel = (route * heads + head) * head_dim + channel
            source_index = (batch, token, source_channel)
            threshold = float(reference["thresholds"][route])
            dense_host_membrane = (
                reference["pre_voltage"][index]
                + reference["input"][source_index] / threshold
            )
            sparse_host_membrane = (
                sparse_payload["pre_voltage"][index]
                + sparse_payload["input"][source_index] / threshold
            )
            # The CUDA kernel stores V_next = H - spike.  Reconstructing H as
            # V_next + spike uses the kernel's actual FP32 arithmetic, avoiding
            # a potentially different host-side division lowering at a ULP
            # sensitive threshold.
            dense_membrane = reference["post_voltage"][index] + reference["codes"][
                index
            ].to(reference["post_voltage"].dtype)
            sparse_membrane = sparse_payload["post_voltage"][index] + sparse_payload[
                "codes"
            ][index].to(sparse_payload["post_voltage"].dtype)
            self.boundary_candidates.append(
                {
                    "kind": "native_qkv_stbif",
                    "layer": semantic_suffix(name),
                    "route": ("q", "k", "v")[route],
                    "state_index": list(index),
                    "input_index": list(source_index),
                    "batch_index": self.batch_index,
                    "source_index": self.source_indices[batch],
                    "timestep": timestep + 1,
                    "execution_order": list(
                        block_and_stage(semantic_suffix(name), "native_qkv_stbif")
                    ),
                    "threshold": threshold,
                    "qmin": int(reference["minima"][route]),
                    "qmax": int(reference["maxima"][route]),
                    "dense_input": float(reference["input"][source_index].item()),
                    "sparse_input": float(sparse_payload["input"][source_index].item()),
                    "sparse_minus_dense_input": float(
                        (
                            sparse_payload["input"][source_index]
                            - reference["input"][source_index]
                        ).item()
                    ),
                    "dense_pre_voltage": float(reference["pre_voltage"][index].item()),
                    "sparse_pre_voltage": float(
                        sparse_payload["pre_voltage"][index].item()
                    ),
                    "dense_pre_tracer": int(reference["pre_tracer"][index].item()),
                    "sparse_pre_tracer": int(
                        sparse_payload["pre_tracer"][index].item()
                    ),
                    "dense_normalized_membrane": float(dense_membrane.item()),
                    "sparse_normalized_membrane": float(sparse_membrane.item()),
                    "dense_host_recomputed_membrane": float(
                        dense_host_membrane.item()
                    ),
                    "sparse_host_recomputed_membrane": float(
                        sparse_host_membrane.item()
                    ),
                    "dense_kernel_vs_host_membrane_abs_diff": float(
                        (dense_membrane - dense_host_membrane).abs().item()
                    ),
                    "sparse_kernel_vs_host_membrane_abs_diff": float(
                        (sparse_membrane - sparse_host_membrane).abs().item()
                    ),
                    "membrane_source": "post_voltage_plus_emitted_code",
                    "dense_code": int(reference["codes"][index].item()),
                    "sparse_code": int(sparse_payload["codes"][index].item()),
                    "decision_contract": {
                        "positive": "h >= 1 and tracer < qmax",
                        "negative": "h < 0 and tracer > qmin",
                        "epsilon": None,
                    },
                    "same_input_shadow_code_mismatch_elements": same_input_shadow[
                        "mismatch_elements"
                    ],
                }
            )

    def compare_aa(
        self,
        name: str,
        timestep: int,
        sparse_payload: dict,
        same_input_shadow: dict,
    ) -> None:
        reference = self.pop("native_aa", name, timestep)
        input_diffs = {
            route: tensor_diff(sparse_payload[route], reference[route])
            for route in ("q_codes", "k_codes", "v_codes")
        }
        frame_diff = tensor_diff(
            sparse_payload["attention_frame"], reference["attention_frame"]
        )
        output_diff = tensor_diff(sparse_payload["output"], reference["output"])
        row = {
            "batch_index": self.batch_index,
            "source_indices": self.source_indices,
            "timestep": timestep + 1,
            "operator": semantic_suffix(name),
            "kind": "native_aa_imma",
            "input_code_trajectory_diffs": input_diffs,
            "attention_frame_trajectory_diff": frame_diff,
            "output_trajectory_diff": output_diff,
            "same_input_shadow_attention_frame_diff": same_input_shadow[
                "attention_frame"
            ],
            "same_input_shadow_output_diff": same_input_shadow["output"],
        }
        self.attention_trajectory_rows.append(row)
        if frame_diff["mismatch_elements"]:
            mismatch = (
                sparse_payload["attention_frame"] != reference["attention_frame"]
            ).nonzero()[0]
            index = tuple(int(item) for item in mismatch.tolist())
            self.boundary_candidates.append(
                {
                    "kind": "native_aa_attention_stbif",
                    "layer": semantic_suffix(name),
                    "state_index": list(index),
                    "batch_index": self.batch_index,
                    "source_index": self.source_indices[index[0] // sparse_payload["heads"]],
                    "timestep": timestep + 1,
                    "execution_order": list(
                        block_and_stage(
                            semantic_suffix(name), "native_aa_attention_stbif"
                        )
                    ),
                    "dense_code": int(reference["attention_frame"][index].item()),
                    "sparse_code": int(
                        sparse_payload["attention_frame"][index].item()
                    ),
                    "decision_contract": {
                        "positive": (
                            "2*num*score >= den*(2*attention_tracer+1)"
                        ),
                        "negative": (
                            "2*num*score < den*(2*attention_tracer-1)"
                        ),
                        "epsilon": None,
                    },
                    "same_input_shadow_code_mismatch_elements": same_input_shadow[
                        "attention_frame"
                    ]["mismatch_elements"],
                    "note": (
                        "integer rational comparison; QKV is earlier in execution "
                        "order when both candidates exist"
                    ),
                }
            )


def _qkv_prior(
    runtime: DeployRuntime,
    name: str,
    qkv: torch.Tensor,
    kwargs: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    slot = runtime._native_qkv_stbif_slots.get(name)
    if slot is not None and int(kwargs["timestep"]) > 0:
        return (
            slot["state"].voltage.detach().clone(),
            slot["state"].tracer.detach().clone(),
        )
    batch = int(kwargs["batch"])
    heads = int(kwargs["heads"])
    tokens = int(kwargs["tokens"])
    head_dim = int(kwargs["head_dim"])
    shape = (3, batch * heads, tokens, head_dim)
    voltage = torch.empty(shape, device=qkv.device, dtype=qkv.dtype)
    for route, prefire in enumerate(kwargs["prefire"]):
        voltage[route].fill_(0.5 + float(prefire))
    tracer = torch.zeros(shape, device=qkv.device, dtype=torch.int8)
    return voltage, tracer


class DenseTrajectoryRuntime(DeployRuntime):
    def __init__(self, coordinator: PairCoordinator):
        super().__init__("snn_dense", native_aa_mode="imma", native_qkv_stbif=True)
        self.coordinator = coordinator

    def linear(self, name, linear, x_delta, bias, timestep=None):
        output = super().linear(name, linear, x_delta, bias, timestep=timestep)
        assert timestep is not None
        self.coordinator.store(
            "linear",
            name,
            timestep,
            {"input": x_delta.detach().clone(), "output": output.detach().clone()},
        )
        return output

    def native_qkv_stbif_step(self, name, qkv, **kwargs):
        pre_voltage, pre_tracer = _qkv_prior(self, name, qkv, kwargs)
        result = super().native_qkv_stbif_step(name, qkv, **kwargs)
        state = self._native_qkv_stbif_slots[name]["state"]
        self.coordinator.store(
            "native_qkv",
            name,
            kwargs["timestep"],
            {
                "input": qkv.detach().clone(),
                "codes": result.code_bundle.detach().clone(),
                "pre_voltage": pre_voltage,
                "pre_tracer": pre_tracer,
                "post_voltage": state.voltage.detach().clone(),
                "post_tracer": state.tracer.detach().clone(),
                "thresholds": tuple(kwargs["thresholds"]),
                "minima": tuple(kwargs["minima"]),
                "maxima": tuple(kwargs["maxima"]),
                "heads": kwargs["heads"],
                "head_dim": kwargs["head_dim"],
            },
        )
        return result

    def native_aa_codes_step(self, name, q_codes, k_codes, v_codes, **kwargs):
        output = super().native_aa_codes_step(
            name, q_codes, k_codes, v_codes, **kwargs
        )
        state = self._native_aa_states[name]
        self.coordinator.store(
            "native_aa",
            name,
            kwargs["timestep"],
            {
                "q_codes": q_codes.detach().clone(),
                "k_codes": k_codes.detach().clone(),
                "v_codes": v_codes.detach().clone(),
                "attention_frame": state.attention_frame.detach().clone(),
                "output": output.detach().clone(),
            },
        )
        return output


class AuditedSparseRuntime(DeployRuntime):
    def __init__(self, coordinator: PairCoordinator):
        super().__init__("snn_sparse", native_aa_mode="imma", native_qkv_stbif=True)
        self.coordinator = coordinator
        self.shadow = DeployRuntime(
            "snn_dense", native_aa_mode="imma", native_qkv_stbif=True
        )
        self.linear_local_rows: list[dict] = []
        self.attention_same_input_rows: list[dict] = []
        self._shadow_qkv: Dict[tuple[str, int], Any] = {}

    def reset_native_qkv_stbif(self, name: str) -> None:
        super().reset_native_qkv_stbif(name)
        self.shadow.reset_native_qkv_stbif(name)

    def reset_native_aa(self, name: str) -> None:
        super().reset_native_aa(name)
        self.shadow.reset_native_aa(name)

    def linear(self, name, linear, x_delta, bias, timestep=None):
        output = super().linear(name, linear, x_delta, bias, timestep=timestep)
        assert timestep is not None
        _, local = audit_csr_linear_same_input(
            x_delta, linear, bias, sparse_output=output
        )
        local.update(
            {
                "batch_index": self.coordinator.batch_index,
                "source_indices": self.coordinator.source_indices,
                "timestep": timestep + 1,
                "operator": semantic_suffix(name),
            }
        )
        self.linear_local_rows.append(local)
        self.coordinator.compare_linear(name, timestep, x_delta, output)
        return output

    def native_qkv_stbif_step(self, name, qkv, **kwargs):
        pre_voltage, pre_tracer = _qkv_prior(self, name, qkv, kwargs)
        result = super().native_qkv_stbif_step(name, qkv, **kwargs)
        state = self._native_qkv_stbif_slots[name]["state"]
        shadow_result = self.shadow.native_qkv_stbif_step(name, qkv, **kwargs)
        timestep = int(kwargs["timestep"])
        self._shadow_qkv[(name, timestep)] = shadow_result
        same_input = tensor_diff(result.code_bundle, shadow_result.code_bundle)
        self.attention_same_input_rows.append(
            {
                "batch_index": self.coordinator.batch_index,
                "source_indices": self.coordinator.source_indices,
                "timestep": timestep + 1,
                "operator": semantic_suffix(name),
                "kind": "native_qkv_stbif",
                "same_input_code_diff": same_input,
            }
        )
        payload = {
            "input": qkv.detach().clone(),
            "codes": result.code_bundle.detach().clone(),
            "pre_voltage": pre_voltage,
            "pre_tracer": pre_tracer,
            "post_voltage": state.voltage.detach().clone(),
            "post_tracer": state.tracer.detach().clone(),
            "thresholds": tuple(kwargs["thresholds"]),
            "minima": tuple(kwargs["minima"]),
            "maxima": tuple(kwargs["maxima"]),
            "heads": kwargs["heads"],
            "head_dim": kwargs["head_dim"],
        }
        self.coordinator.compare_qkv(
            name, timestep, payload, same_input_shadow=same_input
        )
        return result

    def native_aa_codes_step(self, name, q_codes, k_codes, v_codes, **kwargs):
        output = super().native_aa_codes_step(
            name, q_codes, k_codes, v_codes, **kwargs
        )
        timestep = int(kwargs["timestep"])
        shadow_kwargs = dict(kwargs)
        shadow_qkv = self._shadow_qkv.pop((name, timestep))
        shadow_kwargs["preupdated_qkv"] = shadow_qkv.cumulative_bundle
        shadow_output = self.shadow.native_aa_codes_step(
            name, q_codes, k_codes, v_codes, **shadow_kwargs
        )
        state = self._native_aa_states[name]
        shadow_state = self.shadow._native_aa_states[name]
        same_input = {
            "attention_frame": tensor_diff(
                state.attention_frame, shadow_state.attention_frame
            ),
            "output": tensor_diff(output, shadow_output),
        }
        self.attention_same_input_rows.append(
            {
                "batch_index": self.coordinator.batch_index,
                "source_indices": self.coordinator.source_indices,
                "timestep": timestep + 1,
                "operator": semantic_suffix(name),
                "kind": "native_aa_imma",
                "same_input_attention_frame_diff": same_input["attention_frame"],
                "same_input_output_diff": same_input["output"],
            }
        )
        payload = {
            "q_codes": q_codes.detach().clone(),
            "k_codes": k_codes.detach().clone(),
            "v_codes": v_codes.detach().clone(),
            "attention_frame": state.attention_frame.detach().clone(),
            "output": output.detach().clone(),
            "heads": int(kwargs["heads"]),
        }
        self.coordinator.compare_aa(
            name, timestep, payload, same_input_shadow=same_input
        )
        return output


def compare_python_quantizers(
    dense_rows: Sequence[dict],
    sparse_rows: Sequence[dict],
    *,
    timestep: int,
    batch_index: int,
    source_indices: Sequence[int],
) -> tuple[list[dict], list[dict]]:
    if len(dense_rows) != len(sparse_rows):
        raise RuntimeError(
            f"Python ST-BIF call counts differ: {len(dense_rows)} != "
            f"{len(sparse_rows)}"
        )
    comparisons = []
    candidates = []
    for dense, sparse in zip(dense_rows, sparse_rows):
        if dense["name"] != sparse["name"]:
            raise RuntimeError(
                f"Python ST-BIF order differs: {dense['name']} != {sparse['name']}"
            )
        dense_codes = torch.round(dense["output"] / dense["threshold"])
        sparse_codes = torch.round(sparse["output"] / sparse["threshold"])
        dense_oracle = strict_stbif_reference(
            dense["input"],
            dense["pre_voltage"],
            dense["pre_tracer"],
            threshold=dense["threshold_tensor"],
            qmin=dense["qmin"],
            qmax=dense["qmax"],
        )
        sparse_oracle = strict_stbif_reference(
            sparse["input"],
            sparse["pre_voltage"],
            sparse["pre_tracer"],
            threshold=sparse["threshold_tensor"],
            qmin=sparse["qmin"],
            qmax=sparse["qmax"],
        )
        dense_oracle_diff = tensor_diff(dense_codes.reshape_as(dense_oracle[0]), dense_oracle[0])
        sparse_oracle_diff = tensor_diff(
            sparse_codes.reshape_as(sparse_oracle[0]), sparse_oracle[0]
        )
        dense_kernel = replay_python_stbif_kernel(
            dense["input"],
            dense["pre_voltage"],
            dense["pre_tracer"],
            threshold=dense["threshold_tensor"],
            qmin=dense["qmin"],
            qmax=dense["qmax"],
            prefire=dense["prefire"],
            current_step=dense["current_step"],
        )
        sparse_kernel = replay_python_stbif_kernel(
            sparse["input"],
            sparse["pre_voltage"],
            sparse["pre_tracer"],
            threshold=sparse["threshold_tensor"],
            qmin=sparse["qmin"],
            qmax=sparse["qmax"],
            prefire=sparse["prefire"],
            current_step=sparse["current_step"],
        )
        same_input_a = replay_python_stbif_kernel(
            dense["input"],
            dense["pre_voltage"],
            dense["pre_tracer"],
            threshold=dense["threshold_tensor"],
            qmin=dense["qmin"],
            qmax=dense["qmax"],
            prefire=dense["prefire"],
            current_step=dense["current_step"],
        )
        same_input_b = replay_python_stbif_kernel(
            dense["input"].clone(),
            dense["pre_voltage"].clone(),
            dense["pre_tracer"].clone(),
            threshold=dense["threshold_tensor"],
            qmin=dense["qmin"],
            qmax=dense["qmax"],
            prefire=dense["prefire"],
            current_step=dense["current_step"],
        )
        dense_kernel_diffs = {
            "code": tensor_diff(
                dense_codes.reshape_as(dense_kernel[0]), dense_kernel[0]
            ),
            "voltage": tensor_diff(dense["post_voltage"], dense_kernel[1]),
            "tracer": tensor_diff(dense["post_tracer"], dense_kernel[2]),
        }
        sparse_kernel_diffs = {
            "code": tensor_diff(
                sparse_codes.reshape_as(sparse_kernel[0]), sparse_kernel[0]
            ),
            "voltage": tensor_diff(sparse["post_voltage"], sparse_kernel[1]),
            "tracer": tensor_diff(sparse["post_tracer"], sparse_kernel[2]),
        }
        same_input_diff = {
            "code": tensor_diff(same_input_a[0], same_input_b[0]),
            "voltage": tensor_diff(same_input_a[1], same_input_b[1]),
            "tracer": tensor_diff(same_input_a[2], same_input_b[2]),
        }
        code_diff = tensor_diff(sparse_codes, dense_codes)
        row = {
            "batch_index": batch_index,
            "source_indices": list(source_indices),
            "timestep": timestep + 1,
            "layer": dense["name"],
            "input_trajectory_diff": tensor_diff(sparse["input"], dense["input"]),
            "pre_voltage_trajectory_diff": tensor_diff(
                sparse["pre_voltage"], dense["pre_voltage"]
            ),
            "pre_tracer_trajectory_diff": tensor_diff(
                sparse["pre_tracer"], dense["pre_tracer"]
            ),
            "code_trajectory_diff": code_diff,
            "dense_matches_strict_oracle": dense_oracle_diff,
            "sparse_matches_strict_oracle": sparse_oracle_diff,
            "dense_matches_actual_kernel_replay": dense_kernel_diffs,
            "sparse_matches_actual_kernel_replay": sparse_kernel_diffs,
            "same_input_actual_kernel_replay_diff": same_input_diff,
        }
        comparisons.append(row)
        if code_diff["mismatch_elements"]:
            mismatch = (sparse_codes != dense_codes).nonzero()[0]
            output_index = tuple(int(item) for item in mismatch.tolist())
            flat_offset = 0
            stride = 1
            for dimension, coordinate in zip(
                reversed(dense_codes.shape[1:]), reversed(output_index[1:])
            ):
                flat_offset += coordinate * stride
                stride *= dimension
            state_index = (output_index[0], flat_offset)
            dense_membrane = float(dense_oracle[3][state_index].item())
            sparse_membrane = float(sparse_oracle[3][state_index].item())
            candidates.append(
                {
                    "kind": "python_stbif",
                    "layer": dense["name"],
                    "output_index": list(output_index),
                    "state_index": list(state_index),
                    "batch_index": batch_index,
                    "source_index": source_indices[output_index[0]],
                    "timestep": timestep + 1,
                    "execution_order": list(
                        block_and_stage(dense["name"], "python_stbif")
                    ),
                    "threshold": dense["threshold"],
                    "qmin": dense["qmin"],
                    "qmax": dense["qmax"],
                    "dense_input": float(dense["input"][output_index].item()),
                    "sparse_input": float(sparse["input"][output_index].item()),
                    "sparse_minus_dense_input": float(
                        (sparse["input"][output_index] - dense["input"][output_index]).item()
                    ),
                    "dense_pre_voltage": float(
                        dense["pre_voltage"][state_index].item()
                    ),
                    "sparse_pre_voltage": float(
                        sparse["pre_voltage"][state_index].item()
                    ),
                    "dense_pre_tracer": int(
                        dense["pre_tracer"][state_index].item()
                    ),
                    "sparse_pre_tracer": int(
                        sparse["pre_tracer"][state_index].item()
                    ),
                    "dense_normalized_membrane": dense_membrane,
                    "sparse_normalized_membrane": sparse_membrane,
                    "dense_code": int(dense_codes[output_index].item()),
                    "sparse_code": int(sparse_codes[output_index].item()),
                    "decision_contract": {
                        "positive": "h >= 1 and tracer < qmax",
                        "negative": "h < 0 and tracer > qmin",
                        "epsilon": None,
                    },
                    "dense_matches_strict_oracle": dense_oracle_diff["bit_exact"],
                    "sparse_matches_strict_oracle": sparse_oracle_diff["bit_exact"],
                    "dense_matches_actual_kernel_replay": all(
                        item["mismatch_elements"] == 0
                        for item in dense_kernel_diffs.values()
                    ),
                    "sparse_matches_actual_kernel_replay": all(
                        item["mismatch_elements"] == 0
                        for item in sparse_kernel_diffs.values()
                    ),
                    "same_input_kernel_replay_mismatch_elements": sum(
                        item["mismatch_elements"]
                        for item in same_input_diff.values()
                    ),
                }
            )
    return comparisons, candidates


class CurveAccumulator:
    def __init__(self, timesteps: int):
        self.rows = {
            step: {
                "samples": 0,
                "logit_elements": 0,
                "logit_mismatch_elements": 0,
                "absolute_logit_error_sum": 0.0,
                "max_abs_logit_diff": 0.0,
                "prediction_agreement_correct": 0,
                "dense_predictions": [],
                "sparse_predictions": [],
                "targets": [],
            }
            for step in range(1, timesteps + 1)
        }

    def update(
        self,
        timestep: int,
        sparse: torch.Tensor,
        dense: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        row = self.rows[timestep]
        difference = (sparse - dense).abs()
        dense_predictions = dense.argmax(dim=1)
        sparse_predictions = sparse.argmax(dim=1)
        row["samples"] += dense.shape[0]
        row["logit_elements"] += difference.numel()
        row["logit_mismatch_elements"] += int(torch.count_nonzero(difference).item())
        row["absolute_logit_error_sum"] += float(difference.sum().item())
        row["max_abs_logit_diff"] = max(
            row["max_abs_logit_diff"], float(difference.max().item())
        )
        row["prediction_agreement_correct"] += int(
            sparse_predictions.eq(dense_predictions).sum().item()
        )
        row["dense_predictions"].extend(dense_predictions.cpu().tolist())
        row["sparse_predictions"].extend(sparse_predictions.cpu().tolist())
        row["targets"].extend(targets.cpu().tolist())

    def finalize(self) -> dict:
        result = {}
        for timestep, row in self.rows.items():
            finalized = dict(row)
            finalized["bit_exact"] = bool(
                finalized["logit_elements"]
                and finalized["logit_mismatch_elements"] == 0
            )
            finalized["mean_abs_logit_diff"] = (
                finalized["absolute_logit_error_sum"]
                / finalized["logit_elements"]
            )
            finalized["prediction_agreement"] = (
                100.0
                * finalized["prediction_agreement_correct"]
                / finalized["samples"]
            )
            result[f"snn_sparse:t{timestep}"] = finalized
        return result


def summarize_linear_rows(rows: Sequence[Mapping[str, Any]]) -> dict:
    if not rows:
        return {
            "calls": 0,
            "sparse_structure_lossless": False,
            "operator_matches_dense_within_fp32_tolerance": False,
        }
    return {
        "calls": len(rows),
        "operators": len({str(row["operator"]) for row in rows}),
        "dense_elements": sum(int(row["dense_elements"]) for row in rows),
        "dense_nonzeros": sum(int(row["dense_nonzeros"]) for row in rows),
        "csr_stored_nonzeros": sum(
            int(row["csr_stored_nonzeros"]) for row in rows
        ),
        "csr_reconstruction_mismatch_elements": sum(
            int(row["csr_reconstruction_mismatch_elements"]) for row in rows
        ),
        "fp32_bound_violation_elements": sum(
            int(row["fp32_bound_violation_elements"]) for row in rows
        ),
        "non_bit_exact_calls": sum(not bool(row["operator_bit_exact"]) for row in rows),
        "operator_mismatch_elements": sum(
            int(row["operator_mismatch_elements"]) for row in rows
        ),
        "max_abs_operator_diff": max(
            float(row["operator_max_abs_diff"]) for row in rows
        ),
        "max_fp32_bound": max(float(row["fp32_bound_max"]) for row in rows),
        "max_observed_to_bound_ratio": max(
            float(row["fp32_bound_max_observed_ratio"]) for row in rows
        ),
        "sparse_structure_lossless": all(
            bool(row["sparse_structure_lossless"]) for row in rows
        ),
        "operator_matches_dense_within_fp32_tolerance": all(
            bool(row["operator_within_fp32_tolerance"]) for row in rows
        ),
    }


def select_first_boundary(candidates: Sequence[Mapping[str, Any]]) -> Optional[dict]:
    if not candidates:
        return None
    return dict(
        min(
            candidates,
            key=lambda row: (
                int(row["timestep"]),
                tuple(int(value) for value in row["execution_order"]),
                int(row["source_index"]),
                tuple(int(value) for value in row["state_index"]),
            ),
        )
    )


def build_conclusion_gates(
    *,
    linear_summary: Mapping[str, Any],
    attention_same_input_rows: Sequence[Mapping[str, Any]],
    python_rows: Sequence[Mapping[str, Any]],
    first_boundary: Optional[Mapping[str, Any]],
    coverage: Mapping[str, Any],
    source_stable: bool,
) -> dict:
    attention_exact = bool(attention_same_input_rows) and all(
        (
            row.get("same_input_code_diff", {}).get("mismatch_elements", 0) == 0
            if row["kind"] == "native_qkv_stbif"
            else row["same_input_attention_frame_diff"]["mismatch_elements"] == 0
            and row["same_input_output_diff"]["mismatch_elements"] == 0
        )
        for row in attention_same_input_rows
    )
    python_host_oracle_exact = bool(python_rows) and all(
        row["dense_matches_strict_oracle"]["mismatch_elements"] == 0
        and row["sparse_matches_strict_oracle"]["mismatch_elements"] == 0
        for row in python_rows
    )
    python_kernel_replay_exact = bool(python_rows) and all(
        all(
            item["mismatch_elements"] == 0
            for item in row["dense_matches_actual_kernel_replay"].values()
        )
        and all(
            item["mismatch_elements"] == 0
            for item in row["sparse_matches_actual_kernel_replay"].values()
        )
        and all(
            item["mismatch_elements"] == 0
            for item in row["same_input_actual_kernel_replay_diff"].values()
        )
        for row in python_rows
    )
    if first_boundary is None:
        first_same_input_exact = False
        first_values_consistent = False
    elif first_boundary["kind"] in (
        "native_qkv_stbif",
        "native_aa_attention_stbif",
    ):
        first_same_input_exact = (
            int(first_boundary["same_input_shadow_code_mismatch_elements"]) == 0
        )
        first_values_consistent = (
            False
            if first_boundary["kind"] == "native_aa_attention_stbif"
            else all(
                strict_code_from_scalars(
                    float(first_boundary[f"{variant}_normalized_membrane"]),
                    int(first_boundary[f"{variant}_pre_tracer"]),
                    int(first_boundary["qmin"]),
                    int(first_boundary["qmax"]),
                )
                == int(first_boundary[f"{variant}_code"])
                for variant in ("dense", "sparse")
            )
        )
    else:
        first_same_input_exact = (
            int(first_boundary["same_input_kernel_replay_mismatch_elements"]) == 0
            and bool(first_boundary["dense_matches_actual_kernel_replay"])
            and bool(first_boundary["sparse_matches_actual_kernel_replay"])
        )
        first_values_consistent = all(
            strict_code_from_scalars(
                float(first_boundary[f"{variant}_normalized_membrane"]),
                int(first_boundary[f"{variant}_pre_tracer"]),
                int(first_boundary["qmin"]),
                int(first_boundary["qmax"]),
            )
            == int(first_boundary[f"{variant}_code"])
            for variant in ("dense", "sparse")
        )
    structure = bool(linear_summary.get("sparse_structure_lossless"))
    bounded = bool(
        linear_summary.get("operator_matches_dense_within_fp32_tolerance")
    )
    observed_order_difference = (
        int(linear_summary.get("non_bit_exact_calls", 0)) > 0
        and int(linear_summary.get("operator_mismatch_elements", 0)) > 0
    )
    coverage_exact = tuple(coverage) == EXPECTED_COVERAGE_KEYS
    return {
        "sparse_structure_lossless": structure,
        "operator_matches_dense_within_fp32_tolerance": bounded,
        "native_attention_same_input_exact": attention_exact,
        "python_stbif_host_formula_exact_all_calls": python_host_oracle_exact,
        "python_stbif_actual_kernel_replay_exact": python_kernel_replay_exact,
        "first_strict_threshold_flip_located": first_boundary is not None,
        "first_strict_threshold_values_consistent": first_values_consistent,
        "same_input_stbif_exact_at_first_boundary": first_same_input_exact,
        "coverage_is_exactly_snn_sparse_t1_through_t8": coverage_exact,
        "implementation_source_stable_during_run": source_stable,
        "divergence_is_fp32_reduction_order_not_dropped_work": bool(
            structure
            and bounded
            and observed_order_difference
            and first_boundary is not None
            and first_values_consistent
            and first_same_input_exact
            and attention_exact
            and python_kernel_replay_exact
            and coverage_exact
            and source_stable
        ),
    }


def plot_diagnostic(
    coverage: Mapping[str, Mapping[str, Any]],
    linear_rows: Sequence[Mapping[str, Any]],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timesteps = list(range(1, len(coverage) + 1))
    logit_error = [
        max(float(coverage[f"snn_sparse:t{step}"]["mean_abs_logit_diff"]), 1e-12)
        for step in timesteps
    ]
    agreement = [
        float(coverage[f"snn_sparse:t{step}"]["prediction_agreement"])
        for step in timesteps
    ]
    max_linear = []
    for step in timesteps:
        selected = [
            float(row["operator_max_abs_diff"])
            for row in linear_rows
            if int(row["timestep"]) == step
        ]
        max_linear.append(max(selected) if selected else 0.0)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].plot(timesteps, logit_error, marker="o", color="#b23a48")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean absolute cumulative-logit difference")
    axes[1].plot(timesteps, agreement, marker="o", color="#28666e")
    axes[1].set_ylabel("Dense/sparse top-1 agreement (%)")
    axes[1].set_ylim(0, 101)
    axes[2].plot(timesteps, max_linear, marker="o", color="#7a6c5d")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Max same-input CSR Linear difference")
    for axis in axes:
        axis.set_xlabel("Timestep")
        axis.set_xticks(timesteps)
        axis.grid(True, alpha=0.25)
    fig.suptitle("W4 A2 sparse-vs-dense semantic audit")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def implementation_hashes() -> dict:
    return {
        str(path.relative_to(REPO_DIR)): sha256_file(path)
        for path in IMPLEMENTATION_PATHS
    }


def load_frontier_failure_keys(path: Path) -> list[str]:
    checks_path = path / "checks.json"
    if not checks_path.is_file():
        return []
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    return [
        key
        for key in checks.get("failed_semantic_checks", [])
        if key.startswith("snn_sparse:")
    ]


def main() -> None:
    args = parse_args()
    checkpoint = args.quantized_checkpoint.expanduser().resolve()
    data_path = args.data.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    frontier_reference = args.frontier_reference.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not data_path.is_dir():
        raise FileNotFoundError(data_path)
    if args.samples <= 0 or args.batch_size <= 0 or args.batch_size > args.samples:
        raise ValueError("require samples >= batch-size > 0")
    if args.workers < 0:
        raise ValueError("workers must be nonnegative")
    if args.timesteps != 8:
        raise ValueError("the four-curve failure audit requires exactly T1-T8")
    if not 0 < args.realization_steps <= args.timesteps:
        raise ValueError("invalid realization step contract")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("native IMMA/QKV semantic audit requires CUDA")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    hashes_before = implementation_hashes()
    qann = evaluation.load_quantized_checkpoint(checkpoint, map_location="cpu")
    observed_bits = sorted(
        {
            int(module._deploy_weight_bits_value)
            for module in qann.modules()
            if hasattr(module, "_deploy_weight_bits_value")
        }
    )
    if observed_bits != [4]:
        raise ValueError(f"W4 audit requires checkpoint weight bits [4], got {observed_bits}")
    qann = qann.to(device).eval()

    dataset, selected_indices = evaluation.build_dataset(
        data_path, args.samples, args.seed
    )
    loader = evaluation.make_loader(dataset, args.batch_size, args.workers, device)
    coordinator = PairCoordinator()
    dense_runtime = DenseTrajectoryRuntime(coordinator)
    sparse_runtime = AuditedSparseRuntime(coordinator)
    dense_model = evaluation.SNNQViT(
        qann,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding="analog",
        runtime=dense_runtime,
        name="snn_dense",
    ).to(device).eval()
    sparse_model = evaluation.SNNQViT(
        qann,
        timesteps=args.timesteps,
        realization_steps=args.realization_steps,
        encoding="analog",
        runtime=sparse_runtime,
        name="snn_sparse",
    ).to(device).eval()
    dense_capture = QuantizerCapture(dense_model)
    sparse_capture = QuantizerCapture(sparse_model)
    curve = CurveAccumulator(args.timesteps)
    python_rows: list[dict] = []
    python_candidates: list[dict] = []

    consumed = 0
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            zeros = torch.zeros_like(images)
            batch_sources = selected_indices[consumed : consumed + images.shape[0]]
            consumed += images.shape[0]
            coordinator.begin_batch(batch_index, batch_sources)
            dense_model.reset()
            sparse_model.reset()
            dense_cumulative = torch.zeros(
                (images.shape[0], 1000), device=device, dtype=images.dtype
            )
            sparse_cumulative = torch.zeros_like(dense_cumulative)
            for timestep in range(args.timesteps):
                dense_delta = dense_model.forward_step(images, zeros, timestep)
                dense_quantizers = dense_capture.take()
                sparse_delta = sparse_model.forward_step(images, zeros, timestep)
                sparse_quantizers = sparse_capture.take()
                coordinator.finish_step()
                dense_cumulative = dense_cumulative + dense_delta
                sparse_cumulative = sparse_cumulative + sparse_delta
                curve.update(
                    timestep + 1, sparse_cumulative, dense_cumulative, targets
                )
                compared, candidates = compare_python_quantizers(
                    dense_quantizers,
                    sparse_quantizers,
                    timestep=timestep,
                    batch_index=batch_index,
                    source_indices=batch_sources,
                )
                python_rows.extend(compared)
                python_candidates.extend(candidates)
            dense_model.reset()
            sparse_model.reset()
            print(
                f"AUDIT samples={consumed}/{len(dataset)} "
                f"linear_calls={len(sparse_runtime.linear_local_rows)}",
                flush=True,
            )

    dense_capture.close()
    sparse_capture.close()
    torch.cuda.synchronize(device)
    coverage = curve.finalize()
    linear_summary = summarize_linear_rows(sparse_runtime.linear_local_rows)
    candidates = coordinator.boundary_candidates + python_candidates
    first_boundary = select_first_boundary(candidates)
    hashes_after = implementation_hashes()
    source_stable = hashes_before == hashes_after
    gates = build_conclusion_gates(
        linear_summary=linear_summary,
        attention_same_input_rows=sparse_runtime.attention_same_input_rows,
        python_rows=python_rows,
        first_boundary=first_boundary,
        coverage=coverage,
        source_stable=source_stable,
    )
    plot_path = output_dir / "sparse_dense_semantics.png"
    plot_diagnostic(coverage, sparse_runtime.linear_local_rows, plot_path)
    artifact = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
            "weight_bits": 4,
            "quantization": "block_per_channel_fp32_io",
        },
        "configuration": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "timesteps": args.timesteps,
            "realization_steps": args.realization_steps,
            "encoding": "analog",
            "activation_contract": "A2_ternary_signed_{-1,0,+1}",
            "dense_variant": "snn_dense",
            "sparse_variant": "snn_sparse",
            "native_aa_mode": "imma",
            "native_qkv_stbif": True,
            "native_stbif_pack": False,
            "bitpack": False,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "timestep_execution": "strict_sequential",
            "observable_state_transitions_per_step": 1,
            "temporal_merge": False,
            "future_input": False,
        },
        "cohort": {
            "data": str(data_path),
            "selection": "stratified",
            "samples": len(dataset),
            "batch_size": args.batch_size,
            "seed": args.seed,
            "source_indices": selected_indices,
            "source_indices_sha256": hash_indices(selected_indices),
        },
        "frontier_reference": {
            "path": str(frontier_reference),
            "failed_sparse_keys": load_frontier_failure_keys(frontier_reference),
            "covered_keys": list(coverage),
            "coverage_matches_reference": (
                load_frontier_failure_keys(frontier_reference) == list(coverage)
            ),
        },
        "implementation_hashes": {
            "before": hashes_before,
            "after": hashes_after,
            "source_stable": source_stable,
        },
        "csr_linear_same_input_audit": {
            "summary": linear_summary,
            "calls": sparse_runtime.linear_local_rows,
        },
        "dense_sparse_linear_trajectory": coordinator.linear_trajectory_rows,
        "native_attention_same_input_audit": {
            "scope": (
                "snn_sparse and snn_dense both use native QKV ST-BIF plus "
                "native IMMA AA; the sparse runtime is replayed by an independent "
                "dense-variant shadow runtime with identical current-step inputs"
            ),
            "calls": sparse_runtime.attention_same_input_rows,
        },
        "dense_sparse_native_attention_trajectory": (
            coordinator.attention_trajectory_rows
        ),
        "python_stbif_trajectory": python_rows,
        "first_strict_threshold_trajectory_flip": first_boundary,
        "all_boundary_candidates": candidates,
        "logits_and_predictions_by_timestep": coverage,
        "coverage_keys": list(coverage),
        "conclusion_gates": gates,
        "conclusion": (
            "CSR conversion is lossless and same-input sparse Linear differences "
            "are bounded FP32 reduction-order effects; strict ST-BIF thresholds "
            "can amplify those differences into a distinct trajectory."
            if gates["divergence_is_fp32_reduction_order_not_dropped_work"]
            else (
                "The available evidence does not prove that all divergence is "
                "FP32 reduction order; inspect false conclusion_gates."
            )
        ),
        "plot": plot_path.name,
    }
    write_json(output_dir / "diagnostic.json", artifact)
    print(json.dumps(gates, indent=2, sort_keys=True))
    print(f"wrote {output_dir / 'diagnostic.json'}")


if __name__ == "__main__":
    main()
