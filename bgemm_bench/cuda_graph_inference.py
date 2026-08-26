"""Matched CUDA Graph inference for dense QANN and recurrent SNN runtimes.

Both runners own fixed-address ingress, execution, logits, and prediction
buffers. Each replay contains one device-to-device input copy, model execution,
and argmax. The SNN runner additionally captures every recurrent reset, a
statically unrolled timestep horizon, and cumulative-logit readout.

Python runtime counters execute while the graph is captured, not while it is
replayed.  The runner records that one-request capture delta and verifies that
the counters and native tensor identities remain frozen across replay.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
import types
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

import torch


_FORBIDDEN_CAPTURE_COUNTER_SUFFIXES = (
    "_allocations",
    "_allocated_bytes",
    "_cache_misses",
)
_FORBIDDEN_CAPTURE_COUNTERS = (
    "native_weight_pack_calls",
    "native_weight_cache_misses",
)


@dataclass(frozen=True)
class STBIFGraphAdapterContract:
    neurons: int
    inactive_uninitialized_neurons: int
    voltage_fill_ops_per_request: int
    tracer_zero_ops_per_request: int
    prefire_min: float
    prefire_max: float
    state_elements: int
    state_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphStateInventoryContract:
    tensor_paths: int
    unique_storages: int
    logical_elements: int
    logical_bytes: int
    groups: dict[str, int]
    identity_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CUDAGraphCaptureContract:
    horizon: int
    input_shape: tuple[int, ...]
    input_stride: tuple[int, ...]
    input_dtype: str
    device: str
    output_shape: tuple[int, ...]
    output_dtype: str
    warmup_requests: int
    capture_wall_ms: float
    graph_pool_allocated_bytes: int
    graph_pool_reserved_bytes: int
    setup_replay_allocated_bytes_delta: int
    captured_d2d_copies_per_request: int
    cumulative_logits_zero_ops_per_request: int
    device_argmax_ops_per_request: int
    native_aa_state_tensors_reset_per_request: int
    native_qkv_state_tensors_reset_per_request: int
    native_aa_state_tensors_initialized_at_t0: int
    native_qkv_state_tensors_initialized_at_t0: int
    native_stbif_state_tensors_initialized_at_t0: int
    native_caches_sealed: bool
    runtime_counter_semantics: str
    capture_counter_delta: dict[str, int]
    capture_forbidden_counter_delta: dict[str, int]
    state_inventory: GraphStateInventoryContract
    stbif: STBIFGraphAdapterContract

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state_inventory"] = self.state_inventory.to_dict()
        result["stbif"] = self.stbif.to_dict()
        return result


@dataclass(frozen=True)
class StepwiseEarlyExitCaptureContract:
    horizon: int
    graph_count: int
    input_shape: tuple[int, ...]
    input_stride: tuple[int, ...]
    input_dtype: str
    device: str
    output_shape: tuple[int, ...]
    output_dtype: str
    warmup_requests: int
    confidence_metric: str
    exit_policy: str
    capture_wall_ms: float
    graph_pool_allocated_bytes: int
    graph_pool_reserved_bytes: int
    setup_replay_allocated_bytes_delta: int
    captured_d2d_copies_per_request: int
    confidence_reductions_per_request: int
    host_decision_syncs_per_request: int
    native_caches_sealed: bool
    runtime_counter_semantics: str
    capture_counter_delta: dict[str, int]
    capture_forbidden_counter_delta: dict[str, int]
    state_inventory: GraphStateInventoryContract
    stbif: STBIFGraphAdapterContract

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state_inventory"] = self.state_inventory.to_dict()
        result["stbif"] = self.stbif.to_dict()
        return result


@dataclass(frozen=True)
class DeviceTailEarlyExitCaptureContract:
    horizon: int
    graph_count: int
    input_shape: tuple[int, ...]
    input_stride: tuple[int, ...]
    input_dtype: str
    device: str
    output_shape: tuple[int, ...]
    output_dtype: str
    warmup_requests: int
    confidence_metric: str
    exit_policy: str
    capture_wall_ms: float
    graph_pool_allocated_bytes: int
    graph_pool_reserved_bytes: int
    setup_replay_allocated_bytes_delta: int
    captured_d2d_copies_per_request: int
    maximum_confidence_reductions_per_request: int
    maximum_device_tail_launches_per_request: int
    host_decision_syncs_per_request: int
    final_d2h_copies_per_request: int
    graph_node_type_counts: tuple[dict[str, int], ...]
    native_caches_sealed: bool
    runtime_counter_semantics: str
    capture_counter_delta: dict[str, int]
    capture_forbidden_counter_delta: dict[str, int]
    state_inventory: GraphStateInventoryContract
    stbif: STBIFGraphAdapterContract

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state_inventory"] = self.state_inventory.to_dict()
        result["stbif"] = self.stbif.to_dict()
        return result


@dataclass(frozen=True)
class QANNCUDAGraphCaptureContract:
    input_shape: tuple[int, ...]
    input_stride: tuple[int, ...]
    input_dtype: str
    device: str
    output_shape: tuple[int, ...]
    output_dtype: str
    warmup_requests: int
    capture_wall_ms: float
    graph_pool_allocated_bytes: int
    graph_pool_reserved_bytes: int
    setup_replay_allocated_bytes_delta: int
    captured_d2d_copies_per_request: int
    qann_forward_ops_per_request: int
    device_argmax_ops_per_request: int
    model_state_inventory: GraphStateInventoryContract

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["model_state_inventory"] = self.model_state_inventory.to_dict()
        return result


def _output_features(snn: torch.nn.Module) -> int:
    head = getattr(snn, "head", None)
    linear = getattr(head, "linear", None)
    if linear is None or not isinstance(linear, torch.nn.Linear):
        raise TypeError("fixed-horizon runner requires snn.head.linear")
    return int(linear.out_features)


def _validate_horizon(snn: torch.nn.Module, horizon: int) -> None:
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    model_timesteps = getattr(snn, "timesteps", None)
    if model_timesteps is not None and horizon > int(model_timesteps):
        raise ValueError(
            f"horizon {horizon} exceeds model timesteps {int(model_timesteps)}"
        )


def fixed_horizon_forward(
    snn: torch.nn.Module,
    images: torch.Tensor,
    zero_images: torch.Tensor,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the eager deploy wall-time contract, including reset and readout."""

    _validate_horizon(snn, horizon)
    if images.shape != zero_images.shape:
        raise ValueError("images and zero_images must have identical shapes")
    if images.device != zero_images.device or images.dtype != zero_images.dtype:
        raise ValueError("images and zero_images must share device and dtype")

    snn.reset()
    accumulated = torch.zeros(
        (images.shape[0], _output_features(snn)),
        device=images.device,
        dtype=images.dtype,
    )
    for timestep in range(horizon):
        accumulated = accumulated + snn.forward_step(
            images, zero_images, timestep
        )
    prediction = accumulated.argmax(dim=1)
    return accumulated, prediction


def _fixed_horizon_static_forward_(
    snn: torch.nn.Module,
    ingress_images: torch.Tensor,
    execution_images: torch.Tensor,
    zero_images: torch.Tensor,
    logit_series: torch.Tensor,
    prediction: torch.Tensor,
    horizon: int,
) -> None:
    """Execute the exact request body captured by ``FixedHorizonCUDAGraph``.

    ``logit_series`` is ``[horizon, batch, classes]``: row ``t`` holds the cumulative
    logits observable after timestep ``t``. Writing each row is what makes the elastic
    -inference contract true rather than nominal -- the earlier form accumulated into a
    single buffer and only the final row ever existed, so a T-step run could not show
    what it would have answered at step 1.

    The kernel count is unchanged: the same one copy plus ``horizon - 1`` adds, just
    aimed at successive rows instead of at one buffer in place. Only the terminal row is
    reduced to a prediction; per-timestep argmax would cost an extra ~3 us per step for
    a value no caller of this function consumes.
    """

    execution_images.copy_(ingress_images)
    snn.reset()
    logit_series[0].copy_(
        snn.forward_step(execution_images, zero_images, 0)
    )
    for timestep in range(1, horizon):
        torch.add(
            logit_series[timestep - 1],
            snn.forward_step(execution_images, zero_images, timestep),
            out=logit_series[timestep],
        )
    torch.argmax(logit_series[horizon - 1], dim=1, out=prediction)


def _write_margin_decision_(
    logits: torch.Tensor,
    top_values: torch.Tensor,
    top_indices: torch.Tensor,
    margin: torch.Tensor,
) -> None:
    """Write top-2 values/indices and the top1-top2 logit margin in place."""

    torch.topk(
        logits,
        k=2,
        dim=1,
        largest=True,
        sorted=True,
        out=(top_values, top_indices),
    )
    torch.sub(top_values[:, 0], top_values[:, 1], out=margin)


def _stepwise_static_request_(
    snn: torch.nn.Module,
    ingress_images: torch.Tensor,
    execution_images: torch.Tensor,
    zero_images: torch.Tensor,
    logit_series: torch.Tensor,
    top_values: torch.Tensor,
    top_indices: torch.Tensor,
    margins: torch.Tensor,
    horizon: int,
) -> None:
    """Run one reset plus ``horizon`` stateful steps into fixed buffers."""

    execution_images.copy_(ingress_images)
    snn.reset()
    logit_series[0].copy_(
        snn.forward_step(execution_images, zero_images, 0)
    )
    _write_margin_decision_(
        logit_series[0],
        top_values[0],
        top_indices[0],
        margins[0],
    )
    for timestep in range(1, horizon):
        torch.add(
            logit_series[timestep - 1],
            snn.forward_step(execution_images, zero_images, timestep),
            out=logit_series[timestep],
        )
        _write_margin_decision_(
            logit_series[timestep],
            top_values[timestep],
            top_indices[timestep],
            margins[timestep],
        )


def _capture_safe_stbif_reset(self) -> None:
    """Logically reset retained state; the captured t=0 path overwrites it."""

    self.current_step = 0
    if self.need_spike_tracer:
        self.acc_q = 0.0


def _capture_safe_stbif_forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
    """Inference-only ST-BIF step without capture-unsafe scalar creation."""

    features_shape = input_tensor.shape
    normalized = (input_tensor / self.q_threshold).flatten(start_dim=1)
    if normalized.shape != self.v_state.shape:
        raise ValueError(
            "CUDA Graph ST-BIF shape changed: "
            f"expected {tuple(self.v_state.shape)}, got {tuple(normalized.shape)}"
        )

    initialize_at_t0 = self.current_step == 0
    if initialize_at_t0:
        hidden = normalized + self._cuda_graph_v_init
        positive = (
            hidden >= self._cuda_graph_one
            if self._cuda_graph_t0_positive_enabled
            else torch.zeros_like(hidden, dtype=torch.bool)
        )
        negative = (
            hidden < 0
            if self._cuda_graph_t0_negative_enabled
            else torch.zeros_like(hidden, dtype=torch.bool)
        )
    else:
        hidden = self.v_state + normalized
        positive = (hidden >= self._cuda_graph_one) & (
            self.t_state < self._cuda_graph_pos_max
        )
        negative = (hidden < 0) & (
            self.t_state > self._cuda_graph_neg_min
        )
    spike = torch.where(
        positive,
        torch.ones_like(hidden),
        torch.where(
            negative,
            -torch.ones_like(hidden),
            torch.zeros_like(hidden),
        ),
    )
    self.v_state = hidden - self._cuda_graph_one * spike
    self.t_state = spike if initialize_at_t0 else self.t_state + spike
    self.current_step += 1

    spike = spike.view(features_shape)
    if self.need_spike_tracer:
        self.acc_q = self.t_state.view(features_shape)
    return spike * self.q_threshold


def install_capture_safe_stbif_(
    model: torch.nn.Module,
) -> STBIFGraphAdapterContract:
    """Install the retained-state ST-BIF adapter after one shape-prime run."""

    import spike_quan_layer as spike_ops

    if spike_ops.apply_bias_allocation_forward:
        raise ValueError(
            "CUDA Graph adapter does not implement training-time bias allocation"
        )
    if spike_ops.block_sparsity_hard_mask:
        raise ValueError(
            "CUDA Graph adapter does not implement SpikeQuanLayer hard masking"
        )

    neurons = []
    inactive_uninitialized = 0
    for module in model.modules():
        if not isinstance(module, spike_ops.ST_BIFNeuron_SS):
            continue
        if getattr(module, "_cuda_graph_adapter_installed", False):
            neurons.append(module)
            continue
        if module.v_state is None and module.t_state is None:
            # Native fused paths bypass these floating neurons entirely.
            inactive_uninitialized += 1
            continue
        if module.v_state is None or module.t_state is None:
            raise RuntimeError(
                "ST-BIF voltage/tracer initialization is inconsistent"
            )
        if not module.v_state.is_cuda or not module.t_state.is_cuda:
            raise ValueError("CUDA Graph ST-BIF state must reside on CUDA")
        if module.v_state.shape != module.t_state.shape:
            raise ValueError("ST-BIF voltage and tracer shapes differ")
        if module.prefire.numel() != 1:
            raise ValueError("CUDA Graph adapter requires scalar ST-BIF prefire")

        prefire = float(module.prefire.detach().cpu().item())
        pos_max = float(module.pos_max.detach().reshape(()).cpu().item())
        neg_min = float(module.neg_min.detach().reshape(()).cpu().item())
        module._cuda_graph_v_init = 0.5 + prefire
        module._cuda_graph_t0_positive_enabled = 0.0 < pos_max
        module._cuda_graph_t0_negative_enabled = 0.0 > neg_min
        module._cuda_graph_one = torch.ones(
            (), device=module.v_state.device, dtype=module.v_state.dtype
        )
        module._cuda_graph_pos_max = module.pos_max.to(
            device=module.v_state.device, dtype=module.v_state.dtype
        )
        module._cuda_graph_neg_min = module.neg_min.to(
            device=module.v_state.device, dtype=module.v_state.dtype
        )
        module.forward = types.MethodType(_capture_safe_stbif_forward, module)
        module.reset = types.MethodType(_capture_safe_stbif_reset, module)
        module._cuda_graph_adapter_installed = True
        neurons.append(module)

    if not neurons:
        # With the fc_norm producer fused, every quantizer runs in a native CUDA
        # kernel and no Python ST-BIF remains — that is the goal state, not an
        # error. Return an empty adapter contract.
        return STBIFGraphAdapterContract(
            neurons=0,
            inactive_uninitialized_neurons=inactive_uninitialized,
            voltage_fill_ops_per_request=0,
            tracer_zero_ops_per_request=0,
            prefire_min=0.0,
            prefire_max=0.0,
            state_elements=0,
            state_bytes=0,
        )

    prefires = [float(module.prefire.detach().cpu().item()) for module in neurons]
    state_elements = sum(
        module.v_state.numel() + module.t_state.numel() for module in neurons
    )
    state_bytes = sum(
        module.v_state.numel() * module.v_state.element_size()
        + module.t_state.numel() * module.t_state.element_size()
        for module in neurons
    )
    return STBIFGraphAdapterContract(
        neurons=len(neurons),
        inactive_uninitialized_neurons=inactive_uninitialized,
        voltage_fill_ops_per_request=0,
        tracer_zero_ops_per_request=0,
        prefire_min=min(prefires),
        prefire_max=max(prefires),
        state_elements=state_elements,
        state_bytes=state_bytes,
    )


def _active_capture_safe_neurons(model: torch.nn.Module) -> list[torch.nn.Module]:
    return [
        module
        for module in model.modules()
        if getattr(module, "_cuda_graph_adapter_installed", False)
        and torch.is_tensor(getattr(module, "v_state", None))
        and torch.is_tensor(getattr(module, "t_state", None))
    ]


def _native_aa_reset_tensors(snn: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    runtime = getattr(snn, "runtime", None)
    states = getattr(runtime, "_native_aa_states", {})
    if not isinstance(states, dict):
        return []
    result: list[tuple[str, torch.Tensor]] = []
    for layer_name, state in sorted(states.items()):
        score = getattr(state, "score_accumulator", None)
        if score is None:
            score = getattr(state, "score", None)
        for tensor_name, tensor in (
            ("q_tracer", getattr(state, "q_tracer", None)),
            ("k_tracer", getattr(state, "k_tracer", None)),
            ("v_tracer", getattr(state, "v_tracer", None)),
            ("score", score),
            ("attention_tracer", getattr(state, "attention_tracer", None)),
            ("av_accumulator", getattr(state, "av_accumulator", None)),
        ):
            if torch.is_tensor(tensor):
                result.append((f"native_aa.{layer_name}.{tensor_name}", tensor))
    return result


def _native_qkv_reset_tensors(snn: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    runtime = getattr(snn, "runtime", None)
    slots = getattr(runtime, "_native_qkv_stbif_slots", {})
    if not isinstance(slots, dict):
        return []
    result: list[tuple[str, torch.Tensor]] = []
    for layer_name, slot in sorted(slots.items()):
        state = slot.get("state")
        # QKV ST-BIF always uses the padded cumulative bundle as its recurrent
        # integer trace.  The unpadded tracer is an optional validation output
        # and is intentionally not written by the deploy IMMA path.
        for tensor_name in ("voltage", "cumulative_bundle"):
            tensor = getattr(state, tensor_name, None)
            if torch.is_tensor(tensor):
                result.append((f"native_qkv.{layer_name}.{tensor_name}", tensor))
    return result


def _native_stbif_reset_tensors(snn: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    runtime = getattr(snn, "runtime", None)
    result: list[tuple[str, torch.Tensor]] = []
    slot_groups = (
        (
            "native_stbif",
            getattr(runtime, "_native_stbif_slots", {}),
            ("voltage", "tracer"),
        ),
        (
            "native_dyht",
            getattr(runtime, "_native_dyht_stbif_slots", {}),
            ("cumulative_input", "previous_output", "voltage", "tracer"),
        ),
        (
            "native_dyht_endpoint",
            getattr(runtime, "_native_dyht_endpoint_stbif_slots", {}),
            ("cumulative_input", "tracer"),
        ),
        (
            "native_w4_proj_residual_dyht",
            getattr(
                runtime,
                "_native_w4_proj_residual_dyht_stbif_slots",
                {},
            ),
            ("cumulative_input", "previous_output", "voltage", "tracer"),
        ),
    )
    for group, slots, tensor_names in slot_groups:
        if not isinstance(slots, dict):
            continue
        for layer_name, slot in sorted(slots.items()):
            state = slot.get("state")
            for tensor_name in tensor_names:
                tensor = getattr(state, tensor_name, None)
                if torch.is_tensor(tensor):
                    result.append(
                        (f"{group}.{layer_name}.{tensor_name}", tensor)
                    )
    return result


def _collect_tensors(
    value: Any,
    prefix: str,
    result: list[tuple[str, torch.Tensor]],
    visited: set[int],
) -> None:
    if torch.is_tensor(value):
        result.append((prefix, value))
        return
    if value is None or isinstance(value, (str, bytes, int, float, bool, torch.dtype)):
        return
    identity = id(value)
    if identity in visited:
        return
    visited.add(identity)
    if isinstance(value, Mapping):
        for key in sorted(value, key=lambda item: str(item)):
            _collect_tensors(value[key], f"{prefix}.{key}", result, visited)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _collect_tensors(item, f"{prefix}.{index}", result, visited)
    elif hasattr(value, "__dict__"):
        for name, item in sorted(vars(value).items()):
            _collect_tensors(item, f"{prefix}.{name}", result, visited)


def _native_runtime_tensors(snn: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    runtime = getattr(snn, "runtime", None)
    if runtime is None:
        return []
    result: list[tuple[str, torch.Tensor]] = []
    visited: set[int] = set()
    for group, attribute in (
        ("native_stbif", "_native_stbif_slots"),
        ("native_dyht", "_native_dyht_stbif_slots"),
        ("native_dyht_endpoint", "_native_dyht_endpoint_stbif_slots"),
        (
            "native_w4_proj_residual_dyht",
            "_native_w4_proj_residual_dyht_stbif_slots",
        ),
        ("native_fc2_exact_sparse_t4", "_native_fc2_exact_sparse_slots"),
        ("native_qkv", "_native_qkv_stbif_slots"),
        ("native_aa", "_native_aa_states"),
    ):
        value = getattr(runtime, attribute, {})
        _collect_tensors(value, group, result, visited)
    return sorted(result, key=lambda item: item[0])


def _tensor_signatures(
    tensors: list[tuple[str, torch.Tensor]],
) -> list[dict[str, Any]]:
    signatures = []
    for path, tensor in sorted(tensors, key=lambda item: item[0]):
        signatures.append(
            {
                "path": path,
                "shape": list(tensor.shape),
                "stride": list(tensor.stride()),
                "dtype": str(tensor.dtype),
                "device": str(tensor.device),
                "data_ptr": int(tensor.data_ptr()),
                "storage_ptr": int(tensor.untyped_storage().data_ptr()),
                "storage_offset": int(tensor.storage_offset()),
                "elements": int(tensor.numel()),
                "bytes": int(tensor.numel() * tensor.element_size()),
            }
        )
    return signatures


def _inventory_contract(
    signatures: list[dict[str, Any]],
) -> GraphStateInventoryContract:
    groups: dict[str, int] = {}
    storages = set()
    for item in signatures:
        group = str(item["path"]).split(".", 1)[0]
        groups[group] = groups.get(group, 0) + 1
        storages.add((item["device"], item["storage_ptr"]))
    encoded = json.dumps(signatures, sort_keys=True, separators=(",", ":")).encode()
    return GraphStateInventoryContract(
        tensor_paths=len(signatures),
        unique_storages=len(storages),
        logical_elements=sum(int(item["elements"]) for item in signatures),
        logical_bytes=sum(int(item["bytes"]) for item in signatures),
        groups=groups,
        identity_sha256=hashlib.sha256(encoded).hexdigest(),
    )


def _runtime_counter_snapshot(snn: torch.nn.Module) -> dict[str, Any]:
    runtime = getattr(snn, "runtime", None)
    counters = getattr(runtime, "counters", {})
    return copy.deepcopy(counters) if isinstance(counters, dict) else {}


def _model_state_tensors(model: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    tensors = [
        (f"model.parameter.{name}", tensor)
        for name, tensor in model.named_parameters()
    ]
    tensors.extend(
        (f"model.buffer.{name}", tensor) for name, tensor in model.named_buffers()
    )
    return sorted(tensors, key=lambda item: item[0])


def _numeric_counter_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, int]:
    result: dict[str, int] = {}
    for name in sorted(set(before) | set(after)):
        old_value = before.get(name, 0)
        new_value = after.get(name, 0)
        if (
            isinstance(old_value, int)
            and not isinstance(old_value, bool)
            and isinstance(new_value, int)
            and not isinstance(new_value, bool)
        ):
            result[name] = int(new_value - old_value)
    return result


def _forbidden_counter_delta(delta: Mapping[str, int]) -> dict[str, int]:
    return {
        name: int(value)
        for name, value in delta.items()
        if name in _FORBIDDEN_CAPTURE_COUNTERS
        or name.endswith(_FORBIDDEN_CAPTURE_COUNTER_SUFFIXES)
    }


class FixedHorizonCUDAGraph:
    """Reusable CUDA Graph with one static input shape and timestep horizon."""

    def __init__(
        self,
        *,
        snn: torch.nn.Module,
        graph: torch.cuda.CUDAGraph,
        ingress_images: torch.Tensor,
        static_images: torch.Tensor,
        static_zero_images: torch.Tensor,
        logits: torch.Tensor,
        logit_series: torch.Tensor,
        prediction: torch.Tensor,
        contract: CUDAGraphCaptureContract,
        capture_counter_snapshot: dict[str, Any],
        state_tensor_signatures: list[dict[str, Any]],
        reset_tensors: list[tuple[str, torch.Tensor]],
    ):
        self.snn = snn
        self.graph = graph
        self.ingress_images = ingress_images
        self.static_images = static_images
        self.static_zero_images = static_zero_images
        self.logits = logits
        # [horizon, batch, classes]; row t is the answer observable after timestep t.
        self.logit_series = logit_series
        self.prediction = prediction
        self.contract = contract
        self._capture_counter_snapshot = capture_counter_snapshot
        self._state_tensor_signatures = state_tensor_signatures
        self._reset_tensors = reset_tensors
        self.replay_count = 0

    @classmethod
    @torch.inference_mode()
    def capture(
        cls,
        snn: torch.nn.Module,
        example_images: torch.Tensor,
        horizon: int,
        *,
        warmup_requests: int = 3,
    ) -> "FixedHorizonCUDAGraph":
        if not torch.cuda.is_available() or not example_images.is_cuda:
            raise ValueError("FixedHorizonCUDAGraph requires a CUDA input")
        if not example_images.is_contiguous():
            raise ValueError("FixedHorizonCUDAGraph requires contiguous input")
        if warmup_requests <= 0:
            raise ValueError("warmup_requests must be positive")
        _validate_horizon(snn, horizon)

        ingress_images = example_images.detach().clone()
        static_images = torch.empty_like(ingress_images)
        static_zero_images = torch.zeros_like(ingress_images)
        # One row per timestep, so a replay can be asked what it answered at any t.
        # `logits` stays a view of the terminal row: every existing caller keeps working
        # and no extra buffer is written.
        logit_series = torch.empty(
            (horizon, ingress_images.shape[0], _output_features(snn)),
            device=ingress_images.device,
            dtype=ingress_images.dtype,
        )
        logits = logit_series[horizon - 1]
        prediction = torch.empty(
            (ingress_images.shape[0],),
            device=ingress_images.device,
            dtype=torch.int64,
        )

        # Prime extensions, packed weights, state, and workspaces before sealing.
        fixed_horizon_forward(
            snn, ingress_images, static_zero_images, horizon
        )
        torch.cuda.synchronize(ingress_images.device)
        runtime = getattr(snn, "runtime", None)
        if runtime is not None and hasattr(runtime, "seal_native_caches"):
            runtime.seal_native_caches()
        adapter_contract = install_capture_safe_stbif_(snn)

        current_stream = torch.cuda.current_stream(ingress_images.device)
        warmup_stream = torch.cuda.Stream(device=ingress_images.device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(warmup_requests):
                _fixed_horizon_static_forward_(
                    snn,
                    ingress_images,
                    static_images,
                    static_zero_images,
                    logit_series,
                    prediction,
                    horizon,
                )
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(ingress_images.device)

        # These are the actual buffers targeted by the captured Python-neuron
        # reset.  The adapter rebinds module.v_state during capture, so retaining
        # these references is required for a meaningful reset-poisoning test.
        python_reset_tensors: list[tuple[str, torch.Tensor]] = []
        for index, module in enumerate(_active_capture_safe_neurons(snn)):
            python_reset_tensors.extend(
                (
                    (f"python_stbif_reset.{index}.voltage", module.v_state),
                    (f"python_stbif_reset.{index}.tracer", module.t_state),
                )
            )

        native_inventory_before = _tensor_signatures(_native_runtime_tensors(snn))
        counters_before = _runtime_counter_snapshot(snn)
        allocated_before = torch.cuda.memory_allocated(ingress_images.device)
        reserved_before = torch.cuda.memory_reserved(ingress_images.device)
        graph = torch.cuda.CUDAGraph()
        capture_started = time.perf_counter_ns()
        with torch.cuda.graph(graph):
            _fixed_horizon_static_forward_(
                snn,
                ingress_images,
                static_images,
                static_zero_images,
                logit_series,
                prediction,
                horizon,
            )
        torch.cuda.synchronize(ingress_images.device)
        capture_wall_ms = (time.perf_counter_ns() - capture_started) / 1e6
        allocated_after = torch.cuda.memory_allocated(ingress_images.device)
        reserved_after = torch.cuda.memory_reserved(ingress_images.device)

        counters_after_capture = _runtime_counter_snapshot(snn)
        capture_delta = _numeric_counter_delta(
            counters_before, counters_after_capture
        )
        forbidden_delta = _forbidden_counter_delta(capture_delta)
        nonzero_forbidden = {
            name: value for name, value in forbidden_delta.items() if value != 0
        }
        if nonzero_forbidden:
            raise RuntimeError(
                "native allocation/cache miss occurred during graph capture: "
                f"{nonzero_forbidden}"
            )
        native_inventory_after = _tensor_signatures(_native_runtime_tensors(snn))
        if native_inventory_after != native_inventory_before:
            raise RuntimeError("native state/workspace identity changed during capture")

        reset_tensors = (
            python_reset_tensors
            + _native_stbif_reset_tensors(snn)
            + _native_qkv_reset_tensors(snn)
            + _native_aa_reset_tensors(snn)
        )
        state_tensors = _native_runtime_tensors(snn) + python_reset_tensors
        for index, module in enumerate(_active_capture_safe_neurons(snn)):
            state_tensors.extend(
                (
                    (f"python_stbif_final.{index}.voltage", module.v_state),
                    (f"python_stbif_final.{index}.tracer", module.t_state),
                )
            )
        state_signatures = _tensor_signatures(state_tensors)

        memory_before_setup_replay = torch.cuda.memory_allocated(
            ingress_images.device
        )
        graph.replay()
        torch.cuda.synchronize(ingress_images.device)
        setup_replay_allocated_delta = (
            torch.cuda.memory_allocated(ingress_images.device)
            - memory_before_setup_replay
        )
        if setup_replay_allocated_delta != 0:
            raise RuntimeError(
                "CUDA Graph setup replay changed allocated tensor bytes by "
                f"{setup_replay_allocated_delta}"
            )
        if _runtime_counter_snapshot(snn) != counters_after_capture:
            raise RuntimeError("Python runtime counters changed during graph replay")
        state_signatures_after_setup = _tensor_signatures(state_tensors)
        if state_signatures_after_setup != state_signatures:
            raise RuntimeError("state/workspace identity changed during graph replay")

        native_aa_state_tensors = _native_aa_reset_tensors(snn)
        native_qkv_state_tensors = _native_qkv_reset_tensors(snn)
        native_aa_initializes_at_t0 = bool(
            getattr(runtime, "native_aa_mode", "disabled") == "imma"
        )
        native_qkv_initializes_at_t0 = bool(
            getattr(runtime, "native_qkv_stbif", False)
        )
        contract = CUDAGraphCaptureContract(
            horizon=horizon,
            input_shape=tuple(ingress_images.shape),
            input_stride=tuple(ingress_images.stride()),
            input_dtype=str(ingress_images.dtype),
            device=str(ingress_images.device),
            output_shape=tuple(logits.shape),
            output_dtype=str(logits.dtype),
            warmup_requests=warmup_requests,
            capture_wall_ms=capture_wall_ms,
            graph_pool_allocated_bytes=max(0, allocated_after - allocated_before),
            graph_pool_reserved_bytes=max(0, reserved_after - reserved_before),
            setup_replay_allocated_bytes_delta=setup_replay_allocated_delta,
            captured_d2d_copies_per_request=1,
            cumulative_logits_zero_ops_per_request=0,
            device_argmax_ops_per_request=1,
            native_aa_state_tensors_reset_per_request=(
                0
                if native_aa_initializes_at_t0
                else len(native_aa_state_tensors)
            ),
            native_qkv_state_tensors_reset_per_request=(
                0
                if native_qkv_initializes_at_t0
                else len(native_qkv_state_tensors)
            ),
            native_aa_state_tensors_initialized_at_t0=(
                len(native_aa_state_tensors)
                if native_aa_initializes_at_t0
                else 0
            ),
            native_qkv_state_tensors_initialized_at_t0=(
                len(native_qkv_state_tensors)
                if native_qkv_initializes_at_t0
                else 0
            ),
            native_stbif_state_tensors_initialized_at_t0=len(
                _native_stbif_reset_tensors(snn)
            ),
            native_caches_sealed=bool(
                getattr(runtime, "_native_caches_sealed", False)
            ),
            runtime_counter_semantics="capture_only_one_request; replay_frozen",
            capture_counter_delta=capture_delta,
            capture_forbidden_counter_delta=forbidden_delta,
            state_inventory=_inventory_contract(state_signatures),
            stbif=adapter_contract,
        )
        return cls(
            snn=snn,
            graph=graph,
            ingress_images=ingress_images,
            static_images=static_images,
            static_zero_images=static_zero_images,
            logits=logits,
            logit_series=logit_series,
            prediction=prediction,
            contract=contract,
            capture_counter_snapshot=counters_after_capture,
            state_tensor_signatures=state_signatures,
            reset_tensors=reset_tensors,
        )

    def validate_contract(
        self,
        images: Optional[torch.Tensor] = None,
        *,
        horizon: Optional[int] = None,
    ) -> None:
        if horizon is not None and horizon != self.contract.horizon:
            raise ValueError(
                f"captured horizon is {self.contract.horizon}, got {horizon}"
            )
        if images is None:
            return
        if tuple(images.shape) != self.contract.input_shape:
            raise ValueError(
                f"captured input shape is {self.contract.input_shape}, "
                f"got {tuple(images.shape)}"
            )
        if images.device != self.ingress_images.device:
            raise ValueError("staged input must share the captured CUDA device")
        if images.dtype != self.ingress_images.dtype:
            raise ValueError("staged input must share the captured dtype")
        if tuple(images.stride()) != self.contract.input_stride:
            raise ValueError(
                f"captured input stride is {self.contract.input_stride}, "
                f"got {tuple(images.stride())}"
            )

    @torch.inference_mode()
    def stage_input_(
        self, images: torch.Tensor, *, horizon: Optional[int] = None
    ) -> None:
        """Populate the fixed-address ingress buffer outside replay timing."""

        self.validate_contract(images, horizon=horizon)
        self.ingress_images.copy_(images)

    @torch.inference_mode()
    def poison_execution_input_(self, value: float = 23.0) -> None:
        """Poison the model input buffer to prove the captured D2D copy runs."""

        self.static_images.fill_(value)

    @torch.inference_mode()
    def poison_recurrent_state_(self) -> None:
        """Poison every reset-owned tensor before an untimed validation replay."""

        seen = set()
        for _name, tensor in self._reset_tensors:
            key = (
                str(tensor.device),
                int(tensor.untyped_storage().data_ptr()),
                int(tensor.storage_offset()),
                int(tensor.numel()),
            )
            if key in seen:
                continue
            seen.add(key)
            if tensor.is_floating_point():
                tensor.fill_(7.25)
            elif tensor.dtype == torch.bool:
                tensor.fill_(True)
            else:
                tensor.fill_(3)

    def replay(
        self,
        images: Optional[torch.Tensor] = None,
        *,
        horizon: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Asynchronously replay; optional input staging is outside the graph."""

        self.validate_contract(images, horizon=horizon)
        if images is not None:
            self.ingress_images.copy_(images)
        self.graph.replay()
        self.replay_count += 1
        return self.logits, self.prediction

    def logits_at(self, timestep: int) -> torch.Tensor:
        """Cumulative logits observable after ``timestep`` (1-based) of the last replay.

        Device-visible is not the same as actionable: a fixed-horizon graph cannot be
        interrupted, so the host cannot read row 0 before the whole replay retires.
        Real confidence-based early exit needs stateful one-step/chunk graphs and pays
        an extra launch and decision sync at each checkpoint. Selecting among complete
        fixed-horizon graphs only works before a request because every such graph resets
        recurrent state. This accessor reports an anytime curve without overstating what
        the current serving loop can do.
        """

        if not 1 <= timestep <= self.contract.horizon:
            raise ValueError(
                f"timestep must be in [1, {self.contract.horizon}], got {timestep}"
            )
        return self.logit_series[timestep - 1]

    def validate_replay_invariants(self) -> dict[str, Any]:
        """Validate capture-only counters, fixed tensor identities, and cache state."""

        counters = _runtime_counter_snapshot(self.snn)
        if counters != self._capture_counter_snapshot:
            raise RuntimeError("Python runtime counters changed after graph capture")

        state_tensors = _native_runtime_tensors(self.snn)
        python_reset_paths = {
            name: tensor
            for name, tensor in self._reset_tensors
            if name.startswith("python_stbif_reset.")
        }
        state_tensors.extend(sorted(python_reset_paths.items()))
        for index, module in enumerate(_active_capture_safe_neurons(self.snn)):
            state_tensors.extend(
                (
                    (f"python_stbif_final.{index}.voltage", module.v_state),
                    (f"python_stbif_final.{index}.tracer", module.t_state),
                )
            )
        signatures = _tensor_signatures(state_tensors)
        if signatures != self._state_tensor_signatures:
            raise RuntimeError("state/workspace tensor identity changed after capture")

        runtime = getattr(self.snn, "runtime", None)
        pending = getattr(runtime, "_native_stbif_pending", {})
        if pending:
            raise RuntimeError("native ST-BIF pending cache is not empty after capture")
        return {
            "runtime_counters_unchanged": True,
            "state_tensor_identity_unchanged": True,
            "native_pending_cache_empty": True,
            "native_caches_sealed": bool(
                getattr(runtime, "_native_caches_sealed", False)
            ),
            "replays_observed_by_harness": self.replay_count,
            "runtime_counter_semantics": self.contract.runtime_counter_semantics,
        }


class StepwiseEarlyExitCUDAGraph:
    """Stateful per-timestep CUDA Graph runner with host margin decisions.

    Graph 0 owns ingress and recurrent reset. Graphs 1..T-1 continue from the
    same fixed-address state and cumulative-logit buffers. Replaying graph 0
    starts a new request and safely overwrites state left by an earlier exit.
    """

    def __init__(
        self,
        *,
        snn: torch.nn.Module,
        graphs: list[torch.cuda.CUDAGraph],
        ingress_images: torch.Tensor,
        static_images: torch.Tensor,
        static_zero_images: torch.Tensor,
        logit_series: torch.Tensor,
        top_values: torch.Tensor,
        top_indices: torch.Tensor,
        margins: torch.Tensor,
        host_margins: torch.Tensor,
        contract: StepwiseEarlyExitCaptureContract,
        capture_counter_snapshot: dict[str, Any],
        state_tensor_signatures: list[dict[str, Any]],
    ):
        self.snn = snn
        self.graphs = graphs
        self.ingress_images = ingress_images
        self.static_images = static_images
        self.static_zero_images = static_zero_images
        self.logit_series = logit_series
        self.top_values = top_values
        self.top_indices = top_indices
        self.margins = margins
        self.host_margins = host_margins
        self.contract = contract
        self._capture_counter_snapshot = capture_counter_snapshot
        self._state_tensor_signatures = state_tensor_signatures
        self._next_timestep = 0
        self.request_replay_count = 0
        self.step_replay_count = 0

    @classmethod
    @torch.inference_mode()
    def capture(
        cls,
        snn: torch.nn.Module,
        example_images: torch.Tensor,
        horizon: int,
        *,
        warmup_requests: int = 3,
    ) -> "StepwiseEarlyExitCUDAGraph":
        if not torch.cuda.is_available() or not example_images.is_cuda:
            raise ValueError("StepwiseEarlyExitCUDAGraph requires a CUDA input")
        if not example_images.is_contiguous():
            raise ValueError(
                "StepwiseEarlyExitCUDAGraph requires contiguous input"
            )
        if warmup_requests <= 0:
            raise ValueError("warmup_requests must be positive")
        _validate_horizon(snn, horizon)
        classes = _output_features(snn)
        if classes < 2:
            raise ValueError("top1-top2 margin requires at least two classes")

        ingress_images = example_images.detach().clone()
        static_images = torch.empty_like(ingress_images)
        static_zero_images = torch.zeros_like(ingress_images)
        output_shape = (example_images.shape[0], classes)
        logit_series = torch.empty(
            (horizon, *output_shape),
            device=example_images.device,
            dtype=example_images.dtype,
        )
        top_values = torch.empty(
            (horizon, example_images.shape[0], 2),
            device=example_images.device,
            dtype=example_images.dtype,
        )
        top_indices = torch.empty(
            (horizon, example_images.shape[0], 2),
            device=example_images.device,
            dtype=torch.int64,
        )
        margins = torch.empty(
            (horizon, example_images.shape[0]),
            device=example_images.device,
            dtype=example_images.dtype,
        )
        host_margins = torch.empty(
            (example_images.shape[0],),
            device="cpu",
            dtype=example_images.dtype,
            pin_memory=True,
        )

        # Prime extensions, packed weights, state, and all per-step branches.
        fixed_horizon_forward(
            snn, ingress_images, static_zero_images, horizon
        )
        torch.cuda.synchronize(ingress_images.device)
        runtime = getattr(snn, "runtime", None)
        if runtime is not None and hasattr(runtime, "seal_native_caches"):
            runtime.seal_native_caches()
        adapter_contract = install_capture_safe_stbif_(snn)

        current_stream = torch.cuda.current_stream(ingress_images.device)
        warmup_stream = torch.cuda.Stream(device=ingress_images.device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(warmup_requests):
                _stepwise_static_request_(
                    snn,
                    ingress_images,
                    static_images,
                    static_zero_images,
                    logit_series,
                    top_values,
                    top_indices,
                    margins,
                    horizon,
                )
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(ingress_images.device)

        native_inventory_before = _tensor_signatures(
            _native_runtime_tensors(snn)
        )
        counters_before = _runtime_counter_snapshot(snn)
        allocated_before = torch.cuda.memory_allocated(
            ingress_images.device
        )
        reserved_before = torch.cuda.memory_reserved(ingress_images.device)
        pool = torch.cuda.graph_pool_handle()
        graphs: list[torch.cuda.CUDAGraph] = []
        capture_started = time.perf_counter_ns()
        for timestep in range(horizon):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                if timestep == 0:
                    static_images.copy_(ingress_images)
                    snn.reset()
                    logit_series[0].copy_(
                        snn.forward_step(
                            static_images, static_zero_images, 0
                        )
                    )
                else:
                    torch.add(
                        logit_series[timestep - 1],
                        snn.forward_step(
                            static_images,
                            static_zero_images,
                            timestep,
                        ),
                        out=logit_series[timestep],
                    )
                _write_margin_decision_(
                    logit_series[timestep],
                    top_values[timestep],
                    top_indices[timestep],
                    margins[timestep],
                )
            graphs.append(graph)
        torch.cuda.synchronize(ingress_images.device)
        capture_wall_ms = (
            time.perf_counter_ns() - capture_started
        ) / 1e6
        allocated_after = torch.cuda.memory_allocated(
            ingress_images.device
        )
        reserved_after = torch.cuda.memory_reserved(ingress_images.device)

        counters_after_capture = _runtime_counter_snapshot(snn)
        capture_delta = _numeric_counter_delta(
            counters_before, counters_after_capture
        )
        forbidden_delta = _forbidden_counter_delta(capture_delta)
        nonzero_forbidden = {
            name: value
            for name, value in forbidden_delta.items()
            if value != 0
        }
        if nonzero_forbidden:
            raise RuntimeError(
                "native allocation/cache miss occurred during step graph "
                f"capture: {nonzero_forbidden}"
            )
        native_inventory_after = _tensor_signatures(
            _native_runtime_tensors(snn)
        )
        if native_inventory_after != native_inventory_before:
            raise RuntimeError(
                "native state/workspace identity changed during step capture"
            )

        state_tensors = _native_runtime_tensors(snn)
        for index, module in enumerate(_active_capture_safe_neurons(snn)):
            state_tensors.extend(
                (
                    (f"python_stbif_final.{index}.voltage", module.v_state),
                    (f"python_stbif_final.{index}.tracer", module.t_state),
                )
            )
        state_signatures = _tensor_signatures(state_tensors)

        memory_before_setup_replay = torch.cuda.memory_allocated(
            ingress_images.device
        )
        for graph in graphs:
            graph.replay()
        torch.cuda.synchronize(ingress_images.device)
        setup_replay_allocated_delta = (
            torch.cuda.memory_allocated(ingress_images.device)
            - memory_before_setup_replay
        )
        if setup_replay_allocated_delta != 0:
            raise RuntimeError(
                "step graph setup replay changed allocated tensor bytes by "
                f"{setup_replay_allocated_delta}"
            )
        if _runtime_counter_snapshot(snn) != counters_after_capture:
            raise RuntimeError(
                "Python runtime counters changed during step graph replay"
            )
        if _tensor_signatures(state_tensors) != state_signatures:
            raise RuntimeError(
                "state/workspace identity changed during step graph replay"
            )

        contract = StepwiseEarlyExitCaptureContract(
            horizon=horizon,
            graph_count=len(graphs),
            input_shape=tuple(ingress_images.shape),
            input_stride=tuple(ingress_images.stride()),
            input_dtype=str(ingress_images.dtype),
            device=str(ingress_images.device),
            output_shape=output_shape,
            output_dtype=str(logit_series.dtype),
            warmup_requests=warmup_requests,
            confidence_metric="cumulative_logit_top1_minus_top2",
            exit_policy="batch_wide_all_margins_gte_threshold",
            capture_wall_ms=capture_wall_ms,
            graph_pool_allocated_bytes=max(
                0, allocated_after - allocated_before
            ),
            graph_pool_reserved_bytes=max(
                0, reserved_after - reserved_before
            ),
            setup_replay_allocated_bytes_delta=(
                setup_replay_allocated_delta
            ),
            captured_d2d_copies_per_request=1,
            confidence_reductions_per_request=horizon,
            host_decision_syncs_per_request=horizon,
            native_caches_sealed=bool(
                getattr(runtime, "_native_caches_sealed", False)
            ),
            runtime_counter_semantics=(
                "capture_only_one_request_split_across_graphs; replay_frozen"
            ),
            capture_counter_delta=capture_delta,
            capture_forbidden_counter_delta=forbidden_delta,
            state_inventory=_inventory_contract(state_signatures),
            stbif=adapter_contract,
        )
        return cls(
            snn=snn,
            graphs=graphs,
            ingress_images=ingress_images,
            static_images=static_images,
            static_zero_images=static_zero_images,
            logit_series=logit_series,
            top_values=top_values,
            top_indices=top_indices,
            margins=margins,
            host_margins=host_margins,
            contract=contract,
            capture_counter_snapshot=counters_after_capture,
            state_tensor_signatures=state_signatures,
        )

    def validate_input(self, images: torch.Tensor) -> None:
        if tuple(images.shape) != self.contract.input_shape:
            raise ValueError(
                f"captured input shape is {self.contract.input_shape}, "
                f"got {tuple(images.shape)}"
            )
        if images.device != self.ingress_images.device:
            raise ValueError("staged input must share the captured CUDA device")
        if images.dtype != self.ingress_images.dtype:
            raise ValueError("staged input must share the captured dtype")
        if tuple(images.stride()) != self.contract.input_stride:
            raise ValueError(
                f"captured input stride is {self.contract.input_stride}, "
                f"got {tuple(images.stride())}"
            )

    @torch.inference_mode()
    def stage_input_(self, images: torch.Tensor) -> None:
        self.validate_input(images)
        self.ingress_images.copy_(images)
        self._next_timestep = 0

    @torch.inference_mode()
    def replay_step(
        self, timestep: int
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Replay one 1-based step, synchronize its margin, and retain state."""

        if not 1 <= timestep <= self.contract.horizon:
            raise ValueError(
                f"timestep must be in [1, {self.contract.horizon}], "
                f"got {timestep}"
            )
        zero_based = timestep - 1
        if zero_based != self._next_timestep:
            raise RuntimeError(
                f"expected timestep {self._next_timestep + 1}, got {timestep}; "
                "stage a new input before starting another request"
            )
        self.graphs[zero_based].replay()
        self.host_margins.copy_(
            self.margins[zero_based], non_blocking=True
        )
        torch.cuda.current_stream(self.ingress_images.device).synchronize()
        self._next_timestep += 1
        self.step_replay_count += 1
        if timestep == 1:
            self.request_replay_count += 1
        return (
            self.logit_series[zero_based],
            self.top_indices[zero_based, :, 0],
            [float(value) for value in self.host_margins.tolist()],
        )

    @torch.inference_mode()
    def replay_until(
        self,
        *,
        images: Optional[torch.Tensor] = None,
        thresholds: float | list[float] | tuple[float, ...] = float("inf"),
        min_timestep: int = 1,
        max_timestep: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, list[list[float]]]:
        """Check every step and stop when all batch margins reach its threshold."""

        if images is not None:
            self.stage_input_(images)
        elif self._next_timestep != 0:
            raise RuntimeError("stage a new input before replay_until")
        limit = self.contract.horizon if max_timestep is None else max_timestep
        if not 1 <= min_timestep <= limit <= self.contract.horizon:
            raise ValueError(
                "require 1 <= min_timestep <= max_timestep <= horizon"
            )
        if isinstance(thresholds, (int, float)):
            threshold_by_step = [float(thresholds)] * limit
        else:
            threshold_by_step = [float(value) for value in thresholds]
            if len(threshold_by_step) < limit:
                raise ValueError(
                    f"need at least {limit} thresholds, got "
                    f"{len(threshold_by_step)}"
                )

        observed_margins: list[list[float]] = []
        logits: Optional[torch.Tensor] = None
        prediction: Optional[torch.Tensor] = None
        for timestep in range(1, limit + 1):
            logits, prediction, host_margin = self.replay_step(timestep)
            observed_margins.append(host_margin)
            should_exit = (
                timestep >= min_timestep
                and all(
                    value >= threshold_by_step[timestep - 1]
                    for value in host_margin
                )
            )
            if should_exit or timestep == limit:
                return (
                    logits,
                    prediction,
                    timestep,
                    observed_margins,
                )
        raise AssertionError("unreachable early-exit loop termination")

    def validate_replay_invariants(self) -> dict[str, Any]:
        counters = _runtime_counter_snapshot(self.snn)
        if counters != self._capture_counter_snapshot:
            raise RuntimeError(
                "Python runtime counters changed after step graph capture"
            )
        state_tensors = _native_runtime_tensors(self.snn)
        for index, module in enumerate(_active_capture_safe_neurons(self.snn)):
            state_tensors.extend(
                (
                    (f"python_stbif_final.{index}.voltage", module.v_state),
                    (f"python_stbif_final.{index}.tracer", module.t_state),
                )
            )
        if _tensor_signatures(state_tensors) != self._state_tensor_signatures:
            raise RuntimeError(
                "state/workspace tensor identity changed after step capture"
            )
        runtime = getattr(self.snn, "runtime", None)
        pending = getattr(runtime, "_native_stbif_pending", {})
        if pending:
            raise RuntimeError(
                "native ST-BIF pending cache is not empty after step replay"
            )
        return {
            "runtime_counters_unchanged": True,
            "state_tensor_identity_unchanged": True,
            "native_pending_cache_empty": True,
            "native_caches_sealed": bool(
                getattr(runtime, "_native_caches_sealed", False)
            ),
            "requests_observed_by_harness": self.request_replay_count,
            "steps_observed_by_harness": self.step_replay_count,
            "runtime_counter_semantics": self.contract.runtime_counter_semantics,
        }


class DeviceTailEarlyExitCUDAGraph:
    """S4.2 early exit driven by CUDA 12 device graph tail launches.

    The host launches graph T1 once.  Each graph ends in one fused top-2
    reduction that either records the exit timestep or tail-launches the next
    graph from the device.  The host performs one result copy and one
    synchronization after the complete device-side chain.
    """

    def __init__(
        self,
        *,
        snn: torch.nn.Module,
        graphs: list[Any],
        ingress_images: torch.Tensor,
        static_images: torch.Tensor,
        static_zero_images: torch.Tensor,
        logit_series: torch.Tensor,
        top_indices: torch.Tensor,
        margins: torch.Tensor,
        thresholds: torch.Tensor,
        min_timestep: torch.Tensor,
        max_timestep: torch.Tensor,
        exit_timestep: torch.Tensor,
        launch_error: torch.Tensor,
        next_graph_handles: torch.Tensor,
        host_thresholds: torch.Tensor,
        host_min_timestep: torch.Tensor,
        host_max_timestep: torch.Tensor,
        host_exit_timestep: torch.Tensor,
        host_launch_error: torch.Tensor,
        host_margins: torch.Tensor,
        contract: DeviceTailEarlyExitCaptureContract,
        capture_counter_snapshot: dict[str, Any],
        state_tensor_signatures: list[dict[str, Any]],
    ):
        self.snn = snn
        self.graphs = graphs
        self.ingress_images = ingress_images
        self.static_images = static_images
        self.static_zero_images = static_zero_images
        self.logit_series = logit_series
        self.top_indices = top_indices
        self.margins = margins
        self.thresholds = thresholds
        self.min_timestep = min_timestep
        self.max_timestep = max_timestep
        self.exit_timestep = exit_timestep
        self.launch_error = launch_error
        self.next_graph_handles = next_graph_handles
        self.host_thresholds = host_thresholds
        self.host_min_timestep = host_min_timestep
        self.host_max_timestep = host_max_timestep
        self.host_exit_timestep = host_exit_timestep
        self.host_launch_error = host_launch_error
        self.host_margins = host_margins
        self.contract = contract
        self._capture_counter_snapshot = capture_counter_snapshot
        self._state_tensor_signatures = state_tensor_signatures
        self._request_staged = False
        self._policy_cache: Optional[
            tuple[tuple[float, ...], int, int]
        ] = (
            (float("inf"),) * contract.horizon,
            1,
            contract.horizon,
        )
        self.request_replay_count = 0
        self.step_replay_count = 0

    @classmethod
    @torch.inference_mode()
    def capture(
        cls,
        snn: torch.nn.Module,
        example_images: torch.Tensor,
        horizon: int,
        *,
        warmup_requests: int = 3,
    ) -> "DeviceTailEarlyExitCUDAGraph":
        if not torch.cuda.is_available() or not example_images.is_cuda:
            raise ValueError("DeviceTailEarlyExitCUDAGraph requires CUDA")
        if not example_images.is_contiguous():
            raise ValueError(
                "DeviceTailEarlyExitCUDAGraph requires contiguous input"
            )
        if warmup_requests <= 0:
            raise ValueError("warmup_requests must be positive")
        _validate_horizon(snn, horizon)
        classes = _output_features(snn)
        if classes < 2:
            raise ValueError("top1-top2 margin requires at least two classes")

        from torch_extension.device_tail_graph import (
            load_device_tail_graph_extension,
        )

        extension = load_device_tail_graph_extension()
        ingress_images = example_images.detach().clone()
        static_images = torch.empty_like(ingress_images)
        static_zero_images = torch.zeros_like(ingress_images)
        output_shape = (example_images.shape[0], classes)
        logit_series = torch.empty(
            (horizon, *output_shape),
            device=example_images.device,
            dtype=example_images.dtype,
        )
        top_indices = torch.empty(
            (horizon, example_images.shape[0], 2),
            device=example_images.device,
            dtype=torch.int64,
        )
        margins = torch.empty(
            (horizon, example_images.shape[0]),
            device=example_images.device,
            dtype=example_images.dtype,
        )
        thresholds = torch.full(
            (horizon,),
            float("inf"),
            device=example_images.device,
            dtype=torch.float32,
        )
        min_timestep = torch.ones(
            (1,), device=example_images.device, dtype=torch.int32
        )
        max_timestep = torch.full(
            (1,),
            horizon,
            device=example_images.device,
            dtype=torch.int32,
        )
        device_status = torch.zeros(
            (2,), device=example_images.device, dtype=torch.int32
        )
        exit_timestep = device_status[:1]
        launch_error = device_status[1:]
        next_graph_handles = torch.zeros(
            (horizon,), device=example_images.device, dtype=torch.int64
        )
        host_thresholds = torch.empty(
            (horizon,), device="cpu", dtype=torch.float32, pin_memory=True
        )
        host_min_timestep = torch.empty(
            (1,), device="cpu", dtype=torch.int32, pin_memory=True
        )
        host_max_timestep = torch.empty_like(
            host_min_timestep, pin_memory=True
        )
        host_status = torch.empty(
            (2,), device="cpu", dtype=torch.int32, pin_memory=True
        )
        host_exit_timestep = host_status[:1]
        host_launch_error = host_status[1:]
        host_margins = torch.empty(
            tuple(margins.shape),
            device="cpu",
            dtype=margins.dtype,
            pin_memory=True,
        )

        fixed_horizon_forward(
            snn, ingress_images, static_zero_images, horizon
        )
        torch.cuda.synchronize(ingress_images.device)
        runtime = getattr(snn, "runtime", None)
        if runtime is not None and hasattr(runtime, "seal_native_caches"):
            runtime.seal_native_caches()
        adapter_contract = install_capture_safe_stbif_(snn)

        current_stream = torch.cuda.current_stream(ingress_images.device)
        warmup_stream = torch.cuda.Stream(device=ingress_images.device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(warmup_requests):
                static_images.copy_(ingress_images)
                snn.reset()
                for timestep in range(horizon):
                    if timestep == 0:
                        logit_series[0].copy_(
                            snn.forward_step(
                                static_images, static_zero_images, 0
                            )
                        )
                    else:
                        torch.add(
                            logit_series[timestep - 1],
                            snn.forward_step(
                                static_images,
                                static_zero_images,
                                timestep,
                            ),
                            out=logit_series[timestep],
                        )
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(ingress_images.device)

        native_inventory_before = _tensor_signatures(
            _native_runtime_tensors(snn)
        )
        counters_before = _runtime_counter_snapshot(snn)
        allocated_before = torch.cuda.memory_allocated(
            ingress_images.device
        )
        reserved_before = torch.cuda.memory_reserved(
            ingress_images.device
        )
        pool = torch.cuda.graph_pool_handle()
        graphs: list[Any] = []
        s73_head_accumulation = (
            getattr(runtime, "s73_head_accumulation", "disabled")
            if runtime is not None
            else "disabled"
        )
        s73_fused_logit_decision = s73_head_accumulation == "decision"
        s73_custom_head = s73_head_accumulation == "custom_gemv"
        capture_stream = torch.cuda.Stream(device=ingress_images.device)
        capture_stream.wait_stream(current_stream)
        capture_started = time.perf_counter_ns()
        with torch.cuda.stream(capture_stream):
            for timestep in range(horizon):
                graph = extension.DeviceLaunchGraph()
                graph.capture_begin(pool[0], pool[1], "global")
                if timestep == 0:
                    exit_timestep.zero_()
                    launch_error.zero_()
                    static_images.copy_(ingress_images)
                    snn.reset()
                    if s73_custom_head:
                        head_input = snn.forward_step(
                            static_images,
                            static_zero_images,
                            0,
                            return_head_input=True,
                        )
                    else:
                        delta_logits = snn.forward_step(
                            static_images, static_zero_images, 0
                        )
                else:
                    if s73_custom_head:
                        head_input = snn.forward_step(
                            static_images,
                            static_zero_images,
                            timestep,
                            return_head_input=True,
                        )
                    else:
                        delta_logits = snn.forward_step(
                            static_images,
                            static_zero_images,
                            timestep,
                        )
                if s73_custom_head:
                    previous_logits = (
                        logit_series[0]
                        if timestep == 0
                        else logit_series[timestep - 1]
                    )
                    extension.fused_head_gemv_accumulate_(
                        head_input,
                        snn.head.linear.weight,
                        snn.head.bias_for_timestep(timestep),
                        previous_logits,
                        logit_series[timestep],
                        timestep == 0,
                    )
                    extension.fused_margin_decision_(
                        logit_series[timestep],
                        margins[timestep],
                        top_indices[timestep],
                        thresholds,
                        min_timestep,
                        max_timestep,
                        exit_timestep,
                        launch_error,
                        next_graph_handles,
                        timestep + 1,
                    )
                elif s73_fused_logit_decision:
                    previous_logits = (
                        logit_series[0]
                        if timestep == 0
                        else logit_series[timestep - 1]
                    )
                    extension.fused_accumulate_margin_decision_(
                        delta_logits,
                        previous_logits,
                        logit_series[timestep],
                        margins[timestep],
                        top_indices[timestep],
                        thresholds,
                        min_timestep,
                        max_timestep,
                        exit_timestep,
                        launch_error,
                        next_graph_handles,
                        timestep + 1,
                        timestep == 0,
                    )
                else:
                    if timestep == 0:
                        logit_series[0].copy_(delta_logits)
                    else:
                        torch.add(
                            logit_series[timestep - 1],
                            delta_logits,
                            out=logit_series[timestep],
                        )
                    extension.fused_margin_decision_(
                        logit_series[timestep],
                        margins[timestep],
                        top_indices[timestep],
                        thresholds,
                        min_timestep,
                        max_timestep,
                        exit_timestep,
                        launch_error,
                        next_graph_handles,
                        timestep + 1,
                    )
                graph.capture_end()
                graphs.append(graph)
        current_stream.wait_stream(capture_stream)
        torch.cuda.synchronize(ingress_images.device)
        capture_wall_ms = (
            time.perf_counter_ns() - capture_started
        ) / 1e6
        allocated_after = torch.cuda.memory_allocated(
            ingress_images.device
        )
        reserved_after = torch.cuda.memory_reserved(
            ingress_images.device
        )

        handle_values = [
            graphs[timestep + 1].exec_handle()
            if timestep + 1 < horizon
            else 0
            for timestep in range(horizon)
        ]
        next_graph_handles.copy_(
            torch.tensor(
                handle_values,
                device=example_images.device,
                dtype=torch.int64,
            )
        )
        for graph in graphs:
            graph.upload()
        torch.cuda.synchronize(ingress_images.device)

        counters_after_capture = _runtime_counter_snapshot(snn)
        capture_delta = _numeric_counter_delta(
            counters_before, counters_after_capture
        )
        forbidden_delta = _forbidden_counter_delta(capture_delta)
        nonzero_forbidden = {
            name: value
            for name, value in forbidden_delta.items()
            if value != 0
        }
        if nonzero_forbidden:
            raise RuntimeError(
                "native allocation/cache miss occurred during device-tail "
                f"graph capture: {nonzero_forbidden}"
            )
        native_inventory_after = _tensor_signatures(
            _native_runtime_tensors(snn)
        )
        if native_inventory_after != native_inventory_before:
            raise RuntimeError(
                "native state/workspace identity changed during device-tail "
                "capture"
            )

        state_tensors = _native_runtime_tensors(snn)
        for index, module in enumerate(_active_capture_safe_neurons(snn)):
            state_tensors.extend(
                (
                    (f"python_stbif_final.{index}.voltage", module.v_state),
                    (f"python_stbif_final.{index}.tracer", module.t_state),
                )
            )
        state_signatures = _tensor_signatures(state_tensors)

        memory_before_setup_replay = torch.cuda.memory_allocated(
            ingress_images.device
        )
        graphs[0].replay_copy_synchronize(
            exit_timestep,
            host_exit_timestep,
            margins,
            host_margins,
            launch_error,
            host_launch_error,
        )
        if int(host_launch_error.item()) != 0:
            raise RuntimeError(
                "device graph tail-launch setup failed with CUDA error "
                f"{int(host_launch_error.item())}"
            )
        if int(host_exit_timestep.item()) != horizon:
            raise RuntimeError(
                "device graph setup replay stopped at T"
                f"{int(host_exit_timestep.item())}, expected T{horizon}"
            )
        setup_replay_allocated_delta = (
            torch.cuda.memory_allocated(ingress_images.device)
            - memory_before_setup_replay
        )
        if setup_replay_allocated_delta != 0:
            raise RuntimeError(
                "device-tail graph setup replay changed allocated bytes by "
                f"{setup_replay_allocated_delta}"
            )
        if _runtime_counter_snapshot(snn) != counters_after_capture:
            raise RuntimeError(
                "Python runtime counters changed during device-tail replay"
            )
        if _tensor_signatures(state_tensors) != state_signatures:
            raise RuntimeError(
                "state/workspace identity changed during device-tail replay"
            )

        node_type_counts: list[dict[str, int]] = []
        for graph in graphs:
            counts: dict[str, int] = {}
            for node_type in graph.node_types():
                counts[node_type] = counts.get(node_type, 0) + 1
            node_type_counts.append(counts)

        contract = DeviceTailEarlyExitCaptureContract(
            horizon=horizon,
            graph_count=len(graphs),
            input_shape=tuple(ingress_images.shape),
            input_stride=tuple(ingress_images.stride()),
            input_dtype=str(ingress_images.dtype),
            device=str(ingress_images.device),
            output_shape=output_shape,
            output_dtype=str(logit_series.dtype),
            warmup_requests=warmup_requests,
            confidence_metric="cumulative_logit_top1_minus_top2",
            exit_policy="batch_wide_all_margins_gte_threshold",
            capture_wall_ms=capture_wall_ms,
            graph_pool_allocated_bytes=max(
                0, allocated_after - allocated_before
            ),
            graph_pool_reserved_bytes=max(
                0, reserved_after - reserved_before
            ),
            setup_replay_allocated_bytes_delta=(
                setup_replay_allocated_delta
            ),
            captured_d2d_copies_per_request=1,
            maximum_confidence_reductions_per_request=horizon,
            maximum_device_tail_launches_per_request=horizon - 1,
            host_decision_syncs_per_request=0,
            final_d2h_copies_per_request=2,
            graph_node_type_counts=tuple(node_type_counts),
            native_caches_sealed=bool(
                getattr(runtime, "_native_caches_sealed", False)
            ),
            runtime_counter_semantics=(
                "capture_only_one_request_split_across_device_graphs; "
                "replay_frozen"
            ),
            capture_counter_delta=capture_delta,
            capture_forbidden_counter_delta=forbidden_delta,
            state_inventory=_inventory_contract(state_signatures),
            stbif=adapter_contract,
        )
        return cls(
            snn=snn,
            graphs=graphs,
            ingress_images=ingress_images,
            static_images=static_images,
            static_zero_images=static_zero_images,
            logit_series=logit_series,
            top_indices=top_indices,
            margins=margins,
            thresholds=thresholds,
            min_timestep=min_timestep,
            max_timestep=max_timestep,
            exit_timestep=exit_timestep,
            launch_error=launch_error,
            next_graph_handles=next_graph_handles,
            host_thresholds=host_thresholds,
            host_min_timestep=host_min_timestep,
            host_max_timestep=host_max_timestep,
            host_exit_timestep=host_exit_timestep,
            host_launch_error=host_launch_error,
            host_margins=host_margins,
            contract=contract,
            capture_counter_snapshot=counters_after_capture,
            state_tensor_signatures=state_signatures,
        )

    def validate_input(self, images: torch.Tensor) -> None:
        if tuple(images.shape) != self.contract.input_shape:
            raise ValueError(
                f"captured input shape is {self.contract.input_shape}, "
                f"got {tuple(images.shape)}"
            )
        if images.device != self.ingress_images.device:
            raise ValueError("staged input must share the captured CUDA device")
        if images.dtype != self.ingress_images.dtype:
            raise ValueError("staged input must share the captured dtype")
        if tuple(images.stride()) != self.contract.input_stride:
            raise ValueError(
                f"captured input stride is {self.contract.input_stride}, "
                f"got {tuple(images.stride())}"
            )

    @torch.inference_mode()
    def stage_input_(self, images: torch.Tensor) -> None:
        self.validate_input(images)
        self.ingress_images.copy_(images)
        self._request_staged = True

    def _configure_policy_(
        self,
        thresholds: float | list[float] | tuple[float, ...],
        min_timestep: int,
        max_timestep: int,
    ) -> None:
        if not 1 <= min_timestep <= max_timestep <= self.contract.horizon:
            raise ValueError(
                "require 1 <= min_timestep <= max_timestep <= horizon"
            )
        if isinstance(thresholds, (int, float)):
            threshold_values = (float(thresholds),) * self.contract.horizon
        else:
            provided = tuple(float(value) for value in thresholds)
            if len(provided) < max_timestep:
                raise ValueError(
                    f"need at least {max_timestep} thresholds, got "
                    f"{len(provided)}"
                )
            threshold_values = (
                provided[:max_timestep]
                + (float("inf"),)
                * (self.contract.horizon - max_timestep)
            )
        if any(value != value for value in threshold_values):
            raise ValueError("early-exit thresholds cannot contain NaN")
        policy = (threshold_values, min_timestep, max_timestep)
        if policy == self._policy_cache:
            return
        self.host_thresholds.copy_(torch.as_tensor(threshold_values))
        self.host_min_timestep.fill_(min_timestep)
        self.host_max_timestep.fill_(max_timestep)
        self.thresholds.copy_(self.host_thresholds, non_blocking=True)
        self.min_timestep.copy_(self.host_min_timestep, non_blocking=True)
        self.max_timestep.copy_(self.host_max_timestep, non_blocking=True)
        self._policy_cache = policy

    @torch.inference_mode()
    def replay_until(
        self,
        *,
        images: Optional[torch.Tensor] = None,
        thresholds: float | list[float] | tuple[float, ...] = float("inf"),
        min_timestep: int = 1,
        max_timestep: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, list[list[float]]]:
        if images is not None:
            self.stage_input_(images)
        elif not self._request_staged:
            raise RuntimeError("stage a new input before replay_until")
        limit = (
            self.contract.horizon
            if max_timestep is None
            else int(max_timestep)
        )
        self._configure_policy_(thresholds, min_timestep, limit)
        self.graphs[0].replay_copy_synchronize(
            self.exit_timestep,
            self.host_exit_timestep,
            self.margins,
            self.host_margins,
            self.launch_error,
            self.host_launch_error,
        )
        error = int(self.host_launch_error.item())
        if error != 0:
            raise RuntimeError(
                f"device graph tail launch failed with CUDA error {error}"
            )
        exit_timestep = int(self.host_exit_timestep.item())
        if not min_timestep <= exit_timestep <= limit:
            raise RuntimeError(
                f"device graph returned invalid exit T{exit_timestep}; "
                f"expected [{min_timestep}, {limit}]"
            )
        self._request_staged = False
        self.request_replay_count += 1
        self.step_replay_count += exit_timestep
        return (
            self.logit_series[exit_timestep - 1],
            self.top_indices[exit_timestep - 1, :, 0],
            exit_timestep,
            [
                [float(value) for value in row]
                for row in self.host_margins[:exit_timestep].tolist()
            ],
        )

    def validate_replay_invariants(self) -> dict[str, Any]:
        counters = _runtime_counter_snapshot(self.snn)
        if counters != self._capture_counter_snapshot:
            raise RuntimeError(
                "Python runtime counters changed after device-tail capture"
            )
        state_tensors = _native_runtime_tensors(self.snn)
        for index, module in enumerate(_active_capture_safe_neurons(self.snn)):
            state_tensors.extend(
                (
                    (f"python_stbif_final.{index}.voltage", module.v_state),
                    (f"python_stbif_final.{index}.tracer", module.t_state),
                )
            )
        if _tensor_signatures(state_tensors) != self._state_tensor_signatures:
            raise RuntimeError(
                "state/workspace identity changed after device-tail replay"
            )
        runtime = getattr(self.snn, "runtime", None)
        pending = getattr(runtime, "_native_stbif_pending", {})
        if pending:
            raise RuntimeError(
                "native ST-BIF pending cache is not empty after device-tail "
                "replay"
            )
        return {
            "runtime_counters_unchanged": True,
            "state_tensor_identity_unchanged": True,
            "native_pending_cache_empty": True,
            "native_caches_sealed": bool(
                getattr(runtime, "_native_caches_sealed", False)
            ),
            "requests_observed_by_harness": self.request_replay_count,
            "steps_observed_by_harness": self.step_replay_count,
            "runtime_counter_semantics": self.contract.runtime_counter_semantics,
        }


def qann_forward(
    qann: torch.nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the eager QANN request body used as the graph correctness oracle."""

    logits = qann(images)
    if logits.ndim != 2 or logits.shape[0] != images.shape[0]:
        raise ValueError(
            "QANN must return [batch, classes] logits; "
            f"got {tuple(logits.shape)} for batch {images.shape[0]}"
        )
    return logits, logits.argmax(dim=1)


def _qann_static_forward(
    qann: torch.nn.Module,
    ingress_images: torch.Tensor,
    execution_images: torch.Tensor,
    prediction: torch.Tensor,
) -> torch.Tensor:
    execution_images.copy_(ingress_images)
    logits = qann(execution_images)
    if logits.ndim != 2 or logits.shape[0] != execution_images.shape[0]:
        raise ValueError(
            "QANN must return [batch, classes] logits; "
            f"got {tuple(logits.shape)} for batch {execution_images.shape[0]}"
        )
    torch.argmax(logits, dim=1, out=prediction)
    return logits


class QANNCUDAGraph:
    """Stateless dense-QANN graph with the same ingress/readout timing boundary.

    Input population remains outside replay. Each replay contains exactly one
    device-to-device ingress copy, one full QANN forward, and device argmax.
    """

    def __init__(
        self,
        *,
        qann: torch.nn.Module,
        graph: torch.cuda.CUDAGraph,
        ingress_images: torch.Tensor,
        static_images: torch.Tensor,
        logits: torch.Tensor,
        prediction: torch.Tensor,
        contract: QANNCUDAGraphCaptureContract,
        model_tensor_signatures: list[dict[str, Any]],
    ):
        self.qann = qann
        self.graph = graph
        self.ingress_images = ingress_images
        self.static_images = static_images
        self.logits = logits
        self.prediction = prediction
        self.contract = contract
        self._model_tensor_signatures = model_tensor_signatures
        self.replay_count = 0

    @classmethod
    @torch.inference_mode()
    def capture(
        cls,
        qann: torch.nn.Module,
        example_images: torch.Tensor,
        *,
        warmup_requests: int = 3,
    ) -> "QANNCUDAGraph":
        if not torch.cuda.is_available() or not example_images.is_cuda:
            raise ValueError("QANNCUDAGraph requires a CUDA input")
        if not example_images.is_contiguous():
            raise ValueError("QANNCUDAGraph requires contiguous input")
        if warmup_requests <= 0:
            raise ValueError("warmup_requests must be positive")
        if qann.training:
            raise ValueError("QANNCUDAGraph requires an eval-mode model")

        ingress_images = example_images.detach().clone()
        static_images = torch.empty_like(ingress_images)
        prime_logits = qann(ingress_images)
        if prime_logits.ndim != 2 or prime_logits.shape[0] != ingress_images.shape[0]:
            raise ValueError(
                "QANN must return [batch, classes] logits; "
                f"got {tuple(prime_logits.shape)} for batch {ingress_images.shape[0]}"
            )
        output_shape = tuple(prime_logits.shape)
        output_dtype = str(prime_logits.dtype)
        prediction = torch.empty(
            (ingress_images.shape[0],),
            device=ingress_images.device,
            dtype=torch.int64,
        )
        del prime_logits
        torch.cuda.synchronize(ingress_images.device)

        current_stream = torch.cuda.current_stream(ingress_images.device)
        warmup_stream = torch.cuda.Stream(device=ingress_images.device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(warmup_requests):
                warmup_logits = _qann_static_forward(
                    qann, ingress_images, static_images, prediction
                )
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(ingress_images.device)
        del warmup_logits

        model_signatures = _tensor_signatures(_model_state_tensors(qann))
        allocated_before = torch.cuda.memory_allocated(ingress_images.device)
        reserved_before = torch.cuda.memory_reserved(ingress_images.device)
        graph = torch.cuda.CUDAGraph()
        capture_started = time.perf_counter_ns()
        with torch.cuda.graph(graph):
            logits = _qann_static_forward(
                qann, ingress_images, static_images, prediction
            )
        torch.cuda.synchronize(ingress_images.device)
        capture_wall_ms = (time.perf_counter_ns() - capture_started) / 1e6
        allocated_after = torch.cuda.memory_allocated(ingress_images.device)
        reserved_after = torch.cuda.memory_reserved(ingress_images.device)

        if _tensor_signatures(_model_state_tensors(qann)) != model_signatures:
            raise RuntimeError("QANN parameter/buffer identity changed during capture")
        if tuple(logits.shape) != output_shape or str(logits.dtype) != output_dtype:
            raise RuntimeError("QANN output contract changed during capture")

        memory_before_setup_replay = torch.cuda.memory_allocated(
            ingress_images.device
        )
        graph.replay()
        torch.cuda.synchronize(ingress_images.device)
        setup_replay_allocated_delta = (
            torch.cuda.memory_allocated(ingress_images.device)
            - memory_before_setup_replay
        )
        if setup_replay_allocated_delta != 0:
            raise RuntimeError(
                "QANN CUDA Graph setup replay changed allocated tensor bytes by "
                f"{setup_replay_allocated_delta}"
            )
        if _tensor_signatures(_model_state_tensors(qann)) != model_signatures:
            raise RuntimeError("QANN parameter/buffer identity changed during replay")

        contract = QANNCUDAGraphCaptureContract(
            input_shape=tuple(ingress_images.shape),
            input_stride=tuple(ingress_images.stride()),
            input_dtype=str(ingress_images.dtype),
            device=str(ingress_images.device),
            output_shape=tuple(logits.shape),
            output_dtype=str(logits.dtype),
            warmup_requests=warmup_requests,
            capture_wall_ms=capture_wall_ms,
            graph_pool_allocated_bytes=max(0, allocated_after - allocated_before),
            graph_pool_reserved_bytes=max(0, reserved_after - reserved_before),
            setup_replay_allocated_bytes_delta=setup_replay_allocated_delta,
            captured_d2d_copies_per_request=1,
            qann_forward_ops_per_request=1,
            device_argmax_ops_per_request=1,
            model_state_inventory=_inventory_contract(model_signatures),
        )
        return cls(
            qann=qann,
            graph=graph,
            ingress_images=ingress_images,
            static_images=static_images,
            logits=logits,
            prediction=prediction,
            contract=contract,
            model_tensor_signatures=model_signatures,
        )

    def validate_contract(self, images: Optional[torch.Tensor] = None) -> None:
        if images is None:
            return
        if tuple(images.shape) != self.contract.input_shape:
            raise ValueError(
                f"captured input shape is {self.contract.input_shape}, "
                f"got {tuple(images.shape)}"
            )
        if images.device != self.ingress_images.device:
            raise ValueError("staged input must share the captured CUDA device")
        if images.dtype != self.ingress_images.dtype:
            raise ValueError("staged input must share the captured dtype")
        if tuple(images.stride()) != self.contract.input_stride:
            raise ValueError(
                f"captured input stride is {self.contract.input_stride}, "
                f"got {tuple(images.stride())}"
            )

    @torch.inference_mode()
    def stage_input_(self, images: torch.Tensor) -> None:
        """Populate fixed-address ingress outside replay timing."""

        self.validate_contract(images)
        self.ingress_images.copy_(images)

    @torch.inference_mode()
    def poison_execution_input_(self, value: float = 23.0) -> None:
        self.static_images.fill_(value)

    @torch.inference_mode()
    def poison_outputs_(self) -> None:
        if self.logits.is_floating_point():
            self.logits.fill_(float("nan"))
        else:
            self.logits.fill_(17)
        self.prediction.fill_(-1)

    def replay(
        self, images: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Asynchronously replay; optional input staging remains outside graph."""

        self.validate_contract(images)
        if images is not None:
            self.ingress_images.copy_(images)
        self.graph.replay()
        self.replay_count += 1
        return self.logits, self.prediction

    def validate_replay_invariants(self) -> dict[str, Any]:
        signatures = _tensor_signatures(_model_state_tensors(self.qann))
        if signatures != self._model_tensor_signatures:
            raise RuntimeError("QANN parameter/buffer identity changed after capture")
        return {
            "model_tensor_identity_unchanged": True,
            "replays_observed_by_harness": self.replay_count,
            "model_training": bool(self.qann.training),
        }


__all__ = [
    "CUDAGraphCaptureContract",
    "FixedHorizonCUDAGraph",
    "GraphStateInventoryContract",
    "QANNCUDAGraph",
    "QANNCUDAGraphCaptureContract",
    "STBIFGraphAdapterContract",
    "fixed_horizon_forward",
    "install_capture_safe_stbif_",
    "qann_forward",
]
