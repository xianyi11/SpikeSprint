"""Inference-only fused ST-BIF producer with direct W5A2 fragment output.

The hot path is allocation-free when a :class:`STBIFPackWorkspace` is reused.
One producer kernel updates persistent normalized voltage/tracer state and
writes fragment-major P/N planes, with dense spike and fine occupancy as
optional outputs. A second optional launch reduces fine occupancy into the
coarse tile list because one coarse M128xK512 tile spans sixteen producer CTAs.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import torch


_HERE = Path(__file__).resolve().parent
_EXTENSION_NAME = "binary_neuron_stbif_pack_producer_v6"
OUTPUT_LAYOUTS = {"identity": 0, "heads_to_channels": 1}


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _packed_shape(input_shape: Tuple[int, ...], output_layout: str) -> Tuple[int, ...]:
    if output_layout == "identity":
        return input_shape
    if output_layout == "heads_to_channels":
        if len(input_shape) != 4:
            raise ValueError("heads_to_channels requires input shape [B,H,N,D]")
        batch, heads, tokens, head_dim = input_shape
        return (batch, tokens, heads * head_dim)
    raise ValueError(f"unsupported output_layout: {output_layout}")


@dataclass
class STBIFState:
    """Persistent floating voltage and floating/int8 spike-count tracer."""

    voltage: torch.Tensor
    tracer: torch.Tensor
    current_step: int = 0
    packed_state: torch.Tensor | None = None

    @classmethod
    def create(
        cls,
        input_like: torch.Tensor,
        *,
        initial_voltage: float = 0.5,
        tracer_dtype: torch.dtype | None = None,
        packed_state: bool = False,
    ) -> "STBIFState":
        _validate_input(input_like)
        if tracer_dtype is None:
            tracer_dtype = input_like.dtype
        if tracer_dtype not in (input_like.dtype, torch.int8):
            raise ValueError("ST-BIF tracer must match the input dtype or use int8")
        if packed_state:
            if input_like.dtype != torch.float16 or tracer_dtype != torch.int8:
                raise ValueError(
                    "packed ST-BIF state requires FP16 voltage and int8 tracer"
                )
            if initial_voltage != 0.5:
                raise ValueError("packed ST-BIF state requires voltage 0.5")
            return cls(
                voltage=torch.empty(
                    (1,), dtype=torch.float16, device=input_like.device
                ),
                tracer=torch.empty(
                    (1,), dtype=torch.int8, device=input_like.device
                ),
                packed_state=torch.full(
                    tuple(input_like.shape),
                    0x3800,
                    dtype=torch.int32,
                    device=input_like.device,
                ),
            )
        return cls(
            voltage=torch.full(
                tuple(input_like.shape),
                float(initial_voltage),
                dtype=input_like.dtype,
                device=input_like.device,
            ),
            tracer=torch.zeros(
                tuple(input_like.shape),
                dtype=tracer_dtype,
                device=input_like.device,
            ),
            packed_state=torch.empty(
                (1,), dtype=torch.int32, device=input_like.device
            ),
        )

    def reset_(self, *, initial_voltage: float = 0.5, eager: bool = False) -> None:
        if initial_voltage != 0.5:
            raise ValueError("the fused inference reset contract requires voltage 0.5")
        if eager:
            if self.packed_state is not None and self.packed_state.numel() > 1:
                self.packed_state.fill_(0x3800)
            else:
                self.voltage.fill_(float(initial_voltage))
                self.tracer.zero_()
        self.current_step = 0


@dataclass(frozen=True)
class PackedSTBIFA2:
    """One complete A2 frame in downstream W5A2 fragment-major layout."""

    positive: torch.Tensor
    negative: torch.Tensor
    coarse_flags: torch.Tensor
    fine_flags: torch.Tensor
    positive_fine_flags: torch.Tensor
    negative_fine_flags: torch.Tensor
    tile_list: torch.Tensor
    tile_count: torch.Tensor
    input_shape: Tuple[int, ...]
    rows: int
    in_features: int
    padded_rows: int
    padded_in_features: int
    activation_scale: float

    @property
    def device(self) -> torch.device:
        return self.positive.device

    @property
    def packed_bytes(self) -> int:
        tensors = (
            self.positive,
            self.negative,
            self.coarse_flags,
            self.fine_flags,
            self.positive_fine_flags,
            self.negative_fine_flags,
            self.tile_list,
            self.tile_count,
        )
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def to_native_packed_a2(self):
        """Create the native W4/W5 consumer descriptor without copying storage."""

        from .native_bgemm import PackedA2

        return PackedA2(
            positive=self.positive,
            negative=self.negative,
            coarse_flags=self.coarse_flags,
            fine_flags=self.fine_flags,
            positive_fine_flags=self.positive_fine_flags,
            negative_fine_flags=self.negative_fine_flags,
            tile_list=self.tile_list,
            tile_count=self.tile_count,
            input_shape=self.input_shape,
            rows=self.rows,
            in_features=self.in_features,
            padded_rows=self.padded_rows,
            padded_in_features=self.padded_in_features,
            activation_scale=self.activation_scale,
        )


@dataclass
class STBIFPackWorkspace:
    """Preallocated output buffers for one fixed input shape."""

    spike: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    coarse_flags: torch.Tensor
    fine_flags: torch.Tensor
    positive_fine_flags: torch.Tensor
    negative_fine_flags: torch.Tensor
    tile_list: torch.Tensor
    tile_count: torch.Tensor
    input_shape: Tuple[int, ...]
    packed_shape: Tuple[int, ...]
    output_layout: str

    @classmethod
    def create(
        cls, input_like: torch.Tensor, *, output_layout: str = "identity"
    ) -> "STBIFPackWorkspace":
        _validate_input(input_like)
        input_shape = tuple(map(int, input_like.shape))
        packed_shape = _packed_shape(input_shape, output_layout)
        columns = packed_shape[-1]
        rows = input_like.numel() // columns
        padded_rows = _round_up(rows, 128)
        padded_columns = _round_up(columns, 512)
        coarse_shape = (padded_rows // 128, padded_columns // 512)
        fine_shape = (padded_rows // 16, padded_columns // 256)
        int_options = {"dtype": torch.int32, "device": input_like.device}
        byte_options = {"dtype": torch.uint8, "device": input_like.device}
        return cls(
            spike=torch.empty(
                input_shape, dtype=input_like.dtype, device=input_like.device
            ),
            positive=torch.empty(
                padded_rows * (padded_columns // 32), **int_options
            ),
            negative=torch.empty(
                padded_rows * (padded_columns // 32), **int_options
            ),
            coarse_flags=torch.empty(coarse_shape, **byte_options),
            fine_flags=torch.empty(fine_shape, **byte_options),
            positive_fine_flags=torch.empty(fine_shape, **byte_options),
            negative_fine_flags=torch.empty(fine_shape, **byte_options),
            tile_list=torch.empty(coarse_shape, **int_options),
            tile_count=torch.empty(coarse_shape[0], **int_options),
            input_shape=input_shape,
            packed_shape=packed_shape,
            output_layout=output_layout,
        )

    def packed(self, activation_scale: float) -> PackedSTBIFA2:
        columns = self.packed_shape[-1]
        rows = self.spike.numel() // columns
        return PackedSTBIFA2(
            positive=self.positive,
            negative=self.negative,
            coarse_flags=self.coarse_flags,
            fine_flags=self.fine_flags,
            positive_fine_flags=self.positive_fine_flags,
            negative_fine_flags=self.negative_fine_flags,
            tile_list=self.tile_list,
            tile_count=self.tile_count,
            input_shape=self.packed_shape,
            rows=rows,
            in_features=columns,
            padded_rows=_round_up(rows, 128),
            padded_in_features=_round_up(columns, 512),
            activation_scale=float(activation_scale),
        )


@dataclass(frozen=True)
class STBIFStepResult:
    spike: torch.Tensor
    packed: PackedSTBIFA2


@dataclass(frozen=True)
class BiasChannelContract:
    modules: int
    elements: int
    nonzero: int
    max_abs: float

    @property
    def valid(self) -> bool:
        return self.nonzero == 0


@functools.lru_cache(maxsize=1)
def load_stbif_pack_extension(*, verbose: bool | None = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fused ST-BIF producer")
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name=_EXTENSION_NAME,
        sources=[
            str(_HERE / "stbif_pack.cpp"),
            str(_HERE / "stbif_pack_kernel.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def _validate_input(input_delta: torch.Tensor) -> None:
    if input_delta.ndim < 2 or input_delta.shape[-1] <= 0:
        raise ValueError(
            f"input_delta must have rank >=2 and nonzero K, got {tuple(input_delta.shape)}"
        )
    if input_delta.dtype not in (torch.float32, torch.float16):
        raise TypeError(
            f"input_delta must be float32 or float16, got {input_delta.dtype}"
        )
    if not input_delta.is_cuda:
        raise ValueError("input_delta must be CUDA")


def _validate_state_and_workspace(
    input_delta: torch.Tensor,
    state: STBIFState,
    workspace: STBIFPackWorkspace,
) -> None:
    if not isinstance(state, STBIFState):
        raise TypeError(f"state must be STBIFState, got {type(state).__name__}")
    if not isinstance(workspace, STBIFPackWorkspace):
        raise TypeError(
            f"workspace must be STBIFPackWorkspace, got {type(workspace).__name__}"
        )
    shape = tuple(map(int, input_delta.shape))
    if tuple(state.voltage.shape) != shape or tuple(state.tracer.shape) != shape:
        raise ValueError("state shape does not match input_delta")
    if workspace.input_shape != shape:
        raise ValueError("workspace shape does not match input_delta")
    expected_dtypes = {
        "voltage": input_delta.dtype,
        "tracer": (
            torch.int8 if input_delta.dtype == torch.float16 else torch.float32
        ),
        "spike": input_delta.dtype,
    }
    for name, tensor in (
        ("voltage", state.voltage),
        ("tracer", state.tracer),
        ("spike", workspace.spike),
    ):
        expected_dtype = expected_dtypes[name]
        if (
            tensor.dtype != expected_dtype
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != input_delta.device
        ):
            dtype_name = str(expected_dtype).removeprefix("torch.")
            raise TypeError(
                f"{name} must be contiguous CUDA {dtype_name} "
                "on the input device"
            )


def stbif_pack_step(
    input_delta: torch.Tensor,
    state: STBIFState,
    *,
    threshold: float,
    qmin: int,
    qmax: int,
    workspace: STBIFPackWorkspace | None = None,
    emit_dense: bool = True,
    emit_fine: bool = True,
    build_coarse: bool = True,
) -> STBIFStepResult:
    """Advance one exact A2 ST-BIF step and directly emit packed P/N.

    ``voltage`` is normalized by ``threshold``, matching the existing SS
    module. The dense output remains threshold-scaled. Negative correction is
    always retained, including for asymmetric ``qmin=0`` quantizers.
    """

    _validate_input(input_delta)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not isinstance(qmin, int) or not isinstance(qmax, int):
        raise TypeError("qmin and qmax must be Python integers")
    if qmin > 0 or qmax < 0 or qmin > qmax:
        raise ValueError("qmin/qmax must straddle zero")
    if build_coarse and not emit_fine:
        raise ValueError("build_coarse requires emit_fine=True")
    if workspace is None:
        workspace = STBIFPackWorkspace.create(input_delta)
    _validate_state_and_workspace(input_delta, state, workspace)
    load_stbif_pack_extension().step_out(
        input_delta,
        state.voltage,
        state.tracer,
        workspace.spike,
        workspace.positive,
        workspace.negative,
        workspace.coarse_flags,
        workspace.fine_flags,
        workspace.positive_fine_flags,
        workspace.negative_fine_flags,
        workspace.tile_list,
        workspace.tile_count,
        float(threshold),
        qmin,
        qmax,
        OUTPUT_LAYOUTS[workspace.output_layout],
        state.current_step == 0,
        bool(emit_dense),
        bool(emit_fine),
        bool(build_coarse),
    )
    state.current_step += 1
    return STBIFStepResult(
        spike=workspace.spike,
        packed=workspace.packed(float(threshold)),
    )


def inspect_zero_bias_channel_contract(
    modules: torch.nn.Module | Iterable[tuple[str, torch.nn.Module]],
) -> BiasChannelContract:
    """Synchronously inspect the inference contract excluded from this kernel."""

    named_modules = modules.named_modules() if isinstance(modules, torch.nn.Module) else modules
    module_count = 0
    elements = 0
    nonzero = 0
    max_abs = 0.0
    for _name, module in named_modules:
        bias_channel = getattr(module, "bias_channel", None)
        if not torch.is_tensor(bias_channel):
            continue
        detached = bias_channel.detach()
        module_count += 1
        elements += detached.numel()
        nonzero += int(torch.count_nonzero(detached).item())
        if detached.numel():
            max_abs = max(max_abs, float(detached.abs().max().item()))
    return BiasChannelContract(
        modules=module_count,
        elements=elements,
        nonzero=nonzero,
        max_abs=max_abs,
    )


def assert_zero_bias_channel_contract(model: torch.nn.Module) -> BiasChannelContract:
    contract = inspect_zero_bias_channel_contract(model)
    if not contract.valid:
        raise ValueError(
            "fused ST-BIF producer requires zero bias_channel; "
            f"observed {contract.nonzero}/{contract.elements} nonzero values"
        )
    return contract
