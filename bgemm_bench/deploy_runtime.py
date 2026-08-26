"""Deploy backends for the QANN/SNN latency-accuracy frontier.

The sparse path performs real sparse arithmetic through PyTorch's sparse
operators.  The bit-pack path intentionally remains a semantic reference: it
packs ternary spikes into positive/negative int32 bit planes and unpacks them
before arithmetic.  It therefore measures pack transport overhead, not a
native packed Tensor Core kernel.  ``metadata`` makes that distinction
machine-readable so benchmark results cannot silently claim packed compute.
An explicitly selected ``native_w4a2`` or ``native_w5a2`` backend dispatches
quantized block Linears to the CUDA Tensor Core extension without falling back
on failure.
``native_w5a1`` remains an accepted compatibility spelling for old artifacts.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from math import prod
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


BITPACK_WORD_BITS = 32
NATIVE_AW_SPARSE_POLICIES = ("always", "never", "profiled_t7_t8")
NATIVE_AA_MODES = ("disabled", "cumulative", "incremental", "imma")
NATIVE_FC2_EXACT_SPARSE_T4_ALLOWLIST = (0, 1, 2, 6, 7, 9, 10, 11)


_NATIVE_STBIF_PRODUCER_TO_CONSUMER = (
    (".norm1.1", ".attn.qkv", "identity"),
    (".attn.after_attn_quan", ".attn.proj", "heads_to_channels"),
    (".norm2.1", ".mlp.fc1", "identity"),
    (".mlp.act.1", ".mlp.fc2.0", "identity"),
)


def native_stbif_consumer(name: str) -> Optional[Tuple[str, str]]:
    """Return the unique AW consumer and output layout for a quantizer."""

    for producer_suffix, consumer_suffix, output_layout in (
        _NATIVE_STBIF_PRODUCER_TO_CONSUMER
    ):
        if name.endswith(producer_suffix):
            return (
                name[: -len(producer_suffix)] + consumer_suffix,
                output_layout,
            )
    return None


def native_stbif_producer(name: str) -> Optional[str]:
    """Return the producer required by a mapped AW consumer."""

    for producer_suffix, consumer_suffix, _output_layout in (
        _NATIVE_STBIF_PRODUCER_TO_CONSUMER
    ):
        if name.endswith(consumer_suffix):
            return name[: -len(consumer_suffix)] + producer_suffix
    return None


def select_native_aw_sparse(
    policy: str, name: str, timestep: Optional[int]
) -> bool:
    """Select exact-zero AW tile skipping without synchronizing on activity."""

    if policy not in NATIVE_AW_SPARSE_POLICIES:
        choices = ", ".join(NATIVE_AW_SPARSE_POLICIES)
        raise ValueError(f"unknown native AW sparse policy {policy!r}; expected {choices}")
    if policy == "always":
        return True
    if policy == "never":
        return False
    # DeltaLinear timesteps are zero-based. The retained profile first shows a
    # potentially useful coarse-tile fraction at user-facing timesteps 7 and 8.
    return timestep is not None and timestep >= 6 and not name.endswith("head")


@dataclass(frozen=True)
class DeployVariantSpec:
    """One point or curve in the deploy ablation matrix."""

    name: str
    label: str
    kind: str
    sparsity: bool
    bitpack: bool
    backend: str
    native_packed_compute: bool
    release_eligible: bool

    @property
    def use_sparsity(self) -> bool:
        return self.sparsity

    @property
    def uses_sparsity(self) -> bool:
        return self.sparsity

    @property
    def use_bitpack(self) -> bool:
        return self.bitpack

    @property
    def uses_bitpack(self) -> bool:
        return self.bitpack

    @property
    def point_kind(self) -> str:
        return self.kind

    def to_dict(self) -> dict:
        return asdict(self)


# Dict insertion order is the canonical plot/benchmark order.
VARIANT_SPECS: Mapping[str, DeployVariantSpec] = {
    "qann_dense": DeployVariantSpec(
        name="qann_dense",
        label="QANN dense (no bit-pack)",
        kind="point",
        sparsity=False,
        bitpack=False,
        backend="dense_pytorch_w5_dequant_reference",
        native_packed_compute=False,
        release_eligible=True,
    ),
    "snn_dense": DeployVariantSpec(
        name="snn_dense",
        label="SNN dense",
        kind="curve",
        sparsity=False,
        bitpack=False,
        backend="dense_pytorch_delta_reference",
        native_packed_compute=False,
        release_eligible=True,
    ),
    "snn_sparse": DeployVariantSpec(
        name="snn_sparse",
        label="SNN + sparsity",
        kind="curve",
        sparsity=True,
        bitpack=False,
        backend="torch_sparse_csr_linear_and_blockdiag_attention",
        native_packed_compute=False,
        release_eligible=False,
    ),
    "snn_bitpack": DeployVariantSpec(
        name="snn_bitpack",
        label="SNN + bit-pack",
        kind="curve",
        sparsity=False,
        bitpack=True,
        backend="int32_pn_transport_then_dense_pytorch",
        native_packed_compute=False,
        release_eligible=False,
    ),
    "snn_sparse_bitpack": DeployVariantSpec(
        name="snn_sparse_bitpack",
        label="SNN + sparsity + bit-pack",
        kind="curve",
        sparsity=True,
        bitpack=True,
        backend="int32_pn_transport_then_torch_sparse_blockdiag_csr",
        native_packed_compute=False,
        release_eligible=False,
    ),
}

DEPLOY_VARIANTS = VARIANT_SPECS
QANN_VARIANT_NAME = "qann_dense"
SNN_VARIANT_NAMES: Tuple[str, ...] = tuple(
    name for name, spec in VARIANT_SPECS.items() if spec.kind == "curve"
)


def get_variant_spec(name: str) -> DeployVariantSpec:
    try:
        return VARIANT_SPECS[name]
    except KeyError as error:
        choices = ", ".join(VARIANT_SPECS)
        raise ValueError(f"unknown deploy variant {name!r}; expected one of {choices}") from error


@dataclass(frozen=True)
class PackedTernary:
    """Positive/negative bit planes for a tensor of ternary spikes."""

    positive: torch.Tensor
    negative: torch.Tensor
    original_shape: Tuple[int, ...]
    scale: torch.Tensor
    dtype: torch.dtype

    @property
    def original_last_dim(self) -> int:
        return self.original_shape[-1]

    @property
    def words_per_row(self) -> int:
        return self.positive.shape[-1]


def _scalar_scale(
    threshold: Union[float, torch.Tensor], reference: torch.Tensor
) -> torch.Tensor:
    scale = torch.as_tensor(
        threshold,
        device=reference.device,
        dtype=reference.dtype,
    )
    if scale.numel() != 1:
        raise ValueError("ternary bit-pack threshold must contain exactly one value")
    return scale.reshape(())


def pack_ternary(
    spikes: torch.Tensor, threshold: Union[float, torch.Tensor]
) -> PackedTernary:
    """Pack the sign of fixed-magnitude ternary spikes into two int32 planes.

    The final tensor dimension is packed in little-endian bit order.  Positive
    and negative planes allow exact representation of ``{-threshold, 0,
    +threshold}`` without conflating zero and either sign.
    """

    if spikes.ndim == 0:
        raise ValueError("ternary bit-pack requires at least one tensor dimension")
    scale = _scalar_scale(threshold, spikes)
    last_dim = spikes.shape[-1]
    words = (last_dim + BITPACK_WORD_BITS - 1) // BITPACK_WORD_BITS
    padded_last_dim = words * BITPACK_WORD_BITS
    if padded_last_dim != last_dim:
        spikes = F.pad(spikes, (0, padded_last_dim - last_dim))

    word_shape = (*spikes.shape[:-1], words, BITPACK_WORD_BITS)
    positive_bits = (spikes > 0).reshape(word_shape).to(torch.int64)
    negative_bits = (spikes < 0).reshape(word_shape).to(torch.int64)
    shifts = torch.arange(
        BITPACK_WORD_BITS, device=spikes.device, dtype=torch.int64
    )
    positive = torch.sum(positive_bits << shifts, dim=-1).to(torch.int32)
    negative = torch.sum(negative_bits << shifts, dim=-1).to(torch.int32)
    return PackedTernary(
        positive=positive,
        negative=negative,
        original_shape=tuple(spikes.shape[:-1]) + (last_dim,),
        scale=scale,
        dtype=spikes.dtype,
    )


def _unpack_plane(words: torch.Tensor, last_dim: int) -> torch.Tensor:
    shifts = torch.arange(
        BITPACK_WORD_BITS, device=words.device, dtype=torch.int64
    )
    # Conversion to int64 sign-extends bit 31.  Masking after the shift still
    # recovers every bit of the original two's-complement int32 word.
    bits = torch.bitwise_and(
        torch.bitwise_right_shift(words.to(torch.int64).unsqueeze(-1), shifts),
        1,
    )
    return bits.flatten(start_dim=-2)[..., :last_dim]


def unpack_ternary(packed: PackedTernary) -> torch.Tensor:
    """Reconstruct a ternary tensor from positive/negative int32 planes."""

    if packed.positive.dtype != torch.int32 or packed.negative.dtype != torch.int32:
        raise TypeError("packed ternary planes must use torch.int32")
    if packed.positive.shape != packed.negative.shape:
        raise ValueError("positive and negative packed planes must have equal shapes")
    positive = _unpack_plane(packed.positive, packed.original_last_dim)
    negative = _unpack_plane(packed.negative, packed.original_last_dim)
    signs = positive - negative
    output = signs.to(packed.dtype) * packed.scale.to(packed.dtype)
    return output.reshape(packed.original_shape)


def ternary_roundtrip(
    spikes: torch.Tensor, threshold: Union[float, torch.Tensor]
) -> torch.Tensor:
    """Pack then unpack ternary spikes, including both operations in timing."""

    return unpack_ternary(pack_ternary(spikes, threshold))


def _flatten_batched_matrices(
    left: torch.Tensor, right: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    if left.ndim < 2 or right.ndim < 2:
        raise ValueError("matrix operands must have at least two dimensions")
    if left.shape[:-2] != right.shape[:-2]:
        raise ValueError("batched sparse operands must have identical batch dimensions")
    if left.shape[-1] != right.shape[-2]:
        raise ValueError("incompatible sparse matrix multiplication dimensions")
    batch_shape = tuple(left.shape[:-2])
    batch = prod(batch_shape) if batch_shape else 1
    return (
        left.reshape(batch, left.shape[-2], left.shape[-1]),
        right.reshape(batch, right.shape[-2], right.shape[-1]),
        batch_shape,
    )


def _sparse_left_bmm(
    left: torch.Tensor,
    right: torch.Tensor,
    record_activity: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Compute sparse(left) @ right for arbitrary matching batch dimensions."""

    left_3d, right_3d, batch_shape = _flatten_batched_matrices(left, right)
    if left_3d.device.type == "cuda":
        # PyTorch 2.5's CUDA batched COO bmm proved unstable over repeated T=8
        # sequences. Encode the batch as one 2-D block-diagonal CSR instead:
        # every logical matrix keeps its own K-column block, while a single
        # sparse.mm replaces hundreds of per-batch/head Python launches.
        sparse_left = left_3d.to_sparse().coalesce()
        batch_indices, row_indices, column_indices = sparse_left.indices()
        block_rows = batch_indices * left_3d.shape[1] + row_indices
        block_columns = batch_indices * left_3d.shape[2] + column_indices
        block_sparse = torch.sparse_coo_tensor(
            torch.stack((block_rows, block_columns)),
            sparse_left.values(),
            size=(
                left_3d.shape[0] * left_3d.shape[1],
                left_3d.shape[0] * left_3d.shape[2],
            ),
            device=left_3d.device,
            dtype=left_3d.dtype,
            is_coalesced=True,
        ).to_sparse_csr()
        stored_nonzeros = block_sparse.values().numel()
        output = torch.sparse.mm(
            block_sparse,
            right_3d.reshape(
                left_3d.shape[0] * right_3d.shape[1], right_3d.shape[2]
            ),
        ).reshape(left_3d.shape[0], left_3d.shape[1], right_3d.shape[2])
    else:
        sparse_left = left_3d.to_sparse().coalesce()
        stored_nonzeros = sparse_left.values().numel()
        output = torch.bmm(sparse_left, right_3d)
    if record_activity is not None:
        record_activity(left_3d.numel(), stored_nonzeros)
    return output.reshape(*batch_shape, left.shape[-2], right.shape[-1])


def _sparse_right_bmm(
    left: torch.Tensor,
    right: torch.Tensor,
    record_activity: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Compute left @ sparse(right) via a transposed sparse-left product."""

    output_t = _sparse_left_bmm(
        right.transpose(-2, -1),
        left.transpose(-2, -1),
        record_activity=record_activity,
    )
    return output_t.transpose(-2, -1)


class DeployRuntime:
    """Dispatch model hooks to one deploy ablation backend.

    ``counters`` contain Python integers/dicts only and can be written directly
    to JSON.  They prove that a requested benchmark actually exercised sparse
    conversion/arithmetic and/or P/N bit packing.
    """

    BITPACK_BACKENDS = (
        "transport",
        "native_w4a2",
        "native_w5a2",
        "native_w5a1",
    )
    NATIVE_BITPACK_BACKENDS = ("native_w4a2", "native_w5a2")

    def __init__(
        self,
        variant_name: Union[str, DeployVariantSpec],
        bitpack_backend: str = "transport",
        validate_native_inputs: bool = False,
        collect_native_sparse_stats: bool = False,
        native_aw_sparse_policy: str = "always",
        native_aa_mode: str = "disabled",
        native_stbif_pack: bool = False,
        native_dyht_stbif: Optional[bool] = None,
        native_aa_output_pack: bool = False,
        native_w4_fc1_stbif: bool = False,
        native_qkv_stbif: bool = False,
        native_w4_proj_residual_dyht_stbif: bool = False,
        native_fc2_exact_sparse_t4: bool = False,
    ):
        self.spec = (
            get_variant_spec(variant_name)
            if isinstance(variant_name, str)
            else variant_name
        )
        if self.spec.name not in VARIANT_SPECS:
            raise ValueError(f"unregistered deploy variant {self.spec.name!r}")
        if bitpack_backend not in self.BITPACK_BACKENDS:
            choices = ", ".join(self.BITPACK_BACKENDS)
            raise ValueError(
                f"unknown bit-pack backend {bitpack_backend!r}; expected {choices}"
            )
        requested_bitpack_backend = bitpack_backend
        if bitpack_backend == "native_w5a1":
            bitpack_backend = "native_w5a2"
        if bitpack_backend in self.NATIVE_BITPACK_BACKENDS and not self.spec.bitpack:
            raise ValueError(
                f"{bitpack_backend} can only be selected for a bit-pack deploy variant"
            )
        if collect_native_sparse_stats and not (
            bitpack_backend in self.NATIVE_BITPACK_BACKENDS and self.spec.sparsity
        ):
            raise ValueError(
                "native sparse stats require a sparse bit-pack variant with "
                "a native W4A2/W5A2 backend"
            )
        if native_aw_sparse_policy not in NATIVE_AW_SPARSE_POLICIES:
            choices = ", ".join(NATIVE_AW_SPARSE_POLICIES)
            raise ValueError(
                "unknown native AW sparse policy "
                f"{native_aw_sparse_policy!r}; expected {choices}"
            )
        if native_aa_mode not in NATIVE_AA_MODES:
            choices = ", ".join(NATIVE_AA_MODES)
            raise ValueError(
                f"unknown native AA mode {native_aa_mode!r}; expected {choices}"
            )
        if native_stbif_pack and not (
            self.spec.bitpack and bitpack_backend in self.NATIVE_BITPACK_BACKENDS
        ):
            raise ValueError(
                "native_stbif_pack requires a bit-pack variant with native W4A2/W5A2"
            )
        if native_dyht_stbif is None:
            native_dyht_stbif = False
        if native_dyht_stbif and not native_stbif_pack:
            raise ValueError(
                "native_dyht_stbif requires native_stbif_pack"
            )
        if native_qkv_stbif and native_aa_mode == "disabled":
            raise ValueError("native_qkv_stbif requires native AA to be enabled")
        if native_aa_output_pack and not (
            native_aa_mode == "imma"
            and native_stbif_pack
            and native_qkv_stbif
        ):
            raise ValueError(
                "native_aa_output_pack requires IMMA AA, native_stbif_pack, "
                "and native_qkv_stbif"
            )
        if native_w4_fc1_stbif and not (
            bitpack_backend == "native_w4a2" and native_stbif_pack
        ):
            raise ValueError(
                "native_w4_fc1_stbif requires native_w4a2 and "
                "native_stbif_pack"
            )
        if native_w4_proj_residual_dyht_stbif and not (
            bitpack_backend == "native_w4a2" and native_stbif_pack
        ):
            raise ValueError(
                "native_w4_proj_residual_dyht_stbif requires native_w4a2 "
                "and native_stbif_pack"
            )
        if native_fc2_exact_sparse_t4 and not (
            self.spec.name == "snn_sparse_bitpack"
            and bitpack_backend == "native_w4a2"
            and native_stbif_pack
        ):
            raise ValueError(
                "native_fc2_exact_sparse_t4 requires snn_sparse_bitpack, "
                "native_w4a2, and native_stbif_pack"
            )
        self.variant_name = self.spec.name
        self.bitpack_backend = bitpack_backend
        self.native_weight_bits = (
            4
            if bitpack_backend == "native_w4a2"
            else (5 if bitpack_backend == "native_w5a2" else None)
        )
        self.requested_bitpack_backend = requested_bitpack_backend
        self.validate_native_inputs = bool(validate_native_inputs)
        self.collect_native_sparse_stats = bool(collect_native_sparse_stats)
        self.native_aw_sparse_policy = native_aw_sparse_policy
        self.native_aa_mode = native_aa_mode
        self.native_stbif_pack = bool(native_stbif_pack)
        self.native_dyht_stbif = bool(native_dyht_stbif)
        self.native_aa_output_pack = bool(native_aa_output_pack)
        self.native_w4_fc1_stbif = bool(native_w4_fc1_stbif)
        self.native_w4_proj_residual_dyht_stbif = bool(
            native_w4_proj_residual_dyht_stbif
        )
        self.native_fc2_exact_sparse_t4 = bool(
            native_fc2_exact_sparse_t4
        )
        self.native_qkv_stbif = bool(native_qkv_stbif)
        self.snn_opt_variant = os.environ.get(
            "BGEMM_SNN_OPT_VARIANT", "S1"
        ).upper()
        s10_vec4_value = os.environ.get("BGEMM_S10_FUSED_STBIF_VEC4", "0")
        s10_qkv_tail_value = os.environ.get("BGEMM_S10_QKV_TAIL", "0")
        s10_3_aa_int4_value = os.environ.get("BGEMM_S10_3_AA_INT4", "0")
        s10_4_aa_compact_value = os.environ.get("BGEMM_S10_4_AA_COMPACT", "0")
        s11_2_aa_m32_value = os.environ.get("BGEMM_S11_2_AA_M32", "0")
        s12_fc1_value = os.environ.get(
            "BGEMM_S12_FC1_T1_POSITIVE_ONLY", "0"
        )
        s12_fc2_value = os.environ.get("BGEMM_S12_FC2_T1_W4A1", "0")
        s12_1_fc2_tile = os.environ.get("BGEMM_S12_1_FC2_TILE", "0").upper()
        if s10_vec4_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S10_FUSED_STBIF_VEC4 must be 0 or 1, "
                f"got {s10_vec4_value!r}"
            )
        if s10_qkv_tail_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S10_QKV_TAIL must be 0 or 1, "
                f"got {s10_qkv_tail_value!r}"
            )
        if s10_3_aa_int4_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S10_3_AA_INT4 must be 0 or 1, "
                f"got {s10_3_aa_int4_value!r}"
            )
        if s10_4_aa_compact_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S10_4_AA_COMPACT must be 0 or 1, "
                f"got {s10_4_aa_compact_value!r}"
            )
        if s11_2_aa_m32_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S11_2_AA_M32 must be 0 or 1, "
                f"got {s11_2_aa_m32_value!r}"
            )
        for name, value in (
            ("BGEMM_S12_FC1_T1_POSITIVE_ONLY", s12_fc1_value),
            ("BGEMM_S12_FC2_T1_W4A1", s12_fc2_value),
        ):
            if value not in {"0", "1"}:
                raise ValueError(f"{name} must be 0 or 1, got {value!r}")
        if s12_fc1_value != s12_fc2_value:
            raise ValueError(
                "BGEMM_S12_FC1_T1_POSITIVE_ONLY and "
                "BGEMM_S12_FC2_T1_W4A1 must be enabled or disabled together"
            )
        if s12_1_fc2_tile not in {"0", "M32N64", "M32N32"}:
            raise ValueError(
                "BGEMM_S12_1_FC2_TILE must be 0, M32N64, or M32N32, "
                f"got {s12_1_fc2_tile!r}"
            )
        if s12_1_fc2_tile != "0" and s12_fc1_value != "1":
            raise ValueError("S12.1 FC2 tile requires the paired S12 gates")
        # The original QKV-only flag remains an alias so old benchmark scripts
        # select the same S10 code. Snapshot both values before graph capture.
        self.s10_fused_stbif_vec4 = bool(
            s10_vec4_value == "1" or s10_qkv_tail_value == "1"
        )
        self.s10_qkv_tail = self.s10_fused_stbif_vec4
        self.s11_2_aa_m32 = s11_2_aa_m32_value == "1"
        self.s12_t1_w4a1 = s12_fc1_value == "1"
        self.s12_1_fc2_tile = s12_1_fc2_tile
        self.s10_4_aa_compact = bool(
            s10_4_aa_compact_value == "1" or self.s11_2_aa_m32
        )
        self.s10_3_aa_int4 = bool(
            s10_3_aa_int4_value == "1" or self.s10_4_aa_compact
        )
        self.s75_unfused_fc1 = (
            os.environ.get("BGEMM_S7_5_1_UNFUSED_FC1", "0") == "1"
        )
        if self.s75_unfused_fc1 and (
            self.snn_opt_variant != "S7.5" or self.native_w4_fc1_stbif
        ):
            raise ValueError(
                "BGEMM_S7_5_1_UNFUSED_FC1 requires the S7.5 runtime family "
                "with native_w4_fc1_stbif disabled"
            )
        self.s9_enabled = os.environ.get("BGEMM_S9_ENABLE", "0") == "1"
        self.s9_version = os.environ.get("BGEMM_S9_VERSION", "S9").upper()
        self.s9_defer_state_commit = (
            os.environ.get("BGEMM_S9_DEFER_STATE_COMMIT", "0") == "1"
        )
        self.s9_lazy_retained_commit = (
            os.environ.get("BGEMM_S9_LAZY_RETAINED_COMMIT", "0") == "1"
        )
        self.s9_batched_retained_commit = (
            os.environ.get("BGEMM_S9_BATCHED_RETAINED_COMMIT", "0") == "1"
        )
        self.s9_fc1_gated_commit = (
            os.environ.get("BGEMM_S9_FC1_GATED_COMMIT", "0") == "1"
        )
        self.s9_local_consumer = (
            os.environ.get("BGEMM_S9_LOCAL_CONSUMER", "0") == "1"
        )
        # S9.2 keeps candidate state in FC1, then commits only tag-retained
        # spikes in one end-of-timestep launch across all 12 FC2 layers.
        self.s9_defer_rollback = bool(
            self.s9_enabled
            and self.s9_version == "S9.2"
            and self.s9_defer_state_commit
            and not self.s9_lazy_retained_commit
            and self.s9_batched_retained_commit
        )
        if self.s9_fc1_gated_commit and not (
            self.s9_enabled
            and self.s9_version == "S9.2"
            and self.s9_defer_state_commit
            and not self.s9_lazy_retained_commit
            and not self.s9_batched_retained_commit
        ):
            raise ValueError(
                "BGEMM_S9_FC1_GATED_COMMIT requires non-lazy, non-batched S9.2"
            )
        self.s9_profile = os.environ.get("BGEMM_S9_PROFILE", "aggressive").lower()
        if self.s9_enabled and not self.s9_local_consumer:
            if self.s9_version not in {"S9", "S9.2"}:
                raise ValueError("BGEMM_S9_VERSION must be S9 or S9.2")
            if self.snn_opt_variant != "S7.2":
                raise ValueError("S9 currently requires the S7.2 runtime base")
            if self.bitpack_backend != "native_w4a2":
                raise ValueError("S9 currently requires native_w4a2")
            if self.s9_profile != "aggressive":
                raise ValueError("the implemented S9 profile must be aggressive")
        self.s9_binary_count = 512
        s9_fc2_blocks = os.environ.get("BGEMM_S9_FC2_BLOCKS", "*").strip()
        if s9_fc2_blocks in {"", "*"}:
            self.s9_fc2_blocks = None
        else:
            try:
                parsed_s9_blocks = frozenset(
                    int(item.strip())
                    for item in s9_fc2_blocks.split(",")
                    if item.strip()
                )
            except ValueError as error:
                raise ValueError(
                    "BGEMM_S9_FC2_BLOCKS must be '*' or comma-separated integers"
                ) from error
            if not parsed_s9_blocks or any(
                block < 0 or block >= 12 for block in parsed_s9_blocks
            ):
                raise ValueError("BGEMM_S9_FC2_BLOCKS entries must be in [0, 11]")
            self.s9_fc2_blocks = parsed_s9_blocks
        s9_timesteps = os.environ.get("BGEMM_S9_TIMESTEPS", "*").strip()
        if s9_timesteps in {"", "*"}:
            self.s9_timesteps = None
        else:
            try:
                parsed_s9_timesteps = frozenset(
                    int(item.strip())
                    for item in s9_timesteps.split(",")
                    if item.strip()
                )
            except ValueError as error:
                raise ValueError(
                    "BGEMM_S9_TIMESTEPS must be '*' or comma-separated integers"
                ) from error
            if not parsed_s9_timesteps or any(
                timestep < 0 or timestep >= 8
                for timestep in parsed_s9_timesteps
            ):
                raise ValueError("BGEMM_S9_TIMESTEPS entries must be in [0, 7]")
            self.s9_timesteps = parsed_s9_timesteps
        if self.snn_opt_variant not in {
            "S1",
            "S2",
            "S3",
            "S4",
            "S4.3",
            "S5",
            "S6",
            "S7",
            "S7.1",
            "S7.2",
            "S7.3",
            "S7.4", "S7.5",
            "S8",
            "S8.1",
            "S8.3",
        }:
            raise ValueError(
                "BGEMM_SNN_OPT_VARIANT must be S1, S2, S3, S4, S4.3, S5, "
                "S6, S7, S7.1, S7.2, S7.3, S7.4, S7.5, S8, S8.1, or S8.3, "
                f"got {self.snn_opt_variant!r}"
            )
        s73_head_accumulation = os.environ.get(
            "BGEMM_S73_HEAD_ACCUMULATION", "decision"
        ).strip().lower()
        if s73_head_accumulation not in {"decision", "custom_gemv"}:
            raise ValueError(
                "BGEMM_S73_HEAD_ACCUMULATION must be decision or custom_gemv"
            )
        self.s73_head_accumulation = (
            s73_head_accumulation
            if self.snn_opt_variant in {"S7.3", "S7.4", "S7.5"}
            else "disabled"
        )
        s5_aa_mode_value = os.environ.get("BGEMM_S5_AA_MODE", "8")
        if s5_aa_mode_value not in {str(mode) for mode in range(11)}:
            raise ValueError("BGEMM_S5_AA_MODE must be an integer in [0,10]")
        self.s5_aa_mode = (
            12
            if self.snn_opt_variant in {"S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
            else (
                11
                if self.snn_opt_variant == "S7.1"
                else (
                    int(s5_aa_mode_value)
                    if self.snn_opt_variant in {"S5", "S6", "S7"}
                    else 0
                )
            )
        )
        self.s5_aa_elide_auxiliary = bool(
            self.snn_opt_variant in {
                "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
            }
            and os.environ.get("BGEMM_S5_AA_ELIDE_AUX", "1") == "1"
        )
        fused_qkv_value = os.environ.get(
            "BGEMM_SNN_FUSED_W4_QKV_STBIF", "0"
        )
        if fused_qkv_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_SNN_FUSED_W4_QKV_STBIF must be 0 or 1, "
                f"got {fused_qkv_value!r}"
            )
        s752_fused_qkv_value = os.environ.get(
            "BGEMM_S7_5_2_FUSED_QKV_STBIF", "0"
        )
        if s752_fused_qkv_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S7_5_2_FUSED_QKV_STBIF must be 0 or 1, "
                f"got {s752_fused_qkv_value!r}"
            )
        self.s75_fused_qkv_all_steps = bool(
            s752_fused_qkv_value == "1" and self.snn_opt_variant == "S7.5"
        )
        self.native_w4_qkv_stbif = bool(
            (fused_qkv_value == "1" or self.s75_fused_qkv_all_steps)
            and self.native_qkv_stbif
            and bitpack_backend == "native_w4a2"
            and self.native_stbif_pack
        )
        if self.s10_fused_stbif_vec4 and not (
            self.snn_opt_variant == "S7.5"
            and self.s75_fused_qkv_all_steps
            and self.native_w4_qkv_stbif
        ):
            raise ValueError(
                "S10 fused ST-BIF vectorization requires the S7.5 "
                "all-timestep fused W4A2 QKV ST-BIF path"
            )
        if self.s10_3_aa_int4 and not (
            self.s10_fused_stbif_vec4
            and self.native_aa_mode == "imma"
            and self.native_aa_output_pack
            and self.native_w4_qkv_stbif
            and self.native_stbif_pack
            and self.bitpack_backend == "native_w4a2"
        ):
            raise ValueError(
                "BGEMM_S10_3_AA_INT4 requires the complete production S10 "
                "path: fused all-timestep W4A2 QKV ST-BIF, IMMA AA, fused "
                "after-attention output pack, and S10 fused-neuron flags"
            )
        s753_fused_endpoints_value = os.environ.get(
            "BGEMM_S7_5_3_FUSED_ENDPOINTS", "0"
        )
        if s753_fused_endpoints_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S7_5_3_FUSED_ENDPOINTS must be 0 or 1, "
                f"got {s753_fused_endpoints_value!r}"
            )
        self.s753_fused_endpoints = bool(
            s753_fused_endpoints_value == "1"
            and self.snn_opt_variant == "S7.5"
        )
        s753_projection_value = os.environ.get(
            "BGEMM_S7_5_3_FUSE_PROJECTION", "1"
        )
        s753_fc2_value = os.environ.get(
            "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1", "1"
        )
        if s753_projection_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S7_5_3_FUSE_PROJECTION must be 0 or 1, "
                f"got {s753_projection_value!r}"
            )
        if s753_fc2_value not in {"0", "1"}:
            raise ValueError(
                "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1 must be 0 or 1, "
                f"got {s753_fc2_value!r}"
            )
        self.s753_fuse_projection = bool(
            self.s753_fused_endpoints and s753_projection_value == "1"
        )
        self.s753_fuse_fc2_next_norm1 = bool(
            self.s753_fused_endpoints and s753_fc2_value == "1"
        )
        if self.s753_fused_endpoints and not (
            self.s753_fuse_projection or self.s753_fuse_fc2_next_norm1
        ):
            raise ValueError(
                "S7.5.3 requires at least one fused endpoint component"
            )
        if self.s753_fused_endpoints and not (
            self.native_w4_proj_residual_dyht_stbif
            and self.native_w4_fc1_stbif
            and self.s75_fused_qkv_all_steps
        ):
            raise ValueError(
                "S7.5.3 endpoint fusion requires the S7.5 runtime family, "
                "S7.5.2 QKV fusion, fused FC1, and the projection-boundary gate"
            )
        if self.s12_t1_w4a1 and not (
            self.native_weight_bits == 4
            and self.native_w4_fc1_stbif
            and self.s753_fused_endpoints
            and self.s753_fuse_fc2_next_norm1
        ):
            raise ValueError(
                "S12 requires native W4, all fused FC1 producers, and the "
                "FC2-to-next-norm1 S7.5.3 endpoint route"
            )
        self._native_api: Optional[Dict[str, Any]] = None
        self._native_aa_api: Optional[Dict[str, Any]] = None
        self._native_stbif_api: Optional[Dict[str, Any]] = None
        self._native_dyht_stbif_api: Optional[Dict[str, Any]] = None
        self._native_dyht_endpoint_stbif_api: Optional[Dict[str, Any]] = None
        self._native_w4_proj_residual_dyht_stbif_api: Optional[
            Dict[str, Any]
        ] = None
        self._native_fc2_exact_sparse_api: Optional[Dict[str, Any]] = None
        self._native_qkv_stbif_api: Optional[Dict[str, Any]] = None
        self._native_weight_cache: Dict[nn.Module, Tuple[tuple, Any]] = {}
        self._native_s4_linear_parameter_cache: Dict[
            Tuple[nn.Module, Optional[tuple]],
            Tuple[tuple, torch.Tensor, Optional[torch.Tensor]],
        ] = {}
        self._native_s4_dyht_parameter_cache: Dict[
            str, Tuple[tuple, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._native_s7_endpoint_parameter_cache: Dict[
            str, Tuple[tuple, torch.Tensor, torch.Tensor]
        ] = {}
        self._native_aa_states: Dict[str, Any] = {}
        self._native_aa_state_keys: Dict[str, tuple] = {}
        self._native_aa_cutoff_cache: Dict[tuple, torch.Tensor] = {}
        self._native_stbif_slots: Dict[str, Dict[str, Any]] = {}
        self._native_dyht_stbif_slots: Dict[str, Dict[str, Any]] = {}
        self._native_dyht_endpoint_stbif_slots: Dict[str, Dict[str, Any]] = {}
        self._native_w4_proj_residual_dyht_stbif_slots: Dict[
            str, Dict[str, Any]
        ] = {}
        self._native_fc2_exact_sparse_slots: Dict[str, Dict[str, Any]] = {}
        self._native_s8_fc2_slots: Dict[str, Dict[str, Any]] = {}
        self._native_stbif_pending: Dict[str, Dict[str, Any]] = {}
        self._native_qkv_stbif_slots: Dict[str, Dict[str, Any]] = {}
        self._s9_tag_slots: Dict[str, Tuple[tuple, torch.Tensor]] = {}
        self._s9_deferred_rollbacks: list[tuple[Any, ...]] = []
        self._native_caches_sealed = False
        native_bitpack = (
            self.spec.bitpack and bitpack_backend in self.NATIVE_BITPACK_BACKENDS
        )
        native_backend_name = (
            f"native_w{self.native_weight_bits}a2" if native_bitpack else None
        )
        release_blockers = []
        if self.spec.sparsity:
            release_blockers.append("floating_sparse_reduction_not_bit_exact")
        if self.spec.bitpack:
            if native_bitpack:
                release_blockers.append(
                    (
                        f"hybrid_{native_backend_name}_linear_with_pytorch_attention"
                        if self.native_aa_mode == "disabled"
                        else f"hybrid_{native_backend_name}_native_aa_with_pytorch_neurons"
                    )
                )
            else:
                release_blockers.append(
                    "bitpack_transport_only_no_native_packed_compute"
                )
        if self.native_aa_mode != "disabled":
            release_blockers.append("native_aa_experimental_not_default")
        if self.native_stbif_pack:
            release_blockers.append("native_stbif_pack_experimental_not_default")
        if self.native_qkv_stbif:
            release_blockers.append("native_qkv_stbif_experimental_not_default")
        if self.native_aa_output_pack:
            release_blockers.append(
                "native_aa_output_pack_experimental_not_default"
            )
        if self.s10_3_aa_int4:
            release_blockers.append("s10_3_aa_int4_experimental_not_default")
        if self.s10_4_aa_compact:
            release_blockers.append("s10_4_aa_compact_experimental_not_default")
        if self.s11_2_aa_m32:
            release_blockers.append("s11_2_aa_m32_experimental_not_default")
        if self.s12_t1_w4a1:
            release_blockers.append("s12_t1_positive_only_w4a1_experimental")
        if self.s12_1_fc2_tile != "0":
            release_blockers.append("s12_1_orin_fc2_tile_experimental")
        if self.native_w4_fc1_stbif:
            release_blockers.append(
                "native_w4_fc1_stbif_experimental_not_default"
            )
        if self.native_w4_proj_residual_dyht_stbif:
            release_blockers.append(
                "native_w4_proj_residual_dyht_stbif_experimental_not_default"
            )
        if self.native_fc2_exact_sparse_t4:
            release_blockers.append(
                "native_fc2_exact_sparse_t4_experimental_static_allowlist"
            )
        sparse_linear_backend = "disabled"
        if self.spec.sparsity:
            sparse_linear_backend = (
                "subsumed_by_native_bitpacked_aw"
                if native_bitpack
                else "torch_sparse_csr"
            )
        base_backend = (
            f"{native_backend_name}_tensor_core_linear_hybrid"
            if native_bitpack
            else self.spec.backend
        )
        if self.native_aa_mode != "disabled":
            base_backend += f"_plus_native_aa_{self.native_aa_mode}"
        if self.native_stbif_pack:
            base_backend += "_plus_native_stbif_pack"
        if self.native_qkv_stbif:
            base_backend += "_plus_native_qkv_stbif"
        if self.native_aa_output_pack:
            base_backend += "_plus_native_aa_output_pack"
        if self.s10_3_aa_int4:
            base_backend += "_plus_s10_3_aa_s4_tensor_core"
        if self.s10_4_aa_compact:
            base_backend += "_plus_s10_4_compact_state"
        if self.s11_2_aa_m32:
            base_backend += "_plus_s11_2_aa_m32"
        if self.native_w4_fc1_stbif:
            base_backend += "_plus_native_w4_fc1_stbif"
        if self.native_w4_proj_residual_dyht_stbif:
            base_backend += "_plus_native_w4_proj_residual_dyht_stbif"
        if self.native_fc2_exact_sparse_t4:
            base_backend += "_plus_native_fc2_exact_sparse_t4"
        self.metadata: Dict[str, object] = {
            **self.spec.to_dict(),
            "backend": base_backend,
            "variant": self.spec.name,
            "uses_sparsity": self.spec.sparsity,
            "uses_bitpack": self.spec.bitpack,
            "use_sparsity": self.spec.sparsity,
            "use_bitpack": self.spec.bitpack,
            "sparse_backend": (
                (
                    (
                        f"{native_backend_name}_linear_plus_"
                        f"native_aa_{self.native_aa_mode}"
                        if native_bitpack
                        else "torch_sparse_csr_linear_plus_"
                        f"native_aa_{self.native_aa_mode}"
                    )
                    if self.native_aa_mode != "disabled"
                    else (
                        f"{native_backend_name}_linear_plus_torch_sparse_blockdiag_csr"
                        if native_bitpack
                        else "torch_sparse_csr_linear_and_blockdiag_attention"
                    )
                )
                if self.spec.sparsity
                else "disabled"
            ),
            "sparse_linear_backend": sparse_linear_backend,
            "bitpack_backend": (
                (
                    f"{native_backend_name}_tensor_core"
                    if native_bitpack
                    else "int32_positive_negative_transport_roundtrip"
                )
                if self.spec.bitpack
                else "disabled"
            ),
            "bitpack_word_bits": BITPACK_WORD_BITS if self.spec.bitpack else None,
            "requested_bitpack_backend": requested_bitpack_backend,
            "native_weight_bits": self.native_weight_bits,
            "native_sparse_compute": self.spec.sparsity,
            "native_packed_compute": native_bitpack,
            "native_linear_scope": (
                "quantized_transformer_blocks_with_dense_head_fallback"
                if native_bitpack
                else None
            ),
            "native_input_contract": (
                (
                    "explicit_runtime_validation"
                    if self.validate_native_inputs
                    else "trusted_static_spike_quantizer_threshold"
                )
                if native_bitpack
                else None
            ),
            "native_sparse_stats": (
                "synchronizing_evidence_pass"
                if (
                    native_bitpack
                    and self.spec.sparsity
                    and self.collect_native_sparse_stats
                )
                else "disabled"
            ),
            "native_aw_sparse_policy": (
                self.native_aw_sparse_policy
                if native_bitpack and self.spec.sparsity
                else None
            ),
            "snn_opt_variant": self.snn_opt_variant,
            "s73_head_accumulation": self.s73_head_accumulation,
            "s9": {
                "enabled": self.s9_enabled,
                "version": self.s9_version if self.s9_enabled else None,
                "profile": self.s9_profile if self.s9_enabled else None,
                "block": [16, 256] if self.s9_enabled else None,
                "tau_skip_count": 0 if self.s9_enabled else None,
                "tau_binary_count": (
                    self.s9_binary_count if self.s9_enabled else None
                ),
                "state_commit": (
                    (
                        "tag_gate_then_single_dense_fc1_state_write"
                        if self.s9_fc1_gated_commit
                        else (
                            "lazy_retained_only_before_next_neuron_step"
                            if self.s9_lazy_retained_commit
                            else (
                                "candidate_tag_gate_then_batched_end_step_retained_update"
                                if self.s9_batched_retained_commit
                                else "candidate_tag_gate_then_immediate_retained_update"
                            )
                        )
                    )
                    if self.s9_enabled and self.s9_version == "S9.2"
                    else (
                        "immediate_candidate_then_minority_rollback"
                        if self.s9_enabled
                        else None
                    )
                ),
                "fc2_blocks": (
                    (
                        "all"
                        if self.s9_fc2_blocks is None
                        else sorted(self.s9_fc2_blocks)
                    )
                    if self.s9_enabled
                    else None
                ),
                "timesteps": (
                    (
                        "all"
                        if self.s9_timesteps is None
                        else [step + 1 for step in sorted(self.s9_timesteps)]
                    )
                    if self.s9_enabled
                    else None
                ),
                "contract": (
                    (
                        "consumer_local_density_schedule_and_membrane_rollback"
                        if self.s9_local_consumer
                        else (
                            "candidate_spike_tag_then_retained_only_state_commit_no_rollback"
                            if self.s9_version == "S9.2"
                            else "density_tag_schedule_suppress_and_membrane_rollback"
                        )
                    )
                    if self.s9_enabled
                    else None
                ),
            },
            "native_aa_mode": self.native_aa_mode,
            "native_aa_attention_bias_math": (
                "integer_score_compare_with_precomputed_s7_fp32_cutoffs"
                if self.snn_opt_variant in {"S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"}
                else (
                    "float16_mul_add_with_precomputed_float16_ratio"
                    if self.snn_opt_variant == "S7.1"
                    else "float32_mul_div_add"
                )
            ),
            "native_aa_backend": (
                (
                    "imma_s4_tensor_core_m16n8k64"
                    if self.s10_3_aa_int4
                    else "imma_s8_tensor_core"
                )
                if self.native_aa_mode == "imma"
                else (
                    "dp4a_small_integer"
                    if self.native_aa_mode != "disabled"
                    else None
                )
            ),
            "native_aa_compute": self.native_aa_mode != "disabled",
            "native_aa_contract": (
                (
                    "int8_QKV_from_native_producer; int8_tracer; int32_QK_AV; "
                    "rational_ST_BIF; float_scale_restore"
                    if self.native_qkv_stbif
                    else "float_A2_to_int8_QKV; int8_tracer; int32_QK_AV; "
                    "rational_ST_BIF; float_scale_restore"
                )
                if self.native_aa_mode != "disabled"
                else None
            ),
            "native_aa_input_validation": (
                "trusted_ST_BIF_no_timed_synchronization"
                if self.native_aa_mode != "disabled"
                else None
            ),
            "native_aa_scale_restore": (
                (
                    "imma_av_epilogue_preallocated_fp16"
                    if self.snn_opt_variant in {
                        "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
                        "S8.1", "S8.3",
                    }
                    else "imma_av_epilogue_preallocated_fp32"
                )
                if self.native_aa_mode == "imma"
                else (
                    "pytorch_int32_to_float32_then_scale"
                    if self.native_aa_mode != "disabled"
                    else None
                )
            ),
            "native_aa_qkv_state_update": (
                (
                    "same_step_native_qkv_post_state_direct_int8_plus_packed_s4"
                    if self.s10_3_aa_int4
                    else "same_step_native_qkv_post_state_direct"
                )
                if self.native_aa_mode == "imma" and self.native_qkv_stbif
                else (
                    "imma_internal_frame_accumulation"
                    if self.native_aa_mode == "imma"
                    else None
                )
            ),
            "native_aa_output_pack": self.native_aa_output_pack,
            "native_aa_output_pack_contract": (
                "one_step_AA_AV_scale_after_attn_ST_BIF_heads_to_channels_PN; "
                + (
                    "persistent_FP16_V_T; "
                    if self.snn_opt_variant in {
                        "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
                        "S8.1", "S8.3",
                    }
                    else "persistent_FP32_V_T; "
                )
                + "no_dense_spike; no_temporal_merge"
                if self.native_aa_output_pack
                else None
            ),
            "native_aa_output_pack_layers": {},
            "native_w4_fc1_stbif": self.native_w4_fc1_stbif,
            "native_w4_fc1_stbif_contract": (
                "one_step_W4A2_FC1_bias_epilogue_ST_BIF_PN; "
                + (
                    "persistent_FP16_V_INT8_T; "
                    if self.snn_opt_variant in {
                        "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1",
                        "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3",
                    }
                    else "persistent_FP32_V_T; "
                )
                + "qrange_0_2; no_temporal_merge"
                if self.native_w4_fc1_stbif
                else None
            ),
            "native_w4_fc1_stbif_layers": {},
            "native_s8_fc2": self.snn_opt_variant == "S8",
            "native_s8_fc2_contract": (
                "exact_same_step_FC1_ST_BIF_PN_to_8x1_slots; "
                "int32_M_row_CSR; native_S4_MMA_M16N8K64; "
                "fixed_output_workspace; "
                "no_host_density_dispatch; no_temporal_merge"
                if self.snn_opt_variant == "S8"
                else None
            ),
            "native_s8_fc2_layers": {},
            "native_s83_fc2": self.snn_opt_variant == "S8.3",
            "native_s83_fc2_contract": (
                "exact_same_step_FC1_ST_BIF_PN_to_M32_four_M8_union; "
                "int16_K_plus_int64_four_PN_masks; one_N64_W4_gather_per_CTA; "
                "native_S4_MMA_M16N8K64; fixed_output_workspace; "
                "no_host_density_dispatch; no_temporal_merge"
                if self.snn_opt_variant == "S8.3"
                else None
            ),
            "native_s83_fc2_layers": {},
            "native_s81_fc2": self.snn_opt_variant == "S8.1",
            "native_s81_fc2_contract": (
                "exact_same_step_FC1_ST_BIF_to_M16xK64_bitmap_and_INT4_A; "
                "static_fragment_ready_W4_INT4_B; native_M16N8K64_INT4_MMA; "
                "M16N64_CTA_with_K256_shared_activation_stage; exact_K64_skip; "
                "no_compaction_gather_transpose_partial_accumulator_writeback_"
                "or_temporal_merge"
                if self.snn_opt_variant == "S8.1"
                else None
            ),
            "native_s81_fc2_layers": {},
            "native_w4_proj_residual_dyht_stbif": (
                self.native_w4_proj_residual_dyht_stbif
            ),
            "native_w4_proj_residual_dyht_stbif_contract": (
                "one_step_after_attn_PN_W4_projection_first_residual_"
                "DeltaDyHT_ST_BIF_PN; dense_residual_preserved; "
                "persistent_FP32_X_Y_V_T; qrange_-2_2; no_temporal_merge"
                if self.native_w4_proj_residual_dyht_stbif
                else None
            ),
            "native_w4_proj_residual_dyht_stbif_layers": {},
            "s753_fused_endpoints": self.s753_fused_endpoints,
            "s753_fuse_projection": self.s753_fuse_projection,
            "s753_fuse_fc2_next_norm1": self.s753_fuse_fc2_next_norm1,
            "s753_fused_endpoints_contract": (
                "S7.5_M32N64_K256_W4A2_linear_plus_FP16_residual_plus_"
                "canonical_DyHT_endpoint_ST_BIF_PN; component_gated_"
                "projection_12_of_12_and_FC2_to_next_norm1_11_of_12; "
                "all_timesteps; "
                "last_FC2_preserves_classifier_tail"
                if self.s753_fused_endpoints
                else None
            ),
            "s753_fused_endpoint_layers": {},
            "native_fc2_exact_sparse_t4": self.native_fc2_exact_sparse_t4,
            "native_fc2_exact_sparse_t4_contract": (
                "strict_same_step_FC1_ST_BIF_PN_to_exact_W4_FC2; "
                "zero_based_timestep_3_only; static_block_allowlist; "
                "stateless_fixed_output_workspace; no_temporal_merge"
                if self.native_fc2_exact_sparse_t4
                else None
            ),
            "native_fc2_exact_sparse_t4_allowlist": (
                list(NATIVE_FC2_EXACT_SPARSE_T4_ALLOWLIST)
                if self.native_fc2_exact_sparse_t4
                else []
            ),
            "native_fc2_exact_sparse_t4_layers": {},
            "native_aa_layers": {},
            "native_qkv_stbif": self.native_qkv_stbif,
            "native_w4_qkv_stbif": self.native_w4_qkv_stbif,
            "s752_fused_qkv_all_steps": self.s75_fused_qkv_all_steps,
            "s10_fused_stbif_vec4": self.s10_fused_stbif_vec4,
            "s10_qkv_tail": self.s10_qkv_tail,
            "s10_3_aa_int4": self.s10_3_aa_int4,
            "s10_4_aa_compact": self.s10_4_aa_compact,
            "s11_2_aa_m32": self.s11_2_aa_m32,
            "s12_t1_w4a1": self.s12_t1_w4a1,
            "s12_1_fc2_tile": self.s12_1_fc2_tile,
            "s12_1_fc2_contract": (
                "T1_K3072_FC2_positive_A_reuse; fused_and_ordinary; "
                f"tile={self.s12_1_fc2_tile}; T2_plus_exact_S11_1"
                if self.s12_1_fc2_tile != "0"
                else None
            ),
            "s12_t1_w4a1_contract": (
                "paired_gate; T1_12x_FC1_positive_only; "
                "T1_11x_fused_FC2_W4A1_plus_1x_ordinary_FC2_W4A1; "
                "T2_plus_exact_S11_1_W4A2"
                if self.s12_t1_w4a1
                else None
            ),
            "s10_3_aa_int4_contract": (
                "producer_fused_signed_INT4_Q_rowmajor_plus_K_fragment_major_"
                "QK=[2,BH,Npad,32]_and_"
                "V=[BH,64,ceil(N/64)*32]; "
                "K=[BH,N8,half,lane,u32],V=[BH,N8,K64,half,lane,u32]; "
                "AA_mode14_native_s4xS4_m16n8k64; "
                "no_standalone_pack_launch; exact_INT32_QK_AV_and_S10_ST_BIF_pack"
                if self.s10_3_aa_int4
                else None
            ),
            "s752_fused_qkv_contract": (
                "S7.5_FP16_W4A2_QKV_plus_ST_BIF; M32xN64; dual_PN; "
                "K768_fixed_K256_pipeline; four_plane_A_reuse; "
                "all_blocks_all_timesteps; no_dense_QKV_handoff"
                if self.s75_fused_qkv_all_steps
                else None
            ),
            "native_qkv_stbif_contract": (
                "one_launch_contiguous_"
                + (
                    "FP16_QKV_to_A2_int8; persistent_FP16_V_INT8_T; "
                    if self.snn_opt_variant in {
                        "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                        "S8", "S8.1", "S8.3",
                    }
                    else "FP32_QKV_to_A2_int8; persistent_FP32_V_INT8_T; "
                )
                +
                "post_step_padded_cumulative_QKV; "
                "independent_Q_K_V_threshold_bounds_prefire; no_python_QKV_neurons"
                if self.native_qkv_stbif
                else None
            ),
            "native_qkv_stbif_producer_launches_per_call": (
                1 if self.native_qkv_stbif else None
            ),
            "native_qkv_stbif_layers": {},
            "native_stbif_pack": self.native_stbif_pack,
            "s75_unfused_fc1": self.s75_unfused_fc1,
            "s75_unfused_fc1_contract": (
                "ordinary_S7.5_W4A2_FP16_FC1_then_standalone_"
                "FP16_voltage_INT8_tracer_ST_BIF_PN"
                if self.s75_unfused_fc1
                else None
            ),
            "native_stbif_contract": (
                "inference_only_A2; dtype_selected_FP32_V_T_or_FP16_V_INT8_T; "
                "producer_PN; "
                "FC2_sign_fine; no_dense_spike; no_coarse_compaction"
                if self.native_stbif_pack
                else None
            ),
            "native_stbif_tracer_dtype": (
                "input_dependent_float32_or_int8"
                if self.native_stbif_pack
                else None
            ),
            "native_stbif_producer_launches_per_call": (
                1 if self.native_stbif_pack else None
            ),
            "native_stbif_dense_write": (
                "elided_unique_consumer_contract"
                if self.native_stbif_pack
                else None
            ),
            "native_stbif_layers": {},
            "native_stbif_dispatch": (
                (
                    "endpoint_norm_to_qkv_fc1_fused; proj_dense; "
                    if (
                        self.native_dyht_stbif
                        and self.snn_opt_variant in {
                            "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
                        }
                    )
                    else (
                        "dyht_norm_to_qkv_fc1_fused; proj_dense; "
                        if self.native_dyht_stbif
                        else "generic_norm_to_qkv_fc1; proj_dense; "
                    )
                )
                +
                "fc2_sign_aware_for_sparse_variant"
                if self.native_stbif_pack
                else None
            ),
            "native_dyht_stbif": (
                self.native_dyht_stbif
                and self.snn_opt_variant not in {
                    "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
                }
            ),
            "native_dyht_stbif_contract": (
                "one_step_cumulative_DyHT_delta_ST_BIF_PN; "
                + (
                    "explicit_FP16_RN; persistent_FP16_X_Y_V_INT8_T; "
                    "precomputed_FP16_reciprocal; "
                    if self.snn_opt_variant in {
                        "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                        "S8", "S8.1", "S8.3",
                    }
                    else "explicit_FP32_RN; persistent_FP32_X_Y_V_int8_T; "
                )
                + "no_temporal_merge"
                if self.native_dyht_stbif
                and self.snn_opt_variant not in {
                    "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
                }
                else None
            ),
            "native_dyht_stbif_layers": {},
            "native_dyht_endpoint_stbif": (
                self.native_dyht_stbif
                and self.snn_opt_variant in {
                    "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
                }
            ),
            "native_dyht_endpoint_stbif_contract": (
                "single_shared_old_new_checkpoint_path; "
                "load_time_endpoint_canonicalization; "
                "persistent_FP16_cumulative_input_INT8_tracer; "
                "no_previous_DyHT; no_voltage; no_materialized_current; "
                "one_step_endpoint_ST_BIF_PN; no_temporal_merge"
                if self.native_dyht_stbif
                and self.snn_opt_variant in {
                    "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
                }
                else None
            ),
            "native_dyht_endpoint_stbif_layers": {},
            "t1_attention_zero_term_elimination": True,
            "static_weight_pack_cache": (
                "lazy_per_runtime_module_tensor_version"
                if native_bitpack
                else None
            ),
            "release_eligible": (
                self.spec.release_eligible and self.native_aa_mode == "disabled"
            ),
            "release_blockers": release_blockers,
        }
        if native_bitpack:
            self._ensure_native_api()
        if self.native_stbif_pack:
            self._ensure_native_stbif_api()
        if self.native_qkv_stbif:
            self._ensure_native_qkv_stbif_api()
        self.counters: Dict[str, object] = {}
        self.reset_counters()

    def reset_counters(self) -> None:
        self.counters.clear()
        self.counters.update(
            {
                "linear_calls": 0,
                "qk_calls": 0,
                "av_calls": 0,
                "qk_logical_products": 0,
                "av_logical_products": 0,
                "t1_zero_terms_skipped": 0,
                "spike_calls": 0,
                "sparse_linear_calls": 0,
                "sparse_bmm_calls": 0,
                "sparse_conversions": 0,
                "sparse_dense_elements": 0,
                "sparse_nnz": 0,
                "bitpack_roundtrips": 0,
                "bitpack_plane_words": 0,
                "bitpack_input_elements": 0,
                "bitpack_bytes": 0,
                "native_aw_linear_calls": 0,
                "native_sparse_aw_linear_calls": 0,
                "native_dense_aw_linear_calls": 0,
                "native_sparse_policy_skips": 0,
                "native_sparse_stats_calls": 0,
                "native_sparse_active_tiles": 0,
                "native_sparse_total_tiles": 0,
                "native_activation_pack_calls": 0,
                "native_activation_packed_bytes": 0,
                "native_weight_pack_calls": 0,
                "native_weight_packed_bytes": 0,
                "native_weight_cache_hits": 0,
                "native_weight_cache_misses": 0,
                "native_s4_linear_parameter_cache_hits": 0,
                "native_s4_linear_parameter_cache_misses": 0,
                "native_s4_dyht_parameter_cache_hits": 0,
                "native_s4_dyht_parameter_cache_misses": 0,
                "native_dense_fallback_calls": 0,
                "native_bitpack_boundary_calls": 0,
                "native_aa_calls": 0,
                "native_aa_cumulative_calls": 0,
                "native_aa_incremental_calls": 0,
                "native_aa_imma_calls": 0,
                "native_aa_code_input_calls": 0,
                "native_aa_t1_calls": 0,
                "native_aa_state_reset_calls": 0,
                "native_aa_state_allocations": 0,
                "native_aa_state_allocated_bytes": 0,
                "native_aa_cache_hits": 0,
                "native_aa_cache_misses": 0,
                "native_aa_output_workspace_allocations": 0,
                "native_aa_output_workspace_allocated_bytes": 0,
                "native_aa_fused_scale_restore_calls": 0,
                "native_aa_fused_scale_restore_elements": 0,
                "native_aa_qk_products": 0,
                "native_aa_av_products": 0,
                "native_aa_zero_terms_skipped": 0,
                "native_aa_frame_cast_elements": 0,
                "native_aa_scale_restore_elements": 0,
                "native_aa_validation_calls": 0,
                "native_aa_preupdated_qkv_calls": 0,
                "native_aa_preupdated_qkv_s4_calls": 0,
                "native_aa_qkv_state_update_launches_elided": 0,
                "native_aa_output_pack_calls": 0,
                "native_aa_output_pack_state_allocations": 0,
                "native_aa_output_pack_workspace_allocations": 0,
                "native_aa_output_pack_allocated_bytes": 0,
                "native_aa_output_pack_cache_hits": 0,
                "native_aa_output_pack_cache_misses": 0,
                "native_aa_output_pack_generic_launches_elided": 0,
                "native_aa_output_pack_dense_writes_elided": 0,
                "native_w4_fc1_stbif_calls": 0,
                "native_w4_fc1_stbif_state_allocations": 0,
                "native_w4_fc1_stbif_workspace_allocations": 0,
                "native_w4_fc1_stbif_allocated_bytes": 0,
                "native_w4_fc1_stbif_cache_hits": 0,
                "native_w4_fc1_stbif_cache_misses": 0,
                "native_w4_fc1_stbif_generic_launches_elided": 0,
                "native_w4_fc1_stbif_dense_writes_elided": 0,
                "s12_fc1_t1_positive_only_calls": 0,
                "s12_fc2_t1_w4a1_fused_calls": 0,
                "s12_fc2_t1_w4a1_ordinary_calls": 0,
                "s12_1_fc2_t1_fused_calls": 0,
                "s12_1_fc2_t1_ordinary_calls": 0,
                "native_s8_slot_encode_calls": 0,
                "native_s8_fc2_calls": 0,
                "native_s8_fc2_cache_hits": 0,
                "native_s8_fc2_cache_misses": 0,
                "native_s8_fc2_workspace_allocations": 0,
                "native_s8_fc2_allocated_bytes": 0,
                "native_s8_fc2_dense_aw_launches_elided": 0,
                "native_s83_slot_encode_calls": 0,
                "native_s83_fc2_calls": 0,
                "native_s83_fc2_cache_hits": 0,
                "native_s83_fc2_cache_misses": 0,
                "native_s83_fc2_workspace_allocations": 0,
                "native_s83_fc2_allocated_bytes": 0,
                "native_s83_fc2_dense_aw_launches_elided": 0,
                "native_s81_k64_flag_calls": 0,
                "native_s81_fc2_calls": 0,
                "native_s81_fc2_cache_hits": 0,
                "native_s81_fc2_cache_misses": 0,
                "native_s81_fc2_workspace_allocations": 0,
                "native_s81_fc2_allocated_bytes": 0,
                "native_s81_fc2_dense_aw_launches_elided": 0,
                "native_w4_proj_residual_dyht_stbif_calls": 0,
                "native_w4_proj_residual_dyht_stbif_state_allocations": 0,
                "native_w4_proj_residual_dyht_stbif_workspace_allocations": 0,
                "native_w4_proj_residual_dyht_stbif_allocated_bytes": 0,
                "native_w4_proj_residual_dyht_stbif_cache_hits": 0,
                "native_w4_proj_residual_dyht_stbif_cache_misses": 0,
                "native_w4_proj_residual_dyht_stbif_baseline_launches_subsumed": 0,
                "native_w4_proj_residual_dyht_stbif_generic_launches_elided": 0,
                "native_w4_proj_residual_dyht_stbif_projection_dense_writes_elided": 0,
                "native_w4_proj_residual_dyht_stbif_residual_dense_writes": 0,
                "s753_projection_endpoint_calls": 0,
                "s753_fc2_next_norm1_calls": 0,
                "s753_endpoint_cache_hits": 0,
                "s753_endpoint_cache_misses": 0,
                "s753_dense_linear_writes_elided": 0,
                "s753_endpoint_launches_elided": 0,
                "s753_logical_handoff_bytes_elided": 0,
                "native_fc2_exact_sparse_t4_calls": 0,
                "native_fc2_exact_sparse_t4_cache_hits": 0,
                "native_fc2_exact_sparse_t4_cache_misses": 0,
                "native_fc2_exact_sparse_t4_workspace_allocations": 0,
                "native_fc2_exact_sparse_t4_weight_copy_allocations": 0,
                "native_fc2_exact_sparse_t4_allocated_bytes": 0,
                "native_fc2_exact_sparse_t4_dense_aw_launches_elided": 0,
                "native_fc2_exact_sparse_t4_policy_skips": 0,
                "native_stbif_calls": 0,
                "native_stbif_producer_launches": 0,
                "native_stbif_dense_writes": 0,
                "native_stbif_dense_writes_elided": 0,
                "native_stbif_fine_metadata_calls": 0,
                "native_stbif_coarse_metadata_calls": 0,
                "native_stbif_state_allocations": 0,
                "native_stbif_workspace_allocations": 0,
                "native_stbif_allocated_bytes": 0,
                "native_stbif_state_reset_calls": 0,
                "native_stbif_cache_stores": 0,
                "native_stbif_cache_hits": 0,
                "native_stbif_cache_misses": 0,
                "native_stbif_dense_consumer_calls": 0,
                "native_stbif_signaware_consumer_calls": 0,
                "native_dyht_stbif_calls": 0,
                "native_dyht_stbif_state_allocations": 0,
                "native_dyht_stbif_workspace_allocations": 0,
                "native_dyht_stbif_cache_hits": 0,
                "native_dyht_stbif_dense_calls": 0,
                "native_dyht_stbif_cache_misses": 0,
                "native_dyht_stbif_allocated_bytes": 0,
                "native_dyht_baseline_launches_subsumed": 0,
                "native_dyht_endpoint_stbif_calls": 0,
                "native_dyht_endpoint_stbif_dense_calls": 0,
                "s73_classifier_tail_fused_calls": 0,
                "native_dyht_endpoint_stbif_state_allocations": 0,
                "native_dyht_endpoint_stbif_workspace_allocations": 0,
                "native_dyht_endpoint_stbif_cache_hits": 0,
                "native_dyht_endpoint_stbif_cache_misses": 0,
                "native_dyht_endpoint_stbif_allocated_bytes": 0,
                "native_dyht_endpoint_state_bytes_elided": 0,
                "native_s7_endpoint_parameter_cache_hits": 0,
                "native_s7_endpoint_parameter_cache_misses": 0,
                "native_qkv_stbif_calls": 0,
                "native_s10_qkv_init_specialization_calls": 0,
                "native_s10_qkv_steady_specialization_calls": 0,
                "native_s10_qkv_legacy_aux_fallback_calls": 0,
                "native_qkv_s4_state_write_calls": 0,
                "native_qkv_stbif_producer_launches": 0,
                "native_qkv_stbif_state_reset_calls": 0,
                "native_qkv_stbif_state_allocations": 0,
                "native_qkv_stbif_workspace_allocations": 0,
                "native_qkv_stbif_allocated_bytes": 0,
                "native_qkv_stbif_cache_hits": 0,
                "native_qkv_stbif_cache_misses": 0,
                "native_qkv_stbif_code_elements": 0,
                "native_qkv_stbif_aux_store_elements_elided": 0,
                "native_qkv_stbif_python_neuron_bypasses": 0,
                "native_w4_qkv_stbif_calls": 0,
                "native_w4_qkv_stbif_dense_writes_elided": 0,
                "s9_scheduler_calls": 0,
                "s9_tag_workspace_allocations": 0,
                "s9_tag_workspace_allocated_bytes": 0,
                "s9_dynamic_qkv_calls": 0,
                "s9_dynamic_binary_fc2_calls": 0,
                "operators": {},
            }
        )

    def _ensure_native_api(self) -> Dict[str, Any]:
        if self._native_api is not None:
            return self._native_api
        try:
            if __package__:
                from .torch_extension import (  # type: ignore[import-not-found]
                    PackedA2,
                    W4A2STBIFPackWorkspace,
                    W4A2STBIFState,
                    native_available,
                    pack_w4,
                    pack_w5,
                    w4a2_linear,
                    w4a2_linear_packed,
                    w4a2_linear_packed_endpoint_stbif,
                    w4a2_linear_packed_s81_out,
                    w4a2_linear_packed_s8_csr_out,
                    w4a2_linear_packed_s8_rowslab_out,
                    w4a2_linear_packed_s83_rowslab_out,
                    w4a2_linear_packed_s8_out,
                    w4a2_linear_packed_s8_segments_out,
                    w4a2_linear_packed_stbif,
                    w4a2_linear_with_stats,
                    w4a1_linear_packed,
                    w4a1_linear_packed_adaptive,
                    s9_schedule_packed_,
                    s9_retained_commit_batched_,
                    s9_rollback_batched_,
                    w5a2_linear,
                    w5a2_linear_packed,
                    w5a2_linear_with_stats,
                )
            else:
                from torch_extension import (  # type: ignore[import-not-found]
                    PackedA2,
                    W4A2STBIFPackWorkspace,
                    W4A2STBIFState,
                    native_available,
                    pack_w4,
                    pack_w5,
                    w4a2_linear,
                    w4a2_linear_packed,
                    w4a2_linear_packed_endpoint_stbif,
                    w4a2_linear_packed_s81_out,
                    w4a2_linear_packed_s8_csr_out,
                    w4a2_linear_packed_s8_rowslab_out,
                    w4a2_linear_packed_s83_rowslab_out,
                    w4a2_linear_packed_s8_out,
                    w4a2_linear_packed_s8_segments_out,
                    w4a2_linear_packed_stbif,
                    w4a2_linear_with_stats,
                    w4a1_linear_packed,
                    w4a1_linear_packed_adaptive,
                    s9_schedule_packed_,
                    s9_retained_commit_batched_,
                    s9_rollback_batched_,
                    w5a2_linear,
                    w5a2_linear_packed,
                    w5a2_linear_with_stats,
                )
        except Exception as error:
            raise RuntimeError(
                f"{self.bitpack_backend} was requested but its CUDA extension API "
                "could not be imported"
            ) from error
        try:
            available = native_available()
        except Exception as error:
            raise RuntimeError(
                f"{self.bitpack_backend} availability check failed"
            ) from error
        if not available:
            raise RuntimeError(
                f"{self.bitpack_backend} was requested but CUDA/native build support "
                "is unavailable"
            )
        if self.native_weight_bits == 4:
            pack_weight = pack_w4
            linear = w4a2_linear
            linear_packed = w4a2_linear_packed
            linear_packed_endpoint_stbif = (
                w4a2_linear_packed_endpoint_stbif
            )
            linear_packed_s81_out = w4a2_linear_packed_s81_out
            linear_packed_s8_csr_out = w4a2_linear_packed_s8_csr_out
            linear_packed_s8_rowslab_out = (
                w4a2_linear_packed_s8_rowslab_out
            )
            linear_packed_s83_rowslab_out = (
                w4a2_linear_packed_s83_rowslab_out
            )
            linear_packed_s8_out = w4a2_linear_packed_s8_out
            linear_packed_s8_segments_out = (
                w4a2_linear_packed_s8_segments_out
            )
            linear_with_stats = w4a2_linear_with_stats
            linear_packed_stbif = w4a2_linear_packed_stbif
            linear_packed_a1 = w4a1_linear_packed
            linear_packed_adaptive = w4a1_linear_packed_adaptive
            s9_scheduler = s9_schedule_packed_
            s9_retained_commit_batched = s9_retained_commit_batched_
            s9_rollback_batched = s9_rollback_batched_
            packed_stbif_state = W4A2STBIFState
            packed_stbif_workspace = W4A2STBIFPackWorkspace
        elif self.native_weight_bits == 5:
            pack_weight = pack_w5
            linear = w5a2_linear
            linear_packed = w5a2_linear_packed
            linear_packed_endpoint_stbif = None
            linear_packed_s81_out = None
            linear_packed_s8_csr_out = None
            linear_packed_s8_rowslab_out = None
            linear_packed_s83_rowslab_out = None
            linear_packed_s8_out = None
            linear_packed_s8_segments_out = None
            linear_with_stats = w5a2_linear_with_stats
            linear_packed_stbif = None
            linear_packed_a1 = None
            linear_packed_adaptive = None
            s9_scheduler = None
            s9_retained_commit_batched = None
            s9_rollback_batched = None
            packed_stbif_state = None
            packed_stbif_workspace = None
        else:
            raise RuntimeError("native weight API requested for a transport backend")
        self._native_api = {
            "PackedA2": PackedA2,
            "pack_weight": pack_weight,
            "linear": linear,
            "linear_packed": linear_packed,
            "linear_packed_endpoint_stbif": linear_packed_endpoint_stbif,
            "linear_packed_s81_out": linear_packed_s81_out,
            "linear_packed_s8_csr_out": linear_packed_s8_csr_out,
            "linear_packed_s8_rowslab_out": linear_packed_s8_rowslab_out,
            "linear_packed_s83_rowslab_out": linear_packed_s83_rowslab_out,
            "linear_packed_s8_out": linear_packed_s8_out,
            "linear_packed_s8_segments_out": (
                linear_packed_s8_segments_out
            ),
            "linear_with_stats": linear_with_stats,
            "linear_packed_stbif": linear_packed_stbif,
            "linear_packed_a1": linear_packed_a1,
            "linear_packed_adaptive": linear_packed_adaptive,
            "s9_scheduler": s9_scheduler,
            "s9_retained_commit_batched": s9_retained_commit_batched,
            "s9_rollback_batched": s9_rollback_batched,
            "packed_stbif_state": packed_stbif_state,
            "packed_stbif_workspace": packed_stbif_workspace,
        }
        return self._native_api

    def _ensure_native_stbif_api(self) -> Dict[str, Any]:
        if self._native_stbif_api is not None:
            return self._native_stbif_api
        try:
            if __package__:
                from .torch_extension.stbif_pack import (  # type: ignore[import-not-found]
                    STBIFPackWorkspace,
                    STBIFState,
                    load_stbif_pack_extension,
                    stbif_pack_step,
                )
            else:
                from torch_extension.stbif_pack import (  # type: ignore[import-not-found]
                    STBIFPackWorkspace,
                    STBIFState,
                    load_stbif_pack_extension,
                    stbif_pack_step,
                )
        except Exception as error:
            raise RuntimeError(
                "native_stbif_pack was requested but its CUDA extension API "
                "could not be imported"
            ) from error
        try:
            load_stbif_pack_extension()
        except Exception as error:
            raise RuntimeError(
                "native_stbif_pack extension could not be loaded"
            ) from error
        self._native_stbif_api = {
            "State": STBIFState,
            "Workspace": STBIFPackWorkspace,
            "step": stbif_pack_step,
        }
        return self._native_stbif_api

    def _ensure_native_dyht_stbif_api(self) -> Dict[str, Any]:
        if self._native_dyht_stbif_api is not None:
            return self._native_dyht_stbif_api
        try:
            if __package__:
                from .torch_extension.dyht_stbif_pack import (  # type: ignore[import-not-found]
                    DyHTSTBIFPackState,
                    dyht_stbif_pack_step,
                    load_dyht_stbif_pack_extension,
                )
            else:
                from torch_extension.dyht_stbif_pack import (  # type: ignore[import-not-found]
                    DyHTSTBIFPackState,
                    dyht_stbif_pack_step,
                    load_dyht_stbif_pack_extension,
                )
        except Exception as error:
            raise RuntimeError(
                "native DyHT ST-BIF fusion was requested but its CUDA "
                "extension API could not be imported"
            ) from error
        try:
            load_dyht_stbif_pack_extension()
        except Exception as error:
            raise RuntimeError(
                "native DyHT ST-BIF extension could not be loaded"
            ) from error
        self._native_dyht_stbif_api = {
            "State": DyHTSTBIFPackState,
            "step": dyht_stbif_pack_step,
        }
        return self._native_dyht_stbif_api

    def _ensure_native_dyht_endpoint_stbif_api(self) -> Dict[str, Any]:
        if self._native_dyht_endpoint_stbif_api is not None:
            return self._native_dyht_endpoint_stbif_api
        try:
            if __package__:
                from .torch_extension.dyht_stbif_pack import (  # type: ignore[import-not-found]
                    DyHTEndpointSTBIFPackState,
                    dyht_endpoint_residual_mean_stbif_step,
                    dyht_endpoint_stbif_pack_step,
                    load_dyht_stbif_pack_extension,
                )
            else:
                from torch_extension.dyht_stbif_pack import (  # type: ignore[import-not-found]
                    DyHTEndpointSTBIFPackState,
                    dyht_endpoint_residual_mean_stbif_step,
                    dyht_endpoint_stbif_pack_step,
                    load_dyht_stbif_pack_extension,
                )
        except Exception as error:
            raise RuntimeError(
                "S7 endpoint DyHT ST-BIF fusion was requested but its CUDA "
                "extension API could not be imported"
            ) from error
        try:
            load_dyht_stbif_pack_extension()
        except Exception as error:
            raise RuntimeError(
                "S7 endpoint DyHT ST-BIF extension could not be loaded"
            ) from error
        self._native_dyht_endpoint_stbif_api = {
            "State": DyHTEndpointSTBIFPackState,
            "step": dyht_endpoint_stbif_pack_step,
            "residual_mean_step": dyht_endpoint_residual_mean_stbif_step,
        }
        return self._native_dyht_endpoint_stbif_api

    def _ensure_native_w4_proj_residual_dyht_stbif_api(
        self,
    ) -> Dict[str, Any]:
        if self._native_w4_proj_residual_dyht_stbif_api is not None:
            return self._native_w4_proj_residual_dyht_stbif_api
        try:
            if __package__:
                from .torch_extension.w4_residual_dyht_stbif import (  # type: ignore[import-not-found]
                    W4ResidualDyHTSTBIFState,
                    W4ResidualDyHTSTBIFWorkspace,
                    load_w4_residual_dyht_stbif_extension,
                    w4_residual_dyht_stbif_step,
                )
            else:
                from torch_extension.w4_residual_dyht_stbif import (  # type: ignore[import-not-found]
                    W4ResidualDyHTSTBIFState,
                    W4ResidualDyHTSTBIFWorkspace,
                    load_w4_residual_dyht_stbif_extension,
                    w4_residual_dyht_stbif_step,
                )
        except Exception as error:
            raise RuntimeError(
                "native W4 projection/residual/DyHT/ST-BIF fusion was "
                "requested but its CUDA extension API could not be imported"
            ) from error
        try:
            load_w4_residual_dyht_stbif_extension()
        except Exception as error:
            raise RuntimeError(
                "native W4 projection/residual/DyHT/ST-BIF extension could "
                "not be loaded"
            ) from error
        self._native_w4_proj_residual_dyht_stbif_api = {
            "State": W4ResidualDyHTSTBIFState,
            "Workspace": W4ResidualDyHTSTBIFWorkspace,
            "step": w4_residual_dyht_stbif_step,
        }
        return self._native_w4_proj_residual_dyht_stbif_api

    def _ensure_native_fc2_exact_sparse_api(self) -> Dict[str, Any]:
        if self._native_fc2_exact_sparse_api is not None:
            return self._native_fc2_exact_sparse_api
        try:
            if __package__:
                from .torch_extension.fc2_exact_sparse import (  # type: ignore[import-not-found]
                    fc2_exact_sparse_out,
                    load_fc2_exact_sparse_extension,
                )
            else:
                from torch_extension.fc2_exact_sparse import (  # type: ignore[import-not-found]
                    fc2_exact_sparse_out,
                    load_fc2_exact_sparse_extension,
                )
        except Exception as error:
            raise RuntimeError(
                "native exact-sparse FC2 T4 was requested but its CUDA "
                "extension API could not be imported"
            ) from error
        try:
            load_fc2_exact_sparse_extension()
        except Exception as error:
            raise RuntimeError(
                "native exact-sparse FC2 T4 extension could not be loaded"
            ) from error
        self._native_fc2_exact_sparse_api = {
            "linear_out": fc2_exact_sparse_out,
        }
        return self._native_fc2_exact_sparse_api

    def _ensure_native_qkv_stbif_api(self) -> Dict[str, Any]:
        if self._native_qkv_stbif_api is not None:
            return self._native_qkv_stbif_api
        try:
            if __package__:
                from .torch_extension.native_qkv_stbif import (  # type: ignore[import-not-found]
                    empty_qkv_stbif_state,
                    load_native_qkv_stbif_extension,
                    make_qkv_stbif_config,
                    output_workspace_bytes,
                    persistent_state_bytes,
                    qkv_stbif_step_,
                    reset_qkv_stbif_state_,
                    w4a2_qkv_stbif_step_,
                )
            else:
                from torch_extension.native_qkv_stbif import (  # type: ignore[import-not-found]
                    empty_qkv_stbif_state,
                    load_native_qkv_stbif_extension,
                    make_qkv_stbif_config,
                    output_workspace_bytes,
                    persistent_state_bytes,
                    qkv_stbif_step_,
                    reset_qkv_stbif_state_,
                    w4a2_qkv_stbif_step_,
                )
        except Exception as error:
            raise RuntimeError(
                "native_qkv_stbif was requested but its CUDA extension API "
                "could not be imported"
            ) from error
        try:
            load_native_qkv_stbif_extension()
        except Exception as error:
            raise RuntimeError(
                "native_qkv_stbif extension could not be loaded"
            ) from error
        self._native_qkv_stbif_api = {
            "empty_state": empty_qkv_stbif_state,
            "make_config": make_qkv_stbif_config,
            "state_bytes": persistent_state_bytes,
            "workspace_bytes": output_workspace_bytes,
            "step": qkv_stbif_step_,
            "w4a2_step": w4a2_qkv_stbif_step_,
            "reset": reset_qkv_stbif_state_,
        }
        return self._native_qkv_stbif_api

    @property
    def native_aa_enabled(self) -> bool:
        return self.native_aa_mode != "disabled"

    @property
    def native_qkv_stbif_enabled(self) -> bool:
        return self.native_qkv_stbif

    @property
    def native_w4_qkv_stbif_enabled(self) -> bool:
        return self.native_w4_qkv_stbif

    @property
    def native_dyht_stbif_enabled(self) -> bool:
        return self.native_dyht_stbif

    @property
    def native_dyht_endpoint_stbif_enabled(self) -> bool:
        return (
            self.native_dyht_stbif
            and self.snn_opt_variant in {
                "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
            }
        )

    @property
    def native_aa_output_pack_enabled(self) -> bool:
        return self.native_aa_output_pack

    @property
    def s10_3_aa_int4_enabled(self) -> bool:
        return self.s10_3_aa_int4

    @property
    def native_w4_fc1_stbif_enabled(self) -> bool:
        return self.native_w4_fc1_stbif

    @property
    def native_w4_proj_residual_dyht_stbif_enabled(self) -> bool:
        return self.native_w4_proj_residual_dyht_stbif

    @property
    def native_fc2_exact_sparse_t4_enabled(self) -> bool:
        return self.native_fc2_exact_sparse_t4

    def seal_native_caches(self) -> None:
        """Forbid lazy native state/workspace creation after warmup."""

        self._native_caches_sealed = True

    def native_stbif_should_fuse(self, name: str) -> bool:
        return self.native_stbif_pack and native_stbif_consumer(name) is not None

    def native_dyht_stbif_should_fuse(self, name: str) -> bool:
        if self.snn_opt_variant in {
            "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8", "S8.1", "S8.3"
        }:
            return False
        if self.native_dyht_stbif and name.endswith("fc_norm.1"):
            # Dense-output mode: the classifier head consumes the fp32 spike
            # directly, so no packed-frame consumer mapping is required. This
            # replaces the last eager-Python ST-BIF chain (~18 launches/step).
            return True
        mapped = native_stbif_consumer(name)
        return (
            self.native_dyht_stbif
            and mapped is not None
            and mapped[1] == "identity"
            and (name.endswith(".norm1.1") or name.endswith(".norm2.1"))
            and not (
                self.native_w4_proj_residual_dyht_stbif
                and not self.s753_fused_endpoints
                and name.endswith(".norm2.1")
            )
        )

    def native_dyht_endpoint_stbif_should_fuse(self, name: str) -> bool:
        if not self.native_dyht_endpoint_stbif_enabled:
            return False
        if name.endswith("fc_norm.1"):
            return True
        mapped = native_stbif_consumer(name)
        return (
            mapped is not None
            and mapped[1] == "identity"
            and (name.endswith(".norm1.1") or name.endswith(".norm2.1"))
            and not (
                self.native_w4_proj_residual_dyht_stbif
                and not self.s753_fused_endpoints
                and name.endswith(".norm2.1")
            )
        )

    def native_aa_output_pack_should_fuse(self, name: str) -> bool:
        mapped = native_stbif_consumer(name)
        return (
            self.native_aa_output_pack
            and mapped is not None
            and mapped[1] == "heads_to_channels"
            and name.endswith(".attn.after_attn_quan")
        )

    def native_w4_fc1_stbif_should_fuse(
        self, linear_name: str, producer_name: str
    ) -> bool:
        mapped = native_stbif_consumer(producer_name)
        return (
            self.native_w4_fc1_stbif
            and linear_name.endswith(".mlp.fc1")
            and producer_name.endswith(".mlp.act.1")
            and mapped is not None
            and mapped[0].endswith(".mlp.fc2.0")
            and native_stbif_producer(linear_name) is not None
        )

    @staticmethod
    def _fc2_block_index(name: str) -> Optional[int]:
        parts = name.split(".")
        for index in range(len(parts) - 1):
            if parts[index] != "blocks":
                continue
            try:
                return int(parts[index + 1])
            except ValueError:
                return None
        return None

    def native_fc2_exact_sparse_t4_should_use(
        self, name: str, timestep: Optional[int]
    ) -> bool:
        block_index = self._fc2_block_index(name)
        return (
            self.native_fc2_exact_sparse_t4
            and self.spec.name == "snn_sparse_bitpack"
            and timestep == 3
            and name.endswith(".mlp.fc2.0")
            and block_index in NATIVE_FC2_EXACT_SPARSE_T4_ALLOWLIST
        )

    def native_w4_proj_residual_dyht_stbif_should_fuse(
        self,
        linear_name: str,
        output_name: str,
        output_consumer: str,
    ) -> bool:
        projection_suffix = ".attn.proj"
        if (
            not self.native_w4_proj_residual_dyht_stbif
            or (
                self.s753_fused_endpoints
                and not self.s753_fuse_projection
            )
            or not linear_name.endswith(projection_suffix)
        ):
            return False
        block_prefix = linear_name[: -len(projection_suffix)]
        mapped_input = native_stbif_producer(linear_name)
        mapped_output = native_stbif_consumer(output_name)
        return (
            mapped_input == block_prefix + ".attn.after_attn_quan"
            and output_name == block_prefix + ".norm2.1"
            and output_consumer == block_prefix + ".mlp.fc1"
            and mapped_output is not None
            and mapped_output == (output_consumer, "identity")
        )

    def native_w4_fc2_next_norm1_should_fuse(
        self,
        linear_name: str,
        output_name: str,
        output_consumer: str,
    ) -> bool:
        """Select the 11 FC2 boundaries followed by another block norm1."""

        if not self.s753_fuse_fc2_next_norm1 or not linear_name.endswith(
            ".mlp.fc2.0"
        ):
            return False
        block_index = self._fc2_block_index(linear_name)
        if block_index is None or block_index >= 11:
            return False
        block_prefix = linear_name[: -len(".mlp.fc2.0")]
        model_prefix = block_prefix[: block_prefix.rfind("blocks.")]
        expected_output = f"{model_prefix}blocks.{block_index + 1}.norm1.1"
        expected_consumer = f"{model_prefix}blocks.{block_index + 1}.attn.qkv"
        return (
            output_name == expected_output
            and output_consumer == expected_consumer
            and native_stbif_producer(linear_name)
            == block_prefix + ".mlp.act.1"
            and native_stbif_consumer(output_name)
            == (output_consumer, "identity")
        )

    def native_w4_fc2_next_norm1_should_defer(self, linear_name: str) -> bool:
        block_index = self._fc2_block_index(linear_name)
        return bool(
            self.s753_fuse_fc2_next_norm1
            and linear_name.endswith(".mlp.fc2.0")
            and block_index is not None
            and block_index < 11
        )

    @staticmethod
    def _tensor_bytes(tensor: torch.Tensor) -> int:
        return tensor.numel() * tensor.element_size()

    @torch.inference_mode()
    def reset_native_stbif(self, name: str) -> None:
        # fc_norm.1 is a dense-output DyHT producer with no packed consumer, so it
        # passes only the DyHT gate; gating reset on the plain-STBIF fuse test
        # alone left its state un-reset across requests (caught as a second-image
        # logit divergence in the fc_norm fusion gate).
        if not (
            self.native_stbif_should_fuse(name)
            or self.native_dyht_stbif_should_fuse(name)
            or self.native_dyht_endpoint_stbif_should_fuse(name)
        ):
            return
        self._count("native_stbif_state_reset_calls", name)
        slot = self._native_stbif_slots.get(name)
        if slot is not None:
            # The next producer kernel initializes V=0.5/T=0 in registers.
            # No reset kernel or allocation is placed inside request timing.
            slot["state"].reset_()
        dyht_slot = self._native_dyht_stbif_slots.get(name)
        if dyht_slot is not None:
            # The fused t0 launch overwrites all four recurrent tensors.
            dyht_slot["state"].reset_()
        endpoint_slot = self._native_dyht_endpoint_stbif_slots.get(name)
        if endpoint_slot is not None:
            # The S7 t0 launch overwrites cumulative input and int8 tracer.
            endpoint_slot["state"].reset_()
        projection_slot = (
            self._native_w4_proj_residual_dyht_stbif_slots.get(name)
        )
        if projection_slot is not None:
            # The first current-step launch overwrites all four state tensors.
            projection_slot["state"].reset_()
        mapped = native_stbif_consumer(name)
        if mapped is not None:
            self._native_stbif_pending.pop(mapped[0], None)

    @torch.inference_mode()
    def finalize_s9_rollback(self) -> None:
        """Commit all gated FC1 states before the next timestep."""

        if not self.s9_defer_rollback:
            return
        entries = self._s9_deferred_rollbacks
        if len(entries) != 12:
            raise RuntimeError(
                f"S9 deferred rollback expected 12 FC2 consumers, got {len(entries)}"
            )
        retained_commit = self._ensure_native_api()[
            "s9_retained_commit_batched"
        ]
        if retained_commit is None:
            raise RuntimeError("S9 batched retained-commit API is unavailable")
        retained_commit(
            [entry[0] for entry in entries],
            [entry[1] for entry in entries],
            [entry[2] for entry in entries],
            [entry[3] for entry in entries],
        )
        entries.clear()

    def native_stbif_step(
        self,
        name: str,
        input_delta: torch.Tensor,
        *,
        threshold: float,
        qmin: int,
        qmax: int,
    ) -> torch.Tensor:
        mapped = native_stbif_consumer(name)
        if not self.native_stbif_pack or mapped is None:
            raise RuntimeError(f"{name!r} is not a fused ST-BIF AW producer")
        consumer_name, output_layout = mapped
        if consumer_name in self._native_stbif_pending:
            raise RuntimeError(
                f"fused ST-BIF producer {name!r} overwrote an unconsumed frame"
            )
        if input_delta.device.type != "cuda" or input_delta.dtype not in (
            torch.float32,
            torch.float16,
        ):
            raise TypeError(
                "native_stbif_pack requires CUDA float32 or float16 producer input "
                f"for {name!r}"
            )
        if not input_delta.is_contiguous() and output_layout != "heads_to_channels":
            raise TypeError(
                "non-contiguous native ST-BIF input is only supported for the "
                f"[B,H,N,D] projection producer, not {name!r}"
            )
        if not isinstance(threshold, float) or not threshold > 0:
            raise ValueError(f"invalid ST-BIF threshold for {name!r}")

        api = self._ensure_native_stbif_api()
        slot_key = (
            tuple(input_delta.shape),
            input_delta.device.type,
            input_delta.device.index,
            input_delta.dtype,
            output_layout,
        )
        slot = self._native_stbif_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"native ST-BIF producer cache miss after warmup for {name!r}"
                )
            state = api["State"](
                voltage=torch.empty(
                    input_delta.shape,
                    device=input_delta.device,
                    dtype=input_delta.dtype,
                ),
                tracer=torch.empty(
                    input_delta.shape,
                    device=input_delta.device,
                    dtype=(
                        torch.int8
                        if input_delta.dtype == torch.float16
                        else torch.float32
                    ),
                ),
                current_step=0,
            )
            workspace = api["Workspace"].create(
                input_delta, output_layout=output_layout
            )
            linear_token = (
                workspace.spike
                if output_layout == "identity"
                else torch.empty(
                    workspace.packed_shape,
                    device=input_delta.device,
                    dtype=input_delta.dtype,
                )
            )
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "linear_token": linear_token,
            }
            self._native_stbif_slots[name] = slot
            self._count("native_stbif_state_allocations", name)
            self._count("native_stbif_workspace_allocations", name)
            tensors = (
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
            )
            allocated_bytes = sum(self._tensor_bytes(tensor) for tensor in tensors)
            if linear_token is not workspace.spike:
                allocated_bytes += self._tensor_bytes(linear_token)
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes

        producer_timestep = int(slot["state"].current_step)
        is_signaware_fc2 = (
            self.spec.sparsity
            and consumer_name.endswith(".mlp.fc2.0")
            and select_native_aw_sparse(
                self.native_aw_sparse_policy,
                consumer_name,
                producer_timestep,
            )
        )
        produced = api["step"](
            input_delta,
            slot["state"],
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=slot["workspace"],
            emit_dense=False,
            emit_fine=is_signaware_fc2,
            build_coarse=False,
        )
        native_api = self._ensure_native_api()
        frame = produced.packed
        native_frame = native_api["PackedA2"](
            positive=frame.positive,
            negative=frame.negative,
            coarse_flags=frame.coarse_flags,
            fine_flags=frame.fine_flags,
            positive_fine_flags=frame.positive_fine_flags,
            negative_fine_flags=frame.negative_fine_flags,
            tile_list=frame.tile_list,
            tile_count=frame.tile_count,
            input_shape=frame.input_shape,
            rows=frame.rows,
            in_features=frame.in_features,
            padded_rows=frame.padded_rows,
            padded_in_features=frame.padded_in_features,
            activation_scale=frame.activation_scale,
        )
        self._native_stbif_pending[consumer_name] = {
            "producer": name,
            "frame": native_frame,
            "linear_token": slot["linear_token"],
            "signaware": is_signaware_fc2,
            "timestep": producer_timestep,
        }
        self._count("spike_calls", name)
        self._count("native_bitpack_boundary_calls", name)
        self._count("native_stbif_calls", name)
        self._count("native_stbif_cache_stores", name)
        self.counters["native_stbif_producer_launches"] = int(
            self.counters["native_stbif_producer_launches"]
        ) + 1
        self.counters["native_stbif_dense_writes_elided"] = int(
            self.counters["native_stbif_dense_writes_elided"]
        ) + input_delta.numel()
        if is_signaware_fc2:
            self._count("native_stbif_fine_metadata_calls", name)
        self._count("native_activation_pack_calls", name)
        packed_bytes = 2 * native_frame.padded_rows * (
            native_frame.padded_in_features // 8
        )
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + packed_bytes
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + native_frame.rows * native_frame.in_features
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + packed_bytes // 4
        layers = self.metadata["native_stbif_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "consumer": consumer_name,
            "input_dtype": str(input_delta.dtype).removeprefix("torch."),
            "voltage_dtype": str(
                slot["state"].voltage.dtype
            ).removeprefix("torch."),
            "tracer_dtype": str(
                slot["state"].tracer.dtype
            ).removeprefix("torch."),
            "output_layout": output_layout,
            "threshold": threshold,
            "qmin": qmin,
            "qmax": qmax,
            "dense_spike_write": "elided",
            "fine_metadata": is_signaware_fc2,
            "coarse_compaction": False,
        }
        return slot["linear_token"]

    def native_dyht_endpoint_stbif_step(
        self,
        name: str,
        input_delta: torch.Tensor,
        *,
        scale_over_threshold: torch.Tensor,
        endpoint_bias: torch.Tensor,
        threshold: float,
        qmin: int,
        qmax: int,
        timestep: int,
        schedule_source: str,
        residual_in: Optional[torch.Tensor] = None,
        residual_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advance the shared S7 endpoint recurrence and publish packed A2."""

        if (residual_in is None) != (residual_out is None):
            raise ValueError(
                "residual_in and residual_out must be provided together"
            )
        if residual_in is not None and (
            residual_in.shape != input_delta.shape
            or not residual_in.is_contiguous()
            or residual_out.shape != input_delta.shape
            or not residual_out.is_contiguous()
        ):
            raise TypeError(
                "fused residual tensors must be contiguous and match input_delta"
            )

        dense_only = name.endswith("fc_norm.1")
        original_shape = input_delta.shape
        if dense_only and input_delta.ndim == 2:
            input_delta = input_delta.unsqueeze(1)
            if residual_in is not None:
                residual_in = residual_in.unsqueeze(1)
                residual_out = residual_out.unsqueeze(1)
        if not self.native_dyht_endpoint_stbif_should_fuse(name):
            raise RuntimeError(
                f"{name!r} is not an S7 endpoint DyHT ST-BIF producer"
            )
        if dense_only:
            consumer_name = None
        else:
            mapped = native_stbif_consumer(name)
            if mapped is None or mapped[1] != "identity":
                raise RuntimeError(
                    f"S7 endpoint producer {name!r} requires identity layout"
                )
            consumer_name = mapped[0]
            if consumer_name in self._native_stbif_pending:
                raise RuntimeError(
                    f"S7 endpoint producer {name!r} overwrote an unconsumed frame"
                )
        if (
            input_delta.device.type != "cuda"
            or input_delta.dtype != torch.float16
            or input_delta.ndim != 3
            or not input_delta.is_contiguous()
        ):
            raise TypeError(
                "S7 endpoint DyHT ST-BIF requires contiguous CUDA float16 "
                f"[B,N,C] producer input for {name!r}"
            )
        if timestep < 0 or timestep >= endpoint_bias.shape[0]:
            raise ValueError(
                f"S7 timestep {timestep} is outside endpoint table "
                f"[0,{endpoint_bias.shape[0]}) for {name!r}"
            )

        parameter_key = (
            self._native_cache_key(scale_over_threshold),
            self._native_cache_key(endpoint_bias),
        )
        cached_parameters = self._native_s7_endpoint_parameter_cache.get(name)
        if cached_parameters is None or cached_parameters[0] != parameter_key:
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S7 endpoint parameter cache miss after warmup for {name!r}"
                )
            cached_parameters = (
                parameter_key,
                scale_over_threshold.to(dtype=torch.float16).contiguous(),
                endpoint_bias.to(dtype=torch.float16).contiguous(),
            )
            self._native_s7_endpoint_parameter_cache[name] = cached_parameters
            self._count("native_s7_endpoint_parameter_cache_misses", name)
        else:
            self._count("native_s7_endpoint_parameter_cache_hits", name)
        scale_over_threshold, endpoint_bias = cached_parameters[1:]

        api = self._ensure_native_dyht_endpoint_stbif_api()
        stbif_api = self._ensure_native_stbif_api()
        slot_key = (
            tuple(input_delta.shape),
            input_delta.device.type,
            input_delta.device.index,
            input_delta.dtype,
            self._native_cache_key(scale_over_threshold),
            self._native_cache_key(endpoint_bias),
            float(threshold),
            int(qmin),
            int(qmax),
        )
        slot = self._native_dyht_endpoint_stbif_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", name)
            self._count("native_dyht_endpoint_stbif_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    "S7 endpoint producer cache miss after warmup "
                    f"for {name!r}"
                )
            state = api["State"].create(input_delta)
            workspace = stbif_api["Workspace"].create(
                input_delta, output_layout="identity"
            )
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "linear_token": workspace.spike,
            }
            self._native_dyht_endpoint_stbif_slots[name] = slot
            self._count("native_stbif_state_allocations", name)
            self._count("native_stbif_workspace_allocations", name)
            self._count("native_dyht_endpoint_stbif_state_allocations", name)
            self._count(
                "native_dyht_endpoint_stbif_workspace_allocations", name
            )
            tensors = (
                state.cumulative_input,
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
            )
            allocated_bytes = sum(
                self._tensor_bytes(tensor) for tensor in tensors
            )
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes
            self.counters["native_dyht_endpoint_stbif_allocated_bytes"] = int(
                self.counters["native_dyht_endpoint_stbif_allocated_bytes"]
            ) + allocated_bytes
            self.counters["native_dyht_endpoint_state_bytes_elided"] = int(
                self.counters["native_dyht_endpoint_state_bytes_elided"]
            ) + input_delta.numel() * input_delta.element_size()
        else:
            self._count("native_dyht_endpoint_stbif_cache_hits", name)

        state = slot["state"]
        if int(state.current_step) != int(timestep):
            raise RuntimeError(
                f"S7 endpoint state for {name!r} expected timestep "
                f"{state.current_step}, got {timestep}"
            )
        produced = api["step"](
            input_delta,
            scale_over_threshold,
            endpoint_bias,
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=slot["workspace"],
            emit_dense=dense_only,
            emit_fine=False,
            build_coarse=False,
            residual_in=residual_in,
            residual_out=residual_out,
        )
        layers = self.metadata["native_dyht_endpoint_stbif_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "consumer": consumer_name,
            "channels": int(input_delta.shape[-1]),
            "timesteps": int(endpoint_bias.shape[0]),
            "threshold": float(threshold),
            "qmin": int(qmin),
            "qmax": int(qmax),
            "schedule_source": schedule_source,
            "kernel_symbol": "dyht_endpoint_stbif_pack_producer_kernel",
            "state": ["cumulative_input_fp16", "tracer_int8"],
            "state_transition": "exactly_one_timestep_per_call",
        }
        if dense_only:
            self._count("native_dyht_endpoint_stbif_dense_calls", name)
            self._count("native_dyht_endpoint_stbif_calls", name)
            return slot["workspace"].spike.reshape(original_shape)

        native_api = self._ensure_native_api()
        frame = produced.packed
        native_frame = native_api["PackedA2"](
            positive=frame.positive,
            negative=frame.negative,
            coarse_flags=frame.coarse_flags,
            fine_flags=frame.fine_flags,
            positive_fine_flags=frame.positive_fine_flags,
            negative_fine_flags=frame.negative_fine_flags,
            tile_list=frame.tile_list,
            tile_count=frame.tile_count,
            input_shape=frame.input_shape,
            rows=frame.rows,
            in_features=frame.in_features,
            padded_rows=frame.padded_rows,
            padded_in_features=frame.padded_in_features,
            activation_scale=frame.activation_scale,
        )
        self._native_stbif_pending[consumer_name] = {
            "producer": name,
            "frame": native_frame,
            "linear_token": slot["linear_token"],
            "signaware": False,
            "timestep": timestep,
        }

        self._count("spike_calls", name)
        self._count("native_bitpack_boundary_calls", name)
        self._count("native_stbif_calls", name)
        self._count("native_dyht_endpoint_stbif_calls", name)
        self._count("native_stbif_cache_stores", name)
        self.counters["native_stbif_producer_launches"] = int(
            self.counters["native_stbif_producer_launches"]
        ) + 1
        self.counters["native_stbif_dense_writes_elided"] = int(
            self.counters["native_stbif_dense_writes_elided"]
        ) + input_delta.numel()
        self.counters["native_dyht_baseline_launches_subsumed"] = int(
            self.counters["native_dyht_baseline_launches_subsumed"]
        ) + 7
        self._count("native_activation_pack_calls", name)
        packed_bytes = 2 * native_frame.padded_rows * (
            native_frame.padded_in_features // 8
        )
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + packed_bytes
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + native_frame.rows * native_frame.in_features
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + packed_bytes // 4

        return slot["linear_token"]

    def native_dyht_endpoint_residual_mean_step(
        self,
        name: str,
        residual: torch.Tensor,
        branch: torch.Tensor,
        *,
        scale_over_threshold: torch.Tensor,
        endpoint_bias: torch.Tensor,
        threshold: float,
        qmin: int,
        qmax: int,
        timestep: int,
        schedule_source: str,
    ) -> torch.Tensor:
        """Fuse the S7.3 final residual, token mean, and dense endpoint."""

        if self.snn_opt_variant not in {"S7.3", "S7.4", "S7.5"} or not name.endswith("fc_norm.1"):
            raise RuntimeError(
                f"{name!r} is not an S7.3 classifier-tail endpoint"
            )
        if not self.native_dyht_endpoint_stbif_should_fuse(name):
            raise RuntimeError(f"{name!r} does not enable the S7 endpoint")
        if (
            residual.device.type != "cuda"
            or residual.dtype != torch.float16
            or residual.ndim != 3
            or residual.shape[1] <= 1
            or not residual.is_contiguous()
            or branch.shape != residual.shape
            or branch.dtype != residual.dtype
            or branch.device != residual.device
            or not branch.is_contiguous()
        ):
            raise TypeError(
                "S7.3 classifier tail requires matching contiguous CUDA "
                "float16 [B,N,C] residual streams with N > 1"
            )
        if timestep < 0 or timestep >= endpoint_bias.shape[0]:
            raise ValueError(
                f"S7.3 timestep {timestep} is outside endpoint table "
                f"[0,{endpoint_bias.shape[0]}) for {name!r}"
            )

        parameter_key = (
            self._native_cache_key(scale_over_threshold),
            self._native_cache_key(endpoint_bias),
        )
        cached_parameters = self._native_s7_endpoint_parameter_cache.get(name)
        if cached_parameters is None or cached_parameters[0] != parameter_key:
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S7.3 endpoint parameter cache miss after warmup for {name!r}"
                )
            cached_parameters = (
                parameter_key,
                scale_over_threshold.to(dtype=torch.float16).contiguous(),
                endpoint_bias.to(dtype=torch.float16).contiguous(),
            )
            self._native_s7_endpoint_parameter_cache[name] = cached_parameters
            self._count("native_s7_endpoint_parameter_cache_misses", name)
        else:
            self._count("native_s7_endpoint_parameter_cache_hits", name)
        scale_over_threshold, endpoint_bias = cached_parameters[1:]

        api = self._ensure_native_dyht_endpoint_stbif_api()
        stbif_api = self._ensure_native_stbif_api()
        pooled_shape = (int(residual.shape[0]), 1, int(residual.shape[2]))
        slot_key = (
            "s73_residual_mean",
            tuple(residual.shape),
            residual.device.type,
            residual.device.index,
            residual.dtype,
            self._native_cache_key(scale_over_threshold),
            self._native_cache_key(endpoint_bias),
            float(threshold),
            int(qmin),
            int(qmax),
        )
        slot = self._native_dyht_endpoint_stbif_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", name)
            self._count("native_dyht_endpoint_stbif_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S7.3 classifier-tail cache miss after warmup for {name!r}"
                )
            pooled_like = torch.empty(
                pooled_shape, device=residual.device, dtype=residual.dtype
            )
            state = api["State"].create(pooled_like)
            workspace = stbif_api["Workspace"].create(
                pooled_like, output_layout="identity"
            )
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "linear_token": workspace.spike,
            }
            self._native_dyht_endpoint_stbif_slots[name] = slot
            self._count("native_stbif_state_allocations", name)
            self._count("native_stbif_workspace_allocations", name)
            self._count("native_dyht_endpoint_stbif_state_allocations", name)
            self._count(
                "native_dyht_endpoint_stbif_workspace_allocations", name
            )
            tensors = (
                state.cumulative_input,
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
            )
            allocated_bytes = sum(
                self._tensor_bytes(tensor) for tensor in tensors
            )
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes
            self.counters["native_dyht_endpoint_stbif_allocated_bytes"] = int(
                self.counters["native_dyht_endpoint_stbif_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("native_dyht_endpoint_stbif_cache_hits", name)

        state = slot["state"]
        if int(state.current_step) != int(timestep):
            raise RuntimeError(
                f"S7.3 endpoint state for {name!r} expected timestep "
                f"{state.current_step}, got {timestep}"
            )
        output = api["residual_mean_step"](
            residual,
            branch,
            scale_over_threshold,
            endpoint_bias[timestep],
            state,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=slot["workspace"],
        )
        layers = self.metadata["native_dyht_endpoint_stbif_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "consumer": None,
            "channels": int(residual.shape[-1]),
            "tokens_reduced": int(residual.shape[1]) - 1,
            "timesteps": int(endpoint_bias.shape[0]),
            "threshold": float(threshold),
            "qmin": int(qmin),
            "qmax": int(qmax),
            "schedule_source": schedule_source,
            "kernel_symbol": "dyht_endpoint_residual_mean_stbif_kernel_fp16",
            "fused_ops": [
                "final_residual_add_fp16",
                "non_cls_token_mean_fp32_accumulate_fp16_output",
                "dyht_endpoint_stbif",
            ],
            "state": ["cumulative_input_fp16", "tracer_int8"],
            "state_transition": "exactly_one_timestep_per_call",
        }
        self._count("native_dyht_endpoint_stbif_dense_calls", name)
        self._count("native_dyht_endpoint_stbif_calls", name)
        self._count("s73_classifier_tail_fused_calls", name)
        return output

    def native_dyht_stbif_step(
        self,
        name: str,
        input_delta: torch.Tensor,
        *,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        threshold: float,
        qmin: int,
        qmax: int,
        residual_in: Optional[torch.Tensor] = None,
        residual_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Advance one DyHT/ST-BIF state and publish its packed A2 frame.

        When ``residual_in``/``residual_out`` are given, the producer consumes the
        unsummed pair (residual stream, branch delta): it forms
        ``residual_in + input_delta`` in-kernel with the same single fp32 add the
        standalone ``at::add`` performed, uses the sum as its DyHT input, and stores
        it to ``residual_out`` for the next branch. Bit-exact; removes one launch
        per residual per timestep.
        """
        if (residual_in is None) != (residual_out is None):
            raise ValueError(
                "residual_in and residual_out must be provided together"
            )
        if residual_in is not None and (
            residual_in.shape != input_delta.shape
            or not residual_in.is_contiguous()
            or residual_out.shape != input_delta.shape
            or not residual_out.is_contiguous()
        ):
            raise TypeError(
                "fused residual tensors must be contiguous and match input_delta"
            )

        dense_only = name.endswith("fc_norm.1")
        original_shape = input_delta.shape
        if dense_only and input_delta.ndim == 2:
            input_delta = input_delta.unsqueeze(1)
            if residual_in is not None:
                residual_in = residual_in.unsqueeze(1)
                residual_out = residual_out.unsqueeze(1)
        if dense_only:
            if not self.native_dyht_stbif_should_fuse(name):
                raise RuntimeError(
                    f"{name!r} is not a fused DyHT ST-BIF producer"
                )
            consumer_name = None
        else:
            mapped = native_stbif_consumer(name)
            if not self.native_dyht_stbif_should_fuse(name) or mapped is None:
                raise RuntimeError(
                    f"{name!r} is not a fused DyHT ST-BIF producer"
                )
            consumer_name, output_layout = mapped
            if output_layout != "identity":
                raise RuntimeError(
                    f"fused DyHT ST-BIF producer {name!r} requires identity layout"
                )
            if consumer_name in self._native_stbif_pending:
                raise RuntimeError(
                    f"fused DyHT ST-BIF producer {name!r} overwrote an "
                    "unconsumed frame"
                )
        expected_dtype = (
            (
                torch.float16
                if self.snn_opt_variant in {
                    "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                    "S8", "S8.1", "S8.3",
                }
                else torch.float32
            )
        )
        if (
            input_delta.device.type != "cuda"
            or input_delta.dtype != expected_dtype
            or input_delta.ndim != 3
            or not input_delta.is_contiguous()
        ):
            raise TypeError(
                "native DyHT ST-BIF requires contiguous CUDA "
                f"{expected_dtype} [B,N,C] producer input for {name!r}"
            )

        if self.snn_opt_variant in {
            "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
            "S8.1", "S8.3",
        }:
            parameter_key = (
                self._native_cache_key(alpha),
                self._native_cache_key(beta),
                self._native_cache_key(gamma),
            )
            cached_parameters = self._native_s4_dyht_parameter_cache.get(name)
            if (
                cached_parameters is None
                or cached_parameters[0] != parameter_key
            ):
                if self._native_caches_sealed:
                    raise RuntimeError(
                        f"S4 DyHT parameter cache miss after warmup for {name!r}"
                    )
                cached_parameters = (
                    parameter_key,
                    alpha.to(dtype=torch.float16).contiguous(),
                    beta.to(dtype=torch.float16).contiguous(),
                    gamma.to(dtype=torch.float16).contiguous(),
                )
                self._native_s4_dyht_parameter_cache[name] = cached_parameters
                self._count("native_s4_dyht_parameter_cache_misses", name)
            else:
                self._count("native_s4_dyht_parameter_cache_hits", name)
            alpha, beta, gamma = cached_parameters[1:]

        api = self._ensure_native_dyht_stbif_api()
        stbif_api = self._ensure_native_stbif_api()
        slot_key = (
            tuple(input_delta.shape),
            input_delta.device.type,
            input_delta.device.index,
            input_delta.dtype,
            self._native_cache_key(alpha),
            self._native_cache_key(beta),
            self._native_cache_key(gamma),
            float(threshold),
            int(qmin),
            int(qmax),
        )
        slot = self._native_dyht_stbif_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", name)
            self._count("native_dyht_stbif_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    "native DyHT ST-BIF producer cache miss after warmup "
                    f"for {name!r}"
                )
            state = api["State"].create(input_delta)
            workspace = stbif_api["Workspace"].create(
                input_delta, output_layout="identity"
            )
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "linear_token": workspace.spike,
            }
            self._native_dyht_stbif_slots[name] = slot
            self._count("native_stbif_state_allocations", name)
            self._count("native_stbif_workspace_allocations", name)
            self._count("native_dyht_stbif_state_allocations", name)
            self._count("native_dyht_stbif_workspace_allocations", name)
            tensors = (
                state.cumulative_input,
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
            )
            allocated_bytes = sum(self._tensor_bytes(tensor) for tensor in tensors)
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes
            self.counters["native_dyht_stbif_allocated_bytes"] = int(
                self.counters["native_dyht_stbif_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("native_dyht_stbif_cache_hits", name)

        producer_timestep = int(slot["state"].current_step)
        produced = api["step"](
            input_delta,
            alpha,
            beta,
            gamma,
            slot["state"],
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            workspace=slot["workspace"],
            emit_dense=dense_only,
            emit_fine=False,
            build_coarse=False,
            residual_in=residual_in,
            residual_out=residual_out,
        )
        if dense_only:
            self._count("native_dyht_stbif_dense_calls", name)
            return slot["workspace"].spike.reshape(original_shape)
        native_api = self._ensure_native_api()
        frame = produced.packed
        native_frame = native_api["PackedA2"](
            positive=frame.positive,
            negative=frame.negative,
            coarse_flags=frame.coarse_flags,
            fine_flags=frame.fine_flags,
            positive_fine_flags=frame.positive_fine_flags,
            negative_fine_flags=frame.negative_fine_flags,
            tile_list=frame.tile_list,
            tile_count=frame.tile_count,
            input_shape=frame.input_shape,
            rows=frame.rows,
            in_features=frame.in_features,
            padded_rows=frame.padded_rows,
            padded_in_features=frame.padded_in_features,
            activation_scale=frame.activation_scale,
        )
        self._native_stbif_pending[consumer_name] = {
            "producer": name,
            "frame": native_frame,
            "linear_token": slot["linear_token"],
            "signaware": False,
            "timestep": producer_timestep,
        }

        self._count("spike_calls", name)
        self._count("native_bitpack_boundary_calls", name)
        self._count("native_stbif_calls", name)
        self._count("native_dyht_stbif_calls", name)
        self._count("native_stbif_cache_stores", name)
        self.counters["native_stbif_producer_launches"] = int(
            self.counters["native_stbif_producer_launches"]
        ) + 1
        self.counters["native_stbif_dense_writes_elided"] = int(
            self.counters["native_stbif_dense_writes_elided"]
        ) + input_delta.numel()
        self.counters["native_dyht_baseline_launches_subsumed"] = int(
            self.counters["native_dyht_baseline_launches_subsumed"]
        ) + (5 if producer_timestep == 0 else 7)
        self._count("native_activation_pack_calls", name)
        packed_bytes = 2 * native_frame.padded_rows * (
            native_frame.padded_in_features // 8
        )
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + packed_bytes
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + native_frame.rows * native_frame.in_features
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + packed_bytes // 4

        layers = self.metadata["native_dyht_stbif_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "consumer": consumer_name,
            "channels": int(input_delta.shape[-1]),
            "threshold": float(threshold),
            "qmin": int(qmin),
            "qmax": int(qmax),
            "tracer_dtype": "int8",
            "state_dtype": str(input_delta.dtype).removeprefix("torch."),
            "reciprocal": (
                "precomputed_fp16_multiply"
                if self.snn_opt_variant in {
                    "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                    "S8", "S8.1", "S8.3",
                }
                else "fp32_divide"
            ),
            "state_transition": "exactly_one_timestep_per_call",
        }
        return slot["linear_token"]

    def native_stbif_linear_token(self, consumer_name: str) -> torch.Tensor:
        pending = self._native_stbif_pending.get(consumer_name)
        if pending is None:
            raise RuntimeError(
                f"fused ST-BIF consumer {consumer_name!r} has no pending frame"
            )
        return pending["linear_token"]

    def _ensure_native_aa_api(self) -> Dict[str, Any]:
        if self._native_aa_api is not None:
            return self._native_aa_api
        try:
            if self.native_aa_mode == "imma":
                if __package__:
                    from .torch_extension.imma_aa import (  # type: ignore[import-not-found]
                        build_s7_attention_cutoffs,
                        empty_imma_aa_state,
                        imma_aa_available,
                        imma_aa_after_attn_pack_step_,
                        imma_aa_step_,
                        output_workspace_bytes,
                        persistent_state_bytes,
                    )
                else:
                    from torch_extension.imma_aa import (  # type: ignore[import-not-found]
                        build_s7_attention_cutoffs,
                        empty_imma_aa_state,
                        imma_aa_available,
                        imma_aa_after_attn_pack_step_,
                        imma_aa_step_,
                        output_workspace_bytes,
                        persistent_state_bytes,
                    )
                available = imma_aa_available
                empty_state = empty_imma_aa_state
                step = imma_aa_step_
                step_after_attn_pack = imma_aa_after_attn_pack_step_
                build_attention_cutoffs = build_s7_attention_cutoffs
                backend = "imma"
            else:
                if __package__:
                    from .torch_extension.native_aa import (  # type: ignore[import-not-found]
                        empty_native_aa_state,
                        native_aa_available,
                        native_aa_step_,
                    )
                else:
                    from torch_extension.native_aa import (  # type: ignore[import-not-found]
                        empty_native_aa_state,
                        native_aa_available,
                        native_aa_step_,
                    )
                available = native_aa_available
                empty_state = empty_native_aa_state
                step = native_aa_step_
                step_after_attn_pack = None
                build_attention_cutoffs = None
                backend = "dp4a"
                persistent_state_bytes = self._native_aa_state_bytes
                output_workspace_bytes = lambda _state: 0
        except Exception as error:
            raise RuntimeError(
                "native AA was requested but its CUDA extension API "
                "could not be imported"
            ) from error
        if not available():
            capability = "7.2+" if backend == "imma" else "6.0+"
            raise RuntimeError(
                f"native AA {backend} requires CUDA compute capability {capability}"
            )
        self._native_aa_api = {
            "backend": backend,
            "empty_state": empty_state,
            "step": step,
            "step_after_attn_pack": step_after_attn_pack,
            "build_attention_cutoffs": build_attention_cutoffs,
            "state_bytes": persistent_state_bytes,
            "workspace_bytes": output_workspace_bytes,
        }
        return self._native_aa_api

    @staticmethod
    def _native_aa_state_bytes(state: Any) -> int:
        score = getattr(state, "score_accumulator", None)
        if score is None:
            score = state.score
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                state.q_tracer,
                state.k_tracer,
                state.v_tracer,
                score,
                state.attention_tracer,
                state.av_accumulator,
            )
        )

    @staticmethod
    def _native_aa_reset_tensors(state: Any) -> Tuple[torch.Tensor, ...]:
        score = getattr(state, "score_accumulator", None)
        if score is None:
            score = state.score
        return (
            state.q_tracer,
            state.k_tracer,
            state.v_tracer,
            score,
            state.attention_tracer,
            state.av_accumulator,
        )

    @torch.inference_mode()
    def reset_native_aa(self, name: str) -> None:
        """Prepare retained AA state for a new inference request."""

        if not self.native_aa_enabled:
            return
        self._count("native_aa_state_reset_calls", name)
        state = self._native_aa_states.get(name)
        if state is None:
            return
        if self.native_aa_mode != "imma":
            for tensor in self._native_aa_reset_tensors(state):
                tensor.zero_()
        state.timestep = 0

    @torch.inference_mode()
    def reset_native_qkv_stbif(self, name: str) -> None:
        """Reset a retained native Q/K/V neuron state for a new request."""

        if not self.native_qkv_stbif_enabled:
            return
        self._count("native_qkv_stbif_state_reset_calls", name)
        slot = self._native_qkv_stbif_slots.get(name)
        if slot is not None:
            # The first producer launch overwrites voltage and the padded
            # cumulative trace. Avoid a separate reset kernel.
            slot["state"].timestep = 0

    def native_qkv_stbif_step(
        self,
        name: str,
        qkv: torch.Tensor,
        *,
        batch: int,
        heads: int,
        tokens: int,
        head_dim: int,
        thresholds: Tuple[float, float, float],
        minima: Tuple[int, int, int],
        maxima: Tuple[int, int, int],
        prefire: Tuple[float, float, float],
        timestep: int,
    ) -> Any:
        """Advance all three checkpoint-configured Q/K/V neurons in one launch."""

        if not self.native_qkv_stbif_enabled:
            raise RuntimeError("native_qkv_stbif_step requires native_qkv_stbif")
        expected_dtype = (
            (
                torch.float16
                if self.snn_opt_variant in {
                    "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                    "S8", "S8.1", "S8.3",
                }
                else torch.float32
            )
        )
        if qkv.device.type != "cuda" or qkv.dtype != expected_dtype:
            raise TypeError(
                "native QKV ST-BIF requires contiguous CUDA "
                f"{expected_dtype} qkv input for {self.snn_opt_variant}"
            )
        if not qkv.is_contiguous():
            raise TypeError("native QKV ST-BIF requires contiguous qkv input")
        expected = (batch, tokens, 3 * heads * head_dim)
        if tuple(qkv.shape) != expected:
            raise ValueError(
                f"native QKV ST-BIF expected qkv shape {expected}, got {tuple(qkv.shape)}"
            )
        if timestep < 0:
            raise ValueError("native QKV ST-BIF timestep must be nonnegative")

        api = self._ensure_native_qkv_stbif_api()
        config = api["make_config"](
            thresholds=thresholds,
            minima=minima,
            maxima=maxima,
            prefire=prefire,
        )
        slot_key = (
            batch,
            heads,
            tokens,
            head_dim,
            qkv.device.type,
            qkv.device.index,
            qkv.dtype,
            config,
        )
        slot = self._native_qkv_stbif_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_qkv_stbif_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"native QKV ST-BIF cache miss after warmup for {name!r}"
                )
            state = api["empty_state"](
                batch,
                heads,
                tokens,
                head_dim,
                config,
                device=qkv.device,
            )
            slot = {"key": slot_key, "state": state}
            self._native_qkv_stbif_slots[name] = slot
            self._count("native_qkv_stbif_state_allocations", name)
            self._count("native_qkv_stbif_workspace_allocations", name)
            allocated_bytes = int(api["state_bytes"](state)) + int(
                api["workspace_bytes"](state)
            )
            self.counters["native_qkv_stbif_allocated_bytes"] = int(
                self.counters["native_qkv_stbif_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("native_qkv_stbif_cache_hits", name)

        state = slot["state"]
        if state.timestep != timestep:
            raise RuntimeError(
                f"native QKV ST-BIF state for {name!r} expected timestep "
                f"{state.timestep}, got {timestep}"
            )
        layer_config = {
            "thresholds": list(config.thresholds),
            "minima": list(config.minima),
            "maxima": list(config.maxima),
            "prefire": list(config.prefire),
            "heads": heads,
            "head_dim": head_dim,
        }
        layers = self.metadata["native_qkv_stbif_layers"]
        assert isinstance(layers, dict)
        previous_config = layers.setdefault(name, layer_config)
        if previous_config != layer_config:
            raise RuntimeError(
                f"native QKV ST-BIF configuration changed for {name!r}"
            )

        # The IMMA deploy path consumes the preupdated cumulative bundle only; the
        # per-step code frames and the unpadded tracer are dead there, so skip
        # their stores (~10.9 MB/step on the one kernel already at DRAM rate).
        result = api["step"](
            qkv, state, emit_aux=self.native_aa_mode != "imma"
        )
        self._count("native_qkv_stbif_calls", name)
        self.counters["native_qkv_stbif_producer_launches"] = int(
            self.counters["native_qkv_stbif_producer_launches"]
        ) + 1
        emit_aux = self.native_aa_mode != "imma"
        if emit_aux:
            self.counters["native_qkv_stbif_code_elements"] = int(
                self.counters["native_qkv_stbif_code_elements"]
            ) + result.code_bundle.numel()
        else:
            self.counters["native_qkv_stbif_aux_store_elements_elided"] = int(
                self.counters["native_qkv_stbif_aux_store_elements_elided"]
            ) + 2 * result.code_bundle.numel()
        self.counters["native_qkv_stbif_python_neuron_bypasses"] = int(
            self.counters["native_qkv_stbif_python_neuron_bypasses"]
        ) + 3
        return result

    def native_w4_qkv_stbif_step(
        self,
        name: str,
        linear_name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        batch: int,
        heads: int,
        tokens: int,
        head_dim: int,
        thresholds: Tuple[float, float, float],
        minima: Tuple[int, int, int],
        maxima: Tuple[int, int, int],
        prefire: Tuple[float, float, float],
        timestep: int,
    ) -> Any:
        """Fuse packed W4A2 QKV projection with the three ST-BIF routes."""

        if not self.native_w4_qkv_stbif_enabled:
            raise RuntimeError(
                "native_w4_qkv_stbif_step requires the fused W4A2 QKV path"
            )
        if batch != 1 or head_dim != 64:
            raise ValueError(
                "fused W4 QKV ST-BIF requires batch=1 and head_dim=64"
            )
        if self.s10_3_aa_int4:
            if heads != 12 or tokens not in {197, 1601, 3061}:
                raise ValueError(
                    "S10.3 packed INT4 AA currently requires the audited "
                    "ViT-B shape batch=1, heads=12, "
                    "tokens in {197,1601,3061}, head_dim=64"
                )
            if any(bound < -8 for bound in minima) or any(
                bound > 7 for bound in maxima
            ):
                raise ValueError(
                    "S10.3 signed INT4 Q/K/V state requires every tracer "
                    "bound to lie in [-8, 7]"
                )
        if timestep < 0:
            raise ValueError("fused W4 QKV ST-BIF timestep must be nonnegative")

        self._count("linear_calls", linear_name)
        linear_api, packed_weight, weight_scale, activation_scale = (
            self._prepare_native_linear(linear_name, linear, x_delta, bias)
        )
        input_producer = native_stbif_producer(linear_name)
        if input_producer is None:
            raise RuntimeError(
                f"fused W4 QKV has no packed producer for {linear_name!r}"
            )
        pending = self._native_stbif_pending.get(linear_name)
        if pending is None:
            self._count("native_stbif_cache_misses", linear_name)
            raise RuntimeError(
                f"fused W4 QKV consumer {linear_name!r} requires producer "
                f"{input_producer!r}"
            )
        try:
            if pending["producer"] != input_producer:
                raise RuntimeError(
                    f"fused ST-BIF producer mismatch for {linear_name!r}"
                )
            if int(pending["timestep"]) != timestep:
                raise RuntimeError(
                    f"fused ST-BIF timestep mismatch for {linear_name!r}"
                )
            activation = pending["frame"]
            if (
                tuple(activation.input_shape) != tuple(x_delta.shape)
                or activation.device != x_delta.device
                or activation.in_features != linear.in_features
                or activation.rows
                != x_delta.numel() // linear.in_features
                or activation.activation_scale != activation_scale
            ):
                raise RuntimeError(
                    f"fused W4 QKV packed frame mismatch for {linear_name!r}"
                )
            if bool(pending["signaware"]):
                raise RuntimeError(
                    "fused W4 QKV requires the dense packed input contract"
                )
            if self.collect_native_sparse_stats:
                raise RuntimeError(
                    "synchronizing sparse stats are unavailable for fused W4 QKV"
                )
        except Exception:
            self._native_stbif_pending.pop(linear_name, None)
            raise
        if not self.s9_enabled:
            self._s9_schedule_activation(linear_name, pending, activation)
        self._native_stbif_pending.pop(linear_name, None)
        self._count("native_aw_linear_calls", linear_name)
        self._count("native_dense_aw_linear_calls", linear_name)
        self._count("native_stbif_cache_hits", linear_name)
        if self.spec.sparsity:
            self._count("native_sparse_policy_skips", linear_name)

        api = self._ensure_native_qkv_stbif_api()
        config = api["make_config"](
            thresholds=thresholds,
            minima=minima,
            maxima=maxima,
            prefire=prefire,
        )
        slot_key = (
            batch,
            heads,
            tokens,
            head_dim,
            activation.device.type,
            activation.device.index,
            weight_scale.dtype,
            config,
            self.s10_3_aa_int4,
        )
        slot = self._native_qkv_stbif_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_qkv_stbif_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"native QKV ST-BIF cache miss after warmup for {name!r}"
                )
            state = api["empty_state"](
                batch,
                heads,
                tokens,
                head_dim,
                config,
                device=activation.device,
                allocate_s4=self.s10_3_aa_int4,
            )
            slot = {"key": slot_key, "state": state}
            self._native_qkv_stbif_slots[name] = slot
            self._count("native_qkv_stbif_state_allocations", name)
            self._count("native_qkv_stbif_workspace_allocations", name)
            allocated_bytes = int(api["state_bytes"](state)) + int(
                api["workspace_bytes"](state)
            )
            self.counters["native_qkv_stbif_allocated_bytes"] = int(
                self.counters["native_qkv_stbif_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("native_qkv_stbif_cache_hits", name)

        state = slot["state"]
        if state.timestep != timestep:
            raise RuntimeError(
                f"native QKV ST-BIF state for {name!r} expected timestep "
                f"{state.timestep}, got {timestep}"
            )
        layer_config = {
            "thresholds": list(config.thresholds),
            "minima": list(config.minima),
            "maxima": list(config.maxima),
            "prefire": list(config.prefire),
            "heads": heads,
            "head_dim": head_dim,
        }
        layers = self.metadata["native_qkv_stbif_layers"]
        assert isinstance(layers, dict)
        previous_config = layers.setdefault(name, layer_config)
        if previous_config != layer_config:
            raise RuntimeError(
                f"native QKV ST-BIF configuration changed for {name!r}"
            )

        emit_aux = self.native_aa_mode != "imma"
        result = api["w4a2_step"](
            activation,
            packed_weight,
            weight_scale,
            state,
            bias,
            validate_packed=self.validate_native_inputs,
            emit_aux=emit_aux,
            s10_qkv_tail=self.s10_qkv_tail,
            s10_3_aa_int4=self.s10_3_aa_int4,
        )
        if self.s10_3_aa_int4:
            packed_qk = getattr(result, "cumulative_qk_s4", None)
            packed_v_t = getattr(result, "cumulative_v_s4_t", None)
            padded_tokens = (tokens + 15) // 16 * 16
            attention_k_padded = (tokens + 63) // 64 * 64
            expected_packed = (
                (
                    packed_qk,
                    (2, batch * heads, padded_tokens, 32),
                    "Q/K",
                ),
                (
                    packed_v_t,
                    (batch * heads, 64, attention_k_padded // 2),
                    "V-transposed",
                ),
            )
            for tensor, expected_shape, label in expected_packed:
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        f"S10.3 fused QKV producer must return packed {label} "
                        "state as a torch.Tensor"
                    )
                if tuple(tensor.shape) != expected_shape:
                    raise RuntimeError(
                        f"S10.3 packed {label} state must have shape "
                        f"{expected_shape}, got {tuple(tensor.shape)}"
                    )
                if (
                    tensor.dtype != torch.uint8
                    or tensor.device != activation.device
                    or not tensor.is_contiguous()
                ):
                    raise TypeError(
                        f"S10.3 packed {label} state must be contiguous CUDA "
                        "uint8 on the activation device"
                    )
            self._count("native_qkv_s4_state_write_calls", name)
        self._count("native_qkv_stbif_calls", name)
        self._count("native_w4_qkv_stbif_calls", name)
        if self.s10_qkv_tail:
            if emit_aux:
                self._count("native_s10_qkv_legacy_aux_fallback_calls", name)
            elif timestep == 0:
                self._count(
                    "native_s10_qkv_init_specialization_calls", name
                )
            else:
                self._count(
                    "native_s10_qkv_steady_specialization_calls", name
                )
        self.counters["native_qkv_stbif_producer_launches"] = int(
            self.counters["native_qkv_stbif_producer_launches"]
        ) + 1
        if emit_aux:
            self.counters["native_qkv_stbif_code_elements"] = int(
                self.counters["native_qkv_stbif_code_elements"]
            ) + result.code_bundle.numel()
        else:
            self.counters["native_qkv_stbif_aux_store_elements_elided"] = int(
                self.counters["native_qkv_stbif_aux_store_elements_elided"]
            ) + 2 * result.code_bundle.numel()
        self.counters["native_qkv_stbif_python_neuron_bypasses"] = int(
            self.counters["native_qkv_stbif_python_neuron_bypasses"]
        ) + 3
        dense_elements = activation.rows * linear.out_features
        self.counters["native_w4_qkv_stbif_dense_writes_elided"] = int(
            self.counters.get(
                "native_w4_qkv_stbif_dense_writes_elided", 0
            )
        ) + dense_elements
        return result

    def native_aa_step(
        self,
        name: str,
        q_delta: torch.Tensor,
        k_delta: torch.Tensor,
        v_delta: torch.Tensor,
        *,
        q_threshold: float,
        k_threshold: float,
        v_threshold: float,
        attention_threshold: float,
        score_scale_num: int,
        score_scale_den: int,
        timestep: int,
    ) -> torch.Tensor:
        """Convert float A2 frames, then run the shared integer AA path."""

        if not self.native_aa_enabled:
            raise RuntimeError("native_aa_step requires a non-disabled native AA mode")
        if q_delta.shape != k_delta.shape or q_delta.shape != v_delta.shape:
            raise ValueError("native AA Q/K/V frames must have identical shapes")
        if q_delta.ndim != 4:
            raise ValueError("native AA Q/K/V frames must have shape [B,H,N,D]")
        if (
            q_delta.device.type != "cuda"
            or q_delta.dtype not in (torch.float32, torch.float16)
            or k_delta.device != q_delta.device
            or v_delta.device != q_delta.device
            or k_delta.dtype != q_delta.dtype
            or v_delta.dtype != q_delta.dtype
        ):
            raise TypeError("native AA requires CUDA FP16/FP32 Q/K/V frames")
        thresholds = (
            q_threshold,
            k_threshold,
            v_threshold,
            attention_threshold,
        )
        if any(not isinstance(value, float) or value <= 0.0 for value in thresholds):
            raise ValueError("native AA thresholds must be positive Python floats")
        if timestep < 0:
            raise ValueError("native AA timestep must be nonnegative")

        batch, heads, tokens, head_dim = map(int, q_delta.shape)
        flat_shape = (batch * heads, tokens, head_dim)
        q_codes = torch.round(q_delta * (1.0 / q_threshold)).to(torch.int8)
        k_codes = torch.round(k_delta * (1.0 / k_threshold)).to(torch.int8)
        v_codes = torch.round(v_delta * (1.0 / v_threshold)).to(torch.int8)
        q_codes = q_codes.reshape(flat_shape).contiguous()
        k_codes = k_codes.reshape(flat_shape).contiguous()
        v_codes = v_codes.reshape(flat_shape).contiguous()
        self.counters["native_aa_frame_cast_elements"] = int(
            self.counters["native_aa_frame_cast_elements"]
        ) + q_delta.numel() + k_delta.numel() + v_delta.numel()
        return self.native_aa_codes_step(
            name,
            q_codes,
            k_codes,
            v_codes,
            batch=batch,
            heads=heads,
            output_dtype=q_delta.dtype,
            q_threshold=q_threshold,
            k_threshold=k_threshold,
            v_threshold=v_threshold,
            attention_threshold=attention_threshold,
            score_scale_num=score_scale_num,
            score_scale_den=score_scale_den,
            timestep=timestep,
        )

    def native_aa_codes_step(
        self,
        name: str,
        q_codes: torch.Tensor,
        k_codes: torch.Tensor,
        v_codes: torch.Tensor,
        *,
        batch: int,
        heads: int,
        output_dtype: torch.dtype,
        q_threshold: float,
        k_threshold: float,
        v_threshold: float,
        attention_threshold: float,
        score_scale_num: int,
        score_scale_den: int,
        timestep: int,
        preupdated_qkv: Optional[torch.Tensor] = None,
        preupdated_qkv_s4: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ] = None,
        after_attn_name: Optional[str] = None,
        after_attn_threshold: Optional[float] = None,
        after_attn_qmin: Optional[int] = None,
        after_attn_qmax: Optional[int] = None,
        attention_bias_prefix: Optional[torch.Tensor] = None,
        after_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Consume contiguous A2 int8 Q/K/V frames without a float cast."""

        if not self.native_aa_enabled:
            raise RuntimeError(
                "native_aa_codes_step requires a non-disabled native AA mode"
            )
        if q_codes.shape != k_codes.shape or q_codes.shape != v_codes.shape:
            raise ValueError("native AA Q/K/V code frames must have identical shapes")
        if q_codes.ndim != 3:
            raise ValueError("native AA code frames must have shape [B*H,N,D]")
        if batch <= 0 or heads <= 0 or q_codes.shape[0] != batch * heads:
            raise ValueError("native AA batch/head dimensions do not match code frames")
        if any(
            frame.dtype != torch.int8
            or frame.device.type != "cuda"
            or frame.device != q_codes.device
            or not frame.is_contiguous()
            for frame in (q_codes, k_codes, v_codes)
        ):
            raise TypeError(
                "native AA code frames must be contiguous CUDA int8 tensors "
                "on one device"
            )
        if output_dtype not in (torch.float32, torch.float16):
            raise TypeError("native AA scale restore requires float32 or float16")
        if output_dtype == torch.float16 and not (
            self.snn_opt_variant in {
                "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
                "S8.1", "S8.3",
            }
            and self.native_aa_mode == "imma"
        ):
            raise TypeError(
                "FP16 AA state/output is restricted to the fused S4.3/S5/S6/S7 IMMA path"
            )
        biasalloc_fp32_aa = bool(
            getattr(self, "asynct_bias_allocation_fp32_aa", False)
        )
        thresholds = (
            q_threshold,
            k_threshold,
            v_threshold,
            attention_threshold,
        )
        if any(not isinstance(value, float) or value <= 0.0 for value in thresholds):
            raise ValueError("native AA thresholds must be positive Python floats")
        if timestep < 0:
            raise ValueError("native AA timestep must be nonnegative")
        after_attn_values = (
            after_attn_name,
            after_attn_threshold,
            after_attn_qmin,
            after_attn_qmax,
        )
        if self.native_aa_output_pack:
            if any(value is None for value in after_attn_values):
                raise ValueError(
                    "native AA output pack requires after-attn name, "
                    "threshold, qmin, and qmax"
                )
            assert after_attn_name is not None
            if not self.native_aa_output_pack_should_fuse(after_attn_name):
                raise ValueError(
                    f"unsupported native AA output-pack producer {after_attn_name!r}"
                )
            expected_after_attn_name = f"{name}.after_attn_quan"
            if after_attn_name != expected_after_attn_name:
                raise ValueError(
                    "native AA output-pack producer mismatch: expected "
                    f"{expected_after_attn_name!r}, got {after_attn_name!r}"
                )
        elif any(value is not None for value in after_attn_values):
            raise ValueError(
                "after-attn output-pack arguments require native_aa_output_pack"
            )

        batch_heads, tokens, head_dim = map(int, q_codes.shape)
        padded_tokens = (tokens + 15) // 16 * 16
        alignment = 16 if self.native_aa_mode == "imma" else 4
        if head_dim % alignment:
            raise ValueError(
                f"native AA {self.native_aa_mode} head dimension must be a "
                f"multiple of {alignment}"
            )
        if preupdated_qkv is not None:
            if self.native_aa_mode != "imma":
                raise ValueError(
                    "preupdated Q/K/V state is only supported by native AA IMMA"
                )
            expected_preupdated = (
                3,
                batch_heads,
                padded_tokens,
                head_dim,
            )
            if tuple(preupdated_qkv.shape) != expected_preupdated:
                raise ValueError(
                    "preupdated Q/K/V state must have shape "
                    f"{expected_preupdated}, got {tuple(preupdated_qkv.shape)}"
                )
            if (
                preupdated_qkv.dtype != torch.int8
                or preupdated_qkv.device != q_codes.device
                or not preupdated_qkv.is_contiguous()
            ):
                raise TypeError(
                    "preupdated Q/K/V state must be contiguous CUDA int8 on "
                    "the code-frame device"
                )
        if preupdated_qkv_s4 is not None:
            if not self.s10_3_aa_int4:
                raise ValueError(
                    "packed INT4 preupdated Q/K/V state requires "
                    "BGEMM_S10_3_AA_INT4=1"
                )
            if (
                not isinstance(preupdated_qkv_s4, tuple)
                or len(preupdated_qkv_s4) != 2
            ):
                raise TypeError(
                    "preupdated_qkv_s4 must be the tuple "
                    "(cumulative_qk_s4, cumulative_v_s4_t)"
                )
            qk_s4, v_s4_t = preupdated_qkv_s4
            expected_s4 = (
                (
                    qk_s4,
                    (2, batch_heads, padded_tokens, head_dim // 2),
                    "Q-rowmajor/K-fragment-major",
                ),
                (
                    v_s4_t,
                    (
                        batch_heads,
                        head_dim,
                        ((tokens + 63) // 64 * 64) // 2,
                    ),
                    "V-fragment-major",
                ),
            )
            for tensor, expected_shape, label in expected_s4:
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        f"packed INT4 {label} state must be a torch.Tensor"
                    )
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"packed INT4 {label} state must have shape "
                        f"{expected_shape}, got {tuple(tensor.shape)}"
                    )
                if (
                    tensor.dtype != torch.uint8
                    or tensor.device != q_codes.device
                    or not tensor.is_contiguous()
                ):
                    raise TypeError(
                        f"packed INT4 {label} state must be contiguous CUDA "
                        "uint8 on the code-frame device"
                    )
        if self.s10_3_aa_int4:
            if (
                batch != 1
                or heads != 12
                or tokens not in {197, 1601, 3061}
                or head_dim != 64
            ):
                raise ValueError(
                    "S10.3 AA mode14 currently requires "
                    "batch=1, heads=12, tokens in {197,1601,3061}, "
                    "head_dim=64"
                )
            if preupdated_qkv_s4 is None:
                raise ValueError(
                    "S10.3 AA mode14 requires fused-producer preupdated_qkv_s4"
                )
            if preupdated_qkv is not None:
                raise ValueError(
                    "S10.3 AA mode14 consumes preupdated_qkv_s4 directly; "
                    "the canonical int8 preupdated_qkv argument must be omitted"
                )

        api = self._ensure_native_aa_api()
        state = self._native_aa_states.get(name)
        state_key = (
            batch_heads,
            tokens,
            head_dim,
            q_codes.device.type,
            q_codes.device.index,
            self.native_aa_mode,
            self.s10_4_aa_compact,
            self.s11_2_aa_m32,
        )
        if state is None or self._native_aa_state_keys.get(name) != state_key:
            self._count("native_aa_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(f"native AA cache miss after warmup for {name!r}")
            state = api["empty_state"](
                batch_heads,
                tokens,
                head_dim,
                device=q_codes.device,
                **(
                    {
                        "float_dtype": (
                            torch.float32
                            if biasalloc_fp32_aa
                            else torch.float16
                        )
                    }
                    if (
                        self.native_aa_mode == "imma"
                        and self.snn_opt_variant in {
                            "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                            "S8", "S8.1", "S8.3",
                        }
                    )
                    else {}
                ),
                **(
                    {
                        "optimization_mode": (
                            18 if self.s11_2_aa_m32 else 17
                        )
                    }
                    if self.native_aa_mode == "imma" and self.s10_4_aa_compact
                    else {}
                ),
                **(
                    {"allocate_auxiliary_outputs": False}
                    if (
                        self.native_aa_mode == "imma"
                        and self.s5_aa_elide_auxiliary
                    )
                    else {}
                ),
            )
            self._native_aa_states[name] = state
            self._native_aa_state_keys[name] = state_key
            self._count("native_aa_state_allocations", name)
            self.counters["native_aa_state_allocated_bytes"] = int(
                self.counters["native_aa_state_allocated_bytes"]
            ) + int(api["state_bytes"](state))
            workspace_bytes = int(api["workspace_bytes"](state))
            if workspace_bytes:
                self._count("native_aa_output_workspace_allocations", name)
                self.counters["native_aa_output_workspace_allocated_bytes"] = int(
                self.counters["native_aa_output_workspace_allocated_bytes"]
                ) + workspace_bytes
        else:
            self._count("native_aa_cache_hits", name)
        if state.timestep != timestep:
            raise RuntimeError(
                f"native AA state for {name!r} expected timestep "
                f"{state.timestep}, got {timestep}"
            )

        layer_config = {
            "q_threshold": q_threshold,
            "k_threshold": k_threshold,
            "v_threshold": v_threshold,
            "attention_threshold": attention_threshold,
            "score_scale_numerator": score_scale_num,
            "score_scale_denominator": score_scale_den,
            "tokens": tokens,
            "head_dim": head_dim,
        }
        layers = self.metadata["native_aa_layers"]
        assert isinstance(layers, dict)
        previous_config = layers.setdefault(name, layer_config)
        if previous_config != layer_config:
            raise RuntimeError(f"native AA configuration changed for {name!r}")

        output_pack_token: Optional[torch.Tensor] = None
        if self.native_aa_output_pack:
            assert after_attn_name is not None
            assert after_attn_threshold is not None
            assert after_attn_qmin is not None
            assert after_attn_qmax is not None
            if self.s10_3_aa_int4:
                if self.s5_aa_mode != 12:
                    raise RuntimeError(
                        "S10.3 AA mode14 requires the S7.2/S10 exact-cutoff "
                        "AA base (optimization mode 12)"
                    )
                if attention_bias_prefix is None or after_attn_bias is None:
                    raise ValueError(
                        "S10.3 AA mode14 requires attention and after-attention bias"
                    )
                aa_optimization_mode = (
                    18
                    if self.s11_2_aa_m32
                    else (17 if self.s10_4_aa_compact else 14)
                )
            elif (
                self.s5_aa_mode in {11, 12}
                and attention_bias_prefix is None
                and after_attn_bias is None
            ):
                aa_optimization_mode = 8
            elif self.s10_fused_stbif_vec4 and self.s5_aa_mode == 12:
                aa_optimization_mode = 13
            else:
                aa_optimization_mode = self.s5_aa_mode
            mapped = native_stbif_consumer(after_attn_name)
            assert mapped is not None
            consumer_name, output_layout = mapped
            if consumer_name in self._native_stbif_pending:
                raise RuntimeError(
                    "native AA output pack overwrote an unconsumed frame "
                    f"for {consumer_name!r}"
                )
            output_like = torch.empty(
                (batch, heads, tokens, head_dim),
                device=q_codes.device,
                dtype=(
                    torch.float32
                    if biasalloc_fp32_aa
                    else (
                        torch.float16
                        if self.snn_opt_variant in {
                            "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                            "S8", "S8.1", "S8.3",
                        }
                        else torch.float32
                    )
                ),
            )
            output_slot_key = (
                tuple(output_like.shape),
                output_like.device.type,
                output_like.device.index,
                output_like.dtype,
                output_layout,
                float(after_attn_threshold),
                int(after_attn_qmin),
                int(after_attn_qmax),
                aa_optimization_mode,
            )
            output_slot = self._native_stbif_slots.get(after_attn_name)
            if (
                output_slot is None
                or output_slot["key"] != output_slot_key
            ):
                self._count("native_stbif_cache_misses", after_attn_name)
                self._count(
                    "native_aa_output_pack_cache_misses", after_attn_name
                )
                if self._native_caches_sealed:
                    raise RuntimeError(
                        "native AA output-pack cache miss after warmup for "
                        f"{after_attn_name!r}"
                    )
                stbif_api = self._ensure_native_stbif_api()
                after_attn_state = stbif_api["State"].create(
                    output_like,
                    tracer_dtype=(
                        torch.int8
                        if aa_optimization_mode
                        in {
                            3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
                        }
                        else None
                    ),
                    packed_state=self.s5_aa_mode in {9, 10},
                )
                workspace = stbif_api["Workspace"].create(
                    output_like, output_layout=output_layout
                )
                linear_token = torch.empty(
                    workspace.packed_shape,
                    device=output_like.device,
                    dtype=output_like.dtype,
                )
                output_slot = {
                    "key": output_slot_key,
                    "state": after_attn_state,
                    "workspace": workspace,
                    "linear_token": linear_token,
                }
                self._native_stbif_slots[after_attn_name] = output_slot
                self._count(
                    "native_stbif_state_allocations", after_attn_name
                )
                self._count(
                    "native_stbif_workspace_allocations", after_attn_name
                )
                self._count(
                    "native_aa_output_pack_state_allocations",
                    after_attn_name,
                )
                self._count(
                    "native_aa_output_pack_workspace_allocations",
                    after_attn_name,
                )
                tensors = (
                    after_attn_state.voltage,
                    after_attn_state.tracer,
                    after_attn_state.packed_state,
                    workspace.spike,
                    workspace.positive,
                    workspace.negative,
                    workspace.coarse_flags,
                    workspace.fine_flags,
                    workspace.positive_fine_flags,
                    workspace.negative_fine_flags,
                    workspace.tile_list,
                    workspace.tile_count,
                    linear_token,
                )
                allocated_bytes = sum(
                    self._tensor_bytes(tensor) for tensor in tensors
                )
                self.counters["native_stbif_allocated_bytes"] = int(
                    self.counters["native_stbif_allocated_bytes"]
                ) + allocated_bytes
                self.counters["native_aa_output_pack_allocated_bytes"] = int(
                    self.counters["native_aa_output_pack_allocated_bytes"]
                ) + allocated_bytes
            else:
                self._count(
                    "native_aa_output_pack_cache_hits", after_attn_name
                )

            producer_timestep = int(
                output_slot["state"].current_step
            )
            if producer_timestep != timestep:
                raise RuntimeError(
                    "native AA output-pack state for "
                    f"{after_attn_name!r} expected timestep "
                    f"{producer_timestep}, got {timestep}"
                )
            attention_bias_runtime = (
                None
                if attention_bias_prefix is None
                else attention_bias_prefix.to(
                    dtype=output_slot["state"].voltage.dtype
                )
            )
            after_attn_bias_runtime = (
                None
                if after_attn_bias is None
                else after_attn_bias.to(
                    dtype=output_slot["state"].voltage.dtype
                )
            )
            attention_cutoffs = None
            if aa_optimization_mode in {12, 13, 14, 15, 16, 17, 18}:
                assert attention_bias_runtime is not None
                cutoff_key = (
                    name,
                    self._native_cache_key(attention_bias_runtime),
                    int(score_scale_num),
                    int(score_scale_den),
                    2,
                )
                attention_cutoffs = self._native_aa_cutoff_cache.get(cutoff_key)
                if attention_cutoffs is None:
                    if self._native_caches_sealed:
                        raise RuntimeError(
                            "S7.2 attention cutoff cache miss after warmup "
                            f"for {name!r} timestep {timestep}"
                        )
                    cutoff_builder = api["build_attention_cutoffs"]
                    if cutoff_builder is None:
                        raise RuntimeError(
                            "S7.2 attention cutoffs require the IMMA backend"
                        )
                    attention_cutoffs = cutoff_builder(
                        attention_bias_runtime,
                        score_scale_num=int(score_scale_num),
                        score_scale_den=int(score_scale_den),
                        attention_max=2,
                    )
                    self._native_aa_cutoff_cache[cutoff_key] = attention_cutoffs
            result = api["step_after_attn_pack"](
                q_codes,
                k_codes,
                v_codes,
                state,
                output_slot["state"],
                output_slot["workspace"],
                batch=batch,
                heads=heads,
                score_scale_num=score_scale_num,
                score_scale_den=score_scale_den,
                output_scale=attention_threshold * v_threshold,
                after_attn_threshold=float(after_attn_threshold),
                qmin=int(after_attn_qmin),
                qmax=int(after_attn_qmax),
                attention_max=2,
                emit_av_delta=False,
                emit_scaled_av_delta=False,
                emit_auxiliary_outputs=False,
                preupdated_qkv=preupdated_qkv,
                preupdated_qkv_s4=preupdated_qkv_s4,
                optimization_mode=aa_optimization_mode,
                attention_bias_prefix=attention_bias_runtime,
                after_attn_bias=after_attn_bias_runtime,
                attention_cutoffs=attention_cutoffs,
            )
            frame = result.packed
            native_api = self._ensure_native_api()
            native_frame = native_api["PackedA2"](
                positive=frame.positive,
                negative=frame.negative,
                coarse_flags=frame.coarse_flags,
                fine_flags=frame.fine_flags,
                positive_fine_flags=frame.positive_fine_flags,
                negative_fine_flags=frame.negative_fine_flags,
                tile_list=frame.tile_list,
                tile_count=frame.tile_count,
                input_shape=frame.input_shape,
                rows=frame.rows,
                in_features=frame.in_features,
                padded_rows=frame.padded_rows,
                padded_in_features=frame.padded_in_features,
                activation_scale=frame.activation_scale,
            )
            self._native_stbif_pending[consumer_name] = {
                "producer": after_attn_name,
                "frame": native_frame,
                "linear_token": output_slot["linear_token"],
                "signaware": False,
                "timestep": producer_timestep,
            }
            output_pack_token = output_slot["linear_token"]

            self._count("spike_calls", after_attn_name)
            self._count(
                "native_bitpack_boundary_calls", after_attn_name
            )
            self._count("native_stbif_calls", after_attn_name)
            self._count(
                "native_aa_output_pack_calls", after_attn_name
            )
            self._count("native_stbif_cache_stores", after_attn_name)
            self.counters["native_stbif_producer_launches"] = int(
                self.counters["native_stbif_producer_launches"]
            ) + 1
            output_elements = batch_heads * tokens * head_dim
            self.counters["native_stbif_dense_writes_elided"] = int(
                self.counters["native_stbif_dense_writes_elided"]
            ) + output_elements
            self.counters[
                "native_aa_output_pack_generic_launches_elided"
            ] = int(
                self.counters[
                    "native_aa_output_pack_generic_launches_elided"
                ]
            ) + 1
            self.counters[
                "native_aa_output_pack_dense_writes_elided"
            ] = int(
                self.counters[
                    "native_aa_output_pack_dense_writes_elided"
                ]
            ) + 2 * output_elements
            self._count("native_activation_pack_calls", after_attn_name)
            packed_bytes = 2 * native_frame.padded_rows * (
                native_frame.padded_in_features // 8
            )
            self.counters["native_activation_packed_bytes"] = int(
                self.counters["native_activation_packed_bytes"]
            ) + packed_bytes
            self.counters["bitpack_input_elements"] = int(
                self.counters["bitpack_input_elements"]
            ) + native_frame.rows * native_frame.in_features
            self.counters["bitpack_bytes"] = int(
                self.counters["bitpack_bytes"]
            ) + packed_bytes
            self.counters["bitpack_plane_words"] = int(
                self.counters["bitpack_plane_words"]
            ) + packed_bytes // 4
            output_layers = self.metadata[
                "native_aa_output_pack_layers"
            ]
            assert isinstance(output_layers, dict)
            output_layers[after_attn_name] = {
                "consumer": consumer_name,
                "threshold": float(after_attn_threshold),
                "qmin": int(after_attn_qmin),
                "qmax": int(after_attn_qmax),
                "optimization_mode": aa_optimization_mode,
                "reciprocal_precomputed": (
                    aa_optimization_mode in {
                        7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18
                    }
                ),
                "attention_bias_math": (
                    "integer_cutoff_exact_s7_fp32"
                    if aa_optimization_mode in {12, 13, 14, 15, 16, 17, 18}
                    else (
                        "float16"
                        if aa_optimization_mode == 11
                        else (
                            "not_applicable"
                            if attention_bias_prefix is None
                            else "float32"
                        )
                    )
                ),
                "stbif_vec4": aa_optimization_mode in {
                    13, 14, 15, 16, 17, 18
                },
                "tensor_core_operand_bits": (
                    4 if aa_optimization_mode >= 14 else 8
                ),
                "packed_qkv_layout": (
                    "QK_rowmajor_nibble_V_transposed_nibble"
                    if aa_optimization_mode >= 14
                    else None
                ),
                "attention_state_bits": (
                    2 if aa_optimization_mode >= 16 else 8
                ),
                "av_state_dtype": (
                    str(state.av_accumulator.dtype).removeprefix("torch.")
                ),
                "voltage_dtype": str(
                    output_slot["state"].voltage.dtype
                ).removeprefix("torch."),
                "tracer_dtype": str(
                    output_slot["state"].tracer.dtype
                ).removeprefix("torch."),
                "auxiliary_outputs_emitted": False,
                "auxiliary_workspace_elided": self.s5_aa_elide_auxiliary,
                "state_transition": "exactly_one_timestep_per_call",
            }
        else:
            step_kwargs = {
                "score_scale_num": score_scale_num,
                "score_scale_den": score_scale_den,
                "attention_max": 2,
                "validate_frames": False,
            }
            if self.native_aa_mode != "imma":
                step_kwargs["mode"] = self.native_aa_mode
            else:
                step_kwargs["output_scale"] = (
                    attention_threshold * v_threshold
                )
                if preupdated_qkv is not None:
                    step_kwargs["preupdated_qkv"] = preupdated_qkv
            result = api["step"](
                q_codes, k_codes, v_codes, state, **step_kwargs
            )
        if preupdated_qkv is not None:
            self._count("native_aa_preupdated_qkv_calls", name)
            self.counters["native_aa_qkv_state_update_launches_elided"] = int(
                self.counters["native_aa_qkv_state_update_launches_elided"]
            ) + 1
        if preupdated_qkv_s4 is not None:
            self._count("native_aa_preupdated_qkv_s4_calls", name)
            self.counters["native_aa_qkv_state_update_launches_elided"] = int(
                self.counters["native_aa_qkv_state_update_launches_elided"]
            ) + 1
        logical_products = (
            1 if self.native_aa_mode in ("cumulative", "imma") or timestep == 0 else 2
        )
        self._count("qk_calls", f"{name}.qk")
        self._count("av_calls", f"{name}.av")
        self._count("native_aa_calls", name)
        self._count(f"native_aa_{self.native_aa_mode}_calls", name)
        self._count("native_aa_code_input_calls", name)
        if timestep == 0:
            self._count("native_aa_t1_calls", name)
            self.counters["t1_zero_terms_skipped"] = int(
                self.counters["t1_zero_terms_skipped"]
            ) + 2
            self.counters["native_aa_zero_terms_skipped"] = int(
                self.counters["native_aa_zero_terms_skipped"]
            ) + 2
        self.counters["qk_logical_products"] = int(
            self.counters["qk_logical_products"]
        ) + logical_products
        self.counters["av_logical_products"] = int(
            self.counters["av_logical_products"]
        ) + logical_products
        self.counters["native_aa_qk_products"] = int(
            self.counters["native_aa_qk_products"]
        ) + logical_products
        self.counters["native_aa_av_products"] = int(
            self.counters["native_aa_av_products"]
        ) + logical_products
        self.counters["native_aa_scale_restore_elements"] = int(
            self.counters["native_aa_scale_restore_elements"]
        ) + batch_heads * tokens * head_dim
        if self.native_aa_mode == "imma":
            self._count("native_aa_fused_scale_restore_calls", name)
            self.counters["native_aa_fused_scale_restore_elements"] = int(
                self.counters["native_aa_fused_scale_restore_elements"]
            ) + batch_heads * tokens * head_dim
            if output_pack_token is not None:
                return output_pack_token
            assert result.scaled_av_delta is not None
            return result.scaled_av_delta.reshape(
                batch, heads, tokens, head_dim
            )
        assert result.av_delta is not None
        restored = result.av_delta.to(dtype=output_dtype)
        restored.mul_(attention_threshold * v_threshold)
        return restored.reshape(batch, heads, tokens, head_dim)

    @staticmethod
    def _native_cache_key(qweight: torch.Tensor) -> tuple:
        try:
            version = qweight._version
        except RuntimeError:
            version = -1
        return (
            qweight.device.type,
            qweight.device.index,
            qweight.data_ptr(),
            version,
            tuple(qweight.shape),
            tuple(qweight.stride()),
        )

    @staticmethod
    def _is_declared_dense_fallback(name: str) -> bool:
        return name.rsplit(".", 1)[-1] == "head"

    def clear_native_weight_cache(self) -> None:
        """Discard statically packed weights without changing counters."""

        self._native_weight_cache.clear()

    def set_collect_native_sparse_stats(self, enabled: bool) -> None:
        """Toggle the synchronizing native tile-activity evidence path."""

        if enabled and not (
            self.bitpack_backend in self.NATIVE_BITPACK_BACKENDS
            and self.spec.sparsity
        ):
            raise ValueError(
                "native sparse stats require a sparse bit-pack native runtime"
            )
        self.collect_native_sparse_stats = bool(enabled)
        self.metadata["native_sparse_stats"] = (
            "synchronizing_evidence_pass" if enabled else "disabled"
        )

    def _prepare_native_linear(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, Any], Any, torch.Tensor, float]:
        required = (
            "_deploy_qweight",
            "_deploy_weight_scale",
            "_deploy_weight_bits",
            "_deploy_weight_bits_value",
            "_deploy_input_scale",
            "_deploy_input_scale_value",
        )
        missing = [item for item in required if not hasattr(linear, item)]
        if missing:
            raise RuntimeError(
                f"{self.bitpack_backend} layer {name!r} is missing deploy metadata: "
                + ", ".join(missing)
            )
        qweight = linear._deploy_qweight
        weight_scale = linear._deploy_weight_scale
        weight_bits = linear._deploy_weight_bits_value
        activation_scale = linear._deploy_input_scale_value
        if weight_bits != self.native_weight_bits:
            raise ValueError(
                f"{self.bitpack_backend} requires W{self.native_weight_bits} metadata "
                f"for {name!r}; got W{weight_bits}"
            )
        packed_fp16_token = (
            self.snn_opt_variant in {
                "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                "S8", "S8.1", "S8.3",
            }
            and x_delta.dtype == torch.float16
            and name in self._native_stbif_pending
        )
        if x_delta.device.type != "cuda" or not (
            x_delta.dtype == torch.float32 or packed_fp16_token
        ):
            raise TypeError(
                f"{self.bitpack_backend} requires CUDA float32 input or an "
                f"S3/S4 packed-consumer token for {name!r}"
            )
        if qweight.dtype != torch.int8 or qweight.ndim != 2:
            raise TypeError(
                f"{self.bitpack_backend} requires a 2-D int8 qweight for {name!r}"
            )
        if tuple(qweight.shape) != tuple(linear.weight.shape):
            raise ValueError(
                f"native W{self.native_weight_bits} shape does not match Linear {name!r}"
            )
        if qweight.device != x_delta.device or weight_scale.device != x_delta.device:
            raise ValueError(
                f"native W{self.native_weight_bits} metadata device does not match "
                f"input for {name!r}"
            )
        expected_parameter_dtype = (
            torch.float16
            if self.snn_opt_variant in {
                "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
                "S8.1", "S8.3",
            }
            else torch.float32
        )
        if weight_scale.dtype != expected_parameter_dtype:
            raise TypeError(
                f"{self.bitpack_backend} requires {expected_parameter_dtype} "
                f"weight scales for {name!r}"
            )
        if weight_scale.numel() != linear.out_features:
            raise ValueError(
                f"{self.bitpack_backend} requires per-output-channel scales for {name!r}"
            )
        if x_delta.shape[-1] != linear.in_features:
            raise ValueError(f"native input width does not match Linear {name!r}")
        if bias is not None and (
            bias.device != x_delta.device
            or bias.dtype != expected_parameter_dtype
            or bias.numel() != linear.out_features
        ):
            raise TypeError(f"native bias contract does not match Linear {name!r}")
        if not isinstance(activation_scale, float) or not (
            activation_scale > 0
        ):
            raise ValueError(f"invalid native activation scale for {name!r}")

        api = self._ensure_native_api()
        cache_key = self._native_cache_key(qweight)
        cached = self._native_weight_cache.get(linear)
        if cached is None or cached[0] != cache_key:
            self._count("native_weight_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"native W{self.native_weight_bits} weight cache miss after warmup "
                    f"for {name!r}"
                )
            packed_weight = api["pack_weight"](qweight, validate=True)
            self._native_weight_cache[linear] = (cache_key, packed_weight)
            self._count("native_weight_pack_calls", name)
            self.counters["native_weight_packed_bytes"] = int(
                self.counters["native_weight_packed_bytes"]
            ) + int(packed_weight.packed_bytes) + int(
                getattr(packed_weight, "s8_packed_bytes", 0)
            )
        else:
            packed_weight = cached[1]
            self._count("native_weight_cache_hits", name)
        return api, packed_weight, weight_scale, activation_scale

    def _s4_linear_parameters(
        self,
        name: str,
        linear: nn.Linear,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Cache FP16 epilogue operands for ordinary non-fused W4A2 linears."""

        key = (
            self._native_cache_key(weight_scale),
            None if bias is None else self._native_cache_key(bias),
        )
        bias_key = None if bias is None else self._native_cache_key(bias)
        cache_slot = (linear, bias_key)
        cached = self._native_s4_linear_parameter_cache.get(cache_slot)
        if cached is None or cached[0] != key:
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S4 FP16 linear parameter cache miss after warmup for {name!r}"
                )
            half_scale = weight_scale.to(dtype=torch.float16).contiguous()
            half_bias = (
                None
                if bias is None
                else bias.to(dtype=torch.float16).contiguous()
            )
            cached = (key, half_scale, half_bias)
            self._native_s4_linear_parameter_cache[cache_slot] = cached
            self._count("native_s4_linear_parameter_cache_misses", name)
        else:
            self._count("native_s4_linear_parameter_cache_hits", name)
        return cached[1], cached[2]

    def _s9_fc2_is_scheduled(
        self, name: str, timestep: Optional[int] = None
    ) -> bool:
        if not self.s9_enabled or not name.endswith(".mlp.fc2.0"):
            return False
        if self.s9_timesteps is not None and timestep is not None:
            if timestep not in self.s9_timesteps:
                return False
        if self.s9_fc2_blocks is None:
            return True
        marker = ".blocks."
        marker_offset = name.find(marker)
        if marker_offset < 0:
            raise RuntimeError(f"cannot resolve transformer block from {name!r}")
        suffix = name[marker_offset + len(marker) :]
        block_text, separator, _ = suffix.partition(".")
        if not separator or not block_text.isdigit():
            raise RuntimeError(f"cannot resolve transformer block from {name!r}")
        return int(block_text) in self.s9_fc2_blocks

    def _s9_schedule_activation(
        self,
        consumer_name: str,
        pending: Dict[str, Any],
        activation: Any,
    ) -> Optional[torch.Tensor]:
        """Schedule one real S9-Aggressive producer frame exactly once."""

        if not self.s9_enabled:
            return None
        cached_tags = pending.get("s9_density_tags")
        if cached_tags is not None:
            return cached_tags

        producer = str(pending["producer"])
        slot = None
        for slots in (
            self._native_dyht_endpoint_stbif_slots,
            self._native_dyht_stbif_slots,
            self._native_stbif_slots,
            self._native_w4_proj_residual_dyht_stbif_slots,
        ):
            candidate = slots.get(producer)
            if candidate is not None:
                slot = candidate
                break
        if slot is None:
            raise RuntimeError(
                f"S9 cannot resolve persistent state for producer {producer!r}"
            )
        state = slot.get("state")
        workspace = slot.get("workspace")
        if state is None or workspace is None:
            raise RuntimeError(f"S9 producer slot {producer!r} is incomplete")
        tracer = getattr(state, "tracer", None)
        if tracer is None:
            raise RuntimeError(f"S9 producer {producer!r} has no tracer state")
        voltage = getattr(state, "voltage", None)
        if voltage is not None and voltage.numel() != tracer.numel():
            raise RuntimeError(
                f"S9 producer {producer!r} uses an unsupported packed voltage state"
            )

        output_layout = str(getattr(workspace, "output_layout", "identity"))
        heads = tokens = head_dim = 1
        if output_layout == "heads_to_channels":
            if tracer.ndim != 4:
                raise RuntimeError(
                    f"S9 heads_to_channels producer {producer!r} requires [B,H,N,D] state"
                )
            heads = int(tracer.shape[1])
            tokens = int(tracer.shape[2])
            head_dim = int(tracer.shape[3])

        tag_key = (
            activation.device.type,
            activation.device.index,
            activation.padded_rows,
            activation.in_features,
        )
        tag_slot = self._s9_tag_slots.get(producer)
        if tag_slot is None or tag_slot[0] != tag_key:
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S9 tag workspace miss after warmup for {producer!r}"
                )
            density_tags = torch.empty(
                (activation.padded_rows // 16,),
                dtype=torch.int32,
                device=activation.device,
            )
            self._s9_tag_slots[producer] = (tag_key, density_tags)
            self._count("s9_tag_workspace_allocations", producer)
            self.counters["s9_tag_workspace_allocated_bytes"] = int(
                self.counters["s9_tag_workspace_allocated_bytes"]
            ) + density_tags.numel() * density_tags.element_size()
        else:
            density_tags = tag_slot[1]

        scheduler = self._ensure_native_api()["s9_scheduler"]
        if scheduler is None:
            raise RuntimeError("S9 scheduler is unavailable for this backend")
        scheduler(
            activation,
            density_tags,
            voltage=voltage,
            tracer=tracer,
            output_layout=output_layout,
            heads=heads,
            tokens=tokens,
            head_dim=head_dim,
            binary_count=self.s9_binary_count,
        )
        pending["s9_density_tags"] = density_tags
        self._count("s9_scheduler_calls", producer)
        return density_tags

    @torch.inference_mode()
    def native_s753_w4_endpoint_stbif_step(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        residual_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        timestep: int,
        output_name: str,
        output_consumer: str,
        scale_over_threshold: torch.Tensor,
        endpoint_bias: torch.Tensor,
        threshold: float,
        qmin: int,
        qmax: int,
        schedule_source: str,
        boundary_kind: str,
    ) -> torch.Tensor:
        """Fuse a packed W4 linear with one canonical S7 endpoint boundary."""

        if boundary_kind == "projection":
            selected = self.native_w4_proj_residual_dyht_stbif_should_fuse(
                name, output_name, output_consumer
            )
        elif boundary_kind == "fc2_next_norm1":
            selected = self.native_w4_fc2_next_norm1_should_fuse(
                name, output_name, output_consumer
            )
        else:
            raise ValueError(f"unknown S7.5.3 boundary kind {boundary_kind!r}")
        if not self.s753_fused_endpoints or not selected:
            raise RuntimeError(
                f"{name!r} -> {output_name!r} is not an enabled S7.5.3 boundary"
            )
        if timestep < 0 or timestep >= endpoint_bias.shape[0]:
            raise ValueError(
                f"S7.5.3 timestep {timestep} is outside endpoint table "
                f"[0,{endpoint_bias.shape[0]}) for {output_name!r}"
            )
        if threshold <= 0.0 or qmin > 0 or qmax < 0:
            raise ValueError("S7.5.3 requires a positive threshold and signed qrange")
        if output_consumer in self._native_stbif_pending:
            raise RuntimeError(
                f"S7.5.3 endpoint {output_name!r} overwrote an unconsumed frame"
            )

        self._count("linear_calls", name)
        native_api, packed_weight, weight_scale, activation_scale = (
            self._prepare_native_linear(name, linear, x_delta, bias)
        )
        fused_step = native_api["linear_packed_endpoint_stbif"]
        if fused_step is None:
            raise RuntimeError("S7.5.3 fused endpoint API requires native W4A2")
        weight_scale, bias = self._s4_linear_parameters(
            name, linear, weight_scale, bias
        )

        input_producer = native_stbif_producer(name)
        if input_producer is None:
            raise RuntimeError(f"S7.5.3 has no packed producer for {name!r}")
        pending = self._native_stbif_pending.get(name)
        if pending is None:
            self._count("native_stbif_cache_misses", name)
            raise RuntimeError(
                f"S7.5.3 consumer {name!r} requires producer {input_producer!r}"
            )
        try:
            activation = pending["frame"]
            if pending["producer"] != input_producer:
                raise RuntimeError(f"S7.5.3 producer mismatch for {name!r}")
            if int(pending["timestep"]) != timestep:
                raise RuntimeError(
                    f"S7.5.3 timestep mismatch for {name!r}: "
                    f"producer={pending['timestep']}, consumer={timestep}"
                )
            if (
                tuple(activation.input_shape) != tuple(x_delta.shape)
                or activation.device != x_delta.device
                or activation.in_features != linear.in_features
                or activation.rows != x_delta.numel() // linear.in_features
                or activation.activation_scale != activation_scale
            ):
                raise RuntimeError(f"S7.5.3 packed frame mismatch for {name!r}")
            if bool(pending["signaware"]):
                raise RuntimeError("S7.5.3 requires the dense packed-input contract")
            if self.collect_native_sparse_stats:
                raise RuntimeError(
                    "synchronizing sparse stats are unavailable for S7.5.3"
                )
        except Exception:
            self._native_stbif_pending.pop(name, None)
            raise
        self._native_stbif_pending.pop(name, None)
        self._count("native_aw_linear_calls", name)
        self._count("native_dense_aw_linear_calls", name)
        self._count("native_stbif_cache_hits", name)
        if self.spec.sparsity:
            self._count("native_sparse_policy_skips", name)

        output_shape = (*activation.input_shape[:-1], linear.out_features)
        if (
            tuple(residual_delta.shape) != output_shape
            or residual_delta.dtype != torch.float16
            or residual_delta.device != activation.device
            or not residual_delta.is_contiguous()
        ):
            raise TypeError(
                f"S7.5.3 residual for {name!r} must be contiguous CUDA FP16 "
                f"with shape {output_shape}"
            )

        parameter_key = (
            self._native_cache_key(scale_over_threshold),
            self._native_cache_key(endpoint_bias),
        )
        cached_parameters = self._native_s7_endpoint_parameter_cache.get(
            output_name
        )
        if cached_parameters is None or cached_parameters[0] != parameter_key:
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S7.5.3 endpoint parameter cache miss after warmup for "
                    f"{output_name!r}"
                )
            cached_parameters = (
                parameter_key,
                scale_over_threshold.to(dtype=torch.float16).contiguous(),
                endpoint_bias.to(dtype=torch.float16).contiguous(),
            )
            self._native_s7_endpoint_parameter_cache[output_name] = (
                cached_parameters
            )
            self._count("native_s7_endpoint_parameter_cache_misses", output_name)
        else:
            self._count("native_s7_endpoint_parameter_cache_hits", output_name)
        scale_over_threshold, endpoint_bias = cached_parameters[1:]

        endpoint_api = self._ensure_native_dyht_endpoint_stbif_api()
        stbif_api = self._ensure_native_stbif_api()
        slot_key = (
            output_shape,
            activation.device.type,
            activation.device.index,
            self._native_cache_key(scale_over_threshold),
            self._native_cache_key(endpoint_bias),
            float(threshold),
            int(qmin),
            int(qmax),
        )
        slot = self._native_dyht_endpoint_stbif_slots.get(output_name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", output_name)
            self._count("s753_endpoint_cache_misses", output_name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S7.5.3 endpoint cache miss after warmup for {output_name!r}"
                )
            state = endpoint_api["State"].create(residual_delta)
            workspace = stbif_api["Workspace"].create(
                residual_delta, output_layout="identity"
            )
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "linear_token": workspace.spike,
            }
            self._native_dyht_endpoint_stbif_slots[output_name] = slot
            self._count("native_stbif_state_allocations", output_name)
            self._count("native_stbif_workspace_allocations", output_name)
            allocated_tensors = (
                state.cumulative_input,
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
            )
            allocated_bytes = sum(
                self._tensor_bytes(tensor) for tensor in allocated_tensors
            )
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("s753_endpoint_cache_hits", output_name)

        state = slot["state"]
        if int(state.current_step) != timestep:
            raise RuntimeError(
                f"S7.5.3 state for {output_name!r} expected timestep "
                f"{state.current_step}, got {timestep}"
            )
        frame = fused_step(
            activation,
            packed_weight,
            weight_scale,
            residual_delta,
            slot["workspace"].spike,
            scale_over_threshold,
            endpoint_bias,
            state,
            slot["workspace"],
            bias,
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            validate_packed=self.validate_native_inputs,
        )
        if (
            self.s12_t1_w4a1
            and timestep == 0
            and boundary_kind == "fc2_next_norm1"
        ):
            self._count("s12_fc2_t1_w4a1_fused_calls", name)
            if self.s12_1_fc2_tile != "0":
                self._count("s12_1_fc2_t1_fused_calls", name)
        if not isinstance(frame, native_api["PackedA2"]):
            raise RuntimeError("S7.5.3 returned an incompatible packed frame")
        self._native_stbif_pending[output_consumer] = {
            "producer": output_name,
            "frame": frame,
            "linear_token": slot["linear_token"],
            "signaware": False,
            "timestep": timestep,
        }

        self._count("spike_calls", output_name)
        self._count("native_bitpack_boundary_calls", output_name)
        self._count("native_stbif_calls", output_name)
        self._count("native_stbif_cache_stores", output_name)
        kind_counter = (
            "s753_projection_endpoint_calls"
            if boundary_kind == "projection"
            else "s753_fc2_next_norm1_calls"
        )
        self._count(kind_counter, output_name)
        self.counters["native_stbif_producer_launches"] = int(
            self.counters["native_stbif_producer_launches"]
        ) + 1
        output_elements = frame.rows * frame.in_features
        self.counters["native_stbif_dense_writes_elided"] = int(
            self.counters["native_stbif_dense_writes_elided"]
        ) + output_elements
        self.counters["s753_dense_linear_writes_elided"] = int(
            self.counters["s753_dense_linear_writes_elided"]
        ) + output_elements
        self.counters["s753_endpoint_launches_elided"] = int(
            self.counters["s753_endpoint_launches_elided"]
        ) + 1
        self.counters["s753_logical_handoff_bytes_elided"] = int(
            self.counters["s753_logical_handoff_bytes_elided"]
        ) + 2 * output_elements * residual_delta.element_size()
        self._count("native_activation_pack_calls", output_name)
        packed_bytes = 2 * frame.padded_rows * (
            frame.padded_in_features // 8
        )
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + packed_bytes
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + output_elements
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + packed_bytes // 4
        layers = self.metadata["s753_fused_endpoint_layers"]
        assert isinstance(layers, dict)
        layers[output_name] = {
            "kind": boundary_kind,
            "linear": name,
            "consumer": output_consumer,
            "input_features": int(linear.in_features),
            "output_features": int(linear.out_features),
            "schedule_source": schedule_source,
            "state": ["cumulative_input_fp16", "tracer_int8"],
            "state_specialization": (
                "compile_time_init; runtime_steady"
                if self.s10_fused_stbif_vec4
                else "runtime_init_or_steady"
            ),
            "dense_linear_handoff": "elided",
            "state_transition": "exactly_one_timestep_per_call",
        }
        return slot["workspace"].spike

    def native_w4_proj_residual_dyht_stbif_step(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        residual_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        timestep: int,
        output_name: str,
        output_consumer: str,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        threshold: float,
        qmin: int,
        qmax: int,
    ) -> torch.Tensor:
        """Advance one projection/residual/DyHT/ST-BIF timestep."""

        if not self.native_w4_proj_residual_dyht_stbif_should_fuse(
            name, output_name, output_consumer
        ):
            raise RuntimeError(
                f"{name!r} / {output_name!r} / {output_consumer!r} is not "
                "the fused attention projection boundary"
            )
        if timestep < 0:
            raise ValueError("fused W4 projection timestep must be nonnegative")
        if (
            not isinstance(threshold, float)
            or threshold <= 0.0
            or qmin != -2
            or qmax != 2
        ):
            raise ValueError(
                "fused W4 projection requires a positive threshold and "
                "A2 qrange [-2,2]"
            )
        if output_consumer in self._native_stbif_pending:
            raise RuntimeError(
                "fused W4 projection overwrote an unconsumed norm2 frame "
                f"for {output_consumer!r}"
            )

        self._count("linear_calls", name)
        native_api, packed_weight, weight_scale, activation_scale = (
            self._prepare_native_linear(name, linear, x_delta, bias)
        )
        fused_api = self._ensure_native_w4_proj_residual_dyht_stbif_api()

        input_producer = native_stbif_producer(name)
        assert input_producer is not None
        pending = self._native_stbif_pending.get(name)
        if pending is None:
            self._count("native_stbif_cache_misses", name)
            raise RuntimeError(
                f"fused W4 projection consumer {name!r} requires producer "
                f"{input_producer!r}"
            )
        try:
            if pending["producer"] != input_producer:
                raise RuntimeError(
                    f"fused ST-BIF producer mismatch for {name!r}"
                )
            if int(pending["timestep"]) != timestep:
                raise RuntimeError(
                    f"fused ST-BIF timestep mismatch for {name!r}: "
                    f"producer={pending['timestep']}, consumer={timestep}"
                )
            activation = pending["frame"]
            if (
                tuple(activation.input_shape) != tuple(x_delta.shape)
                or activation.device != x_delta.device
                or activation.in_features != linear.in_features
                or activation.rows
                != x_delta.numel() // linear.in_features
            ):
                raise RuntimeError(
                    f"fused ST-BIF packed frame mismatch for {name!r}"
                )
            if activation.activation_scale != activation_scale:
                raise RuntimeError(
                    f"fused ST-BIF activation scale mismatch for {name!r}"
                )
            if bool(pending["signaware"]):
                raise RuntimeError(
                    "fused W4 projection requires the dense packed input "
                    "contract"
                )
            if self.collect_native_sparse_stats:
                raise RuntimeError(
                    "synchronizing sparse stats are unavailable for fused "
                    "W4 projection"
                )
        except Exception:
            self._native_stbif_pending.pop(name, None)
            raise
        # S9's measured profitable scope is the sparse FC1 output consumed by
        # FC2. Scheduling this dense norm2 input would add a launch while its
        # overwhelmingly Tag=11 distribution saves essentially no BMMA work.
        if not self.s9_enabled:
            self._s9_schedule_activation(name, pending, activation)
        self._native_stbif_pending.pop(name, None)
        self._count("native_aw_linear_calls", name)
        self._count("native_dense_aw_linear_calls", name)
        self._count("native_stbif_cache_hits", name)
        if self.spec.sparsity:
            self._count("native_sparse_policy_skips", name)

        output_shape = (*activation.input_shape[:-1], linear.out_features)
        if tuple(residual_delta.shape) != output_shape:
            raise RuntimeError(
                f"residual shape does not match projection output for {name!r}"
            )
        slot_key = (
            output_shape,
            activation.device.type,
            activation.device.index,
            self._native_cache_key(alpha),
            self._native_cache_key(beta),
            self._native_cache_key(gamma),
            float(threshold),
            int(qmin),
            int(qmax),
        )
        slot = self._native_w4_proj_residual_dyht_stbif_slots.get(
            output_name
        )
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", output_name)
            self._count(
                "native_w4_proj_residual_dyht_stbif_cache_misses",
                output_name,
            )
            if self._native_caches_sealed:
                raise RuntimeError(
                    "native W4 projection/residual/DyHT/ST-BIF cache miss "
                    f"after warmup for {output_name!r}"
                )
            state = fused_api["State"].create(residual_delta)
            workspace = fused_api["Workspace"].create(residual_delta)
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "linear_token": workspace.residual_output,
            }
            self._native_w4_proj_residual_dyht_stbif_slots[
                output_name
            ] = slot
            self._count("native_stbif_state_allocations", output_name)
            self._count("native_stbif_workspace_allocations", output_name)
            self._count(
                "native_w4_proj_residual_dyht_stbif_state_allocations",
                output_name,
            )
            self._count(
                "native_w4_proj_residual_dyht_stbif_workspace_allocations",
                output_name,
            )
            tensors = (
                state.cumulative_input,
                state.voltage,
                state.tracer,
                workspace.residual_output,
                workspace.positive,
                workspace.negative,
                workspace.coarse_flags,
                workspace.fine_flags,
                workspace.positive_fine_flags,
                workspace.negative_fine_flags,
                workspace.tile_list,
                workspace.tile_count,
            )
            allocated_bytes = sum(
                self._tensor_bytes(tensor) for tensor in tensors
            )
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes
            allocation_counter = (
                "native_w4_proj_residual_dyht_stbif_allocated_bytes"
            )
            self.counters[allocation_counter] = int(
                self.counters[allocation_counter]
            ) + allocated_bytes
        else:
            self._count(
                "native_w4_proj_residual_dyht_stbif_cache_hits",
                output_name,
            )
        if int(slot["state"].current_step) != timestep:
            raise RuntimeError(
                f"native W4 projection state for {output_name!r} expected "
                f"timestep {slot['state'].current_step}, got {timestep}"
            )

        produced = fused_api["step"](
            activation,
            packed_weight,
            weight_scale,
            residual_delta,
            alpha,
            beta,
            gamma,
            slot["state"],
            slot["workspace"],
            threshold=threshold,
            qmin=qmin,
            qmax=qmax,
            bias=bias,
        )
        frame = produced.packed
        if not isinstance(frame, native_api["PackedA2"]):
            raise RuntimeError(
                "fused W4 projection returned an incompatible packed frame"
            )
        self._native_stbif_pending[output_consumer] = {
            "producer": output_name,
            "frame": frame,
            "linear_token": slot["linear_token"],
            "signaware": False,
            "timestep": timestep,
        }

        self._count("spike_calls", output_name)
        self._count("native_bitpack_boundary_calls", output_name)
        self._count("native_stbif_calls", output_name)
        self._count("native_stbif_cache_stores", output_name)
        self._count(
            "native_w4_proj_residual_dyht_stbif_calls", output_name
        )
        self.counters["native_stbif_producer_launches"] = int(
            self.counters["native_stbif_producer_launches"]
        ) + 1
        output_elements = frame.rows * frame.in_features
        self.counters["native_stbif_dense_writes_elided"] = int(
            self.counters["native_stbif_dense_writes_elided"]
        ) + output_elements
        baseline_launches = 7 if timestep == 0 else 9
        baseline_counter = (
            "native_w4_proj_residual_dyht_stbif_"
            "baseline_launches_subsumed"
        )
        self.counters[baseline_counter] = int(
            self.counters[baseline_counter]
        ) + baseline_launches
        elided_counter = (
            "native_w4_proj_residual_dyht_stbif_"
            "generic_launches_elided"
        )
        self.counters[elided_counter] = int(
            self.counters[elided_counter]
        ) + baseline_launches - 1
        projection_write_counter = (
            "native_w4_proj_residual_dyht_stbif_"
            "projection_dense_writes_elided"
        )
        self.counters[projection_write_counter] = int(
            self.counters[projection_write_counter]
        ) + output_elements
        residual_write_counter = (
            "native_w4_proj_residual_dyht_stbif_residual_dense_writes"
        )
        self.counters[residual_write_counter] = int(
            self.counters[residual_write_counter]
        ) + output_elements
        self._count("native_activation_pack_calls", output_name)
        packed_bytes = 2 * frame.padded_rows * (
            frame.padded_in_features // 8
        )
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + packed_bytes
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + output_elements
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + packed_bytes // 4
        layers = self.metadata[
            "native_w4_proj_residual_dyht_stbif_layers"
        ]
        assert isinstance(layers, dict)
        layers[output_name] = {
            "linear": name,
            "input_producer": input_producer,
            "consumer": output_consumer,
            "channels": int(output_shape[-1]),
            "threshold": threshold,
            "qmin": qmin,
            "qmax": qmax,
            "tracer_dtype": "float32",
            "projection_dense_write": "elided",
            "residual_dense_write": "preserved",
            "occupancy_metadata": "conservative_all_active",
            "state_transition": "exactly_one_timestep_per_call",
        }
        return produced.residual_output

    def native_w4_fc1_stbif_step(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        timestep: int,
        output_name: str,
        threshold: float,
        qmin: int,
        qmax: int,
    ) -> torch.Tensor:
        """Run one packed W4 FC1 and its current-step output neuron."""

        if not self.native_w4_fc1_stbif_should_fuse(name, output_name):
            raise RuntimeError(
                f"{name!r} / {output_name!r} is not a fused W4 FC1 producer"
            )
        if timestep < 0:
            raise ValueError("fused W4 FC1 timestep must be nonnegative")
        if (
            not isinstance(threshold, float)
            or threshold <= 0.0
            or qmin != 0
            or qmax != 2
        ):
            raise ValueError(
                "fused W4 FC1 requires a positive threshold and qrange [0,2]"
            )
        output_mapping = native_stbif_consumer(output_name)
        assert output_mapping is not None
        output_consumer, output_layout = output_mapping
        if output_layout != "identity":
            raise RuntimeError("fused W4 FC1 output requires identity layout")
        if output_consumer in self._native_stbif_pending:
            raise RuntimeError(
                f"fused W4 FC1 overwrote an unconsumed frame for {output_consumer!r}"
            )

        self._count("linear_calls", name)
        api, packed_weight, weight_scale, activation_scale = (
            self._prepare_native_linear(name, linear, x_delta, bias)
        )
        fused_linear = api["linear_packed_stbif"]
        state_type = api["packed_stbif_state"]
        workspace_type = api["packed_stbif_workspace"]
        if fused_linear is None or state_type is None or workspace_type is None:
            raise RuntimeError("the selected native backend lacks W4 FC1 fusion")

        input_producer = native_stbif_producer(name)
        assert input_producer is not None
        pending = self._native_stbif_pending.get(name)
        if pending is None:
            self._count("native_stbif_cache_misses", name)
            raise RuntimeError(
                f"fused W4 FC1 consumer {name!r} requires producer "
                f"{input_producer!r}"
            )
        try:
            if pending["producer"] != input_producer:
                raise RuntimeError(
                    f"fused ST-BIF producer mismatch for {name!r}"
                )
            if int(pending["timestep"]) != timestep:
                raise RuntimeError(
                    f"fused ST-BIF timestep mismatch for {name!r}: "
                    f"producer={pending['timestep']}, consumer={timestep}"
                )
            activation = pending["frame"]
            if (
                tuple(activation.input_shape) != tuple(x_delta.shape)
                or activation.device != x_delta.device
                or activation.in_features != linear.in_features
                or activation.rows
                != x_delta.numel() // linear.in_features
            ):
                raise RuntimeError(
                    f"fused ST-BIF packed frame mismatch for {name!r}"
                )
            if activation.activation_scale != activation_scale:
                raise RuntimeError(
                    f"fused ST-BIF activation scale mismatch for {name!r}"
                )
            if bool(pending["signaware"]):
                raise RuntimeError(
                    "fused W4 FC1 requires the dense packed input contract"
                )
            if self.collect_native_sparse_stats:
                raise RuntimeError(
                    "synchronizing sparse stats are unavailable for fused W4 FC1"
                )
        except Exception:
            self._native_stbif_pending.pop(name, None)
            raise
        if not self.s9_enabled:
            self._s9_schedule_activation(name, pending, activation)
        self._native_stbif_pending.pop(name, None)
        self._count("native_aw_linear_calls", name)
        self._count("native_dense_aw_linear_calls", name)
        self._count("native_stbif_cache_hits", name)
        if self.spec.sparsity:
            self._count("native_sparse_policy_skips", name)

        output_shape = (*activation.input_shape[:-1], linear.out_features)
        fp16_fc1_epilogue = (
            self.snn_opt_variant in {
                "S3", "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5",
                "S8", "S8.1", "S8.3",
            }
            and not bool(
                getattr(self, "asynct_bias_allocation_fp32_fc1", False)
            )
        )
        fc1_voltage_dtype = (
            torch.float16 if fp16_fc1_epilogue else torch.float32
        )
        allocate_s9_fc2 = self._s9_fc2_is_scheduled(output_consumer)
        slot_key = (
            output_shape,
            activation.device.type,
            activation.device.index,
            float(threshold),
            fc1_voltage_dtype,
            allocate_s9_fc2,
        )
        slot = self._native_stbif_slots.get(output_name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_stbif_cache_misses", output_name)
            self._count("native_w4_fc1_stbif_cache_misses", output_name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    "native W4 FC1 ST-BIF cache miss after warmup for "
                    f"{output_name!r}"
                )
            state = state_type.create(
                activation,
                linear.out_features,
                voltage_dtype=fc1_voltage_dtype,
            )
            workspace = workspace_type.create(
                activation,
                linear.out_features,
                s9_schedule=allocate_s9_fc2,
            )
            fp16_weight_scale = (
                weight_scale.to(dtype=torch.float16)
                if fp16_fc1_epilogue
                else None
            )
            fp32_weight_scale = (
                weight_scale.to(dtype=torch.float32).contiguous()
                if (
                    not fp16_fc1_epilogue
                    and weight_scale.dtype != torch.float32
                )
                else None
            )
            slot = {
                "key": slot_key,
                "state": state,
                "workspace": workspace,
                "fp16_epilogue": fp16_fc1_epilogue,
                # The packed FC2 consumer only observes token metadata.
                "linear_token": state.voltage,
                "fp16_weight_scale": fp16_weight_scale,
                "fp32_weight_scale": fp32_weight_scale,
                # Learned bias allocation changes this operand every timestep.
                # Cache converted rows separately instead of pinning T0's row.
                "epilogue_bias_cache": {},
            }
            self._native_stbif_slots[output_name] = slot
            self._count("native_stbif_state_allocations", output_name)
            self._count("native_stbif_workspace_allocations", output_name)
            self._count(
                "native_w4_fc1_stbif_state_allocations", output_name
            )
            self._count(
                "native_w4_fc1_stbif_workspace_allocations", output_name
            )
            tensors = (
                state.voltage,
                state.tracer,
                workspace.positive,
                workspace.negative,
                workspace.coarse_flags,
                workspace.fine_flags,
                workspace.positive_fine_flags,
                workspace.negative_fine_flags,
                workspace.tile_list,
                workspace.tile_count,
                *(
                    (
                        workspace.s9_block_state,
                        workspace.s9_density_tags,
                        workspace.s9_previous_density_tags,
                    )
                    if workspace.s9_block_state is not None
                    and workspace.s9_density_tags is not None
                    and workspace.s9_previous_density_tags is not None
                    else ()
                ),
                *(
                    (
                        workspace.s8_segment_counts,
                        workspace.s8_segment_entries,
                    )
                    if workspace.s8_segment_counts is not None
                    and workspace.s8_segment_entries is not None
                    else ()
                ),
                *(
                    (workspace.s8_counts, workspace.s8_entries)
                    if workspace.s8_counts is not None
                    and workspace.s8_entries is not None
                    else ()
                ),
                *(
                    (workspace.s8_row_headers, workspace.s8_row_entries)
                    if workspace.s8_row_headers is not None
                    and workspace.s8_row_entries is not None
                    else ()
                ),
                *(
                    (
                        workspace.s83_row_headers,
                        workspace.s83_row_k_indices,
                        workspace.s83_row_masks,
                    )
                    if workspace.s83_row_headers is not None
                    and workspace.s83_row_k_indices is not None
                    and workspace.s83_row_masks is not None
                    else ()
                ),
                *(
                    (fp16_weight_scale,)
                    if fp16_weight_scale is not None
                    else ()
                ),
                *(
                    (fp32_weight_scale,)
                    if fp32_weight_scale is not None
                    else ()
                ),
            )
            allocated_bytes = sum(
                self._tensor_bytes(tensor) for tensor in tensors
            )
            self.counters["native_stbif_allocated_bytes"] = int(
                self.counters["native_stbif_allocated_bytes"]
            ) + allocated_bytes
            self.counters["native_w4_fc1_stbif_allocated_bytes"] = int(
                self.counters["native_w4_fc1_stbif_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("native_w4_fc1_stbif_cache_hits", output_name)
        if int(slot["state"].current_step) != timestep:
            raise RuntimeError(
                f"native W4 FC1 state for {output_name!r} expected "
                f"timestep {slot['state'].current_step}, got {timestep}"
            )

        fused_weight_scale = (
            slot["fp16_weight_scale"]
            if bool(slot["fp16_epilogue"])
            else (
                slot["fp32_weight_scale"]
                if slot["fp32_weight_scale"] is not None
                else weight_scale
            )
        )
        fused_bias = bias
        state_dtype = slot["state"].voltage.dtype
        if bias is not None and bias.dtype != state_dtype:
            bias_key = self._native_cache_key(bias)
            bias_cache = slot["epilogue_bias_cache"]
            cached_bias = bias_cache.get(timestep)
            if cached_bias is None or cached_bias[0] != bias_key:
                if self._native_caches_sealed:
                    raise RuntimeError(
                        "native W4 FC1 timestep-bias cache miss after warmup "
                        f"for {output_name!r} at T{timestep + 1}"
                    )
                converted_bias = bias.to(
                    dtype=state_dtype
                ).contiguous()
                cached_bias = (bias_key, converted_bias)
                bias_cache[timestep] = cached_bias
                converted_bytes = self._tensor_bytes(converted_bias)
                self.counters["native_stbif_allocated_bytes"] = int(
                    self.counters["native_stbif_allocated_bytes"]
                ) + converted_bytes
                self.counters["native_w4_fc1_stbif_allocated_bytes"] = int(
                    self.counters["native_w4_fc1_stbif_allocated_bytes"]
                ) + converted_bytes
            fused_bias = cached_bias[1]
        schedule_s9_fc2 = self._s9_fc2_is_scheduled(
            output_consumer, timestep
        )
        frame = fused_linear(
            activation,
            packed_weight,
            fused_weight_scale,
            slot["state"],
            slot["workspace"],
            fused_bias,
            threshold=threshold,
            schedule_s9=schedule_s9_fc2,
            validate_packed=self.validate_native_inputs,
        )
        if self.s12_t1_w4a1 and timestep == 0:
            self._count("s12_fc1_t1_positive_only_calls", name)
        s9_density_tags = slot["workspace"].s9_density_tags
        if schedule_s9_fc2 and not self.s9_local_consumer:
            if (
                slot["workspace"].s9_block_state is None
                or s9_density_tags is None
            ):
                raise RuntimeError(
                    f"S9 FC1 workspace is missing fused scheduling state for {output_name!r}"
                )
            tag_key = (
                frame.device.type,
                frame.device.index,
                frame.padded_rows,
                frame.in_features,
            )
            self._s9_tag_slots[output_name] = (tag_key, s9_density_tags)
        use_signaware = (
            self.spec.sparsity
            and select_native_aw_sparse(
                self.native_aw_sparse_policy,
                output_consumer,
                timestep,
            )
        )
        self._native_stbif_pending[output_consumer] = {
            "producer": output_name,
            "frame": frame,
            "linear_token": slot["linear_token"],
            "signaware": use_signaware,
            "timestep": timestep,
            "s8_segment_counts": slot["workspace"].s8_segment_counts,
            "s8_segment_entries": slot["workspace"].s8_segment_entries,
            "s8_csr_row_ptr": slot["workspace"].s8_counts,
            "s8_csr_entries": slot["workspace"].s8_entries,
            "s8_row_headers": slot["workspace"].s8_row_headers,
            "s8_row_entries": slot["workspace"].s8_row_entries,
            "s83_row_headers": slot["workspace"].s83_row_headers,
            "s83_row_k_indices": slot["workspace"].s83_row_k_indices,
            "s83_row_masks": slot["workspace"].s83_row_masks,
            "s81_k64_flags": slot["workspace"].s81_k64_flags,
            "s81_int4_fragments": slot["workspace"].s81_int4_fragments,
            "s9_density_tags": (
                s9_density_tags if schedule_s9_fc2 else None
            ),
            "s9_partial_counts": slot["workspace"].s9_block_state,
            "s9_rollback_voltage": (
                slot["state"].voltage
                if schedule_s9_fc2 and not self.s9_fc1_gated_commit
                else None
            ),
            "s9_rollback_tracer": (
                slot["state"].tracer
                if schedule_s9_fc2 and not self.s9_fc1_gated_commit
                else None
            ),
        }
        if self.snn_opt_variant == "S8":
            has_csr = (
                slot["workspace"].s8_segment_counts is not None
                and slot["workspace"].s8_segment_entries is not None
                and slot["workspace"].s8_counts is not None
                and slot["workspace"].s8_entries is not None
            )
            has_rowslab = (
                slot["workspace"].s8_row_headers is not None
                and slot["workspace"].s8_row_entries is not None
            )
            if has_csr == has_rowslab:
                raise RuntimeError(
                    "S8 FC1 workspace must contain exactly one CSR format"
                )
            self._count("native_s8_slot_encode_calls", output_name)
        if self.snn_opt_variant == "S8.3":
            if (
                slot["workspace"].s83_row_headers is None
                or slot["workspace"].s83_row_k_indices is None
                or slot["workspace"].s83_row_masks is None
            ):
                raise RuntimeError("S8.3 FC1 workspace is incomplete")
            self._count("native_s83_slot_encode_calls", output_name)
        if self.snn_opt_variant == "S8.1":
            if (
                slot["workspace"].s81_k64_flags is None
                or slot["workspace"].s81_int4_fragments is None
            ):
                raise RuntimeError(
                    "S8.1 FC1 workspace is missing K64 bitmap/fragments"
                )
            self._count("native_s81_k64_flag_calls", output_name)

        self._count("spike_calls", output_name)
        self._count("native_bitpack_boundary_calls", output_name)
        self._count("native_stbif_calls", output_name)
        self._count("native_stbif_cache_stores", output_name)
        self._count("native_w4_fc1_stbif_calls", output_name)
        self.counters["native_stbif_producer_launches"] = int(
            self.counters["native_stbif_producer_launches"]
        ) + 1
        output_elements = frame.rows * frame.in_features
        self.counters["native_stbif_dense_writes_elided"] = int(
            self.counters["native_stbif_dense_writes_elided"]
        ) + output_elements
        self.counters["native_w4_fc1_stbif_dense_writes_elided"] = int(
            self.counters["native_w4_fc1_stbif_dense_writes_elided"]
        ) + output_elements
        self.counters["native_w4_fc1_stbif_generic_launches_elided"] = int(
            self.counters["native_w4_fc1_stbif_generic_launches_elided"]
        ) + 1
        if use_signaware:
            self._count("native_stbif_fine_metadata_calls", output_name)
        self._count("native_activation_pack_calls", output_name)
        packed_bytes = 2 * frame.padded_rows * (
            frame.padded_in_features // 8
        )
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + packed_bytes
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + output_elements
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + packed_bytes // 4
        layers = self.metadata["native_w4_fc1_stbif_layers"]
        assert isinstance(layers, dict)
        layers[output_name] = {
            "linear": name,
            "consumer": output_consumer,
            "threshold": threshold,
            "qmin": qmin,
            "qmax": qmax,
            "tracer_dtype": str(slot["state"].tracer.dtype).removeprefix(
                "torch."
            ),
            "voltage_dtype": str(
                slot["state"].voltage.dtype
            ).removeprefix("torch."),
            "epilogue_precision": (
                "fp16_half2_direct_accumulator"
                if bool(slot["fp16_epilogue"])
                else "fp32_shared_transpose"
            ),
            "occupancy_metadata": (
                "exact_m16_k64_fixed_coordinate"
                if self.snn_opt_variant == "S8.1"
                else (
                    "exact_m32_four_m8_union"
                    if self.snn_opt_variant == "S8.3"
                    else "conservative_all_active"
                )
            ),
            "state_transition": "exactly_one_timestep_per_call",
        }
        return slot["linear_token"]

    def _native_s8_fc2_step(
        self,
        name: str,
        activation: Any,
        packed_weight: Any,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        segment_counts: Optional[torch.Tensor],
        segment_entries: Optional[torch.Tensor],
        csr_row_ptr: Optional[torch.Tensor],
        csr_entries: Optional[torch.Tensor],
        row_headers: Optional[torch.Tensor],
        row_entries: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Consume one exact S8 8x1 slot frame into a fixed FP16 output."""

        if not name.endswith(".mlp.fc2.0"):
            raise RuntimeError("S8 sparse consumer is restricted to MLP FC2")
        if packed_weight.s8_data is None:
            raise RuntimeError(f"S8 K-major weight cache is missing for {name!r}")
        output_shape = (
            *activation.input_shape[:-1],
            packed_weight.out_features,
        )
        slot_key = (
            output_shape,
            activation.device.type,
            activation.device.index,
        )
        slot = self._native_s8_fc2_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_s8_fc2_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S8 FC2 output cache miss after warmup for {name!r}"
                )
            output = torch.empty(
                output_shape,
                dtype=torch.float16,
                device=activation.device,
            )
            slot = {"key": slot_key, "output": output}
            self._native_s8_fc2_slots[name] = slot
            self._count("native_s8_fc2_workspace_allocations", name)
            allocated_bytes = self._tensor_bytes(output)
            self.counters["native_s8_fc2_allocated_bytes"] = int(
                self.counters["native_s8_fc2_allocated_bytes"]
            ) + allocated_bytes
        else:
            self._count("native_s8_fc2_cache_hits", name)

        api = self._ensure_native_api()
        if row_headers is not None and row_entries is not None:
            sparse_linear = api["linear_packed_s8_rowslab_out"]
            if sparse_linear is None:
                raise RuntimeError("the selected backend lacks S8 row-slab FC2")
            sparse_linear(
                activation,
                packed_weight,
                weight_scale,
                row_headers,
                row_entries,
                slot["output"],
                bias,
                validate_packed=self.validate_native_inputs,
            )
            activation_layout = "int32_row_slab_header_plus_k_pn_entries"
            csr_build = "producer_atomic_append_no_builder_launch"
        else:
            if any(
                tensor is None
                for tensor in (
                    segment_counts,
                    segment_entries,
                    csr_row_ptr,
                    csr_entries,
                )
            ):
                raise RuntimeError("S8 compact CSR workspace is incomplete")
            sparse_linear = api["linear_packed_s8_csr_out"]
            if sparse_linear is None:
                raise RuntimeError("the selected native backend lacks S8 FC2")
            sparse_linear(
                activation,
                packed_weight,
                weight_scale,
                segment_counts,
                segment_entries,
                csr_row_ptr,
                csr_entries,
                slot["output"],
                bias,
                validate_packed=self.validate_native_inputs,
            )
            activation_layout = "int32_csr_row_ptr_plus_k_pn_entries"
            csr_build = "25_independent_M8_CTAs_no_atomic_no_grid_sync"
        self._count("native_s8_fc2_calls", name)
        self.counters["native_s8_fc2_dense_aw_launches_elided"] = int(
            self.counters["native_s8_fc2_dense_aw_launches_elided"]
        ) + 1
        layers = self.metadata["native_s8_fc2_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "input_shape": list(activation.input_shape),
            "output_shape": list(output_shape),
            "token_group": 8,
            "activation_layout": activation_layout,
            "csr_build": csr_build,
            "tensor_core_tile": "mma_m16n8k64_s4_s4",
            "weight_layout": "static_k_major_w4",
            "output_dtype": "float16",
            "state_transition": "stateless_current_timestep_only",
            "temporal_merge": False,
        }
        return slot["output"]

    def _native_s83_fc2_step(
        self,
        name: str,
        activation: Any,
        packed_weight: Any,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        row_headers: torch.Tensor,
        row_k_indices: torch.Tensor,
        row_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Consume one exact M32 four-M8 union into a fixed FP16 output."""

        if not name.endswith(".mlp.fc2.0"):
            raise RuntimeError("S8.3 sparse consumer is restricted to MLP FC2")
        if packed_weight.s8_int4_data is None:
            raise RuntimeError(
                f"S8.3 K-major INT4 weight cache is missing for {name!r}"
            )
        output_shape = (
            *activation.input_shape[:-1],
            packed_weight.out_features,
        )
        slot_key = (
            "S8.3",
            output_shape,
            activation.device.type,
            activation.device.index,
        )
        slot = self._native_s8_fc2_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_s83_fc2_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S8.3 FC2 output cache miss after warmup for {name!r}"
                )
            output = torch.empty(
                output_shape,
                dtype=torch.float16,
                device=activation.device,
            )
            slot = {"key": slot_key, "output": output}
            self._native_s8_fc2_slots[name] = slot
            self._count("native_s83_fc2_workspace_allocations", name)
            self.counters["native_s83_fc2_allocated_bytes"] = int(
                self.counters["native_s83_fc2_allocated_bytes"]
            ) + self._tensor_bytes(output)
        else:
            self._count("native_s83_fc2_cache_hits", name)

        sparse_linear = self._ensure_native_api()[
            "linear_packed_s83_rowslab_out"
        ]
        if sparse_linear is None:
            raise RuntimeError("the selected native backend lacks S8.3 FC2")
        sparse_linear(
            activation,
            packed_weight,
            weight_scale,
            row_headers,
            row_k_indices,
            row_masks,
            slot["output"],
            bias,
            validate_packed=self.validate_native_inputs,
        )
        self._count("native_s83_fc2_calls", name)
        self.counters["native_s83_fc2_dense_aw_launches_elided"] = int(
            self.counters["native_s83_fc2_dense_aw_launches_elided"]
        ) + 1
        layers = self.metadata["native_s83_fc2_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "input_shape": list(activation.input_shape),
            "output_shape": list(output_shape),
            "cta_tile": "M32xN64",
            "token_subgroups": "four_M8_masks",
            "activation_layout": "int16_K_plus_int64_four_PN_masks",
            "producer_append": "one_atomic_reservation_per_M32xK64_CTA",
            "tensor_core_tile": "mma_m16n8k64_s4_s4",
            "weight_layout": "static_K_major_W4",
            "weight_reuse": "one_N64_gather_shared_by_two_M16_warp_pairs",
            "output_dtype": "float16",
            "state_transition": "stateless_current_timestep_only",
            "temporal_merge": False,
        }
        return slot["output"]

    def _native_s81_fc2_step(
        self,
        name: str,
        activation: Any,
        packed_weight: Any,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        k64_bitmap: torch.Tensor,
        int4_fragments: torch.Tensor,
    ) -> torch.Tensor:
        """Consume fused INT4 fragments and skip all-zero M16xK64 tiles."""

        if not name.endswith(".mlp.fc2.0"):
            raise RuntimeError("S8.1 sparse consumer is restricted to MLP FC2")
        output_shape = (
            *activation.input_shape[:-1],
            packed_weight.out_features,
        )
        slot_key = (
            "S8.1",
            output_shape,
            activation.device.type,
            activation.device.index,
        )
        slot = self._native_s8_fc2_slots.get(name)
        if slot is None or slot["key"] != slot_key:
            self._count("native_s81_fc2_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    f"S8.1 FC2 output cache miss after warmup for {name!r}"
                )
            output = torch.empty(
                output_shape,
                dtype=torch.float16,
                device=activation.device,
            )
            slot = {"key": slot_key, "output": output}
            self._native_s8_fc2_slots[name] = slot
            self._count("native_s81_fc2_workspace_allocations", name)
            self.counters["native_s81_fc2_allocated_bytes"] = int(
                self.counters["native_s81_fc2_allocated_bytes"]
            ) + self._tensor_bytes(output)
        else:
            self._count("native_s81_fc2_cache_hits", name)

        api = self._ensure_native_api()
        sparse_linear = api["linear_packed_s81_out"]
        if sparse_linear is None:
            raise RuntimeError("the selected native backend lacks S8.1 FC2")
        sparse_linear(
            activation,
            packed_weight,
            weight_scale,
            k64_bitmap,
            int4_fragments,
            slot["output"],
            bias,
            validate_packed=self.validate_native_inputs,
        )
        self._count("native_s81_fc2_calls", name)
        self.counters["native_s81_fc2_dense_aw_launches_elided"] = int(
            self.counters["native_s81_fc2_dense_aw_launches_elided"]
        ) + 1
        layers = self.metadata["native_s81_fc2_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "input_shape": list(activation.input_shape),
            "output_shape": list(output_shape),
            "activity_granularity": "M16xK64",
            "skip_granularity": "M16xK64",
            "tensor_core_tile": "mma_m16n8k64_s4_s4",
            "activation_layout": "producer_fused_fragment_ready_int4",
            "weight_layout": "static_fragment_ready_int4",
            "cta_tile": "M16xN64",
            "k_stage": 256,
            "activation_shared_bytes": 2048,
            "output_dtype": "float16",
            "dynamic_weight_gather": False,
            "activation_transpose": False,
            "partial_accumulator_writeback": False,
            "zero_fragment_write_elision": True,
            "inactive_tile_work": "bitmap_read_and_uniform_branch_only",
            "state_transition": "stateless_current_timestep_only",
            "temporal_merge": False,
        }
        return slot["output"]

    def _native_fc2_exact_sparse_t4_step(
        self,
        name: str,
        linear: nn.Linear,
        activation: Any,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.native_fc2_exact_sparse_t4:
            raise RuntimeError("native exact-sparse FC2 T4 is disabled")
        qweight = linear._deploy_qweight
        output_shape = (
            *tuple(activation.input_shape[:-1]),
            int(linear.out_features),
        )
        cache_key = (
            self._native_cache_key(qweight),
            output_shape,
            activation.device.type,
            activation.device.index,
        )
        slot = self._native_fc2_exact_sparse_slots.get(name)
        if slot is None or slot["cache_key"] != cache_key:
            self._count("native_fc2_exact_sparse_t4_cache_misses", name)
            if self._native_caches_sealed:
                raise RuntimeError(
                    "native exact-sparse FC2 T4 cache miss after warmup "
                    f"for {name!r}"
                )
            weight_kn = qweight.transpose(0, 1).contiguous()
            output = torch.empty(
                output_shape,
                dtype=torch.float32,
                device=activation.device,
            )
            slot = {
                "cache_key": cache_key,
                "weight_kn": weight_kn,
                "output": output,
            }
            self._native_fc2_exact_sparse_slots[name] = slot
            self._count(
                "native_fc2_exact_sparse_t4_weight_copy_allocations", name
            )
            self._count(
                "native_fc2_exact_sparse_t4_workspace_allocations", name
            )
            allocated = (
                weight_kn.numel() * weight_kn.element_size()
                + output.numel() * output.element_size()
            )
            self.counters["native_fc2_exact_sparse_t4_allocated_bytes"] = int(
                self.counters["native_fc2_exact_sparse_t4_allocated_bytes"]
            ) + allocated
        else:
            self._count("native_fc2_exact_sparse_t4_cache_hits", name)

        api = self._ensure_native_fc2_exact_sparse_api()
        try:
            api["linear_out"](
                activation,
                slot["weight_kn"],
                weight_scale,
                slot["output"],
                bias=bias,
            )
        except Exception as error:
            raise RuntimeError(
                f"native exact-sparse FC2 T4 failed for {name!r}; "
                "no dense fallback was attempted"
            ) from error
        self._count("native_fc2_exact_sparse_t4_calls", name)
        self.counters[
            "native_fc2_exact_sparse_t4_dense_aw_launches_elided"
        ] = int(
            self.counters[
                "native_fc2_exact_sparse_t4_dense_aw_launches_elided"
            ]
        ) + 1
        layers = self.metadata["native_fc2_exact_sparse_t4_layers"]
        assert isinstance(layers, dict)
        layers[name] = {
            "block_index": self._fc2_block_index(name),
            "timestep_zero_based": 3,
            "input_shape": list(activation.input_shape),
            "output_shape": list(output_shape),
            "weight_copy_bytes": (
                slot["weight_kn"].numel()
                * slot["weight_kn"].element_size()
            ),
            "workspace_bytes": (
                slot["output"].numel() * slot["output"].element_size()
            ),
            "state_transition": "stateless_current_timestep_only",
            "temporal_merge": False,
        }
        return slot["output"]

    def _native_linear(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        timestep: Optional[int],
    ) -> torch.Tensor:
        if self._is_declared_dense_fallback(name):
            self._count("native_dense_fallback_calls", name)
            if (
                self.snn_opt_variant == "S4"
                and x_delta.dtype == torch.float16
                and linear.weight.dtype == torch.float32
            ):
                x_delta = x_delta.float()
            return F.linear(x_delta, linear.weight, bias)

        api, packed_weight, weight_scale, activation_scale = (
            self._prepare_native_linear(name, linear, x_delta, bias)
        )
        if self.snn_opt_variant in {
            "S4", "S4.3", "S5", "S6", "S7", "S7.1", "S7.2", "S7.3", "S7.4", "S7.5", "S8",
            "S8.1", "S8.3",
        }:
            weight_scale, bias = self._s4_linear_parameters(
                name, linear, weight_scale, bias
            )

        mapped_producer = (
            native_stbif_producer(name) if self.native_stbif_pack else None
        )
        if mapped_producer is not None:
            pending = self._native_stbif_pending.get(name)
            if pending is None:
                self._count("native_stbif_cache_misses", name)
                raise RuntimeError(
                    f"fused ST-BIF consumer {name!r} requires producer "
                    f"{mapped_producer!r}; dense token fallback is forbidden"
                )
            try:
                if pending["producer"] != mapped_producer:
                    raise RuntimeError(
                        f"fused ST-BIF producer mismatch for {name!r}"
                    )
                if timestep is None or int(pending["timestep"]) != timestep:
                    raise RuntimeError(
                        f"fused ST-BIF timestep mismatch for {name!r}: "
                        f"producer={pending['timestep']}, consumer={timestep}"
                    )
                activation = pending["frame"]
                if (
                    tuple(activation.input_shape) != tuple(x_delta.shape)
                    or activation.device != x_delta.device
                    or activation.in_features != linear.in_features
                    or activation.rows != x_delta.numel() // linear.in_features
                ):
                    raise RuntimeError(
                        f"fused ST-BIF packed frame shape/device mismatch for {name!r}"
                    )
                if activation.activation_scale != activation_scale:
                    raise RuntimeError(
                        f"fused ST-BIF activation scale mismatch for {name!r}"
                    )
                use_signaware = bool(pending["signaware"])
                expected_signaware = (
                    self.spec.sparsity
                    and name.endswith(".mlp.fc2.0")
                    and select_native_aw_sparse(
                        self.native_aw_sparse_policy,
                        name,
                        timestep,
                    )
                )
                if use_signaware != expected_signaware:
                    raise RuntimeError(
                        f"invalid fused ST-BIF dispatch for {name!r}"
                    )
                if self.collect_native_sparse_stats:
                    raise RuntimeError(
                        "synchronizing coarse stats are unavailable for the "
                        "one-launch fused ST-BIF path"
                    )
            except Exception:
                # A rejected frame must never remain available to a later call.
                self._native_stbif_pending.pop(name, None)
                raise
            schedule_fc2 = self._s9_fc2_is_scheduled(name, timestep)
            density_tags = None
            if schedule_fc2:
                density_tags = pending.get("s9_density_tags")
            self._native_stbif_pending.pop(name, None)
            self._count("native_aw_linear_calls", name)
            self._count("native_stbif_cache_hits", name)
            if self.snn_opt_variant == "S8" and name.endswith(
                ".mlp.fc2.0"
            ):
                segment_counts = pending.get("s8_segment_counts")
                segment_entries = pending.get("s8_segment_entries")
                csr_row_ptr = pending.get("s8_csr_row_ptr")
                csr_entries = pending.get("s8_csr_entries")
                row_headers = pending.get("s8_row_headers")
                row_entries = pending.get("s8_row_entries")
                has_csr = (
                    segment_counts is not None
                    and segment_entries is not None
                    and csr_row_ptr is not None
                    and csr_entries is not None
                )
                has_rowslab = row_headers is not None and row_entries is not None
                if has_csr == has_rowslab:
                    raise RuntimeError(
                        f"S8 activation workspace is invalid for {name!r}"
                    )
                self._count("native_sparse_aw_linear_calls", name)
                return self._native_s8_fc2_step(
                    name,
                    activation,
                    packed_weight,
                    weight_scale,
                    bias,
                    segment_counts,
                    segment_entries,
                    csr_row_ptr,
                    csr_entries,
                    row_headers,
                    row_entries,
                )
            if self.snn_opt_variant == "S8.3" and name.endswith(
                ".mlp.fc2.0"
            ):
                row_headers = pending.get("s83_row_headers")
                row_k_indices = pending.get("s83_row_k_indices")
                row_masks = pending.get("s83_row_masks")
                if (
                    row_headers is None
                    or row_k_indices is None
                    or row_masks is None
                ):
                    raise RuntimeError(
                        f"S8.3 activation workspace is invalid for {name!r}"
                    )
                self._count("native_sparse_aw_linear_calls", name)
                return self._native_s83_fc2_step(
                    name,
                    activation,
                    packed_weight,
                    weight_scale,
                    bias,
                    row_headers,
                    row_k_indices,
                    row_masks,
                )
            if self.snn_opt_variant == "S8.1" and name.endswith(
                ".mlp.fc2.0"
            ):
                k64_flags = pending.get("s81_k64_flags")
                int4_fragments = pending.get("s81_int4_fragments")
                if k64_flags is None or int4_fragments is None:
                    raise RuntimeError(
                        f"S8.1 K64 bitmap/fragments are missing for {name!r}"
                    )
                self._count("native_sparse_aw_linear_calls", name)
                return self._native_s81_fc2_step(
                    name,
                    activation,
                    packed_weight,
                    weight_scale,
                    bias,
                    k64_flags,
                    int4_fragments,
                )
            if self.native_fc2_exact_sparse_t4_should_use(name, timestep):
                self._count("native_sparse_aw_linear_calls", name)
                return self._native_fc2_exact_sparse_t4_step(
                    name,
                    linear,
                    activation,
                    weight_scale,
                    bias,
                )
            if (
                self.native_fc2_exact_sparse_t4
                and name.endswith(".mlp.fc2.0")
            ):
                self._count(
                    "native_fc2_exact_sparse_t4_policy_skips", name
                )
            if (
                self.s12_t1_w4a1
                and timestep == 0
                and name.endswith(".mlp.fc2.0")
            ):
                if (
                    activation.rows != 197
                    or activation.in_features != 3072
                    or linear.out_features != 768
                ):
                    raise RuntimeError(
                        "S12 ordinary FC2 requires the ViT-B "
                        "M197xK3072xN768 shape"
                    )
                w4a1 = api["linear_packed_a1"]
                if w4a1 is None:
                    raise RuntimeError("S12 ordinary FC2 W4A1 API is unavailable")
                self._count("native_dense_aw_linear_calls", name)
                self._count("native_stbif_dense_consumer_calls", name)
                self._count("s12_fc2_t1_w4a1_ordinary_calls", name)
                if self.s12_1_fc2_tile != "0":
                    self._count("s12_1_fc2_t1_ordinary_calls", name)
                if self.spec.sparsity:
                    self._count("native_sparse_policy_skips", name)
                return w4a1(
                    activation,
                    packed_weight,
                    weight_scale,
                    bias,
                    polarity="positive",
                    validate_packed=False,
                    validate_binary=False,
                )
            if use_signaware:
                self._count("native_sparse_aw_linear_calls", name)
                self._count("native_stbif_signaware_consumer_calls", name)
                sparsity_mode = "sign_aware"
            else:
                self._count("native_dense_aw_linear_calls", name)
                self._count("native_stbif_dense_consumer_calls", name)
                if self.spec.sparsity:
                    self._count("native_sparse_policy_skips", name)
                sparsity_mode = "dense"
            try:
                if schedule_fc2:
                    if density_tags is None and not self.s9_local_consumer:
                        raise RuntimeError("S9 scheduled activation lacks density tags")
                    adaptive = api["linear_packed_adaptive"]
                    if adaptive is None:
                        raise RuntimeError("S9 adaptive consumer is unavailable")
                    self._count("s9_dynamic_binary_fc2_calls", name)
                    rollback_voltage = pending.get("s9_rollback_voltage")
                    rollback_tracer = pending.get("s9_rollback_tracer")
                    if self.s9_defer_rollback:
                        if rollback_voltage is None or rollback_tracer is None:
                            raise RuntimeError(
                                "S9.2 retained commit requires FC1 state tensors"
                            )
                        self._s9_deferred_rollbacks.append(
                            (
                                activation,
                                density_tags,
                                rollback_voltage,
                                rollback_tracer,
                            )
                        )
                        rollback_voltage = None
                        rollback_tracer = None
                    return adaptive(
                        activation,
                        density_tags,
                        packed_weight,
                        weight_scale,
                        bias,
                        policy="aggressive",
                        local_schedule=self.s9_local_consumer,
                        partial_counts=False,
                        byte_tags=not self.s9_local_consumer,
                        rollback_voltage=rollback_voltage,
                        rollback_tracer=rollback_tracer,
                        validate_packed=False,
                        validate_tags=False,
                    )
                return api["linear_packed"](
                    activation,
                    packed_weight,
                    weight_scale,
                    bias,
                    sparsity=sparsity_mode,
                    validate_packed=self.validate_native_inputs,
                )
            except Exception as error:
                raise RuntimeError(
                    f"fused ST-BIF packed execution failed for {name!r}; "
                    "no dense-token fallback was attempted"
                ) from error

        use_sparse = self.spec.sparsity and select_native_aw_sparse(
            self.native_aw_sparse_policy, name, timestep
        )
        self._count("native_aw_linear_calls", name)
        self._count("native_activation_pack_calls", name)
        if use_sparse:
            self._count("native_sparse_aw_linear_calls", name)
        else:
            self._count("native_dense_aw_linear_calls", name)
            if self.spec.sparsity:
                self._count("native_sparse_policy_skips", name)
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + x_delta.numel()
        rows = x_delta.numel() // x_delta.shape[-1]
        padded_rows = ((rows + 127) // 128) * 128
        padded_features = ((linear.in_features + 511) // 512) * 512
        activation_packed_bytes = 2 * padded_rows * padded_features // 8
        self.counters["native_activation_packed_bytes"] = int(
            self.counters["native_activation_packed_bytes"]
        ) + activation_packed_bytes
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + activation_packed_bytes
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + activation_packed_bytes // 4
        linear_kwargs = {
            "bias": bias,
            "activation_scale": activation_scale,
            "sparse": use_sparse,
            "validate_input": self.validate_native_inputs,
        }
        try:
            if use_sparse and self.collect_native_sparse_stats:
                output, stats = api["linear_with_stats"](
                    x_delta,
                    packed_weight,
                    weight_scale,
                    **linear_kwargs,
                )
                self._count("native_sparse_stats_calls", name)
                self.counters["native_sparse_active_tiles"] = int(
                    self.counters["native_sparse_active_tiles"]
                ) + int(stats.active_tiles)
                self.counters["native_sparse_total_tiles"] = int(
                    self.counters["native_sparse_total_tiles"]
                ) + int(stats.total_tiles)
                return output
            return api["linear"](
                x_delta,
                packed_weight,
                weight_scale,
                **linear_kwargs,
            )
        except Exception as error:
            raise RuntimeError(
                f"{self.bitpack_backend} execution failed for {name!r}; no dense fallback "
                "was attempted"
            ) from error

    def _count(self, key: str, name: str) -> None:
        self.counters[key] = int(self.counters[key]) + 1
        operators = self.counters["operators"]
        assert isinstance(operators, dict)
        operator = operators.setdefault(name, {})
        operator[key] = int(operator.get(key, 0)) + 1

    def _record_sparse_activity(self, dense_elements: int, nnz: int) -> None:
        self.counters["sparse_dense_elements"] = int(
            self.counters["sparse_dense_elements"]
        ) + dense_elements
        self.counters["sparse_nnz"] = int(self.counters["sparse_nnz"]) + nnz

    def linear(
        self,
        name: str,
        linear: nn.Linear,
        x_delta: torch.Tensor,
        bias: Optional[torch.Tensor],
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        """Apply a delta linear layer, optionally using sparse input compute."""

        self._count("linear_calls", name)
        if self.spec.bitpack and self.bitpack_backend in self.NATIVE_BITPACK_BACKENDS:
            return self._native_linear(name, linear, x_delta, bias, timestep)
        if not self.spec.sparsity:
            return F.linear(x_delta, linear.weight, bias)

        self._count("sparse_linear_calls", name)
        self.counters["sparse_conversions"] = int(
            self.counters["sparse_conversions"]
        ) + 1
        flat_input = x_delta.reshape(-1, x_delta.shape[-1])
        sparse_input = flat_input.to_sparse_csr()
        self._record_sparse_activity(
            flat_input.numel(), sparse_input.values().numel()
        )
        output = torch.sparse.mm(sparse_input, linear.weight.transpose(0, 1))
        if bias is not None:
            output = output + bias
        return output.reshape(*x_delta.shape[:-1], linear.out_features)

    def spike(
        self,
        name: str,
        output_delta: torch.Tensor,
        threshold: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """Apply the selected spike representation transport."""

        self._count("spike_calls", name)
        if not self.spec.bitpack:
            return output_delta
        if self.bitpack_backend in self.NATIVE_BITPACK_BACKENDS:
            self._count("native_bitpack_boundary_calls", name)
            return output_delta
        packed = pack_ternary(output_delta, threshold)
        self.counters["bitpack_roundtrips"] = int(
            self.counters["bitpack_roundtrips"]
        ) + 1
        # Count both P and N plane words without reading device data.
        self.counters["bitpack_plane_words"] = int(
            self.counters["bitpack_plane_words"]
        ) + 2 * packed.positive.numel()
        self.counters["bitpack_input_elements"] = int(
            self.counters["bitpack_input_elements"]
        ) + output_delta.numel()
        self.counters["bitpack_bytes"] = int(
            self.counters["bitpack_bytes"]
        ) + 2 * packed.positive.numel() * packed.positive.element_size()
        return unpack_ternary(packed)

    def qk(
        self,
        name: str,
        q_delta: torch.Tensor,
        k_delta: torch.Tensor,
        q_previous: torch.Tensor,
        k_previous: torch.Tensor,
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        """Exact delta of Q @ K.T, exploiting only delta zeros when sparse."""

        self._count("qk_calls", name)
        if timestep == 0:
            self.counters["qk_logical_products"] = int(
                self.counters["qk_logical_products"]
            ) + 1
            self.counters["t1_zero_terms_skipped"] = int(
                self.counters["t1_zero_terms_skipped"]
            ) + 1
            if not self.spec.sparsity:
                return q_delta @ k_delta.transpose(-2, -1)
            self.counters["sparse_bmm_calls"] = int(
                self.counters["sparse_bmm_calls"]
            ) + 1
            self.counters["sparse_conversions"] = int(
                self.counters["sparse_conversions"]
            ) + 1
            return _sparse_left_bmm(
                q_delta,
                k_delta.transpose(-2, -1),
                record_activity=self._record_sparse_activity,
            )
        self.counters["qk_logical_products"] = int(
            self.counters["qk_logical_products"]
        ) + 2
        if not self.spec.sparsity:
            return (q_delta + q_previous) @ k_delta.transpose(-2, -1) + (
                q_delta @ k_previous.transpose(-2, -1)
            )

        # K_delta is sparse in the first product; Q_delta is sparse in the
        # second.  Previous cumulative state remains dense and is never masked.
        self.counters["sparse_bmm_calls"] = int(
            self.counters["sparse_bmm_calls"]
        ) + 2
        self.counters["sparse_conversions"] = int(
            self.counters["sparse_conversions"]
        ) + 2
        return _sparse_right_bmm(
            q_delta + q_previous,
            k_delta.transpose(-2, -1),
            record_activity=self._record_sparse_activity,
        ) + _sparse_left_bmm(
            q_delta,
            k_previous.transpose(-2, -1),
            record_activity=self._record_sparse_activity,
        )

    def av(
        self,
        name: str,
        attention_delta: torch.Tensor,
        value_delta: torch.Tensor,
        attention_previous: torch.Tensor,
        value_previous: torch.Tensor,
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        """Exact delta of attention @ value with sparse delta operands."""

        self._count("av_calls", name)
        if timestep == 0:
            self.counters["av_logical_products"] = int(
                self.counters["av_logical_products"]
            ) + 1
            self.counters["t1_zero_terms_skipped"] = int(
                self.counters["t1_zero_terms_skipped"]
            ) + 1
            if not self.spec.sparsity:
                return attention_delta @ value_delta
            self.counters["sparse_bmm_calls"] = int(
                self.counters["sparse_bmm_calls"]
            ) + 1
            self.counters["sparse_conversions"] = int(
                self.counters["sparse_conversions"]
            ) + 1
            return _sparse_left_bmm(
                attention_delta,
                value_delta,
                record_activity=self._record_sparse_activity,
            )
        self.counters["av_logical_products"] = int(
            self.counters["av_logical_products"]
        ) + 2
        if not self.spec.sparsity:
            return (attention_delta + attention_previous) @ value_delta + (
                attention_delta @ value_previous
            )

        self.counters["sparse_bmm_calls"] = int(
            self.counters["sparse_bmm_calls"]
        ) + 2
        self.counters["sparse_conversions"] = int(
            self.counters["sparse_conversions"]
        ) + 2
        return _sparse_right_bmm(
            attention_delta + attention_previous,
            value_delta,
            record_activity=self._record_sparse_activity,
        ) + _sparse_left_bmm(
            attention_delta,
            value_previous,
            record_activity=self._record_sparse_activity,
        )


__all__ = [
    "BITPACK_WORD_BITS",
    "DEPLOY_VARIANTS",
    "NATIVE_AA_MODES",
    "NATIVE_AW_SPARSE_POLICIES",
    "QANN_VARIANT_NAME",
    "SNN_VARIANT_NAMES",
    "VARIANT_SPECS",
    "DeployRuntime",
    "DeployVariantSpec",
    "PackedTernary",
    "get_variant_spec",
    "pack_ternary",
    "select_native_aw_sparse",
    "ternary_roundtrip",
    "unpack_ternary",
]
