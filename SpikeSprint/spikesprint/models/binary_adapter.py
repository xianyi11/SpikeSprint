from __future__ import annotations

import copy
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spikesprint.resolution import image_size_from_config, token_geometry


SPIKESPRINT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = SPIKESPRINT_ROOT.parent
BGEMM_ROOT = Path(
    os.environ.get("SPIKESPRINT_BGEMM_ROOT", WORKSPACE_ROOT / "bgemm_bench")
).expanduser().resolve()
BGEMM_SCRIPTS = BGEMM_ROOT / "scripts"


def _imports():
    for path in (BGEMM_ROOT.parent, BGEMM_ROOT, BGEMM_SCRIPTS):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import eval_snn_timesteps as evaluation
    from cuda_graph_inference import QANNCUDAGraph, StepwiseEarlyExitCUDAGraph
    from deploy_runtime import DeployRuntime
    return evaluation, QANNCUDAGraph, StepwiseEarlyExitCUDAGraph, DeployRuntime


S111_ENVIRONMENT = {
    # S11.1 is a logical variant built on the S7.5 runtime family.  S10.3 is
    # only a benchmark-harness label and is not accepted by DeployRuntime.
    "BGEMM_SNN_STATE_VARIANT": "S1",
    "BGEMM_SNN_OPT_VARIANT": "S7.5",
    "BGEMM_SNN_FUSED_W4_QKV_STBIF": "0",
    "BGEMM_S73_HEAD_ACCUMULATION": "decision",
    "BGEMM_S7_4_TRANSPOSE_ALIAS": "1",
    "BGEMM_S7_4_QKV_TRANSPOSE_MODE": "2cta",
    "BGEMM_S7_4_FC2_WEIGHT_3_STAGE": "0",
    "BGEMM_S7_5_FOUR_PLANE_A_REUSE": "1",
    "BGEMM_S7_5_ORDINARY_A_REUSE": "1",
    "BGEMM_S7_5_FC2_A_REUSE": "1",
    "BGEMM_S7_5_FC1_A_REUSE": "1",
    "BGEMM_S7_5_FC1_STEADY_A_REUSE": "1",
    "BGEMM_S7_5_1_UNFUSED_FC1": "0",
    "BGEMM_S7_5_2_FUSED_QKV_STBIF": "1",
    "BGEMM_S7_5_3_FUSED_ENDPOINTS": "1",
    "BGEMM_S7_5_3_FUSE_PROJECTION": "1",
    "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1": "1",
    "BGEMM_S6_FC1_STATE_PREFETCH": "1",
    "BGEMM_S10_QKV_TAIL": "1",
    "BGEMM_S10_FUSED_STBIF_VEC4": "1",
    "BGEMM_S10_FC1_VEC4": "0",
    "BGEMM_S10_ENDPOINT_VEC4": "0",
    "BGEMM_S10_3_AA_INT4": "1",
    "BGEMM_S10_4_AA_COMPACT": "1",
    "BGEMM_S10_6_ENDPOINT_PARAM_HOIST": "1",
    "BGEMM_S10_6_ENDPOINT_DIRECT_PACK": "1",
    "BGEMM_S10_6_TRACE_STORE_SKIP": "1",
    "BGEMM_S10_6_FC1_PREFETCH": "CHUNKED",
    "BGEMM_S10_6_FC1_PAIR_BARRIER": "0",
    "BGEMM_S10_6_QKV_V_DIRECT_PACK": "0",
    "BGEMM_S10_6_FC1_INIT_STATE_ELIDE": "0",
    "BGEMM_S10_7_FIXED_SHAPE_BASES": "1",
    "BGEMM_S10_7_ENDPOINT_HALF4_IO": "0",
    "BGEMM_S10_7_ENDPOINT_STATE_PREFETCH": "0",
    "BGEMM_S10_7_REGISTER_OWNER": "1",
    "BGEMM_S10_7_FC1_REGISTER_OWNER": "1",
    "BGEMM_S11_CUSTOM_OWNER": "1",
    "BGEMM_S11_FC1_INIT_OWNER": "0",
    "BGEMM_S11_PROJECTION_OWNER": "1",
    "BGEMM_S11_QKV_OWNER": "0",
    "BGEMM_S11_1_FC2_PLANE_SEED": "1",
    "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "1",
    "BGEMM_S11_1_FC1_LATE_VOLTAGE": "1",
    "BGEMM_S11_1_QKV_WORD_SCRATCH": "0",
    "BGEMM_S11_1_ENDPOINT_HALF2": "0",
    "BGEMM_S11_1_ADDRESS32": "0",
    "BGEMM_S11_1_DYNAMIC_M_PADDING": "0",
    "BGEMM_S9_ENABLE": "0",
    "BGEMM_S9_LOCAL_CONSUMER": "0",
    "BGEMM_S9_DEFER_STATE_COMMIT": "0",
    "BGEMM_S9_LAZY_RETAINED_COMMIT": "0",
    "BGEMM_S9_BATCHED_RETAINED_COMMIT": "0",
    "BGEMM_S9_FC1_GATED_COMMIT": "0",
}


S111_HIGH_RESOLUTION_OVERRIDES = {
    # M1601/M3061 use separate compile-time AA geometries. Q/K/V are emitted
    # directly in signed-INT4 consumer layout, while recurrent attention state
    # remains 2-bit and never materializes an O(M^2) INT32 score tensor.
    "BGEMM_S10_3_AA_INT4": "1",
    "BGEMM_S10_4_AA_COMPACT": "1",
    "BGEMM_S5_AA_ELIDE_AUX": "1",
    # The S11 register-owner endpoint originally zeroed the fixed M197 tail
    # rows 224..255.  Large-M graphs need a separately compiled dynamic-tail
    # template or those stores race with valid producer CTAs.
    "BGEMM_S11_1_DYNAMIC_M_PADDING": "1",
}


S111_GENERIC_HIGH_RESOLUTION_OVERRIDES = {
    **S111_HIGH_RESOLUTION_OVERRIDES,
    "BGEMM_S10_3_AA_INT4": "0",
    "BGEMM_S10_4_AA_COMPACT": "0",
    "BGEMM_S5_AA_ELIDE_AUX": "0",
    "BGEMM_S7_5_2_FUSED_QKV_STBIF": "0",
    "BGEMM_S7_5_3_FUSED_ENDPOINTS": "0",
    "BGEMM_S7_5_3_FUSE_PROJECTION": "0",
    "BGEMM_S7_5_3_FUSE_FC2_NEXT_NORM1": "0",
    "BGEMM_S10_FUSED_STBIF_VEC4": "0",
    "BGEMM_S10_QKV_TAIL": "0",
    "BGEMM_S10_7_FIXED_SHAPE_BASES": "0",
}


S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES = {
    **S111_HIGH_RESOLUTION_OVERRIDES,
    "BGEMM_S10_3_AA_INT4": "0",
    "BGEMM_S10_4_AA_COMPACT": "0",
    "BGEMM_S5_AA_ELIDE_AUX": "0",
}


S111_SPECIALIZED_TOKEN_COUNTS = frozenset({197, 1601, 3061})

S111_ACCEPTED_FEATURE_FLAGS = {
    "BGEMM_S11_1_FC2_PLANE_SEED": "fc2_plane0_accumulator_seed",
    "BGEMM_S11_1_FC1_INIT_VECTOR_STORE": "fc1_init_packed_a2_uint64_store",
    "BGEMM_S11_1_FC1_LATE_VOLTAGE": "fc1_steady_voltage_late_prefetch",
}

S111_ACCEPTED_FEATURE_PROFILES = {
    "accepted": frozenset(S111_ACCEPTED_FEATURE_FLAGS),
    "control": frozenset(),
    "p0": frozenset({"BGEMM_S11_1_FC2_PLANE_SEED"}),
    "p1": frozenset({"BGEMM_S11_1_FC1_INIT_VECTOR_STORE"}),
    "p2": frozenset({"BGEMM_S11_1_FC1_LATE_VOLTAGE"}),
}


P3_QANN_ENVIRONMENT = {
    "BGEMM_QANN_W4A4_FUSE_OUTER": "1",
    "BGEMM_QANN_W4A4_PIPELINE_PACK": "1",
    "BGEMM_QANN_W4A4_NATIVE_INT4_ATTN": "1",
    "BGEMM_QANN_W4A4_ATTN_OUTPUT_PACK": "1",
    "BGEMM_QANN_W4A4_SINGLE_KERNEL": "0",
    "BGEMM_QANN_W4A4_P2_M32N64": "1",
    "BGEMM_QANN_W4A4_P3_MODE": "5",
    "BGEMM_QANN_P4_P3_ALIGNED": "0",
}


DEFAULT_W4_CACHE = (
    SPIKESPRINT_ROOT / "results" / "cache" / "qvit_w4_per_channel_mse_v1.pt"
)


def _weight_signature(evaluation, qann: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, module in evaluation.selected_weight_modules(qann, "all"):
        tensor = module.weight.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _quantize_or_load_w4_cache(evaluation, qann: nn.Module) -> dict[str, Any]:
    cache_path = Path(os.environ.get("SPIKESPRINT_W4_CACHE", DEFAULT_W4_CACHE))
    signature = _weight_signature(evaluation, qann)
    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("format") != "spikesprint_w4_cache_v1":
            raise ValueError(f"unsupported W4 cache format in {cache_path}")
        if cached.get("weight_signature") != signature:
            raise ValueError(f"W4 cache source signature mismatch in {cache_path}")
        modules = dict(qann.named_modules())
        expected = {name for name, _ in evaluation.selected_weight_modules(qann, "all")}
        if set(cached["weights"]) != expected:
            raise ValueError("W4 cache module set does not match QViT")
        with torch.no_grad():
            for name, values in cached["weights"].items():
                module = modules[name]
                qweight = values["qweight"]
                scale = values["scale"]
                if qweight.shape != module.weight.shape or qweight.dtype != torch.int8:
                    raise ValueError(f"invalid cached W4 tensor for {name}")
                scale_shape = [qweight.shape[0]] + [1] * (qweight.ndim - 1)
                module.weight.copy_(
                    qweight.to(module.weight.dtype) * scale.reshape(scale_shape)
                )
                evaluation.attach_deploy_weight_metadata_(
                    module, qweight, scale, 4
                )
        report = dict(cached["report"])
        report["cache"] = {"hit": True, "path": str(cache_path.resolve())}
        return report

    report, bundle = evaluation.quantize_weights_(
        qann,
        bits=4,
        granularity="per_channel_mse",
        scope="all",
        keep_bundle=True,
    )
    assert bundle is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + f".{os.getpid()}.tmp")
    torch.save(
        {
            "format": "spikesprint_w4_cache_v1",
            "weight_signature": signature,
            "weights": bundle["weights"],
            "report": report,
        },
        temporary,
    )
    os.replace(temporary, cache_path)
    report = dict(report)
    report["cache"] = {"hit": False, "path": str(cache_path.resolve())}
    return report


def deployment_bias_allocator_keys(block_count: int = 12) -> set[str]:
    """Bias allocators represented by the fused binary_neuron S11.1 graph."""

    keys: set[str] = {"fc_norm.0.biasAllocator", "fc_norm.1.biasAllocator", "head.biasAllocator"}
    suffixes = (
        "norm1.0.biasAllocator",
        "norm1.1.biasAllocator",
        "norm2.0.biasAllocator",
        "norm2.1.biasAllocator",
        "attn.q_IF.biasAllocator",
        "attn.k_IF.biasAllocator",
        "attn.v_IF.biasAllocator",
        "attn.qkv.biasAllocator",
        "attn.proj.biasAllocator",
        "attn.attn_IF.biasAllocator",
        "attn.after_attn_IF.biasAllocator",
        "attn.feature_IF.biasAllocator",
        "mlp.act.1.biasAllocator",
        "mlp.fc1.biasAllocator",
        "mlp.fc2.0.biasAllocator",
    )
    for index in range(block_count):
        keys.update(f"blocks.{index}.{suffix}" for suffix in suffixes)
    return keys


def _integer_preparation_only_allocator(key: str) -> bool:
    if key in {
        "patch_embed_quan.biasAllocator",
        "token_pos_add_quan.biasAllocator",
        "global_pool_quan.biasAllocator",
    }:
        return True
    return key.endswith(
        (
            ".addition1_quan.biasAllocator",
            ".addition2_quan.biasAllocator",
            ".mlp.fc2.1.biasAllocator",
        )
    )


def configure_s11_1_environment() -> None:
    os.environ.update(S111_ENVIRONMENT)


def configure_p3_qann_environment() -> None:
    os.environ.update(P3_QANN_ENVIRONMENT)
    os.environ.pop("BGEMM_QANN_P4_BACKEND", None)


def convert_qann_to_p3_(qann: nn.Module) -> dict[str, Any]:
    """Apply the validated P3 W4A4 graph while retaining the task feature head."""

    configure_p3_qann_environment()
    for path in (BGEMM_ROOT.parent, BGEMM_ROOT, BGEMM_SCRIPTS):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from bgemm_bench.torch_extension.qann_w4a4 import (
        W4A4Attention,
        W4A4Linear,
        convert_qann_to_w4a4_,
        load_qann_w4a4_extension,
    )

    load_qann_w4a4_extension()
    qann.half().eval()
    convert_qann_to_w4a4_(qann)
    linears = [module for module in qann.modules() if isinstance(module, W4A4Linear)]
    attentions = [
        module for module in qann.modules() if isinstance(module, W4A4Attention)
    ]
    tokens = int(qann.pos_embed.shape[1])
    return {
        "name": "P3",
        "arithmetic": "W4A4 signed INT4 Tensor Core",
        "fixed_shape": f"ViT-B/16 batch=1, tokens={tokens}, hidden=768",
        "p3_mode": 5,
        "w4a4_linears": len(linears),
        "pipeline_producers": sum(module._next_linear is not None for module in linears),
        "prepacked_consumers": sum(bool(module._consume_prepacked) for module in linears),
        "native_int4_attention_layers": sum(
            bool(module.native_int4) for module in attentions
        ),
        "attention_output_pack_layers": sum(
            bool(module.attention_output_pack) for module in attentions
        ),
        "environment": dict(P3_QANN_ENVIRONMENT),
    }


def load_binary_qann_from_application(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cuda:0",
) -> tuple[nn.Module, nn.Module, dict]:
    """Map the trained AsyncT application backbone into binary_neuron QViT."""

    evaluation, _, _, _ = _imports()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("stage") != "application_fake_qann_qat":
        raise ValueError("deployment requires the stage-1 application QANN checkpoint")
    source = payload["model"]
    config = payload.get("metadata", {}).get("config", {})
    image_size = image_size_from_config(config)
    prefix = "backbone.backbone."
    qann = evaluation.QViT(image_size=image_size)
    qann.head = nn.Linear(768, 768, bias=True)
    target = qann.state_dict()
    mapped = {
        key[len(prefix):]: value
        for key, value in source.items()
        if key.startswith(prefix)
        and key[len(prefix):] in target
        and target[key[len(prefix):]].shape == value.shape
    }
    missing = sorted(set(target) - set(mapped))
    if missing:
        raise ValueError(f"application checkpoint misses deploy QViT tensors: {missing[:12]}")
    result = qann.load_state_dict(mapped, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("strict deploy QViT load failed")
    evaluation.enforce_qann_inference_contract(qann)
    weight_report = _quantize_or_load_w4_cache(evaluation, qann)
    qann.to(device).eval()
    qann._spikesprint_geometry = token_geometry(image_size)

    task_prefix = "head."
    task_state = {
        key[len(task_prefix):]: value
        for key, value in source.items()
        if key.startswith(task_prefix)
    }
    return qann, task_state, weight_report


def _attach_application_bias_allocation(snn, checkpoint_path: Path) -> dict[str, Any]:
    evaluation, _, _, _ = _imports()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("stage") != "application_snn_bias_allocation":
        raise ValueError("expected application_snn_bias_allocation checkpoint")
    state = payload["model"]
    all_keys = {key for key in state if key.endswith(".biasAllocator")}
    keys = deployment_bias_allocator_keys(len(snn.blocks))
    missing = sorted(keys - all_keys)
    if missing:
        raise ValueError(f"missing deployable application allocators: {missing[:8]}")
    preparation_only = sorted(all_keys - keys)
    unknown = [key for key in preparation_only if not _integer_preparation_only_allocator(key)]
    if unknown:
        raise ValueError(f"unknown application bias allocators: {unknown[:8]}")
    nonzero = [
        key
        for key in preparation_only
        if bool(torch.count_nonzero(state[key]).item())
    ]
    if nonzero:
        raise ValueError(
            "integer-preparation-only allocators must remain zero for S11.1; "
            f"found trained values in {nonzero[:8]}"
        )
    consumed: set[str] = set()
    ignored_m197_attention_allocators: list[str] = []

    def allocator(key: str, total: float) -> torch.Tensor:
        if key not in state:
            raise KeyError(f"missing application allocator {key}")
        consumed.add(key)
        return evaluation._active_bias_schedule(
            state[key].detach(), total=total, timesteps=snn.timesteps
        )

    def linear_schedule(module, key: str) -> torch.Tensor:
        coefficients = allocator(key, 1.0)
        if module.linear.bias is None:
            if bool(torch.count_nonzero(coefficients - coefficients[:1]).item()):
                raise ValueError(f"nontrivial allocator for bias-free {module.name}")
            return torch.zeros(
                snn.timesteps, module.linear.out_features, dtype=coefficients.dtype
            )
        if coefficients.shape[1] != module.linear.out_features:
            raise ValueError(f"allocator channel mismatch for {module.name}")
        return coefficients * module.linear.bias.detach().cpu()

    for index, block in enumerate(snn.blocks):
        prefix = f"blocks.{index}"
        for name, norm in (("norm1", block.norm1), ("norm2", block.norm2)):
            norm.set_allocated_current_schedule(
                allocator(f"{prefix}.{name}.0.biasAllocator", 1.0),
                allocator(f"{prefix}.{name}.1.biasAllocator", 0.0),
            )
        qkv = linear_schedule(block.attention.qkv, f"{prefix}.attn.qkv.biasAllocator")
        qkv += torch.cat(
            [
                allocator(f"{prefix}.attn.{name}_IF.biasAllocator", 0.0)
                for name in ("q", "k", "v")
            ],
            dim=1,
        )
        block.attention.qkv.set_bias_schedule(qkv)
        block.attention.proj.set_bias_schedule(
            linear_schedule(block.attention.proj, f"{prefix}.attn.proj.biasAllocator")
        )
        attention_allocator_key = f"{prefix}.attn.attn_IF.biasAllocator"
        attention_schedule = allocator(attention_allocator_key, 0.0)
        target_tokens = int(snn.pos_embed.shape[1])
        if attention_schedule.shape[1] != target_tokens:
            if (
                attention_schedule.shape[1] == 197
                and target_tokens in S111_SPECIALIZED_TOKEN_COUNTS
            ):
                # The previous high-resolution IMMA path had no fused AA
                # output-pack and therefore did not consume this M197-only
                # positional current. Preserve that deployed contract with an
                # explicit zero schedule instead of silently broadcasting or
                # interpolating checkpoint state across a different grid.
                attention_schedule = torch.zeros(
                    snn.timesteps,
                    target_tokens,
                    dtype=attention_schedule.dtype,
                )
                ignored_m197_attention_allocators.append(
                    attention_allocator_key
                )
            else:
                raise ValueError(
                    f"attention allocator {attention_allocator_key} has "
                    f"{attention_schedule.shape[1]} tokens, expected "
                    f"{target_tokens}; no audited positional remapping exists"
                )
        block.attention.attn_quant.set_current_schedule(attention_schedule)
        block.attention.output_quant.set_current_schedule(
            allocator(f"{prefix}.attn.after_attn_IF.biasAllocator", 0.0)
        )
        block.mlp.fc1.set_bias_schedule(
            linear_schedule(block.mlp.fc1, f"{prefix}.mlp.fc1.biasAllocator")
            + allocator(f"{prefix}.mlp.act.1.biasAllocator", 0.0)
        )
        block.mlp.fc2.set_bias_schedule(
            linear_schedule(block.mlp.fc2, f"{prefix}.mlp.fc2.0.biasAllocator")
        )
        unused = allocator(f"{prefix}.attn.feature_IF.biasAllocator", 0.0)
        if bool(torch.count_nonzero(unused).item()):
            raise ValueError("feature_IF allocator is nonzero but has no deploy consumer")

    snn.fc_norm.set_allocated_current_schedule(
        allocator("fc_norm.0.biasAllocator", 1.0),
        allocator("fc_norm.1.biasAllocator", 0.0),
    )
    snn.head.set_bias_schedule(linear_schedule(snn.head, "head.biasAllocator"))
    remaining = sorted(keys - consumed)
    if remaining:
        raise ValueError(f"unmapped application bias allocators: {remaining[:8]}")
    snn.encoding = "rate"
    return {
        "allocator_count": len(consumed),
        "ignored_zero_integer_preparation_allocators": len(preparation_only),
        "ignored_incompatible_m197_attention_allocators": (
            ignored_m197_attention_allocators
        ),
        "source": str(checkpoint_path.resolve()),
    }


def build_s11_1_runners(
    qann: nn.Module,
    example_images: torch.Tensor,
    *,
    timesteps: int = 4,
    bias_checkpoint: str | Path | None = None,
):
    if bias_checkpoint is None:
        raise ValueError(
            "S11.1 deployment requires an application bias-allocation checkpoint; "
            "the compact INT4 attention path needs explicit attention and "
            "after-attention schedules"
        )
    evaluation, QANNCUDAGraph, StepwiseEarlyExitCUDAGraph, DeployRuntime = _imports()
    configure_s11_1_environment()
    tokens = int(qann.pos_embed.shape[1])
    high_resolution = tokens != 197
    if tokens not in S111_SPECIALIZED_TOKEN_COUNTS:
        raise ValueError(
            "S11.1 deployment supports the audited token counts 197 "
            "(224x224), 1601 (640x640), and 3061 (720x1080 padded to "
            f"720x1088); got {tokens}"
        )
    resolution_profile = os.environ.get(
        "BGEMM_S111_RESOLUTION_PROFILE", "specialized"
    ).lower()
    if resolution_profile not in {"specialized", "aa_control", "generic"}:
        raise ValueError(
            "BGEMM_S111_RESOLUTION_PROFILE must be specialized, "
            "aa_control, or generic"
        )
    generic_high_resolution = high_resolution and resolution_profile == "generic"
    aa_control_high_resolution = (
        high_resolution and resolution_profile == "aa_control"
    )
    if generic_high_resolution:
        os.environ.update(S111_GENERIC_HIGH_RESOLUTION_OVERRIDES)
    elif aa_control_high_resolution:
        os.environ.update(S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES)
    elif high_resolution:
        os.environ.update(S111_HIGH_RESOLUTION_OVERRIDES)
    accepted_feature_profile = os.environ.get(
        "BGEMM_S111_ACCEPTED_FEATURE_PROFILE", "accepted"
    ).lower()
    if accepted_feature_profile not in S111_ACCEPTED_FEATURE_PROFILES:
        raise ValueError(
            "BGEMM_S111_ACCEPTED_FEATURE_PROFILE must be one of "
            + ", ".join(sorted(S111_ACCEPTED_FEATURE_PROFILES))
        )
    enabled_accepted_features = S111_ACCEPTED_FEATURE_PROFILES[
        accepted_feature_profile
    ]
    os.environ.update(
        {
            name: "1" if name in enabled_accepted_features else "0"
            for name in S111_ACCEPTED_FEATURE_FLAGS
        }
    )
    runtime = DeployRuntime(
        "snn_bitpack",
        bitpack_backend="native_w4a2",
        validate_native_inputs=False,
        collect_native_sparse_stats=False,
        native_aa_mode="imma",
        native_stbif_pack=True,
        native_dyht_stbif=True,
        native_aa_output_pack=not (
            generic_high_resolution or aa_control_high_resolution
        ),
        native_w4_fc1_stbif=not generic_high_resolution,
        native_w4_proj_residual_dyht_stbif=not generic_high_resolution,
        native_qkv_stbif=not generic_high_resolution,
    )
    runtime.metadata["logical_snn_variant"] = "S11.1"
    runtime.metadata["runtime_snn_variant_family"] = "S7.5"
    runtime.metadata["s11_1_features"] = {
        key: os.environ[key]
        for key in S111_ENVIRONMENT
        if key.startswith("BGEMM_S11")
    }
    runtime.metadata["resolution_specialization"] = {
        "tokens": tokens,
        "specialization": (
            "generic_high_resolution_control"
            if generic_high_resolution
            else "linear_fusions_with_generic_aa_control"
            if aa_control_high_resolution
            else {
                197: "m197_exact_s11_1",
                1601: "m1601_compact_int4_aa_specialization",
                3061: "m3061_compact_int4_aa_specialization",
            }[tokens]
        ),
        "profile": resolution_profile,
        "portable_high_resolution_path": generic_high_resolution,
        "disabled_compact_aa_features": (
            sorted(
                name
                for name, value in (
                    S111_GENERIC_HIGH_RESOLUTION_OVERRIDES
                    if generic_high_resolution
                    else S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES
                    if aa_control_high_resolution
                    else S111_HIGH_RESOLUTION_OVERRIDES
                ).items()
                if value == "0"
            )
            if high_resolution
            else []
        ),
        "enabled_high_resolution_safety_features": (
            sorted(
                name
                for name, value in (
                    S111_GENERIC_HIGH_RESOLUTION_OVERRIDES
                    if generic_high_resolution
                    else S111_AA_CONTROL_HIGH_RESOLUTION_OVERRIDES
                    if aa_control_high_resolution
                    else S111_HIGH_RESOLUTION_OVERRIDES
                ).items()
                if value == "1"
            )
            if high_resolution
            else []
        ),
        "enabled_resolution_independent_fusions": (
            []
            if generic_high_resolution
            else [
                "qkv_linear_stbif",
                "fc1_linear_stbif_pack",
                "projection_residual_norm2_stbif_pack",
                "fc2_next_block_norm1_stbif_pack",
            ]
        ),
        "accepted_s11_1_feature_profile": accepted_feature_profile,
        "accepted_s11_1_features": (
            []
            if generic_high_resolution
            else [
                label
                for flag, label in S111_ACCEPTED_FEATURE_FLAGS.items()
                if flag in enabled_accepted_features
            ]
        ),
        "no_float_attention_fallback": True,
    }
    snn = evaluation.SNNQViT(
        copy.deepcopy(qann),
        timesteps=timesteps,
        realization_steps=2,
        encoding="rate",
        runtime=runtime,
        # Keep the canonical layer names used by the fixed-shape runtime and
        # by the AsyncT bias-allocation checkpoint mapping.
        name="",
    ).to(example_images.device).eval()
    bias_report = _attach_application_bias_allocation(snn, Path(bias_checkpoint))
    p3_report = convert_qann_to_p3_(qann)
    runtime.metadata["qann_baseline"] = p3_report
    qann_runner = QANNCUDAGraph.capture(
        qann,
        example_images.to(dtype=torch.float16),
        warmup_requests=20,
    )
    snn_runner = StepwiseEarlyExitCUDAGraph.capture(
        snn, example_images.to(dtype=torch.float16), timesteps, warmup_requests=3
    )
    return qann_runner, snn_runner, runtime, bias_report
