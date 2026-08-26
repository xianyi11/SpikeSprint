"""CUTLASS and Atom-derived signed-W4A4 kernels used by the P4 study."""

from __future__ import annotations

import ctypes
import functools
import os
import re
import sys
from pathlib import Path
from typing import Optional

import torch


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_CUTLASS_INCLUDE = _ROOT / "third_party" / "p4" / "cutlass" / "include"
_BACKENDS = {"cutlass": 0, "atom": 1}


def _prepare_bitblas_import() -> None:
    bitblas_root = _ROOT / "third_party" / "p4" / "BitBLAS"
    tvm_python = bitblas_root / "3rdparty" / "tvm" / "python"
    tilelang_root = bitblas_root / "3rdparty" / "tilelang"
    tvm_library = bitblas_root / "3rdparty" / "tvm" / "build" / "libtvm.so"
    tilelang_library = (
        bitblas_root / "3rdparty" / "tilelang" / "build" / "libtilelang.so"
    )
    required = (tvm_python, tilelang_root, tvm_library, tilelang_library)
    if not all(path.exists() for path in required):
        raise RuntimeError(
            "P4-BitBLAS runtime is not built; run "
            "scripts/install_p4_bitblas.sh first"
        )
    for path in (bitblas_root, tvm_python, tilelang_root):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    os.environ.setdefault("TVM_IMPORT_PYTHON_PATH", str(tvm_python))
    os.environ.setdefault(
        "TL_CUTLASS_PATH",
        str(bitblas_root / "3rdparty" / "cutlass" / "include"),
    )
    # TileLang invokes nvcc by executable name when it JIT-compiles a new
    # shape.  PyTorch can locate CUDA through CUDA_HOME even when the active
    # shell PATH does not contain the CUDA bin directory.
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is not None:
        cuda_bin = Path(CUDA_HOME) / "bin"
        current_path = os.environ.get("PATH", "")
        path_entries = current_path.split(os.pathsep) if current_path else []
        if str(cuda_bin) not in path_entries:
            os.environ["PATH"] = os.pathsep.join(
                [str(cuda_bin), *path_entries]
            )


@functools.lru_cache(maxsize=1)
def load_p4_w4a4_extension(*, verbose: Optional[bool] = None):
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.get_device_capability() < (8, 0):
        raise RuntimeError("P4 signed INT4 Tensor Core kernels require sm80+")
    if not _CUTLASS_INCLUDE.is_dir():
        raise FileNotFoundError(
            f"CUTLASS headers are missing: {_CUTLASS_INCLUDE}"
        )
    if verbose is None:
        verbose = os.environ.get("BGEMM_EXTENSION_VERBOSE", "0") == "1"
    return load(
        name="binary_neuron_p4_w4a4_v7",
        sources=[
            str(_HERE / "p4_w4a4.cpp"),
            str(_HERE / "p4_w4a4_kernel.cu"),
        ],
        extra_include_paths=[str(_CUTLASS_INCLUDE)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        with_cuda=True,
        verbose=verbose,
    )


def _backend_id(backend: str) -> int:
    try:
        return _BACKENDS[backend.lower()]
    except KeyError as error:
        raise ValueError(
            f"backend must be one of {tuple(_BACKENDS)}, got {backend!r}"
        ) from error


def gemm_out(
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    output: torch.Tensor,
    *,
    backend: str,
) -> torch.Tensor:
    """Run packed signed A4 @ W4.T and write an INT32 output."""

    if backend.lower() == "bitblas":
        _bitblas_gemm_out(packed_a, packed_b, output)
    else:
        load_p4_w4a4_extension().gemm_out(
            packed_a, packed_b, output, _backend_id(backend)
        )
    return output


def linear_out(
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    accumulator: torch.Tensor,
    output: torch.Tensor,
    *,
    activation_scale: float,
    backend: str,
) -> torch.Tensor:
    """Run W4A4 GEMM and the canonical QANN FP16 scale/bias epilogue."""

    if backend.lower() == "bitblas":
        _bitblas_gemm_out(packed_a, packed_b, accumulator)
        load_p4_w4a4_extension().epilogue_out_fp16(
            accumulator,
            weight_scale,
            bias,
            residual,
            output,
            float(activation_scale),
        )
    else:
        load_p4_w4a4_extension().linear_out(
            packed_a,
            packed_b,
            weight_scale,
            bias,
            residual,
            accumulator,
            output,
            float(activation_scale),
            _backend_id(backend),
        )
    return output


def linear_pipeline_out(
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    residual: Optional[torch.Tensor],
    accumulator: torch.Tensor,
    output: torch.Tensor,
    next_packed: torch.Tensor,
    quant_thresholds: torch.Tensor,
    dyht_alpha: Optional[torch.Tensor],
    dyht_beta: Optional[torch.Tensor],
    dyht_gamma: Optional[torch.Tensor],
    *,
    activation_scale: float,
    qmin: int,
    qmax: int,
    transform_mode: int,
    backend: str,
) -> torch.Tensor:
    """Run an external GEMM with P3's fused epilogue/A4 producer tail."""

    gemm_out(packed_a, packed_b, accumulator, backend=backend)
    load_p4_w4a4_extension().pipeline_epilogue_out_fp16(
        accumulator,
        weight_scale,
        bias,
        residual,
        output,
        next_packed,
        quant_thresholds,
        dyht_alpha,
        dyht_beta,
        dyht_gamma,
        float(activation_scale),
        int(qmin),
        int(qmax),
        int(transform_mode),
    )
    return output


@functools.lru_cache(maxsize=None)
def _bitblas_operator(m: int, n: int, k: int):
    _prepare_bitblas_import()
    try:
        import bitblas
    except ImportError as error:
        raise RuntimeError(
            "P4-BitBLAS requires the repository-matched BitBLAS build; "
            "run scripts/install_p4_bitblas.sh"
        ) from error
    config = bitblas.MatmulConfig(
        M=m,
        N=n,
        K=k,
        A_dtype="int4",
        W_dtype="int4",
        accum_dtype="int32",
        out_dtype="int32",
        layout="nt",
        propagate_b=False,
        fast_decoding=False,
    )
    # BitBLAS auto-detection asks nvidia-smi for every physical GPU.  That is
    # ambiguous when CUDA_VISIBLE_DEVICES remaps one device from a multi-GPU
    # host, so bind the compiler target to PyTorch's actual logical device.
    device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    target = {
        "NVIDIA GeForce RTX 4090": "nvidia/geforce-rtx-4090",
    }.get(device_name)
    if target is None:
        major, minor = torch.cuda.get_device_capability()
        target = f"cuda -arch=sm_{major}{minor}"
    class PrepackedMatmul(bitblas.Matmul):
        """Build a prepacked CUDA-only operator on LLVM-free Jetson images.

        BitBLAS normally builds both the TileLang CUDA module and a TVM host
        runtime.  The latter defaults to LLVM (or the non-CUDA ``stackvm``
        fallback), although the prebuilt-library call path used below only
        needs the generated CUDA source.  JetPack does not ship LLVM, so lower
        the unchanged TileLang schedule to CUDA source and let BitBLAS's own
        nvcc wrapper provide the host launch ABI.
        """

        def _assign_weight_compress(self, target, enable_tuning):
            del target, enable_tuning
            return None

        def _build_default_module(self, target):
            # The upstream two-stage cp.async schedule is nondeterministic on
            # this Orin sm_87 stack (integer mismatches in repeated launches).
            # Use the scheduler's documented no-pipeline setting plus a
            # single-warp 32x32 CTA.  This preserves native s4 Tensor Core MMA
            # while removing both failing cross-warp and async hand-offs.
            int4_scheduler = self.scheduler.matmul_int4_mma_scheduler
            int4_scheduler.block_row_warps = 1
            int4_scheduler.block_col_warps = 1
            int4_scheduler.warp_row_tiles = 32
            int4_scheduler.warp_col_tiles = 32
            int4_scheduler.num_stages = 0
            return super()._build_default_module(target)

        def _build_runtime_module(self, target):
            if self.scheduled_ir_module is None:
                raise ValueError("BitBLAS did not produce a scheduled module")
            from bitblas import tilelang, tvm

            with tvm.transform.PassContext(config={
                "tir.use_async_copy": True,
                "tir.disable_cse_tir": True,
                "tl.disable_dynamic_tail_split": False,
                **(self.pass_context if self.pass_context else {}),
            }):
                artifact = tilelang.lower(
                    self.scheduled_ir_module,
                    target=target,
                    target_host="c",
                    runtime_only=True,
                    enable_host_codegen=False,
                    enable_device_compile=False,
                )
            is_dynamic = (
                self.dynamic_range is not None
                and len(self.scheduled_ir_module.functions) > 1
            )
            self.wrapper.assign_optimized_module(self.scheduled_ir_module)
            wrapped_source = self.wrapper.wrap(
                self.post_process(artifact.kernel_source), is_dynamic
            )
            self.lib_generator.update_lib_code(wrapped_source)
            self.lib_generator.compile_lib(with_tl=True)
            if self.lib_generator.libpath is None:
                raise RuntimeError("failed to compile BitBLAS CUDA wrapper")
            self.lib = self.lib_generator.load_lib()
            self.lib.init()
            return None

    operator = PrepackedMatmul(
        config=config,
        target=target,
        enable_tuning=False,
    )
    if operator.lib is None:
        raise RuntimeError(
            "installed BitBLAS cannot compile native A4xW4; the PyPI 0.1.0 "
            "package predates this path. Use scripts/install_p4_bitblas.sh"
        )
    return operator


@functools.lru_cache(maxsize=None)
def _bitblas_batched_operator(batch: int, m: int, n: int, k: int):
    """Add a fixed batch dimension without changing BitBLAS's GEMM schedule."""

    operator = _bitblas_operator(m, n, k)
    code = operator.lib_generator.lib_code
    if code is None:
        raise RuntimeError("BitBLAS did not emit CUDA wrapper source")
    match = re.search(
        r'extern "C" __global__ void __launch_bounds__\([^)]*\)\s+'
        r'(\w+)\(',
        code,
    )
    if match is None:
        raise RuntimeError("cannot locate the BitBLAS CUDA kernel definition")
    kernel_name = match.group(1)
    definition = (
        rf'(extern "C" __global__ void __launch_bounds__\([^)]*\)\s+'
        rf'{re.escape(kernel_name)}\([^)]*\)\s*\{{)'
    )
    offsets = (
        rf'\1\n  const int p4_batch = static_cast<int>(blockIdx.z);\n'
        rf'  A += p4_batch * {m * k // 2};\n'
        rf'  B += p4_batch * {n * k // 2};\n'
        rf'  C += p4_batch * {m * n};'
    )
    code, definition_count = re.subn(definition, offsets, code, count=1)
    launch = (
        rf'({re.escape(kernel_name)}<<<dim3\('
        rf'\s*\d+\s*,\s*\d+\s*,\s*)1(\s*\),)'
    )
    code, launch_count = re.subn(
        launch, rf'\g<1>{batch}\g<2>', code, count=1
    )
    if definition_count != 1 or launch_count != 1:
        raise RuntimeError(
            "BitBLAS generated-source ABI changed: expected one kernel "
            "definition and one fixed-grid launch"
        )
    # The single-matrix operator owns its original library. Compile a second
    # wrapper with identical CTA code, grid.z=batch, and batch-stride offsets.
    from bitblas.builder import LibraryGenerator

    library_generator = LibraryGenerator(operator.arch)
    library_generator.update_lib_code(code)
    library_generator.compile_lib(with_tl=operator.is_tilelang_backend())
    if library_generator.libpath is None:
        raise RuntimeError("failed to compile fixed-batch BitBLAS wrapper")
    library = library_generator.load_lib()
    library.init()
    return library_generator, library


def _call_bitblas(
    library, packed_a: torch.Tensor, packed_b: torch.Tensor,
    output: torch.Tensor,
) -> None:
    stream = torch.cuda.current_stream(device=packed_a.device)
    library.call(
        ctypes.c_void_p(packed_a.data_ptr()),
        ctypes.c_void_p(packed_b.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        ctypes.c_void_p(stream.cuda_stream),
    )


def _bitblas_gemm_out(
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    output: torch.Tensor,
) -> None:
    if packed_a.dim() not in (2, 3) or packed_b.dim() != packed_a.dim():
        raise ValueError("BitBLAS packed A/B must both be 2D or both be 3D")
    batch = packed_a.shape[0] if packed_a.dim() == 3 else 1
    m, k_bytes = packed_a.shape[-2:]
    n = packed_b.shape[-2]
    k = k_bytes * 2
    operator = _bitblas_operator(m, n, k)
    a = packed_a.view(torch.int8)
    b = packed_b.view(torch.int8)
    if batch == 1:
        _call_bitblas(
            operator.lib,
            a.reshape(m, k_bytes),
            b.reshape(n, k_bytes),
            output,
        )
        return
    if os.environ.get("BGEMM_QANN_P4_P3_ALIGNED", "0") == "1":
        _generator, library = _bitblas_batched_operator(
            batch, m, n, k
        )
        _call_bitblas(library, a, b, output)
        return
    for index in range(batch):
        _call_bitblas(operator.lib, a[index], b[index], output[index])


def pack_out_fp16(
    input: torch.Tensor,
    packed: torch.Tensor,
    quant_thresholds: torch.Tensor,
    dyht_alpha: Optional[torch.Tensor],
    dyht_beta: Optional[torch.Tensor],
    dyht_gamma: Optional[torch.Tensor],
    *,
    qmin: int,
    qmax: int,
    transform_mode: int,
) -> torch.Tensor:
    load_p4_w4a4_extension().pack_out_fp16(
        input,
        packed,
        quant_thresholds,
        dyht_alpha,
        dyht_beta,
        dyht_gamma,
        int(qmin),
        int(qmax),
        int(transform_mode),
    )
    return packed


def attention_qk_epilogue(
    qk_accumulator: torch.Tensor,
    attention_code_table: torch.Tensor,
    packed_attention: torch.Tensor,
) -> torch.Tensor:
    load_p4_w4a4_extension().attention_qk_epilogue(
        qk_accumulator, attention_code_table, packed_attention
    )
    return packed_attention


def attention_pack_qkv(
    qkv: torch.Tensor,
    q_thresholds: torch.Tensor,
    k_thresholds: torch.Tensor,
    v_thresholds: torch.Tensor,
    packed_q: torch.Tensor,
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
) -> None:
    load_p4_w4a4_extension().attention_pack_qkv(
        qkv,
        q_thresholds,
        k_thresholds,
        v_thresholds,
        packed_q,
        packed_k,
        packed_v,
    )


def attention_av_epilogue(
    av_accumulator: torch.Tensor,
    av_value_table: torch.Tensor,
    av_code_table: torch.Tensor,
    output: torch.Tensor,
    projection_packed: torch.Tensor,
    *,
    write_projection_packed: bool,
) -> torch.Tensor:
    load_p4_w4a4_extension().attention_av_epilogue(
        av_accumulator,
        av_value_table,
        av_code_table,
        output,
        projection_packed,
        bool(write_projection_packed),
    )
    return output
