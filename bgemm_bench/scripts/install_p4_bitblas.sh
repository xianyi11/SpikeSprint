#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
bitblas_root="${repo_root}/third_party/p4/BitBLAS"
tvm_root="${bitblas_root}/3rdparty/tvm"
tilelang_root="${bitblas_root}/3rdparty/tilelang"
detected_jobs="$(nproc)"
# TVM has several C++ translation units that can exceed 500 MiB RSS.  Keep the
# default safe for the 8 GiB unified-memory Orin; an explicit environment value
# remains available on larger hosts.
if (( detected_jobs > 2 )); then
    safe_default_jobs=2
else
    safe_default_jobs="${detected_jobs}"
fi
build_jobs="${BGEMM_BUILD_JOBS:-${safe_default_jobs}}"
cuda_root="${CUDA_HOME:-/usr/local/cuda}"

if [[ ! -d "${bitblas_root}/.git" ]]; then
    echo "BitBLAS checkout is missing: ${bitblas_root}" >&2
    exit 1
fi
if [[ ! -x "${cuda_root}/bin/nvcc" ]]; then
    echo "nvcc is missing: ${cuda_root}/bin/nvcc" >&2
    exit 1
fi
if ! command -v cython >/dev/null 2>&1; then
    echo "Cython is required in the active Python environment" >&2
    exit 1
fi
if ! python - <<'PY'
import numpy
import tabulate
import thefuzz
import tqdm
import yaml

if int(numpy.__version__.split(".", 1)[0]) >= 2:
    raise RuntimeError(
        "Jetson PyTorch/SciPy require the NumPy 1.x ABI for this build"
    )
PY
then
    echo "Install scripts/requirements_p4_bitblas_orin.txt first" >&2
    exit 1
fi

git -C "${bitblas_root}" submodule update --init \
    3rdparty/cutlass 3rdparty/tilelang 3rdparty/tvm
git -C "${tvm_root}" submodule update --init \
    3rdparty/dlpack 3rdparty/dmlc-core 3rdparty/libbacktrace \
    3rdparty/rang 3rdparty/vta-hw

cmake -S "${tvm_root}" -B "${tvm_root}/build" \
    -DUSE_CUDA="${cuda_root}" \
    -DUSE_LLVM=OFF
cmake --build "${tvm_root}/build" --parallel "${build_jobs}"

PATH="${cuda_root}/bin:${PATH}" cmake \
    -S "${tilelang_root}" \
    -B "${tilelang_root}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DTVM_PREBUILD_PATH="${tvm_root}/build" \
    -DUSE_CUDA=ON
PATH="${cuda_root}/bin:${PATH}" cmake \
    --build "${tilelang_root}/build" --parallel "${build_jobs}"

PYTHONPATH="${bitblas_root}:${tvm_root}/python:${tilelang_root}" \
LD_LIBRARY_PATH="${tvm_root}/build:${tilelang_root}/build:${LD_LIBRARY_PATH:-}" \
TVM_IMPORT_PYTHON_PATH="${tvm_root}/python" \
TL_CUTLASS_PATH="${bitblas_root}/3rdparty/cutlass/include" \
python - <<'PY'
import bitblas
import tilelang
import tvm

assert tvm.get_global_func("target.build.tilelang_cuda", allow_missing=True)
print("BitBLAS:", bitblas.__file__)
print("TileLang:", tilelang.__file__)
print("TVM:", tvm.__file__)
PY
