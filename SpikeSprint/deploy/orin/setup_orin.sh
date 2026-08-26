#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bundle_root="$(cd "${script_dir}/../../.." && pwd)"
venv_dir="${bundle_root}/.venv"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "error: this setup script must run on the Jetson Orin (aarch64)" >&2
  exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "error: nvcc is missing; install the JetPack development components" >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y build-essential ninja-build python3-dev python3-venv zstd libopenblas-dev

python3 -m venv --system-site-packages "${venv_dir}"
"${venv_dir}/bin/python" -m pip install --upgrade pip
"${venv_dir}/bin/python" -m pip install -r "${script_dir}/requirements.txt"

export SPIKESPRINT_BGEMM_ROOT="${bundle_root}/bgemm_bench"
export SPIKESPRINT_W4_CACHE="${bundle_root}/models/cache/qvit_w4_per_channel_mse_v1.pt"
export TORCH_EXTENSIONS_DIR="${bundle_root}/.cache/torch_extensions"
export MAX_JOBS="${MAX_JOBS:-2}"

"${venv_dir}/bin/python" "${script_dir}/preflight.py" \
  --bundle-root "${bundle_root}" --verify-models

echo "Orin environment is ready. Run smoke_runtime.py to compile and test the kernels."
