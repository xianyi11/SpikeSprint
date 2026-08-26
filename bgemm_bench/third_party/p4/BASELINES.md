# Kernel baseline source checkouts

This directory contains source-only third-party checkouts used by the SKS
kernel-level experiments.  Generated binaries, build trees, tuning databases,
and benchmark results must remain outside these repositories.

| Backend | Directory | Upstream | Locked revision |
|---|---|---|---|
| CUTLASS | `cutlass/` | `https://github.com/NVIDIA/cutlass.git` | `f7b19de32c5d1f3cedfc735c2849f12b537522ee` |
| BitBLAS | `BitBLAS/` | `https://github.com/microsoft/BitBLAS.git` | `0c51e34ac52747aa3f41f8157a253c2d489d2b11` |
| APNN-TC | `APNN-TC/` | `https://github.com/BoyuanFeng/APNN-TC.git` | `e4c0541eb04355a5c885e93e89294f6e15b01e07` |

Exact revisions, licenses, submodule state, and Orin compatibility findings are
recorded in `SOURCE_LOCK.json`.

## Checkout state

- CUTLASS is the same historical commit used by the existing P4 report and is
  immediately visible to `torch_extension/p4_w4a4.py`.
- BitBLAS includes its pinned CUTLASS, TileLang and TVM repositories.  The five
  TVM submodules explicitly required by `scripts/install_p4_bitblas.sh` are
  initialized.  Optional ROCm/FlashAttention/OpenCL submodules are intentionally
  not downloaded because they are outside the CUDA-only SKS build.
- APNN-TC includes the official `APNN-TC-kernel` and CUTLASS submodules at the
  commits pinned by the artifact.  Its upstream SSH submodule URLs were mapped
  to equivalent HTTPS URLs in local Git configuration only.

## Important compatibility notes

- The benchmark-ready signed-W4 adapters are implemented by
  `torch_extension/p4_w4a4.py` (CUTLASS/BitBLAS),
  `torch_extension/sks_apnn_w4.py` (APNN-TC), and
  `torch_extension/native_w4_bgemm.py` (SpikeSprint).  The common SKS loader,
  exact oracle, capacity-safe timing shell and incremental raw JSON writer are
  in `scripts/benchmark_sks_four_kernels.py`.
- APNN-TC's upstream Makefile emits compute-86 PTX and its old CUDA sample
  helper mislabels SM87 as Turing.  The W1A2 GEMM source was separately compiled
  as native `sm_87` with CUDA 12.6 and executed successfully on this Orin.
- APNN-TC does not provide a top-level license file in the pinned artifact.
  Treat redistribution and publication packaging as unresolved until the
  authors' terms are confirmed.  CUTLASS is BSD-3-Clause and BitBLAS is MIT.

## Orin evaluation

The strict four-way intersection is signed W4.  APNN-TC v78 interprets its
four-bit operand as unsigned, so the adapter stores `u=w+8` and includes the
exact signed correction in the timed algorithm.  Ternary spikes require both
positive and negative W1A4 launches; binary spikes require one.  Packing, JIT,
NPY I/O and H2D copies remain outside the timed region for every backend.

```bash
export PATH=/home/icrg/spikesprint_orin_20260815/.venv/bin:/usr/local/cuda-12.6/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.6
export TORCH_CUDA_ARCH_LIST=8.7
export MAX_JOBS=1
pip install -r scripts/requirements_p4_bitblas_orin.txt
scripts/install_p4_bitblas.sh
python scripts/benchmark_sks_four_kernels.py
python scripts/report_sks_four_kernels.py
```
