# SpikeSprint

SpikeSprint contains the CUDA/PyTorch kernels and end-to-end SNN/QANN runtime
used for the ImageNet ViT-B and application-level Jetson Orin experiments.

## Repository layout

- `bgemm_bench/`: kernel-level W4A1/W4A2 BMMA, W4A4 IMMA/CUTLASS,
  CUDA-Graph runtime, benchmark scripts, tests, and optimization reports.
- `SpikeSprint/`: application adapters, integer QANN-to-SNN conversion,
  deployment evaluation, and Jetson Orin packaging scripts.
- `SpikeSprint/deploy/orin/`: capacity-safe Orin setup, preflight, and runtime
  smoke tests.
- `bgemm_bench/third_party/p4/`: pinned CUTLASS, BitBLAS, and APNN-TC
  submodules used only by the external kernel baselines.

The primary Chinese deployment guide is
[`SpikeSprint/deploy/orin/README_ZH.md`](SpikeSprint/deploy/orin/README_ZH.md).
The native kernel API is described in
[`bgemm_bench/torch_extension/README.md`](bgemm_bench/torch_extension/README.md).

## Clone

```bash
git clone --recurse-submodules git@github.com:xianyi11/SpikeSprint.git
cd SpikeSprint
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

The exact third-party revisions and license status are recorded in
`bgemm_bench/third_party/p4/SOURCE_LOCK.json`. APNN-TC has no license declared
at its pinned repository root, so it remains an upstream reference rather than
vendored source.

## Data and checkpoints

ImageNet/COCO data, checkpoints, packed model caches, generated SKS `.npy`
matrices, compiled extensions, profiler traces, and benchmark output tensors
are deliberately excluded from Git. They must be generated or supplied
locally following the deployment and benchmark documentation.

For an Orin deployment bundle with separately supplied checkpoints, use:

```bash
python SpikeSprint/deploy/orin/package_orin.py
```

To generate the synthetic and model-derived SpikeSprint Kernel Suite, use the
dataset generator under `bgemm_bench/scripts/` and keep the generated matrices
outside version control.

