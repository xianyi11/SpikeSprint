# QANN W5 to SNN Reference Evaluation

Status: implemented and measured on 2026-07-22.

This path converts `/data/QANN-dyht-6level-78.66.pth` without importing the
incomplete training entry point. The checkpoint is strict-loaded into the
independent `QViT` graph in `scripts/eval_qann.py`, weight-quantized, wrapped
with the current `SpikeQuanLayer` ST-BIF and attention-delta operators, and
evaluated after every cumulative timestep.

## Frozen Contract

- Source checkpoint SHA256:
  `792e45dfb6d065cac46f1de65299167ee6a81918c420caa6352905ce5cada164`.
- Graph: ViT-B/16, 12 blocks, global average pool without the class token,
  DyHT normalization, and softmax-free attention `(Q K^T) / N`.
- Checkpoint load: 371/371 tensors with strict matching.
- Activations: 97 checkpoint quantizers, `floor(x / s + 0.5)`, with signed
  `[-2, 2]` or unsigned `[0, 2]` codes.
- Default weights: W5 two's-complement container codes `[-16, 15]`,
  per-output-channel `absmax / 15` scale, applied to the 48 Transformer Linear
  modules. The observed default codes are `[-15, 15]`; patch/head stay FP32.
- SNN state: `V0 = 0.5 * threshold`, signed positive/negative ST-BIF spikes,
  checkpoint tracer bounds, and two realization waves for affine bias. This
  realization schedule is an explicit reference choice, not checkpoint state
  or an exact replay of the historical wrapper's temporal schedule.
- Readout: each head output is a delta; logits at timestep `t` are the
  cumulative sum through `t`.

The default `block + per_channel` mode is the measured mixed-precision
`W5-block + FP32-I/O` reference baseline. `--weight-scope all
--weight-granularity legacy_lsq_init_proxy` mirrors the old wrapper's recursive
coverage and initial LSQ scale only. It is not a replacement for the W5
quantization-aware fine-tuning that this W32 checkpoint never received.

## Full ImageNet Result

Dataset: all 50,000 images in `/data/ImageNet/val`, `Resize(248, bicubic)`,
`CenterCrop(224)`, and mean/std `(0.5, 0.5, 0.5)`. Seven disjoint shards were
used only to reduce wall time; aggregation uses integer correct counts.

| Readout | Top-1 | Top-5 |
|---|---:|---:|
| FP-weight QANN | 78.664 | 94.044 |
| W5 block/per-channel QANN | 78.344 | 93.794 |
| SNN t1 | 43.268 | 67.894 |
| SNN t2 | 64.272 | 86.688 |
| SNN t3 | 74.244 | 92.026 |
| SNN t4 | 77.524 | 93.620 |
| SNN t5 | 78.452 | 93.994 |
| SNN t6 | **78.614** | **94.016** |
| SNN t7 | 78.574 | 93.972 |
| SNN t8 | 78.578 | 93.998 |

Across one 16-image equivalence batch per shard, the t8 SNN and W5 QANN had
100% top-1 agreement on 112 images. Mean absolute logit error was 0.1835. The
remaining logit error is finite-window residual: in an 8-image diagnostic,
increasing the window from t8 to t16 reduced mean error from 0.1792 to 0.0877.

On a fixed stratified 1,000-image diagnostic, FP/block-per-channel/all-
per-channel/all-legacy-per-tensor top-1 was 77.5/78.0/77.3/75.5 respectively.
This is why patch embedding and classifier weights remain floating-point in
the default release-1 path.

## Per-Timestep Latency

Measurement: RTX 4090, batch 1, CUDA events, 5 warmup sequences, 50 measured
sequences, TF32 enabled. Each SNN event includes `forward_step` and the
cumulative logit add. Times are medians in milliseconds.

| Timestep | Step latency | Cumulative latency |
|---:|---:|---:|
| 1 | 34.241 | 34.241 |
| 2 | 29.287 | 63.542 |
| 3 | 28.622 | 92.229 |
| 4 | 28.587 | 120.814 |
| 5 | 28.593 | 149.461 |
| 6 | 28.556 | 178.112 |
| 7 | 28.594 | 206.757 |
| 8 | 28.580 | 235.385 |

The same CUDA-event method gives 9.998 ms median for the dequantized W5 QANN
PyTorch reference. Raw samples for both paths are retained as CSV.

These are correctness-reference numbers. `DeltaLinear` and `DeltaConv2d` use
dense PyTorch operations, and the optional single-step Triton module is absent,
so ST-BIF uses the local PyTorch fallback. These values therefore must not be
reported as BGEMM-accelerated latency. A later hybrid-native deploy harness now
binds the 48 W5 block Linear operators to the b1 Tensor Core kernel; its
separate cost boundary, accuracy checks, and results are documented in
[`DEPLOY_FRONTIER.md`](DEPLOY_FRONTIER.md). Do not relabel the reference numbers
in this section as native results.

## Reproduction

Single-GPU accuracy and latency:

```bash
cd /home/ziling_wei/binary_neuron/bgemm_bench
CUDA_VISIBLE_DEVICES=0 /home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/eval_snn_timesteps.py \
  --batch-size 16 --qann-batch-size 128 --workers 4 \
  --timesteps 8 --realization-steps 2 \
  --latency-warmup 5 --latency-repeats 50
```

Compact standalone quantized checkpoint:

```bash
/home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/eval_snn_timesteps.py --device cpu --limit 1 --workers 0 \
  --skip-fp --skip-qann --skip-snn-accuracy --skip-latency \
  --save-quantized-checkpoint \
  --output-dir results/snn_eval/w5-block-pc-quantized-checkpoint
```

The resulting 88 MiB
`quantized_checkpoint_w5_block_per_channel_fp32_io.pt` contains 48 int8 code
tensors, their scales, and 323 untouched tensors. The v2 loader validates the
source hash, graph/preprocessing contract, module schema, codes, scales, and 97
activation quantizers. It was verified under deliberately conflicting QANN
environment variables to reconstruct all 371 dequantized tensors bit-exactly.
Its local SHA256 is
`d05d4480fe3dd30058f547ae8eb936de5707cfd983d49f198bf5b6abce342a5e`.

This is a compact PTQ reference bundle, not the planned `.bnmodel` deployment
format: W5 codes occupy int8 containers, are not bit-plane packed, and the
loader dequantizes them for the PyTorch reference model.

Regression tests:

```bash
/home/ziling_wei/miniconda3/envs/seg/bin/python -m pytest -q \
  tests/test_snn_conversion.py
```

## Artifacts

- Full accuracy: `results/snn_eval/w5-block-pc-t8-imagenet-full-7gpu/aggregate/`.
- Per-shard manifests and counts: sibling `shard-0/` through `shard-6/`.
- Current latency with raw samples:
  `results/snn_eval/w5-block-pc-t8-latency-b1-reference/`.
- The fixed 1K accuracy diagnostic:
  `results/snn_eval/w5-block-pc-t8-stratified-1000/`.
- Compact checkpoint and export metadata:
  `results/snn_eval/w5-block-pc-quantized-checkpoint/`.

The large checkpoint payload is intentionally ignored by Git; result JSON and
CSV files remain available for versioned evidence.
