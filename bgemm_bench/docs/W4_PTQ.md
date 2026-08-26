# W4 PTQ and deployment status

Status: implemented and measured on 2026-07-23. No training or QAT was used.

## Quantization contract

The W4 path reuses the W5 QANN-to-SNN graph and compact-checkpoint schema. It
changes the 48 Transformer block `Linear` weights; patch embedding and the
classifier remain FP32, and all 97 activation quantizers keep the checkpoint's
A2 ST-BIF contract.

- Source checkpoint: `/data/QANN-dyht-6level-78.66.pth`, SHA256
  `792e45dfb6d065cac46f1de65299167ee6a81918c420caa6352905ce5cada164`.
- Codes: signed W4 int8-container values in `[-8, 7]`.
- Rounding: `floor(weight / scale + 0.5)`, including the historical negative
  half-tie behavior from `MyQuan`.
- Default scale: per output channel, `max(abs(weight)) / 7`.
- Scope: 48 block `Linear` weights and 84,934,656 values.
- SNN activations: A2 signed/unsigned ST-BIF deltas, including negative
  correction spikes. W4 does not change A2 into A1.

The portable `binary_neuron_quantized_qann_v2` checkpoint stores int8 codes
and FP32 scales; it is deliberately not a nibble-packed interchange format.
Packing into four bit planes happens in the native deployment runtime.

The signed format admits `-8`. Max-abs PTQ observes `[-7, 7]` on this model,
because `absmax / 7` maps the largest magnitude to seven. A clipping-optimized
scale can and does use `-8`.

## PTQ policy comparison

Two deterministic, data-free weight PTQ policies are implemented:

| Policy | Scale selection | Weighted weight MSE | Clipped values | Codes |
|---|---|---:|---:|---:|
| `per_channel` | absmax / 7 | 8.123636e-05 | 0% | `[-7,7]` |
| `per_channel_mse` | per-channel grid, ratio 1.00 to 0.50 by 0.05 | 4.007972e-05 | 0.6157% | `[-8,7]` |

The MSE search evaluates max-abs first and changes a channel only for a strict
reconstruction-MSE improvement. It reduces weight MSE by 50.66%, but worsens
classification on the identical seed-0 stratified ImageNet N=1,000 cohort:

| Reference | W4 max-abs | W4 MSE grid | MSE delta |
|---|---:|---:|---:|
| QANN top-1 | **77.0%** | 75.9% | -1.1 pp |
| SNN T1 top-1 | **37.6%** | 34.9% | -2.7 pp |
| SNN T6 top-1 | **77.5%** | 77.0% | -0.5 pp |
| SNN T8 top-1 | **76.8%** | 76.2% | -0.6 pp |

`block + per_channel` therefore remains the default. The MSE policy is kept as
a reproducible negative ablation: lower layer-local weight MSE is not a valid
proxy for end-to-end accuracy in this model.

## Full ImageNet reference

The default max-abs W4 checkpoint was evaluated on all 50,000 ImageNet
validation images using seven shards. This is the dense PyTorch correctness
reference with TF32 enabled, two realization steps, and cumulative-delta SNN
readout.

| Model/readout | Top-1 | Top-5 |
|---|---:|---:|
| QANN W4 | 76.902% | 93.150% |
| SNN T1 | 36.262% | 60.824% |
| SNN T2 | 60.414% | 84.246% |
| SNN T3 | 72.082% | 90.832% |
| SNN T4 | 75.908% | 92.782% |
| SNN T5 | 77.060% | 93.294% |
| SNN T6 | **77.220%** | **93.394%** |
| SNN T7 | 77.138% | 93.366% |
| SNN T8 | 77.112% | 93.324% |

The sampled T8/QANN top-1 agreement is 110/112, or 98.214%. The 50K curve is
the accuracy reference for W4 PTQ. The smaller deployment frontier below uses
TF32 disabled and a distinct native integer arithmetic contract, so its N=1,000
figures must not be substituted for these 50K values.

## Native W4A2 operator

The native Tensor Core path decomposes each signed W4 weight into four planes
with coefficients `{1, 2, 4, -8}`. Each A2 activation is represented by P/N
planes for `{-1, 0, +1}`, including negative correction spikes. A K tile thus
uses eight binary MMA contributions, versus ten for W5A2.

Four packed weight planes occupy 80% of the corresponding five-plane W5
storage, a 20% reduction. A same-code W4-versus-W5 operator A/B test is bit
exact for direct and prepacked calls across QKV, projection, FC1, and FC2. The
trusted-prepacked path excludes A2 packing and repeated Python structural
validation:

| Projection | W4 packed bytes | W5 packed bytes | Prepacked W5/W4 speedup |
|---|---:|---:|---:|
| QKV | 1,179,648 | 1,474,560 | 0.9951x |
| projection | 393,216 | 491,520 | 0.9870x |
| FC1 | 1,572,864 | 1,966,080 | 1.0010x |
| FC2 | 1,179,648 | 1,474,560 | **1.1744x** |

The first three projections are effectively at parity; FC2 benefits from the
removed fifth plane at its larger K. Direct calls, which include online A2
packing, are also approximately equal (0.9994x to 1.0153x W5/W4).

The dense W4 consumer now defaults to an eight-warp `M64xN64` CTA for ViT-B
`M=197`, while retaining the existing M128 packed activation ABI. Real
block-0 T1/T4 CUDA Graph A/B gives 1.14x to 1.58x consumer speedups across
QKV, projection, FC1, and dense FC2, and strict whole-graph T1-T4 improves
without changing outputs. `BGEMM_W4A2_M_TILE=128` restores the old geometry
before graph capture. See `W4A2_GEOMETRY.md` (archived in ~/binary_neuron_attic/docs/) for the
exactness gates, timing protocol, and per-shape results.

## Static W4 sparsity

The max-abs checkpoint contains 32.943% zero weight values overall and 48.884%
in FC2, but that element sparsity does not form useful native BMMA skip units:

- zero output rows: 0;
- all-output zero K slabs: 0;
- empty value tiles: 0 of 41,472;
- empty or full plane tiles: 0 of 165,888 for each category;
- fully 2:4-compliant matrices: 0 of 48;
- identical plane pairs: 1 of 248,832 opportunities.

Consequently, static W4 tile/plane skipping is not a viable optimization for
this checkpoint. FC2's value sparsity would require a different sparse
representation/kernel rather than a metadata-only skip on the current packed
tiles.

## Final eager frontier

The final eager artifact evaluates accuracy on a stratified N=1,000 cohort and
wall time at batch size one over three images and five interleaved rounds. It
uses native W4A2 linear, native ST-BIF/QKV production, IMMA attention, and TF32
disabled. Selected endpoints are:

| Variant | Timestep | Top-1 | Avg wall time |
|---|---:|---:|---:|
| QANN dense W4 | point | 76.8% | 10.264 ms |
| SNN dense | T1 | 35.8% | 21.520 ms |
| SNN dense | T8 | 77.4% | 141.752 ms |
| SNN + sparsity | T1 | 36.0% | 92.017 ms |
| SNN + sparsity | T8 | 77.1% | 542.089 ms |
| SNN + bit pack | T1 | 36.2% | 9.328 ms |
| SNN + bit pack | T8 | 77.6% | 60.051 ms |
| SNN + sparsity + bit pack | T1 | 36.2% | 9.396 ms |
| SNN + sparsity + bit pack | T8 | 77.6% | 60.650 ms |

The CSR sparse baseline is slower, consistent with the lack of deployable
static tile sparsity. Bit-pack and combined are bit-exact with one another but
are not bit-exact with the dequantized dense trajectory. The failed strict
dense-equality release gates are therefore expected contract mismatches, not
evidence of a P/N or bit-plane implementation bug; see
[the W4/W5 semantic audit](DENSE_BITPACK_SEMANTIC_AUDIT.md).

## CUDA Graph result

Fixed-horizon CUDA Graph replay includes one graph-contained D2D ingress copy,
all recurrent resets, T steps, cumulative logits, and device argmax. Capture
cost is excluded. Timing uses three resident images and 15 replay samples per
case; the tiny sample accuracy is not an ImageNet accuracy estimate.

| Backend | Horizon | Avg graph wall time | Speedup vs own eager mean |
|---|---:|---:|---:|
| SNN + bit pack | T1 | 2.025 ms | 7.749x |
| SNN + bit pack | T8 | 16.434 ms | 5.666x |
| SNN + sparsity + bit pack | T1 | 1.799 ms | 5.097x |
| SNN + sparsity + bit pack | T8 | 15.543 ms | 3.826x |

The artifact passes every per-case replay-versus-own-eager check, the
cross-backend own-eager check, and the source-stability gate. `snn_bitpack` is
the primary result; the combined backend is retained as an ablation.

## Export and reference evaluation

Dataset-free W4 max-abs export:

```bash
cd /home/ziling_wei/binary_neuron/bgemm_bench
/home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/export_quantized_checkpoint.py \
  --weight-bits 4 --weight-granularity per_channel \
  --weight-scope block \
  --output-dir results/snn_eval/w4-block-pc-quantized-checkpoint
```

Compact-checkpoint QANN/SNN reference evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 /home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/eval_compact_checkpoint.py \
  --checkpoint results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt \
  --device cuda:0 --limit 1000 --seed 0 \
  --qann-batch-size 64 --snn-batch-size 8 --workers 4 \
  --timesteps 8 --realization-steps 2 \
  --output-dir results/snn_eval/w4-block-pc-t8-stratified-1000
```

The exporter verifies the source hash, strict-loads all 371 model tensors,
saves atomically, reloads through the portable v2 loader, and requires all 371
reconstructed tensors to be bit-exact.

## Reproducible artifacts

- [Max-abs W4 checkpoint](../results/snn_eval/w4-block-pc-quantized-checkpoint/quantized_checkpoint_w4_block_per_channel_fp32_io.pt),
  SHA256 `3a8d6be9b86eadf73f28da33d2d92127bb33f2812e454169c882fb0c33eb1185`.
- [MSE-grid W4 checkpoint](../results/snn_eval/w4-block-pc-mse-quantized-checkpoint/REGENERATE.md),
  SHA256 `cc873af9315c3e5c6ec6b57718e184ddc6388cbb53148ee364f30d784f724a7c`.
- [Full-50K aggregate summary](../results/snn_eval/w4-block-pc-t8-imagenet-full-7gpu/aggregate/summary.json),
  SHA256 `2cc0f225e7d16576255d4248e5b29a1cc16577dcb267af8a3c26883272c750d8`.
- [Full-50K accuracy CSV](../results/snn_eval/w4-block-pc-t8-imagenet-full-7gpu/aggregate/accuracy_per_timestep.csv),
  SHA256 `710212313bcffdd4afdc043b3d7f8430d3b0fab6d206ef40e8dd7aa744705443`.
- [Native W4A2 A/B benchmark](../results/native_w4a2_ab_gpu4_final.json),
  SHA256 `5b7489a12c89625577bc5eb33756c1d29ad394a2915ecd12247fb74f55c3706b`.
- [Static W4 sparsity audit](../results/w4_weight_sparsity.json),
  SHA256 `0a4ea4841fe3e3dfba8bf6b1b0a3df974f1b6bbbeb128da1ba2bbdb4ed925d53`.
- [Final eager frontier](../results/deploy_frontier/w4-maxabs-native-imma-stbif-qkv-n1000-final/summary.json),
  SHA256 `a7942e7f7c9cd2252fa71485e27d62f10eb721c4f359085994cd307be819e72b`.
- [Final CUDA Graph artifact](../results/cuda_graph_inference/w4-maxabs-native-qkv-imma-t1-t8-final-gpu1.json),
  SHA256 `1943eaf425255598a6d77ddfa88eae5ea23fe9e3e406767f1b563ee45e85db06`.

Focused PTQ regression tests are in `tests/test_w4_ptq.py`; native operator,
frontier, graph, and semantic-audit coverage is exercised by their respective
test modules.
