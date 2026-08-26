# Dense versus bit-pack semantic audit

## Answer

The same-timestep dense/native accuracy difference is not only cumulative
timestep error: a discrete ST-BIF trajectory difference is already present at
T1 for both W4A2 and W5A2. Later layers and timesteps propagate and amplify it.

The audit found no evidence of an implementation error in P/N transport,
signed weight planes, integer AW accumulation, scale/bias epilogues, fused
ST-BIF, QKV production, or IMMA attention. Instead, the two paths intentionally
implement different arithmetic contracts:

- dense reference: dequantize the weight to FP32 first, then evaluate
  `sum(spike * fp32(qweight * weight_scale))` through cuBLAS;
- native deployment: evaluate `sum(code * qweight)` exactly in integer space,
  then apply activation scale, per-channel weight scale, and bias in an FP32
  epilogue.

These expressions are mathematically equivalent over real numbers but not
bit-exact in FP32 because products, reductions, and scale/bias operations are
ordered differently. A difference of a few FP32 ulps can cross an ST-BIF
boundary; the neuron then emits a different integer code, after which the
recurrent trajectories legitimately diverge. The dense curve is therefore a
dequantized-weight reference, not a bit-exact oracle for the integer deploy
trajectory.

ST-BIF must retain the model's strict decisions, `h >= 1` for a positive event
and `h < 0` for a negative correction event. Adding an epsilon would change the
neuron model, move failures around other boundary values, and hide the
arithmetic-contract difference rather than correct an implementation bug.

## Validation gates

The B=8, T1-T8 audits use the first batch from the same seed-0 stratified-1000
ImageNet cohort as the deploy frontier, with TF32 disabled. Both W4 and W5 pass
all implementation-isolation gates and fail only the expected
`dense_and_native_share_identical_numerical_trajectory` assertion.

| Gate | W4A2 | W5A2 |
|---|---:|---:|
| Dense transport vs word bit-pack, T1-T8 | bit-exact | bit-exact |
| Native direct pack vs fused ST-BIF producer, T1-T8 | bit-exact | bit-exact |
| Real native AW integer calls vs integer oracle | 48/48 exact | 48/48 exact |
| Integer maximum absolute difference | 0 | 0 |
| Audited positive activation codes | 1,216,544 | 1,218,381 |
| Audited negative activation codes | 1,018,350 | 1,023,727 |
| Maximum scaled-epilogue FP32 difference | 1.5258789e-05 | 1.5258789e-05 |
| Same-input native ST-BIF at first AW boundary | exact | exact |
| Dense and native full numerical trajectory | different | different |

All 48 native AW inputs in each audit reconstruct exactly as A2
`{-1, 0, +1}` codes with their static activation scale. Thus the small
epilogue differences occur after an exact integer dot and are consistent with
FP32 evaluation order.

## First T1 boundary differences

The audit captures a concrete strict-threshold crossing in each weight format:

| Format | First audited AW layer/index | Dense normalized `h` -> code | Native normalized `h` -> code | Native minus dense input |
|---|---|---|---|---:|
| W4A2 | `blocks.1.norm2.1[3,91,577]` | `1.0000001192 -> +1` | `0.9999998212 -> 0` | -1.3411045e-07 |
| W5A2 | `blocks.3.norm1.1[6,151,267]` | `0.0 -> 0` | `-5.9604645e-08 -> -1` | -2.9802322e-08 |

Replaying the identical dense input and neuron state through the native ST-BIF
producer yields zero code mismatches in both cases. The producer applies the
same strict decision; its upstream input is different because the preceding
dense and integer arithmetic contracts have already rounded differently.

For W5, that one AW boundary difference is followed by 22 QKV code differences
and the first AA integer-state divergence in `blocks.3.attn`. For W4, the trace
also records two QKV V-code/state differences in `blocks.0.attn`; the first
audited ordinary AW tracer mismatch is the `blocks.1.norm2.1` boundary above.
QKV and AA are propagation points, not evidence that their packing or integer
logic generated the discrepancy.

At T1, the B=8 final logits already differ: prediction agreement is 87.5% in
both audits. This directly rules out the hypothesis that the observed gap is
created only by accumulation across later timesteps. Accumulation is an
amplifier after the initial T1 arithmetic-boundary event.

The final W4 N=1,000 eager frontier is consistent with this result: dense
versus native bit-pack top-1 is 35.8% versus 36.2% at T1 and 77.4% versus 77.6%
at T8. Those small sample deltas should not be interpreted as one contract
being intrinsically more accurate; accuracy claims use the labeled contract
and the full-50K dense reference in [W4 PTQ status](W4_PTQ.md).

## Interpretation for comparisons

Use these comparison rules:

1. Compare optimization correctness within the same arithmetic contract.
   Transport pack/unpack, direct/fused production, integer bit planes, and
   graph replay all have bit-exact own-contract gates.
2. Report dense and native curves separately when contrasting deploy choices.
   Label dense as dequantized FP32 and native as exact integer plus FP32
   epilogue.
3. Do not require dense/native logits or neuron traces to be bit-exact.
   Agreement and accuracy deltas remain useful diagnostics, not operator
   correctness proofs.
4. Do not add an epsilon to force agreement. A canonical cross-backend
   trajectory would require choosing one arithmetic contract and implementing
   that contract on both sides.

## Reproduction

W5 audit:

```bash
cd /home/ziling_wei/binary_neuron/bgemm_bench
TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=/home/ziling_wei/binary_neuron/bgemm_bench \
/home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/diagnose_dense_bitpack_semantics.py \
  --quantized-checkpoint \
    results/snn_eval/w5-block-pc-quantized-checkpoint/quantized_checkpoint_w5_block_per_channel_fp32_io.pt \
  --data /data/ImageNet/val --device cuda:0 \
  --dataset-limit 1000 --batch-size 8 --workers 0 \
  --timesteps 8 --realization-steps 2 \
  --bitpack-backend native_w5a2 \
  --output-dir results/dense_bitpack_semantic_audit/w5-b8-t8
```

For W4, use the W4 max-abs checkpoint, `--bitpack-backend native_w4a2`, and
`--output-dir results/dense_bitpack_semantic_audit/w4-b8-t8`.

## Artifacts

- [W4 diagnostic JSON](../results/dense_bitpack_semantic_audit/w4-b8-t8/diagnostic.json),
  SHA256 `8c6e3fc82e2a8f4c7be6508841a02a0a602d641107dc6febbf5762014502cc41`.
- [W4 difference plot](../results/dense_bitpack_semantic_audit/w4-b8-t8/dense_bitpack_semantic_diffs.png),
  SHA256 `7c6d875a5325d4e60aa0cc113f55bb0b09168eb35bdc61db0a6268f3aa5ebdd7`.
- `W5 diagnostic JSON`(W5-era artifact,已归档至 ~/binary_neuron_attic),
  SHA256 `3f7535e2d322233b47c08604c34a6cb5f0a86976c86544d7c0cb2a4402a64708`.
- `W5 difference plot`(W5-era artifact,已归档至 ~/binary_neuron_attic),
  SHA256 `b4ebb31c8874811b64dae9800f0f04cf15004284bb40175387f86103a8e2fa5d`.

Each JSON records the diagnostic script SHA256, runtime versions, per-timestep
comparisons, integer-oracle evidence, the first-boundary replay, and five
machine-readable conclusion gates.
