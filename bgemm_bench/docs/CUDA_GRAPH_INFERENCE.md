# Final Fixed-Horizon CUDA Graph Inference

## Scope

The final graph runner supports these two deploy backends:

- `snn_bitpack`
- `snn_sparse_bitpack`

Both use `native_w5a2`, `native_stbif_pack`, `native_qkv_stbif`, and
`native_aa_mode=imma`. T1 and T8 are separate fixed-horizon graphs.

The primary latency headline is `snn_bitpack`. The sparse-plus-bitpack result is
retained as a combined comparison because FC2 sign-aware sparsity is not assumed
to be beneficial at every horizon.

## Captured Request Boundary

Every graph replay contains, in order:

1. One device-to-device copy from a fixed-address ingress buffer to the model
   execution buffer.
2. All request-local recurrent resets.
3. One cumulative-logit zero operation.
4. Exactly T statically unrolled SNN steps.
5. Device-side cumulative-logit readout and argmax.

Dataset loading and population of the ingress buffer are excluded. Capture,
extension compilation, packed-weight construction, state allocation, and graph
warmup are setup costs and are reported separately from replay latency.

The retained graph is fixed to horizon, input shape, stride, dtype, CUDA device,
and batch size. A mismatch fails before graph launch. Batch or horizon changes
require a separately captured runner.

## Final GPU5 Run

The formal command uses three stratified ImageNet images, three warmup requests,
and five repeats per image. Each latency point therefore contains 15 timed
requests.

| Backend | T | Own-backend eager mean | Graph mean | Graph median | Mean speedup |
|---|---:|---:|---:|---:|---:|
| `snn_bitpack` | 1 | 13.769 ms | 2.147 ms | 2.144 ms | 6.41x |
| `snn_bitpack` | 8 | 65.627 ms | 16.857 ms | 16.799 ms | 3.89x |
| `snn_sparse_bitpack` | 1 | 9.223 ms | 1.876 ms | 1.876 ms | 4.92x |
| `snn_sparse_bitpack` | 8 | 60.626 ms | 15.811 ms | 15.776 ms | 3.83x |

Artifact:

`results/cuda_graph_inference/final-native-qkv-imma-t1-t8-gpu5.json`

Artifact SHA256:

`6d9185cc161d7bfa99ba417bf7a5711a0d3174f1a9ded93969ed3559dc72358b`

The artifact contains all raw wall-time and CUDA-event samples, capture
contracts, runtime metadata, per-replay correctness records, allocation/cache
evidence, environment details, checkpoint SHA256, and a hash of every retained
repository Python/C++/CUDA/header source file.

### Accuracy Interpretation

The three-image `accuracy` fields in this graph artifact are only a semantic
check. They are not an accuracy estimate and must not be used as the y-axis of a
reported accuracy-latency frontier.

Every A/B/A/C/B replay is bitwise exact against eager inference from its own
backend. Therefore graph latency may be paired with the retained N=1000 accuracy
curve for the same backend, checkpoint, encoding, and timestep horizon. The
bitwise result establishes that CUDA Graph replay does not change that backend's
predictions; it does not replace the N=1000 evaluation.

## Correctness Protocol

For every backend and horizon, validation replays use the sequence
`A/B/A/C/B`. Before each replay:

- the execution input is poisoned after the real image is placed in ingress;
- every reset-owned recurrent tensor is poisoned;
- graph replay must restore the request and match independently reset eager
  inference from the same backend.

Logits are compared as raw float32 bit patterns, not with an error tolerance.
Prediction tensors are also compared exactly. Repeated A and B requests after
different predecessors prove that no recurrent state leaks across requests.
After replay, the execution input must be bitwise equal to ingress, proving the
captured D2D node executed.

The reset inventory covers:

- capture-safe Python ST-BIF voltage and tracer tensors;
- native packed ST-BIF voltage/tracer state, initialized by each captured t0
  producer kernel;
- native QKV ST-BIF voltage/tracer state, reset by captured CUDA kernels;
- IMMA Q/K/V tracers, score, attention tracer, and AV accumulator.

QKV `code_bundle` and IMMA output tensors are workspaces overwritten by each
step, so they are identity-tracked but are not reset-owned state.

## Counter And Allocation Evidence

Runtime counters are Python objects. They execute once while PyTorch captures
the graph and do not execute during replay. The artifact therefore records:

- a one-request `capture_counter_delta` with analytically expected counts for
  the 12 transformer blocks;
- `runtime_counter_semantics = capture_only_one_request; replay_frozen`;
- exact counter equality after setup, correctness, warmup, and timed replays;
- harness-observed replay count rather than a fabricated counter multiplier.

Caches are primed and then sealed before capture. Native weight, ST-BIF, QKV,
and IMMA cache misses or allocations during capture are fatal. Setup,
correctness, and timed replay must leave CUDA tensor allocation bytes unchanged.
Native state/workspace tensor identities are hashed at capture and checked after
replay; the fused ST-BIF pending cache must remain empty.

## Capture-Safe Python ST-BIF

The checkpoint Python ST-BIF t0 path creates CUDA scalars in a way that stream
capture rejects. After fixed-shape priming, the inference-only adapter retains
the active neuron's state and records `voltage.fill_(0.5 + prefire)` and
`tracer.zero_()` as graph nodes. Device scalar bounds are created before
capture. The adapter rejects training-time bias allocation and hard masking.

The final native combination bypasses the block Q/K/V neurons and all four
mapped AW producer neurons. The remaining active Python neuron is still covered
by this adapter.

## Reproduction

```bash
cd /home/ziling_wei/binary_neuron/bgemm_bench
CUDA_VISIBLE_DEVICES=5 TORCH_CUDA_ARCH_LIST=8.9 \
  /home/ziling_wei/miniconda3/envs/seg/bin/python \
  scripts/benchmark_cuda_graph_inference.py \
  --device cuda:0 \
  --backends snn_bitpack snn_sparse_bitpack \
  --horizons 1 8 \
  --samples 3 \
  --warmup 3 \
  --repeats 5 \
  --output \
    results/cuda_graph_inference/final-native-qkv-imma-t1-t8-gpu5.json
```

The benchmark writes a partial JSON after every completed case and removes it
only after the complete artifact is written. A failing correctness, cache,
allocation, reset, or backend-evidence gate exits nonzero.

## Tests

```bash
CUDA_VISIBLE_DEVICES=5 TORCH_CUDA_ARCH_LIST=8.9 \
  /home/ziling_wei/miniconda3/envs/seg/bin/python -m pytest -q \
  tests/test_cuda_graph_inference.py \
  tests/test_deploy_runtime.py \
  tests/test_deploy_model_hooks.py \
  tests/test_snn_conversion.py \
  tests/test_stbif_pack.py \
  tests/test_native_qkv_stbif.py \
  tests/test_imma_aa.py \
  tests/test_native_aa.py \
  tests/test_native_aw.py
```

The retained run passed 107 tests. The only warning was PyTorch's existing CSR
beta-status warning.

## Historical Artifact

`results/cuda_graph_inference/fixed-horizon-dense-native-aa.json` is retained as
the earlier dense/native-AA prototype. It predates native packed ST-BIF, native
QKV ST-BIF, and IMMA integration and is not the final backend result.
