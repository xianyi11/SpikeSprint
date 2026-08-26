# Accelerating SpikeZIP-TF inference on GPU — design notes

Target workload: SpikeZIP-TF (ICML'24, arXiv:2406.03470) converted Transformer
SNN. QANN quantized to b-bit activations (T_eq ≈ 2^b ∈ {16, 32}) and 4–8-bit
weights; every matmul feeds an ST-BIF(+) neuron. The product goal is **elastic
inference**: logits after every timestep, first usable answer earlier than one
QANN pass, exact QANN output at equilibrium — NOT total-T faster than QANN.

Current deploy constraint (2026-07-23): this file originally proposed G-blocked
execution and deferred plane corrections. Those proposals are not supported by
the runtime contract. Deployment must consume only the current-step input,
advance state exactly once, and expose that timestep before the next one runs.
Temporal folding remains an offline LoCC diagnostic.

## 1. What exactly must be accelerated

### ST-BIF+ neuron (paper eq., per element)
```
V_t = V_{t-1} + V_in_t − V_thr·Θ ;  S_t = S_{t-1} + Θ
Θ = +1 if (V_{t-1}+V_in ≥ V_thr and S < S_max)
    −1 if (V_{t-1}+V_in < 0     and S > S_min)     else 0
```
Two state words per neuron (V, tracer S), ternary output, clamp via tracer.
Register cost in a fused epilogue: ~6 int ops. Our persistent-V mapping (V in
the mma C-operand registers) extends directly: add the tracer register and the
two-sided condition. **The neuron is never a kernel — it is an epilogue.**

### AW multiply (QKV/proj/MLP): O_T = Σ_t W · X_{s,t}
Static W (4–8 bit planes) × ternary spike frame per step. K = d..4d
(768–3072): b1 tensor-core territory (K-tiles well filled). This is our
existing ternary fused/persistent kernel, verbatim.

### AA multiply (attention scores): per-step, after simplification
Paper form: `ΔA_t = S_Q,t·K_s,tᵀ + Q_s,t·S_K,tᵀ − Q_s,t·K_s,tᵀ`.
Substituting S_Q,t = S_Q,t−1 + Q_s,t:

**`ΔA_t = S_Q,t−1·K_s,tᵀ + Q_s,t·S_K,tᵀ`  — two GEMMs, not three.**

Same for Attn·V with (post-softmax spike frames) × (V counter). Structural
properties, in descending importance:
1. Every term = (integer counter) × (ternary spike frame): one operand is
   always sparse-ternary → token-granular row/col compaction applies at every
   step (a token with no spikes this step drops out of that GEMM entirely).
2. Counter bit-width grows with time: |S_·,t| ≤ min(t, 2^b). At t=1 counters
   are ternary, t≤3 → ≤2 bits+sign. Early steps are intrinsically low-bit.
3. Shapes are SMALL-K: QKᵀ has K = d_head = 64; AttnV has K = n_tokens
   (197 for ViT, ≤128 for SST-2). K=64 fills only half of a b1 k128 mma and
   an eighth of k256 ⇒ **on Ada, AA belongs to s4 IMMA (m16n8k64 = exact fit,
   2× INT8 rate, counters fit s4 for ≤16 levels) or s8; b1 wins AA only at
   LLM-scale K or on Hopper at t=1**. Engine dispatch must be per-op.

### Spike-Softmax / Spike-LayerNorm
`O_t = σ(Σ_τ x_s,τ)`, emit `o_s,t = O_t − O_{t−1}`: full σ on the accumulated
input each step, then difference. O(n²)/O(nd) fp elementwise — negligible
FLOPs, but it forces a full pass over the score matrix each step ⇒ fuse into
the AA epilogue (accumulate → σ → diff → quantizer-neuron → ternary frame out)
so scores never round-trip DRAM.

## 2. Cost anatomy per timestep (ViT-B, batch B)

Per step ≈ QANN MAC count, but operands are (ternary × W-planes) or
(counter × ternary). The three walls, in order, at B=1:
1. **State traffic** (V, S, counters, softmax memory O_{t−1}): ~5–9 MB/layer
   fp32-naive → ~100 MB/wave round trip. Must be compressed (V:s16, S:s8/s4,
   counters:s8) and **activity-gated** (equilibrium tiles skipped — late
   waves touch almost nothing; this is what makes the elastic tail cheap).
2. **Weight streaming**: W4 ViT-B = 43 MB/wave if timestep-major-naive.
3. Launch overhead: B=1 grids are tiny (M=197→2 row-blocks); hundreds of
   kernels/wave ⇒ CUDA Graph per wave or per-layer megakernel.

## 3. Execution design

**Strict single-step depth execution.** For timestep `t`, propagate only its
input through every layer, update each recurrent state once, and produce
`logits_t` before accepting timestep `t+1`. CUDA Graph capture, persistent
workspace, weight residency, and within-step producer/consumer epilogues reduce
overhead without changing this order. `G` is fixed to 1.

**Engine dispatch table** (per op × phase):
| op | early t (counters ≤2b) | mid t | late t (sparse) |
|---|---|---|---|
| AW (K=768–3072) | b1 ternary×W-planes, MSB planes only (laddering) | b1 all planes | token-compacted b1 / event-driven |
| AA QKᵀ (K=64) | s4 IMMA (Ada) / s8 (Hopper) | same | token-row compaction, then event-driven |
| AA AttnV (K=n) | s4/s8; b1 if n ≥ 1024 (LLM) | same | same |
| softmax/LN/neuron | fused epilogues, never standalone | | |

**No deferred weight-plane laddering in deploy.** A scheme that omits LSB
planes now and corrects them at a future timestep changes the observable
intermediate trajectory. Every W4/W5 plane required by the current-step
operator is therefore evaluated in that same step.

**Anytime readout + certificate.** Classifier head on accumulated output after
each wave (tiny GEMM). Early-answer certificate: remaining-change bound from
tracer headroom Σ(S_max−S_t)·V_thr·‖W_head‖ (their equivalence theory makes
this exact, not heuristic). Claim shape: SNN emits certified-or-provisional
logits at t=1,2,3 before one QANN pass completes; exact QANN equality at T_eq.

## 4. Data layout & reuse
- Spike frames: produced ternary in the neuron epilogue → written directly in
  fragment-major P/N planes (free at ballot time), consumed once by the next
  layer while L2-hot. Never materialize as bytes.
- Counters (S_Q, S_K, S_V): live s8 containers, updated in-place (+= frame)
  in the AA prologue; optional plane view only for LLM-scale K.
- Weights: b1 planes fragment-major, MSB-first ordering so laddering reads a
  prefix; per-output-channel ragged plane counts (b1-exclusive freedom).
- State: tile-major SoA (V:s16, S:s8) matching CTA tiles + per-tile activity
  bitmap (input-spike occupancy already computed for tile-skip) — equilibrium
  tiles are neither read nor written.
- L2: rolling two-layer window (weights+state of layer l resident, l+1
  prefetched); at W4/B=1 a full ViT-B layer (~13 MB) double-buffers in 72 MB
  comfortably; whole-net weight residency (43 MB) holds on 4090, not on H200
  (50 MB L2) with state.

## 5. Performance target

The target is empirical: strict G=1 cumulative T1-T4 wall time must beat the
same-checkpoint QANN CUDA Graph baseline. Earlier order-of-magnitude estimates
that relied on G=2 or deferred planes are not evidence for this target. Report
only fixed-horizon, source-stable, bitwise-checked measurements.

## 6. Immediate build list
1. Extend `snn_persist.cu` epilogue to full ST-BIF+ (tracer + two-sided
   spike + clamp) — register-only, prototype exists.
2. s4/s8 batched AA kernel with fused accumulate→softmax→diff→neuron epilogue
   (CUTLASS s4 for Ada, s8 path for Hopper), token-row compaction from the
   frame occupancy lists.
3. Strict G=1 CUDA Graph driver with fixed workspace and current-step
   producer/consumer fusion.
4. Exact current-step zero-output and per-layer sparse dispatch.
5. Certificate computation in the readout head (norm tables precomputed).
