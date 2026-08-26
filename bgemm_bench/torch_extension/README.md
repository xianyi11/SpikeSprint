# Native W4/W5 x A2 BMMA extension

This directory contains the deploy-only PyTorch CUDA operator used by the
bit-packed SNN variants.  It has no dense fallback.

```python
from bgemm_bench.torch_extension import pack_w5, w5a2_linear

packed = pack_w5(qweight)  # CUDA int8 [out_features, in_features], offline
output = w5a2_linear(
    spikes,                # CUDA float32 [..., in_features]
    packed,
    weight_scale,          # CUDA float32 [out_features] or [out_features, 1]
    bias,
    activation_scale=threshold,
    sparse=False,
    validate_input=False,  # producer already guarantees {-threshold, 0, +threshold}
)
```

`pack_w5` pads K to 512 bits and N to 64 columns, then stores each signed W5
value as five two's-complement bitplanes with coefficients
`{1, 2, 4, 8, -16}`. `w5a2_linear` flattens leading input dimensions, packs
positive and negative activation planes on the current CUDA stream, and uses
one fused main kernel. That kernel loads all five weight planes, evaluates the
P/N A2 products, combines them in registers, and applies activation scale,
per-output weight scale, and optional bias. Logical M16 and K256 tail
predicates avoid BMMA work that belongs only to padding. The old public name
`w5a1_linear` remains an exact compatibility alias; it described each b1
instruction, not the logical signed A2 operator.

The same extension also exposes an optimized signed W4 path:

```python
from bgemm_bench.torch_extension import pack_w4, w4a2_linear

packed = pack_w4(qweight)  # signed int8 codes restricted to [-8, 7]
output = w4a2_linear(spikes, packed, weight_scale, bias,
                     activation_scale=threshold, validate_input=False)
```

W4 uses four two's-complement planes with coefficients `{1, 2, 4, -8}`;
negative activations still use the separate A2 N plane, so the computation is
exactly `W @ P - W @ N`. Relative to W5, packed weight storage and BMMA work
drop by 20%. `scripts/benchmark_native_w4a2.py` compares both paths using the
same W4-range codes and checks direct/prepacked outputs bit for bit.

The dense W4 consumer defaults to an eight-warp `M64xN64` CTA. It reads one
half of the existing M128 activation fragment, so producer storage and the
`PackedA2` ABI do not change. Set `BGEMM_W4A2_M_TILE=128` before graph capture
to select the original geometry. W5 and every sparse W4 mode ignore this
switch. The exact and interleaved real-checkpoint A/B protocol is documented in
`docs/W4A2_GEOMETRY.md`.

`sparse=True` builds 128-row by 512-bit activation tile occupancy and the
compact tile list entirely on the device. Use `w5a2_linear_with_stats` only in
an evidence pass: converting its device-side active-tile counter to Python
synchronizes the stream and must not be included in latency samples.

The operator assumes inference use.  The default `validate_input=True` checks
the ternary magnitude contract and synchronizes.  Timed deployment must pass
the SpikeQuantizer's static threshold and use `validate_input=False`; it must
not infer scale with a reduction inside the measured region.

`pack_a2` and `w5a2_linear_packed` expose a producer-side ABI with reusable
P/N fragments, coarse M128xK512 occupancy, and fine M16xK256 occupancy. A
prepacked consumer needs one launch, but standalone `pack_a2` needs two. For a
single consumer, measured `pack_a2 + w5a2_linear_packed` is slower than direct
`w5a2_linear`; the ABI becomes useful only when packing is fused into ST-BIF
or the same activation feeds multiple native consumers.
