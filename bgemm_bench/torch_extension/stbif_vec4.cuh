#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace stbif_vec4 {

constexpr uint32_t kByteLsb = 0x01010101u;

struct TraceUpdate {
  uint32_t positive;
  uint32_t negative;
  uint32_t codes;
  uint32_t trace;
};

struct HalfUpdate {
  __half2 voltage01;
  __half2 voltage23;
  TraceUpdate state;
};

__device__ __forceinline__ uint32_t replicate_byte(int value) {
  return static_cast<uint32_t>(static_cast<uint8_t>(value)) * kByteLsb;
}

__device__ __forceinline__ uint32_t predicate_bytes(
    bool x, bool y, bool z, bool w) {
  return ((0u - static_cast<uint32_t>(x)) & 0xffu) |
         (((0u - static_cast<uint32_t>(y)) & 0xffu) << 8) |
         (((0u - static_cast<uint32_t>(z)) & 0xffu) << 16) |
         (((0u - static_cast<uint32_t>(w)) & 0xffu) << 24);
}

__device__ __forceinline__ TraceUpdate update_trace(
    uint32_t trace, uint32_t positive_candidates,
    uint32_t negative_candidates, int minimum, int maximum,
    uint32_t active_bytes = 0xffffffffu) {
  const uint32_t positive =
      positive_candidates & active_bytes &
      __vcmplts4(trace, replicate_byte(maximum));
  const uint32_t negative =
      negative_candidates & active_bytes &
      __vcmpgts4(trace, replicate_byte(minimum)) & ~positive;
  const uint32_t codes = (positive & kByteLsb) | negative;
  return {positive, negative, codes, __vadd4(trace, codes)};
}

__device__ __forceinline__ uint32_t half_predicate_bytes(
    uint32_t mask01, uint32_t mask23) {
  // HSET2 produces one 16-bit predicate per half. Select the low byte of
  // each predicate so every element becomes one 0xff/0x00 byte.
  return __byte_perm(mask01, mask23, 0x6420);
}

__device__ __forceinline__ __half2 half2_from_bits(uint32_t bits) {
  return __halves2half2(
      __ushort_as_half(static_cast<uint16_t>(bits)),
      __ushort_as_half(static_cast<uint16_t>(bits >> 16)));
}

__device__ __forceinline__ HalfUpdate update_half_voltage(
    __half2 accumulated01, __half2 accumulated23, uint32_t trace,
    int minimum, int maximum, uint32_t active_bytes = 0xffffffffu) {
  const __half zero = __ushort_as_half(0x0000);
  const __half one = __ushort_as_half(0x3c00);
  const __half2 zero2 = __halves2half2(zero, zero);
  const __half2 one2 = __halves2half2(one, one);
  const uint32_t positive_candidates = half_predicate_bytes(
      __hge2_mask(accumulated01, one2),
      __hge2_mask(accumulated23, one2));
  const uint32_t negative_candidates = half_predicate_bytes(
      __hlt2_mask(accumulated01, zero2),
      __hlt2_mask(accumulated23, zero2));
  const TraceUpdate state = update_trace(
      trace, positive_candidates, negative_candidates, minimum, maximum,
      active_bytes);

  // Convert byte predicates directly to FP16 +1/0/-1 bit patterns. The
  // magnitude high byte is 0x3c and the sign bit comes from negative.
  const uint32_t spike_high_bytes =
      ((state.positive | state.negative) & 0x3c3c3c3cu) |
      (state.negative & 0x80808080u);
  const uint32_t spike01_bits =
      __byte_perm(0u, spike_high_bytes, 0x5040);
  const uint32_t spike23_bits =
      __byte_perm(0u, spike_high_bytes, 0x7060);
  return {
      __hsub2(accumulated01, half2_from_bits(spike01_bits)),
      __hsub2(accumulated23, half2_from_bits(spike23_bits)),
      state,
  };
}

__device__ __forceinline__ int8_t byte_as_int8(uint32_t bits, int index) {
  return static_cast<int8_t>(bits >> (index * 8));
}

__device__ __forceinline__ __half half_at(__half2 values, int index) {
  return index == 0 ? __low2half(values) : __high2half(values);
}

}  // namespace stbif_vec4
