#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "bmma.cuh"
#include "stbif_vec4.cuh"

namespace {

constexpr int kW4Planes = 4;
constexpr int kW5Planes = 5;
constexpr int kSparsityDense = 0;
constexpr int kSparsityCoarse = 1;
constexpr int kSparsityFine = 2;
constexpr int kSparsitySignAware = 3;

// S11.1 candidates deliberately reuse the existing compile-time tail flag
// word.  Keeping every experiment compile-time selected avoids introducing a
// runtime branch into the production mainloop.
constexpr int kS111Fc2PlaneSeed = 1 << 13;
constexpr int kS111Fc1InitVectorStore = 1 << 14;
constexpr int kS111Fc1LateVoltage = 1 << 15;
constexpr int kS111QKVWordScratch = 1 << 16;
constexpr int kS111EndpointHalf2 = 1 << 17;
constexpr int kS111Address32 = 1 << 18;
constexpr int kS111DynamicMPadding = 1 << 19;
// S12 keeps the PackedA2 ABI but specializes the mathematically positive-only
// T1 FC1/FC2 pair.  Separate bits make accidental half-enablement visible at
// dispatch while both paths remain compile-time selected in the CUDA kernel.
constexpr int kS12Fc1T1PositiveOnly = 1 << 20;
constexpr int kS12Fc2T1W4A1 = 1 << 21;
// S12.1 keeps one positive A fragment live across all four W4 planes. The
// host dispatch selects either the N64 ablation or the Orin N32 candidate;
// both remain compile-time-specialized device kernels.
constexpr int kS121Fc2PositiveAReuse = 1 << 22;
constexpr int kS111AllFlags = (1 << 23) - 1;
constexpr int kS111CandidateFlags = kS111Fc2PlaneSeed |
    kS111Fc1InitVectorStore | kS111Fc1LateVoltage |
    kS111QKVWordScratch | kS111EndpointHalf2 | kS111Address32 |
    kS111DynamicMPadding | kS12Fc1T1PositiveOnly | kS12Fc2T1W4A1 |
    kS121Fc2PositiveAReuse;

#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
enum class W4A2LinearVariant {
  kBaseline = 0,
  kM32N32,
  kSplitK2,
  kSplitK4,
  kM32N32SplitK2,
};

W4A2LinearVariant w4a2_experimental_linear_variant() {
  const char* mode =
      std::getenv("BGEMM_EXPERIMENTAL_W4A2_LINEAR_VARIANT");
  if (mode == nullptr) return W4A2LinearVariant::kBaseline;
  if (std::strcmp(mode, "M32N32") == 0) {
    return W4A2LinearVariant::kM32N32;
  }
  if (std::strcmp(mode, "SPLITK2") == 0) {
    return W4A2LinearVariant::kSplitK2;
  }
  if (std::strcmp(mode, "SPLITK4") == 0) {
    return W4A2LinearVariant::kSplitK4;
  }
  if (std::strcmp(mode, "M32N32_SPLITK2") == 0) {
    return W4A2LinearVariant::kM32N32SplitK2;
  }
  return W4A2LinearVariant::kBaseline;
}
#endif

int64_t round_up(int64_t value, int64_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

template <int WEIGHT_BITS>
__global__ void pack_weight_frag_kernel(const int8_t* __restrict__ qweight,
                                        uint32_t* __restrict__ packed,
                                        int N, int K, int Npad, int KW) {
  static_assert(WEIGHT_BITS == 4 || WEIGHT_BITS == 5,
                "only signed W4/W5 packing is supported");
  const int64_t warp_id =
      ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t words_per_plane = (int64_t)Npad * KW;
  if (warp_id >= WEIGHT_BITS * words_per_plane) return;

  const int plane = (int)(warp_id / words_per_plane);
  const int64_t rem = warp_id - (int64_t)plane * words_per_plane;
  const int n = (int)(rem / KW);
  const int w = (int)(rem - (int64_t)n * KW);
  const int k = w * 32 + lane;

  int value = 0;
  if (n < N && k < K) value = (int)qweight[(int64_t)n * K + k];
  const uint32_t bits = (uint32_t)value & ((1u << WEIGHT_BITS) - 1u);
  const uint32_t word = __ballot_sync(0xffffffffu, (bits >> plane) & 1u);
  if (lane == 0) {
    const int KT = KW / BKW;
    const int64_t block = (int64_t)(n >> 6) * KT + (w >> 4);
    const int64_t offset =
        block * FRAG_B_BLOCK + frag_off_B64(n & 63, w & 15);
    packed[(int64_t)plane * words_per_plane + offset] = word;
  }
}

template <int WEIGHT_BITS>
__host__ __device__ constexpr int signed_plane_coefficient(int plane) {
  return plane == WEIGHT_BITS - 1 ? -(1 << (WEIGHT_BITS - 1)) : (1 << plane);
}

__device__ __forceinline__ uint32_t pack_s9_tag_bytes(uint32_t bytes) {
  const uint32_t low2 = bytes & 0x03030303u;
  return (low2 & 0x00000003u) | ((low2 >> 6) & 0x0000000cu) |
         ((low2 >> 12) & 0x00000030u) |
         ((low2 >> 18) & 0x000000c0u);
}

__global__ void pack_activation_frag_kernel(
    const float* __restrict__ input, uint32_t* __restrict__ p_frag,
    uint32_t* __restrict__ n_frag, uint32_t* __restrict__ p_plain,
    uint32_t* __restrict__ n_plain, int M, int K, int rows_to_pack,
    int words_to_pack, int KW, bool write_plain) {
  const int64_t warp_id =
      ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_words = (int64_t)rows_to_pack * words_to_pack;
  if (warp_id >= total_words) return;

  const int m = (int)(warp_id / words_to_pack);
  const int w = (int)(warp_id - (int64_t)m * words_to_pack);
  const int k = w * 32 + lane;
  float value = 0.0f;
  if (m < M && k < K) value = input[(int64_t)m * K + k];
  const uint32_t p_word = __ballot_sync(0xffffffffu, value > 0.0f);
  const uint32_t n_word = __ballot_sync(0xffffffffu, value < 0.0f);

  if (lane == 0) {
    const int KT = KW / BKW;
    const int64_t block = (int64_t)(m >> 7) * KT + (w >> 4);
    const int64_t offset =
        block * FRAG_A_BLOCK + frag_off_A(m & 127, w & 15);
    p_frag[offset] = p_word;
    n_frag[offset] = n_word;
    if (write_plain) {
      p_plain[(int64_t)m * KW + w] = p_word;
      n_plain[(int64_t)m * KW + w] = n_word;
    }
  }
}

// Producer-oriented pack: one CTA owns an M16xK256 activation subtile, writes
// both fragment planes, and reduces its exact occupancy while the values are
// still in registers.  This avoids rescanning P/N to build the fine hierarchy.
__global__ void pack_a2_hierarchy_kernel(
    const float* __restrict__ input,
    uint32_t* __restrict__ p_frag,
    uint32_t* __restrict__ n_frag,
    uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ positive_fine_flags,
    uint8_t* __restrict__ negative_fine_flags,
    int M, int K, int KT) {
  const int global_m16 = blockIdx.y;
  const int global_k256 = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int fine_k_tiles = KT * 2;
  __shared__ uint32_t warp_positive[8];
  __shared__ uint32_t warp_negative[8];
  uint32_t any_positive = 0;
  uint32_t any_negative = 0;

  // Eight warps jointly cover the 128 packed words in this fine subtile.
#pragma unroll
  for (int iteration = 0; iteration < 16; ++iteration) {
    const int item = warp + iteration * 8;
    const int row = global_m16 * 16 + item / 8;
    const int word = global_k256 * 8 + item % 8;
    const int k = word * 32 + lane;
    float value = 0.0f;
    if (row < M && k < K) value = input[(int64_t)row * K + k];
    const uint32_t positive = __ballot_sync(0xffffffffu, value > 0.0f);
    const uint32_t negative = __ballot_sync(0xffffffffu, value < 0.0f);
    any_positive |= positive;
    any_negative |= negative;
    if (lane == 0 && row < M) {
      const int mb = row >> 7;
      const int kt = word >> 4;
      const int64_t block = (int64_t)mb * KT + kt;
      const int64_t offset =
          block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
      p_frag[offset] = positive;
      n_frag[offset] = negative;
    }
  }
  if (lane == 0) {
    warp_positive[warp] = any_positive;
    warp_negative[warp] = any_negative;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t tile_positive = 0;
    uint32_t tile_negative = 0;
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      tile_positive |= warp_positive[index];
      tile_negative |= warp_negative[index];
    }
    const int64_t flag_index =
        (int64_t)global_m16 * fine_k_tiles + global_k256;
    positive_fine_flags[flag_index] = tile_positive != 0;
    negative_fine_flags[flag_index] = tile_negative != 0;
    fine_flags[flag_index] = (tile_positive | tile_negative) != 0;
  }
}

// S9 reference scheduler. One CTA owns one M16 row group and walks all K256
// tiles, so its packed 2-bit TagWord needs no atomics or auxiliary finalize.
__global__ void s9_density_schedule_kernel(
    uint32_t* __restrict__ positive, uint32_t* __restrict__ negative,
    uint8_t* __restrict__ positive_fine_flags,
    uint8_t* __restrict__ negative_fine_flags,
    uint8_t* __restrict__ fine_flags,
    uint32_t* __restrict__ density_tags, __half* __restrict__ voltage,
    int8_t* __restrict__ tracer, int rows, int columns, int KW,
    int logical_k256_tiles, int storage_k256_tiles, int output_layout,
    int heads, int tokens, int head_dim, int binary_count) {
  const int fine_row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int logical_m16_tiles = (rows + 15) / 16;
  __shared__ int warp_positive[4];
  __shared__ int warp_negative[4];
  __shared__ int selected_tag;
  uint32_t tag_word = 0;

  if (fine_row >= logical_m16_tiles) {
    if (tid == 0) {
      density_tags[fine_row] = 0;
      for (int k256 = 0; k256 < storage_k256_tiles; ++k256) {
        const int64_t flag_index =
            (int64_t)fine_row * storage_k256_tiles + k256;
        positive_fine_flags[flag_index] = 0;
        negative_fine_flags[flag_index] = 0;
        fine_flags[flag_index] = 0;
      }
    }
    return;
  }

  const int KT = KW / BKW;
  for (int k256 = 0; k256 < logical_k256_tiles; ++k256) {
    const int row_in_tile = tid >> 3;
    const int word_in_tile = tid & 7;
    const int row = fine_row * 16 + row_in_tile;
    const int word = k256 * 8 + word_in_tile;
    const int mb = row >> 7;
    const int kt = word >> 4;
    const int64_t block = (int64_t)mb * KT + kt;
    const int64_t offset =
        block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
    const uint32_t p_word = positive[offset];
    const uint32_t n_word = negative[offset];
    int p_count = __popc(p_word);
    int n_count = __popc(n_word);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      p_count += __shfl_down_sync(0xffffffffu, p_count, delta);
      n_count += __shfl_down_sync(0xffffffffu, n_count, delta);
    }
    if (lane == 0) {
      warp_positive[warp] = p_count;
      warp_negative[warp] = n_count;
    }
    __syncthreads();
    if (tid == 0) {
      int total_positive = 0;
      int total_negative = 0;
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        total_positive += warp_positive[index];
        total_negative += warp_negative[index];
      }
      const int nonzero = total_positive + total_negative;
      selected_tag =
          nonzero == 0
              ? 0
              : (nonzero < binary_count
                     ? (total_positive >= total_negative ? 1 : 2)
                     : 3);
      tag_word |= static_cast<uint32_t>(selected_tag) << (2 * k256);
      const int64_t flag_index =
          (int64_t)fine_row * storage_k256_tiles + k256;
      positive_fine_flags[flag_index] = (selected_tag & 1) != 0;
      negative_fine_flags[flag_index] = (selected_tag & 2) != 0;
      fine_flags[flag_index] = selected_tag != 0;
    }
    __syncthreads();

    uint32_t rollback_word = 0;
    int rollback_code = 0;
    if (selected_tag == 1) {
      rollback_word = n_word;
      rollback_code = -1;
      negative[offset] = 0;
    } else if (selected_tag == 2) {
      rollback_word = p_word;
      rollback_code = 1;
      positive[offset] = 0;
    }
    while (rollback_word != 0) {
      const int bit = __ffs(rollback_word) - 1;
      rollback_word &= rollback_word - 1;
      const int column = word * 32 + bit;
      if (row >= rows || column >= columns) continue;
      int64_t state_index;
      if (output_layout == 1) {
        const int batch = row / tokens;
        const int token = row - batch * tokens;
        const int head = column / head_dim;
        const int dimension = column - head * head_dim;
        state_index = (((int64_t)batch * heads + head) * tokens + token) *
                          head_dim +
                      dimension;
      } else {
        state_index = (int64_t)row * columns + column;
      }
      if (voltage != nullptr) {
        voltage[state_index] =
            __hadd(voltage[state_index], __int2half_rn(rollback_code));
      }
      tracer[state_index] =
          static_cast<int8_t>(static_cast<int>(tracer[state_index]) -
                              rollback_code);
    }
    __syncthreads();
  }

  if (tid == 0) {
    density_tags[fine_row] = tag_word;
    for (int k256 = logical_k256_tiles; k256 < storage_k256_tiles; ++k256) {
      const int64_t flag_index =
          (int64_t)fine_row * storage_k256_tiles + k256;
      positive_fine_flags[flag_index] = 0;
      negative_fine_flags[flag_index] = 0;
      fine_flags[flag_index] = 0;
    }
  }
}

constexpr int kS9MaxRollbackLayers = 12;

struct S9RollbackBatchParams {
  const uint32_t* positive[kS9MaxRollbackLayers];
  const uint32_t* negative[kS9MaxRollbackLayers];
  const uint8_t* tags[kS9MaxRollbackLayers];
  __half* voltage[kS9MaxRollbackLayers];
  int8_t* tracer[kS9MaxRollbackLayers];
};

// Rollback does not feed any later layer in the same timestep.  Deferring all
// FC1 rollbacks to one launch removes the rollback control path from each FC2
// Tensor Core kernel while preserving the state observed by the next timestep.
__global__ void s9_rollback_batch_kernel(S9RollbackBatchParams params,
                                         int rows, int columns, int KW,
                                         int k256_tiles,
                                         bool retained_only_commit) {
  const int layer = blockIdx.y;
  const int tid = threadIdx.x;
  const int local_m16 = tid >> 7;
  const int item = tid & 127;
  const int global_m16 = blockIdx.x * 2 + local_m16;
  const int row = global_m16 * 16 + (item >> 3);
  const int word_in_k256 = item & 7;
  const int KT = KW / BKW;
  if (row >= rows) return;

#pragma unroll
  for (int k256 = 0; k256 < 12; ++k256) {
    if (k256 >= k256_tiles) break;
    const uint8_t tag =
        params.tags[layer][global_m16 * k256_tiles + k256] & 3u;
    if (retained_only_commit ? tag == 0 : (tag != 1 && tag != 2)) continue;
    const int word = k256 * 8 + word_in_k256;
    const int64_t block = (int64_t)(row >> 7) * KT + (word >> 4);
    const int64_t offset =
        block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
    uint32_t state_words[2];
    int state_codes[2];
    if (retained_only_commit) {
      state_words[0] = (tag & 1) != 0 ? params.positive[layer][offset] : 0u;
      state_words[1] = (tag & 2) != 0 ? params.negative[layer][offset] : 0u;
      state_codes[0] = 1;
      state_codes[1] = -1;
    } else {
      state_words[0] = tag == 1 ? params.negative[layer][offset]
                                : params.positive[layer][offset];
      state_words[1] = 0u;
      state_codes[0] = tag == 1 ? -1 : 1;
      state_codes[1] = 0;
    }
#pragma unroll
    for (int state_plane = 0; state_plane < 2; ++state_plane) {
      uint32_t state_word = state_words[state_plane];
      const int state_code = state_codes[state_plane];
      while (state_word != 0) {
        const int bit = __ffs(state_word) - 1;
        state_word &= state_word - 1;
        const int column = word * 32 + bit;
        if (column >= columns) continue;
        const int64_t state_index = (int64_t)row * columns + column;
        if (retained_only_commit) {
          params.voltage[layer][state_index] = __hsub(
              params.voltage[layer][state_index], __int2half_rn(state_code));
          params.tracer[layer][state_index] = static_cast<int8_t>(
              static_cast<int>(params.tracer[layer][state_index]) +
              state_code);
        } else {
          params.voltage[layer][state_index] = __hadd(
              params.voltage[layer][state_index], __int2half_rn(state_code));
          params.tracer[layer][state_index] = static_cast<int8_t>(
              static_cast<int>(params.tracer[layer][state_index]) -
              state_code);
        }
      }
    }
  }
}

__global__ void compact_fine_hierarchy_kernel(
    const uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ coarse_flags,
    int* __restrict__ tile_list,
    int* __restrict__ tile_count,
    int MB, int KT) {
  const int mb = blockIdx.x * blockDim.x + threadIdx.x;
  if (mb >= MB) return;
  int count = 0;
  for (int kt = 0; kt < KT; ++kt) {
    uint8_t active = 0;
#pragma unroll
    for (int m16 = 0; m16 < 8; ++m16) {
      active |= fine_flags[(int64_t)(mb * 8 + m16) * (KT * 2) + kt * 2];
      active |= fine_flags[(int64_t)(mb * 8 + m16) * (KT * 2) + kt * 2 + 1];
    }
    coarse_flags[(int64_t)mb * KT + kt] = active;
    if (active) tile_list[(int64_t)mb * KT + count++] = kt;
  }
  tile_count[mb] = count;
}

template <int CTA_ROWS, int CTA_COLS = 64>
struct Wna2FusedGeometry {
  static_assert(
      CTA_ROWS == 16 || CTA_ROWS == 32 || CTA_ROWS == 64 || CTA_ROWS == BM,
      "WnA2 fused geometry only supports M16, M32, M64 or M128 CTAs");
  static_assert(CTA_COLS == 32 || CTA_COLS == 64 || CTA_COLS == 128 ||
                    CTA_COLS == 256,
                "WnA2 fused geometry supports N32, N64, N128 or N256 CTAs");
  static constexpr int BN = CTA_COLS;
  // M16/M32 fold the warp grid to 1x8/2x4 so every CTA keeps eight warps.
  static constexpr int WM = CTA_ROWS == 16 ? 1 : (CTA_ROWS == 32 ? 2 : 4);
  static constexpr int WN =
      CTA_ROWS == 16 ? 8 : (CTA_ROWS == 32 ? (CTA_COLS == 256 ? 8 : 4) : 2);
  static constexpr int MT = CTA_ROWS / (WM * 16);
  static constexpr int NT = BN / (WN * 8);
  static constexpr int M16 = CTA_ROWS / 16;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int A_WORDS = CTA_ROWS * BKW;
  static constexpr int W_WORDS = CTA_COLS * BKW;
};

// K-tile pipeline depth. Two stages overlap the next tile's global->shared
// copies with the current tile's BMMA work — a measured win only on the
// plain dense consumers (build-flip 2026-07-25: dense pool 300.8 -> 257.7
// us/step). Every fused-epilogue variant stays single-stage: the M64 forms
// drop residency 2->1 (the 2026-07-24 cp.async negative), and the M32 FUSE
// form regressed +23 us/step in per-kernel attribution even though its 96KB
// nominally fits — its value buffer + staged tiles leave no smem headroom.
constexpr int wna2_stage_count(int sparsity, bool fuse_stbif, bool fuse_qkv,
                               int cta_rows) {
  (void)cta_rows;
  return (sparsity == kSparsityDense && !fuse_qkv && !fuse_stbif) ? 2 : 1;
}

// One launch computes every two's-complement weight plane against both
// activation planes. A single K512 tile stages P/N and all W planes once,
// then combines signed W4 or W5 in registers before the scaled FP32 epilogue.
// Logical M16 and K256 tails are predicated even though storage remains padded
// to the fragment-major M128/K512 layout used by the legacy kernel.
__device__ __forceinline__ int update_stbif_a2(
    float input_delta, float* __restrict__ voltage,
    float* __restrict__ tracer, int64_t index, float threshold,
    bool initialize_state) {
  const float old_voltage = initialize_state ? 0.5f : voltage[index];
  const float old_tracer = initialize_state ? 0.0f : tracer[index];
  const float accumulated = old_voltage + input_delta / threshold;
  int code = 0;
  if (accumulated >= 1.0f && old_tracer < 2.0f) {
    code = 1;
  } else if (accumulated < 0.0f && old_tracer > 0.0f) {
    code = -1;
  }
  voltage[index] = accumulated - static_cast<float>(code);
  tracer[index] = old_tracer + static_cast<float>(code);
  return code;
}

struct QKVSTBIFParams {
  void* voltage;
  int8_t* tracer;
  int8_t* codes;
  int8_t* cumulative;
  uint8_t* cumulative_qk_s4;
  uint8_t* cumulative_v_s4_t;
  int heads;
  int tokens;
  int padded_tokens;
  float q_threshold;
  float k_threshold;
  float v_threshold;
  __half q_inverse_threshold;
  __half k_inverse_threshold;
  __half v_inverse_threshold;
  int q_max;
  int k_max;
  int v_max;
  int q_min;
  int k_min;
  int v_min;
  float q_initial;
  float k_initial;
  float v_initial;
  bool initialize_state;
  bool emit_aux;
};

// Explicit PTX makes the 8-byte access contract independent of C++ union
// lifetime and strict-aliasing rules.  The wrapper validates alignment before
// either helper can be reached.
__device__ __forceinline__ uint64_t qkv_s10_load_voltage64(
    const void* address) {
  uint64_t bits;
  asm volatile("ld.global.u64 %0, [%1];" : "=l"(bits) : "l"(address));
  return bits;
}

__device__ __forceinline__ void qkv_s10_store_voltage64(
    void* address, uint64_t bits) {
  asm volatile("st.global.u64 [%0], %1;" : : "l"(address), "l"(bits));
}

struct S10Half4 {
  __half2 low;
  __half2 high;
};

__device__ __forceinline__ S10Half4 s10_unpack_half4(uint64_t bits) {
  return {
      __halves2half2(
          __ushort_as_half(static_cast<uint16_t>(bits)),
          __ushort_as_half(static_cast<uint16_t>(bits >> 16))),
      __halves2half2(
          __ushort_as_half(static_cast<uint16_t>(bits >> 32)),
          __ushort_as_half(static_cast<uint16_t>(bits >> 48))),
  };
}

__device__ __forceinline__ uint64_t s10_pack_half4(
    __half2 low, __half2 high) {
  return static_cast<uint64_t>(__half_as_ushort(__low2half(low))) |
      (static_cast<uint64_t>(__half_as_ushort(__high2half(low))) << 16) |
      (static_cast<uint64_t>(__half_as_ushort(__low2half(high))) << 32) |
      (static_cast<uint64_t>(__half_as_ushort(__high2half(high))) << 48);
}

// S10.7 keeps the BMMA mainloop and its native M16xN8 accumulator mapping
// unchanged.  After the final BMMA, four adjacent lanes exchange their two
// N8 half2 values so each lane owns four contiguous channels.  This is the
// only ownership conversion: state/residual/neuron work consumes the returned
// half4 directly and never materializes an FP16 transpose tile in shared.
__device__ __forceinline__ uint64_t s107_reorder_row_half4(
    uint32_t n8_low, uint32_t n8_high) {
  const int lane = threadIdx.x & 31;
  const int lane_in_group = lane & 3;
  const int source0 = (lane & ~3) + ((lane_in_group & 1) << 1);
  const uint32_t low0 = __shfl_sync(0xffffffffu, n8_low, source0);
  const uint32_t low1 = __shfl_sync(0xffffffffu, n8_low, source0 + 1);
  const uint32_t high0 = __shfl_sync(0xffffffffu, n8_high, source0);
  const uint32_t high1 = __shfl_sync(0xffffffffu, n8_high, source0 + 1);
  const uint32_t first = lane_in_group < 2 ? low0 : high0;
  const uint32_t second = lane_in_group < 2 ? low1 : high1;
  return static_cast<uint64_t>(first) |
      (static_cast<uint64_t>(second) << 32);
}

// S11 permits a fixed bit-reversed lane/channel ownership.  Lane order is
// [N0, N8, N4, N12], but the four half4 accesses still cover one aligned
// 32-byte channel interval.  Pair exchange is therefore sufficient and cuts
// the ownership conversion from four source-lane gathers to two XOR shuffles.
__device__ __forceinline__ int s11_owner_slot() {
  const int lane_in_group = threadIdx.x & 3;
  return ((lane_in_group & 1) << 1) | ((lane_in_group & 2) >> 1);
}

__device__ __forceinline__ uint64_t s11_reorder_row_half4(
    uint32_t n8_low, uint32_t n8_high) {
  const int lane_in_group = threadIdx.x & 3;
  const uint32_t peer_low =
      __shfl_xor_sync(0xffffffffu, n8_low, 1, 4);
  const uint32_t peer_high =
      __shfl_xor_sync(0xffffffffu, n8_high, 1, 4);
  const uint32_t first =
      (lane_in_group & 1) == 0 ? n8_low : peer_high;
  const uint32_t second =
      (lane_in_group & 1) == 0 ? peer_low : n8_high;
  return static_cast<uint64_t>(first) |
      (static_cast<uint64_t>(second) << 32);
}

struct S107PackedNibble {
  uint16_t positive;
  uint16_t negative;
};

__device__ __forceinline__ uint32_t s11_predicate_nibble(
    uint32_t predicate_bytes) {
  // The ST-BIF helper already returns 0xff/0x00 predicate bytes.  Compress
  // their low bits with one packed dot product instead of comparing four
  // signed code bytes again in the packer.
  return __dp4a(predicate_bytes & 0x01010101u, 0x08040201u, 0u);
}

__device__ __forceinline__ S107PackedNibble s11_pack_predicates4(
    uint32_t positive_bytes, uint32_t negative_bytes) {
  const int slot = s11_owner_slot();
  const uint32_t positive = s11_predicate_nibble(positive_bytes);
  const uint32_t negative = s11_predicate_nibble(negative_bytes);
  uint32_t packed =
      (positive << (4 * slot)) | (negative << (16 + 4 * slot));
  packed |= __shfl_down_sync(0xffffffffu, packed, 2, 4);
  packed |= __shfl_down_sync(0xffffffffu, packed, 1, 4);
  return {static_cast<uint16_t>(packed),
          static_cast<uint16_t>(packed >> 16)};
}

// Each new owner produces four signed INT8 codes.  Four lanes cover one
// contiguous N16 row fragment, so a width-4 register reduction creates the
// exact low/high half of the existing PackedA2 uint32 word without a shared
// code buffer or a CTA-wide handoff.
__device__ __forceinline__ S107PackedNibble s107_pack_code4(
    uint32_t codes) {
  const int lane_in_group = threadIdx.x & 3;
  uint32_t positive = 0;
  uint32_t negative = 0;
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int8_t code = static_cast<int8_t>(codes >> (item * 8));
    positive |= static_cast<uint32_t>(code > 0) << item;
    negative |= static_cast<uint32_t>(code < 0) << item;
  }
  positive <<= 4 * lane_in_group;
  negative <<= 4 * lane_in_group;
  positive |= __shfl_down_sync(0xffffffffu, positive, 2, 4);
  positive |= __shfl_down_sync(0xffffffffu, positive, 1, 4);
  negative |= __shfl_down_sync(0xffffffffu, negative, 2, 4);
  negative |= __shfl_down_sync(0xffffffffu, negative, 1, 4);
  return {static_cast<uint16_t>(positive),
          static_cast<uint16_t>(negative)};
}

__device__ __forceinline__ void s107_store_packed_a2_half(
    uint32_t* output_positive, uint32_t* output_negative,
    int coarse_k_tiles, int row, int word, int half,
    S107PackedNibble packed) {
  const int64_t block =
      static_cast<int64_t>(row >> 7) * coarse_k_tiles + (word >> 4);
  const int64_t offset =
      block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
  reinterpret_cast<uint16_t*>(output_positive + offset)[half] =
      packed.positive;
  reinterpret_cast<uint16_t*>(output_negative + offset)[half] =
      packed.negative;
}

// S7.5.3 reuses the ordinary S7.5 FP16 transpose tile and consumes it with
// the canonical S7 endpoint recurrence.  Keeping the state/output pointers in
// one aggregate lets projection and FC2 share the same linear specialization.
struct DyHTEndpointSTBIFParams {
  const __half* residual;
  __half* residual_output;
  const __half* scale_over_threshold;
  const __half* endpoint_bias;
  __half* cumulative_input;
  int8_t* tracer;
  uint32_t* output_positive;
  uint32_t* output_negative;
  int coarse_k_tiles;
  int qmin;
  int qmax;
  bool initialize_state;
};

template <int WEIGHT_BITS, int SPARSITY, int CTA_ROWS,
          bool FUSE_STBIF = false, bool FUSE_QKV_STBIF = false,
          bool STBIF_TRACER_INT8 = false,
          bool STBIF_FP16_TRANSPOSE = false,
          bool LINEAR_FP16 = false,
          bool LINEAR_FP16_TRANSPOSE = false,
          int FC1_STATE_MODE = 0,
          bool DUAL_A2_ACCUM = false,
          int FIXED_K_TILES = 0,
          bool K256_PIPELINE = false,
          bool S8_SEGMENT_PACK = false,
          bool S81_K64_FLAGS = false,
          bool K256_ZERO_SKIP = false,
          bool S8_ROW_SLAB_PACK = false,
          int ACTIVATION_MODE = 0,
          bool S9_FC1_SCHEDULE = false,
          int CTA_COLS = 64,
          bool S9_ROLLBACK = true,
          bool S9_NEXT_FC1_ROLLBACK = false,
          bool S9_DEFER_STATE_COMMIT = false,
          bool S9_LAZY_RETAINED_COMMIT = false,
          bool S83_ROW_SLAB_PACK = false,
          bool S74_PADDED_TRANSPOSE_ALIAS = false,
          bool S74_FC2_WEIGHT_3_STAGE = false,
          bool S74_QKV_TRANSPOSE_3CTA = false,
          bool S75_REUSE_A_W4_PLANES = false,
          bool FUSE_DYHT_ENDPOINT_STBIF = false,
          int QKV_S10_STATE_MODE = 0,
          bool S10_PACKED_STBIF = false,
          int ENDPOINT_S10_STATE_MODE = 0,
          bool FC1_TAIL_ZERO_FAST = false,
          int S101_FIXED_NPAD = 0,
          bool S101_ENDPOINT_PADDING_FAST = false,
          int S106_FLAGS = 0,
          int S106_FC1_PREFETCH_MODE = 0>
__global__ void __launch_bounds__(
    Wna2FusedGeometry<CTA_ROWS, CTA_COLS>::THREADS,
    (CTA_ROWS == 32 && CTA_COLS == 256)
        ? 1
        : ((((S106_FLAGS & kS121Fc2PositiveAReuse) != 0) &&
            CTA_COLS == 32)
               ? 3
               : ((S75_REUSE_A_W4_PLANES && FUSE_STBIF)
               ? 3
               : (K256_PIPELINE &&
     ((FIXED_K_TILES == 2 &&
       (!LINEAR_FP16_TRANSPOSE || S74_QKV_TRANSPOSE_3CTA)) ||
      ACTIVATION_MODE == 3))
        ? 3
        : 2))) wna2_fused_linear_kernel(
    const uint32_t* __restrict__ p_frag,
    const uint32_t* __restrict__ n_frag,
    const uint32_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M, int N, int Npad, int K, int KW, float activation_scale,
    const int* __restrict__ tile_list,
    const int* __restrict__ tile_count,
    const uint8_t* __restrict__ fine_flags,
    const uint8_t* __restrict__ positive_fine_flags,
    const uint8_t* __restrict__ negative_fine_flags,
    int max_tiles, bool has_bias, float* __restrict__ voltage,
    void* __restrict__ tracer, uint32_t* __restrict__ output_positive,
    uint32_t* __restrict__ output_negative,
    int* __restrict__ output_s8_segment_counts,
    uint32_t* __restrict__ output_s8_segment_entries,
    uint32_t* __restrict__ output_s8_row_headers,
    uint32_t* __restrict__ output_s8_row_entries,
    uint8_t* __restrict__ output_s81_k64_flags,
    float stbif_threshold,
    bool initialize_state, QKVSTBIFParams qkv_stbif,
    uint32_t* __restrict__ output_s9_block_state,
    uint8_t* __restrict__ output_s9_density_tags,
    const uint8_t* __restrict__ previous_s9_density_tags,
    uint32_t* __restrict__ output_s83_row_headers = nullptr,
    int16_t* __restrict__ output_s83_row_k_indices = nullptr,
    uint64_t* __restrict__ output_s83_row_masks = nullptr,
    uint32_t* __restrict__ output_s81_int4_fragments = nullptr,
    DyHTEndpointSTBIFParams endpoint_stbif = {}) {
  using G = Wna2FusedGeometry<CTA_ROWS, CTA_COLS>;
  constexpr int kThreads = G::THREADS;
  constexpr int kActivationWords = 2 * G::A_WORDS;
  static_assert(WEIGHT_BITS == 4 || WEIGHT_BITS == 5,
                "only signed W4/W5 linear is supported");
  static_assert(ACTIVATION_MODE >= -1 && ACTIVATION_MODE <= 7,
                "activation mode must be -1 (negative), 0 (A2), 1 "
                "(positive), 2 (tagged A2), 3 (tagged binary), or 4 "
                "(consumer-local schedule), 6 (partial-count schedule), or 7 "
                "(direct byte tags)");
  static_assert(ACTIVATION_MODE == 0 || K256_PIPELINE,
                "single-plane W4A1 is implemented by the K256 pipeline");
  constexpr bool kS12Fc1PositiveOnly =
      (S106_FLAGS & kS12Fc1T1PositiveOnly) != 0;
  constexpr bool kS12Fc2W4A1 = (S106_FLAGS & kS12Fc2T1W4A1) != 0;
  constexpr bool kS121PositiveAReuse =
      (S106_FLAGS & kS121Fc2PositiveAReuse) != 0;
  static_assert(!FUSE_STBIF ||
                    (WEIGHT_BITS == kW4Planes &&
                     SPARSITY == kSparsityDense &&
                     (CTA_ROWS == 64 || CTA_ROWS == 32 ||
                      (S9_FC1_SCHEDULE && CTA_ROWS == 16 &&
                       (CTA_COLS == 128 || CTA_COLS == 256)))),
                "the fused ST-BIF epilogue supports dense W4 M64/M32 only");
  static_assert(!FUSE_QKV_STBIF ||
                    (WEIGHT_BITS == kW4Planes &&
                     SPARSITY == kSparsityDense &&
                     (CTA_ROWS == 64 || CTA_ROWS == 32)),
                "the fused QKV ST-BIF epilogue supports dense W4 M64/M32");
  static_assert(static_cast<int>(FUSE_STBIF) +
                        static_cast<int>(FUSE_QKV_STBIF) +
                        static_cast<int>(FUSE_DYHT_ENDPOINT_STBIF) <=
                    1,
                "only one fused epilogue may be selected");
  static_assert(
      !FUSE_DYHT_ENDPOINT_STBIF ||
          (WEIGHT_BITS == kW4Planes && SPARSITY == kSparsityDense &&
           ((CTA_ROWS == 32 &&
             (CTA_COLS == 64 ||
              (CTA_COLS == 32 && kS121PositiveAReuse))) ||
            (CTA_ROWS == 64 && CTA_COLS == 32)) && LINEAR_FP16 &&
           LINEAR_FP16_TRANSPOSE && (DUAL_A2_ACCUM || kS12Fc2W4A1) &&
           K256_PIPELINE &&
           (FIXED_K_TILES == 2 || FIXED_K_TILES == 6) &&
           S74_PADDED_TRANSPOSE_ALIAS && S75_REUSE_A_W4_PLANES),
      "S7.5.3 endpoint fusion requires the mature M32xN64 FP16 S7.5 path");
  static_assert(!STBIF_FP16_TRANSPOSE ||
                    (FUSE_STBIF && STBIF_TRACER_INT8 &&
                     (CTA_ROWS == 32 ||
                      (CTA_ROWS == 64 && CTA_COLS == 32) ||
                      (S9_FC1_SCHEDULE && CTA_ROWS == 16 &&
                       (CTA_COLS == 128 || CTA_COLS == 256)))),
                "FP16 ST-BIF requires a supported INT8-tracer FC1 tile");
  static_assert(!LINEAR_FP16 ||
                    (!FUSE_STBIF && SPARSITY == kSparsityDense),
                "FP16 linear output is supported by dense ordinary/QKV paths");
  static_assert(!LINEAR_FP16_TRANSPOSE || LINEAR_FP16,
                "FP16 linear transpose requires the FP16 epilogue");
  static_assert(!(FUSE_QKV_STBIF && LINEAR_FP16) ||
                    LINEAR_FP16_TRANSPOSE,
                "FP16 fused QKV requires the shared transpose epilogue");
  static_assert(
      FC1_STATE_MODE >= 0 && FC1_STATE_MODE <= 2,
      "FC1 state mode must be 0 (runtime), 1 (initialize), or 2 (prefetch)");
  static_assert(QKV_S10_STATE_MODE >= 0 && QKV_S10_STATE_MODE <= 4,
                "QKV S10 mode must be 0 (legacy), 1/3 (init), or 2/4 "
                "(steady), with modes 3/4 producing signed INT4 state");
  static_assert(
      ENDPOINT_S10_STATE_MODE >= 0 && ENDPOINT_S10_STATE_MODE <= 2,
      "endpoint S10 mode must be 0 (legacy), 1 (init), or 2 (steady)");
  static_assert((S106_FLAGS & ~kS111AllFlags) == 0,
                "S10.6 through S11.1 use only the declared tail bits");
  constexpr bool kS107RegisterOwner = (S106_FLAGS & 512) != 0;
  constexpr bool kS11PermutedOwner = (S106_FLAGS & 1024) != 0;
  constexpr bool kS11SpecialOwner = (S106_FLAGS & 2048) != 0;
  constexpr bool kS11QKVOwner = (S106_FLAGS & 4096) != 0;
  constexpr bool kS111PlaneSeed =
      (S106_FLAGS & kS111Fc2PlaneSeed) != 0;
  constexpr bool kS111Fc1InitStore =
      (S106_FLAGS & kS111Fc1InitVectorStore) != 0 &&
      FC1_STATE_MODE == 1 && !S10_PACKED_STBIF;
  constexpr bool kS111Fc1VoltagePrefetch =
      (S106_FLAGS & kS111Fc1LateVoltage) != 0 && FC1_STATE_MODE == 2 &&
      kS107RegisterOwner;
  constexpr bool kS111QKVScratch =
      (S106_FLAGS & kS111QKVWordScratch) != 0 &&
      QKV_S10_STATE_MODE >= 3 && !kS11QKVOwner;
  constexpr bool kS111EndpointFP16 =
      (S106_FLAGS & kS111EndpointHalf2) != 0 && FIXED_K_TILES == 2;
  constexpr bool kS111UseAddress32 = (S106_FLAGS & kS111Address32) != 0;
  static_assert(!kS11PermutedOwner || kS107RegisterOwner,
                "S11 permutation requires the register-owner epilogue");
  static_assert(!kS11QKVOwner ||
                    (kS11PermutedOwner && FUSE_QKV_STBIF &&
                     QKV_S10_STATE_MODE >= 3),
                "S11 QKV owner requires the INT4 Q/K/V consumer path");
  static_assert(!kS111PlaneSeed || S75_REUSE_A_W4_PLANES,
                "S11.1 plane seeding requires four-plane A-fragment reuse");
  static_assert(!kS111Fc1InitStore ||
                    (FUSE_STBIF && STBIF_FP16_TRANSPOSE),
                "S11.1 init vector store requires the shared FC1 init path");
  static_assert(!kS111Fc1VoltagePrefetch ||
                    (FUSE_STBIF && STBIF_FP16_TRANSPOSE),
                "S11.1 voltage prefetch requires the direct FC1 steady path");
  static_assert(!kS111QKVScratch ||
                    (FUSE_QKV_STBIF && QKV_S10_STATE_MODE >= 3 &&
                     !kS11QKVOwner),
                "S11.1 QKV scratch requires the mature shared QKV path");
  static_assert(!kS111EndpointFP16 ||
                    (FUSE_DYHT_ENDPOINT_STBIF && kS107RegisterOwner),
                "S11.1 half2 endpoint is restricted to projection");
  static_assert(!kS111UseAddress32 || FIXED_K_TILES != 0,
                "S11.1 32-bit addressing requires fixed K specialization");
  static_assert(!kS12Fc1PositiveOnly ||
                    (FUSE_STBIF && FC1_STATE_MODE == 1 &&
                     STBIF_TRACER_INT8 && STBIF_FP16_TRANSPOSE &&
                     !kS107RegisterOwner),
                "S12 positive-only FC1 is restricted to the T1 init cubin");
  static_assert(!kS12Fc2W4A1 ||
                    (FUSE_DYHT_ENDPOINT_STBIF && FIXED_K_TILES == 6 &&
                     ACTIVATION_MODE == 1 && !DUAL_A2_ACCUM),
                "S12 W4A1 FC2 is restricted to the T1 K3072 endpoint cubin");
  static_assert(!(kS12Fc1PositiveOnly && kS12Fc2W4A1),
                "S12 producer and consumer bits belong to separate cubins");
  static_assert(
      !kS121PositiveAReuse ||
          (WEIGHT_BITS == kW4Planes && SPARSITY == kSparsityDense &&
           CTA_ROWS == 32 && (CTA_COLS == 32 || CTA_COLS == 64) &&
           ACTIVATION_MODE == 1 && !DUAL_A2_ACCUM && FIXED_K_TILES == 6 &&
           K256_PIPELINE && S75_REUSE_A_W4_PLANES &&
           (FUSE_DYHT_ENDPOINT_STBIF ||
            (!FUSE_STBIF && !FUSE_QKV_STBIF && LINEAR_FP16 &&
             !LINEAR_FP16_TRANSPOSE))),
      "S12.1 positive-A reuse requires a T1 K3072 W4A1 FC2 cubin");
  static_assert(
      !kS107RegisterOwner ||
          (CTA_ROWS == 32 && CTA_COLS == 64 &&
           (FUSE_STBIF || FUSE_QKV_STBIF ||
            FUSE_DYHT_ENDPOINT_STBIF)),
      "S10.7 register ownership requires a fused M32N64 tail");
  static_assert(S106_FC1_PREFETCH_MODE >= 0 &&
                    S106_FC1_PREFETCH_MODE <= 2,
                "S10.6 FC1 prefetch must be FULL, CHUNKED, or LATE");
  static_assert(
      S101_FIXED_NPAD == 0 ||
          (FIXED_K_TILES != 0 && CTA_COLS == 64 &&
           (S101_FIXED_NPAD == 768 || S101_FIXED_NPAD == 2304 ||
            S101_FIXED_NPAD == 3072)),
      "S10.1 index specialization requires a fixed ViT-B Npad on N64 CTAs");
  static_assert(!S101_ENDPOINT_PADDING_FAST ||
                    (FUSE_DYHT_ENDPOINT_STBIF && CTA_ROWS == 32 &&
                     CTA_COLS == 64 && ENDPOINT_S10_STATE_MODE == 1),
                "S10.1 padding specialization requires endpoint init M32N64");
  static_assert(
      QKV_S10_STATE_MODE == 0 ||
          (FUSE_QKV_STBIF && LINEAR_FP16 && LINEAR_FP16_TRANSPOSE &&
           CTA_ROWS == 32 && CTA_COLS == 64),
      "QKV S10 specialization requires the fused M32xN64 FP16 QKV path");
  static_assert(
      ENDPOINT_S10_STATE_MODE == 0 || FUSE_DYHT_ENDPOINT_STBIF,
      "endpoint S10 specialization requires the fused endpoint path");
  static_assert(!FC1_TAIL_ZERO_FAST || FUSE_STBIF,
                "FC1 tail-zero specialization requires fused ST-BIF");
  static_assert(
      !S10_PACKED_STBIF ||
          ((FUSE_STBIF && STBIF_TRACER_INT8 && STBIF_FP16_TRANSPOSE &&
            !S9_FC1_SCHEDULE && !S8_SEGMENT_PACK && !S81_K64_FLAGS &&
            !S8_ROW_SLAB_PACK && !S83_ROW_SLAB_PACK) ||
           (FUSE_DYHT_ENDPOINT_STBIF && LINEAR_FP16)),
      "S10 packed ST-BIF requires the mature fused FC1 or endpoint path");
  static_assert(
      FC1_STATE_MODE == 0 ||
          (STBIF_FP16_TRANSPOSE && FUSE_STBIF && STBIF_TRACER_INT8 &&
           (CTA_ROWS == 32 ||
            (CTA_ROWS == 64 && CTA_COLS == 32) ||
            (S9_FC1_SCHEDULE && CTA_ROWS == 16 &&
             (CTA_COLS == 128 || CTA_COLS == 256)))),
      "specialized FC1 state modes require a supported FP16/INT8 tile");
  static_assert(!DUAL_A2_ACCUM ||
                    (WEIGHT_BITS == kW4Planes &&
                     SPARSITY == kSparsityDense &&
                     (CTA_ROWS == 16 || CTA_ROWS == 32 || CTA_ROWS == 64)),
                "dual A2 accumulators require a supported dense W4 tile");
  static_assert(FIXED_K_TILES == 0 ||
                    ((DUAL_A2_ACCUM || ACTIVATION_MODE != 0) &&
                     (FIXED_K_TILES == 2 || FIXED_K_TILES == 6)),
                "fixed K specialization supports K768 or K3072");
  static_assert(
      !K256_PIPELINE ||
          (WEIGHT_BITS == kW4Planes && SPARSITY == kSparsityDense &&
           (CTA_ROWS == 32 ||
            (CTA_ROWS == 64 && CTA_COLS == 32) ||
            (CTA_ROWS == 16 &&
             (ACTIVATION_MODE == 3 || ACTIVATION_MODE == 7))) &&
           (((ACTIVATION_MODE == 0 || ACTIVATION_MODE == 2 ||
              ACTIVATION_MODE == 4) &&
             DUAL_A2_ACCUM) ||
            ((ACTIVATION_MODE == -1 || ACTIVATION_MODE == 1 ||
              ACTIVATION_MODE == 3 || ACTIVATION_MODE == 6 ||
              ACTIVATION_MODE == 7) &&
             !DUAL_A2_ACCUM))),
      "K256 pipeline requires dense W4 M32 with either dual-P/N A2 or "
      "single-plane A1");
  static_assert(
      !S8_SEGMENT_PACK ||
          (FUSE_STBIF && STBIF_TRACER_INT8 && STBIF_FP16_TRANSPOSE &&
           CTA_ROWS == 32 && WEIGHT_BITS == kW4Planes),
      "S8 segment packing requires the M32 FP16/INT8 fused FC1 path");
  static_assert(
      !S81_K64_FLAGS ||
          (FUSE_STBIF && STBIF_TRACER_INT8 && STBIF_FP16_TRANSPOSE &&
           CTA_ROWS == 32 && WEIGHT_BITS == kW4Planes),
      "S8.1 K64 flags require the M32 FP16/INT8 fused FC1 path");
  static_assert(
      !S83_ROW_SLAB_PACK ||
          (FUSE_STBIF && STBIF_TRACER_INT8 && STBIF_FP16_TRANSPOSE &&
           CTA_ROWS == 32 && CTA_COLS == 64 &&
           WEIGHT_BITS == kW4Planes && !S8_SEGMENT_PACK &&
           !S81_K64_FLAGS && !S8_ROW_SLAB_PACK),
      "S8.3 M32 row-slab packing requires the M32xN64 FP16/INT8 fused "
      "FC1 path");
  static_assert(
      !S74_PADDED_TRANSPOSE_ALIAS ||
          (((CTA_ROWS == 32 &&
             (CTA_COLS == 64 ||
              (CTA_COLS == 32 && kS121PositiveAReuse))) ||
            ((FUSE_STBIF || FUSE_DYHT_ENDPOINT_STBIF) &&
             CTA_ROWS == 64 && CTA_COLS == 32)) &&
           (STBIF_FP16_TRANSPOSE || LINEAR_FP16_TRANSPOSE)),
      "S7.4 padded transpose alias requires a supported FP16 transpose");
  static_assert(
      !S74_FC2_WEIGHT_3_STAGE ||
          (K256_PIPELINE && WEIGHT_BITS == kW4Planes &&
           SPARSITY == kSparsityDense && CTA_ROWS == 32 &&
           CTA_COLS == 64 && DUAL_A2_ACCUM && FIXED_K_TILES == 6 &&
           ACTIVATION_MODE == 0 && !FUSE_STBIF && !FUSE_QKV_STBIF &&
           !LINEAR_FP16_TRANSPOSE),
      "S7.4 weight-only three-stage pipeline requires dense ViT-B FC2");
  static_assert(
      !S74_QKV_TRANSPOSE_3CTA ||
          (K256_PIPELINE && WEIGHT_BITS == kW4Planes &&
           SPARSITY == kSparsityDense && CTA_ROWS == 32 &&
           CTA_COLS == 64 && DUAL_A2_ACCUM && FIXED_K_TILES == 2 &&
           ACTIVATION_MODE == 0 && !FUSE_STBIF && !FUSE_QKV_STBIF &&
           LINEAR_FP16_TRANSPOSE && S74_PADDED_TRANSPOSE_ALIAS),
      "S7.4 QKV three-CTA transpose requires aliased K768 FP16 linear");
  static_assert(
      !S75_REUSE_A_W4_PLANES ||
          (WEIGHT_BITS == kW4Planes && SPARSITY == kSparsityDense &&
           ((CTA_ROWS == 32 && CTA_COLS == 64) ||
            (CTA_ROWS == 32 && CTA_COLS == 32 &&
             ((!FUSE_STBIF && !FUSE_QKV_STBIF &&
               !FUSE_DYHT_ENDPOINT_STBIF && !LINEAR_FP16_TRANSPOSE &&
               S101_FIXED_NPAD == 0) ||
              (FUSE_DYHT_ENDPOINT_STBIF && kS121PositiveAReuse))) ||
            ((FUSE_STBIF || FUSE_DYHT_ENDPOINT_STBIF) &&
             CTA_ROWS == 64 && CTA_COLS == 32)) &&
           ((DUAL_A2_ACCUM && ACTIVATION_MODE == 0) ||
            ((kS12Fc2W4A1 || kS121PositiveAReuse) && !DUAL_A2_ACCUM &&
             ACTIVATION_MODE == 1))),
      "S7.5 A-fragment reuse requires a supported dense W4A2 dual-P/N tile");
  static_assert(
      !K256_ZERO_SKIP ||
          (K256_PIPELINE && WEIGHT_BITS == kW4Planes &&
           SPARSITY == kSparsityDense && CTA_ROWS == 32 &&
           DUAL_A2_ACCUM && FIXED_K_TILES == 6 &&
           !FUSE_STBIF && !FUSE_QKV_STBIF),
      "S8.1 zero-tile skipping requires the S7.2 K256 pipeline");
  static_assert(
      !S9_FC1_SCHEDULE ||
          (FUSE_STBIF && STBIF_TRACER_INT8 && STBIF_FP16_TRANSPOSE &&
           ((CTA_ROWS == 32 &&
             (CTA_COLS == 64 || CTA_COLS == 256)) ||
            (CTA_ROWS == 16 &&
             (CTA_COLS == 128 || CTA_COLS == 256))) &&
           WEIGHT_BITS == kW4Planes &&
           !S8_SEGMENT_PACK && !S81_K64_FLAGS && !S8_ROW_SLAB_PACK &&
           !S83_ROW_SLAB_PACK),
      "S9 scheduling fusion requires the M32 FP16/INT8 FC1 producer");
  constexpr int kWeightWords = WEIGHT_BITS * G::W_WORDS;
  constexpr int kSharedWords = kActivationWords + kWeightWords;
  constexpr int kStages =
      K256_PIPELINE
          ? 2
          : wna2_stage_count(
                SPARSITY, FUSE_STBIF, FUSE_QKV_STBIF, CTA_ROWS);
  constexpr int kStageActivationWords =
      K256_PIPELINE
          ? ((ACTIVATION_MODE == 0 || ACTIVATION_MODE == 2 ||
              ACTIVATION_MODE == 4)
                 ? G::A_WORDS
                 : G::A_WORDS / 2)
          : kActivationWords;
  constexpr int kStageWeightWords =
      K256_PIPELINE ? WEIGHT_BITS * (G::W_WORDS / 2) : kWeightWords;
  constexpr int kActivationStages = kStages;
  constexpr int kWeightStages =
      S74_FC2_WEIGHT_3_STAGE ? 3 : kStages;
  constexpr int kStageStorageWords =
      kActivationStages * kStageActivationWords +
      kWeightStages * kStageWeightWords;
  constexpr int kTransposeStride =
      S74_PADDED_TRANSPOSE_ALIAS ? G::BN + 8 : G::BN;
  constexpr int kTransposeStorageWords =
      CTA_ROWS * kTransposeStride * static_cast<int>(sizeof(__half)) /
      static_cast<int>(sizeof(uint32_t));

  const int m_block = blockIdx.y;
  const int storage_m_block = (m_block * CTA_ROWS) / BM;
  const int storage_m16_base = ((m_block * CTA_ROWS) % BM) / 16;
  // S9's four N64 CTAs contributing to one K256 density block otherwise
  // reach the same global counter together. Interleave K256 groups in launch
  // order so independent counters absorb the atomics concurrently; logical
  // output coordinates and the M16xK256 policy remain unchanged.
  int n_block;
  if constexpr (QKV_S10_STATE_MODE != 0) {
    // S10 launches [head, row tile, Q/K/V route].  Flatten only for the
    // existing GEMM addressing; the neuron tail consumes x/z directly.
    n_block = static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.x) +
              static_cast<int>(blockIdx.x);
  } else if constexpr (FUSE_STBIF && STBIF_FP16_TRANSPOSE &&
                       FC1_STATE_MODE != 1 &&
                       ((CTA_ROWS == 32 && CTA_COLS == 64) ||
                        (CTA_ROWS == 64 && CTA_COLS == 32))) {
    n_block = ((static_cast<int>(blockIdx.x) & 7) * (N / (8 * G::BN)) +
               (static_cast<int>(blockIdx.x) >> 3));
  } else {
    n_block = static_cast<int>(blockIdx.x);
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / G::WN;
  const int warp_n = warp % G::WN;
  const int k_tiles =
      FIXED_K_TILES == 0 ? KW / BKW : FIXED_K_TILES;
  const int k256_tiles =
      S101_FIXED_NPAD == 0 ? (K + 255) / 256 : FIXED_K_TILES * 2;
  const int64_t weight_plane_words =
      S101_FIXED_NPAD == 0
          ? static_cast<int64_t>(Npad) * KW
          : static_cast<int64_t>(S101_FIXED_NPAD) * FIXED_K_TILES * BKW;

  extern __shared__ uint32_t shared[];
  __shared__ uint8_t shared_activity[2][G::M16][2];
  __shared__ uint8_t shared_k256_activity[12];
  __shared__ uint32_t shared_s9_tag_words[G::M16];
  __shared__ uint32_t shared_s9_warp_counts[2][kThreads / 32];
  // S7.4 keeps two activation stages but gives FC2 a third weight-only stage.
  // The padded transpose may alias the stage storage after the final consume.
  uint32_t* shared_a = shared;
  uint32_t* shared_w =
      shared + kActivationStages * kStageActivationWords;
  float* shared_values =
      reinterpret_cast<float*>(shared + kStageStorageWords);
  __half* shared_half_values =
      reinterpret_cast<__half*>(
          shared + (S74_PADDED_TRANSPOSE_ALIAS ? 0 : kStageStorageWords));
  uint32_t* shared_sparse_words =
      shared + (S74_PADDED_TRANSPOSE_ALIAS ? 0 : kStageStorageWords) +
      kTransposeStorageWords;
  static_assert(kSharedWords ==
                    (2 * CTA_ROWS + WEIGHT_BITS * CTA_COLS) * BKW,
                "unexpected fused WnA2 shared-memory footprint");

  uint32_t dynamic_issue_tag_word = 0xffffffffu;
  uint32_t dynamic_compute_tag_word = 0xffffffffu;
  uint32_t dynamic_issue_byte_words[3] = {
      0xffffffffu, 0xffffffffu, 0xffffffffu};
  uint32_t dynamic_compute_byte_words[3] = {
      0xffffffffu, 0xffffffffu, 0xffffffffu};
  bool s9_cta_all_zero = false;
  uint32_t previous_fc1_tag = 0;
  if constexpr (S9_NEXT_FC1_ROLLBACK || S9_LAZY_RETAINED_COMMIT) {
    if (!initialize_state && lane == 0) {
      const int previous_k256 = n_block / (256 / G::BN);
      previous_fc1_tag = previous_s9_density_tags[
          (int64_t)(m_block * G::M16 + warp_m) * (N / 256) +
          previous_k256];
    }
    previous_fc1_tag =
        __shfl_sync(0xffffffffu, previous_fc1_tag, 0);
  }
  if constexpr (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 3) {
    const uint32_t* packed_tags =
        reinterpret_cast<const uint32_t*>(fine_flags);
    uint32_t lane_issue_word = 0xffffffffu;
    if (warp < G::M16 && lane == 0)
      lane_issue_word = packed_tags[m_block * G::M16 + warp];
    dynamic_issue_tag_word =
        __shfl_sync(0xffffffffu, lane_issue_word, 0);

    uint32_t lane_compute_word = 0xffffffffu;
    if (lane == 0)
      lane_compute_word = packed_tags[m_block * G::M16 + warp_m];
    dynamic_compute_tag_word =
        __shfl_sync(0xffffffffu, lane_compute_word, 0);

  }
  if constexpr (ACTIVATION_MODE == 6) {
    if (tid < G::M16) {
      const uint32_t* partial_counts =
          reinterpret_cast<const uint32_t*>(fine_flags) +
          (int64_t)(m_block * G::M16 + tid) * k256_tiles * 4;
      uint32_t tag_word = 0;
#pragma unroll
      for (int tile = 0; tile < 12; ++tile) {
        int positive = 0;
        int negative = 0;
#pragma unroll
        for (int part = 0; part < 4; ++part) {
          const uint32_t packed = partial_counts[tile * 4 + part];
          positive += packed & 0x7ffu;
          negative += (packed >> 11) & 0x7ffu;
        }
        const int nonzero = positive + negative;
        const int tag =
            nonzero == 0
                ? 0
                : (nonzero < 512 ? (positive >= negative ? 1 : 2) : 3);
        tag_word |= static_cast<uint32_t>(tag) << (2 * tile);
      }
      shared_s9_tag_words[tid] = tag_word;
    }
    __syncthreads();
    if (warp < G::M16)
      dynamic_issue_tag_word = shared_s9_tag_words[warp];
    dynamic_compute_tag_word = shared_s9_tag_words[warp_m];
  }
  if constexpr (ACTIVATION_MODE == 7) {
    static_assert(FIXED_K_TILES == 6,
                  "direct S9 byte tags require the K3072 FC2 path");
    const int issue_m16 = warp < G::M16 ? warp : 0;
    const uint32_t* issue_byte_words = reinterpret_cast<const uint32_t*>(
        fine_flags +
        (int64_t)(m_block * G::M16 + issue_m16) * k256_tiles);
    const uint32_t* byte_words = reinterpret_cast<const uint32_t*>(
        fine_flags +
        (int64_t)(m_block * G::M16 + warp_m) * k256_tiles);
#pragma unroll
    for (int word = 0; word < 3; ++word) {
      uint32_t lane_issue_word = 0xffffffffu;
      if (warp < G::M16 && lane == 0)
        lane_issue_word = issue_byte_words[word];
      const uint32_t issue_word =
          __shfl_sync(0xffffffffu, lane_issue_word, 0);
      dynamic_issue_byte_words[word] = issue_word;
      uint32_t lane_word = 0xffffffffu;
      if (lane == 0) lane_word = byte_words[word];
      const uint32_t compute_word =
          __shfl_sync(0xffffffffu, lane_word, 0);
      dynamic_compute_byte_words[word] = compute_word;
    }
    // A single hardware CTA vote replaces the old two-barrier shared-memory
    // reduction. It is uniform across the CTA, so an empty launch bypasses
    // every activation/weight cp.async, BMMA, and scale operation safely.
    int local_active = 0;
    if (tid < G::M16 * k256_tiles) {
      const int local_m16 = tid / k256_tiles;
      const int tile = tid % k256_tiles;
      const int global_m16 = m_block * G::M16 + local_m16;
      if (global_m16 < (M + 15) / 16) {
        local_active =
            fine_flags[(int64_t)global_m16 * k256_tiles + tile] & 3u;
      }
    }
    s9_cta_all_zero = __syncthreads_or(local_active) == 0;
  }

  if constexpr ((FUSE_STBIF || FUSE_QKV_STBIF) &&
                !STBIF_FP16_TRANSPOSE && !LINEAR_FP16) {
    for (int index = tid; index < CTA_ROWS * G::BN;
         index += kThreads) {
      shared_values[index] = 0.0f;
    }
    __syncthreads();
  }

  // S6 steady-state FC1 overlaps the coalesced persistent-state reads with
  // the W4A2 mainloop. Only the two state scalars stay live; row-major
  // indices are reconstructed in the epilogue to avoid eight int64 values
  // increasing register pressure. T1 uses FC1_STATE_MODE=1, which lets the
  // compiler remove both state loads and the runtime initialize branch.
  constexpr int kOutputWordsPerRow = G::BN / 32;
  constexpr int kFc1StateItems =
      CTA_ROWS * kOutputWordsPerRow / (kThreads / 32);
  __half prefetched_voltage[
      FC1_STATE_MODE == 2 && !kS107RegisterOwner ? kFc1StateItems : 1];
  int prefetched_tracer[
      FC1_STATE_MODE == 2 && !kS107RegisterOwner ? kFc1StateItems : 1];
  const auto prefetch_fc1_state = [&](int begin, int end) {
    if constexpr (FC1_STATE_MODE == 2 && !kS107RegisterOwner) {
    const __half* half_voltage = reinterpret_cast<const __half*>(voltage);
    const int8_t* int8_tracer = static_cast<const int8_t*>(tracer);
#pragma unroll
      for (int iteration = begin; iteration < end; ++iteration) {
        const int item =
            (S106_FLAGS & 8) != 0
                ? ((warp_m * 16 + (warp_n & 1) * 8 + iteration) *
                       kOutputWordsPerRow +
                   (warp_n >> 1))
                : ((S9_FC1_SCHEDULE && CTA_COLS == 64)
                       ? ((warp >> 2) * 32 + (warp & 3) + iteration * 4)
                       : (warp + iteration * (kThreads / 32)));
      const int local_row = item / kOutputWordsPerRow;
      const int local_word = item % kOutputWordsPerRow;
      const int row = m_block * CTA_ROWS + local_row;
      if (row < M) {
        const int local_column = local_word * 32 + lane;
        const int64_t index =
            (int64_t)row * N + n_block * G::BN + local_column;
        prefetched_voltage[iteration] = half_voltage[index];
        prefetched_tracer[iteration] =
            static_cast<int>(int8_tracer[index]);
      }
    }
    }
  };
  if constexpr (FC1_STATE_MODE == 2 && !kS107RegisterOwner) {
    if constexpr (S106_FC1_PREFETCH_MODE == 0) {
      prefetch_fc1_state(0, kFc1StateItems);
    } else if constexpr (S106_FC1_PREFETCH_MODE == 1) {
      prefetch_fc1_state(0, kFc1StateItems / 2);
    }
  }

  // S10.7-C experimental endpoint prefetch.  Each M32N64 endpoint thread
  // owns four adjacent channels in two rows, so two independent 64-bit state
  // items can be issued before the BMMA mainloop.  This deliberately keeps the
  // candidate behind a compile-time flag: six extra 32-bit live registers can
  // cross the 128-register residency boundary on Ada.
  constexpr bool kS107EndpointPrefetch =
      FUSE_DYHT_ENDPOINT_STBIF && ENDPOINT_S10_STATE_MODE == 2 &&
      (S106_FLAGS & 256) != 0 && !kS107RegisterOwner;
  uint64_t s107_endpoint_cumulative[kS107EndpointPrefetch ? 2 : 1];
  uint32_t s107_endpoint_trace[kS107EndpointPrefetch ? 2 : 1];
  if constexpr (kS107EndpointPrefetch) {
    static_assert(CTA_ROWS == 32 && CTA_COLS == 64,
                  "S10.7 endpoint prefetch requires M32N64 ownership");
    constexpr int kEndpointVectorsPerRow = G::BN / 4;
    const int prefetch_local_row0 = tid / kEndpointVectorsPerRow;
    const int prefetch_local_column =
        (tid - prefetch_local_row0 * kEndpointVectorsPerRow) * 4;
    const int prefetch_row0 = m_block * CTA_ROWS + prefetch_local_row0;
    const int prefetch_column = n_block * G::BN + prefetch_local_column;
#pragma unroll
    for (int item = 0; item < 2; ++item) {
      const int row = prefetch_row0 + item * 16;
      if (row < M) {
        const int index = row * N + prefetch_column;
        s107_endpoint_cumulative[item] = qkv_s10_load_voltage64(
            endpoint_stbif.cumulative_input + index);
        s107_endpoint_trace[item] = *reinterpret_cast<const uint32_t*>(
            endpoint_stbif.tracer + index);
      } else {
        s107_endpoint_cumulative[item] = 0;
        s107_endpoint_trace[item] = 0;
      }
    }
  }

  // Register-owner endpoint state uses the final half4 lane mapping.  Issue
  // the two independent row loads before the W4A2 mainloop, then consume them
  // only after the last BMMA.  FC2 retains 128 registers/thread and two
  // resident CTAs on Ada; unlike S10.6's local arrays, these scalar values do
  // not spill to local memory.
  constexpr bool kS107OwnerEndpointPrefetch =
      FUSE_DYHT_ENDPOINT_STBIF && ENDPOINT_S10_STATE_MODE == 2 &&
      kS107RegisterOwner && !kS11SpecialOwner;
  uint64_t s107_owner_cumulative[kS107OwnerEndpointPrefetch ? 2 : 1];
  uint32_t s107_owner_trace[kS107OwnerEndpointPrefetch ? 2 : 1];
  if constexpr (kS107OwnerEndpointPrefetch) {
    const int owner_group = lane >> 2;
    const int owner_slot =
        kS11PermutedOwner ? s11_owner_slot() : (lane & 3);
    const int owner_column =
        n_block * G::BN + warp_n * 16 + owner_slot * 4;
    const int owner_row0 = m_block * CTA_ROWS + warp_m * 16 + owner_group;
#pragma unroll
    for (int item = 0; item < 2; ++item) {
      const int row = owner_row0 + item * 8;
      if (row < M) {
        const int index = row * 768 + owner_column;
        s107_owner_cumulative[item] = qkv_s10_load_voltage64(
            endpoint_stbif.cumulative_input + index);
        s107_owner_trace[item] = *reinterpret_cast<const uint32_t*>(
            endpoint_stbif.tracer + index);
      } else {
        s107_owner_cumulative[item] = 0;
        s107_owner_trace[item] = 0;
      }
    }
  }

  // S11 projection has only three K256 tiles.  Issue its row-major residual
  // and optional steady state after tile 0, so the values stay live across
  // two tiles rather than the whole mainloop.  The loads are consumed only by
  // the register-owner epilogue and never enter shared memory.
  constexpr bool kS11ProjectionLatePrefetch =
      FUSE_DYHT_ENDPOINT_STBIF && kS107RegisterOwner &&
      kS11SpecialOwner && FIXED_K_TILES == 2;
  uint64_t s11_projection_residual[kS11ProjectionLatePrefetch ? 2 : 1];
  uint64_t s11_projection_cumulative[kS11ProjectionLatePrefetch ? 2 : 1];
  uint32_t s11_projection_trace[kS11ProjectionLatePrefetch ? 2 : 1];
  const auto prefetch_s11_projection_state = [&]() {
    if constexpr (kS11ProjectionLatePrefetch) {
      const int owner_group = lane >> 2;
      const int owner_column = n_block * G::BN + warp_n * 16 +
          s11_owner_slot() * 4;
      const int owner_row0 =
          m_block * CTA_ROWS + warp_m * 16 + owner_group;
#pragma unroll
      for (int item = 0; item < 2; ++item) {
        const int row = owner_row0 + item * 8;
        if (row < M) {
          const int index = row * 768 + owner_column;
          s11_projection_residual[item] = qkv_s10_load_voltage64(
              endpoint_stbif.residual + index);
          if constexpr (ENDPOINT_S10_STATE_MODE == 2) {
            s11_projection_cumulative[item] = qkv_s10_load_voltage64(
                endpoint_stbif.cumulative_input + index);
            s11_projection_trace[item] =
                *reinterpret_cast<const uint32_t*>(
                    endpoint_stbif.tracer + index);
          }
        } else {
          s11_projection_residual[item] = 0;
          s11_projection_cumulative[item] = 0;
          s11_projection_trace[item] = 0;
        }
      }
    }
  };

  // S11.1 keeps only the two 64-bit FC1 voltage vectors live.  Four extra
  // 32-bit registers bring the measured S11 kernel from 60 to the 64-register
  // four-CTA boundary; tracer remains a tail load so residency cannot fall to
  // three CTAs merely to prefetch the complete state tuple.
  uint64_t s111_fc1_voltage[kS111Fc1VoltagePrefetch ? 2 : 1];
  const auto prefetch_s111_fc1_voltage = [&]() {
    if constexpr (kS111Fc1VoltagePrefetch) {
      const int owner_group = lane >> 2;
      const int owner_column =
          n_block * G::BN + warp_n * 16 + s11_owner_slot() * 4;
      const int owner_row0 =
          m_block * CTA_ROWS + warp_m * 16 + owner_group;
#pragma unroll
      for (int item = 0; item < 2; ++item) {
        const int row = owner_row0 + item * 8;
        s111_fc1_voltage[item] = row < M
            ? qkv_s10_load_voltage64(
                  reinterpret_cast<const __half*>(voltage) +
                  row * 3072 + owner_column)
            : 0;
      }
    }
  };

  if constexpr (K256_ZERO_SKIP) {
    for (int tile = tid; tile < k256_tiles; tile += kThreads) {
      const int k64_base = tile * 4;
      const int k64_tiles = K / 64;
      uint8_t active = 0;
#pragma unroll
      for (int local_m16 = 0; local_m16 < G::M16; ++local_m16) {
        const int global_m16 = m_block * G::M16 + local_m16;
#pragma unroll
        for (int segment = 0; segment < 4; ++segment) {
          active |= fine_flags[
              (int64_t)global_m16 * k64_tiles + k64_base + segment];
        }
      }
      shared_k256_activity[tile] = active != 0;
    }
    __syncthreads();
  }

  int total[G::MT][G::NT][4];
  uint32_t local_schedule_tag_word = 0;
#pragma unroll
  for (int i = 0; i < G::MT; ++i)
#pragma unroll
    for (int j = 0; j < G::NT; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) total[i][j][v] = 0;

  constexpr bool kUseCoarseList = SPARSITY != kSparsityDense;
  constexpr bool kUseFine = SPARSITY >= kSparsityFine;
  const int fine_k_tiles = k_tiles * 2;
  const int requested_k_tiles =
      kUseCoarseList ? tile_count[storage_m_block] : k_tiles;
  const int active_k_tiles =
      FIXED_K_TILES == 0
          ? max(0, min(requested_k_tiles, k_tiles))
          : FIXED_K_TILES;

  // Fragment A has eight linear M16 segments.  Do not fetch segments outside
  // the logical M tail; the corresponding MMA operations are also skipped.
  // Each thread owns one uint4 in every 64x512-bit W-plane tile.  Layout
  // segments are [n8][k256], so both N8 and K256 tails can avoid their loads.
  const auto issue_tile = [&](int kt, int valid_k256, int stage) {
    uint32_t* stage_a = shared_a + stage * kActivationWords;
    uint32_t* stage_w = shared_w + stage * kWeightWords;
#pragma unroll
    for (int activation_plane = 0; activation_plane < 2; ++activation_plane) {
#pragma unroll
      for (int copy = 0;
           copy < (G::A_WORDS + 4 * kThreads - 1) / (4 * kThreads);
           ++copy) {
        const int offset = (tid + copy * kThreads) * 4;
        const int m16 = offset / 256;
        const int k256 = (offset / 128) & 1;
        const bool fine_active =
            !kUseFine || offset >= G::A_WORDS ||
            shared_activity[activation_plane][m16][k256];
        if (offset < G::A_WORDS &&
            m_block * CTA_ROWS + m16 * 16 < M && k256 < valid_k256 &&
            fine_active) {
          const uint32_t* source =
              (activation_plane == 0 ? p_frag : n_frag) +
              ((int64_t)storage_m_block * k_tiles + kt) * FRAG_A_BLOCK +
              storage_m16_base * (FRAG_A_BLOCK / 8) + offset;
          __pipeline_memcpy_async(
              stage_a + activation_plane * G::A_WORDS + offset, source, 16);
        }
      }
    }
#pragma unroll
    for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
      for (int copy = 0;
           copy < (G::W_WORDS + 4 * kThreads - 1) / (4 * kThreads);
           ++copy) {
      const int offset = (tid + copy * kThreads) * 4;
      const int local_n8 = offset / 128;
      const int within_n8 = offset - local_n8 * 128;
      const int k256 = (within_n8 / 64) & 1;
      bool fine_k_active = true;
      if (kUseFine && k256 < valid_k256) {
        fine_k_active = false;
#pragma unroll
        for (int m16 = 0; m16 < G::M16; ++m16)
          fine_k_active |= shared_activity[0][m16][k256] |
                           shared_activity[1][m16][k256];
      }
      if (offset < G::W_WORDS &&
          n_block * G::BN + local_n8 * 8 < N && k256 < valid_k256 &&
          fine_k_active) {
        int global_n64;
        int n8_in_n64;
        if constexpr (S101_FIXED_NPAD != 0) {
          // Production S10.1 uses one packed N64 fragment per CTA.  Keep the
          // generic mapping for experimental N32/N128/N256 geometries, but do
          // not rebuild global_n8 and divide it again in every copy issue.
          global_n64 = n_block;
          n8_in_n64 = local_n8;
        } else {
          const int global_n8 = n_block * (G::BN / 8) + local_n8;
          global_n64 = global_n8 >> 3;
          n8_in_n64 = global_n8 & 7;
        }
        const int local_offset = n8_in_n64 * 128 + within_n8;
        const uint32_t* source =
            packed_weight + (int64_t)weight_plane * weight_plane_words +
            ((int64_t)global_n64 * k_tiles + kt) *
                FRAG_B_BLOCK +
            local_offset;
        __pipeline_memcpy_async(
            stage_w + weight_plane * G::W_WORDS + offset, source, 16);
      }
      }
    }
  };

  // Reuse one accumulator set for every (W plane, activation plane) pair.
  // Combining each K512 contribution immediately keeps register pressure
  // independent of the number of weight planes.
  const auto consume_tile = [&](int valid_k256, int stage) {
    const uint32_t* stage_a = shared_a + stage * kActivationWords;
    const uint32_t* stage_w = shared_w + stage * kWeightWords;
    if constexpr (DUAL_A2_ACCUM) {
      if constexpr (S75_REUSE_A_W4_PLANES) {
        uint32_t a_positive[2][G::MT][4];
        uint32_t a_negative[2][G::MT][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          if (ks >= valid_k256) continue;
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const int m16 = warp_m * G::MT + i;
            if (m_block * CTA_ROWS + m16 * 16 < M) {
              const uint4 positive = *(const uint4*)&stage_a[
                  ((m16 * 2 + ks) * 32 + lane) * 4];
              const uint4 negative = *(const uint4*)&stage_a[
                  G::A_WORDS + ((m16 * 2 + ks) * 32 + lane) * 4];
              a_positive[ks][i][0] = positive.x;
              a_positive[ks][i][1] = positive.y;
              a_positive[ks][i][2] = positive.z;
              a_positive[ks][i][3] = positive.w;
              a_negative[ks][i][0] = negative.x;
              a_negative[ks][i][1] = negative.y;
              a_negative[ks][i][2] = negative.z;
              a_negative[ks][i][3] = negative.w;
            }
          }
        }
#pragma unroll
        for (int weight_plane = 0; weight_plane < WEIGHT_BITS;
             ++weight_plane) {
          int partial_positive[G::MT][G::NT][4];
          int partial_negative[G::MT][G::NT][4];
#pragma unroll
          for (int i = 0; i < G::MT; ++i)
#pragma unroll
            for (int j = 0; j < G::NT; ++j)
#pragma unroll
              for (int v = 0; v < 4; ++v) {
                partial_positive[i][j][v] = 0;
                partial_negative[i][j][v] = 0;
              }

#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            if (ks >= valid_k256) continue;
            uint32_t b[G::NT][2];
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
              const int n8 = warp_n * G::NT + j;
              if (n_block * G::BN + n8 * 8 < N) {
                const uint2 value = *(const uint2*)&stage_w[
                    weight_plane * G::W_WORDS +
                    ((n8 * 2 + ks) * 32 + lane) * 2];
                b[j][0] = value.x;
                b[j][1] = value.y;
              }
            }
#pragma unroll
            for (int i = 0; i < G::MT; ++i) {
              const bool valid_m =
                  m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
              for (int j = 0; j < G::NT; ++j) {
                const bool valid_n =
                    n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
                if (valid_m && valid_n) {
                  bmma16x8x256(
                      partial_positive[i][j], a_positive[ks][i], b[j]);
                  bmma16x8x256(
                      partial_negative[i][j], a_negative[ks][i], b[j]);
                }
              }
            }
          }

          const int coefficient =
              signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
          for (int i = 0; i < G::MT; ++i)
#pragma unroll
            for (int j = 0; j < G::NT; ++j)
#pragma unroll
              for (int v = 0; v < 4; ++v)
                total[i][j][v] +=
                    coefficient *
                    (partial_positive[i][j][v] -
                     partial_negative[i][j][v]);
        }
      } else {
      // S6 candidate: keep independent positive/negative accumulators for
      // one weight plane. The weight fragment is loaded once and consumed by
      // both A2 signs, exposing two independent BMMA dependency chains.
#pragma unroll
      for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
        int partial_positive[G::MT][G::NT][4];
        int partial_negative[G::MT][G::NT][4];
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              partial_positive[i][j][v] = 0;
              partial_negative[i][j][v] = 0;
            }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          if (ks >= valid_k256) continue;
          uint32_t a_positive[G::MT][4];
          uint32_t a_negative[G::MT][4];
          uint32_t b[G::NT][2];
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const int m16 = warp_m * G::MT + i;
            if (m_block * CTA_ROWS + m16 * 16 < M) {
              const uint4 positive = *(const uint4*)&stage_a[
                  ((m16 * 2 + ks) * 32 + lane) * 4];
              const uint4 negative = *(const uint4*)&stage_a[
                  G::A_WORDS + ((m16 * 2 + ks) * 32 + lane) * 4];
              a_positive[i][0] = positive.x;
              a_positive[i][1] = positive.y;
              a_positive[i][2] = positive.z;
              a_positive[i][3] = positive.w;
              a_negative[i][0] = negative.x;
              a_negative[i][1] = negative.y;
              a_negative[i][2] = negative.z;
              a_negative[i][3] = negative.w;
            }
          }
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            const int n8 = warp_n * G::NT + j;
            if (n_block * G::BN + n8 * 8 < N) {
              const uint2 value = *(const uint2*)&stage_w[
                  weight_plane * G::W_WORDS +
                  ((n8 * 2 + ks) * 32 + lane) * 2];
              b[j][0] = value.x;
              b[j][1] = value.y;
            }
          }
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const bool valid_m =
                m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
              const bool valid_n =
                  n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
              if (valid_m && valid_n) {
                bmma16x8x256(
                    partial_positive[i][j], a_positive[i], b[j]);
                bmma16x8x256(
                    partial_negative[i][j], a_negative[i], b[j]);
              }
            }
          }
        }

        const int coefficient =
            signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v)
              total[i][j][v] +=
                  coefficient *
                  (partial_positive[i][j][v] -
                   partial_negative[i][j][v]);
      }
      }
    } else {
#pragma unroll 1
    for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
      const int coefficient =
          signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll 1
      for (int activation_plane = 0; activation_plane < 2; ++activation_plane) {
        bool activation_tile_active = true;
        if (kUseFine) {
          activation_tile_active = false;
#pragma unroll
          for (int m16 = 0; m16 < G::M16; ++m16)
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
              if (ks < valid_k256)
                activation_tile_active |=
                    shared_activity[activation_plane][m16][ks] != 0;
        }
        if (!activation_tile_active) continue;
        int partial[G::MT][G::NT][4];
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) partial[i][j][v] = 0;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          if (ks >= valid_k256) continue;
          uint32_t a[G::MT][4];
          uint32_t b[G::NT][2];
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const int m16 = warp_m * G::MT + i;
            const bool fine_active =
                !kUseFine || shared_activity[activation_plane][m16][ks];
            if (m_block * CTA_ROWS + m16 * 16 < M && fine_active) {
              const uint4 value = *(const uint4*)&stage_a[
                  activation_plane * G::A_WORDS +
                  ((m16 * 2 + ks) * 32 + lane) * 4];
              a[i][0] = value.x;
              a[i][1] = value.y;
              a[i][2] = value.z;
              a[i][3] = value.w;
            }
          }
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            const int n8 = warp_n * G::NT + j;
            if (n_block * G::BN + n8 * 8 < N) {
              const uint2 value = *(const uint2*)&stage_w[
                  weight_plane * G::W_WORDS +
                  ((n8 * 2 + ks) * 32 + lane) * 2];
              b[j][0] = value.x;
              b[j][1] = value.y;
            }
          }
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const bool valid_m =
                m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
            const int m16 = warp_m * G::MT + i;
            const bool fine_active =
                !kUseFine || shared_activity[activation_plane][m16][ks];
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
              const bool valid_n =
                  n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
              if (valid_m && valid_n && fine_active)
                bmma16x8x256(partial[i][j], a[i], b[j]);
            }
          }
        }

        const int signed_coefficient =
            activation_plane == 0 ? coefficient : -coefficient;
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v)
              total[i][j][v] += signed_coefficient * partial[i][j][v];
      }
    }
    }
  };

  // S7.2 stages one K256 half per buffer. The two 10 KiB stages replace two
  // 20 KiB K512 stages, allowing three M32 CTAs to reside on an Ada SM while
  // preserving the existing fragment-major global layout.
  const auto issue_k256 = [&](int global_k256, int activation_stage,
                              int weight_stage, bool issue_activation,
                              bool issue_weight) {
    constexpr int kActivationPlaneWords = G::A_WORDS / 2;
    constexpr int kWeightPlaneWords = G::W_WORDS / 2;
    uint32_t* stage_a =
        shared_a + activation_stage * kStageActivationWords;
    uint32_t* stage_w = shared_w + weight_stage * kStageWeightWords;
    const int kt = global_k256 >> 1;
    const int ks = global_k256 & 1;
    uint8_t issue_tag = 3;
    if constexpr (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 3 ||
                  ACTIVATION_MODE == 6 || ACTIVATION_MODE == 7) {
      issue_tag = static_cast<uint8_t>(
          (dynamic_issue_tag_word >> (2 * global_k256)) & 3u);
    }
    if constexpr (ACTIVATION_MODE == 7) {
      issue_tag = static_cast<uint8_t>(
          (dynamic_issue_byte_words[global_k256 >> 2] >>
           (8 * (global_k256 & 3))) &
          3u);
    }
    constexpr int kLoadedActivationPlanes =
        (ACTIVATION_MODE == 0 || ACTIVATION_MODE == 2 ||
         ACTIVATION_MODE == 4)
            ? 2
            : 1;
    if (issue_activation) {
#pragma unroll
      for (int activation_plane = 0;
           activation_plane < kLoadedActivationPlanes;
           ++activation_plane) {
#pragma unroll
        for (int copy = 0;
             copy <
             (kActivationPlaneWords + 4 * kThreads - 1) /
                 (4 * kThreads);
             ++copy) {
          const int destination = (tid + copy * kThreads) * 4;
          if (destination < kActivationPlaneWords) {
            const int m16 = destination / 128;
            const int within_m16 = destination - m16 * 128;
            const int source_offset =
                (m16 * 2 + ks) * 128 + within_m16;
            bool plane_active = true;
            if constexpr (ACTIVATION_MODE == 2) {
              plane_active = (issue_tag & (1 << activation_plane)) != 0;
            } else if constexpr (ACTIVATION_MODE == 3 ||
                                 ACTIVATION_MODE == 6 ||
                                 ACTIVATION_MODE == 7) {
              plane_active = issue_tag != 0;
            }
            const uint32_t* source_plane =
                ACTIVATION_MODE == -1 ||
                        ((ACTIVATION_MODE == 3 || ACTIVATION_MODE == 6 ||
                          ACTIVATION_MODE == 7) &&
                         issue_tag == 2)
                    ? n_frag
                    : ((ACTIVATION_MODE == 1 || activation_plane == 0)
                           ? p_frag
                           : n_frag);
            const uint32_t* source;
            if constexpr (kS111UseAddress32) {
              const int source_index =
                  (storage_m_block * FIXED_K_TILES + kt) * FRAG_A_BLOCK +
                  storage_m16_base * (FRAG_A_BLOCK / 8) + source_offset;
              source = source_plane + source_index;
            } else {
              source = source_plane +
                  ((int64_t)storage_m_block * k_tiles + kt) * FRAG_A_BLOCK +
                  storage_m16_base * (FRAG_A_BLOCK / 8) + source_offset;
            }
            if (plane_active) {
              __pipeline_memcpy_async(
                  stage_a + activation_plane * kActivationPlaneWords +
                      destination,
                  source, 16);
            }
          }
        }
      }
    }
    if (issue_weight) {
#pragma unroll
      for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
        for (int copy = 0;
             copy < (kWeightPlaneWords + 4 * kThreads - 1) /
                        (4 * kThreads);
             ++copy) {
          const int destination = (tid + copy * kThreads) * 4;
          if (destination < kWeightPlaneWords) {
            const int local_n8 = destination / 64;
            const int within_n8 = destination - local_n8 * 64;
            int global_n64;
            int n8_in_n64;
            if constexpr (S101_FIXED_NPAD != 0) {
              global_n64 = n_block;
              n8_in_n64 = local_n8;
            } else {
              const int global_n8 = n_block * (G::BN / 8) + local_n8;
              global_n64 = global_n8 >> 3;
              n8_in_n64 = global_n8 & 7;
            }
            const int source_offset =
                (n8_in_n64 * 2 + ks) * 64 + within_n8;
            const uint32_t* source;
            if constexpr (kS111UseAddress32) {
              const int plane_words = static_cast<int>(weight_plane_words);
              const int source_index = weight_plane * plane_words +
                  (global_n64 * FIXED_K_TILES + kt) * FRAG_B_BLOCK +
                  source_offset;
              source = packed_weight + source_index;
            } else {
              source =
                  packed_weight + (int64_t)weight_plane * weight_plane_words +
                  ((int64_t)global_n64 * k_tiles + kt) * FRAG_B_BLOCK +
                  source_offset;
            }
            __pipeline_memcpy_async(
                stage_w + weight_plane * kWeightPlaneWords + destination,
                source, 16);
          }
        }
      }
    }
  };

  const auto consume_k256 = [&](int global_k256, int activation_stage,
                                int weight_stage) {
    constexpr int kActivationPlaneWords = G::A_WORDS / 2;
    constexpr int kWeightPlaneWords = G::W_WORDS / 2;
    const uint32_t* stage_a =
        shared_a + activation_stage * kStageActivationWords;
    const uint32_t* stage_w =
        shared_w + weight_stage * kStageWeightWords;
    uint8_t warp_activation_tag = 3;
    if constexpr (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 3 ||
                  ACTIVATION_MODE == 6 || ACTIVATION_MODE == 7) {
      warp_activation_tag = static_cast<uint8_t>(
          (dynamic_compute_tag_word >> (2 * global_k256)) & 3u);
    }
    if constexpr (ACTIVATION_MODE == 7) {
      warp_activation_tag = static_cast<uint8_t>(
          (dynamic_compute_byte_words[global_k256 >> 2] >>
           (8 * (global_k256 & 3))) &
          3u);
    }
    if constexpr (ACTIVATION_MODE == 4) {
      int positive_count = 0;
      int negative_count = 0;
      if (warp_n == 0) {
#pragma unroll
        for (int word = lane; word < 128; word += 32) {
          const int offset = warp_m * 128 + word;
          positive_count += __popc(stage_a[offset]);
          negative_count +=
              __popc(stage_a[kActivationPlaneWords + offset]);
        }
        positive_count = __reduce_add_sync(0xffffffffu, positive_count);
        negative_count = __reduce_add_sync(0xffffffffu, negative_count);
        if (lane == 0) {
          const int nonzero = positive_count + negative_count;
          constexpr int kS9AggressiveBinaryCount = 512;
          warp_activation_tag =
              nonzero == 0
                  ? 0
                  : (nonzero < kS9AggressiveBinaryCount
                         ? (positive_count >= negative_count ? 1 : 2)
                         : 3);
          shared_activity[1][warp_m][0] = warp_activation_tag;
          if (global_k256 == n_block)
            shared_activity[0][warp_m][0] = warp_activation_tag;
          local_schedule_tag_word |=
              static_cast<uint32_t>(warp_activation_tag)
              << (2 * global_k256);
        }
      }
      if (warp_m == 0)
        asm volatile("bar.sync 1, 128;" : : : "memory");
      else
        asm volatile("bar.sync 2, 128;" : : : "memory");
      warp_activation_tag = shared_activity[1][warp_m][0];
    }
    if constexpr (S9_DEFER_STATE_COMMIT && !S9_FC1_SCHEDULE &&
                  !S9_LAZY_RETAINED_COMMIT) {
      static_assert(ACTIVATION_MODE == 7,
                    "deferred S9 state commit requires direct byte tags");
      if (voltage != nullptr && tracer != nullptr &&
          global_k256 == n_block) {
        __half* half_voltage = reinterpret_cast<__half*>(voltage);
        int8_t* int8_tracer = static_cast<int8_t*>(tracer);
        const int local_m16 = tid >> 7;
        const int item = tid & 127;
        const int row = m_block * CTA_ROWS + local_m16 * 16 + (item >> 3);
        const int word = global_k256 * 8 + (item & 7);
        if (row < M) {
          const int64_t block =
              (int64_t)(row >> 7) * k_tiles + (word >> 4);
          const int64_t offset =
              block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
          uint32_t retained_words[2] = {
              (warp_activation_tag & 1) != 0 ? p_frag[offset] : 0u,
              (warp_activation_tag & 2) != 0 ? n_frag[offset] : 0u};
#pragma unroll
          for (int retained_plane = 0; retained_plane < 2;
               ++retained_plane) {
            uint32_t retained_word = retained_words[retained_plane];
            const int retained_code = retained_plane == 0 ? 1 : -1;
            while (retained_word != 0) {
              const int bit = __ffs(retained_word) - 1;
              retained_word &= retained_word - 1;
              const int column = word * 32 + bit;
              if (column >= K) continue;
              const int64_t state_index = (int64_t)row * K + column;
              half_voltage[state_index] = __hsub(
                  half_voltage[state_index], __int2half_rn(retained_code));
              int8_tracer[state_index] = static_cast<int8_t>(
                  static_cast<int>(int8_tracer[state_index]) + retained_code);
            }
          }
        }
      }
    }
    if constexpr (ACTIVATION_MODE == 3 || ACTIVATION_MODE == 6 ||
                  ACTIVATION_MODE == 7) {
      if (warp_activation_tag == 0) return;
      if (warp_activation_tag == 3) {
        // Keep the common 00/01/10 path at one shared activation plane. A
        // rare dense block reads its negative fragment directly from the
        // fixed fragment-major workspace while reusing the staged weight.
        const int kt = global_k256 >> 1;
        const int ks = global_k256 & 1;
#pragma unroll
        for (int weight_plane = 0; weight_plane < WEIGHT_BITS;
             ++weight_plane) {
          int partial_positive[G::MT][G::NT][4];
          int partial_negative[G::MT][G::NT][4];
#pragma unroll
          for (int i = 0; i < G::MT; ++i)
#pragma unroll
            for (int j = 0; j < G::NT; ++j)
#pragma unroll
              for (int v = 0; v < 4; ++v) {
                partial_positive[i][j][v] = 0;
                partial_negative[i][j][v] = 0;
              }

          uint32_t a_positive[G::MT][4];
          uint32_t a_negative[G::MT][4];
          uint32_t b[G::NT][2];
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const int m16 = warp_m * G::MT + i;
            if (m_block * CTA_ROWS + m16 * 16 < M) {
              const uint4 positive =
                  *(const uint4*)&stage_a[(m16 * 32 + lane) * 4];
              const int64_t negative_offset =
                  ((int64_t)storage_m_block * k_tiles + kt) * FRAG_A_BLOCK +
                  storage_m16_base * (FRAG_A_BLOCK / 8) +
                  (m16 * 2 + ks) * 128 + lane * 4;
              const uint4 negative =
                  *(const uint4*)&n_frag[negative_offset];
              a_positive[i][0] = positive.x;
              a_positive[i][1] = positive.y;
              a_positive[i][2] = positive.z;
              a_positive[i][3] = positive.w;
              a_negative[i][0] = negative.x;
              a_negative[i][1] = negative.y;
              a_negative[i][2] = negative.z;
              a_negative[i][3] = negative.w;
            }
          }
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            const int n8 = warp_n * G::NT + j;
            if (n_block * G::BN + n8 * 8 < N) {
              const uint2 value = *(const uint2*)&stage_w[
                  weight_plane * kWeightPlaneWords +
                  (n8 * 32 + lane) * 2];
              b[j][0] = value.x;
              b[j][1] = value.y;
            }
          }
#pragma unroll
          for (int i = 0; i < G::MT; ++i) {
            const bool valid_m =
                m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
              const bool valid_n =
                  n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
              if (valid_m && valid_n) {
                bmma16x8x256(partial_positive[i][j], a_positive[i], b[j]);
                bmma16x8x256(partial_negative[i][j], a_negative[i], b[j]);
              }
            }
          }
          const int coefficient =
              signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
          for (int i = 0; i < G::MT; ++i)
#pragma unroll
            for (int j = 0; j < G::NT; ++j)
#pragma unroll
              for (int v = 0; v < 4; ++v)
                total[i][j][v] +=
                    coefficient *
                    (partial_positive[i][j][v] -
                     partial_negative[i][j][v]);
        }
        return;
      } else {
      const int activation_sign = warp_activation_tag == 2 ? -1 : 1;
#pragma unroll
      for (int weight_plane = 0; weight_plane < WEIGHT_BITS;
           ++weight_plane) {
        int partial[G::MT][G::NT][4];
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) partial[i][j][v] = 0;

        uint32_t a[G::MT][4];
        uint32_t b[G::NT][2];
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const int m16 = warp_m * G::MT + i;
          if (m_block * CTA_ROWS + m16 * 16 < M) {
            const uint4 value = *(const uint4*)&stage_a[
                (m16 * 32 + lane) * 4];
            a[i][0] = value.x;
            a[i][1] = value.y;
            a[i][2] = value.z;
            a[i][3] = value.w;
          }
        }
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
          const int n8 = warp_n * G::NT + j;
          if (n_block * G::BN + n8 * 8 < N) {
            const uint2 value = *(const uint2*)&stage_w[
                weight_plane * kWeightPlaneWords +
                (n8 * 32 + lane) * 2];
            b[j][0] = value.x;
            b[j][1] = value.y;
          }
        }
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const bool valid_m =
              m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            const bool valid_n =
                n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
            if (valid_m && valid_n)
              bmma16x8x256(partial[i][j], a[i], b[j]);
          }
        }

        const int coefficient =
            activation_sign *
            signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v)
              total[i][j][v] += coefficient * partial[i][j][v];
      }
      return;
      }
    }
    const bool warp_positive_active =
        (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 3 ||
         ACTIVATION_MODE == 6 || ACTIVATION_MODE == 7 ||
         ACTIVATION_MODE == 4)
            ? (warp_activation_tag & 1) != 0
            : true;
    const bool warp_negative_active =
        (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 3 ||
         ACTIVATION_MODE == 6 || ACTIVATION_MODE == 7 ||
         ACTIVATION_MODE == 4)
            ? (warp_activation_tag & 2) != 0
            : ACTIVATION_MODE == 0;
    if constexpr (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 4) {
      if (warp_activation_tag == 0) return;
      if (warp_activation_tag != 3) {
        const auto consume_binary_plane = [&](auto mode) {
          constexpr int kBinarySign = decltype(mode)::value;
          constexpr int kBinaryPlaneOffset =
              kBinarySign > 0 ? 0 : kActivationPlaneWords;
#pragma unroll
          for (int weight_plane = 0; weight_plane < WEIGHT_BITS;
               ++weight_plane) {
            int partial[G::MT][G::NT][4];
#pragma unroll
            for (int i = 0; i < G::MT; ++i)
#pragma unroll
              for (int j = 0; j < G::NT; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) partial[i][j][v] = 0;

            uint32_t a[G::MT][4];
            uint32_t b[G::NT][2];
#pragma unroll
            for (int i = 0; i < G::MT; ++i) {
              const int m16 = warp_m * G::MT + i;
              if (m_block * CTA_ROWS + m16 * 16 < M) {
                const uint4 value = *(const uint4*)&stage_a[
                    kBinaryPlaneOffset + (m16 * 32 + lane) * 4];
                a[i][0] = value.x;
                a[i][1] = value.y;
                a[i][2] = value.z;
                a[i][3] = value.w;
              }
            }
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
              const int n8 = warp_n * G::NT + j;
              if (n_block * G::BN + n8 * 8 < N) {
                const uint2 value = *(const uint2*)&stage_w[
                    weight_plane * kWeightPlaneWords +
                    (n8 * 32 + lane) * 2];
                b[j][0] = value.x;
                b[j][1] = value.y;
              }
            }
#pragma unroll
            for (int i = 0; i < G::MT; ++i) {
              const bool valid_m =
                  m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
              for (int j = 0; j < G::NT; ++j) {
                const bool valid_n =
                    n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
                if (valid_m && valid_n)
                  bmma16x8x256(partial[i][j], a[i], b[j]);
              }
            }

            const int signed_coefficient =
                kBinarySign *
                signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
            for (int i = 0; i < G::MT; ++i)
#pragma unroll
              for (int j = 0; j < G::NT; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v)
                  total[i][j][v] += signed_coefficient * partial[i][j][v];
          }
        };
        if (warp_activation_tag == 1)
          consume_binary_plane(std::integral_constant<int, 1>{});
        else
          consume_binary_plane(std::integral_constant<int, -1>{});
        return;
      }
    }
    if constexpr (S75_REUSE_A_W4_PLANES && kS121PositiveAReuse) {
      // S12's generic single-plane path reloaded the same positive A
      // fragment once per weight plane.  S12.1 holds it across the four W4
      // planes.  Plane zero has coefficient +1, so seeding its BMMA
      // accumulator from total also removes one separate INT32 vector add.
      uint32_t a_positive[G::MT][4];
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
        const int m16 = warp_m * G::MT + i;
        if (m_block * CTA_ROWS + m16 * 16 < M) {
          const uint4 positive =
              *(const uint4*)&stage_a[(m16 * 32 + lane) * 4];
          a_positive[i][0] = positive.x;
          a_positive[i][1] = positive.y;
          a_positive[i][2] = positive.z;
          a_positive[i][3] = positive.w;
        }
      }
      const auto consume_positive_plane = [&](auto plane_tag, auto seed_tag) {
        constexpr int weight_plane = decltype(plane_tag)::value;
        constexpr bool kSeedTotal = decltype(seed_tag)::value;
        uint32_t b[G::NT][2];
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
          const int n8 = warp_n * G::NT + j;
          if (n_block * G::BN + n8 * 8 < N) {
            const uint2 value = *(const uint2*)&stage_w[
                weight_plane * kWeightPlaneWords +
                (n8 * 32 + lane) * 2];
            b[j][0] = value.x;
            b[j][1] = value.y;
          }
        }
        int partial[G::MT][G::NT][4];
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v)
              partial[i][j][v] = kSeedTotal ? total[i][j][v] : 0;
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const bool valid_m =
              m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            const bool valid_n =
                n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
            if (valid_m && valid_n)
              bmma16x8x256(partial[i][j], a_positive[i], b[j]);
          }
        }
        constexpr int coefficient =
            signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              if constexpr (kSeedTotal) {
                static_assert(weight_plane == 0,
                              "only the unit W4 plane can seed total");
                total[i][j][v] = partial[i][j][v];
              } else {
                total[i][j][v] += coefficient * partial[i][j][v];
              }
            }
      };
      consume_positive_plane(std::integral_constant<int, 0>{},
                             std::true_type{});
      consume_positive_plane(std::integral_constant<int, 1>{},
                             std::false_type{});
      consume_positive_plane(std::integral_constant<int, 2>{},
                             std::false_type{});
      consume_positive_plane(std::integral_constant<int, 3>{},
                             std::false_type{});
    } else if constexpr (S75_REUSE_A_W4_PLANES && !kS12Fc2W4A1) {
      uint32_t a_positive[G::MT][4];
      uint32_t a_negative[G::MT][4];
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
        const int m16 = warp_m * G::MT + i;
        if (m_block * CTA_ROWS + m16 * 16 < M) {
          const uint4 positive =
              *(const uint4*)&stage_a[(m16 * 32 + lane) * 4];
          const uint4 negative = *(const uint4*)&stage_a[
              kActivationPlaneWords + (m16 * 32 + lane) * 4];
          a_positive[i][0] = positive.x;
          a_positive[i][1] = positive.y;
          a_positive[i][2] = positive.z;
          a_positive[i][3] = positive.w;
          a_negative[i][0] = negative.x;
          a_negative[i][1] = negative.y;
          a_negative[i][2] = negative.z;
          a_negative[i][3] = negative.w;
        }
      }
      const auto consume_reused_plane = [&](auto plane_tag, auto seed_tag) {
        constexpr int weight_plane = decltype(plane_tag)::value;
        constexpr bool kSeedTotal = decltype(seed_tag)::value;
        uint32_t b[G::NT][2];
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
          const int n8 = warp_n * G::NT + j;
          if (n_block * G::BN + n8 * 8 < N) {
            const uint2 value = *(const uint2*)&stage_w[
                weight_plane * kWeightPlaneWords +
                (n8 * 32 + lane) * 2];
            b[j][0] = value.x;
            b[j][1] = value.y;
          }
        }
        const int coefficient =
            signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
        int partial_positive[G::MT][G::NT][4];
        int partial_negative[G::MT][G::NT][4];
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              partial_positive[i][j][v] =
                  kSeedTotal ? total[i][j][v] : 0;
              partial_negative[i][j][v] = 0;
            }
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const bool valid_m =
              m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            const bool valid_n =
                n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
            if (valid_m && valid_n) {
              bmma16x8x256(
                  partial_positive[i][j], a_positive[i], b[j]);
              bmma16x8x256(
                  partial_negative[i][j], a_negative[i], b[j]);
            }
          }
        }

#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v)
              if constexpr (kSeedTotal) {
                static_assert(weight_plane == 0,
                              "only the unit W4 plane can seed total");
                total[i][j][v] = partial_positive[i][j][v] -
                    partial_negative[i][j][v];
              } else {
                total[i][j][v] += coefficient *
                    (partial_positive[i][j][v] -
                     partial_negative[i][j][v]);
              }
      };
      if constexpr (kS111PlaneSeed) {
        // Accumulate the unit plane last and seed its positive BMMA accumulator
        // from total. BMMA performs the otherwise separate total + positive
        // add, while the following subtraction incorporates the negative A2
        // plane exactly. This removes one INT32 vector add per output/K256.
        consume_reused_plane(std::integral_constant<int, 1>{},
                             std::false_type{});
        consume_reused_plane(std::integral_constant<int, 2>{},
                             std::false_type{});
        consume_reused_plane(std::integral_constant<int, 3>{},
                             std::false_type{});
        consume_reused_plane(std::integral_constant<int, 0>{},
                             std::true_type{});
      } else {
        consume_reused_plane(std::integral_constant<int, 0>{},
                             std::false_type{});
        consume_reused_plane(std::integral_constant<int, 1>{},
                             std::false_type{});
        consume_reused_plane(std::integral_constant<int, 2>{},
                             std::false_type{});
        consume_reused_plane(std::integral_constant<int, 3>{},
                             std::false_type{});
      }
    } else {
#pragma unroll
    for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
      int partial_positive[G::MT][G::NT][4];
      int partial_negative[G::MT][G::NT][4];
#pragma unroll
      for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int j = 0; j < G::NT; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            partial_positive[i][j][v] = 0;
            partial_negative[i][j][v] = 0;
          }

      uint32_t a_positive[G::MT][4];
      uint32_t a_negative[G::MT][4];
      uint32_t b[G::NT][2];
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
        const int m16 = warp_m * G::MT + i;
        if (m_block * CTA_ROWS + m16 * 16 < M) {
          if (warp_positive_active) {
            const uint4 positive = *(const uint4*)&stage_a[
                (m16 * 32 + lane) * 4];
            a_positive[i][0] = positive.x;
            a_positive[i][1] = positive.y;
            a_positive[i][2] = positive.z;
            a_positive[i][3] = positive.w;
          }
          if (warp_negative_active) {
            const uint4 negative = *(const uint4*)&stage_a[
                kActivationPlaneWords + (m16 * 32 + lane) * 4];
            a_negative[i][0] = negative.x;
            a_negative[i][1] = negative.y;
            a_negative[i][2] = negative.z;
            a_negative[i][3] = negative.w;
          }
        }
      }
#pragma unroll
      for (int j = 0; j < G::NT; ++j) {
        const int n8 = warp_n * G::NT + j;
        if (n_block * G::BN + n8 * 8 < N) {
          const uint2 value = *(const uint2*)&stage_w[
              weight_plane * kWeightPlaneWords +
              (n8 * 32 + lane) * 2];
          b[j][0] = value.x;
          b[j][1] = value.y;
        }
      }
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
        const bool valid_m =
            m_block * CTA_ROWS + (warp_m * G::MT + i) * 16 < M;
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
          const bool valid_n =
              n_block * G::BN + (warp_n * G::NT + j) * 8 < N;
          if (valid_m && valid_n && warp_positive_active) {
            bmma16x8x256(
                partial_positive[i][j], a_positive[i], b[j]);
          }
          if (valid_m && valid_n && warp_negative_active) {
            bmma16x8x256(
                partial_negative[i][j], a_negative[i], b[j]);
          }
        }
      }

      const int coefficient =
          signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
#pragma unroll
      for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int j = 0; j < G::NT; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v)
            if constexpr (ACTIVATION_MODE == 0 || ACTIVATION_MODE == 2 ||
                          ACTIVATION_MODE == 3 || ACTIVATION_MODE == 4 ||
                          ACTIVATION_MODE == 6 || ACTIVATION_MODE == 7) {
              total[i][j][v] +=
                  coefficient *
                  (partial_positive[i][j][v] -
                   partial_negative[i][j][v]);
            } else {
              total[i][j][v] +=
                  ACTIVATION_MODE * coefficient * partial_positive[i][j][v];
            }
    }
    }
  };

  if constexpr (K256_PIPELINE) {
    constexpr bool kUseK256Activity =
        K256_ZERO_SKIP;
    constexpr int kFixedK256Tiles =
        FIXED_K_TILES == 2
            ? 3
            : (FIXED_K_TILES == 6 ? 12 : 0);
    const int pipeline_tiles =
        kFixedK256Tiles == 0 ? k256_tiles : kFixedK256Tiles;
    if (pipeline_tiles > 0 && !s9_cta_all_zero) {
      if constexpr (S74_FC2_WEIGHT_3_STAGE) {
        // Keep the activation double buffer compact while prefetching weights
        // two compute windows ahead. Activation and future-weight copies use
        // separate commit groups so waiting for A(t) does not also retire
        // W(t+1) early.
        issue_k256(0, 0, 0, true, true);
        __pipeline_commit();
        issue_k256(1, 0, 1, false, true);
        __pipeline_commit();
#pragma unroll
        for (int tile = 0; tile < 10; ++tile) {
          issue_k256(tile + 1, (tile + 1) & 1, 0, true, false);
          __pipeline_commit();
          issue_k256(tile + 2, 0, (tile + 2) % 3, false, true);
          __pipeline_commit();
          __pipeline_wait_prior(3);
          __syncthreads();
          consume_k256(tile, tile & 1, tile % 3);
          __syncthreads();
        }
        issue_k256(11, 1, 0, true, false);
        __pipeline_commit();
        __pipeline_wait_prior(2);
        __syncthreads();
        consume_k256(10, 0, 1);
        __syncthreads();
        __pipeline_wait_prior(0);
        __syncthreads();
        consume_k256(11, 1, 2);
        __syncthreads();
      } else {
        if constexpr (kUseK256Activity) {
          if (shared_k256_activity[0])
            issue_k256(0, 0, 0, true, true);
        } else {
          issue_k256(0, 0, 0, true, true);
        }
        __pipeline_commit();
        if constexpr (
            FIXED_K_TILES == 2 &&
            (!LINEAR_FP16_TRANSPOSE || S74_QKV_TRANSPOSE_3CTA)) {
#pragma unroll 1
          for (int tile = 0; tile < kFixedK256Tiles; ++tile) {
            if (tile + 1 < kFixedK256Tiles) {
              if constexpr (kUseK256Activity) {
                if (shared_k256_activity[tile + 1])
                  issue_k256(tile + 1, (tile + 1) & 1,
                             (tile + 1) & 1, true, true);
              } else {
                issue_k256(tile + 1, (tile + 1) & 1,
                           (tile + 1) & 1, true, true);
              }
              __pipeline_commit();
              __pipeline_wait_prior(1);
            } else {
              __pipeline_wait_prior(0);
            }
            __syncthreads();
            if constexpr (kUseK256Activity) {
              if (shared_k256_activity[tile])
                consume_k256(tile, tile & 1, tile & 1);
            } else {
              consume_k256(tile, tile & 1, tile & 1);
            }
            __syncthreads();
            if constexpr (kS11ProjectionLatePrefetch) {
              if (tile == 0) prefetch_s11_projection_state();
            }
            if constexpr (kS111Fc1VoltagePrefetch) {
              if (tile == 0) prefetch_s111_fc1_voltage();
            }
            if constexpr (!kS107RegisterOwner &&
                          S106_FC1_PREFETCH_MODE == 1) {
              if (tile == 0) {
                prefetch_fc1_state(kFc1StateItems / 2, kFc1StateItems);
              }
            } else if constexpr (!kS107RegisterOwner &&
                                 S106_FC1_PREFETCH_MODE == 2) {
              if (tile == 1) {
                prefetch_fc1_state(0, kFc1StateItems);
              }
            }
          }
        } else {
#pragma unroll
          for (int tile = 0; tile < kFixedK256Tiles; ++tile) {
            if (tile + 1 < kFixedK256Tiles) {
              if constexpr (kUseK256Activity) {
                if (shared_k256_activity[tile + 1])
                  issue_k256(tile + 1, (tile + 1) & 1,
                             (tile + 1) & 1, true, true);
              } else {
                issue_k256(tile + 1, (tile + 1) & 1,
                           (tile + 1) & 1, true, true);
              }
              __pipeline_commit();
              __pipeline_wait_prior(1);
            } else {
              __pipeline_wait_prior(0);
            }
            __syncthreads();
            if constexpr (kUseK256Activity) {
              if (shared_k256_activity[tile])
                consume_k256(tile, tile & 1, tile & 1);
            } else {
              consume_k256(tile, tile & 1, tile & 1);
            }
            __syncthreads();
            if constexpr (kS11ProjectionLatePrefetch) {
              if (tile == 0) prefetch_s11_projection_state();
            }
            if constexpr (kS111Fc1VoltagePrefetch) {
              if (tile == 0) prefetch_s111_fc1_voltage();
            }
          }
        }
        if constexpr (kFixedK256Tiles == 0) {
          for (int tile = 0; tile < pipeline_tiles; ++tile) {
            if (tile + 1 < pipeline_tiles) {
              if constexpr (kUseK256Activity) {
                if (shared_k256_activity[tile + 1])
                  issue_k256(tile + 1, (tile + 1) & 1,
                             (tile + 1) & 1, true, true);
              } else {
                issue_k256(tile + 1, (tile + 1) & 1,
                           (tile + 1) & 1, true, true);
              }
              __pipeline_commit();
              __pipeline_wait_prior(1);
            } else {
              __pipeline_wait_prior(0);
            }
            __syncthreads();
            if constexpr (kUseK256Activity) {
              if (shared_k256_activity[tile])
                consume_k256(tile, tile & 1, tile & 1);
            } else {
              consume_k256(tile, tile & 1, tile & 1);
            }
            __syncthreads();
          }
        }
      }
    }
  } else if constexpr (kStages == 2) {
    // Dense path: kt == tile index, no coarse list, no fine flags. Overlap
    // the next tile's copies with the current tile's BMMA work. The trailing
    // __syncthreads keeps a buffer from being reissued while any warp still
    // reads it (tile t+2 reuses tile t's stage).
    if constexpr (FIXED_K_TILES != 0) {
      issue_tile(0, min(2, k256_tiles), 0);
      __pipeline_commit();
#pragma unroll
      for (int t = 0; t < FIXED_K_TILES; ++t) {
        if (t + 1 < FIXED_K_TILES) {
          issue_tile(
              t + 1, min(2, k256_tiles - 2 * (t + 1)), (t + 1) & 1);
          __pipeline_commit();
          __pipeline_wait_prior(1);
        } else {
          __pipeline_wait_prior(0);
        }
        __syncthreads();
        consume_tile(min(2, k256_tiles - 2 * t), t & 1);
        __syncthreads();
      }
    } else {
      if (active_k_tiles > 0) {
        issue_tile(0, min(2, k256_tiles), 0);
        __pipeline_commit();
      }
      for (int t = 0; t < active_k_tiles; ++t) {
        if (t + 1 < active_k_tiles) {
          issue_tile(
              t + 1, min(2, k256_tiles - 2 * (t + 1)), (t + 1) & 1);
          __pipeline_commit();
          __pipeline_wait_prior(1);
        } else {
          __pipeline_wait_prior(0);
        }
        __syncthreads();
        consume_tile(min(2, k256_tiles - 2 * t), t & 1);
        __syncthreads();
      }
    }
  } else {
    if constexpr (FIXED_K_TILES != 0) {
#pragma unroll
      for (int tile_index = 0; tile_index < FIXED_K_TILES; ++tile_index) {
        const int valid_k256 =
            min(2, k256_tiles - 2 * tile_index);
        issue_tile(tile_index, valid_k256, 0);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
        consume_tile(valid_k256, 0);
        __syncthreads();
        if constexpr (kS111Fc1VoltagePrefetch) {
          if (tile_index == 0) prefetch_s111_fc1_voltage();
        }
        if constexpr (!kS107RegisterOwner &&
                      S106_FC1_PREFETCH_MODE == 1) {
          if (tile_index == 0) {
            prefetch_fc1_state(kFc1StateItems / 2, kFc1StateItems);
          }
        } else if constexpr (!kS107RegisterOwner &&
                             S106_FC1_PREFETCH_MODE == 2) {
          if (tile_index == 0) {
            prefetch_fc1_state(0, kFc1StateItems);
          }
        }
      }
    } else {
      for (int tile_index = 0; tile_index < active_k_tiles; ++tile_index) {
        const int kt = kUseCoarseList
                           ? tile_list[(int64_t)storage_m_block * max_tiles +
                                       tile_index]
                           : tile_index;
        if (kt < 0 || kt >= k_tiles) continue;
        const int valid_k256 = min(2, k256_tiles - 2 * kt);

        if (kUseFine && tid < 2 * G::M16 * 2) {
          const int activation_plane = tid / (G::M16 * 2);
          const int local = tid % (G::M16 * 2);
          const int m16 = local >> 1;
          const int k256 = local & 1;
          const int64_t flag_index =
              (int64_t)(m_block * G::M16 + m16) * fine_k_tiles +
              kt * 2 + k256;
          shared_activity[activation_plane][m16][k256] =
              SPARSITY == kSparsitySignAware
                  ? (activation_plane == 0
                         ? positive_fine_flags[flag_index]
                         : negative_fine_flags[flag_index])
                  : fine_flags[flag_index];
        }
        if (kUseFine) __syncthreads();

        issue_tile(kt, valid_k256, 0);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
        consume_tile(valid_k256, 0);
        __syncthreads();
      }
    }
  }

  if constexpr (ACTIVATION_MODE == 2 || ACTIVATION_MODE == 3 ||
                ACTIVATION_MODE == 6 || ACTIVATION_MODE == 7 ||
                ACTIVATION_MODE == 4) {
    if constexpr (ACTIVATION_MODE == 4) {
      if (n_block == 0 && warp_n == 0 && lane == 0) {
        reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(fine_flags))[
            m_block * G::M16 + warp_m] = local_schedule_tag_word;
      }
    }
    // FC2 has exactly twelve N64 CTAs and K3072 has twelve K256 blocks. Map
    // one activation block to each output CTA so state rollback is balanced
    // across the existing grid and requires neither another launch nor a
    // global barrier. The suppressed plane is never loaded by the mainloop;
    // its workspace word may be overwritten naturally by the next FC1 step.
    if constexpr (S9_ROLLBACK && !S9_DEFER_STATE_COMMIT) {
      if (voltage != nullptr && tracer != nullptr && n_block < k256_tiles &&
          (CTA_ROWS != 16 || tid < 128)) {
        const int local_m16 = CTA_ROWS == 16 ? 0 : tid >> 7;
        const int item = CTA_ROWS == 16 ? tid : tid & 127;
        const int row = m_block * CTA_ROWS + local_m16 * 16 + (item >> 3);
        const int word = n_block * 8 + (item & 7);
        if (row < M) {
          int tag;
          bool rollback_needed = true;
          if constexpr (ACTIVATION_MODE == 4) {
            tag = shared_activity[0][local_m16][0];
          } else if constexpr (ACTIVATION_MODE == 6) {
            tag = (shared_s9_tag_words[local_m16] >> (2 * n_block)) & 3u;
          } else if constexpr (ACTIVATION_MODE == 7) {
            const uint32_t raw_tag =
                (dynamic_compute_byte_words[n_block >> 2] >>
                 (8 * (n_block & 3))) &
                0xffu;
            tag = raw_tag & 3u;
            rollback_needed = (raw_tag & 4u) != 0u;
          } else {
            const uint32_t tag_word = reinterpret_cast<const uint32_t*>(
                fine_flags)[m_block * G::M16 + local_m16];
            tag = (tag_word >> (2 * n_block)) & 3u;
          }
          const int64_t block =
              (int64_t)(row >> 7) * k_tiles + (word >> 4);
          const int64_t offset =
              block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
          uint32_t rollback_word = 0;
          int rollback_code = 0;
          if (rollback_needed && tag == 1) {
            rollback_word = n_frag[offset];
            rollback_code = -1;
          } else if (rollback_needed && tag == 2) {
            rollback_word = p_frag[offset];
            rollback_code = 1;
          }
          __half* half_voltage = reinterpret_cast<__half*>(voltage);
          int8_t* int8_tracer = static_cast<int8_t*>(tracer);
          while (rollback_word != 0) {
            const int bit = __ffs(rollback_word) - 1;
            rollback_word &= rollback_word - 1;
            const int column = word * 32 + bit;
            const int64_t state_index = (int64_t)row * K + column;
            half_voltage[state_index] = __hadd(
                half_voltage[state_index], __int2half_rn(rollback_code));
            int8_tracer[state_index] = static_cast<int8_t>(
                static_cast<int>(int8_tracer[state_index]) - rollback_code);
          }
        }
      }
    }
  }

  if constexpr (STBIF_FP16_TRANSPOSE) {
    const __half* half_weight_scale =
        reinterpret_cast<const __half*>(weight_scale);
    const __half* half_bias = reinterpret_cast<const __half*>(bias);
    __half* half_voltage = reinterpret_cast<__half*>(voltage);
    int8_t* int8_tracer = static_cast<int8_t*>(tracer);
    const __half activation_scale_half = __float2half(activation_scale);
    const __half inverse_threshold_half = __float2half(stbif_threshold);
    const __half2 activation_scale2 =
        __halves2half2(activation_scale_half, activation_scale_half);
    const __half zero = __ushort_as_half(0x0000);
    const __half one = __ushort_as_half(0x3c00);
    const __half2 zero2 = __halves2half2(zero, zero);
    const int group = lane >> 2;
    const int thread_in_group = lane & 3;
    const int output_k_tiles = N / BK_BITS;
    if constexpr (kS107RegisterOwner) {
      uint32_t row0_n8[2];
      uint32_t row1_n8[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int source_column =
            n_block * G::BN + warp_n * 16 + j * 8 +
            2 * thread_in_group;
        const __half2 scale = __hmul2(
            activation_scale2,
            *reinterpret_cast<const __half2*>(half_weight_scale +
                                              source_column));
        const __half2 bias2 =
            has_bias ? *reinterpret_cast<const __half2*>(half_bias +
                                                         source_column)
                     : zero2;
        const __half2 value0 = __hadd2(
            __hmul2(__halves2half2(__int2half_rn(total[0][j][0]),
                                   __int2half_rn(total[0][j][1])),
                    scale),
            bias2);
        const __half2 value1 = __hadd2(
            __hmul2(__halves2half2(__int2half_rn(total[0][j][2]),
                                   __int2half_rn(total[0][j][3])),
                    scale),
            bias2);
        row0_n8[j] = *reinterpret_cast<const uint32_t*>(&value0);
        row1_n8[j] = *reinterpret_cast<const uint32_t*>(&value1);
      }
      const S10Half4 input0 = s10_unpack_half4(
          kS11PermutedOwner
              ? s11_reorder_row_half4(row0_n8[0], row0_n8[1])
              : s107_reorder_row_half4(row0_n8[0], row0_n8[1]));
      const S10Half4 input1 = s10_unpack_half4(
          kS11PermutedOwner
              ? s11_reorder_row_half4(row1_n8[0], row1_n8[1])
              : s107_reorder_row_half4(row1_n8[0], row1_n8[1]));
      const int lane_in_group = lane & 3;
      const int owner_slot =
          kS11PermutedOwner ? s11_owner_slot() : lane_in_group;
      const int local_column = warp_n * 16 + owner_slot * 4;
      const int column = n_block * G::BN + local_column;
      const __half2 inverse2 = __halves2half2(
          inverse_threshold_half, inverse_threshold_half);

      const auto consume_row = [&](int row, S10Half4 input,
                                   int state_item) {
        uint32_t codes = 0;
        uint32_t positive_bytes = 0;
        uint32_t negative_bytes = 0;
        if (row < M) {
          const int index = row * 3072 + column;
          __half2 voltage01;
          __half2 voltage23;
          uint32_t old_trace = 0;
          if constexpr (FC1_STATE_MODE == 1) {
            const __half initial = __ushort_as_half(0x3800);
            voltage01 = __halves2half2(initial, initial);
            voltage23 = voltage01;
          } else if constexpr (FC1_STATE_MODE == 2) {
            // The mature row-major scalar prefetch does not match the new
            // lane mapping. Use one coalesced half4 state load per owner.
            const S10Half4 previous = s10_unpack_half4(
                kS111Fc1VoltagePrefetch
                    ? s111_fc1_voltage[state_item]
                    : qkv_s10_load_voltage64(half_voltage + index));
            voltage01 = previous.low;
            voltage23 = previous.high;
            old_trace = *reinterpret_cast<const uint32_t*>(
                int8_tracer + index);
          } else if (initialize_state) {
            const __half initial = __ushort_as_half(0x3800);
            voltage01 = __halves2half2(initial, initial);
            voltage23 = voltage01;
          } else {
            const S10Half4 previous = s10_unpack_half4(
                qkv_s10_load_voltage64(half_voltage + index));
            voltage01 = previous.low;
            voltage23 = previous.high;
            old_trace = *reinterpret_cast<const uint32_t*>(
                int8_tracer + index);
          }
          const __half2 accumulated01 =
              __hadd2(voltage01, __hmul2(input.low, inverse2));
          const __half2 accumulated23 =
              __hadd2(voltage23, __hmul2(input.high, inverse2));
          const stbif_vec4::HalfUpdate next =
              stbif_vec4::update_half_voltage(
                  accumulated01, accumulated23, old_trace, 0, 2);
          qkv_s10_store_voltage64(
              half_voltage + index,
              s10_pack_half4(next.voltage01, next.voltage23));
          if constexpr ((S106_FLAGS & 4) != 0 && FC1_STATE_MODE == 2) {
            if (next.state.trace != old_trace) {
              *reinterpret_cast<uint32_t*>(int8_tracer + index) =
                  next.state.trace;
            }
          } else {
            *reinterpret_cast<uint32_t*>(int8_tracer + index) =
                next.state.trace;
          }
          codes = next.state.codes;
          positive_bytes = next.state.positive;
          negative_bytes = next.state.negative;
        }
        const S107PackedNibble packed = kS11PermutedOwner
            ? s11_pack_predicates4(positive_bytes, negative_bytes)
            : s107_pack_code4(codes);
        if (lane_in_group == 0 && row < M) {
          const int word = n_block * kOutputWordsPerRow + (warp_n >> 1);
          s107_store_packed_a2_half(
              output_positive, output_negative, output_k_tiles,
              row, word, warp_n & 1, packed);
        }
        (void)state_item;
      };
      const int row0 = m_block * CTA_ROWS + warp_m * 16 + group;
      consume_row(row0, input0, 0);
      consume_row(row0 + 8, input1, 1);

      if constexpr (FC1_TAIL_ZERO_FAST) {
        const int launched_rows = static_cast<int>(gridDim.y) * CTA_ROWS;
        const int padded_rows = ((M + BM - 1) / BM) * BM;
        const int words_per_row = output_k_tiles * (BK_BITS / 32);
        const int padding_words =
            (padded_rows - launched_rows) * words_per_row;
        const int linear_cta =
            static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
            static_cast<int>(blockIdx.x);
        const int padding_stride = static_cast<int>(gridDim.x) *
            static_cast<int>(gridDim.y) * kThreads;
        for (int padding_index = linear_cta * kThreads + tid;
             padding_index < padding_words;
             padding_index += padding_stride) {
          const int row = launched_rows + padding_index / words_per_row;
          const int word = padding_index % words_per_row;
          const int64_t block =
              static_cast<int64_t>(row >> 7) * output_k_tiles + (word >> 4);
          const int64_t offset =
              block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
          output_positive[offset] = 0;
          output_negative[offset] = 0;
        }
      }
      return;
    }
#pragma unroll
    for (int j = 0; j < G::NT; ++j) {
      const int row0 =
          m_block * CTA_ROWS + warp_m * 16 + group;
      const int row1 = row0 + 8;
      const int local_col0 =
          warp_n * (G::NT * 8) + j * 8 + 2 * thread_in_group;
      const int col0 = n_block * G::BN + local_col0;
      const __half2 scale = __hmul2(
          activation_scale2,
          *reinterpret_cast<const __half2*>(half_weight_scale + col0));
      const __half2 bias2 =
          has_bias
              ? *reinterpret_cast<const __half2*>(half_bias + col0)
              : zero2;
      if (row0 < M) {
        const __half2 integer_value = __halves2half2(
            __int2half_rn(total[0][j][0]),
            __int2half_rn(total[0][j][1]));
        const __half2 input_delta =
            __hadd2(__hmul2(integer_value, scale), bias2);
        *reinterpret_cast<__half2*>(
            shared_half_values +
            (row0 - m_block * CTA_ROWS) * kTransposeStride + local_col0) =
            input_delta;
      }
      if (row1 < M) {
        const __half2 integer_value = __halves2half2(
            __int2half_rn(total[0][j][2]),
            __int2half_rn(total[0][j][3]));
        const __half2 input_delta =
            __hadd2(__hmul2(integer_value, scale), bias2);
        *reinterpret_cast<__half2*>(
            shared_half_values +
            (row1 - m_block * CTA_ROWS) * kTransposeStride + local_col0) =
            input_delta;
      }
    }

    // Remap BMMA's fragment ownership into row-major half2 values. The
    // consumer warp then owns one contiguous 32-channel row half, so both
    // persistent state IO and the final ballot pack are coalesced.
    if constexpr ((S106_FLAGS & 8) != 0) {
      // Each M16N32 output slab is produced and consumed by exactly two
      // adjacent N16 warps. Independent named barriers let a ready slab enter
      // its neuron tail without waiting for the other three slabs.
      const int pair_barrier = 3 + warp_m * 2 + (warp_n >> 1);
      asm volatile("bar.sync %0, 64;" : : "r"(pair_barrier) : "memory");
    } else {
      __syncthreads();
    }
    // S9.2 gated commit: one CTA owns the complete M16xK256 scheduling
    // block. Candidate spikes and pre-reset state stay on chip until the tag
    // is known, then voltage/tracer are written exactly once with the gated
    // spike. FC2 therefore consumes packed spikes without any state RMW.
    if constexpr (S9_FC1_SCHEDULE &&
                  (CTA_ROWS == 16 || CTA_ROWS == 32) &&
                  CTA_COLS == 256 &&
                  S9_DEFER_STATE_COMMIT && !S9_LAZY_RETAINED_COMMIT) {
      constexpr int kWordsPerBlock = CTA_ROWS * kOutputWordsPerRow;
      uint32_t* shared_candidate_positive = shared_sparse_words;
      uint32_t* shared_candidate_negative =
          shared_candidate_positive + kWordsPerBlock;
      int8_t* shared_old_tracer = reinterpret_cast<int8_t*>(
          shared_candidate_negative + kWordsPerBlock);
      int warp_positive_count = 0;
      int warp_negative_count = 0;

#pragma unroll
      for (int row_in_m16 = 0; row_in_m16 < 16; ++row_in_m16) {
        const int local_m16 = warp_m;
        const int local_row = local_m16 * 16 + row_in_m16;
        const int row = m_block * CTA_ROWS + local_row;
        const int local_column = warp_n * 32 + lane;
        const int64_t state_index =
            (int64_t)row * N + n_block * G::BN + local_column;
        int old_tracer = 0;
        __half old_voltage = __ushort_as_half(0x3800);
        int code = 0;
        if (row < M) {
          if constexpr (FC1_STATE_MODE == 2) {
            old_voltage = prefetched_voltage[row_in_m16];
            old_tracer = prefetched_tracer[row_in_m16];
          } else if constexpr (FC1_STATE_MODE == 0) {
            old_voltage = initialize_state ? __ushort_as_half(0x3800)
                                           : half_voltage[state_index];
            old_tracer = initialize_state
                             ? 0
                             : static_cast<int>(int8_tracer[state_index]);
          }
          const __half accumulated = __hadd(
              old_voltage,
              __hmul(
                  shared_half_values[local_row * kTransposeStride +
                                     local_column],
                  inverse_threshold_half));
          shared_half_values[local_row * kTransposeStride + local_column] =
              accumulated;
          shared_old_tracer[local_row * G::BN + local_column] =
              static_cast<int8_t>(old_tracer);
          if (__hge(accumulated, one) && old_tracer < 2) {
            code = 1;
          } else if (__hlt(accumulated, zero) && old_tracer > 0) {
            code = -1;
          }
        }
        const uint32_t positive_word =
            __ballot_sync(0xffffffffu, code > 0);
        const uint32_t negative_word =
            __ballot_sync(0xffffffffu, code < 0);
        if (lane == 0) {
          const int shared_word =
              local_row * kOutputWordsPerRow + warp_n;
          shared_candidate_positive[shared_word] = positive_word;
          shared_candidate_negative[shared_word] = negative_word;
          warp_positive_count += __popc(positive_word);
          warp_negative_count += __popc(negative_word);
        }
      }
      if (lane == 0) {
        shared_s9_warp_counts[0][warp] =
            static_cast<uint32_t>(warp_positive_count);
        shared_s9_warp_counts[1][warp] =
            static_cast<uint32_t>(warp_negative_count);
      }
      __syncthreads();
      if (tid < G::M16) {
        const int local_m16 = tid;
        int positive_count = 0;
        int negative_count = 0;
#pragma unroll
        for (int local_warp = 0; local_warp < 8; ++local_warp) {
          const int source_warp = local_m16 * 8 + local_warp;
          positive_count += shared_s9_warp_counts[0][source_warp];
          negative_count += shared_s9_warp_counts[1][source_warp];
        }
        const int nonzero = positive_count + negative_count;
        const int tag =
            nonzero == 0
                ? 0
                : (nonzero < 512
                       ? (positive_count >= negative_count ? 1 : 2)
                       : 3);
        shared_activity[0][local_m16][0] = static_cast<uint8_t>(tag);
        const int global_m16 = m_block * G::M16 + local_m16;
        if (global_m16 < (M + 15) / 16) {
          output_s9_density_tags[
              (int64_t)global_m16 * (N / 256) + n_block] =
              static_cast<uint8_t>(tag);
        }
      }
      __syncthreads();
      const int tag = static_cast<int>(shared_activity[0][warp_m][0]);

#pragma unroll
      for (int row_in_m16 = 0; row_in_m16 < 16; ++row_in_m16) {
        const int local_row = warp_m * 16 + row_in_m16;
        const int row = m_block * CTA_ROWS + local_row;
        const int local_column = warp_n * 32 + lane;
        const int shared_word =
            local_row * kOutputWordsPerRow + warp_n;
        uint32_t positive_word = shared_candidate_positive[shared_word];
        uint32_t negative_word = shared_candidate_negative[shared_word];
        if ((tag & 1) == 0) positive_word = 0;
        if ((tag & 2) == 0) negative_word = 0;
        const int gated_code =
            static_cast<int>((positive_word >> lane) & 1u) -
            static_cast<int>((negative_word >> lane) & 1u);
        if (row < M) {
          const int64_t state_index =
              (int64_t)row * N + n_block * G::BN + local_column;
          const __half code_half =
              gated_code > 0
                  ? one
                  : (gated_code < 0 ? __hneg(one) : zero);
          half_voltage[state_index] = __hsub(
              shared_half_values[local_row * kTransposeStride + local_column],
              code_half);
          int8_tracer[state_index] = static_cast<int8_t>(
              static_cast<int>(
                  shared_old_tracer[local_row * G::BN + local_column]) +
              gated_code);
        }
        if (lane == 0) {
          const int word = n_block * kOutputWordsPerRow + warp_n;
          const int64_t block =
              (int64_t)(row >> 7) * output_k_tiles + (word >> 4);
          const int64_t offset =
              block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
          output_positive[offset] = positive_word;
          output_negative[offset] = negative_word;
        }
      }
      return;
    }

    constexpr int kGroup = S10_PACKED_STBIF ? 2 : 4;
    constexpr int kStbifIterations = kFc1StateItems;
    int s9_positive_count = 0;
    int s9_negative_count = 0;
#pragma unroll
    for (int base = 0; base < kStbifIterations; base += kGroup) {
      __half group_input[kGroup];
      __half group_voltage[kGroup];
      int group_tracer[kGroup];
      int64_t group_index[kGroup];
      bool group_active[kGroup];
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        const int iteration = base + g;
        const int item =
            (S106_FLAGS & 8) != 0
                ? ((warp_m * 16 + (warp_n & 1) * 8 + iteration) *
                       kOutputWordsPerRow +
                   (warp_n >> 1))
                : ((S9_FC1_SCHEDULE && CTA_COLS == 64)
                ? ((warp >> 2) * 32 + (warp & 3) + iteration * 4)
                : (warp + iteration * (kThreads / 32)));
        const int local_row = item / kOutputWordsPerRow;
        const int local_word = item % kOutputWordsPerRow;
        const int row = m_block * CTA_ROWS + local_row;
        const int local_column = local_word * 32 + lane;
        group_active[g] = row < M;
        if (group_active[g]) {
          const int64_t index =
              (int64_t)row * N + n_block * G::BN + local_column;
          group_index[g] = index;
          group_input[g] =
              shared_half_values[local_row * kTransposeStride + local_column];
          if constexpr (FC1_STATE_MODE == 1) {
            group_voltage[g] = __ushort_as_half(0x3800);
            group_tracer[g] = 0;
          } else if constexpr (FC1_STATE_MODE == 2) {
            group_voltage[g] = prefetched_voltage[iteration];
            group_tracer[g] = prefetched_tracer[iteration];
          } else {
            group_voltage[g] =
                initialize_state ? __ushort_as_half(0x3800)
                                 : half_voltage[index];
            group_tracer[g] =
                initialize_state ? 0 : static_cast<int>(int8_tracer[index]);
          }
          if constexpr (S9_NEXT_FC1_ROLLBACK ||
                        S9_LAZY_RETAINED_COMMIT) {
            const int word = n_block * kOutputWordsPerRow + local_word;
            const int64_t previous_block =
                (int64_t)(row >> 7) * output_k_tiles + (word >> 4);
            const int64_t previous_offset =
                previous_block * FRAG_A_BLOCK +
                frag_off_A(row & 127, word & 15);
            const uint32_t previous_tag = previous_fc1_tag & 3u;
            if constexpr (S9_LAZY_RETAINED_COMMIT) {
              uint32_t positive_word = 0;
              uint32_t negative_word = 0;
              if (!initialize_state && lane == 0) {
                if (previous_tag == 1 || previous_tag == 3)
                  positive_word = output_positive[previous_offset];
                if (previous_tag == 2 || previous_tag == 3)
                  negative_word = output_negative[previous_offset];
              }
              positive_word =
                  __shfl_sync(0xffffffffu, positive_word, 0);
              negative_word =
                  __shfl_sync(0xffffffffu, negative_word, 0);
              const int retained_code =
                  static_cast<int>((positive_word >> lane) & 1u) -
                  static_cast<int>((negative_word >> lane) & 1u);
              if (retained_code != 0) {
                group_voltage[g] = __hsub(
                    group_voltage[g], __int2half_rn(retained_code));
                group_tracer[g] += retained_code;
              }
            } else {
              uint32_t source_word = 0;
              if (lane == 0) {
                if (previous_tag == 1) {
                  source_word = output_negative[previous_offset];
                } else if (previous_tag == 2) {
                  source_word = output_positive[previous_offset];
                }
              }
              source_word = __shfl_sync(0xffffffffu, source_word, 0);
              if ((source_word >> lane) & 1u) {
                const int rollback_code = previous_tag == 1 ? -1 : 1;
                group_voltage[g] = __hadd(
                    group_voltage[g], __int2half_rn(rollback_code));
                group_tracer[g] -= rollback_code;
              }
            }
          }
        } else if constexpr (S10_PACKED_STBIF) {
          // Give the packed path defined values for padded rows. active_bytes
          // masks them before state generation and the stores stay predicated.
          group_input[g] = zero;
          group_voltage[g] = zero;
          group_tracer[g] = 0;
          group_index[g] = 0;
        }
      }

      if constexpr (S10_PACKED_STBIF) {
        const __half2 input01 =
            __halves2half2(group_input[0], group_input[1]);
        const __half2 voltage01 =
            __halves2half2(group_voltage[0], group_voltage[1]);
        const __half2 inverse2 = __halves2half2(
            inverse_threshold_half, inverse_threshold_half);
        const __half2 accumulated01 =
            __hadd2(voltage01, __hmul2(input01, inverse2));
        const __half accumulated[2] = {
            __low2half(accumulated01), __high2half(accumulated01)};
        uint32_t s111_positive_words[kGroup];
        uint32_t s111_negative_words[kGroup];
        int s111_output_offsets[kGroup];

#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
          const int iteration = base + g;
          const int item = warp + iteration * (kThreads / 32);
          const int local_row = item / kOutputWordsPerRow;
          const int local_word = item % kOutputWordsPerRow;
          const int row = m_block * CTA_ROWS + local_row;
          int code = 0;
          if (group_active[g]) {
            if constexpr (kS12Fc1PositiveOnly) {
              // T1 starts from tracer=0, so the negative transition is
              // mathematically unreachable.  Keep voltage/tracer updates
              // identical while deleting the dead predicate/ballot plane.
              code = static_cast<int>(__hge(accumulated[g], one));
            } else {
              if (__hge(accumulated[g], one) && group_tracer[g] < 2) {
                code = 1;
              } else if (__hlt(accumulated[g], zero) && group_tracer[g] > 0) {
                code = -1;
              }
            }
            const __half code_half =
                code > 0 ? one : (code < 0 ? __hneg(one) : zero);
            half_voltage[group_index[g]] =
                __hsub(accumulated[g], code_half);
            int8_tracer[group_index[g]] =
                static_cast<int8_t>(group_tracer[g] + code);
          }
          const uint32_t positive_word =
              __ballot_sync(0xffffffffu, code > 0);
          uint32_t negative_word = 0;
          if constexpr (!kS12Fc1PositiveOnly) {
            negative_word = __ballot_sync(0xffffffffu, code < 0);
          }
          if (lane == 0) {
            const int word = n_block * kOutputWordsPerRow + local_word;
            const int block =
                (row >> 7) * output_k_tiles + (word >> 4);
            const int offset =
                block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
            if constexpr (kS111Fc1InitStore) {
              s111_positive_words[g] = positive_word;
              s111_negative_words[g] = negative_word;
              s111_output_offsets[g] = offset;
            } else {
              output_positive[offset] = positive_word;
              if constexpr (!kS12Fc1PositiveOnly) {
                output_negative[offset] = negative_word;
              }
            }
          }
        }
        if constexpr (kS111Fc1InitStore) {
          if (lane == 0) {
            // The reordered pair is (row, row+8). frag_off_A places these
            // halves in adjacent words, so one aligned 64-bit store replaces
            // two scalar stores for each P/N plane.
            const uint64_t positive_pair =
                static_cast<uint64_t>(s111_positive_words[0]) |
                (static_cast<uint64_t>(s111_positive_words[1]) << 32);
            const uint64_t negative_pair =
                static_cast<uint64_t>(s111_negative_words[0]) |
                (static_cast<uint64_t>(s111_negative_words[1]) << 32);
            *reinterpret_cast<uint64_t*>(
                output_positive + s111_output_offsets[0]) = positive_pair;
            if constexpr (!kS12Fc1PositiveOnly) {
              *reinterpret_cast<uint64_t*>(
                  output_negative + s111_output_offsets[0]) = negative_pair;
            }
          }
        }
      } else {
        uint32_t s111_positive_words[kGroup];
        uint32_t s111_negative_words[kGroup];
        int s111_output_offsets[kGroup];
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
          const int iteration = base + g;
          const int item =
              (S106_FLAGS & 8) != 0
                  ? ((warp_m * 16 + (warp_n & 1) * 8 + iteration) *
                         kOutputWordsPerRow +
                     (warp_n >> 1))
                  : ((S9_FC1_SCHEDULE && CTA_COLS == 64)
                  ? ((warp >> 2) * 32 + (warp & 3) + iteration * 4)
                  : (warp + iteration * 8));
          const int local_row = item / kOutputWordsPerRow;
          const int local_word = item % kOutputWordsPerRow;
          const int row = m_block * CTA_ROWS + local_row;
          int code = 0;
          if (group_active[g]) {
            const __half accumulated = __hadd(
                group_voltage[g],
                __hmul(group_input[g], inverse_threshold_half));
            if constexpr (FC1_STATE_MODE == 1 &&
                          ((S106_FLAGS & 32) != 0 ||
                           kS12Fc1PositiveOnly)) {
              code = static_cast<int>(__hge(accumulated, one));
            } else {
              if (__hge(accumulated, one) && group_tracer[g] < 2) {
                code = 1;
              } else if (__hlt(accumulated, zero) && group_tracer[g] > 0) {
                code = -1;
              }
            }
            const __half code_half =
                code > 0 ? one : (code < 0 ? __hneg(one) : zero);
            if constexpr (S9_FC1_SCHEDULE && S9_DEFER_STATE_COMMIT) {
              half_voltage[group_index[g]] = accumulated;
              int8_tracer[group_index[g]] =
                  static_cast<int8_t>(group_tracer[g]);
            } else {
              half_voltage[group_index[g]] = __hsub(accumulated, code_half);
              if constexpr ((S106_FLAGS & 4) != 0 &&
                            FC1_STATE_MODE == 2) {
                if (code != 0) {
                  int8_tracer[group_index[g]] =
                      static_cast<int8_t>(group_tracer[g] + code);
                }
              } else {
                int8_tracer[group_index[g]] =
                    static_cast<int8_t>(group_tracer[g] + code);
              }
            }
          }
          const uint32_t positive_word =
              __ballot_sync(0xffffffffu, code > 0);
          uint32_t negative_word = 0;
          if constexpr (!(FC1_STATE_MODE == 1 &&
                          ((S106_FLAGS & 32) != 0 ||
                           kS12Fc1PositiveOnly))) {
            negative_word = __ballot_sync(0xffffffffu, code < 0);
          }
          if (lane == 0) {
            const int word = n_block * kOutputWordsPerRow + local_word;
            const int64_t block =
                (int64_t)(row >> 7) * output_k_tiles + (word >> 4);
            const int64_t offset =
                block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
            if constexpr (kS111Fc1InitStore) {
              s111_positive_words[g] = positive_word;
              s111_negative_words[g] = negative_word;
              s111_output_offsets[g] = static_cast<int>(offset);
            } else {
              output_positive[offset] = positive_word;
              if constexpr (!kS12Fc1PositiveOnly) {
                output_negative[offset] = negative_word;
              }
            }
            if constexpr (S9_FC1_SCHEDULE) {
              s9_positive_count += __popc(positive_word);
              s9_negative_count += __popc(negative_word);
            } else if constexpr (S8_SEGMENT_PACK || S81_K64_FLAGS ||
                                 S8_ROW_SLAB_PACK || S83_ROW_SLAB_PACK) {
              const int shared_word = local_row * 2 + local_word;
              shared_sparse_words[shared_word] = positive_word;
              shared_sparse_words[CTA_ROWS * 2 + shared_word] =
                  negative_word;
            }
          }
        }
        if constexpr (kS111Fc1InitStore) {
          if (lane == 0) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
              const int low = pair;
              const int high = pair + 2;
              const uint64_t positive_pair =
                  static_cast<uint64_t>(s111_positive_words[low]) |
                  (static_cast<uint64_t>(s111_positive_words[high]) << 32);
              const uint64_t negative_pair =
                  static_cast<uint64_t>(s111_negative_words[low]) |
                  (static_cast<uint64_t>(s111_negative_words[high]) << 32);
              *reinterpret_cast<uint64_t*>(
                  output_positive + s111_output_offsets[low]) = positive_pair;
              if constexpr (!kS12Fc1PositiveOnly) {
                *reinterpret_cast<uint64_t*>(
                    output_negative + s111_output_offsets[low]) =
                    negative_pair;
              }
            }
          }
        }
      }
    }

    // S10.1 clips fully padded row CTAs from the launch.  The T1
    // specialization canonicalizes the untouched PackedA2 tail once; steady
    // timesteps then leave those persistent zero words unchanged.  Spreading
    // the stores over all live CTAs avoids both a second kernel launch and a
    // branch in the valid GEMM mainloop.
    if constexpr (FC1_TAIL_ZERO_FAST) {
      const int launched_rows = static_cast<int>(gridDim.y) * CTA_ROWS;
      const int padded_rows = ((M + BM - 1) / BM) * BM;
      const int words_per_row = output_k_tiles * (BK_BITS / 32);
      const int padding_words =
          (padded_rows - launched_rows) * words_per_row;
      const int linear_cta =
          static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
          static_cast<int>(blockIdx.x);
      const int padding_stride =
          static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y) *
          kThreads;
      for (int padding_index = linear_cta * kThreads + tid;
           padding_index < padding_words;
           padding_index += padding_stride) {
        const int row = launched_rows + padding_index / words_per_row;
        const int word = padding_index % words_per_row;
        const int64_t block =
            static_cast<int64_t>(row >> 7) * output_k_tiles + (word >> 4);
        const int64_t offset =
            block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
        output_positive[offset] = 0;
        if constexpr (!kS12Fc1PositiveOnly) {
          output_negative[offset] = 0;
        }
      }
    }

    if constexpr (S9_FC1_SCHEDULE) {
      if (lane == 0) {
        shared_sparse_words[warp * 2] =
            static_cast<uint32_t>(s9_positive_count);
        shared_sparse_words[warp * 2 + 1] =
            static_cast<uint32_t>(s9_negative_count);
      }
      __syncthreads();
      if (tid < G::M16) {
        const int local_m16 = tid;
        constexpr int kWarpsPerM16 = (kThreads / 32) / G::M16;
        int positive_count = 0;
        int negative_count = 0;
#pragma unroll
        for (int local_warp = 0; local_warp < kWarpsPerM16; ++local_warp) {
          const int source_warp = local_m16 * kWarpsPerM16 + local_warp;
          positive_count += shared_sparse_words[source_warp * 2];
          negative_count += shared_sparse_words[source_warp * 2 + 1];
        }
        const int global_m16 = m_block * G::M16 + local_m16;
        if (global_m16 < (M + 15) / 16) {
          const int k256 = n_block / (256 / G::BN);
          uint32_t* block_state =
              output_s9_block_state +
              (int64_t)global_m16 * (N / 256) + k256;
          const uint32_t contribution =
              static_cast<uint32_t>(positive_count) |
              (static_cast<uint32_t>(negative_count) << 13) |
              (1u << 26);
          const uint32_t old = atomicAdd(block_state, contribution);
          const int arrival = static_cast<int>((old >> 26) & 7u);
          if (arrival == (256 / G::BN) - 1) {
            const uint32_t total = old + contribution;
            const int positive = static_cast<int>(total & 0x1fffu);
            const int negative =
                static_cast<int>((total >> 13) & 0x1fffu);
            const int nonzero = positive + negative;
            const int tag =
                nonzero == 0
                    ? 0
                    : (nonzero < 512
                           ? (positive >= negative ? 1 : 2)
                           : 3);
            const bool rollback_needed =
                (tag == 1 && negative != 0) ||
                (tag == 2 && positive != 0);
            output_s9_density_tags[
                (int64_t)global_m16 * (N / 256) + k256] =
                static_cast<uint8_t>(tag | (rollback_needed ? 4 : 0));
            *block_state = 0;
          }
        }
      }
    }
    if constexpr (S8_SEGMENT_PACK || S81_K64_FLAGS ||
                  S8_ROW_SLAB_PACK || S83_ROW_SLAB_PACK) {
      __syncthreads();
    }
    if constexpr (S81_K64_FLAGS) {
      bool s81_tile_active = false;
      if (warp < CTA_ROWS / 16) {
        const int local_row = warp * 16 + (lane >> 1);
        const int local_word = lane & 1;
        const int shared_word = local_row * 2 + local_word;
        const bool active =
            (shared_sparse_words[shared_word] |
             shared_sparse_words[CTA_ROWS * 2 + shared_word]) != 0;
        const uint32_t active_lanes =
            __ballot_sync(0xffffffffu, active);
        s81_tile_active = active_lanes != 0;
        if (lane == 0) {
          const int global_m16 = m_block * (CTA_ROWS / 16) + warp;
          output_s81_k64_flags[
              (int64_t)global_m16 * (N / 64) + n_block] =
              s81_tile_active;
        }
      }
      // Materialize the exact A-register order consumed by
      // mma.m16n8k64.s4.s4. All-zero tiles retain stale fragment storage:
      // their zero bitmap prevents the consumer from reading it.
      if (tid < G::M16 * 32 && s81_tile_active) {
        const int local_m16 = tid >> 5;
        const int fragment_lane = tid & 31;
        const int token = fragment_lane >> 2;
        const int k_lane = fragment_lane & 3;
        uint32_t fragment[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int subgroup = 0; subgroup < 2; ++subgroup) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int local_row =
                local_m16 * 16 + subgroup * 8 + token;
            const uint32_t positive_word =
                shared_sparse_words[local_row * 2 + half];
            const uint32_t negative_word =
                shared_sparse_words[CTA_ROWS * 2 + local_row * 2 + half];
            uint32_t packed_activation = 0u;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
              const int bit = k_lane * 8 + item;
              const uint32_t positive =
                  (positive_word >> bit) & 1u;
              const uint32_t negative =
                  (negative_word >> bit) & 1u;
              const uint32_t code =
                  positive != 0u ? 1u : (negative != 0u ? 0x0fu : 0u);
              packed_activation |= code << (item * 4);
            }
            fragment[half * 2 + subgroup] = packed_activation;
          }
        }
        const int global_m16 = m_block * G::M16 + local_m16;
        const int k64_tiles = N / 64;
        const int64_t output_index =
            (((int64_t)global_m16 * k64_tiles + n_block) * 32 +
             fragment_lane) *
            4;
        *reinterpret_cast<uint4*>(
            output_s81_int4_fragments + output_index) =
            make_uint4(
                fragment[0], fragment[1], fragment[2], fragment[3]);
      }
    }
    if constexpr (S8_SEGMENT_PACK) {
      const int local_group = warp >> 1;
      const int local_segment = warp & 1;
      uint32_t positive_mask = 0;
      uint32_t negative_mask = 0;
#pragma unroll
      for (int row_in_group = 0; row_in_group < 8; ++row_in_group) {
        const int local_row = local_group * 8 + row_in_group;
        const int shared_word = local_row * 2 + local_segment;
        positive_mask |=
            ((shared_sparse_words[shared_word] >> lane) & 1u)
            << row_in_group;
        negative_mask |=
            ((shared_sparse_words[CTA_ROWS * 2 + shared_word] >> lane) &
             1u)
            << row_in_group;
      }
      const bool active = (positive_mask | negative_mask) != 0;
      const uint32_t active_lanes =
          __ballot_sync(0xffffffffu, active);
      const int rank =
          __popc(active_lanes & ((1u << lane) - 1u));
      const int global_group =
          m_block * (CTA_ROWS / 8) + local_group;
      const int segment_count = N / 32;
      const int global_segment =
          n_block * 2 + local_segment;
      const int64_t segment_index =
          (int64_t)global_group * segment_count + global_segment;
      const bool valid_group = global_group < (M + 7) / 8;
      if (lane == 0 && valid_group) {
        output_s8_segment_counts[segment_index] =
            __popc(active_lanes);
      }
      if (active && valid_group) {
        const uint32_t k =
            static_cast<uint32_t>(global_segment * 32 + lane);
        output_s8_segment_entries[segment_index * 32 + rank] =
            k | (positive_mask << 12) | (negative_mask << 20);
      }
    }
    if constexpr (S8_ROW_SLAB_PACK) {
      // The previous FC2 consumer clears this header before the next producer
      // can launch on the same stream. Each K64 CTA only reserves its compact
      // output interval; no per-CTA ready polling is needed.
      constexpr uint32_t kRowCountMask = 0x0000ffffu;
      if (warp < CTA_ROWS / 8) {
        const int local_group = warp;
        uint32_t positive_mask[2] = {0u, 0u};
        uint32_t negative_mask[2] = {0u, 0u};
        uint32_t active_lanes[2] = {0u, 0u};
        int segment_nnz[2] = {0, 0};
#pragma unroll
        for (int local_segment = 0; local_segment < 2; ++local_segment) {
#pragma unroll
          for (int row_in_group = 0; row_in_group < 8; ++row_in_group) {
            const int local_row = local_group * 8 + row_in_group;
            const int shared_word = local_row * 2 + local_segment;
            positive_mask[local_segment] |=
                ((shared_sparse_words[shared_word] >> lane) & 1u)
                << row_in_group;
            negative_mask[local_segment] |=
                ((shared_sparse_words[
                      CTA_ROWS * 2 + shared_word] >> lane) & 1u)
                << row_in_group;
          }
          const bool active =
              (positive_mask[local_segment] |
               negative_mask[local_segment]) != 0;
          active_lanes[local_segment] =
              __ballot_sync(0xffffffffu, active);
          segment_nnz[local_segment] =
              __popc(active_lanes[local_segment]);
        }
        const int global_group =
            m_block * (CTA_ROWS / 8) + local_group;
        const bool valid_group = global_group < (M + 7) / 8;
        int row_base = 0;
        if (lane == 0 && valid_group) {
          uint32_t* header = output_s8_row_headers + global_group;
          row_base = static_cast<int>(
              atomicAdd(
                  header,
                  static_cast<uint32_t>(
                      segment_nnz[0] + segment_nnz[1])) &
              kRowCountMask);
        }
        row_base = __shfl_sync(0xffffffffu, row_base, 0);
#pragma unroll
        for (int local_segment = 0; local_segment < 2; ++local_segment) {
          const bool active =
              (active_lanes[local_segment] & (1u << lane)) != 0u;
          const int rank = __popc(
              active_lanes[local_segment] & ((1u << lane) - 1u));
          if (active && valid_group) {
            const int global_segment = n_block * 2 + local_segment;
            const uint32_t k =
                static_cast<uint32_t>(global_segment * 32 + lane);
            output_s8_row_entries[
                (int64_t)global_group * N + row_base +
                (local_segment == 0 ? 0 : segment_nnz[0]) + rank] =
                k | (positive_mask[local_segment] << 12) |
                (negative_mask[local_segment] << 20);
          }
        }
      }
    }
    if constexpr (S83_ROW_SLAB_PACK) {
      // Warp 0/1 encode the two K32 halves of this FC1 M32xN64 CTA. A K
      // coordinate is retained when any of the four M8 masks is nonzero.
      // The two warp counts are combined into one atomic reservation, so one
      // producer CTA appends one contiguous K64 interval to the M32 row slab.
      const int local_segment = warp;
      uint32_t positive_mask[4] = {0u, 0u, 0u, 0u};
      uint32_t negative_mask[4] = {0u, 0u, 0u, 0u};
      uint32_t active_lanes = 0u;
      if (warp < 2) {
#pragma unroll
        for (int subgroup = 0; subgroup < 4; ++subgroup) {
#pragma unroll
          for (int row_in_group = 0; row_in_group < 8; ++row_in_group) {
            const int local_row = subgroup * 8 + row_in_group;
            const int shared_word = local_row * 2 + local_segment;
            positive_mask[subgroup] |=
                ((shared_sparse_words[shared_word] >> lane) & 1u)
                << row_in_group;
            negative_mask[subgroup] |=
                ((shared_sparse_words[
                      CTA_ROWS * 2 + shared_word] >> lane) & 1u)
                << row_in_group;
          }
        }
        const bool active =
            (positive_mask[0] | negative_mask[0] |
             positive_mask[1] | negative_mask[1] |
             positive_mask[2] | negative_mask[2] |
             positive_mask[3] | negative_mask[3]) != 0u;
        active_lanes = __ballot_sync(0xffffffffu, active);
        if (lane == 0) {
          shared_sparse_words[local_segment] = __popc(active_lanes);
        }
      }
      __syncthreads();
      const int global_group = m_block;
      const bool valid_group = global_group < (M + 31) / 32;
      if (tid == 0 && valid_group) {
        const uint32_t count =
            shared_sparse_words[0] + shared_sparse_words[1];
        shared_sparse_words[2] = atomicAdd(
            output_s83_row_headers + global_group, count) & 0x0000ffffu;
      }
      __syncthreads();
      if (warp < 2) {
        const bool write_active =
            (active_lanes & (1u << lane)) != 0u;
        if (write_active && valid_group) {
          const int segment_base =
              local_segment == 0 ? 0 : shared_sparse_words[0];
          const int rank = __popc(
              active_lanes & ((1u << lane) - 1u));
          const int slot = shared_sparse_words[2] + segment_base + rank;
          const int64_t offset = (int64_t)global_group * N + slot;
          output_s83_row_k_indices[offset] = static_cast<int16_t>(
              (n_block * 2 + local_segment) * 32 + lane);
          uint64_t mask_pack = 0u;
#pragma unroll
          for (int subgroup = 0; subgroup < 4; ++subgroup) {
            mask_pack |=
                static_cast<uint64_t>(positive_mask[subgroup] & 0xffu)
                << (subgroup * 16);
            mask_pack |=
                static_cast<uint64_t>(negative_mask[subgroup] & 0xffu)
                << (subgroup * 16 + 8);
          }
          output_s83_row_masks[offset] = mask_pack;
        }
      }
    }
  }

  if constexpr (LINEAR_FP16 && !kS107RegisterOwner) {
    const __half* half_weight_scale =
        reinterpret_cast<const __half*>(weight_scale);
    const __half* half_bias = reinterpret_cast<const __half*>(bias);
    __half* half_output = reinterpret_cast<__half*>(output);
    const __half activation_scale_half = __float2half(activation_scale);
    const __half2 activation_scale2 =
        __halves2half2(activation_scale_half, activation_scale_half);
    const __half zero = __ushort_as_half(0x0000);
    const __half2 zero2 = __halves2half2(zero, zero);
    const int group = lane >> 2;
    const int thread_in_group = lane & 3;
#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
#pragma unroll
      for (int j = 0; j < G::NT; ++j) {
        const int local_row0 =
            warp_m * (G::MT * 16) + i * 16 + group;
        const int local_row1 = local_row0 + 8;
        const int local_col0 =
            warp_n * (G::NT * 8) + j * 8 + 2 * thread_in_group;
        const int row0 = m_block * CTA_ROWS + local_row0;
        const int row1 = row0 + 8;
        const int col0 = n_block * G::BN + local_col0;
        if (col0 >= N) continue;
        const __half2 bias2 =
            has_bias
                ? *reinterpret_cast<const __half2*>(half_bias + col0)
                : zero2;
        __half2 scale = zero2;
        if constexpr (ACTIVATION_MODE == 7) {
          if (!s9_cta_all_zero) {
            scale = __hmul2(
                activation_scale2,
                *reinterpret_cast<const __half2*>(half_weight_scale + col0));
          }
        } else {
          scale = __hmul2(
              activation_scale2,
              *reinterpret_cast<const __half2*>(half_weight_scale + col0));
        }
        if (row0 < M) {
          __half2 value = bias2;
          if constexpr (ACTIVATION_MODE == 7) {
            if (!s9_cta_all_zero) {
              const __half2 integer_value = __halves2half2(
                  __int2half_rn(total[i][j][0]),
                  __int2half_rn(total[i][j][1]));
              value = __hadd2(__hmul2(integer_value, scale), bias2);
            }
          } else {
            const __half2 integer_value = __halves2half2(
                __int2half_rn(total[i][j][0]),
                __int2half_rn(total[i][j][1]));
            value = __hadd2(__hmul2(integer_value, scale), bias2);
          }
          if constexpr (LINEAR_FP16_TRANSPOSE) {
            *reinterpret_cast<__half2*>(
                shared_half_values +
                local_row0 * kTransposeStride + local_col0) = value;
          } else {
            *reinterpret_cast<__half2*>(
                half_output + (int64_t)row0 * N + col0) = value;
          }
        }
        if (row1 < M) {
          __half2 value = bias2;
          if constexpr (ACTIVATION_MODE == 7) {
            if (!s9_cta_all_zero) {
              const __half2 integer_value = __halves2half2(
                  __int2half_rn(total[i][j][2]),
                  __int2half_rn(total[i][j][3]));
              value = __hadd2(__hmul2(integer_value, scale), bias2);
            }
          } else {
            const __half2 integer_value = __halves2half2(
                __int2half_rn(total[i][j][2]),
                __int2half_rn(total[i][j][3]));
            value = __hadd2(__hmul2(integer_value, scale), bias2);
          }
          if constexpr (LINEAR_FP16_TRANSPOSE) {
            *reinterpret_cast<__half2*>(
                shared_half_values +
                local_row1 * kTransposeStride + local_col0) = value;
          } else {
            *reinterpret_cast<__half2*>(
                half_output + (int64_t)row1 * N + col0) = value;
          }
        }
      }
    }
    if constexpr (LINEAR_FP16_TRANSPOSE) {
      __syncthreads();
      if constexpr (!FUSE_QKV_STBIF && !FUSE_DYHT_ENDPOINT_STBIF) {
        constexpr int kHalf2Values = CTA_ROWS * G::BN / 2;
        for (int half2_index = tid; half2_index < kHalf2Values;
             half2_index += kThreads) {
          const int local_element = half2_index * 2;
          const int local_row = local_element / G::BN;
          const int local_col = local_element - local_row * G::BN;
          const int row = m_block * CTA_ROWS + local_row;
          const int col = n_block * G::BN + local_col;
          if (row < M && col + 1 < N) {
            *reinterpret_cast<__half2*>(
                half_output + (int64_t)row * N + col) =
                *reinterpret_cast<const __half2*>(
                    shared_half_values + local_row * kTransposeStride +
                    local_col);
          }
        }
      }
    }
  }

  if constexpr (FUSE_DYHT_ENDPOINT_STBIF && LINEAR_FP16 &&
                kS107RegisterOwner) {
    const __half* half_weight_scale =
        reinterpret_cast<const __half*>(weight_scale);
    const __half* half_bias = reinterpret_cast<const __half*>(bias);
    const __half activation_scale_half = __float2half(activation_scale);
    const __half2 activation_scale2 = __halves2half2(
        activation_scale_half, activation_scale_half);
    const __half zero = __ushort_as_half(0x0000);
    const __half2 zero2 = __halves2half2(zero, zero);
    const int group = lane >> 2;
    const int lane_in_group = lane & 3;
    const int local_row0 = warp_m * 16 + group;
    const int local_row1 = local_row0 + 8;
    const int row0 = m_block * CTA_ROWS + local_row0;
    const int row1 = row0 + 8;
    const int owner_slot =
        kS11PermutedOwner ? s11_owner_slot() : lane_in_group;
    const int local_column = warp_n * 16 + owner_slot * 4;
    const int column = n_block * G::BN + local_column;

    uint32_t row0_n8[2];
    uint32_t row1_n8[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int source_column =
          n_block * G::BN + warp_n * 16 + j * 8 + 2 * lane_in_group;
      const __half2 scale = __hmul2(
          activation_scale2,
          *reinterpret_cast<const __half2*>(half_weight_scale +
                                            source_column));
      const __half2 bias2 =
          has_bias ? *reinterpret_cast<const __half2*>(half_bias +
                                                       source_column)
                   : zero2;
      const __half2 value0 = __hadd2(
          __hmul2(__halves2half2(__int2half_rn(total[0][j][0]),
                                 __int2half_rn(total[0][j][1])),
                  scale),
          bias2);
      const __half2 value1 = __hadd2(
          __hmul2(__halves2half2(__int2half_rn(total[0][j][2]),
                                 __int2half_rn(total[0][j][3])),
                  scale),
          bias2);
      row0_n8[j] = *reinterpret_cast<const uint32_t*>(&value0);
      row1_n8[j] = *reinterpret_cast<const uint32_t*>(&value1);
    }
    const S10Half4 linear0 = s10_unpack_half4(
        kS11PermutedOwner
            ? s11_reorder_row_half4(row0_n8[0], row0_n8[1])
            : s107_reorder_row_half4(row0_n8[0], row0_n8[1]));
    const S10Half4 linear1 = s10_unpack_half4(
        kS11PermutedOwner
            ? s11_reorder_row_half4(row1_n8[0], row1_n8[1])
            : s107_reorder_row_half4(row1_n8[0], row1_n8[1]));
    const __half2 scale01 = *reinterpret_cast<const __half2*>(
        endpoint_stbif.scale_over_threshold + column);
    const __half2 scale23 = *reinterpret_cast<const __half2*>(
        endpoint_stbif.scale_over_threshold + column + 2);
    const __half2 endpoint_bias01 = *reinterpret_cast<const __half2*>(
        endpoint_stbif.endpoint_bias + column);
    const __half2 endpoint_bias23 = *reinterpret_cast<const __half2*>(
        endpoint_stbif.endpoint_bias + column + 2);

    const auto consume_row = [&](int row, S10Half4 linear, int state_item) {
      uint32_t codes = 0;
      uint32_t positive_bytes = 0;
      uint32_t negative_bytes = 0;
      if (row < M) {
        const int index = row * 768 + column;
        const uint64_t residual_bits = kS11ProjectionLatePrefetch
            ? s11_projection_residual[state_item]
            : qkv_s10_load_voltage64(endpoint_stbif.residual + index);
        const S10Half4 residual = s10_unpack_half4(residual_bits);
        const __half2 combined01 = __hadd2(residual.low, linear.low);
        const __half2 combined23 = __hadd2(residual.high, linear.high);
        qkv_s10_store_voltage64(endpoint_stbif.residual_output + index,
                                s10_pack_half4(combined01, combined23));

        __half2 cumulative01 = combined01;
        __half2 cumulative23 = combined23;
        uint32_t old_trace = 0;
        if constexpr (ENDPOINT_S10_STATE_MODE == 2) {
          uint64_t previous_bits;
          if constexpr (kS107OwnerEndpointPrefetch) {
            previous_bits = s107_owner_cumulative[state_item];
            old_trace = s107_owner_trace[state_item];
          } else if constexpr (kS11ProjectionLatePrefetch) {
            previous_bits = s11_projection_cumulative[state_item];
            old_trace = s11_projection_trace[state_item];
          } else {
            previous_bits = qkv_s10_load_voltage64(
                endpoint_stbif.cumulative_input + index);
            old_trace = *reinterpret_cast<const uint32_t*>(
                endpoint_stbif.tracer + index);
          }
          const S10Half4 previous = s10_unpack_half4(previous_bits);
          cumulative01 = __hadd2(previous.low, combined01);
          cumulative23 = __hadd2(previous.high, combined23);
        }
        qkv_s10_store_voltage64(endpoint_stbif.cumulative_input + index,
                                s10_pack_half4(cumulative01, cumulative23));

        uint32_t positive_candidates = 0;
        uint32_t negative_candidates = 0;
        if constexpr (kS111EndpointFP16) {
          const __half2 trace01 = __halves2half2(
              __int2half_rn(static_cast<int>(
                  stbif_vec4::byte_as_int8(old_trace, 0))),
              __int2half_rn(static_cast<int>(
                  stbif_vec4::byte_as_int8(old_trace, 1))));
          const __half2 trace23 = __halves2half2(
              __int2half_rn(static_cast<int>(
                  stbif_vec4::byte_as_int8(old_trace, 2))),
              __int2half_rn(static_cast<int>(
                  stbif_vec4::byte_as_int8(old_trace, 3))));
          const __half2 endpoint01 = __hsub2(
              __hfma2(scale01, cumulative01, endpoint_bias01), trace01);
          const __half2 endpoint23 = __hsub2(
              __hfma2(scale23, cumulative23, endpoint_bias23), trace23);
          const __half one = __ushort_as_half(0x3c00);
          const __half2 one2 = __halves2half2(one, one);
          positive_candidates = stbif_vec4::half_predicate_bytes(
              __hge2_mask(endpoint01, one2),
              __hge2_mask(endpoint23, one2));
          negative_candidates = stbif_vec4::half_predicate_bytes(
              __hlt2_mask(endpoint01, zero2),
              __hlt2_mask(endpoint23, zero2));
        } else {
          const __half cumulative[4] = {
              __low2half(cumulative01), __high2half(cumulative01),
              __low2half(cumulative23), __high2half(cumulative23)};
          const __half scales[4] = {
              __low2half(scale01), __high2half(scale01),
              __low2half(scale23), __high2half(scale23)};
          const __half biases[4] = {
              __low2half(endpoint_bias01), __high2half(endpoint_bias01),
              __low2half(endpoint_bias23), __high2half(endpoint_bias23)};
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            const int trace = static_cast<int>(
                stbif_vec4::byte_as_int8(old_trace, item));
            const float scaled = __fmul_rn(
                __half2float(scales[item]), __half2float(cumulative[item]));
            const float shifted =
                __fadd_rn(scaled, __half2float(biases[item]));
            const float endpoint =
                __fsub_rn(shifted, static_cast<float>(trace));
            const uint32_t shift = static_cast<uint32_t>(item * 8);
            positive_candidates |=
                ((0u - static_cast<uint32_t>(endpoint >= 1.0f)) & 0xffu)
                << shift;
            negative_candidates |=
                ((0u - static_cast<uint32_t>(endpoint < 0.0f)) & 0xffu)
                << shift;
          }
        }
        const stbif_vec4::TraceUpdate next = stbif_vec4::update_trace(
            old_trace, positive_candidates, negative_candidates,
            endpoint_stbif.qmin, endpoint_stbif.qmax);
        if constexpr ((S106_FLAGS & 4) != 0 &&
                      ENDPOINT_S10_STATE_MODE == 2) {
          if (next.trace != old_trace) {
            *reinterpret_cast<uint32_t*>(endpoint_stbif.tracer + index) =
                next.trace;
          }
        } else {
          *reinterpret_cast<uint32_t*>(endpoint_stbif.tracer + index) =
              next.trace;
        }
        codes = next.codes;
        positive_bytes = next.positive;
        negative_bytes = next.negative;
      }
      const S107PackedNibble packed = kS11PermutedOwner
          ? s11_pack_predicates4(positive_bytes, negative_bytes)
          : s107_pack_code4(codes);
      if (lane_in_group == 0 && row < M) {
        const int word = n_block * (G::BN / 32) + (warp_n >> 1);
        s107_store_packed_a2_half(
            endpoint_stbif.output_positive,
            endpoint_stbif.output_negative,
            endpoint_stbif.coarse_k_tiles, row, word, warp_n & 1, packed);
      }
    };
    consume_row(row0, linear0, 0);
    consume_row(row1, linear1, 1);

    // The register-owner path deliberately keeps only padding maintenance;
    // valid FP16 values, state, and codes never enter shared memory.
    if constexpr (ENDPOINT_S10_STATE_MODE == 1) {
      constexpr int kValidWordsPerRow = 24;
      constexpr int kPaddedWordsPerRow = 32;
      constexpr int kColumnPaddingWords = 8;
      if (blockIdx.x == 0) {
        for (int item = tid; item < CTA_ROWS * kColumnPaddingWords;
             item += kThreads) {
          const int padding_row =
              static_cast<int>(blockIdx.y) * CTA_ROWS + (item >> 3);
          const int padding_word =
              kValidWordsPerRow + (item & (kColumnPaddingWords - 1));
          const int64_t block = static_cast<int64_t>(padding_row >> 7) * 2 +
              (padding_word >> 4);
          const int64_t offset = block * FRAG_A_BLOCK +
              frag_off_A(padding_row & 127, padding_word & 15);
          endpoint_stbif.output_positive[offset] = 0;
          endpoint_stbif.output_negative[offset] = 0;
        }
      }
      if (blockIdx.x == 0 && blockIdx.y == 0) {
        const int launched_rows = (S106_FLAGS & kS111DynamicMPadding) != 0
                                      ? static_cast<int>(gridDim.y) * CTA_ROWS
                                      : 224;
        const int padded_rows = (S106_FLAGS & kS111DynamicMPadding) != 0
                                    ? ((M + 127) / 128) * 128
                                    : 256;
        for (int item = tid;
             item < (padded_rows - launched_rows) * kPaddedWordsPerRow;
             item += kThreads) {
          const int padding_row = launched_rows + (item >> 5);
          const int padding_word = item & (kPaddedWordsPerRow - 1);
          const int64_t block = static_cast<int64_t>(padding_row >> 7) * 2 +
              (padding_word >> 4);
          const int64_t offset = block * FRAG_A_BLOCK +
              frag_off_A(padding_row & 127, padding_word & 15);
          endpoint_stbif.output_positive[offset] = 0;
          endpoint_stbif.output_negative[offset] = 0;
        }
      }
    }
  }

  if constexpr (FUSE_DYHT_ENDPOINT_STBIF && LINEAR_FP16 &&
                !kS107RegisterOwner) {
    // Each M32xN64 CTA owns every value in this output tile.  Consume the
    // exact ordinary-S7.5 FP16 epilogue value from shared memory, then apply
    // the residual and canonical S7 endpoint in the same order as
    // dyht_endpoint_stbif_pack_producer_kernel.  A warp owns one contiguous
    // 32-channel word, so state IO is coalesced and the final ballot is already
    // in the fragment-major PackedA2 word format.
    constexpr int kEndpointCodeBytes = CTA_ROWS * G::BN;
    static_assert(
        kStageStorageWords * static_cast<int>(sizeof(uint32_t)) >=
            kTransposeStorageWords * static_cast<int>(sizeof(uint32_t)) +
                kEndpointCodeBytes,
        "S7.5.3 endpoint codes must fit after the aliased transpose tile");
    int8_t* shared_endpoint_codes = reinterpret_cast<int8_t*>(
        shared_half_values + CTA_ROWS * kTransposeStride);
    constexpr int kVectorsPerRow = G::BN / 4;
    constexpr int kVectorsPerCTA = CTA_ROWS * kVectorsPerRow;

    // S10.7-A fixes the production ViT-B endpoint to M32N64/N768.  A thread
    // owns the same four channels in rows r and r+16, so form one base offset
    // and advance it by a compile-time 16*768 instead of rebuilding a 64-bit
    // row*N expression twice.
    int s107_local_row0 = 0;
    int s107_local_column = 0;
    int s107_index0 = 0;
    if constexpr ((S106_FLAGS & 64) != 0) {
      static_assert(CTA_ROWS == 32 && CTA_COLS == 64,
                    "S10.7 fixed endpoint indexing requires M32N64");
      s107_local_row0 = tid / kVectorsPerRow;
      s107_local_column = (tid - s107_local_row0 * kVectorsPerRow) * 4;
      s107_index0 = (m_block * CTA_ROWS + s107_local_row0) * 768 +
          n_block * G::BN + s107_local_column;
    }

    // A M32N64 endpoint CTA gives every thread the same four-channel slice
    // in two different rows. Hoist these row-invariant parameters out of the
    // two-iteration loop instead of issuing the same global loads twice.
    __half2 cached_scale01;
    __half2 cached_scale23;
    __half2 cached_bias01;
    __half2 cached_bias23;
    if constexpr ((S106_FLAGS & 1) != 0) {
      const int local_column = (tid % kVectorsPerRow) * 4;
      const int column = n_block * G::BN + local_column;
      cached_scale01 = *reinterpret_cast<const __half2*>(
          endpoint_stbif.scale_over_threshold + column);
      cached_scale23 = *reinterpret_cast<const __half2*>(
          endpoint_stbif.scale_over_threshold + column + 2);
      cached_bias01 = *reinterpret_cast<const __half2*>(
          endpoint_stbif.endpoint_bias + column);
      cached_bias23 = *reinterpret_cast<const __half2*>(
          endpoint_stbif.endpoint_bias + column + 2);
    }

    // Process four adjacent channels per thread.  half2/char4 state IO keeps
    // the same FP16 additions and FP32 endpoint comparisons while restoring
    // the vectorized steady-state path used by the mature QKV fusion.
#pragma unroll
    for (int vector_index = tid; vector_index < kVectorsPerCTA;
         vector_index += kThreads) {
      const int endpoint_item = (vector_index - tid) / kThreads;
      const int local_row = (S106_FLAGS & 64) != 0
                                ? s107_local_row0 + endpoint_item * 16
                                : vector_index / kVectorsPerRow;
      const int local_column = (S106_FLAGS & 64) != 0
                                   ? s107_local_column
                                   : (vector_index % kVectorsPerRow) * 4;
      const int row = m_block * CTA_ROWS + local_row;
      const int column = n_block * G::BN + local_column;
      uint32_t direct_codes = 0;
      if (row < M && column + 3 < N) {
        const int64_t index = (S106_FLAGS & 64) != 0
                                  ? s107_index0 + endpoint_item * (16 * 768)
                                  : static_cast<int64_t>(row) * N + column;
        const __half2 linear01 = *reinterpret_cast<const __half2*>(
            shared_half_values + local_row * kTransposeStride +
            local_column);
        const __half2 linear23 = *reinterpret_cast<const __half2*>(
            shared_half_values + local_row * kTransposeStride +
            local_column + 2);
        __half2 residual01;
        __half2 residual23;
        if constexpr ((S106_FLAGS & 128) != 0) {
          const S10Half4 residual4 = s10_unpack_half4(
              qkv_s10_load_voltage64(endpoint_stbif.residual + index));
          residual01 = residual4.low;
          residual23 = residual4.high;
        } else {
          residual01 = *reinterpret_cast<const __half2*>(
              endpoint_stbif.residual + index);
          residual23 = *reinterpret_cast<const __half2*>(
              endpoint_stbif.residual + index + 2);
        }
        const __half2 combined01 = __hadd2(residual01, linear01);
        const __half2 combined23 = __hadd2(residual23, linear23);
        if constexpr ((S106_FLAGS & 128) != 0) {
          qkv_s10_store_voltage64(endpoint_stbif.residual_output + index,
                                  s10_pack_half4(combined01, combined23));
        } else {
          *reinterpret_cast<__half2*>(
              endpoint_stbif.residual_output + index) = combined01;
          *reinterpret_cast<__half2*>(
              endpoint_stbif.residual_output + index + 2) = combined23;
        }

        __half2 cumulative01 = combined01;
        __half2 cumulative23 = combined23;
        char4 old_trace = make_char4(0, 0, 0, 0);
        uint32_t old_trace_bits = 0;
        if constexpr (ENDPOINT_S10_STATE_MODE == 2) {
          __half2 previous01;
          __half2 previous23;
          if constexpr (kS107EndpointPrefetch) {
            const S10Half4 previous = s10_unpack_half4(
                s107_endpoint_cumulative[endpoint_item]);
            previous01 = previous.low;
            previous23 = previous.high;
            old_trace_bits = s107_endpoint_trace[endpoint_item];
            if constexpr (!S10_PACKED_STBIF) {
              old_trace = *reinterpret_cast<const char4*>(
                  s107_endpoint_trace + endpoint_item);
            }
          } else if constexpr ((S106_FLAGS & 128) != 0) {
            const S10Half4 previous = s10_unpack_half4(
                qkv_s10_load_voltage64(
                    endpoint_stbif.cumulative_input + index));
            previous01 = previous.low;
            previous23 = previous.high;
            if constexpr (S10_PACKED_STBIF) {
              old_trace_bits = *reinterpret_cast<const uint32_t*>(
                  endpoint_stbif.tracer + index);
            } else {
              old_trace = *reinterpret_cast<const char4*>(
                  endpoint_stbif.tracer + index);
            }
          } else {
            previous01 = *reinterpret_cast<const __half2*>(
                endpoint_stbif.cumulative_input + index);
            previous23 = *reinterpret_cast<const __half2*>(
                endpoint_stbif.cumulative_input + index + 2);
            if constexpr (S10_PACKED_STBIF) {
              old_trace_bits = *reinterpret_cast<const uint32_t*>(
                  endpoint_stbif.tracer + index);
            } else {
              old_trace = *reinterpret_cast<const char4*>(
                  endpoint_stbif.tracer + index);
            }
          }
          cumulative01 = __hadd2(previous01, combined01);
          cumulative23 = __hadd2(previous23, combined23);
        } else if constexpr (ENDPOINT_S10_STATE_MODE == 0) {
          if (!endpoint_stbif.initialize_state) {
            if constexpr ((S106_FLAGS & 128) != 0) {
              const S10Half4 previous = s10_unpack_half4(
                  qkv_s10_load_voltage64(
                      endpoint_stbif.cumulative_input + index));
              cumulative01 = __hadd2(previous.low, combined01);
              cumulative23 = __hadd2(previous.high, combined23);
            } else {
              cumulative01 = __hadd2(
                  *reinterpret_cast<const __half2*>(
                      endpoint_stbif.cumulative_input + index),
                  combined01);
              cumulative23 = __hadd2(
                  *reinterpret_cast<const __half2*>(
                      endpoint_stbif.cumulative_input + index + 2),
                  combined23);
            }
            if constexpr (S10_PACKED_STBIF) {
              old_trace_bits = *reinterpret_cast<const uint32_t*>(
                  endpoint_stbif.tracer + index);
            } else {
              old_trace = *reinterpret_cast<const char4*>(
                  endpoint_stbif.tracer + index);
            }
          }
        }
        if constexpr ((S106_FLAGS & 128) != 0) {
          qkv_s10_store_voltage64(endpoint_stbif.cumulative_input + index,
                                  s10_pack_half4(cumulative01, cumulative23));
        } else {
          *reinterpret_cast<__half2*>(
              endpoint_stbif.cumulative_input + index) = cumulative01;
          *reinterpret_cast<__half2*>(
              endpoint_stbif.cumulative_input + index + 2) = cumulative23;
        }

        const __half cumulative[4] = {
            __low2half(cumulative01), __high2half(cumulative01),
            __low2half(cumulative23), __high2half(cumulative23)};
        const __half2 scale01 = (S106_FLAGS & 1) != 0
                                    ? cached_scale01
                                    : *reinterpret_cast<const __half2*>(
                                          endpoint_stbif.scale_over_threshold +
                                          column);
        const __half2 scale23 = (S106_FLAGS & 1) != 0
                                    ? cached_scale23
                                    : *reinterpret_cast<const __half2*>(
                                          endpoint_stbif.scale_over_threshold +
                                          column + 2);
        const __half2 bias01 = (S106_FLAGS & 1) != 0
                                   ? cached_bias01
                                   : *reinterpret_cast<const __half2*>(
                                         endpoint_stbif.endpoint_bias + column);
        const __half2 bias23 = (S106_FLAGS & 1) != 0
                                   ? cached_bias23
                                   : *reinterpret_cast<const __half2*>(
                                         endpoint_stbif.endpoint_bias + column +
                                         2);
        const __half scales[4] = {
            __low2half(scale01), __high2half(scale01),
            __low2half(scale23), __high2half(scale23)};
        const __half endpoint_biases[4] = {
            __low2half(bias01), __high2half(bias01),
            __low2half(bias23), __high2half(bias23)};
        if constexpr (S10_PACKED_STBIF) {
          uint32_t positive_candidates = 0;
          uint32_t negative_candidates = 0;
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            const int trace = static_cast<int>(
                stbif_vec4::byte_as_int8(old_trace_bits, item));
            const float scaled = __fmul_rn(
                __half2float(scales[item]), __half2float(cumulative[item]));
            const float shifted = __fadd_rn(
                scaled, __half2float(endpoint_biases[item]));
            const float endpoint =
                __fsub_rn(shifted, static_cast<float>(trace));
            const uint32_t byte_shift = static_cast<uint32_t>(item * 8);
            positive_candidates |=
                ((0u - static_cast<uint32_t>(endpoint >= 1.0f)) & 0xffu)
                << byte_shift;
            negative_candidates |=
                ((0u - static_cast<uint32_t>(endpoint < 0.0f)) & 0xffu)
                << byte_shift;
          }
          const stbif_vec4::TraceUpdate next = stbif_vec4::update_trace(
              old_trace_bits, positive_candidates, negative_candidates,
              endpoint_stbif.qmin, endpoint_stbif.qmax);
          if constexpr ((S106_FLAGS & 4) != 0 &&
                        ENDPOINT_S10_STATE_MODE == 2) {
            if (next.trace != old_trace_bits) {
              *reinterpret_cast<uint32_t*>(endpoint_stbif.tracer + index) =
                  next.trace;
            }
          } else {
            *reinterpret_cast<uint32_t*>(endpoint_stbif.tracer + index) =
                next.trace;
          }
          if constexpr ((S106_FLAGS & 2) != 0) {
            direct_codes = next.codes;
          } else {
            *reinterpret_cast<uint32_t*>(
                shared_endpoint_codes + local_row * G::BN + local_column) =
                next.codes;
          }
        } else {
          const int traces[4] = {
              static_cast<int>(old_trace.x), static_cast<int>(old_trace.y),
              static_cast<int>(old_trace.z), static_cast<int>(old_trace.w)};
          char4 next_trace;
          char4 next_code;
          int8_t* next_traces = reinterpret_cast<int8_t*>(&next_trace);
          int8_t* next_codes = reinterpret_cast<int8_t*>(&next_code);
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            const float scaled = __fmul_rn(
                __half2float(scales[item]), __half2float(cumulative[item]));
            const float shifted = __fadd_rn(
                scaled, __half2float(endpoint_biases[item]));
            const float endpoint =
                __fsub_rn(shifted, static_cast<float>(traces[item]));
            int code = 0;
            if (endpoint >= 1.0f && traces[item] < endpoint_stbif.qmax) {
              code = 1;
            } else if (endpoint < 0.0f &&
                       traces[item] > endpoint_stbif.qmin) {
              code = -1;
            }
            next_traces[item] = static_cast<int8_t>(traces[item] + code);
            next_codes[item] = static_cast<int8_t>(code);
          }
          const uint32_t next_trace_bits =
              *reinterpret_cast<const uint32_t*>(&next_trace);
          if constexpr ((S106_FLAGS & 4) != 0 &&
                        ENDPOINT_S10_STATE_MODE == 2) {
            const uint32_t old_bits =
                *reinterpret_cast<const uint32_t*>(&old_trace);
            if (next_trace_bits != old_bits) {
              *reinterpret_cast<uint32_t*>(endpoint_stbif.tracer + index) =
                  next_trace_bits;
            }
          } else {
            *reinterpret_cast<char4*>(endpoint_stbif.tracer + index) =
                next_trace;
          }
          if constexpr ((S106_FLAGS & 2) != 0) {
            direct_codes = *reinterpret_cast<const uint32_t*>(&next_code);
          } else {
            *reinterpret_cast<char4*>(
                shared_endpoint_codes + local_row * G::BN + local_column) =
                next_code;
          }
        }
      }
      if constexpr ((S106_FLAGS & 2) != 0) {
        uint32_t positive_nibble = 0;
        uint32_t negative_nibble = 0;
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const int8_t code = stbif_vec4::byte_as_int8(direct_codes, item);
          positive_nibble |= static_cast<uint32_t>(code > 0) << item;
          negative_nibble |= static_cast<uint32_t>(code < 0) << item;
        }
        const int subgroup_lane = lane & 7;
        uint32_t positive_word = positive_nibble << (4 * subgroup_lane);
        uint32_t negative_word = negative_nibble << (4 * subgroup_lane);
        positive_word |= __shfl_down_sync(0xffffffffu, positive_word, 4, 8);
        positive_word |= __shfl_down_sync(0xffffffffu, positive_word, 2, 8);
        positive_word |= __shfl_down_sync(0xffffffffu, positive_word, 1, 8);
        negative_word |= __shfl_down_sync(0xffffffffu, negative_word, 4, 8);
        negative_word |= __shfl_down_sync(0xffffffffu, negative_word, 2, 8);
        negative_word |= __shfl_down_sync(0xffffffffu, negative_word, 1, 8);
        if (subgroup_lane == 0 && row < M && column < N) {
          const int word = n_block * (G::BN / 32) + (local_column >> 5);
          const int64_t block =
              static_cast<int64_t>(row >> 7) *
                  endpoint_stbif.coarse_k_tiles +
              (word >> 4);
          const int64_t offset =
              block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
          endpoint_stbif.output_positive[offset] = positive_word;
          endpoint_stbif.output_negative[offset] = negative_word;
        }
      }
    }
    if constexpr ((S106_FLAGS & 2) == 0) __syncthreads();

    constexpr int kWordsPerRow = G::BN / 32;
    constexpr int kEndpointIterations =
        CTA_ROWS * kWordsPerRow / (kThreads / 32);
    if constexpr ((S106_FLAGS & 2) == 0) {
#pragma unroll
      for (int iteration = 0; iteration < kEndpointIterations; ++iteration) {
      const int item = warp + iteration * (kThreads / 32);
      const int local_row = item / kWordsPerRow;
      const int local_word = item % kWordsPerRow;
      const int row = m_block * CTA_ROWS + local_row;
      const int word = n_block * kWordsPerRow + local_word;
      const int column = word * 32 + lane;
      int code = 0;
      if (row < M && column < N) {
        code = static_cast<int>(shared_endpoint_codes[
            local_row * G::BN + local_word * 32 + lane]);
      }
      const uint32_t positive_word =
          __ballot_sync(0xffffffffu, code > 0);
      const uint32_t negative_word =
          __ballot_sync(0xffffffffu, code < 0);
        if (lane == 0) {
        const int coarse_row_tile = row >> 7;
        const int coarse_k_tile = word >> 4;
        const int64_t block =
            static_cast<int64_t>(coarse_row_tile) *
                endpoint_stbif.coarse_k_tiles +
            coarse_k_tile;
        const int64_t offset =
            block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
        endpoint_stbif.output_positive[offset] = positive_word;
          endpoint_stbif.output_negative[offset] = negative_word;
        }
      }
    }

    // The GEMM grid intentionally skips fully padded rows/columns.  On T0,
    // distribute their PackedA2 zeroing over the already-running CTAs so a
    // poisoned/reused workspace is made canonical without another launch.
    if constexpr (ENDPOINT_S10_STATE_MODE != 2) {
      const bool clear_endpoint_padding =
          ENDPOINT_S10_STATE_MODE == 1 || endpoint_stbif.initialize_state;
      if (clear_endpoint_padding) {
        if constexpr (S101_ENDPOINT_PADDING_FAST) {
          // ViT-B endpoint contract: M=197, N=768, PackedA2 pads to
          // M=256/N=1024.  Assign the eight column-padding words of each
          // launched row tile to its x=0 CTA, then let CTA (0,0) clear the
          // final 32 rows.  All quotients are powers of two, so the runtime
          // reciprocal/divide correction sequence disappears from T1.
          constexpr int kValidWordsPerRow = 24;
          constexpr int kPaddedWordsPerRow = 32;
          constexpr int kColumnPaddingWords = 8;
          constexpr int kLaunchedRows = 224;
          constexpr int kPaddedRows = 256;
          if (blockIdx.x == 0) {
            constexpr int kTilePaddingWords =
                CTA_ROWS * kColumnPaddingWords;
            for (int item = tid; item < kTilePaddingWords;
                 item += kThreads) {
              const int padding_row =
                  static_cast<int>(blockIdx.y) * CTA_ROWS + (item >> 3);
              const int padding_word =
                  kValidWordsPerRow + (item & (kColumnPaddingWords - 1));
              const int64_t block =
                  static_cast<int64_t>(padding_row >> 7) * 2 +
                  (padding_word >> 4);
              const int64_t offset =
                  block * FRAG_A_BLOCK +
                  frag_off_A(padding_row & 127, padding_word & 15);
              endpoint_stbif.output_positive[offset] = 0;
              endpoint_stbif.output_negative[offset] = 0;
            }
          }
          if (blockIdx.x == 0 && blockIdx.y == 0) {
            constexpr int kRowPaddingWords =
                (kPaddedRows - kLaunchedRows) * kPaddedWordsPerRow;
            for (int item = tid; item < kRowPaddingWords;
                 item += kThreads) {
              const int padding_row = kLaunchedRows + (item >> 5);
              const int padding_word = item & (kPaddedWordsPerRow - 1);
              const int64_t block =
                  static_cast<int64_t>(padding_row >> 7) * 2 +
                  (padding_word >> 4);
              const int64_t offset =
                  block * FRAG_A_BLOCK +
                  frag_off_A(padding_row & 127, padding_word & 15);
              endpoint_stbif.output_positive[offset] = 0;
              endpoint_stbif.output_negative[offset] = 0;
            }
          }
        } else {
          const int valid_words_per_row = (N + 31) / 32;
          const int padded_words_per_row = endpoint_stbif.coarse_k_tiles * 16;
          const int launched_rows = static_cast<int>(gridDim.y) * CTA_ROWS;
          const int padded_rows = ((M + 127) / 128) * 128;
          const int column_padding_words =
              launched_rows * (padded_words_per_row - valid_words_per_row);
          const int row_padding_words =
              (padded_rows - launched_rows) * padded_words_per_row;
          const int padding_words = column_padding_words + row_padding_words;
          const int linear_cta =
              static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
              static_cast<int>(blockIdx.x);
          const int padding_stride = static_cast<int>(gridDim.x) *
                                     static_cast<int>(gridDim.y) * kThreads;
          for (int padding_index = linear_cta * kThreads + tid;
               padding_index < padding_words;
               padding_index += padding_stride) {
            int padding_row;
            int padding_word;
            if (padding_index < column_padding_words) {
              const int words = padded_words_per_row - valid_words_per_row;
              padding_row = padding_index / words;
              padding_word =
                  valid_words_per_row + padding_index - padding_row * words;
            } else {
              const int tail_index = padding_index - column_padding_words;
              padding_row =
                  launched_rows + tail_index / padded_words_per_row;
              padding_word = tail_index % padded_words_per_row;
            }
            const int64_t block =
                static_cast<int64_t>(padding_row >> 7) *
                    endpoint_stbif.coarse_k_tiles +
                (padding_word >> 4);
            const int64_t offset =
                block * FRAG_A_BLOCK +
                frag_off_A(padding_row & 127, padding_word & 15);
            endpoint_stbif.output_positive[offset] = 0;
            endpoint_stbif.output_negative[offset] = 0;
          }
        }
      }
    }
  }

  if constexpr (FUSE_QKV_STBIF && LINEAR_FP16 && kS11QKVOwner) {
    static_assert(CTA_ROWS == 32 && CTA_COLS == 64 && G::NT == 2,
                  "S11 QKV owner requires the production M32N64 geometry");
    const int route = static_cast<int>(blockIdx.z);
    const int head = static_cast<int>(blockIdx.x);
    const __half* half_weight_scale =
        reinterpret_cast<const __half*>(weight_scale);
    const __half* half_bias = reinterpret_cast<const __half*>(bias);
    __half* half_voltage = static_cast<__half*>(qkv_stbif.voltage);
    const __half activation_scale_half = __float2half(activation_scale);
    const __half2 activation_scale2 = __halves2half2(
        activation_scale_half, activation_scale_half);
    const __half zero = __ushort_as_half(0x0000);
    const __half2 zero2 = __halves2half2(zero, zero);
    const __half inverse_threshold =
        route == 0 ? qkv_stbif.q_inverse_threshold
                   : (route == 1 ? qkv_stbif.k_inverse_threshold
                                 : qkv_stbif.v_inverse_threshold);
    const __half2 inverse2 =
        __halves2half2(inverse_threshold, inverse_threshold);
    const int maximum =
        route == 0 ? qkv_stbif.q_max
                   : (route == 1 ? qkv_stbif.k_max : qkv_stbif.v_max);
    const int minimum =
        route == 0 ? qkv_stbif.q_min
                   : (route == 1 ? qkv_stbif.k_min : qkv_stbif.v_min);
    const __half initial = __float2half(
        route == 0 ? qkv_stbif.q_initial
                   : (route == 1 ? qkv_stbif.k_initial
                                 : qkv_stbif.v_initial));
    const int group = lane >> 2;
    const int lane_in_group = lane & 3;
    const int owner_slot = s11_owner_slot();
    const int channel = warp_n * 16 + owner_slot * 4;
    const int row0 = m_block * CTA_ROWS + warp_m * 16 + group;
    const int row1 = row0 + 8;

    uint32_t row0_n8[2];
    uint32_t row1_n8[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int source_column =
          n_block * G::BN + warp_n * 16 + j * 8 + 2 * lane_in_group;
      const __half2 scale = __hmul2(
          activation_scale2,
          *reinterpret_cast<const __half2*>(half_weight_scale +
                                            source_column));
      const __half2 bias2 =
          has_bias ? *reinterpret_cast<const __half2*>(half_bias +
                                                       source_column)
                   : zero2;
      const __half2 value0 = __hadd2(
          __hmul2(__halves2half2(__int2half_rn(total[0][j][0]),
                                 __int2half_rn(total[0][j][1])),
                  scale),
          bias2);
      const __half2 value1 = __hadd2(
          __hmul2(__halves2half2(__int2half_rn(total[0][j][2]),
                                 __int2half_rn(total[0][j][3])),
                  scale),
          bias2);
      row0_n8[j] = *reinterpret_cast<const uint32_t*>(&value0);
      row1_n8[j] = *reinterpret_cast<const uint32_t*>(&value1);
    }
    const S10Half4 input0 = s10_unpack_half4(
        s11_reorder_row_half4(row0_n8[0], row0_n8[1]));
    const S10Half4 input1 = s10_unpack_half4(
        s11_reorder_row_half4(row1_n8[0], row1_n8[1]));

    const auto store_consumer_trace = [&](int row, uint32_t trace) {
      const uint8_t packed01 = static_cast<uint8_t>(
          (trace & 0x0fu) | ((trace >> 4) & 0xf0u));
      const uint8_t packed23 = static_cast<uint8_t>(
          ((trace >> 16) & 0x0fu) | ((trace >> 20) & 0xf0u));
      if (route == 0) {
        const int64_t packed_index =
            (static_cast<int64_t>(head) * qkv_stbif.padded_tokens + row) *
                32 +
            (channel >> 1);
        *reinterpret_cast<uint16_t*>(qkv_stbif.cumulative_qk_s4 +
                                      packed_index) =
            static_cast<uint16_t>(packed01) |
            (static_cast<uint16_t>(packed23) << 8);
      } else if (route == 1) {
        const uint32_t packed4 = static_cast<uint32_t>(packed01) |
            (static_cast<uint32_t>(packed23) << 8);
        const unsigned subgroup_mask = 0xfu << ((lane >> 2) * 4);
        const uint32_t peer =
            __shfl_xor_sync(subgroup_mask, packed4, 2, 4);
        const uint32_t packed8 = packed4 | (peer << 16);
        if ((channel & 7) == 0) {
          const int n8 = row >> 3;
          const int row_group = row & 7;
          const int half = channel >> 5;
          const int k_lane = (channel & 31) >> 3;
          const int fragment_lane = row_group * 4 + k_lane;
          const int64_t k_base = static_cast<int64_t>(qkv_stbif.heads) *
              qkv_stbif.padded_tokens * 32;
          *reinterpret_cast<uint32_t*>(
              qkv_stbif.cumulative_qk_s4 + k_base +
              (((static_cast<int64_t>(head) *
                     (qkv_stbif.padded_tokens / 8) +
                 n8) *
                        2 +
                    half) *
                       32 +
                   fragment_lane) *
                  sizeof(uint32_t)) = packed8;
        }
      } else {
        uint8_t* shared_trace = reinterpret_cast<uint8_t*>(
            shared_half_values +
            (row - m_block * CTA_ROWS) * kTransposeStride + channel);
        shared_trace[1] = static_cast<uint8_t>(trace);
        shared_trace[3] = static_cast<uint8_t>(trace >> 8);
        shared_trace[5] = static_cast<uint8_t>(trace >> 16);
        shared_trace[7] = static_cast<uint8_t>(trace >> 24);
      }
    };

    const auto consume_row = [&](int row, S10Half4 input) {
      if (row < M) {
        const int64_t route_index =
            (static_cast<int64_t>(n_block) * qkv_stbif.tokens + row) * 64 +
            channel;
        const int64_t cumulative_index =
            (static_cast<int64_t>(n_block) * qkv_stbif.padded_tokens + row) *
                64 +
            channel;
        __half2 voltage01;
        __half2 voltage23;
        uint32_t old_trace = 0;
        if constexpr (QKV_S10_STATE_MODE == 3) {
          voltage01 = __halves2half2(initial, initial);
          voltage23 = voltage01;
        } else {
          const S10Half4 previous = s10_unpack_half4(
              qkv_s10_load_voltage64(half_voltage + route_index));
          voltage01 = previous.low;
          voltage23 = previous.high;
          old_trace = *reinterpret_cast<const uint32_t*>(
              qkv_stbif.cumulative + cumulative_index);
        }
        const __half2 accumulated01 =
            __hadd2(voltage01, __hmul2(input.low, inverse2));
        const __half2 accumulated23 =
            __hadd2(voltage23, __hmul2(input.high, inverse2));
        const stbif_vec4::HalfUpdate next =
            stbif_vec4::update_half_voltage(
                accumulated01, accumulated23, old_trace, minimum, maximum);
        qkv_s10_store_voltage64(
            half_voltage + route_index,
            s10_pack_half4(next.voltage01, next.voltage23));
        if constexpr ((S106_FLAGS & 4) != 0 &&
                      QKV_S10_STATE_MODE == 4) {
          if (next.state.trace != old_trace) {
            *reinterpret_cast<uint32_t*>(
                qkv_stbif.cumulative + cumulative_index) = next.state.trace;
          }
        } else {
          *reinterpret_cast<uint32_t*>(
              qkv_stbif.cumulative + cumulative_index) = next.state.trace;
        }
        store_consumer_trace(row, next.state.trace);
      } else if constexpr (QKV_S10_STATE_MODE == 3) {
        if (row < qkv_stbif.padded_tokens) {
          const int64_t cumulative_index =
              (static_cast<int64_t>(n_block) *
                   qkv_stbif.padded_tokens +
               row) *
                  64 +
              channel;
          *reinterpret_cast<uint32_t*>(
              qkv_stbif.cumulative + cumulative_index) = 0;
          store_consumer_trace(row, 0);
        }
      }
    };

    consume_row(row0, input0);
    consume_row(row1, input1);

    if (route == 2) {
      __syncthreads();
      const int output_channel = tid >> 2;
      const int token_group = tid & 3;
      const int local_token0 = token_group * 8;
      uint32_t packed = 0;
#pragma unroll
      for (int item = 0; item < 8; ++item) {
        const int row = m_block * CTA_ROWS + local_token0 + item;
        uint8_t nibble = 0;
        if (row < M) {
          const uint8_t* shared_trace = reinterpret_cast<const uint8_t*>(
              shared_half_values +
              (local_token0 + item) * kTransposeStride + output_channel);
          nibble = shared_trace[1] & 0x0fu;
        }
        packed |= static_cast<uint32_t>(nibble)
                  << ((item & 1) * 4 + (item >> 1) * 8);
      }
      const int n8 = output_channel >> 3;
      const int channel_group = output_channel & 7;
      const int k64 = m_block >> 1;
      const int half = m_block & 1;
      const int av_k_stages = (qkv_stbif.tokens + 63) / 64;
      const int fragment_lane = channel_group * 4 + token_group;
      *reinterpret_cast<uint32_t*>(
          qkv_stbif.cumulative_v_s4_t +
          (((static_cast<int64_t>(head) * 8 + n8) * av_k_stages + k64) *
                   2 +
               half) *
                  128 +
              fragment_lane * 4) = packed;
      if (m_block * CTA_ROWS + CTA_ROWS >= M &&
          (m_block & 1) == 0 && tid < 256) {
        const int tail_n8 = (tid >> 5) & 7;
        const int tail_lane = tid & 31;
        *reinterpret_cast<uint32_t*>(
            qkv_stbif.cumulative_v_s4_t +
            (((static_cast<int64_t>(head) * 8 + tail_n8) * av_k_stages +
              k64) *
                     2 +
                 1) *
                    128 +
                tail_lane * 4) = 0;
      }
    }
    return;
  }

  if constexpr (FUSE_QKV_STBIF && LINEAR_FP16 && !kS11QKVOwner) {
    // LINEAR_FP16_TRANSPOSE has already synchronized the CTA after producing
    // the exact ordinary-S7.5 FP16 epilogue values. Consume that aliased
    // shared tile directly so the dense QKV global write/read and the second
    // kernel launch disappear without changing half-precision arithmetic.
    int route;
    int head;
    if constexpr (QKV_S10_STATE_MODE != 0) {
      route = static_cast<int>(blockIdx.z);
      head = static_cast<int>(blockIdx.x);
    } else {
      route = n_block / qkv_stbif.heads;
      head = n_block - route * qkv_stbif.heads;
    }
    const int64_t route_elements =
        (int64_t)qkv_stbif.heads * qkv_stbif.tokens * 64;
    const int64_t padded_route_elements =
        (int64_t)qkv_stbif.heads * qkv_stbif.padded_tokens * 64;
    __half inverse_threshold;
    if constexpr (QKV_S10_STATE_MODE != 0) {
      inverse_threshold =
          route == 0 ? qkv_stbif.q_inverse_threshold
                     : (route == 1 ? qkv_stbif.k_inverse_threshold
                                   : qkv_stbif.v_inverse_threshold);
    } else {
      const float threshold =
          route == 0 ? qkv_stbif.q_threshold
                     : (route == 1 ? qkv_stbif.k_threshold
                                   : qkv_stbif.v_threshold);
      inverse_threshold = __float2half(1.0f / threshold);
    }
    const __half2 inverse2 =
        __halves2half2(inverse_threshold, inverse_threshold);
    const int maximum =
        route == 0 ? qkv_stbif.q_max
                   : (route == 1 ? qkv_stbif.k_max : qkv_stbif.v_max);
    const int minimum =
        route == 0 ? qkv_stbif.q_min
                   : (route == 1 ? qkv_stbif.k_min : qkv_stbif.v_min);
    const __half initial = __float2half(
        route == 0 ? qkv_stbif.q_initial
                   : (route == 1 ? qkv_stbif.k_initial
                                 : qkv_stbif.v_initial));
    __half* half_voltage = static_cast<__half*>(qkv_stbif.voltage);
    const __half zero = __ushort_as_half(0x0000);
    const __half one = __ushort_as_half(0x3c00);
    constexpr int kVectorsPerRow = G::BN / 4;
    constexpr int kVectorsPerCTA = CTA_ROWS * kVectorsPerRow;
#pragma unroll
    for (int vector_index = tid; vector_index < kVectorsPerCTA;
         vector_index += kThreads) {
      const int local_row = vector_index / kVectorsPerRow;
      const int row = m_block * CTA_ROWS + local_row;
      const int channel = (vector_index % kVectorsPerRow) * 4;
      if (row < M) {
        int64_t route_index;
        int64_t cumulative_index;
        if constexpr (S101_FIXED_NPAD == 2304) {
          // n_block is route * heads + head in the S10 3-D launch.  Folding
          // the two coordinates before applying the token stride removes two
          // live 64-bit route bases from the vectorized neuron tail.
          route_index =
              (static_cast<int64_t>(n_block) * qkv_stbif.tokens + row) * 64 +
              channel;
          cumulative_index =
              (static_cast<int64_t>(n_block) * qkv_stbif.padded_tokens + row) *
                  64 +
              channel;
        } else {
          route_index =
              (int64_t)route * route_elements +
              ((int64_t)head * qkv_stbif.tokens + row) * 64 + channel;
          cumulative_index =
              (int64_t)route * padded_route_elements +
              ((int64_t)head * qkv_stbif.padded_tokens + row) * 64 + channel;
        }
        const __half2 input01 = *reinterpret_cast<const __half2*>(
            shared_half_values + local_row * kTransposeStride + channel);
        const __half2 input23 = *reinterpret_cast<const __half2*>(
            shared_half_values + local_row * kTransposeStride + channel + 2);
        __half2 voltage01;
        __half2 voltage23;
        char4 old_trace = make_char4(0, 0, 0, 0);
        uint32_t old_trace_bits = 0;
        if constexpr (QKV_S10_STATE_MODE == 1 || QKV_S10_STATE_MODE == 3) {
          voltage01 = __halves2half2(initial, initial);
          voltage23 = voltage01;
        } else if constexpr (QKV_S10_STATE_MODE == 2 ||
                             QKV_S10_STATE_MODE == 4) {
          const uint64_t voltage_bits = qkv_s10_load_voltage64(
              half_voltage + route_index);
          voltage01 = __halves2half2(
              __ushort_as_half(static_cast<uint16_t>(voltage_bits)),
              __ushort_as_half(static_cast<uint16_t>(voltage_bits >> 16)));
          voltage23 = __halves2half2(
              __ushort_as_half(static_cast<uint16_t>(voltage_bits >> 32)),
              __ushort_as_half(static_cast<uint16_t>(voltage_bits >> 48)));
          old_trace_bits = *reinterpret_cast<const uint32_t*>(
              qkv_stbif.cumulative + cumulative_index);
        } else if (qkv_stbif.initialize_state) {
          voltage01 = __halves2half2(initial, initial);
          voltage23 = voltage01;
          old_trace = make_char4(0, 0, 0, 0);
        } else {
          voltage01 = *reinterpret_cast<const __half2*>(
              half_voltage + route_index);
          voltage23 = *reinterpret_cast<const __half2*>(
              half_voltage + route_index + 2);
          old_trace = *reinterpret_cast<const char4*>(
              qkv_stbif.cumulative + cumulative_index);
        }
        const __half2 accumulated01 =
            __hadd2(voltage01, __hmul2(input01, inverse2));
        const __half2 accumulated23 =
            __hadd2(voltage23, __hmul2(input23, inverse2));
        if constexpr (QKV_S10_STATE_MODE != 0) {
          const stbif_vec4::HalfUpdate next =
              stbif_vec4::update_half_voltage(
                  accumulated01, accumulated23, old_trace_bits, minimum,
                  maximum);
          const __half next_voltage[4] = {
              __low2half(next.voltage01), __high2half(next.voltage01),
              __low2half(next.voltage23), __high2half(next.voltage23)};
          const uint64_t voltage_bits =
              static_cast<uint64_t>(__half_as_ushort(next_voltage[0])) |
              (static_cast<uint64_t>(__half_as_ushort(next_voltage[1]))
               << 16) |
              (static_cast<uint64_t>(__half_as_ushort(next_voltage[2]))
               << 32) |
              (static_cast<uint64_t>(__half_as_ushort(next_voltage[3]))
               << 48);
          qkv_s10_store_voltage64(half_voltage + route_index, voltage_bits);
          if constexpr ((S106_FLAGS & 4) != 0 &&
                        (QKV_S10_STATE_MODE == 2 ||
                         QKV_S10_STATE_MODE == 4)) {
            if (next.state.trace != old_trace_bits) {
              *reinterpret_cast<uint32_t*>(
                  qkv_stbif.cumulative + cumulative_index) =
                  next.state.trace;
            }
          } else {
            *reinterpret_cast<uint32_t*>(
                qkv_stbif.cumulative + cumulative_index) = next.state.trace;
          }
          if constexpr (QKV_S10_STATE_MODE >= 3) {
            const uint32_t trace = next.state.trace;
            const uint8_t packed01 = static_cast<uint8_t>(
                (trace & 0x0fu) | ((trace >> 4) & 0xf0u));
            const uint8_t packed23 = static_cast<uint8_t>(
                ((trace >> 16) & 0x0fu) | ((trace >> 20) & 0xf0u));
            if (route < 2) {
              if (route == 0) {
                const int64_t packed_index =
                    (static_cast<int64_t>(head) *
                         qkv_stbif.padded_tokens +
                     row) *
                        32 +
                    (channel >> 1);
                *reinterpret_cast<uint16_t*>(qkv_stbif.cumulative_qk_s4 +
                                              packed_index) =
                    static_cast<uint16_t>(packed01) |
                    (static_cast<uint16_t>(packed23) << 8);
              } else {
                const uint32_t packed4 =
                    static_cast<uint32_t>(packed01) |
                    (static_cast<uint32_t>(packed23) << 8);
                const uint32_t packed8 = packed4 |
                    (__shfl_down_sync(0xffffffffu, packed4, 1) << 16);
                const int channel_chunk = channel >> 2;
                if ((channel_chunk & 1) == 0) {
                  const int n8 = row >> 3;
                  const int row_group = row & 7;
                  const int half = channel >> 5;
                  const int k_lane = (channel & 31) >> 3;
                  const int fragment_lane = row_group * 4 + k_lane;
                  const int64_t k_base =
                      (int64_t)qkv_stbif.heads *
                      qkv_stbif.padded_tokens * 32;
                  *reinterpret_cast<uint32_t*>(
                      qkv_stbif.cumulative_qk_s4 + k_base +
                      (((static_cast<int64_t>(head) *
                              (qkv_stbif.padded_tokens / 8) +
                          n8) *
                             2 +
                         half) *
                                32 +
                            fragment_lane) *
                          sizeof(uint32_t)) = packed8;
                }
              }
            } else {
              if constexpr (kS111QKVScratch) {
                // The four trace bytes already form one aligned channel word.
                // Pad each row by one word.  A 16-word row stride aliases the
                // four 8-token consumer groups onto the same shared banks;
                // the 17-word stride rotates them by eight banks and keeps
                // each four-lane byte extraction a broadcast.
                uint32_t* shared_trace_words =
                    reinterpret_cast<uint32_t*>(shared_half_values);
                shared_trace_words[
                    local_row * (G::BN / 4 + 1) + (channel >> 2)] = trace;
              } else {
                // The transpose tile is dead after this route-local neuron
                // update. Reuse the high byte of each half slot as an exact
                // int8 scratch value; a CTA-wide pass below packs token pairs
                // directly into the AV consumer's transposed s4 layout.
                uint8_t* shared_trace = reinterpret_cast<uint8_t*>(
                    shared_half_values +
                    local_row * kTransposeStride + channel);
                shared_trace[1] = static_cast<uint8_t>(trace);
                shared_trace[3] = static_cast<uint8_t>(trace >> 8);
                shared_trace[5] = static_cast<uint8_t>(trace >> 16);
                shared_trace[7] = static_cast<uint8_t>(trace >> 24);
              }
            }
          }
        } else {
          const __half accumulated[4] = {
              __low2half(accumulated01), __high2half(accumulated01),
              __low2half(accumulated23), __high2half(accumulated23)};
          const int traces[4] = {
              static_cast<int>(old_trace.x), static_cast<int>(old_trace.y),
              static_cast<int>(old_trace.z), static_cast<int>(old_trace.w)};
          __half next_voltage[4];
          char4 next_trace;
          char4 next_code;
          int8_t* next_traces = reinterpret_cast<int8_t*>(&next_trace);
          int8_t* next_codes = reinterpret_cast<int8_t*>(&next_code);
#pragma unroll
          for (int item = 0; item < 4; ++item) {
            int spike = 0;
            if (__hge(accumulated[item], one) && traces[item] < maximum) {
              spike = 1;
            } else if (__hlt(accumulated[item], zero) &&
                       traces[item] > minimum) {
              spike = -1;
            }
            const __half spike_half =
                spike > 0 ? one : (spike < 0 ? __hneg(one) : zero);
            next_voltage[item] = __hsub(accumulated[item], spike_half);
            next_traces[item] = static_cast<int8_t>(traces[item] + spike);
            next_codes[item] = static_cast<int8_t>(spike);
          }
          *reinterpret_cast<__half2*>(half_voltage + route_index) =
              __halves2half2(next_voltage[0], next_voltage[1]);
          *reinterpret_cast<__half2*>(half_voltage + route_index + 2) =
              __halves2half2(next_voltage[2], next_voltage[3]);
          *reinterpret_cast<char4*>(
              qkv_stbif.cumulative + cumulative_index) = next_trace;
          if (qkv_stbif.emit_aux) {
            *reinterpret_cast<char4*>(qkv_stbif.tracer + route_index) =
                next_trace;
            *reinterpret_cast<char4*>(qkv_stbif.codes + route_index) =
                next_code;
          }
        }
      } else {
        bool clear_padding = false;
        if constexpr (QKV_S10_STATE_MODE == 1 || QKV_S10_STATE_MODE == 3) {
          clear_padding = true;
        } else if constexpr (QKV_S10_STATE_MODE == 0) {
          clear_padding = qkv_stbif.initialize_state;
        }
        if (clear_padding && row < qkv_stbif.padded_tokens) {
          int64_t cumulative_index;
          if constexpr (S101_FIXED_NPAD == 2304) {
            cumulative_index =
                (static_cast<int64_t>(n_block) *
                     qkv_stbif.padded_tokens +
                 row) *
                    64 +
                channel;
          } else {
            cumulative_index =
                (int64_t)route * padded_route_elements +
                ((int64_t)head * qkv_stbif.padded_tokens + row) * 64 +
                channel;
          }
          *reinterpret_cast<char4*>(
              qkv_stbif.cumulative + cumulative_index) =
              make_char4(0, 0, 0, 0);
          if constexpr (QKV_S10_STATE_MODE == 3) {
            if (route < 2) {
              if (route == 0) {
                const int64_t packed_index =
                    (static_cast<int64_t>(head) *
                         qkv_stbif.padded_tokens +
                     row) *
                        32 +
                    (channel >> 1);
                *reinterpret_cast<uint16_t*>(qkv_stbif.cumulative_qk_s4 +
                                              packed_index) = 0;
              } else if (((channel >> 2) & 1) == 0) {
                const int n8 = row >> 3;
                const int row_group = row & 7;
                const int half = channel >> 5;
                const int k_lane = (channel & 31) >> 3;
                const int fragment_lane = row_group * 4 + k_lane;
                const int64_t k_base =
                    (int64_t)qkv_stbif.heads *
                    qkv_stbif.padded_tokens * 32;
                *reinterpret_cast<uint32_t*>(
                    qkv_stbif.cumulative_qk_s4 + k_base +
                    (((static_cast<int64_t>(head) *
                            (qkv_stbif.padded_tokens / 8) +
                        n8) *
                           2 +
                       half) *
                              32 +
                          fragment_lane) *
                        sizeof(uint32_t)) = 0;
              }
            }
          }
        }
      }
    }
    if constexpr (QKV_S10_STATE_MODE >= 3) {
      if (route == 2) {
        if constexpr ((S106_FLAGS & 16) != 0) {
          const int token_half = warp >> 2;
          asm volatile("bar.sync %0, 128;"
                       :
                       : "r"(1 + token_half)
                       : "memory");
        } else {
          __syncthreads();
        }
        // One CTA owns a 32-token V slab and all 64 channels. In the local
        // barrier variant each 128-thread group consumes only the 16 rows it
        // produced; the original mapping crossed the group boundary and was
        // therefore valid only after a CTA-wide barrier.
        const int group_thread = tid & 127;
        const int channel = (S106_FLAGS & 16) != 0
                                ? (group_thread >> 1)
                                : (tid >> 2);
        const int token_group = (S106_FLAGS & 16) != 0
                                    ? ((warp >> 2) * 2 + (group_thread & 1))
                                    : (tid & 3);
        const int local_token0 = token_group * 8;
        uint32_t packed = 0;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
          const int row = m_block * CTA_ROWS + local_token0 + item;
          uint8_t nibble = 0;
          if (row < M) {
            if constexpr (kS111QKVScratch) {
              const uint32_t* shared_trace_words =
                  reinterpret_cast<const uint32_t*>(shared_half_values);
              const uint32_t trace = shared_trace_words[
                  (local_token0 + item) * (G::BN / 4 + 1) +
                  (channel >> 2)];
              nibble = static_cast<uint8_t>(
                  (trace >> ((channel & 3) * 8)) & 0x0fu);
            } else {
              const uint8_t* shared_trace = reinterpret_cast<const uint8_t*>(
                  shared_half_values +
                  (local_token0 + item) * kTransposeStride + channel);
              nibble = shared_trace[1] & 0x0fu;
            }
          }
          packed |= static_cast<uint32_t>(nibble)
                    << ((item & 1) * 4 + (item >> 1) * 8);
        }
        const int n8 = channel >> 3;
        const int channel_group = channel & 7;
        const int k64 = m_block >> 1;
        const int half = m_block & 1;
        const int av_k_stages = (qkv_stbif.tokens + 63) / 64;
        const int k_lane = token_group;
        const int fragment_lane = channel_group * 4 + k_lane;
        *reinterpret_cast<uint32_t*>(
            qkv_stbif.cumulative_v_s4_t +
            (((static_cast<int64_t>(head) * 8 + n8) * av_k_stages + k64) *
                     2 +
                 half) *
                    128 +
                fragment_lane * 4) = packed;
        // ViT-B launches no CTA for rows 224..255. Let the final real slab
        // zero that fixed K256 tail so every AV padding nibble is defined.
        if (m_block * CTA_ROWS + CTA_ROWS >= M &&
            (m_block & 1) == 0 && tid < 256) {
          const int tail_n8 = (tid >> 5) & 7;
          const int tail_lane = tid & 31;
          *reinterpret_cast<uint32_t*>(
              qkv_stbif.cumulative_v_s4_t +
              (((static_cast<int64_t>(head) * 8 + tail_n8) * av_k_stages +
                k64) *
                       2 +
                   1) *
                      128 +
                  tail_lane * 4) = 0;
        }
      }
    }
  }

  if constexpr (!STBIF_FP16_TRANSPOSE && !LINEAR_FP16) {
  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
#pragma unroll
  for (int i = 0; i < G::MT; ++i) {
#pragma unroll
    for (int j = 0; j < G::NT; ++j) {
      const int row0 =
          m_block * CTA_ROWS + warp_m * (G::MT * 16) + i * 16 + group;
      const int row1 = row0 + 8;
      const int col0 =
          n_block * G::BN + warp_n * (G::NT * 8) + j * 8 + 2 * thread_in_group;
      const int col1 = col0 + 1;
      if (col0 < N) {
        const float scale0 = activation_scale * weight_scale[col0];
        const float bias0 = has_bias ? bias[col0] : 0.0f;
        if (row0 < M) {
          const int64_t index = (int64_t)row0 * N + col0;
          const float value = (float)total[i][j][0] * scale0 + bias0;
          if constexpr (FUSE_STBIF || FUSE_QKV_STBIF) {
            shared_values[(row0 - m_block * CTA_ROWS) * G::BN +
                          col0 - n_block * G::BN] = value;
          } else {
            output[index] = value;
          }
        }
        if (row1 < M) {
          const int64_t index = (int64_t)row1 * N + col0;
          const float value = (float)total[i][j][2] * scale0 + bias0;
          if constexpr (FUSE_STBIF || FUSE_QKV_STBIF) {
            shared_values[(row1 - m_block * CTA_ROWS) * G::BN +
                          col0 - n_block * G::BN] = value;
          } else {
            output[index] = value;
          }
        }
      }
      if (col1 < N) {
        const float scale1 = activation_scale * weight_scale[col1];
        const float bias1 = has_bias ? bias[col1] : 0.0f;
        if (row0 < M) {
          const int64_t index = (int64_t)row0 * N + col1;
          const float value = (float)total[i][j][1] * scale1 + bias1;
          if constexpr (FUSE_STBIF || FUSE_QKV_STBIF) {
            shared_values[(row0 - m_block * CTA_ROWS) * G::BN +
                          col1 - n_block * G::BN] = value;
          } else {
            output[index] = value;
          }
        }
        if (row1 < M) {
          const int64_t index = (int64_t)row1 * N + col1;
          const float value = (float)total[i][j][3] * scale1 + bias1;
          if constexpr (FUSE_STBIF || FUSE_QKV_STBIF) {
            shared_values[(row1 - m_block * CTA_ROWS) * G::BN +
                          col1 - n_block * G::BN] = value;
          } else {
            output[index] = value;
          }
        }
      }
    }
  }

  if constexpr (FUSE_STBIF) {
    __syncthreads();
    const int output_k_tiles = N / BK_BITS;
    // Grouped two-phase schedule (same recipe as the DyHT producer): the V and
    // K loads of four elements are independent, so issue them together before
    // any dependent ST-BIF arithmetic. Per-element op order is unchanged.
    // Items = CTA_ROWS rows x 2 half-words, 8 warps per iteration.
    constexpr int kGroup = 4;
    constexpr int kStbifIterations = CTA_ROWS / 4;
#pragma unroll
    for (int base = 0; base < kStbifIterations; base += kGroup) {
      float group_input[kGroup];
      float group_voltage[kGroup];
      int group_tracer[kGroup];
      int64_t group_index[kGroup];
      bool group_active[kGroup];
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        const int iteration = base + g;
        const int item = warp + iteration * 8;
        const int local_row = item >> 1;
        const int local_word = item & 1;
        const int row = m_block * CTA_ROWS + local_row;
        const int local_column = local_word * 32 + lane;
        const int column = n_block * G::BN + local_column;
        group_active[g] = row < M;
        if (group_active[g]) {
          const int64_t index = (int64_t)row * N + column;
          group_index[g] = index;
          group_input[g] =
              shared_values[local_row * G::BN + local_column];
          group_voltage[g] = initialize_state ? 0.5f : voltage[index];
          if (initialize_state) {
            group_tracer[g] = 0;
          } else if constexpr (STBIF_TRACER_INT8) {
            group_tracer[g] =
                static_cast<int>(static_cast<int8_t*>(tracer)[index]);
          } else {
            group_tracer[g] =
                static_cast<int>(static_cast<float*>(tracer)[index]);
          }
        }
      }
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        const int iteration = base + g;
        const int item = warp + iteration * 8;
        const int local_row = item >> 1;
        const int local_word = item & 1;
        const int row = m_block * CTA_ROWS + local_row;
        int code = 0;
        if (group_active[g]) {
          // Matches update_stbif_a2 exactly on preloaded operands.
          const float accumulated =
              group_voltage[g] + group_input[g] / stbif_threshold;
          if (accumulated >= 1.0f && group_tracer[g] < 2) {
            code = 1;
          } else if (accumulated < 0.0f && group_tracer[g] > 0) {
            code = -1;
          }
          voltage[group_index[g]] = accumulated - static_cast<float>(code);
          if constexpr (STBIF_TRACER_INT8) {
            static_cast<int8_t*>(tracer)[group_index[g]] =
                static_cast<int8_t>(group_tracer[g] + code);
          } else {
            static_cast<float*>(tracer)[group_index[g]] =
                static_cast<float>(group_tracer[g] + code);
          }
        }
        const uint32_t positive_word =
            __ballot_sync(0xffffffffu, code > 0);
        const uint32_t negative_word =
            __ballot_sync(0xffffffffu, code < 0);
        if (lane == 0) {
          const int word = n_block * 2 + local_word;
          const int64_t block =
              (int64_t)(row >> 7) * output_k_tiles + (word >> 4);
          const int64_t offset =
              block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
          output_positive[offset] = positive_word;
          output_negative[offset] = negative_word;
        }
      }
    }
  }

  if constexpr (FUSE_QKV_STBIF) {
    __syncthreads();
    const int route = n_block / qkv_stbif.heads;
    const int head = n_block - route * qkv_stbif.heads;
    const int64_t route_elements =
        (int64_t)qkv_stbif.heads * qkv_stbif.tokens * 64;
    const int64_t padded_route_elements =
        (int64_t)qkv_stbif.heads * qkv_stbif.padded_tokens * 64;
    const float threshold =
        route == 0 ? qkv_stbif.q_threshold
                   : (route == 1 ? qkv_stbif.k_threshold
                                 : qkv_stbif.v_threshold);
    const int maximum =
        route == 0 ? qkv_stbif.q_max
                   : (route == 1 ? qkv_stbif.k_max : qkv_stbif.v_max);
    const int minimum =
        route == 0 ? qkv_stbif.q_min
                   : (route == 1 ? qkv_stbif.k_min : qkv_stbif.v_min);
    const float initial =
        route == 0 ? qkv_stbif.q_initial
                   : (route == 1 ? qkv_stbif.k_initial
                                 : qkv_stbif.v_initial);
#pragma unroll
    for (int iteration = 0; iteration < CTA_ROWS / 4; ++iteration) {
      const int item = warp + iteration * 8;
      const int local_row = item >> 1;
      const int local_half = item & 1;
      const int row = m_block * CTA_ROWS + local_row;
      const int channel = local_half * 32 + lane;
      const int64_t route_base = (int64_t)route * route_elements;
      const int64_t padded_route_base =
          (int64_t)route * padded_route_elements;
      if (row < M) {
        const int64_t route_index =
            route_base +
            ((int64_t)head * qkv_stbif.tokens + row) * 64 + channel;
        float* float_voltage = static_cast<float*>(qkv_stbif.voltage);
        const float old_voltage = qkv_stbif.initialize_state
                                      ? initial
                                      : float_voltage[route_index];
        const int trace = qkv_stbif.initialize_state
                              ? 0
                              : (int)qkv_stbif.tracer[route_index];
        const float membrane =
            old_voltage +
            shared_values[local_row * G::BN + channel] / threshold;
        int spike = 0;
        if (membrane >= 1.0f && trace < maximum) {
          spike = 1;
        } else if (membrane < 0.0f && trace > minimum) {
          spike = -1;
        }
        const int8_t updated_trace = (int8_t)(trace + spike);
        const int64_t cumulative_index =
            padded_route_base +
            ((int64_t)head * qkv_stbif.padded_tokens + row) * 64 + channel;
        float_voltage[route_index] = membrane - (float)spike;
        if (qkv_stbif.emit_aux) {
          qkv_stbif.tracer[route_index] = updated_trace;
          qkv_stbif.codes[route_index] = (int8_t)spike;
        }
        qkv_stbif.cumulative[cumulative_index] = updated_trace;
      } else if (qkv_stbif.initialize_state &&
                 row < qkv_stbif.padded_tokens) {
        const int64_t cumulative_index =
            padded_route_base +
            ((int64_t)head * qkv_stbif.padded_tokens + row) * 64 + channel;
        qkv_stbif.cumulative[cumulative_index] = 0;
      }
    }
  }
  }
}

template <int WEIGHT_BITS, int SPARSITY, int CTA_ROWS,
          bool LINEAR_FP16 = false,
          bool LINEAR_FP16_TRANSPOSE = false,
          bool DUAL_A2_ACCUM = false,
          int FIXED_K_TILES = 0,
          bool K256_PIPELINE = false,
          bool K256_ZERO_SKIP = false,
          int ACTIVATION_MODE = 0,
          int CTA_COLS = 64,
          bool S9_ROLLBACK = true,
          bool S9_DEFER_STATE_COMMIT = false,
          bool S9_LAZY_RETAINED_COMMIT = false,
          bool S74_PADDED_TRANSPOSE_ALIAS = false,
          bool S74_FC2_WEIGHT_3_STAGE = false,
          bool S74_QKV_TRANSPOSE_3CTA = false,
          bool S75_REUSE_A_W4_PLANES = false,
          int S101_FIXED_NPAD = 0,
          int S106_FLAGS = 0>
void launch_wna2_fused_linear_geometry(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* output, int M, int N, int Npad, int K, int KW,
    float activation_scale, const int* tile_list, const int* tile_count,
    const uint8_t* fine_flags, const uint8_t* positive_fine_flags,
    const uint8_t* negative_fine_flags, int max_tiles, bool has_bias,
    cudaStream_t stream, float* rollback_voltage = nullptr,
    void* rollback_tracer = nullptr) {
  using G = Wna2FusedGeometry<CTA_ROWS, CTA_COLS>;
  constexpr int kStages =
      K256_PIPELINE ? 2 : wna2_stage_count(SPARSITY, false, false, CTA_ROWS);
  constexpr int kActivationStageWords =
      K256_PIPELINE
          ? (((ACTIVATION_MODE == 0 || ACTIVATION_MODE == 2 ||
               ACTIVATION_MODE == 4)
                  ? G::A_WORDS
                  : G::A_WORDS / 2))
          : 2 * G::A_WORDS;
  constexpr int kWeightStageWords =
      K256_PIPELINE ? WEIGHT_BITS * (G::W_WORDS / 2)
                    : WEIGHT_BITS * G::W_WORDS;
  constexpr int kStageBytes =
      (kStages * kActivationStageWords +
       (S74_FC2_WEIGHT_3_STAGE ? 3 : kStages) * kWeightStageWords) *
      sizeof(uint32_t);
  constexpr int kTransposeBytes =
      LINEAR_FP16_TRANSPOSE
          ? CTA_ROWS * (G::BN + (S74_PADDED_TRANSPOSE_ALIAS ? 8 : 0)) *
                static_cast<int>(sizeof(__half))
          : 0;
  constexpr int kSharedBytes =
      S74_PADDED_TRANSPOSE_ALIAS
          ? (kStageBytes > kTransposeBytes ? kStageBytes : kTransposeBytes)
          : kStageBytes + kTransposeBytes;
  static_assert(
      !S74_QKV_TRANSPOSE_3CTA ||
          (kStageBytes == 20 * 1024 && kTransposeBytes == 4608 &&
           kSharedBytes == 20 * 1024),
      "S7.4 QKV three-CTA resource contract changed unexpectedly");
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        wna2_fused_linear_kernel<WEIGHT_BITS, SPARSITY, CTA_ROWS, false,
                                 false, false, false, LINEAR_FP16,
                                 LINEAR_FP16_TRANSPOSE, 0,
                                 DUAL_A2_ACCUM, FIXED_K_TILES,
                                 K256_PIPELINE, false, false,
                                 K256_ZERO_SKIP, false, ACTIVATION_MODE,
                                 false, CTA_COLS, S9_ROLLBACK, false,
                                 S9_DEFER_STATE_COMMIT,
                                 S9_LAZY_RETAINED_COMMIT, false,
                                 S74_PADDED_TRANSPOSE_ALIAS,
                                 S74_FC2_WEIGHT_3_STAGE,
                                 S74_QKV_TRANSPOSE_3CTA,
                                 S75_REUSE_A_W4_PLANES, false, 0, false, 0,
                                 false, S101_FIXED_NPAD, false, S106_FLAGS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  // Dense fp32 output has no padded-row consumer, so skip fully-idle row CTAs.
  dim3 grid(Npad / Wna2FusedGeometry<CTA_ROWS, CTA_COLS>::BN,
            (M + CTA_ROWS - 1) / CTA_ROWS);
  wna2_fused_linear_kernel<WEIGHT_BITS, SPARSITY, CTA_ROWS, false, false,
                           false, false, LINEAR_FP16,
                           LINEAR_FP16_TRANSPOSE, 0, DUAL_A2_ACCUM,
                           FIXED_K_TILES, K256_PIPELINE, false, false,
                           K256_ZERO_SKIP, false, ACTIVATION_MODE, false,
                           CTA_COLS, S9_ROLLBACK, false,
                           S9_DEFER_STATE_COMMIT,
                           S9_LAZY_RETAINED_COMMIT, false,
                           S74_PADDED_TRANSPOSE_ALIAS,
                           S74_FC2_WEIGHT_3_STAGE,
                           S74_QKV_TRANSPOSE_3CTA,
                           S75_REUSE_A_W4_PLANES, false, 0, false, 0, false,
                           S101_FIXED_NPAD, false, S106_FLAGS>
      <<<grid, N_THREADS, kSharedBytes, stream>>>(
      p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N, Npad,
      K, KW, activation_scale, tile_list, tile_count, fine_flags,
      positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
      rollback_voltage, rollback_tracer, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr,
      1.0f, false, {}, nullptr, nullptr, nullptr);
}

template <int CTA_ROWS, bool STBIF_TRACER_INT8,
          bool STBIF_FP16_TRANSPOSE = false, int FC1_STATE_MODE = 0,
          bool DUAL_A2_ACCUM = false, int FIXED_K_TILES = 0,
          bool S8_SEGMENT_PACK = false,
          bool S81_K64_FLAGS = false,
          bool S9_FC1_SCHEDULE = false,
          int CTA_COLS = 64,
          bool S9_NEXT_FC1_ROLLBACK = false,
          bool S9_DEFER_STATE_COMMIT = false,
          bool S9_LAZY_RETAINED_COMMIT = false,
          bool S74_PADDED_TRANSPOSE_ALIAS = false,
          bool S75_REUSE_A_W4_PLANES = false,
          bool S10_PACKED_STBIF = false,
          bool FC1_TAIL_ZERO_FAST = false,
          bool K256_PIPELINE = false,
          int S101_FIXED_NPAD = 0,
          int S106_FLAGS = 0,
          int S106_FC1_PREFETCH_MODE = 0>
void launch_w4a2_stbif_pack_geometry(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* voltage, void* tracer,
    uint32_t* output_positive, uint32_t* output_negative,
    int* output_s8_segment_counts,
    uint32_t* output_s8_segment_entries,
    uint8_t* output_s81_k64_flags, int M, int N,
    int K, int KW, float activation_scale, float threshold, bool has_bias,
    bool initialize_state, cudaStream_t stream,
    uint32_t* output_s9_block_state = nullptr,
    uint8_t* output_s9_density_tags = nullptr,
    const uint8_t* previous_s9_density_tags = nullptr,
    uint32_t* output_s81_int4_fragments = nullptr) {
  constexpr int kStages =
      K256_PIPELINE
          ? 2
          : wna2_stage_count(kSparsityDense, true, false, CTA_ROWS);
  using G = Wna2FusedGeometry<CTA_ROWS, CTA_COLS>;
  constexpr int kStageActivationWords =
      K256_PIPELINE ? G::A_WORDS : 2 * G::A_WORDS;
  constexpr int kStageWeightWords =
      K256_PIPELINE ? kW4Planes * (G::W_WORDS / 2)
                    : kW4Planes * G::W_WORDS;
  constexpr int kStageBytes =
      kStages * (kStageActivationWords + kStageWeightWords) *
      sizeof(uint32_t);
  constexpr int kTransposeBytes =
      STBIF_FP16_TRANSPOSE
          ? CTA_ROWS * (G::BN + (S74_PADDED_TRANSPOSE_ALIAS ? 8 : 0)) *
                static_cast<int>(sizeof(__half))
          : CTA_ROWS * G::BN * static_cast<int>(sizeof(float));
  constexpr int kExtraBytes =
      (S9_FC1_SCHEDULE && CTA_COLS == 256)
          ? (2 * CTA_ROWS * (CTA_COLS / 32) * sizeof(uint32_t) +
             CTA_ROWS * CTA_COLS * sizeof(int8_t))
          : ((S8_SEGMENT_PACK || S81_K64_FLAGS || S9_FC1_SCHEDULE)
                 ? CTA_ROWS * 2 * 2 * sizeof(uint32_t)
                 : 0);
  constexpr int kEpilogueBytes = kTransposeBytes + kExtraBytes;
  constexpr int kSharedBytes =
      S74_PADDED_TRANSPOSE_ALIAS
          ? (kStageBytes > kEpilogueBytes ? kStageBytes : kEpilogueBytes)
          : kStageBytes + kEpilogueBytes;
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        wna2_fused_linear_kernel<kW4Planes, kSparsityDense, CTA_ROWS, true,
                                 false, STBIF_TRACER_INT8,
                                 STBIF_FP16_TRANSPOSE, false, false,
                                 FC1_STATE_MODE, DUAL_A2_ACCUM,
                                 FIXED_K_TILES, K256_PIPELINE,
                                 S8_SEGMENT_PACK, S81_K64_FLAGS, false, false,
                                 0, S9_FC1_SCHEDULE, CTA_COLS, true,
                                 S9_NEXT_FC1_ROLLBACK,
                                 S9_DEFER_STATE_COMMIT,
                                 S9_LAZY_RETAINED_COMMIT, false,
                                 S74_PADDED_TRANSPOSE_ALIAS, false, false,
                                 S75_REUSE_A_W4_PLANES, false, 0,
                                 S10_PACKED_STBIF, 0,
                                 FC1_TAIL_ZERO_FAST, S101_FIXED_NPAD, false,
                                 S106_FLAGS, S106_FC1_PREFETCH_MODE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  // The default contract covers every padded row on every step.  S10.1 clips
  // fully invalid CTAs; its T1 specialization distributes the untouched tail
  // clear over the live grid and the persistent words remain zero afterward.
  const int padded_rows = (M + BM - 1) / BM * BM;
  const int launch_rows =
      FC1_TAIL_ZERO_FAST ? (M + CTA_ROWS - 1) / CTA_ROWS
                         : padded_rows / CTA_ROWS;
  dim3 grid(N / Wna2FusedGeometry<CTA_ROWS, CTA_COLS>::BN,
            launch_rows);
  wna2_fused_linear_kernel<kW4Planes, kSparsityDense, CTA_ROWS, true, false,
                           STBIF_TRACER_INT8, STBIF_FP16_TRANSPOSE, false,
                           false, FC1_STATE_MODE, DUAL_A2_ACCUM,
                           FIXED_K_TILES, K256_PIPELINE, S8_SEGMENT_PACK,
                           S81_K64_FLAGS, false, false, 0,
                           S9_FC1_SCHEDULE, CTA_COLS, true,
                           S9_NEXT_FC1_ROLLBACK,
                           S9_DEFER_STATE_COMMIT,
                           S9_LAZY_RETAINED_COMMIT, false,
                           S74_PADDED_TRANSPOSE_ALIAS, false, false,
                           S75_REUSE_A_W4_PLANES, false, 0,
                           S10_PACKED_STBIF, 0,
                           FC1_TAIL_ZERO_FAST, S101_FIXED_NPAD, false,
                           S106_FLAGS, S106_FC1_PREFETCH_MODE>
      <<<grid, Wna2FusedGeometry<CTA_ROWS, CTA_COLS>::THREADS,
         kSharedBytes, stream>>>(
          p_frag, n_frag, packed_weight, weight_scale, bias, nullptr, M, N, N,
          K, KW, activation_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
          0, has_bias, voltage, tracer, output_positive, output_negative,
          output_s8_segment_counts, output_s8_segment_entries,
          nullptr, nullptr, output_s81_k64_flags, threshold,
          initialize_state, {}, output_s9_block_state,
          output_s9_density_tags, previous_s9_density_tags,
          nullptr, nullptr, nullptr, output_s81_int4_fragments);
}

template <int FC1_STATE_MODE, bool DUAL_A2_ACCUM, int FIXED_K_TILES>
void launch_w4a2_stbif_rowslab_pack_geometry(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* voltage, void* tracer,
    uint32_t* output_positive, uint32_t* output_negative,
    uint32_t* output_s8_row_headers,
    uint32_t* output_s8_row_entries, int M, int N, int K, int KW,
    float activation_scale, float threshold, bool has_bias,
    bool initialize_state, cudaStream_t stream) {
  constexpr int kStages =
      wna2_stage_count(kSparsityDense, true, false, 32);
  constexpr int kSharedBytes =
      kStages *
          (2 * Wna2FusedGeometry<32>::A_WORDS +
           kW4Planes * FRAG_B_BLOCK) *
          sizeof(uint32_t) +
      32 * Wna2FusedGeometry<32>::BN * sizeof(__half) +
      32 * 2 * 2 * sizeof(uint32_t);
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        wna2_fused_linear_kernel<
            kW4Planes, kSparsityDense, 32, true, false, true, true, false,
            false, FC1_STATE_MODE, DUAL_A2_ACCUM, FIXED_K_TILES, false,
            false, false, false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  const int padded_rows = (M + BM - 1) / BM * BM;
  const dim3 grid(N / Wna2FusedGeometry<32>::BN, padded_rows / 32);
  wna2_fused_linear_kernel<
      kW4Planes, kSparsityDense, 32, true, false, true, true, false, false,
      FC1_STATE_MODE, DUAL_A2_ACCUM, FIXED_K_TILES, false, false, false,
      false, true>
      <<<grid, N_THREADS, kSharedBytes, stream>>>(
          p_frag, n_frag, packed_weight, weight_scale, bias, nullptr, M, N, N,
          K, KW, activation_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
          0, has_bias, voltage, tracer, output_positive, output_negative,
          nullptr, nullptr, output_s8_row_headers, output_s8_row_entries,
          nullptr, threshold, initialize_state, {}, nullptr, nullptr,
          nullptr);
}

template <int FC1_STATE_MODE, bool DUAL_A2_ACCUM, int FIXED_K_TILES>
void launch_w4a2_stbif_s83_rowslab_pack_geometry(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* voltage, void* tracer,
    uint32_t* output_positive, uint32_t* output_negative,
    uint32_t* output_s83_row_headers,
    int16_t* output_s83_row_k_indices,
    uint64_t* output_s83_row_masks, int M, int N, int K, int KW,
    float activation_scale, float threshold, bool has_bias,
    bool initialize_state, cudaStream_t stream) {
  constexpr int kStages =
      wna2_stage_count(kSparsityDense, true, false, 32);
  constexpr int kSharedBytes =
      kStages *
          (2 * Wna2FusedGeometry<32>::A_WORDS +
           kW4Planes * FRAG_B_BLOCK) *
          sizeof(uint32_t) +
      32 * Wna2FusedGeometry<32>::BN * sizeof(__half) +
      32 * 2 * 2 * sizeof(uint32_t);
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        wna2_fused_linear_kernel<
            kW4Planes, kSparsityDense, 32, true, false, true, true, false,
            false, FC1_STATE_MODE, DUAL_A2_ACCUM, FIXED_K_TILES, false,
            false, false, false, false, 0, false, 64, true, false, false,
            false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  const int padded_rows = (M + BM - 1) / BM * BM;
  const dim3 grid(N / Wna2FusedGeometry<32>::BN, padded_rows / 32);
  wna2_fused_linear_kernel<
      kW4Planes, kSparsityDense, 32, true, false, true, true, false, false,
      FC1_STATE_MODE, DUAL_A2_ACCUM, FIXED_K_TILES, false, false, false,
      false, false, 0, false, 64, true, false, false, false, true>
      <<<grid, N_THREADS, kSharedBytes, stream>>>(
          p_frag, n_frag, packed_weight, weight_scale, bias, nullptr, M, N, N,
          K, KW, activation_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
          0, has_bias, voltage, tracer, output_positive, output_negative,
          nullptr, nullptr, nullptr, nullptr, nullptr, threshold,
          initialize_state, {}, nullptr, nullptr, nullptr,
          output_s83_row_headers, output_s83_row_k_indices,
          output_s83_row_masks);
}

int w4_fc1_fuse_m_tile() {
  // M32 is the measured FC1-FUSE default (env-flip A/B/A/B 2026-07-25:
  // 3.298/3.297 vs 3.198/3.206 ms/T4 median, +100 us). Smem 40->28KB and
  // grid 192->336 CTAs on the ViT-B shape; M64 stays as the explicit
  // rollback via BGEMM_W4A2_FC1_M_TILE=64.
  const char* value = std::getenv("BGEMM_W4A2_FC1_M_TILE");
  if (value != nullptr && std::strcmp(value, "64") == 0) return 64;
  return 32;
}

bool s6_fc1_state_specialization_enabled() {
  const char* variant = std::getenv("BGEMM_SNN_OPT_VARIANT");
  return variant != nullptr &&
         (std::strcmp(variant, "S6") == 0 ||
          std::strcmp(variant, "S7") == 0 ||
          std::strcmp(variant, "S7.1") == 0 ||
          std::strcmp(variant, "S7.2") == 0 ||
          std::strcmp(variant, "S7.3") == 0 ||
          std::strcmp(variant, "S7.4") == 0 ||
          std::strcmp(variant, "S7.5") == 0 ||
          std::strcmp(variant, "S8.1") == 0 ||
          std::strcmp(variant, "S8.3") == 0 ||
          std::strcmp(variant, "S8") == 0);
}

bool s7_4_variant_enabled() {
  const char* variant = std::getenv("BGEMM_SNN_OPT_VARIANT");
  return variant != nullptr &&
         (std::strcmp(variant, "S7.4") == 0 ||
          std::strcmp(variant, "S7.5") == 0);
}

bool s7_5_variant_enabled() {
  const char* variant = std::getenv("BGEMM_SNN_OPT_VARIANT");
  return variant != nullptr && std::strcmp(variant, "S7.5") == 0;
}

bool s10_fused_stbif_vec4_enabled() {
  const char* mode = std::getenv("BGEMM_S10_FUSED_STBIF_VEC4");
  const bool enabled = mode != nullptr && std::strcmp(mode, "1") == 0;
  // Keep the original S10 switch as a compatibility alias. Existing graph
  // capture and benchmark commands therefore select one coherent S10 path.
  const char* legacy_mode = std::getenv("BGEMM_S10_QKV_TAIL");
  return enabled ||
         (legacy_mode != nullptr && std::strcmp(legacy_mode, "1") == 0);
}

bool s10_fc1_vec4_enabled() {
  if (!s10_fused_stbif_vec4_enabled()) return false;
  const char* mode = std::getenv("BGEMM_S10_FC1_VEC4");
  // Opt-in only: the best half2 mapping remains slower than the mature
  // lane-per-channel ballot path on RTX 4090.
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s10_endpoint_vec4_enabled() {
  if (!s10_fused_stbif_vec4_enabled()) return false;
  const char* mode = std::getenv("BGEMM_S10_ENDPOINT_VEC4");
  // Endpoint math is FP32 and already uses half2/char4 IO. Packed byte
  // predicates add more work than they remove on Ada, so keep this candidate
  // opt-in while S10 retains the mature vector-IO endpoint by default.
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s10_6_component_enabled(const char* name) {
  const char* mode = std::getenv(name);
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

int s12_binary_gate(const char* name) {
  const char* mode = std::getenv(name);
  if (mode == nullptr || std::strcmp(mode, "0") == 0) return 0;
  TORCH_CHECK(std::strcmp(mode, "1") == 0, name,
              " must be exactly 0 or 1, got ", mode);
  return 1;
}

bool s12_t1_w4a1_enabled() {
  const int fc1 = s12_binary_gate("BGEMM_S12_FC1_T1_POSITIVE_ONLY");
  const int fc2 = s12_binary_gate("BGEMM_S12_FC2_T1_W4A1");
  TORCH_CHECK(fc1 == fc2,
              "S12 FC1 positive-only and FC2 W4A1 gates must be enabled "
              "or disabled together");
  return fc1 != 0;
}

int s12_1_fc2_tile_columns() {
  const char* mode = std::getenv("BGEMM_S12_1_FC2_TILE");
  if (mode == nullptr || mode[0] == '\0' || std::strcmp(mode, "0") == 0)
    return 0;
  TORCH_CHECK(s12_t1_w4a1_enabled(),
              "BGEMM_S12_1_FC2_TILE requires the paired S12 gates");
  if (std::strcmp(mode, "M32N64") == 0) return 64;
  if (std::strcmp(mode, "M32N32") == 0) return 32;
  TORCH_CHECK(false,
              "BGEMM_S12_1_FC2_TILE must be 0, M32N64, or M32N32, got ",
              mode);
  return 0;
}

int s10_6_endpoint_flags() {
  int flags = 0;
  if (s10_6_component_enabled("BGEMM_S10_6_ENDPOINT_PARAM_HOIST")) flags |= 1;
  if (s10_6_component_enabled("BGEMM_S10_6_ENDPOINT_DIRECT_PACK")) flags |= 2;
  if (s10_6_component_enabled("BGEMM_S10_6_TRACE_STORE_SKIP")) flags |= 4;
  return flags;
}

int s10_7_endpoint_flags() {
  int flags = 0;
  if (s10_6_component_enabled("BGEMM_S10_7_FIXED_SHAPE_BASES")) flags |= 64;
  if (s10_6_component_enabled("BGEMM_S10_7_ENDPOINT_HALF4_IO")) flags |= 128;
  if (s10_6_component_enabled("BGEMM_S10_7_ENDPOINT_STATE_PREFETCH"))
    flags |= 256;
  if (s10_6_component_enabled("BGEMM_S10_7_REGISTER_OWNER")) flags |= 512;
  if (s10_6_component_enabled("BGEMM_S11_CUSTOM_OWNER")) flags |= 1024;
  if (s10_6_component_enabled("BGEMM_S11_PROJECTION_OWNER")) flags |= 2048;
  if (s10_6_component_enabled("BGEMM_S11_1_FC2_PLANE_SEED"))
    flags |= kS111Fc2PlaneSeed;
  if (s10_6_component_enabled("BGEMM_S11_1_ENDPOINT_HALF2"))
    flags |= kS111EndpointHalf2;
  if (s10_6_component_enabled("BGEMM_S11_1_ADDRESS32"))
    flags |= kS111Address32;
  if (s10_6_component_enabled("BGEMM_S11_1_DYNAMIC_M_PADDING"))
    flags |= kS111DynamicMPadding;
  if (s12_t1_w4a1_enabled()) flags |= kS12Fc2T1W4A1;
  return flags;
}

int s10_6_qkv_flags() {
  int flags = 0;
  if (s10_6_component_enabled("BGEMM_S10_6_TRACE_STORE_SKIP")) flags |= 4;
  if (s10_6_component_enabled("BGEMM_S10_6_QKV_V_DIRECT_PACK")) flags |= 16;
  if (s10_6_component_enabled("BGEMM_S11_QKV_OWNER"))
    flags |= 512 | 1024 | 4096;
  if (s10_6_component_enabled("BGEMM_S11_1_QKV_WORD_SCRATCH"))
    flags |= kS111QKVWordScratch;
  if (s10_6_component_enabled("BGEMM_S11_1_ADDRESS32"))
    flags |= kS111Address32;
  return flags;
}

int s10_6_fc1_flags() {
  int flags = 0;
  if (s10_6_component_enabled("BGEMM_S10_6_TRACE_STORE_SKIP")) flags |= 4;
  if (s10_6_component_enabled("BGEMM_S10_6_FC1_PAIR_BARRIER")) flags |= 8;
  if (s10_6_component_enabled("BGEMM_S10_6_FC1_INIT_STATE_ELIDE")) flags |= 32;
  if (s10_6_component_enabled("BGEMM_S10_7_FC1_REGISTER_OWNER")) flags |= 512;
  if (s10_6_component_enabled("BGEMM_S11_CUSTOM_OWNER")) flags |= 1024;
  if (s10_6_component_enabled("BGEMM_S11_FC1_INIT_OWNER")) flags |= 2048;
  if (s10_6_component_enabled("BGEMM_S11_1_FC1_INIT_VECTOR_STORE"))
    flags |= kS111Fc1InitVectorStore;
  if (s10_6_component_enabled("BGEMM_S11_1_FC1_LATE_VOLTAGE"))
    flags |= kS111Fc1LateVoltage;
  if (s10_6_component_enabled("BGEMM_S11_1_ADDRESS32"))
    flags |= kS111Address32;
  if (s12_t1_w4a1_enabled()) flags |= kS12Fc1T1PositiveOnly;
  return flags;
}

int s10_6_fc1_prefetch_mode() {
  const char* mode = std::getenv("BGEMM_S10_6_FC1_PREFETCH");
  if (mode == nullptr || mode[0] == '\0' || std::strcmp(mode, "FULL") == 0 ||
      std::strcmp(mode, "0") == 0) return 0;
  if (std::strcmp(mode, "CHUNKED") == 0) return 1;
  if (std::strcmp(mode, "LATE") == 0) return 2;
  TORCH_CHECK(false, "BGEMM_S10_6_FC1_PREFETCH must be FULL, CHUNKED, or LATE");
  return 0;
}

bool s10_1_index_optimization_enabled() {
  const char* mode = std::getenv("BGEMM_S10_1_INDEX_OPT");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s10_1_index_component_enabled(const char* name) {
  if (!s10_1_index_optimization_enabled()) return false;
  const char* mode = std::getenv(name);
  // Every S10.1 index candidate is opt-in.  The end-to-end ABBA experiments
  // did not find a component that passed the all-horizon acceptance gate, so
  // an unset component must preserve the production S10 cubin.
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s10_1_fc1_tail_zero_enabled() {
  const char* mode = std::getenv("BGEMM_S10_1_FC1_TAIL_ZERO");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s10_1_fc1_k256_pipeline_enabled() {
  const char* mode = std::getenv("BGEMM_S10_1_FC1_K256_PIPELINE");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s10_1_fc1_m64n32_enabled() {
  const char* mode = std::getenv("BGEMM_S10_1_FC1_TILE");
  return mode != nullptr && std::strcmp(mode, "M64N32") == 0;
}

bool s10_1_endpoint_m64n32_enabled(int input_features) {
  const char* mode = std::getenv("BGEMM_S10_1_ENDPOINT_TILE");
  if (mode == nullptr) return false;
  if (std::strcmp(mode, "M64N32") == 0) return true;
  if (input_features == 768 &&
      std::strcmp(mode, "PROJECTION_M64N32") == 0) {
    return true;
  }
  return input_features == 3072 &&
         std::strcmp(mode, "FC2_M64N32") == 0;
}

bool s7_5_a_reuse_enabled(const char* override_name,
                          bool default_enabled = true) {
  if (!s7_5_variant_enabled()) return false;
  const char* master = std::getenv("BGEMM_S7_5_FOUR_PLANE_A_REUSE");
  if (master != nullptr && std::strcmp(master, "0") == 0) return false;
  const char* mode = std::getenv(override_name);
  return mode == nullptr ? default_enabled : std::strcmp(mode, "0") != 0;
}

bool s7_4_transpose_alias_enabled() {
  if (!s7_4_variant_enabled()) return false;
  const char* mode = std::getenv("BGEMM_S7_4_TRANSPOSE_ALIAS");
  return mode == nullptr || std::strcmp(mode, "0") != 0;
}

bool s7_4_fc2_weight_3_stage_enabled() {
  if (!s7_4_variant_enabled()) return false;
  const char* mode = std::getenv("BGEMM_S7_4_FC2_WEIGHT_3_STAGE");
  // A/B on RTX 4090 showed that 23 commit groups cost more than the extra
  // weight prefetch window saves. Keep the implementation for controlled
  // experiments, but do not place the rejected candidate on the S7.4 path.
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

int s7_4_qkv_transpose_mode() {
  if (!s7_4_variant_enabled() || !s7_4_transpose_alias_enabled()) return 0;
  const char* mode = std::getenv("BGEMM_S7_4_QKV_TRANSPOSE_MODE");
  // The 2-CTA specialization keeps K768 fully unrolled and halves QKV global
  // store sectors.  The 3-CTA resource experiment stays opt-in: QKV launches
  // only 252 CTAs on the 128-SM RTX 4090, so its third slot is not exercised.
  if (mode == nullptr) return 2;
  if (std::strcmp(mode, "0") == 0 || std::strcmp(mode, "direct") == 0) {
    return 0;
  }
  if (std::strcmp(mode, "2") == 0 || std::strcmp(mode, "2cta") == 0) {
    return 2;
  }
  if (std::strcmp(mode, "3") == 0 || std::strcmp(mode, "3cta") == 0) {
    return 3;
  }
  TORCH_CHECK(false,
              "BGEMM_S7_4_QKV_TRANSPOSE_MODE must be direct, 2cta, or 3cta");
  return 0;
}

bool s6_fc1_steady_prefetch_enabled() {
  const char* mode = std::getenv("BGEMM_S6_FC1_STATE_PREFETCH");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s6_fc1_dual_a2_accumulator_enabled() {
  const char* mode = std::getenv("BGEMM_S6_FC1_DUAL_A2_ACCUM");
  return mode == nullptr || std::strcmp(mode, "0") != 0;
}

bool s9_defer_state_commit_enabled() {
  const char* mode = std::getenv("BGEMM_S9_DEFER_STATE_COMMIT");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s9_lazy_retained_commit_enabled() {
  const char* mode = std::getenv("BGEMM_S9_LAZY_RETAINED_COMMIT");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

bool s9_fc1_gated_commit_enabled() {
  const char* mode = std::getenv("BGEMM_S9_FC1_GATED_COMMIT");
  return mode != nullptr && std::strcmp(mode, "1") == 0;
}

void launch_w4a2_stbif_pack(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* voltage, void* tracer, bool tracer_is_int8,
    uint32_t* output_positive, uint32_t* output_negative,
    int* output_s8_segment_counts,
    uint32_t* output_s8_segment_entries,
    uint32_t* output_s8_row_headers,
    uint32_t* output_s8_row_entries,
    uint32_t* output_s83_row_headers,
    int16_t* output_s83_row_k_indices,
    uint64_t* output_s83_row_masks,
    uint8_t* output_s81_k64_flags,
    uint32_t* output_s81_int4_fragments,
    uint32_t* output_s9_block_state,
    uint8_t* output_s9_density_tags,
    const uint8_t* previous_s9_density_tags, int M, int N,
    int K, int KW, float activation_scale, float threshold, bool has_bias,
    bool initialize_state, bool fp16_transpose, cudaStream_t stream) {
  if (fp16_transpose) {
    const bool s6_specialized = s6_fc1_state_specialization_enabled();
    const bool dual_accumulator =
        s6_specialized && s6_fc1_dual_a2_accumulator_enabled() &&
        N == 3072 && K == 768;
    const bool s8_segment_pack =
        output_s8_segment_counts != nullptr &&
        output_s8_segment_entries != nullptr;
    const bool s8_row_slab_pack =
        output_s8_row_headers != nullptr &&
        output_s8_row_entries != nullptr;
    const bool s83_row_slab_pack =
        output_s83_row_headers != nullptr &&
        output_s83_row_k_indices != nullptr &&
        output_s83_row_masks != nullptr;
    const bool s81_k64_flags = output_s81_k64_flags != nullptr;
    TORCH_CHECK(
        (output_s81_int4_fragments != nullptr) == s81_k64_flags,
        "S8.1 K64 bitmap and INT4 fragments must be supplied together");
    const bool s9_fc1_schedule =
        output_s9_block_state != nullptr &&
        output_s9_density_tags != nullptr;
    if (s9_fc1_schedule) {
      TORCH_CHECK(!s8_segment_pack && !s8_row_slab_pack &&
                      !s83_row_slab_pack && !s81_k64_flags,
                  "S9 FC1 scheduling cannot share an S8 output format");
      TORCH_CHECK(dual_accumulator && M == 197 && N == 3072 && K == 768,
                  "S9 FC1 scheduling requires the S7.2 ViT-B FC1 kernel");
      if (s9_fc1_gated_commit_enabled()) {
        TORCH_CHECK(s9_defer_state_commit_enabled() &&
                        !s9_lazy_retained_commit_enabled(),
                    "FC1 gated commit requires deferred, non-lazy S9.2 state");
        if (initialize_state) {
          launch_w4a2_stbif_pack_geometry<
              32, true, true, 1, true, 2, false, false, true, 256, false,
              true, false>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream, output_s9_block_state,
              output_s9_density_tags, previous_s9_density_tags);
        } else if (s6_fc1_steady_prefetch_enabled()) {
          launch_w4a2_stbif_pack_geometry<
              32, true, true, 2, true, 2, false, false, true, 256, false,
              true, false>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream, output_s9_block_state,
              output_s9_density_tags, previous_s9_density_tags);
        } else {
          launch_w4a2_stbif_pack_geometry<
              32, true, true, 0, true, 2, false, false, true, 256, false,
              true, false>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream, output_s9_block_state,
              output_s9_density_tags, previous_s9_density_tags);
        }
        return;
      }
      const auto launch_s9 = [&](auto defer_state_commit,
                                 auto lazy_retained_commit) {
        constexpr bool kDeferStateCommit =
            decltype(defer_state_commit)::value;
        constexpr bool kLazyRetainedCommit =
            decltype(lazy_retained_commit)::value;
        if (initialize_state) {
          launch_w4a2_stbif_pack_geometry<
              32, true, true, 1, true, 2, false, false, true, 64, false,
              kDeferStateCommit, kLazyRetainedCommit>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream, output_s9_block_state,
              output_s9_density_tags, previous_s9_density_tags);
        } else if (s6_fc1_steady_prefetch_enabled()) {
          launch_w4a2_stbif_pack_geometry<
              32, true, true, 2, true, 2, false, false, true, 64, false,
              kDeferStateCommit, kLazyRetainedCommit>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream, output_s9_block_state,
              output_s9_density_tags, previous_s9_density_tags);
        } else {
          launch_w4a2_stbif_pack_geometry<
              32, true, true, 0, true, 2, false, false, true, 64, false,
              kDeferStateCommit, kLazyRetainedCommit>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream, output_s9_block_state,
              output_s9_density_tags, previous_s9_density_tags);
        }
      };
      if (s9_defer_state_commit_enabled()) {
        if (s9_lazy_retained_commit_enabled())
          launch_s9(std::true_type{}, std::true_type{});
        else
          launch_s9(std::true_type{}, std::false_type{});
      } else {
        launch_s9(std::false_type{}, std::false_type{});
      }
      return;
    }
    if (s83_row_slab_pack) {
      TORCH_CHECK(
          !s8_segment_pack && !s8_row_slab_pack && !s81_k64_flags,
          "S8.3 M32 row-slab output is mutually exclusive with S8/S8.1");
      if (dual_accumulator && initialize_state) {
        launch_w4a2_stbif_s83_rowslab_pack_geometry<1, true, 2>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s83_row_headers,
            output_s83_row_k_indices, output_s83_row_masks, M, N, K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
      } else if (
          dual_accumulator && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_s83_rowslab_pack_geometry<2, true, 2>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s83_row_headers,
            output_s83_row_k_indices, output_s83_row_masks, M, N, K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
      } else if (dual_accumulator) {
        launch_w4a2_stbif_s83_rowslab_pack_geometry<0, true, 2>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s83_row_headers,
            output_s83_row_k_indices, output_s83_row_masks, M, N, K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
      } else if (s6_specialized && initialize_state) {
        launch_w4a2_stbif_s83_rowslab_pack_geometry<1, false, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s83_row_headers,
            output_s83_row_k_indices, output_s83_row_masks, M, N, K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
      } else if (
          s6_specialized && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_s83_rowslab_pack_geometry<2, false, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s83_row_headers,
            output_s83_row_k_indices, output_s83_row_masks, M, N, K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
      } else {
        launch_w4a2_stbif_s83_rowslab_pack_geometry<0, false, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s83_row_headers,
            output_s83_row_k_indices, output_s83_row_masks, M, N, K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
      }
      return;
    }
    if (s8_row_slab_pack) {
      if (dual_accumulator && initialize_state) {
        launch_w4a2_stbif_rowslab_pack_geometry<1, true, 2>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s8_row_headers,
            output_s8_row_entries, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream);
      } else if (
          dual_accumulator && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_rowslab_pack_geometry<2, true, 2>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s8_row_headers,
            output_s8_row_entries, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream);
      } else if (dual_accumulator) {
        launch_w4a2_stbif_rowslab_pack_geometry<0, true, 2>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s8_row_headers,
            output_s8_row_entries, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream);
      } else if (s6_specialized && initialize_state) {
        launch_w4a2_stbif_rowslab_pack_geometry<1, false, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s8_row_headers,
            output_s8_row_entries, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream);
      } else if (
          s6_specialized && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_rowslab_pack_geometry<2, false, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s8_row_headers,
            output_s8_row_entries, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream);
      } else {
        launch_w4a2_stbif_rowslab_pack_geometry<0, false, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, output_s8_row_headers,
            output_s8_row_entries, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream);
      }
      return;
    }
    if (s81_k64_flags) {
      if (dual_accumulator && initialize_state) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 1, true, 2, false, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr,
            output_s81_k64_flags, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream, nullptr, nullptr, nullptr,
            output_s81_int4_fragments);
      } else if (
          dual_accumulator && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 2, true, 2, false, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr,
            output_s81_k64_flags, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream, nullptr, nullptr, nullptr,
            output_s81_int4_fragments);
      } else if (dual_accumulator) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 0, true, 2, false, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr,
            output_s81_k64_flags, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream, nullptr, nullptr, nullptr,
            output_s81_int4_fragments);
      } else if (s6_specialized && initialize_state) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 1, false, 0, false, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr,
            output_s81_k64_flags, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream, nullptr, nullptr, nullptr,
            output_s81_int4_fragments);
      } else if (
          s6_specialized && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 2, false, 0, false, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr,
            output_s81_k64_flags, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream, nullptr, nullptr, nullptr,
            output_s81_int4_fragments);
      } else {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 0, false, 0, false, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr,
            output_s81_k64_flags, M, N, K, KW, activation_scale, threshold,
            has_bias, initialize_state, stream, nullptr, nullptr, nullptr,
            output_s81_int4_fragments);
      }
      return;
    }
    if (s8_segment_pack) {
      if (dual_accumulator && initialize_state) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 1, true, 2, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative,
            output_s8_segment_counts, output_s8_segment_entries, nullptr,
            M, N, K,
            KW, activation_scale, threshold, has_bias, initialize_state,
            stream);
      } else if (
          dual_accumulator && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 2, true, 2, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative,
            output_s8_segment_counts, output_s8_segment_entries, nullptr,
            M, N, K,
            KW, activation_scale, threshold, has_bias, initialize_state,
            stream);
      } else if (dual_accumulator) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 0, true, 2, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative,
            output_s8_segment_counts, output_s8_segment_entries, nullptr,
            M, N, K,
            KW, activation_scale, threshold, has_bias, initialize_state,
            stream);
      } else if (s6_specialized && initialize_state) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 1, false, 0, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative,
            output_s8_segment_counts, output_s8_segment_entries, nullptr,
            M, N, K,
            KW, activation_scale, threshold, has_bias, initialize_state,
            stream);
      } else if (
          s6_specialized && s6_fc1_steady_prefetch_enabled()) {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 2, false, 0, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative,
            output_s8_segment_counts, output_s8_segment_entries, nullptr,
            M, N, K,
            KW, activation_scale, threshold, has_bias, initialize_state,
            stream);
      } else {
        launch_w4a2_stbif_pack_geometry<
            32, true, true, 0, false, 0, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative,
            output_s8_segment_counts, output_s8_segment_entries, nullptr,
            M, N, K,
            KW, activation_scale, threshold, has_bias, initialize_state,
            stream);
      }
      return;
    }
    if (dual_accumulator && s7_4_transpose_alias_enabled()) {
      const bool reuse_a = initialize_state
          ? s7_5_a_reuse_enabled("BGEMM_S7_5_FC1_A_REUSE")
          : s7_5_a_reuse_enabled("BGEMM_S7_5_FC1_STEADY_A_REUSE");
      const auto launch_s75 = [&](auto packed_stbif, auto tail_zero,
                                  auto k256_pipeline, auto rows,
                                  auto columns, auto fixed_npad,
                                  auto s106_flags, auto s106_prefetch) {
        constexpr bool kPackedSTBIF = decltype(packed_stbif)::value;
        constexpr bool kTailZero = decltype(tail_zero)::value;
        constexpr bool kK256Pipeline = decltype(k256_pipeline)::value;
        constexpr int kRows = decltype(rows)::value;
        constexpr int kColumns = decltype(columns)::value;
        constexpr int kFixedNpad = decltype(fixed_npad)::value;
        constexpr int kS106Flags = decltype(s106_flags)::value;
        constexpr int kSteadyS106Flags =
            kS106Flags & ~kS12Fc1T1PositiveOnly;
        constexpr int kS106Prefetch = decltype(s106_prefetch)::value;
        if (initialize_state && reuse_a) {
          launch_w4a2_stbif_pack_geometry<
              kRows, true, true, 1, true, 2, false, false, false, kColumns, false,
              false, false, true, true, kPackedSTBIF, kTailZero,
              kK256Pipeline, kFixedNpad, kS106Flags, kS106Prefetch>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream);
        } else if (initialize_state) {
          launch_w4a2_stbif_pack_geometry<
              kRows, true, true, 1, true, 2, false, false, false, kColumns, false,
              false, false, true, false, kPackedSTBIF, kTailZero,
              kK256Pipeline, kFixedNpad, kS106Flags, kS106Prefetch>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream);
        } else if (s6_fc1_steady_prefetch_enabled()) {
          launch_w4a2_stbif_pack_geometry<
              kRows, true, true, 2, true, 2, false, false, false, kColumns, false,
              false, false, true, false, kPackedSTBIF, kTailZero,
              kK256Pipeline, kFixedNpad, kSteadyS106Flags, kS106Prefetch>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream);
        } else if (reuse_a) {
          launch_w4a2_stbif_pack_geometry<
              kRows, true, true, 0, true, 2, false, false, false, kColumns, false,
              false, false, true, true, kPackedSTBIF, kTailZero,
              kK256Pipeline, kFixedNpad, kSteadyS106Flags, kS106Prefetch>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream);
        } else {
          launch_w4a2_stbif_pack_geometry<
              kRows, true, true, 0, true, 2, false, false, false, kColumns, false,
              false, false, true, false, kPackedSTBIF, kTailZero,
              kK256Pipeline, kFixedNpad, kSteadyS106Flags, kS106Prefetch>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, output_positive, output_negative, nullptr, nullptr,
              nullptr, M, N, K, KW, activation_scale, threshold, has_bias,
              initialize_state, stream);
        }
      };
      const bool tail_zero = s10_1_fc1_tail_zero_enabled();
      const bool k256_pipeline = s10_1_fc1_k256_pipeline_enabled();
      const auto launch_selected = [&](auto rows, auto columns,
                                       auto fixed_npad) {
        constexpr bool kS107Geometry =
            decltype(rows)::value == 32 && decltype(columns)::value == 64;
        int all_flags = s10_6_fc1_flags();
        if constexpr (!kS107Geometry)
          all_flags &= ~(512 | 1024 | 2048 | kS111CandidateFlags);
        if (N != 3072 || K != 768)
          all_flags &= ~(512 | 1024 | 2048 | kS111CandidateFlags);
        // Register ownership removes the steady-state shared transpose and
        // hides state IO behind the tail.  The init-only kernel has no state
        // read to amortize its shuffle cost, so retain the mature init cubin.
        const int flags = initialize_state
            ? ((all_flags & 2048) != 0
                   ? (all_flags & (32 | 512 | 1024 | 2048 |
                                   kS111Fc1InitVectorStore |
                                   kS111Address32 |
                                   kS12Fc1T1PositiveOnly))
                   : (all_flags & (32 | kS111Fc1InitVectorStore |
                                   kS111Address32 |
                                   kS12Fc1T1PositiveOnly)))
            : (all_flags & ~(32 | 2048 | kS111Fc1InitVectorStore |
                             kS12Fc1T1PositiveOnly));
        const int prefetch = s10_6_fc1_prefetch_mode();
        if (flags != 0 || prefetch != 0) {
          if (initialize_state) {
            if constexpr (kS107Geometry) {
              if (flags == kS12Fc1T1PositiveOnly ||
                  flags == (kS111Fc1InitVectorStore |
                            kS12Fc1T1PositiveOnly) ||
                  flags == (kS111Address32 | kS12Fc1T1PositiveOnly) ||
                  flags == (kS111Fc1InitVectorStore | kS111Address32 |
                            kS12Fc1T1PositiveOnly)) {
                if (flags == kS12Fc1T1PositiveOnly)
                  return launch_s75(
                      std::false_type{}, std::false_type{}, std::false_type{},
                      rows, columns, fixed_npad,
                      std::integral_constant<int,
                                             kS12Fc1T1PositiveOnly>{},
                      std::integral_constant<int, 0>{});
                if (flags == (kS111Fc1InitVectorStore |
                              kS12Fc1T1PositiveOnly))
                  return launch_s75(
                      std::false_type{}, std::false_type{}, std::false_type{},
                      rows, columns, fixed_npad,
                      std::integral_constant<
                          int, kS111Fc1InitVectorStore |
                                   kS12Fc1T1PositiveOnly>{},
                      std::integral_constant<int, 0>{});
                if (flags == (kS111Address32 | kS12Fc1T1PositiveOnly))
                  return launch_s75(
                      std::false_type{}, std::false_type{}, std::false_type{},
                      rows, columns, fixed_npad,
                      std::integral_constant<int,
                          kS111Address32 | kS12Fc1T1PositiveOnly>{},
                      std::integral_constant<int, 0>{});
                return launch_s75(
                    std::false_type{}, std::false_type{}, std::false_type{},
                    rows, columns, fixed_npad,
                    std::integral_constant<
                        int, kS111Fc1InitVectorStore | kS111Address32 |
                                 kS12Fc1T1PositiveOnly>{},
                    std::integral_constant<int, 0>{});
              }
              if (flags == 512) {
                return launch_s75(std::false_type{}, std::false_type{},
                                  std::false_type{}, rows, columns, fixed_npad,
                                  std::integral_constant<int, 512>{},
                                  std::integral_constant<int, 0>{});
              }
              if (flags == 544) {
                return launch_s75(std::false_type{}, std::false_type{},
                                  std::false_type{}, rows, columns, fixed_npad,
                                  std::integral_constant<int, 544>{},
                                  std::integral_constant<int, 0>{});
              }
              if (flags == 3584) {
                return launch_s75(std::false_type{}, std::false_type{},
                                  std::false_type{}, rows, columns, fixed_npad,
                                  std::integral_constant<int, 3584>{},
                                  std::integral_constant<int, 0>{});
              }
              if (flags == kS111Fc1InitVectorStore ||
                  flags == kS111Address32 ||
                  flags == (kS111Fc1InitVectorStore | kS111Address32)) {
                if (flags == kS111Fc1InitVectorStore)
                  return launch_s75(
                      std::false_type{}, std::false_type{}, std::false_type{},
                      rows, columns, fixed_npad,
                      std::integral_constant<int,
                                             kS111Fc1InitVectorStore>{},
                      std::integral_constant<int, 0>{});
                if (flags == kS111Address32)
                  return launch_s75(
                      std::false_type{}, std::false_type{}, std::false_type{},
                      rows, columns, fixed_npad,
                      std::integral_constant<int, kS111Address32>{},
                      std::integral_constant<int, 0>{});
                return launch_s75(
                    std::false_type{}, std::false_type{}, std::false_type{},
                    rows, columns, fixed_npad,
                    std::integral_constant<
                        int, kS111Fc1InitVectorStore | kS111Address32>{},
                    std::integral_constant<int, 0>{});
              }
            }
            if (flags == 32) {
              return launch_s75(std::false_type{}, std::false_type{},
                                std::false_type{}, rows, columns, fixed_npad,
                                std::integral_constant<int, 32>{},
                                std::integral_constant<int, 0>{});
            }
            TORCH_CHECK((flags & kS12Fc1T1PositiveOnly) == 0,
                        "unsupported combined S12 FC1 init flags");
            return launch_s75(std::false_type{}, std::false_type{},
                              std::false_type{}, rows, columns, fixed_npad,
                              std::integral_constant<int, 0>{},
                              std::integral_constant<int, 0>{});
          }
          TORCH_CHECK(!initialize_state && decltype(rows)::value == 32 &&
                          decltype(columns)::value == 64 &&
                          s6_fc1_steady_prefetch_enabled(),
                      "S10.6 FC1 candidates require steady M32N64 prefetch");
          if constexpr (kS107Geometry) {
            if (flags == 516 && prefetch == 1) {
              return launch_s75(std::false_type{}, std::false_type{},
                                std::false_type{}, rows, columns, fixed_npad,
                                std::integral_constant<int, 516>{},
                                std::integral_constant<int, 1>{});
            }
            if (flags == 512 && prefetch == 1) {
              return launch_s75(std::false_type{}, std::false_type{},
                                std::false_type{}, rows, columns, fixed_npad,
                                std::integral_constant<int, 512>{},
                                  std::integral_constant<int, 1>{});
            }
            if (flags == 1540 && prefetch == 1) {
              return launch_s75(std::false_type{}, std::false_type{},
                                std::false_type{}, rows, columns, fixed_npad,
                                std::integral_constant<int, 1540>{},
                                std::integral_constant<int, 1>{});
            }
            if (prefetch == 1 &&
                (flags == (1540 | kS111Fc1LateVoltage) ||
                 flags == (1540 | kS111Address32) ||
                 flags == (1540 | kS111Fc1LateVoltage | kS111Address32))) {
              if (flags == (1540 | kS111Fc1LateVoltage))
                return launch_s75(
                    std::false_type{}, std::false_type{}, std::false_type{},
                    rows, columns, fixed_npad,
                    std::integral_constant<int,
                        1540 | kS111Fc1LateVoltage>{},
                    std::integral_constant<int, 1>{});
              if (flags == (1540 | kS111Address32))
                return launch_s75(
                    std::false_type{}, std::false_type{}, std::false_type{},
                    rows, columns, fixed_npad,
                    std::integral_constant<int, 1540 | kS111Address32>{},
                    std::integral_constant<int, 1>{});
              return launch_s75(
                  std::false_type{}, std::false_type{}, std::false_type{},
                  rows, columns, fixed_npad,
                  std::integral_constant<
                      int, 1540 | kS111Fc1LateVoltage | kS111Address32>{},
                  std::integral_constant<int, 1>{});
            }
          }
          if (flags == 4 && prefetch == 0) {
            return launch_s75(std::false_type{}, std::false_type{},
                              std::false_type{}, rows, columns, fixed_npad,
                              std::integral_constant<int, 4>{},
                              std::integral_constant<int, 0>{});
          }
          if (flags == 8 && prefetch == 0) {
            return launch_s75(std::false_type{}, std::false_type{},
                              std::false_type{}, rows, columns, fixed_npad,
                              std::integral_constant<int, 8>{},
                              std::integral_constant<int, 0>{});
          }
          if (flags == 0 && prefetch == 1) {
            return launch_s75(std::false_type{}, std::false_type{},
                              std::false_type{}, rows, columns, fixed_npad,
                              std::integral_constant<int, 0>{},
                              std::integral_constant<int, 1>{});
          }
          if (flags == 0 && prefetch == 2) {
            return launch_s75(std::false_type{}, std::false_type{},
                              std::false_type{}, rows, columns, fixed_npad,
                              std::integral_constant<int, 0>{},
                              std::integral_constant<int, 2>{});
          }
          if (flags == 4 && prefetch == 1) {
            return launch_s75(std::false_type{}, std::false_type{},
                              std::false_type{}, rows, columns, fixed_npad,
                              std::integral_constant<int, 4>{},
                              std::integral_constant<int, 1>{});
          }
          TORCH_CHECK(false, "unsupported combined S10.6 FC1 experiment");
        }
        if (s10_fc1_vec4_enabled() && tail_zero) {
          launch_s75(std::true_type{}, std::true_type{}, std::false_type{},
                     rows, columns, fixed_npad,
                     std::integral_constant<int, 0>{},
                     std::integral_constant<int, 0>{});
        } else if (s10_fc1_vec4_enabled()) {
          launch_s75(std::true_type{}, std::false_type{}, std::false_type{},
                     rows, columns, fixed_npad,
                     std::integral_constant<int, 0>{},
                     std::integral_constant<int, 0>{});
        } else if (tail_zero && k256_pipeline) {
          launch_s75(std::false_type{}, std::true_type{}, std::true_type{},
                     rows, columns, fixed_npad,
                     std::integral_constant<int, 0>{},
                     std::integral_constant<int, 0>{});
        } else if (k256_pipeline) {
          launch_s75(std::false_type{}, std::false_type{}, std::true_type{},
                     rows, columns, fixed_npad,
                     std::integral_constant<int, 0>{},
                     std::integral_constant<int, 0>{});
        } else if (tail_zero) {
          launch_s75(std::false_type{}, std::true_type{}, std::false_type{},
                     rows, columns, fixed_npad,
                     std::integral_constant<int, 0>{},
                     std::integral_constant<int, 0>{});
        } else {
          launch_s75(std::false_type{}, std::false_type{}, std::false_type{},
                     rows, columns, fixed_npad,
                     std::integral_constant<int, 0>{},
                     std::integral_constant<int, 0>{});
        }
      };
      if (s10_1_fc1_m64n32_enabled()) {
        launch_selected(std::integral_constant<int, 64>{},
                        std::integral_constant<int, 32>{},
                        std::integral_constant<int, 0>{});
      } else if (s10_1_index_component_enabled("BGEMM_S10_1_FC1_INDEX") &&
                 M == 197 &&
                 N == 3072 && K == 768) {
        launch_selected(std::integral_constant<int, 32>{},
                        std::integral_constant<int, 64>{},
                        std::integral_constant<int, 3072>{});
      } else {
        launch_selected(std::integral_constant<int, 32>{},
                        std::integral_constant<int, 64>{},
                        std::integral_constant<int, 0>{});
      }
    } else if (dual_accumulator && initialize_state) {
      launch_w4a2_stbif_pack_geometry<32, true, true, 1, true, 2>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    } else if (dual_accumulator && s6_fc1_steady_prefetch_enabled()) {
      launch_w4a2_stbif_pack_geometry<32, true, true, 2, true, 2>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    } else if (dual_accumulator) {
      launch_w4a2_stbif_pack_geometry<32, true, true, 0, true, 2>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    } else if (s6_specialized && initialize_state) {
        launch_w4a2_stbif_pack_geometry<32, true, true, 1>(
            p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
            tracer, output_positive, output_negative, nullptr, nullptr, nullptr, M, N,
            K, KW,
            activation_scale, threshold, has_bias, initialize_state, stream);
    } else if (s6_specialized &&
               s6_fc1_steady_prefetch_enabled()) {
      launch_w4a2_stbif_pack_geometry<32, true, true, 2>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    } else {
      launch_w4a2_stbif_pack_geometry<32, true, true>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    }
    return;
  }
  if (w4_fc1_fuse_m_tile() == 32) {
    if (tracer_is_int8) {
      launch_w4a2_stbif_pack_geometry<32, true>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    } else {
      launch_w4a2_stbif_pack_geometry<32, false>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
          activation_scale,
          threshold, has_bias, initialize_state, stream);
    }
    return;
  }
  if (tracer_is_int8) {
    launch_w4a2_stbif_pack_geometry<64, true>(
        p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
        output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
        activation_scale,
        threshold, has_bias, initialize_state, stream);
  } else {
    launch_w4a2_stbif_pack_geometry<64, false>(
        p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
        output_positive, output_negative, nullptr, nullptr, nullptr, M, N, K, KW,
        activation_scale,
        threshold, has_bias, initialize_state, stream);
  }
}

template <int CTA_ROWS, bool FP16_S75 = false, int QKV_S10_STATE_MODE = 0,
          int S101_FIXED_NPAD = 0, int S106_FLAGS = 0>
void launch_w4a2_qkv_stbif_geometry(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, void* voltage, int8_t* tracer, int8_t* codes,
    int8_t* cumulative, uint8_t* cumulative_qk_s4,
    uint8_t* cumulative_v_s4_t, int M, int N, int K, int KW, int heads,
    int padded_tokens, float activation_scale, float q_threshold,
    float k_threshold, float v_threshold, int q_max, int k_max, int v_max,
    int q_min, int k_min, int v_min, float q_initial, float k_initial,
    float v_initial, bool has_bias, bool initialize_state, bool emit_aux,
    cudaStream_t stream) {
  using G = Wna2FusedGeometry<CTA_ROWS>;
  constexpr int kLegacySharedBytes =
      (2 * G::A_WORDS + kW4Planes * FRAG_B_BLOCK) * sizeof(uint32_t) +
      CTA_ROWS * G::BN * sizeof(float);
  constexpr int kS75StageBytes =
      2 * (G::A_WORDS + kW4Planes * (G::W_WORDS / 2)) *
      sizeof(uint32_t);
  constexpr int kS75TransposeBytes =
      CTA_ROWS * (G::BN + 8) * sizeof(__half);
  constexpr int kS75SharedBytes =
      kS75StageBytes > kS75TransposeBytes ? kS75StageBytes
                                         : kS75TransposeBytes;
  constexpr int kSharedBytes = FP16_S75 ? kS75SharedBytes
                                        : kLegacySharedBytes;
  static_assert(QKV_S10_STATE_MODE == 0 || FP16_S75,
                "S10 QKV state specialization requires the FP16 S7.5 path");
  static bool attribute_set = false;
  if (!attribute_set) {
    if constexpr (FP16_S75) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          wna2_fused_linear_kernel<
              kW4Planes, kSparsityDense, CTA_ROWS, false, true, false, false,
              true, true, 0, true, 2, true, false, false, false, false, 0,
              false, 64, true, false, false, false, false, true, false,
              false, true, false, QKV_S10_STATE_MODE, false, 0, false,
              S101_FIXED_NPAD, false, S106_FLAGS>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    } else {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          wna2_fused_linear_kernel<kW4Planes, kSparsityDense, CTA_ROWS,
                                   false, true>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    }
    attribute_set = true;
  }
  const int launch_rows = FP16_S75 ? ((M + CTA_ROWS - 1) / CTA_ROWS)
                                   : ((M + BM - 1) / BM * BM / CTA_ROWS);
  dim3 grid;
  if constexpr (QKV_S10_STATE_MODE != 0) {
    TORCH_CHECK(N / G::BN == 3 * heads,
                "S10 QKV 3D grid requires N/64 == 3*heads");
    grid = dim3(heads, launch_rows, 3);
  } else {
    grid = dim3(N / G::BN, launch_rows);
  }
  __half q_inverse_threshold = __float2half_rn(0.0f);
  __half k_inverse_threshold = __float2half_rn(0.0f);
  __half v_inverse_threshold = __float2half_rn(0.0f);
  if constexpr (QKV_S10_STATE_MODE != 0) {
    // Match the legacy device expression exactly: float32 reciprocal first,
    // followed by one round-to-nearest FP16 conversion during graph capture.
    q_inverse_threshold = __float2half_rn(1.0f / q_threshold);
    k_inverse_threshold = __float2half_rn(1.0f / k_threshold);
    v_inverse_threshold = __float2half_rn(1.0f / v_threshold);
  }
  const QKVSTBIFParams params{
      voltage,          tracer,       codes,       cumulative,
      cumulative_qk_s4, cumulative_v_s4_t,
      heads,            M,            padded_tokens,
      q_threshold,      k_threshold,  v_threshold,
      q_inverse_threshold, k_inverse_threshold, v_inverse_threshold,
      q_max,            k_max,        v_max,
      q_min,            k_min,        v_min,
      q_initial,        k_initial,    v_initial,
      initialize_state,
      emit_aux,
  };
  if constexpr (FP16_S75) {
    wna2_fused_linear_kernel<
        kW4Planes, kSparsityDense, CTA_ROWS, false, true, false, false, true,
        true, 0, true, 2, true, false, false, false, false, 0, false, 64,
        true, false, false, false, false, true, false, false, true, false,
        QKV_S10_STATE_MODE, false, 0, false, S101_FIXED_NPAD, false,
        S106_FLAGS>
        <<<grid, N_THREADS, kSharedBytes, stream>>>(
            p_frag, n_frag, packed_weight, weight_scale, bias, nullptr, M, N,
            N, K, KW, activation_scale, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, has_bias, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 1.0f, false, params, nullptr,
            nullptr, nullptr);
  } else {
    wna2_fused_linear_kernel<kW4Planes, kSparsityDense, CTA_ROWS, false, true>
        <<<grid, N_THREADS, kSharedBytes, stream>>>(
            p_frag, n_frag, packed_weight, weight_scale, bias, nullptr, M, N,
            N, K, KW, activation_scale, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, has_bias, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 1.0f, false, params, nullptr,
            nullptr, nullptr);
  }
}

void launch_w4a2_qkv_stbif(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, void* voltage, int8_t* tracer, int8_t* codes,
    int8_t* cumulative, uint8_t* cumulative_qk_s4,
    uint8_t* cumulative_v_s4_t, int M, int N, int K, int KW, int heads,
    int padded_tokens, float activation_scale, float q_threshold,
    float k_threshold, float v_threshold, int q_max, int k_max, int v_max,
    int q_min, int k_min, int v_min, float q_initial, float k_initial,
    float v_initial, bool has_bias, bool initialize_state, bool emit_aux,
    bool fp16_s75, bool s10_qkv_tail,
    cudaStream_t stream) {
  if (fp16_s75) {
    if (s10_qkv_tail && !emit_aux) {
      const bool produce_s4 =
          cumulative_qk_s4 != nullptr && cumulative_v_s4_t != nullptr;
      const bool s101_index =
          s10_1_index_component_enabled("BGEMM_S10_1_QKV_INDEX") &&
          M == 197 && N == 2304 && K == 768;
      const int s106_flags = s10_6_qkv_flags();
      if (initialize_state) {
        if (produce_s4) {
          const int s111_flags =
              s106_flags & (kS111QKVWordScratch | kS111Address32);
          if (s111_flags ==
              (kS111QKVWordScratch | kS111Address32)) {
            launch_w4a2_qkv_stbif_geometry<
                32, true, 3, 2304,
                kS111QKVWordScratch | kS111Address32>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if (s111_flags == kS111QKVWordScratch) {
            launch_w4a2_qkv_stbif_geometry<32, true, 3, 2304,
                                             kS111QKVWordScratch>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if (s111_flags == kS111Address32) {
            launch_w4a2_qkv_stbif_geometry<32, true, 3, 2304,
                                             kS111Address32>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if ((s106_flags & 4096) != 0) {
            launch_w4a2_qkv_stbif_geometry<32, true, 3, 2304, 5636>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else {
            // The local V barrier does not shorten the T1 path because trace
            // initialization still touches every element; preserve its proven
            // cubin and apply S10.6-F only to steady timesteps.
            launch_w4a2_qkv_stbif_geometry<32, true, 3, 2304>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          }
        } else if (s101_index) {
          launch_w4a2_qkv_stbif_geometry<32, true, 1, 2304>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens,
              activation_scale, q_threshold, k_threshold, v_threshold, q_max,
              k_max, v_max, q_min, k_min, v_min, q_initial, k_initial,
              v_initial, has_bias, initialize_state, emit_aux, stream);
        } else {
          launch_w4a2_qkv_stbif_geometry<32, true, 1>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens,
              activation_scale, q_threshold, k_threshold, v_threshold, q_max,
              k_max, v_max, q_min, k_min, v_min, q_initial, k_initial,
              v_initial, has_bias, initialize_state, emit_aux, stream);
        }
      } else {
        if (produce_s4) {
          const int s111_flags =
              s106_flags & (kS111QKVWordScratch | kS111Address32);
          if (s111_flags ==
              (kS111QKVWordScratch | kS111Address32)) {
            launch_w4a2_qkv_stbif_geometry<
                32, true, 4, 2304,
                4 | kS111QKVWordScratch | kS111Address32>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if (s111_flags == kS111QKVWordScratch) {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304,
                                             4 | kS111QKVWordScratch>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if (s111_flags == kS111Address32) {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304,
                                             4 | kS111Address32>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if ((s106_flags & 4096) != 0) {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304, 5636>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if ((s106_flags & 20) == 20) {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304, 20>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if ((s106_flags & 16) != 0) {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304, 16>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else if ((s106_flags & 4) != 0) {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304, 4>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          } else {
            launch_w4a2_qkv_stbif_geometry<32, true, 4, 2304>(
                p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
                tracer, codes, cumulative, cumulative_qk_s4,
                cumulative_v_s4_t, M, N, K, KW, heads, padded_tokens,
                activation_scale, q_threshold, k_threshold, v_threshold,
                q_max, k_max, v_max, q_min, k_min, v_min, q_initial,
                k_initial, v_initial, has_bias, initialize_state, emit_aux,
                stream);
          }
        } else if (s101_index) {
          launch_w4a2_qkv_stbif_geometry<32, true, 2, 2304>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens,
              activation_scale, q_threshold, k_threshold, v_threshold, q_max,
              k_max, v_max, q_min, k_min, v_min, q_initial, k_initial,
              v_initial, has_bias, initialize_state, emit_aux, stream);
        } else {
          launch_w4a2_qkv_stbif_geometry<32, true, 2>(
              p_frag, n_frag, packed_weight, weight_scale, bias, voltage,
              tracer, codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens,
              activation_scale, q_threshold, k_threshold, v_threshold, q_max,
              k_max, v_max, q_min, k_min, v_min, q_initial, k_initial,
              v_initial, has_bias, initialize_state, emit_aux, stream);
        }
      }
    } else {
      launch_w4a2_qkv_stbif_geometry<32, true>(
          p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
          codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens,
          activation_scale, q_threshold, k_threshold, v_threshold, q_max,
          k_max, v_max, q_min, k_min, v_min, q_initial, k_initial, v_initial,
          has_bias, initialize_state, emit_aux, stream);
    }
    return;
  }
  const char* value = std::getenv("BGEMM_W4A2_QKV_FUSE_M_TILE");
  if (value != nullptr && std::strcmp(value, "64") == 0) {
    launch_w4a2_qkv_stbif_geometry<64>(
        p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
        codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens,
        activation_scale, q_threshold, k_threshold, v_threshold, q_max, k_max,
        v_max, q_min, k_min, v_min, q_initial, k_initial, v_initial, has_bias,
        initialize_state, emit_aux, stream);
    return;
  }
  launch_w4a2_qkv_stbif_geometry<32>(
      p_frag, n_frag, packed_weight, weight_scale, bias, voltage, tracer,
      codes, cumulative, nullptr, nullptr, M, N, K, KW, heads, padded_tokens, activation_scale,
      q_threshold, k_threshold, v_threshold, q_max, k_max, v_max, q_min,
      k_min, v_min, q_initial, k_initial, v_initial, has_bias,
      initialize_state, emit_aux, stream);
}

template <int CTA_ROWS, int CTA_COLS, int FIXED_K_TILES,
          bool S10_PACKED_STBIF = false,
          int ENDPOINT_S10_STATE_MODE = 0,
          bool S101_ENDPOINT_PADDING_FAST = false,
          int S106_FLAGS = 0>
void launch_w4a2_endpoint_stbif_geometry(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, int M, int N, int K, int KW,
    float activation_scale, const __half* residual,
    __half* residual_output, const __half* scale_over_threshold,
    const __half* endpoint_bias, __half* cumulative_input, int8_t* tracer,
    uint32_t* output_positive, uint32_t* output_negative, int qmin,
    int qmax, bool has_bias, bool initialize_state, cudaStream_t stream) {
  using G = Wna2FusedGeometry<CTA_ROWS, CTA_COLS>;
  constexpr bool kS12W4A1 = (S106_FLAGS & kS12Fc2T1W4A1) != 0;
  constexpr int kActivationMode = kS12W4A1 ? 1 : 0;
  constexpr int kStageBytes =
      2 * ((kS12W4A1 ? G::A_WORDS / 2 : G::A_WORDS) +
           kW4Planes * (G::W_WORDS / 2)) *
      sizeof(uint32_t);
  constexpr int kTransposeBytes =
      CTA_ROWS * (G::BN + 8) * sizeof(__half);
  constexpr int kSharedBytes =
      kStageBytes > kTransposeBytes ? kStageBytes : kTransposeBytes;
  static_assert(
      CTA_ROWS != 32 || CTA_COLS != 64 ||
          (kS12W4A1 ? kStageBytes == 18 * 1024
                     : kStageBytes == 20 * 1024),
      "S12 endpoint shared-memory stage contract changed unexpectedly");
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        wna2_fused_linear_kernel<
            kW4Planes, kSparsityDense, CTA_ROWS, false, false, false, false, true,
            true, 0, !kS12W4A1, FIXED_K_TILES, true, false, false, false,
            false, kActivationMode,
            false, CTA_COLS, true, false, false, false, false, true, false,
            false, true, true, 0, S10_PACKED_STBIF,
            ENDPOINT_S10_STATE_MODE, false, 0,
            S101_ENDPOINT_PADDING_FAST, S106_FLAGS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  const int coarse_k_tiles = (N + BK_BITS - 1) / BK_BITS;
  const DyHTEndpointSTBIFParams params{
      residual,
      residual_output,
      scale_over_threshold,
      endpoint_bias,
      cumulative_input,
      tracer,
      output_positive,
      output_negative,
      coarse_k_tiles,
      qmin,
      qmax,
      initialize_state,
  };
  dim3 grid((N + G::BN - 1) / G::BN,
            (M + CTA_ROWS - 1) / CTA_ROWS);
  wna2_fused_linear_kernel<
      kW4Planes, kSparsityDense, CTA_ROWS, false, false, false, false, true, true,
      0, !kS12W4A1, FIXED_K_TILES, true, false, false, false, false,
      kActivationMode, false, CTA_COLS,
      true, false, false, false, false, true, false, false, true, true, 0,
      S10_PACKED_STBIF, ENDPOINT_S10_STATE_MODE, false,
      0, S101_ENDPOINT_PADDING_FAST, S106_FLAGS>
      <<<grid, N_THREADS, kSharedBytes, stream>>>(
          p_frag, n_frag, packed_weight, weight_scale, bias, nullptr, M, N, N,
          K, KW, activation_scale, nullptr, nullptr, nullptr, nullptr, nullptr,
          0, has_bias, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, 1.0f, false, {}, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, params);
}

void launch_w4a2_endpoint_stbif(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, int M, int N, int K, int KW,
    float activation_scale, const __half* residual,
    __half* residual_output, const __half* scale_over_threshold,
    const __half* endpoint_bias, __half* cumulative_input, int8_t* tracer,
    uint32_t* output_positive, uint32_t* output_negative, int qmin,
    int qmax, bool has_bias, bool initialize_state, cudaStream_t stream) {
  const auto launch = [&](auto packed_stbif, auto endpoint_state_mode,
                          auto rows, auto columns, auto padding_fast,
                          auto s106_flags) {
    constexpr bool kPackedSTBIF = decltype(packed_stbif)::value;
    constexpr int kEndpointStateMode = decltype(endpoint_state_mode)::value;
    constexpr int kRows = decltype(rows)::value;
    constexpr int kColumns = decltype(columns)::value;
    constexpr bool kPaddingFast = decltype(padding_fast)::value;
    constexpr int kS106Flags = decltype(s106_flags)::value;
    if constexpr ((kS106Flags & kS12Fc2T1W4A1) == 0) {
      if (K == 768) {
        launch_w4a2_endpoint_stbif_geometry<kRows, kColumns, 2, kPackedSTBIF,
                                            kEndpointStateMode, kPaddingFast,
                                            kS106Flags>(
            p_frag, n_frag, packed_weight, weight_scale, bias, M, N, K, KW,
            activation_scale, residual, residual_output, scale_over_threshold,
            endpoint_bias, cumulative_input, tracer, output_positive,
            output_negative, qmin, qmax, has_bias, initialize_state, stream);
        return true;
      }
    }
    if (K == 3072) {
      launch_w4a2_endpoint_stbif_geometry<kRows, kColumns, 6, kPackedSTBIF,
                                          kEndpointStateMode, kPaddingFast,
                                          kS106Flags>(
          p_frag, n_frag, packed_weight, weight_scale, bias, M, N, K, KW,
          activation_scale, residual, residual_output, scale_over_threshold,
          endpoint_bias, cumulative_input, tracer, output_positive,
          output_negative, qmin, qmax, has_bias, initialize_state, stream);
      return true;
    }
    return false;
  };
  const auto launch_for_state = [&](auto packed_stbif, auto rows,
                                    auto columns, auto s106_flags) {
    constexpr bool kProductionGeometry =
        decltype(rows)::value == 32 && decltype(columns)::value == 64;
    constexpr bool kS107Candidate =
        (decltype(s106_flags)::value &
         (64 | 128 | 256 | 512 | 1024 | 2048 |
          kS111CandidateFlags)) != 0;
    if constexpr (kProductionGeometry && kS107Candidate) {
      TORCH_CHECK(M > 0 && N == 768,
                  "S10.7 endpoint specialization requires ViT-B N768");
      // S10.7 gives both sides of the state machine a compile-time mode.  The
      // steady template also enables optional state prefetch without reviving
      // the runtime initialize_state route.  Half4/state-prefetch are steady
      // optimizations: isolated A/B showed no init benefit, so T1 instantiates
      // only fixed-base addressing instead of carrying dead candidate bits.
      constexpr int kRawFlags = decltype(s106_flags)::value;
      constexpr bool kS12Init = (kRawFlags & kS12Fc2T1W4A1) != 0;
      // S12 consumes only the positive FC1 plane at T1.  The old S11.1
      // negative-plane seed is therefore dead in the init cubin.  Conversely,
      // the steady cubin must drop the S12 bit and retain the full S11.1 path.
      constexpr int kS107InitFlags =
          (kRawFlags & ~(128 | 256)) &
          (kS12Init ? ~kS111Fc2PlaneSeed : ~0);
      constexpr int kS107SteadyFlags = kRawFlags & ~kS12Fc2T1W4A1;
      return initialize_state
          ? launch(packed_stbif, std::integral_constant<int, 1>{}, rows,
                   columns, std::false_type{},
                   std::integral_constant<int, kS107InitFlags>{})
          : launch(packed_stbif, std::integral_constant<int, 2>{}, rows,
                   columns, std::false_type{},
                   std::integral_constant<int, kS107SteadyFlags>{});
    }
    if (!s10_fused_stbif_vec4_enabled()) {
      return launch(packed_stbif, std::integral_constant<int, 0>{}, rows,
                    columns, std::false_type{}, s106_flags);
    }
    if constexpr (kProductionGeometry) {
      if (s10_1_index_component_enabled(
              "BGEMM_S10_1_ENDPOINT_PADDING") &&
          M == 197 && N == 768) {
        // S10.1 keeps the proven steady cubin and specializes only T1 padding.
        // This removes runtime quotient/remainder without increasing the
        // long-lived mainloop pointer set.
        return initialize_state
            ? launch(packed_stbif, std::integral_constant<int, 1>{}, rows,
                     columns, std::true_type{}, s106_flags)
            : launch(packed_stbif, std::integral_constant<int, 0>{}, rows,
                     columns, std::false_type{}, s106_flags);
      }
    }
    // T1 is the only missing endpoint specialization. Keep the proven
    // steady-state cubin unchanged so this optimization cannot perturb T2+.
    return initialize_state
        ? launch(packed_stbif, std::integral_constant<int, 1>{}, rows,
                 columns, std::false_type{}, s106_flags)
        : launch(packed_stbif, std::integral_constant<int, 0>{}, rows,
                 columns, std::false_type{}, s106_flags);
  };

  // S12.1 changes FC2 only at T1/K3072.  Keep T2+ and K768 projection on the
  // accepted S11.1 cubins.  M32N64+reuse remains an explicit local ablation;
  // M32N32 drops the register-owner tail because its ownership map is N64-
  // specific, using the mature generic shared-transpose endpoint instead.
  if (initialize_state && K == 3072) {
    const int s121_columns = s12_1_fc2_tile_columns();
    if (s121_columns == 64) {
      constexpr int kFlags =
          1607 | kS12Fc2T1W4A1 | kS121Fc2PositiveAReuse;
      const bool launched = launch(
          std::false_type{}, std::integral_constant<int, 1>{},
          std::integral_constant<int, 32>{},
          std::integral_constant<int, 64>{}, std::false_type{},
          std::integral_constant<int, kFlags>{});
      TORCH_CHECK(launched, "S12.1 M32N64 endpoint launch failed");
      return;
    }
    if (s121_columns == 32) {
      constexpr int kFlags =
          7 | kS12Fc2T1W4A1 | kS121Fc2PositiveAReuse;
      const bool launched = launch(
          std::false_type{}, std::integral_constant<int, 1>{},
          std::integral_constant<int, 32>{},
          std::integral_constant<int, 32>{}, std::false_type{},
          std::integral_constant<int, kFlags>{});
      TORCH_CHECK(launched, "S12.1 M32N32 endpoint launch failed");
      return;
    }
  }
  const auto launch_geometry = [&](auto rows, auto columns) {
    const auto dispatch_flags = [&](auto packed_stbif) {
      constexpr bool kS106Geometry =
          decltype(rows)::value == 32 && decltype(columns)::value == 64;
      if constexpr (!kS106Geometry) {
        return launch_for_state(packed_stbif, rows, columns,
                                std::integral_constant<int, 0>{});
      } else {
        int flags = s10_6_endpoint_flags() | s10_7_endpoint_flags();
        // The register-owner epilogue pays a fixed warp-shuffle/half-word
        // packing cost.  K768 projection is too short to amortize it in both
        // capture orders, while K3072 FC2 is consistently faster.  Keep one
        // uniform shape-based specialization across every block/timestep.
        if (M <= 0 || N != 768 || (K != 768 && K != 3072))
          flags &= ~kS111CandidateFlags;
        if (K == 3072) {
          flags &= ~(2048 | kS111EndpointHalf2);
        } else {
          flags &= ~(kS111Fc2PlaneSeed | kS12Fc2T1W4A1);
        }
        if (K != 3072 && (flags & 2048) == 0)
          flags &= ~(512 | 1024);
        if (flags == 0)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 0>{});
        if (flags == 1)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 1>{});
        if (flags == 3)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 3>{});
        if (flags == 4)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 4>{});
        if (flags == 7)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 7>{});
        if (flags == 71)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 71>{});
        if (flags == 135)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 135>{});
        if (flags == 263)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 263>{});
        if (flags == 199)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 199>{});
        if (flags == 327)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 327>{});
        if (flags == 391)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 391>{});
        if (flags == 455)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 455>{});
        if (flags == 519)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 519>{});
        if (flags == 583)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 583>{});
        if (flags == 647)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 647>{});
        if (flags == 1607)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 1607>{});
        if (flags == 3655)
          return launch_for_state(packed_stbif, rows, columns,
                                  std::integral_constant<int, 3655>{});
        if (flags == (3655 | kS111DynamicMPadding))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int,
                                     3655 | kS111DynamicMPadding>{});
        if (flags == (1607 | kS111DynamicMPadding))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int,
                                     1607 | kS111DynamicMPadding>{});
        if (flags == (1607 | kS111Fc2PlaneSeed))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int,
                                     1607 | kS111Fc2PlaneSeed>{});
        if (flags == kS12Fc2T1W4A1)
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int, kS12Fc2T1W4A1>{});
        if (flags == (1607 | kS12Fc2T1W4A1))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int,
                                     1607 | kS12Fc2T1W4A1>{});
        if (flags == (1607 | kS111Fc2PlaneSeed | kS12Fc2T1W4A1))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<
                  int, 1607 | kS111Fc2PlaneSeed | kS12Fc2T1W4A1>{});
        if (flags == (1607 | kS111Fc2PlaneSeed |
                      kS111DynamicMPadding))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<
                  int, 1607 | kS111Fc2PlaneSeed |
                           kS111DynamicMPadding>{});
        if (flags == (1607 | kS111Address32))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int, 1607 | kS111Address32>{});
        if (flags ==
            (1607 | kS111Fc2PlaneSeed | kS111Address32))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<
                  int, 1607 | kS111Fc2PlaneSeed | kS111Address32>{});
        if (flags == (3655 | kS111EndpointHalf2))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int,
                                     3655 | kS111EndpointHalf2>{});
        if (flags == (3655 | kS111Fc2PlaneSeed))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int,
                                     3655 | kS111Fc2PlaneSeed>{});
        if (flags == (3655 | kS111Address32))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<int, 3655 | kS111Address32>{});
        if (flags ==
            (3655 | kS111EndpointHalf2 | kS111Address32))
          return launch_for_state(
              packed_stbif, rows, columns,
              std::integral_constant<
                  int, 3655 | kS111EndpointHalf2 | kS111Address32>{});
        TORCH_CHECK(false,
                    "unsupported combined S10.6/S10.7 endpoint flags");
        return false;
      }
    };
    return s10_endpoint_vec4_enabled() ? dispatch_flags(std::true_type{})
                                      : dispatch_flags(std::false_type{});
  };
  const bool launched = s10_1_endpoint_m64n32_enabled(K)
      ? launch_geometry(std::integral_constant<int, 64>{},
                        std::integral_constant<int, 32>{})
      : launch_geometry(std::integral_constant<int, 32>{},
                        std::integral_constant<int, 64>{});
  if (launched) return;
  TORCH_CHECK(false, "S7.5.3 endpoint fusion supports K=768 or K=3072");
}

int w4_dense_geometry_m_tile() {
  const char* value = std::getenv("BGEMM_W4A2_M_TILE");
  // M32 is the measured ViT-B default (env-flip A/B 2026-07-24: proj 48->84
  // and qkv 144->252 CTAs, -120 us per T4 request vs M64). M64 and M128 stay
  // as explicit runtime choices for shape-specific A/B.
  if (value != nullptr && std::strcmp(value, "128") == 0) return 128;
  if (value != nullptr && std::strcmp(value, "64") == 0) return 64;
  return 32;
}

#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
template <int SPLIT_K, int CTA_COLS>
__global__ void __launch_bounds__(256, 2) w4a2_fc2_splitk_partial_kernel(
    const uint32_t* __restrict__ p_frag,
    const uint32_t* __restrict__ n_frag,
    const uint32_t* __restrict__ packed_weight,
    int* __restrict__ partial_output, int M, int N, int Npad, int KW) {
  static_assert(SPLIT_K == 2 || SPLIT_K == 4,
                "experimental FC2 supports Split-K=2/4");
  static_assert(CTA_COLS == 32 || CTA_COLS == 64,
                "experimental FC2 supports N32/N64 CTAs");
  using G = Wna2FusedGeometry<32, CTA_COLS>;
  constexpr int kTotalK256 = 12;
  constexpr int kTilesPerSplit = kTotalK256 / SPLIT_K;
  constexpr int kActivationPlaneWords = G::A_WORDS / 2;
  constexpr int kWeightPlaneWords = G::W_WORDS / 2;
  constexpr int kActivationStageWords = 2 * kActivationPlaneWords;
  constexpr int kWeightStageWords = kW4Planes * kWeightPlaneWords;
  const int n_block = static_cast<int>(blockIdx.x);
  const int m_block = static_cast<int>(blockIdx.y);
  const int split_id = static_cast<int>(blockIdx.z);
  const int split_begin = split_id * kTilesPerSplit;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / G::WN;
  const int warp_n = warp % G::WN;
  const int storage_m_block = (m_block * 32) / BM;
  const int storage_m16_base = ((m_block * 32) % BM) / 16;
  constexpr int kTilesK512 = 6;
  const int64_t weight_plane_words =
      static_cast<int64_t>(Npad) * KW;

  extern __shared__ uint32_t shared[];
  uint32_t* shared_a = shared;
  uint32_t* shared_w = shared + 2 * kActivationStageWords;
  int total[G::MT][G::NT][4] = {};

  const auto issue_k256 = [&](int global_k256, int stage) {
    uint32_t* stage_a = shared_a + stage * kActivationStageWords;
    uint32_t* stage_w = shared_w + stage * kWeightStageWords;
    const int kt = global_k256 >> 1;
    const int ks = global_k256 & 1;

#pragma unroll
    for (int activation_plane = 0; activation_plane < 2;
         ++activation_plane) {
#pragma unroll
      for (int copy = 0;
           copy < (kActivationPlaneWords + 4 * G::THREADS - 1) /
                      (4 * G::THREADS);
           ++copy) {
        const int destination = (tid + copy * G::THREADS) * 4;
        if (destination < kActivationPlaneWords) {
          const int m16 = destination / 128;
          const int within_m16 = destination - m16 * 128;
          const int source_offset =
              (m16 * 2 + ks) * 128 + within_m16;
          const uint32_t* source =
              (activation_plane == 0 ? p_frag : n_frag) +
              (static_cast<int64_t>(storage_m_block) * kTilesK512 + kt) *
                  FRAG_A_BLOCK +
              storage_m16_base * (FRAG_A_BLOCK / 8) + source_offset;
          __pipeline_memcpy_async(
              stage_a + activation_plane * kActivationPlaneWords +
                  destination,
              source, 16);
        }
      }
    }

#pragma unroll
    for (int weight_plane = 0; weight_plane < kW4Planes; ++weight_plane) {
#pragma unroll
      for (int copy = 0;
           copy < (kWeightPlaneWords + 4 * G::THREADS - 1) /
                      (4 * G::THREADS);
           ++copy) {
        const int destination = (tid + copy * G::THREADS) * 4;
        if (destination < kWeightPlaneWords) {
          const int local_n8 = destination / 64;
          const int within_n8 = destination - local_n8 * 64;
          const int global_n8 = n_block * (G::BN / 8) + local_n8;
          const int global_n64 = global_n8 >> 3;
          const int n8_in_n64 = global_n8 & 7;
          const int source_offset =
              (n8_in_n64 * 2 + ks) * 64 + within_n8;
          const uint32_t* source =
              packed_weight +
              static_cast<int64_t>(weight_plane) * weight_plane_words +
              (static_cast<int64_t>(global_n64) * kTilesK512 + kt) *
                  FRAG_B_BLOCK +
              source_offset;
          __pipeline_memcpy_async(
              stage_w + weight_plane * kWeightPlaneWords + destination,
              source, 16);
        }
      }
    }
  };

  const auto consume_k256 = [&](int stage) {
    const uint32_t* stage_a =
        shared_a + stage * kActivationStageWords;
    const uint32_t* stage_w = shared_w + stage * kWeightStageWords;
    uint32_t a_positive[G::MT][4];
    uint32_t a_negative[G::MT][4];
#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
      const int m16 = warp_m * G::MT + i;
      const uint4 positive =
          *reinterpret_cast<const uint4*>(
              &stage_a[(m16 * 32 + lane) * 4]);
      const uint4 negative =
          *reinterpret_cast<const uint4*>(
              &stage_a[kActivationPlaneWords + (m16 * 32 + lane) * 4]);
      a_positive[i][0] = positive.x;
      a_positive[i][1] = positive.y;
      a_positive[i][2] = positive.z;
      a_positive[i][3] = positive.w;
      a_negative[i][0] = negative.x;
      a_negative[i][1] = negative.y;
      a_negative[i][2] = negative.z;
      a_negative[i][3] = negative.w;
    }

#pragma unroll
    for (int weight_plane = 0; weight_plane < kW4Planes; ++weight_plane) {
      int partial_positive[G::MT][G::NT][4] = {};
      int partial_negative[G::MT][G::NT][4] = {};
      uint32_t b[G::NT][2];
#pragma unroll
      for (int j = 0; j < G::NT; ++j) {
        const int n8 = warp_n * G::NT + j;
        const uint2 value = *reinterpret_cast<const uint2*>(
            &stage_w[weight_plane * kWeightPlaneWords +
                     (n8 * 32 + lane) * 2]);
        b[j][0] = value.x;
        b[j][1] = value.y;
      }
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
          bmma16x8x256(
              partial_positive[i][j], a_positive[i], b[j]);
          bmma16x8x256(
              partial_negative[i][j], a_negative[i], b[j]);
        }
      }
      const int coefficient =
          signed_plane_coefficient<kW4Planes>(weight_plane);
#pragma unroll
      for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int j = 0; j < G::NT; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            total[i][j][v] +=
                coefficient *
                (partial_positive[i][j][v] -
                 partial_negative[i][j][v]);
          }
    }
  };

  issue_k256(split_begin, 0);
  __pipeline_commit();
#pragma unroll
  for (int local_tile = 0; local_tile < kTilesPerSplit; ++local_tile) {
    if (local_tile + 1 < kTilesPerSplit) {
      issue_k256(split_begin + local_tile + 1, (local_tile + 1) & 1);
      __pipeline_commit();
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();
    consume_k256(local_tile & 1);
    __syncthreads();
  }

  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
#pragma unroll
  for (int i = 0; i < G::MT; ++i) {
#pragma unroll
    for (int j = 0; j < G::NT; ++j) {
      const int local_row0 =
          warp_m * (G::MT * 16) + i * 16 + group;
      const int local_col0 =
          warp_n * (G::NT * 8) + j * 8 + 2 * thread_in_group;
      const int row0 = m_block * 32 + local_row0;
      const int row1 = row0 + 8;
      const int col0 = n_block * G::BN + local_col0;
      const int64_t split_offset =
          static_cast<int64_t>(split_id) * M * Npad;
      if (row0 < M && col0 + 1 < N) {
        *reinterpret_cast<int2*>(
            partial_output + split_offset +
            static_cast<int64_t>(row0) * Npad + col0) =
            make_int2(total[i][j][0], total[i][j][1]);
      }
      if (row1 < M && col0 + 1 < N) {
        *reinterpret_cast<int2*>(
            partial_output + split_offset +
            static_cast<int64_t>(row1) * Npad + col0) =
            make_int2(total[i][j][2], total[i][j][3]);
      }
    }
  }
}

template <int SPLIT_K, bool FP16_OUTPUT>
__global__ void w4a2_splitk_scaled_epilogue_kernel(
    const int* __restrict__ partial,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias, float* __restrict__ output,
    int M, int N, int Npad, float activation_scale, bool has_bias) {
  if constexpr (FP16_OUTPUT) {
    const int64_t pair =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pairs_per_row = N / 2;
    if (pair >= static_cast<int64_t>(M) * pairs_per_row) return;
    const int row = static_cast<int>(pair / pairs_per_row);
    const int col = static_cast<int>((pair - row * pairs_per_row) * 2);
    int total0 = 0;
    int total1 = 0;
#pragma unroll
    for (int split = 0; split < SPLIT_K; ++split) {
      const int2 value = *reinterpret_cast<const int2*>(
          partial + (static_cast<int64_t>(split) * M + row) * Npad + col);
      total0 += value.x;
      total1 += value.y;
    }
    const __half* half_weight_scale =
        reinterpret_cast<const __half*>(weight_scale);
    const __half* half_bias = reinterpret_cast<const __half*>(bias);
    __half* half_output = reinterpret_cast<__half*>(output);
    const __half activation_half = __float2half(activation_scale);
    const __half2 activation2 =
        __halves2half2(activation_half, activation_half);
    const __half2 scale = __hmul2(
        activation2,
        *reinterpret_cast<const __half2*>(half_weight_scale + col));
    const __half2 integer_value = __halves2half2(
        __int2half_rn(total0), __int2half_rn(total1));
    const __half2 zero2 = __float2half2_rn(0.0f);
    const __half2 bias2 =
        has_bias ? *reinterpret_cast<const __half2*>(half_bias + col) : zero2;
    *reinterpret_cast<__half2*>(half_output + row * N + col) =
        __hadd2(__hmul2(integer_value, scale), bias2);
  } else {
    const int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<int64_t>(M) * N) return;
    const int row = static_cast<int>(index / N);
    const int col = static_cast<int>(index - static_cast<int64_t>(row) * N);
    int total = 0;
#pragma unroll
    for (int split = 0; split < SPLIT_K; ++split) {
      total += partial[(static_cast<int64_t>(split) * M + row) * Npad + col];
    }
    float value = static_cast<float>(total) * activation_scale *
                  weight_scale[col];
    if (has_bias) value += bias[col];
    output[index] = value;
  }
}

template <int SPLIT_K, int CTA_COLS, bool FP16_OUTPUT>
void launch_w4a2_fc2_splitk(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* output, int* workspace, int M, int N,
    int Npad, int KW, float activation_scale, bool has_bias,
    cudaStream_t stream) {
  using G = Wna2FusedGeometry<32, CTA_COLS>;
  constexpr int kActivationStageWords = G::A_WORDS;
  constexpr int kWeightStageWords = kW4Planes * (G::W_WORDS / 2);
  constexpr int kSharedBytes =
      2 * (kActivationStageWords + kWeightStageWords) * sizeof(uint32_t);
  dim3 grid(Npad / CTA_COLS, (M + 31) / 32, SPLIT_K);
  w4a2_fc2_splitk_partial_kernel<SPLIT_K, CTA_COLS>
      <<<grid, 256, kSharedBytes, stream>>>(
          p_frag, n_frag, packed_weight, workspace, M, N, Npad, KW);
  constexpr int kThreads = 256;
  const int64_t items =
      FP16_OUTPUT ? static_cast<int64_t>(M) * (N / 2)
                  : static_cast<int64_t>(M) * N;
  const int blocks = static_cast<int>((items + kThreads - 1) / kThreads);
  w4a2_splitk_scaled_epilogue_kernel<SPLIT_K, FP16_OUTPUT>
      <<<blocks, kThreads, 0, stream>>>(
          workspace, weight_scale, bias, output, M, N, Npad,
          activation_scale, has_bias);
}
#endif

bool s6_dual_a2_accumulator_enabled() {
  const char* variant = std::getenv("BGEMM_SNN_OPT_VARIANT");
  if (variant == nullptr ||
      (std::strcmp(variant, "S6") != 0 &&
       std::strcmp(variant, "S7") != 0 &&
       std::strcmp(variant, "S7.1") != 0 &&
       std::strcmp(variant, "S7.2") != 0 &&
       std::strcmp(variant, "S7.3") != 0 &&
       std::strcmp(variant, "S7.4") != 0 &&
       std::strcmp(variant, "S7.5") != 0 &&
       std::strcmp(variant, "S8.1") != 0 &&
       std::strcmp(variant, "S8.3") != 0 &&
       std::strcmp(variant, "S8") != 0)) {
    return false;
  }
  const char* mode = std::getenv("BGEMM_S6_DUAL_A2_ACCUM");
  return mode == nullptr || std::strcmp(mode, "0") != 0;
}

bool s7_2_k256_pipeline_enabled() {
  const char* variant = std::getenv("BGEMM_SNN_OPT_VARIANT");
  if (variant == nullptr ||
      (std::strcmp(variant, "S7.2") != 0 &&
       std::strcmp(variant, "S7.3") != 0 &&
       std::strcmp(variant, "S7.4") != 0 &&
       std::strcmp(variant, "S7.5") != 0 &&
       std::strcmp(variant, "S8.1") != 0 &&
       std::strcmp(variant, "S8.3") != 0 &&
       std::strcmp(variant, "S8") != 0)) {
    return false;
  }
  const char* mode = std::getenv("BGEMM_S7_2_K256_PIPELINE");
  return mode == nullptr || std::strcmp(mode, "0") != 0;
}

bool s6_fixed_k_tiles_enabled() {
  const char* mode = std::getenv("BGEMM_S6_FIXED_K_TILES");
  return mode == nullptr || std::strcmp(mode, "0") != 0;
}

bool s6_fc2_m16_enabled() {
  const char* mode = std::getenv("BGEMM_S6_FC2_M_TILE");
  return mode != nullptr && std::strcmp(mode, "16") == 0;
}

template <int WEIGHT_BITS, int SPARSITY, bool LINEAR_FP16 = false,
          bool LINEAR_FP16_TRANSPOSE = false,
          bool S74_QKV_TRANSPOSE_3CTA = false>
void launch_wna2_fused_linear(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* output, int M, int N, int Npad, int K, int KW,
    float activation_scale, const int* tile_list, const int* tile_count,
    const uint8_t* fine_flags, const uint8_t* positive_fine_flags,
    const uint8_t* negative_fine_flags, int max_tiles, bool has_bias,
    cudaStream_t stream) {
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
  if constexpr (WEIGHT_BITS == kW4Planes &&
                SPARSITY == kSparsityDense) {
    const auto experimental_variant =
        w4a2_experimental_linear_variant();
    if (experimental_variant == W4A2LinearVariant::kM32N32 &&
        M == 197 && N == 768 && (K == 768 || K == 3072) &&
        !s10_1_index_optimization_enabled() &&
        s6_dual_a2_accumulator_enabled() &&
        s7_2_k256_pipeline_enabled() && s6_fixed_k_tiles_enabled() &&
        s7_5_a_reuse_enabled(K == 3072 ? "BGEMM_S7_5_FC2_A_REUSE"
                                      : "BGEMM_S7_5_ORDINARY_A_REUSE")) {
      if (K == 768) {
        launch_wna2_fused_linear_geometry<
            WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16, false, true, 2, true,
            false, 0, 32, true, false, false, false, false, false, true, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
            Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
            positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
            stream);
      } else {
        launch_wna2_fused_linear_geometry<
            WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16, false, true, 6, true,
            false, 0, 32, true, false, false, false, false, false, true, 0>(
            p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
            Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
            positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
            stream);
      }
      return;
    }
  }
#endif
  if constexpr (LINEAR_FP16_TRANSPOSE) {
    if constexpr (WEIGHT_BITS == kW4Planes &&
                  SPARSITY == kSparsityDense) {
      if (s6_dual_a2_accumulator_enabled()) {
        if (s7_2_k256_pipeline_enabled() &&
            s6_fixed_k_tiles_enabled() && K == 768) {
          if (s7_5_a_reuse_enabled(
                  "BGEMM_S7_5_ORDINARY_A_REUSE")) {
            if (s7_4_transpose_alias_enabled()) {
              launch_wna2_fused_linear_geometry<
                  WEIGHT_BITS, SPARSITY, 32, true, true, true, 2, true,
                  false, 0, 64, true, false, false, true, false,
                  S74_QKV_TRANSPOSE_3CTA, true>(
                  p_frag, n_frag, packed_weight, weight_scale, bias, output,
                  M, N, Npad, K, KW, activation_scale, tile_list, tile_count,
                  fine_flags, positive_fine_flags, negative_fine_flags,
                  max_tiles, has_bias, stream);
            } else {
              launch_wna2_fused_linear_geometry<
                  WEIGHT_BITS, SPARSITY, 32, true, true, true, 2, true,
                  false, 0, 64, true, false, false, false, false,
                  false, true>(
                  p_frag, n_frag, packed_weight, weight_scale, bias, output,
                  M, N, Npad, K, KW, activation_scale, tile_list, tile_count,
                  fine_flags, positive_fine_flags, negative_fine_flags,
                  max_tiles, has_bias, stream);
            }
            return;
          }
          if (s7_4_transpose_alias_enabled()) {
            launch_wna2_fused_linear_geometry<
                WEIGHT_BITS, SPARSITY, 32, true, true, true, 2, true, false,
                0, 64, true, false, false, true, false,
                S74_QKV_TRANSPOSE_3CTA>(
                p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                N, Npad, K, KW, activation_scale, tile_list, tile_count,
                fine_flags, positive_fine_flags, negative_fine_flags,
                max_tiles, has_bias, stream);
            return;
          }
          launch_wna2_fused_linear_geometry<
              WEIGHT_BITS, SPARSITY, 32, true, true, true, 2, true>(
              p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
              Npad, K, KW, activation_scale, tile_list, tile_count,
              fine_flags, positive_fine_flags, negative_fine_flags,
              max_tiles, has_bias, stream);
          return;
        }
        if (s6_fixed_k_tiles_enabled() && K == 768) {
          launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, 32, true,
                                            true, true, 2>(
              p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
              Npad, K, KW, activation_scale, tile_list, tile_count,
              fine_flags, positive_fine_flags, negative_fine_flags,
              max_tiles, has_bias, stream);
          return;
        }
        launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, 32, true,
                                          true, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
            Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
            positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
            stream);
        return;
      }
    }
    launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, 32, true,
                                      true>(
          p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
          Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
          positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
          stream);
    return;
  }
  if constexpr (WEIGHT_BITS == kW4Planes &&
                SPARSITY == kSparsityDense) {
    const int m_tile = w4_dense_geometry_m_tile();
    if (m_tile == 32) {
      if (s6_dual_a2_accumulator_enabled()) {
        if (s7_2_k256_pipeline_enabled() &&
            s6_fixed_k_tiles_enabled() && K == 768) {
          if (s7_5_a_reuse_enabled(
                  "BGEMM_S7_5_ORDINARY_A_REUSE")) {
            launch_wna2_fused_linear_geometry<
                WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
                LINEAR_FP16_TRANSPOSE, true, 2, true, false, 0, 64, true,
                false, false, false, false, false, true>(
                p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                N, Npad, K, KW, activation_scale, tile_list, tile_count,
                fine_flags, positive_fine_flags, negative_fine_flags,
                max_tiles, has_bias, stream);
            return;
          }
          launch_wna2_fused_linear_geometry<
              WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
              LINEAR_FP16_TRANSPOSE, true, 2, true>(
              p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
              Npad, K, KW, activation_scale, tile_list, tile_count,
              fine_flags, positive_fine_flags, negative_fine_flags,
              max_tiles, has_bias, stream);
          return;
        }
        if (s7_2_k256_pipeline_enabled() &&
            s6_fixed_k_tiles_enabled() && K == 3072) {
          if (s7_5_a_reuse_enabled(
                  "BGEMM_S7_5_FC2_A_REUSE")) {
            if (s10_1_index_component_enabled("BGEMM_S10_1_FC2_INDEX") &&
                N == 768) {
              launch_wna2_fused_linear_geometry<
                  WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
                  LINEAR_FP16_TRANSPOSE, true, 6, true, false, 0, 64, true,
                  false, false, false, false, false, true, 768>(
                  p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                  N, Npad, K, KW, activation_scale, tile_list, tile_count,
                  fine_flags, positive_fine_flags, negative_fine_flags,
                  max_tiles, has_bias, stream);
            } else {
              launch_wna2_fused_linear_geometry<
                  WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
                  LINEAR_FP16_TRANSPOSE, true, 6, true, false, 0, 64, true,
                  false, false, false, false, false, true>(
                  p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                  N, Npad, K, KW, activation_scale, tile_list, tile_count,
                  fine_flags, positive_fine_flags, negative_fine_flags,
                  max_tiles, has_bias, stream);
            }
            return;
          }
          if (s7_4_fc2_weight_3_stage_enabled()) {
            launch_wna2_fused_linear_geometry<
                WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16, false, true, 6, true,
                false, 0, 64, true, false, false, false, true>(
                p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                N, Npad, K, KW, activation_scale, tile_list, tile_count,
                fine_flags, positive_fine_flags, negative_fine_flags,
                max_tiles, has_bias, stream);
            return;
          }
          launch_wna2_fused_linear_geometry<
              WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
              LINEAR_FP16_TRANSPOSE, true, 6, true>(
              p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
              Npad, K, KW, activation_scale, tile_list, tile_count,
              fine_flags, positive_fine_flags, negative_fine_flags,
              max_tiles, has_bias, stream);
          return;
        }
        if (s6_fc2_m16_enabled() && K == 3072) {
          if (s6_fixed_k_tiles_enabled()) {
            launch_wna2_fused_linear_geometry<
                WEIGHT_BITS, SPARSITY, 16, LINEAR_FP16,
                LINEAR_FP16_TRANSPOSE, true, 6>(
                p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                N, Npad, K, KW, activation_scale, tile_list, tile_count,
                fine_flags, positive_fine_flags, negative_fine_flags,
                max_tiles, has_bias, stream);
          } else {
            launch_wna2_fused_linear_geometry<
                WEIGHT_BITS, SPARSITY, 16, LINEAR_FP16,
                LINEAR_FP16_TRANSPOSE, true>(
                p_frag, n_frag, packed_weight, weight_scale, bias, output, M,
                N, Npad, K, KW, activation_scale, tile_list, tile_count,
                fine_flags, positive_fine_flags, negative_fine_flags,
                max_tiles, has_bias, stream);
          }
          return;
        }
        if (s6_fixed_k_tiles_enabled() && K == 768) {
          launch_wna2_fused_linear_geometry<
              WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
              LINEAR_FP16_TRANSPOSE, true, 2>(
              p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
              Npad, K, KW, activation_scale, tile_list, tile_count,
              fine_flags, positive_fine_flags, negative_fine_flags,
              max_tiles, has_bias, stream);
          return;
        }
        if (s6_fixed_k_tiles_enabled() && K == 3072) {
          launch_wna2_fused_linear_geometry<
              WEIGHT_BITS, SPARSITY, 32, LINEAR_FP16,
              LINEAR_FP16_TRANSPOSE, true, 6>(
              p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
              Npad, K, KW, activation_scale, tile_list, tile_count,
              fine_flags, positive_fine_flags, negative_fine_flags,
              max_tiles, has_bias, stream);
          return;
        }
        launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, 32,
                                          LINEAR_FP16,
                                          LINEAR_FP16_TRANSPOSE, true>(
            p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
            Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
            positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
            stream);
        return;
      }
      launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, 32,
                                        LINEAR_FP16,
                                        LINEAR_FP16_TRANSPOSE>(
          p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
          Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
          positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
          stream);
      return;
    }
    if (m_tile == 64) {
      launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, 64,
                                        LINEAR_FP16,
                                        LINEAR_FP16_TRANSPOSE>(
          p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N,
          Npad, K, KW, activation_scale, tile_list, tile_count, fine_flags,
          positive_fine_flags, negative_fine_flags, max_tiles, has_bias,
          stream);
      return;
    }
  }
  launch_wna2_fused_linear_geometry<WEIGHT_BITS, SPARSITY, BM, LINEAR_FP16,
                                    LINEAR_FP16_TRANSPOSE>(
      p_frag, n_frag, packed_weight, weight_scale, bias, output, M, N, Npad, K,
      KW, activation_scale, tile_list, tile_count, fine_flags,
      positive_fine_flags, negative_fine_flags, max_tiles, has_bias, stream);
}

// Fine dispatch geometry: one CTA owns M16xN64 and independently walks K256
// flags.  It gives up the dense kernel's weight reuse across eight M16 groups,
// but empty fine/sign planes issue no BMMA and FC2 exposes enough M16 CTAs to
// fill the GPU.  Every CTA still executes the epilogue so zero rows preserve
// bias during realization timesteps.
template <int WEIGHT_BITS, bool SIGN_AWARE>
__global__ void __launch_bounds__(N_THREADS, 2) wna2_fine_linear_kernel(
    const uint32_t* __restrict__ p_frag,
    const uint32_t* __restrict__ n_frag,
    const uint32_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const uint8_t* __restrict__ fine_flags,
    const uint8_t* __restrict__ positive_fine_flags,
    const uint8_t* __restrict__ negative_fine_flags,
    int M, int N, int Npad, int K, int KW, float activation_scale,
    bool has_bias) {
  constexpr int kAPlaneWords = 16 * 8;
  constexpr int kWPlaneWords = 64 * 8;
  __shared__ uint32_t shared_a[2 * kAPlaneWords];
  static_assert(WEIGHT_BITS == 4 || WEIGHT_BITS == 5,
                "only signed W4/W5 linear is supported");
  __shared__ uint32_t shared_w[WEIGHT_BITS * kWPlaneWords];

  const int global_m16 = blockIdx.y;
  const int n_block = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_n8 = tid >> 5;
  const int lane = tid & 31;
  const int m_block = global_m16 >> 3;
  const int local_m16 = global_m16 & 7;
  const int k_tiles = KW / BKW;
  const int k256_tiles = (K + 255) / 256;
  const int fine_k_tiles = k_tiles * 2;
  const int64_t weight_plane_words = (int64_t)Npad * KW;
  int total[4] = {0, 0, 0, 0};

  for (int global_k256 = 0; global_k256 < k256_tiles; ++global_k256) {
    const int64_t flag_index =
        (int64_t)global_m16 * fine_k_tiles + global_k256;
    const bool union_active = fine_flags[flag_index] != 0;
    if (!union_active) continue;
    const bool positive_active =
        !SIGN_AWARE || positive_fine_flags[flag_index] != 0;
    const bool negative_active =
        !SIGN_AWARE || negative_fine_flags[flag_index] != 0;
    const int kt = global_k256 >> 1;
    const int ks = global_k256 & 1;

    if (tid < 32) {
      const int64_t a_offset =
          ((int64_t)m_block * k_tiles + kt) * FRAG_A_BLOCK +
          ((local_m16 * 2 + ks) * 32 + tid) * 4;
      if (positive_active)
        *(uint4*)&shared_a[tid * 4] = *(const uint4*)&p_frag[a_offset];
      if (negative_active)
        *(uint4*)&shared_a[kAPlaneWords + tid * 4] =
            *(const uint4*)&n_frag[a_offset];
    }
#pragma unroll
    for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
      const int64_t w_offset =
          (int64_t)weight_plane * weight_plane_words +
          ((int64_t)n_block * k_tiles + kt) * FRAG_B_BLOCK +
          ((warp_n8 * 2 + ks) * 32 + lane) * 2;
      *(uint2*)&shared_w[weight_plane * kWPlaneWords + tid * 2] =
          *(const uint2*)&packed_weight[w_offset];
    }
    __syncthreads();

#pragma unroll 1
    for (int weight_plane = 0; weight_plane < WEIGHT_BITS; ++weight_plane) {
      const int coefficient =
          signed_plane_coefficient<WEIGHT_BITS>(weight_plane);
      uint32_t b[2];
      const uint2 b_value = *(const uint2*)&shared_w[
          weight_plane * kWPlaneWords + tid * 2];
      b[0] = b_value.x;
      b[1] = b_value.y;
      if (positive_active) {
        const uint4 a_value = *(const uint4*)&shared_a[lane * 4];
        uint32_t a[4] = {a_value.x, a_value.y, a_value.z, a_value.w};
        int partial[4] = {0, 0, 0, 0};
        bmma16x8x256(partial, a, b);
#pragma unroll
        for (int value = 0; value < 4; ++value)
          total[value] += coefficient * partial[value];
      }
      if (negative_active) {
        const uint4 a_value =
            *(const uint4*)&shared_a[kAPlaneWords + lane * 4];
        uint32_t a[4] = {a_value.x, a_value.y, a_value.z, a_value.w};
        int partial[4] = {0, 0, 0, 0};
        bmma16x8x256(partial, a, b);
#pragma unroll
        for (int value = 0; value < 4; ++value)
          total[value] -= coefficient * partial[value];
      }
    }
    __syncthreads();
  }

  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
  const int row0 = global_m16 * 16 + group;
  const int row1 = row0 + 8;
  const int col0 = n_block * 64 + warp_n8 * 8 + 2 * thread_in_group;
  const int col1 = col0 + 1;
  if (col0 < N) {
    const float scale0 = activation_scale * weight_scale[col0];
    const float bias0 = has_bias ? bias[col0] : 0.0f;
    if (row0 < M)
      output[(int64_t)row0 * N + col0] = (float)total[0] * scale0 + bias0;
    if (row1 < M)
      output[(int64_t)row1 * N + col0] = (float)total[2] * scale0 + bias0;
  }
  if (col1 < N) {
    const float scale1 = activation_scale * weight_scale[col1];
    const float bias1 = has_bias ? bias[col1] : 0.0f;
    if (row0 < M)
      output[(int64_t)row0 * N + col1] = (float)total[1] * scale1 + bias1;
    if (row1 < M)
      output[(int64_t)row1 * N + col1] = (float)total[3] * scale1 + bias1;
  }
}

template <int WEIGHT_BITS, bool SIGN_AWARE>
void launch_wna2_fine_linear(
    const uint32_t* p_frag, const uint32_t* n_frag,
    const uint32_t* packed_weight, const float* weight_scale,
    const float* bias, float* output, const uint8_t* fine_flags,
    const uint8_t* positive_fine_flags,
    const uint8_t* negative_fine_flags, int M, int N, int Npad, int K, int KW,
    float activation_scale, bool has_bias, cudaStream_t stream) {
  dim3 grid(Npad / 64, (M + 15) / 16);
  wna2_fine_linear_kernel<WEIGHT_BITS, SIGN_AWARE>
      <<<grid, N_THREADS, 0, stream>>>(
      p_frag, n_frag, packed_weight, weight_scale, bias, output, fine_flags,
      positive_fine_flags, negative_fine_flags, M, N, Npad, K, KW,
      activation_scale, has_bias);
}

__global__ void compact_tile_list_kernel(const uint8_t* __restrict__ flags,
                                         int* __restrict__ tile_list,
                                         int* __restrict__ tile_count,
                                         int* __restrict__ active_total,
                                         int MB, int KT,
                                         bool collect_stats) {
  const int mb = blockIdx.x * blockDim.x + threadIdx.x;
  if (mb >= MB) return;
  int count = 0;
  for (int kt = 0; kt < KT; ++kt) {
    if (flags[(int64_t)mb * KT + kt]) {
      tile_list[(int64_t)mb * KT + count] = kt;
      ++count;
    }
  }
  tile_count[mb] = count;
  if (collect_stats && count) atomicAdd(active_total, count);
}

__global__ void accumulate_plane_kernel(const int* __restrict__ plane,
                                        int* __restrict__ accumulator,
                                        int64_t elements, int coefficient,
                                        bool initialize) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int value = coefficient * plane[index];
  if (initialize)
    accumulator[index] = value;
  else
    accumulator[index] += value;
}

__global__ void scaled_epilogue_kernel(
    const int* __restrict__ accumulator, const float* __restrict__ weight_scale,
    const float* __restrict__ bias, float* __restrict__ output, int M, int N,
    int Npad, float activation_scale, bool has_bias) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t elements = (int64_t)M * N;
  if (index >= elements) return;
  const int m = (int)(index / N);
  const int n = (int)(index - (int64_t)m * N);
  float value = (float)accumulator[(int64_t)m * Npad + n];
  value *= activation_scale * weight_scale[n];
  if (has_bias) value += bias[n];
  output[index] = value;
}

void check_cuda_float_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32, name,
              " must have dtype float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

template <int WEIGHT_BITS>
torch::Tensor pack_weight_cuda(torch::Tensor qweight) {
  static_assert(WEIGHT_BITS == kW4Planes || WEIGHT_BITS == kW5Planes,
                "only signed W4/W5 packing is supported");
  TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt8,
              "qweight must have dtype int8");
  TORCH_CHECK(qweight.is_contiguous(), "qweight must be contiguous");
  TORCH_CHECK(qweight.dim() == 2, "qweight must have shape [N,K]");
  TORCH_CHECK(qweight.size(0) > 0 && qweight.size(1) > 0,
              "qweight dimensions must be nonzero");
  TORCH_CHECK(
      qweight.size(0) <= std::numeric_limits<int>::max() - 63LL &&
          qweight.size(1) <= std::numeric_limits<int>::max() - (BK_BITS - 1LL),
              "qweight dimensions exceed the CUDA kernel index range");

  const c10::cuda::CUDAGuard device_guard(qweight.device());
  const int N = (int)qweight.size(0);
  const int K = (int)qweight.size(1);
  const int Npad = (int)round_up(N, 64);
  const int Kpad = (int)round_up(K, BK_BITS);
  const int KW = Kpad / 32;
  const int64_t words_per_plane = (int64_t)Npad * KW;
  auto packed = torch::empty(
      {WEIGHT_BITS, words_per_plane}, qweight.options().dtype(torch::kInt32));

  const int threads = 256;
  const int64_t total_threads = WEIGHT_BITS * words_per_plane * 32;
  const int blocks = (int)((total_threads + threads - 1) / threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(qweight.get_device());
  pack_weight_frag_kernel<WEIGHT_BITS><<<blocks, threads, 0, stream>>>(
      qweight.data_ptr<int8_t>(),
      reinterpret_cast<uint32_t*>(packed.data_ptr<int32_t>()), N, K, Npad, KW);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}

torch::Tensor pack_w4_cuda(torch::Tensor qweight) {
  return pack_weight_cuda<kW4Planes>(qweight);
}

torch::Tensor pack_w5_cuda(torch::Tensor qweight) {
  return pack_weight_cuda<kW5Planes>(qweight);
}

std::vector<torch::Tensor> pack_a2_cuda(torch::Tensor input) {
  check_cuda_float_tensor(input, "input");
  TORCH_CHECK(input.dim() >= 2, "input must have at least two dimensions");
  TORCH_CHECK(input.size(-1) > 0,
              "input last dimension must be nonzero");
  const int64_t K64 = input.size(-1);
  const int64_t M64 = input.numel() / K64;
  TORCH_CHECK(
      K64 <= std::numeric_limits<int>::max() - (BK_BITS - 1LL) && M64 > 0 &&
          M64 <= std::numeric_limits<int>::max() - (BM - 1LL),
              "flattened activation dimensions exceed the CUDA kernel range");

  const c10::cuda::CUDAGuard device_guard(input.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  const int M = (int)M64;
  const int K = (int)K64;
  const int Mpad = (int)round_up(M, BM);
  const int Kpad = (int)round_up(K, BK_BITS);
  const int MB = Mpad / BM;
  const int KW = Kpad / 32;
  const int KT = KW / BKW;
  const int64_t activation_words = (int64_t)Mpad * KW;
  auto int_options = input.options().dtype(torch::kInt32);
  auto byte_options = input.options().dtype(torch::kUInt8);
  auto p_frag = torch::empty({activation_words}, int_options);
  auto n_frag = torch::empty({activation_words}, int_options);
  auto coarse_flags = torch::empty({MB, KT}, byte_options);
  auto fine_flags = torch::empty({MB * 8, KT * 2}, byte_options);
  auto positive_fine_flags = torch::empty({MB * 8, KT * 2}, byte_options);
  auto negative_fine_flags = torch::empty({MB * 8, KT * 2}, byte_options);
  auto tile_list = torch::empty({MB, KT}, int_options);
  auto tile_count = torch::empty({MB}, int_options);

  const int threads = 256;
  dim3 pack_grid(KT * 2, MB * 8);
  pack_a2_hierarchy_kernel<<<pack_grid, N_THREADS, 0, stream>>>(
      input.data_ptr<float>(),
      reinterpret_cast<uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(n_frag.data_ptr<int32_t>()),
      fine_flags.data_ptr<uint8_t>(), positive_fine_flags.data_ptr<uint8_t>(),
      negative_fine_flags.data_ptr<uint8_t>(), M, K, KT);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int compact_blocks = (MB + threads - 1) / threads;
  compact_fine_hierarchy_kernel<<<compact_blocks, threads, 0, stream>>>(
      fine_flags.data_ptr<uint8_t>(), coarse_flags.data_ptr<uint8_t>(),
      tile_list.data_ptr<int>(), tile_count.data_ptr<int>(), MB, KT);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {p_frag, n_frag, coarse_flags, fine_flags, positive_fine_flags,
          negative_fine_flags, tile_list, tile_count};
}

namespace {

template <int WEIGHT_BITS>
std::vector<torch::Tensor> wna2_linear_impl_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats, bool fused) {
  check_cuda_float_tensor(input, "input");
  check_cuda_float_tensor(weight_scale, "weight_scale");
  TORCH_CHECK(input.dim() >= 2, "input must have at least two dimensions");
  TORCH_CHECK(input.size(-1) == in_features,
              "input last dimension does not match in_features");
  TORCH_CHECK(in_features > 0 && out_features > 0,
              "linear dimensions must be nonzero");
  const float activation_scale_f = static_cast<float>(activation_scale);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative, and representable "
              "as float32");
  TORCH_CHECK(packed_weight.is_cuda() &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  packed_weight.is_contiguous(),
              "packed_weight must be contiguous CUDA int32");
  static_assert(WEIGHT_BITS == kW4Planes || WEIGHT_BITS == kW5Planes,
                "only signed W4/W5 linear is supported");
  TORCH_CHECK(packed_weight.dim() == 2 &&
                  packed_weight.size(0) == WEIGHT_BITS,
              "packed_weight has the wrong bit-plane count: expected ",
              WEIGHT_BITS);
  TORCH_CHECK(weight_scale.numel() == out_features,
              "weight_scale element count does not match out_features");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == weight_scale.device(),
              "input, packed_weight, and weight_scale must share a CUDA device");
  if (bias.has_value()) {
    check_cuda_float_tensor(*bias, "bias");
    TORCH_CHECK(bias->numel() == out_features,
                "bias element count does not match out_features");
    TORCH_CHECK(input.device() == bias->device(),
                "bias must be on the same CUDA device as input");
  }
  constexpr int64_t kMaxAbsWeight = 1LL << (WEIGHT_BITS - 1);
  constexpr int64_t kMaxSafeK =
      std::numeric_limits<int>::max() / kMaxAbsWeight;
  TORCH_CHECK(in_features <= kMaxSafeK &&
                  out_features <= std::numeric_limits<int>::max() - 63LL,
              "linear dimensions exceed the CUDA kernel index range");

  const int K = (int)in_features;
  const int N = (int)out_features;
  const int Kpad = (int)round_up(K, BK_BITS);
  const int Npad = (int)round_up(N, 64);
  const int KW = Kpad / 32;
  const int KT = KW / BKW;
  const int64_t M64 = input.numel() / K;
  TORCH_CHECK(M64 > 0 &&
                  M64 <= std::numeric_limits<int>::max() - (BM - 1LL),
              "flattened input row count is outside the CUDA kernel range");
  const int M = (int)M64;
  const int Mpad = (int)round_up(M, BM);
  const int MB = Mpad / BM;
  const int64_t words_per_weight_plane = (int64_t)Npad * KW;
  TORCH_CHECK(packed_weight.size(1) == words_per_weight_plane,
              "packed_weight size is inconsistent with linear dimensions");

  const c10::cuda::CUDAGuard device_guard(input.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(input.get_device());
  auto int_options = input.options().dtype(torch::kInt32);
  auto byte_options = input.options().dtype(torch::kUInt8);
  const int64_t activation_words = (int64_t)Mpad * KW;
  auto p_frag = torch::empty({activation_words}, int_options);
  auto n_frag = torch::empty({activation_words}, int_options);
  torch::Tensor p_plain;
  torch::Tensor n_plain;
  if (sparse) {
    p_plain = torch::empty({activation_words}, int_options);
    n_plain = torch::empty({activation_words}, int_options);
  } else {
    p_plain = torch::empty({0}, int_options);
    n_plain = torch::empty({0}, int_options);
  }

  const int threads = 256;
  const int rows_to_pack = fused ? M : Mpad;
  const int words_to_pack = fused && !sparse ? (K + 31) / 32 : KW;
  const int64_t pack_threads =
      (int64_t)rows_to_pack * words_to_pack * 32;
  const int pack_blocks = (int)((pack_threads + threads - 1) / threads);
  pack_activation_frag_kernel<<<pack_blocks, threads, 0, stream>>>(
      input.data_ptr<float>(),
      reinterpret_cast<uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(n_frag.data_ptr<int32_t>()),
      sparse ? reinterpret_cast<uint32_t*>(p_plain.data_ptr<int32_t>()) : nullptr,
      sparse ? reinterpret_cast<uint32_t*>(n_plain.data_ptr<int32_t>()) : nullptr,
      M, K, rows_to_pack, words_to_pack, KW, sparse);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  torch::Tensor tile_list = torch::empty({0}, int_options);
  torch::Tensor tile_count = torch::empty({0}, int_options);
  torch::Tensor active_tiles = torch::empty({0}, int_options);
  if (sparse) {
    auto flags = torch::empty({MB, KT}, byte_options);
    tile_list = torch::empty({MB, KT}, int_options);
    tile_count = torch::empty({MB}, int_options);
    active_tiles = collect_stats ? torch::zeros({1}, int_options)
                                 : torch::empty({0}, int_options);
    dim3 occupancy_grid(KT, MB);
    tile_occupancy_kernel<<<occupancy_grid, N_THREADS, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(p_plain.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_plain.data_ptr<int32_t>()),
        flags.data_ptr<uint8_t>(), M, KW, KT);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int compact_blocks = (MB + threads - 1) / threads;
    compact_tile_list_kernel<<<compact_blocks, threads, 0, stream>>>(
        flags.data_ptr<uint8_t>(), tile_list.data_ptr<int>(),
        tile_count.data_ptr<int>(),
        collect_stats ? active_tiles.data_ptr<int>() : nullptr, MB, KT,
        collect_stats);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (collect_stats) {
    active_tiles = torch::empty({1}, int_options);
    active_tiles.fill_(MB * KT);
  }

  std::vector<int64_t> output_shape(input.sizes().begin(), input.sizes().end());
  output_shape.back() = N;
  auto output = torch::empty(output_shape, input.options());

  if (fused) {
    if (sparse) {
      launch_wna2_fused_linear<WEIGHT_BITS, kSparsityCoarse>(
          reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
          weight_scale.data_ptr<float>(),
          bias.has_value() ? bias->data_ptr<float>() : nullptr,
          output.data_ptr<float>(), M, N, Npad, K, KW,
          activation_scale_f, tile_list.data_ptr<int>(),
          tile_count.data_ptr<int>(), nullptr, nullptr, nullptr, KT,
          bias.has_value(), stream);
    } else {
      launch_wna2_fused_linear<WEIGHT_BITS, kSparsityDense>(
          reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
          weight_scale.data_ptr<float>(),
          bias.has_value() ? bias->data_ptr<float>() : nullptr,
          output.data_ptr<float>(), M, N, Npad, K, KW,
          activation_scale_f, nullptr, nullptr, nullptr, nullptr, nullptr,
          0, bias.has_value(), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, active_tiles};
  }

  const int64_t padded_output_elements = (int64_t)Mpad * Npad;
  auto plane_output = torch::empty({padded_output_elements}, int_options);
  auto accumulator = torch::empty({padded_output_elements}, int_options);
  for (int plane = 0; plane < WEIGHT_BITS; ++plane) {
    BgemmArgs args{};
    args.Pf = reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>());
    args.Nf = reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>());
    args.Wf = reinterpret_cast<const uint32_t*>(
        packed_weight.data_ptr<int32_t>() + plane * words_per_weight_plane);
    args.C = plane_output.data_ptr<int>();
    args.OutBits = nullptr;
    args.M = Mpad;
    args.Ncols = Npad;
    args.KW = KW;
    args.theta = 0;
    args.tile_list = sparse ? tile_list.data_ptr<int>() : nullptr;
    args.tile_cnt = sparse ? tile_count.data_ptr<int>() : nullptr;
    args.max_tiles = sparse ? KT : 0;
    if (sparse)
      launch_bgemm_b1<2, false, true>(args, stream);
    else
      launch_bgemm_b1<2, false, false>(args, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int combine_blocks =
        (int)((padded_output_elements + threads - 1) / threads);
    accumulate_plane_kernel<<<combine_blocks, threads, 0, stream>>>(
        plane_output.data_ptr<int>(), accumulator.data_ptr<int>(),
        padded_output_elements, signed_plane_coefficient<WEIGHT_BITS>(plane),
        plane == 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const int64_t output_elements = (int64_t)M * N;
  const int epilogue_blocks = (int)((output_elements + threads - 1) / threads);
  scaled_epilogue_kernel<<<epilogue_blocks, threads, 0, stream>>>(
      accumulator.data_ptr<int>(), weight_scale.data_ptr<float>(),
      bias.has_value() ? bias->data_ptr<float>() : nullptr,
      output.data_ptr<float>(), M, N, Npad, activation_scale_f,
      bias.has_value());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, active_tiles};
}

}  // namespace

std::vector<torch::Tensor> w5a2_linear_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats) {
  return wna2_linear_impl_cuda<kW5Planes>(
      input, packed_weight, weight_scale, bias, activation_scale, in_features,
      out_features, sparse, collect_stats, true);
}

std::vector<torch::Tensor> w5a2_linear_legacy_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats) {
  return wna2_linear_impl_cuda<kW5Planes>(
      input, packed_weight, weight_scale, bias, activation_scale, in_features,
      out_features, sparse, collect_stats, false);
}

std::vector<torch::Tensor> w4a2_linear_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats) {
  return wna2_linear_impl_cuda<kW4Planes>(
      input, packed_weight, weight_scale, bias, activation_scale, in_features,
      out_features, sparse, collect_stats, true);
}

// Historical symbol retained for callers that loaded the extension directly.
std::vector<torch::Tensor> w5a1_linear_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats) {
  return w5a2_linear_cuda(input, packed_weight, weight_scale, bias,
                          activation_scale, in_features, out_features, sparse,
                          collect_stats);
}

template <int WEIGHT_BITS>
torch::Tensor wna2_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t sparsity_mode,
    torch::Tensor tile_list, torch::Tensor tile_count, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags) {
  TORCH_CHECK(rows > 0 &&
                  rows <= std::numeric_limits<int>::max() - (BM - 1LL),
              "rows are outside the CUDA kernel range");
  constexpr int64_t kMaxAbsWeight = 1LL << (WEIGHT_BITS - 1);
  constexpr int64_t kMaxSafeK =
      std::numeric_limits<int>::max() / kMaxAbsWeight;
  TORCH_CHECK(in_features > 0 && in_features <= kMaxSafeK &&
                  out_features > 0 &&
                  out_features <= std::numeric_limits<int>::max() - 63LL,
              "linear dimensions are outside the CUDA kernel range");
  const float activation_scale_f = static_cast<float>(activation_scale);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative, and representable "
              "as float32");
  TORCH_CHECK(sparsity_mode >= kSparsityDense &&
                  sparsity_mode <= kSparsitySignAware,
              "sparsity_mode must be 0=dense, 1=coarse, 2=fine, or 3=sign-aware");
  TORCH_CHECK(p_frag.is_cuda() && n_frag.is_cuda() &&
                  p_frag.scalar_type() == torch::kInt32 &&
                  n_frag.scalar_type() == torch::kInt32 &&
                  p_frag.is_contiguous() && n_frag.is_contiguous(),
              "P/N fragments must be contiguous CUDA int32 tensors");
  TORCH_CHECK(p_frag.device() == n_frag.device(),
              "P/N fragments must share a CUDA device");
  TORCH_CHECK(packed_weight.is_cuda() &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  packed_weight.is_contiguous() && packed_weight.dim() == 2 &&
                  packed_weight.size(0) == WEIGHT_BITS,
              "packed_weight must have the expected bit-plane count as CUDA "
              "int32");
  const bool fp16_output = weight_scale.scalar_type() == torch::kFloat16;
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          (weight_scale.scalar_type() == torch::kFloat32 || fp16_output),
      "weight_scale must be a contiguous CUDA float32 or float16 tensor");
  TORCH_CHECK(weight_scale.numel() == out_features,
              "weight_scale element count does not match out_features");
  TORCH_CHECK(p_frag.device() == packed_weight.device() &&
                  p_frag.device() == weight_scale.device(),
              "packed activation, weights, and scale must share a CUDA device");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == weight_scale.scalar_type(),
        "bias must be contiguous CUDA and match weight_scale dtype");
    TORCH_CHECK(bias->numel() == out_features &&
                    bias->device() == p_frag.device(),
                "bias shape or device does not match the packed linear");
  }
  TORCH_CHECK(!fp16_output || sparsity_mode == kSparsityDense,
              "the FP16 W4A2 epilogue currently requires dense dispatch");

  const int M = (int)rows;
  const int K = (int)in_features;
  const int N = (int)out_features;
  const int Mpad = (int)round_up(M, BM);
  const int Kpad = (int)round_up(K, BK_BITS);
  const int Npad = (int)round_up(N, 64);
  const int MB = Mpad / BM;
  const int KW = Kpad / 32;
  const int KT = KW / BKW;
  TORCH_CHECK(p_frag.numel() == (int64_t)Mpad * KW &&
                  n_frag.numel() == (int64_t)Mpad * KW,
              "P/N fragment storage is inconsistent with rows/in_features");
  TORCH_CHECK(packed_weight.size(1) == (int64_t)Npad * KW,
              "packed weight storage is inconsistent with in/out_features");
  if (sparsity_mode != kSparsityDense) {
    TORCH_CHECK(tile_list.is_cuda() && tile_count.is_cuda() &&
                    tile_list.scalar_type() == torch::kInt32 &&
                    tile_count.scalar_type() == torch::kInt32 &&
                    tile_list.is_contiguous() && tile_count.is_contiguous() &&
                    tile_list.device() == p_frag.device() &&
                    tile_count.device() == p_frag.device() &&
                    tile_list.numel() == (int64_t)MB * KT &&
                    tile_count.numel() == MB,
                "sparse tile metadata is inconsistent with packed activation");
  }
  if (sparsity_mode >= kSparsityFine) {
    const int64_t fine_elements = (int64_t)MB * 8 * KT * 2;
    for (const auto& item :
         {std::pair<const char*, torch::Tensor>("fine_flags", fine_flags),
          std::pair<const char*, torch::Tensor>("positive_fine_flags",
                                                positive_fine_flags),
          std::pair<const char*, torch::Tensor>("negative_fine_flags",
                                                negative_fine_flags)}) {
      TORCH_CHECK(item.second.is_cuda() &&
                      item.second.scalar_type() == torch::kUInt8 &&
                      item.second.is_contiguous() &&
                      item.second.device() == p_frag.device() &&
                      item.second.numel() == fine_elements,
                  item.first,
                  " is inconsistent with the packed activation hierarchy");
    }
  }

  const c10::cuda::CUDAGuard device_guard(p_frag.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_frag.get_device());
  auto output = torch::empty({M, N}, weight_scale.options());
#ifdef BGEMM_ENABLE_EXPERIMENTAL_W4A2_LINEAR
  if constexpr (WEIGHT_BITS == kW4Planes) {
    const auto experimental_variant =
        w4a2_experimental_linear_variant();
    const bool splitk_shape =
        sparsity_mode == kSparsityDense && M == 197 && N == 768 &&
        K == 3072 && !s10_1_index_optimization_enabled() &&
        s6_dual_a2_accumulator_enabled() &&
        s7_2_k256_pipeline_enabled() && s6_fixed_k_tiles_enabled() &&
        s7_5_a_reuse_enabled("BGEMM_S7_5_FC2_A_REUSE");
    if (splitk_shape &&
        (experimental_variant == W4A2LinearVariant::kSplitK2 ||
         experimental_variant == W4A2LinearVariant::kSplitK4 ||
         experimental_variant ==
             W4A2LinearVariant::kM32N32SplitK2)) {
      const int split_k =
          experimental_variant == W4A2LinearVariant::kSplitK4 ? 4 : 2;
      auto workspace = torch::empty(
          {split_k, M, Npad},
          torch::TensorOptions()
              .device(p_frag.device())
              .dtype(torch::kInt32));
      const uint32_t* positive =
          reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>());
      const uint32_t* negative =
          reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>());
      const uint32_t* weight = reinterpret_cast<const uint32_t*>(
          packed_weight.data_ptr<int32_t>());
      const float* scale =
          fp16_output
              ? reinterpret_cast<const float*>(
                    weight_scale.data_ptr<at::Half>())
              : weight_scale.data_ptr<float>();
      const float* bias_pointer =
          !bias.has_value()
              ? nullptr
              : (fp16_output
                     ? reinterpret_cast<const float*>(
                           bias->data_ptr<at::Half>())
                     : bias->data_ptr<float>());
      float* output_pointer =
          fp16_output
              ? reinterpret_cast<float*>(output.data_ptr<at::Half>())
              : output.data_ptr<float>();
      int* workspace_pointer = workspace.data_ptr<int>();
      const bool n32 = experimental_variant ==
                       W4A2LinearVariant::kM32N32SplitK2;
      if (split_k == 4) {
        if (fp16_output) {
          launch_w4a2_fc2_splitk<4, 64, true>(
              positive, negative, weight, scale, bias_pointer,
              output_pointer, workspace_pointer, M, N, Npad, KW,
              activation_scale_f, bias.has_value(), stream);
        } else {
          launch_w4a2_fc2_splitk<4, 64, false>(
              positive, negative, weight, scale, bias_pointer,
              output_pointer, workspace_pointer, M, N, Npad, KW,
              activation_scale_f, bias.has_value(), stream);
        }
      } else if (n32) {
        if (fp16_output) {
          launch_w4a2_fc2_splitk<2, 32, true>(
              positive, negative, weight, scale, bias_pointer,
              output_pointer, workspace_pointer, M, N, Npad, KW,
              activation_scale_f, bias.has_value(), stream);
        } else {
          launch_w4a2_fc2_splitk<2, 32, false>(
              positive, negative, weight, scale, bias_pointer,
              output_pointer, workspace_pointer, M, N, Npad, KW,
              activation_scale_f, bias.has_value(), stream);
        }
      } else if (fp16_output) {
        launch_w4a2_fc2_splitk<2, 64, true>(
            positive, negative, weight, scale, bias_pointer, output_pointer,
            workspace_pointer, M, N, Npad, KW, activation_scale_f,
            bias.has_value(), stream);
      } else {
        launch_w4a2_fc2_splitk<2, 64, false>(
            positive, negative, weight, scale, bias_pointer, output_pointer,
            workspace_pointer, M, N, Npad, KW, activation_scale_f,
            bias.has_value(), stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return output;
    }
  }
#endif
  if (sparsity_mode == kSparsityCoarse) {
    launch_wna2_fused_linear<WEIGHT_BITS, kSparsityCoarse>(
        reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
        weight_scale.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        output.data_ptr<float>(), M, N, Npad, K, KW, activation_scale_f,
        tile_list.data_ptr<int>(), tile_count.data_ptr<int>(), nullptr, nullptr,
        nullptr, KT, bias.has_value(), stream);
  } else if (sparsity_mode == kSparsityFine) {
    launch_wna2_fine_linear<WEIGHT_BITS, false>(
        reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
        weight_scale.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        output.data_ptr<float>(), fine_flags.data_ptr<uint8_t>(), nullptr,
        nullptr, M, N, Npad, K, KW, activation_scale_f,
        bias.has_value(), stream);
  } else if (sparsity_mode == kSparsitySignAware) {
    launch_wna2_fine_linear<WEIGHT_BITS, true>(
        reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
        weight_scale.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        output.data_ptr<float>(), fine_flags.data_ptr<uint8_t>(),
        positive_fine_flags.data_ptr<uint8_t>(),
        negative_fine_flags.data_ptr<uint8_t>(), M, N, Npad, K, KW,
        activation_scale_f, bias.has_value(), stream);
  } else {
    if (fp16_output) {
      const auto launch_fp16 = [&](auto transpose, auto qkv_three_cta) {
        launch_wna2_fused_linear<
            WEIGHT_BITS, kSparsityDense, true,
            decltype(transpose)::value, decltype(qkv_three_cta)::value>(
            reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(
                packed_weight.data_ptr<int32_t>()),
            reinterpret_cast<const float*>(
                weight_scale.data_ptr<at::Half>()),
            bias.has_value()
                ? reinterpret_cast<const float*>(
                      bias->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<float*>(output.data_ptr<at::Half>()), M, N,
            Npad, K, KW, activation_scale_f, nullptr, nullptr, nullptr,
            nullptr, nullptr, 0, bias.has_value(), stream);
      };
      if (K == 768 && N == 768) {
        launch_fp16(std::true_type{}, std::false_type{});
      } else if constexpr (WEIGHT_BITS == kW4Planes) {
        if (M == 197 && K == 768 && N == 2304) {
          const int qkv_transpose_mode = s7_4_qkv_transpose_mode();
          if (qkv_transpose_mode == 3) {
            launch_fp16(std::true_type{}, std::true_type{});
          } else if (qkv_transpose_mode == 2) {
            launch_fp16(std::true_type{}, std::false_type{});
          } else {
            launch_fp16(std::false_type{}, std::false_type{});
          }
        } else {
          launch_fp16(std::false_type{}, std::false_type{});
        }
      } else {
        launch_fp16(std::false_type{}, std::false_type{});
      }
    } else {
      launch_wna2_fused_linear<WEIGHT_BITS, kSparsityDense>(
          reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
          weight_scale.data_ptr<float>(),
          bias.has_value() ? bias->data_ptr<float>() : nullptr,
          output.data_ptr<float>(), M, N, Npad, K, KW, activation_scale_f,
          nullptr, nullptr, nullptr, nullptr, nullptr, 0, bias.has_value(),
          stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}


torch::Tensor w5a2_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t sparsity_mode,
    torch::Tensor tile_list, torch::Tensor tile_count, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags) {
  return wna2_linear_packed_cuda<kW5Planes>(
      p_frag, n_frag, packed_weight, weight_scale, bias, activation_scale, rows,
      in_features, out_features, sparsity_mode, tile_list, tile_count,
      fine_flags, positive_fine_flags, negative_fine_flags);
}

torch::Tensor w4a2_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t sparsity_mode,
    torch::Tensor tile_list, torch::Tensor tile_count, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags) {
  return wna2_linear_packed_cuda<kW4Planes>(
      p_frag, n_frag, packed_weight, weight_scale, bias, activation_scale, rows,
      in_features, out_features, sparsity_mode, tile_list, tile_count,
      fine_flags, positive_fine_flags, negative_fine_flags);
}

torch::Tensor w4a1_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag, torch::Tensor density_tags,
    c10::optional<torch::Tensor> rollback_voltage,
    c10::optional<torch::Tensor> rollback_tracer,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t activation_mode) {
  TORCH_CHECK(activation_mode == -1 || activation_mode == 1 ||
                  activation_mode == 2 || activation_mode == 3 ||
                  activation_mode == 4 || activation_mode == 6 ||
                  activation_mode == 7,
              "activation_mode must be -1, 1, 2 (dynamic A2), or 3 "
              "(dynamic binary), 4 (consumer-local schedule), or 6 "
              "(partial-count schedule), or 7 (direct byte tags)");
  TORCH_CHECK(rows == 197,
              "the S9 W4A1 consumer currently requires rows=197");
  TORCH_CHECK(in_features == 768 || in_features == 3072,
              "the S9 W4A1 consumer currently requires K=768 or K=3072");
  TORCH_CHECK(out_features > 0 &&
                  out_features <= std::numeric_limits<int>::max() - 63LL,
              "out_features are outside the CUDA kernel range");
  const float activation_scale_f = static_cast<float>(activation_scale);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative, and representable "
              "as float32");
  TORCH_CHECK(
      p_frag.is_cuda() && n_frag.is_cuda() &&
          p_frag.scalar_type() == torch::kInt32 &&
          n_frag.scalar_type() == torch::kInt32 && p_frag.is_contiguous() &&
          n_frag.is_contiguous() && p_frag.device() == n_frag.device(),
      "P/N activation fragments must be contiguous CUDA int32 tensors on one "
      "device");
  TORCH_CHECK(
      packed_weight.is_cuda() &&
          packed_weight.scalar_type() == torch::kInt32 &&
          packed_weight.is_contiguous() && packed_weight.dim() == 2 &&
          packed_weight.size(0) == kW4Planes,
      "packed_weight must contain four contiguous CUDA int32 planes");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "weight_scale must be contiguous CUDA float16 [out_features]");
  TORCH_CHECK(p_frag.device() == packed_weight.device() &&
                  p_frag.device() == weight_scale.device(),
              "activation, weights, and scale must share one CUDA device");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features &&
            bias->device() == p_frag.device(),
        "bias must be contiguous CUDA float16 [out_features]");
  }

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int N = static_cast<int>(out_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Kpad = static_cast<int>(round_up(K, BK_BITS));
  const int Npad = static_cast<int>(round_up(N, 64));
  const int KW = Kpad / 32;
  TORCH_CHECK(p_frag.numel() == (int64_t)Mpad * KW &&
                  n_frag.numel() == (int64_t)Mpad * KW,
              "P/N activation fragment storage is inconsistent with rows/K");
  TORCH_CHECK(packed_weight.size(1) == (int64_t)Npad * KW,
              "packed weight storage is inconsistent with N/K");
  if (activation_mode == 2 || activation_mode == 3 ||
      activation_mode == 6 || activation_mode == 7) {
    const int64_t expected_tags =
        activation_mode == 6
            ? (int64_t)(Mpad / 16) * ((K + 255) / 256) * 4
            : (activation_mode == 7
                   ? (int64_t)(Mpad / 16) * ((K + 255) / 256)
                   : Mpad / 16);
    TORCH_CHECK(
        density_tags.is_cuda() &&
            density_tags.scalar_type() ==
                (activation_mode == 7 ? torch::kUInt8 : torch::kInt32) &&
            density_tags.is_contiguous() && density_tags.device() == p_frag.device() &&
            density_tags.numel() == expected_tags,
        "dynamic schedule metadata has an invalid dtype or shape");
  }
  TORCH_CHECK(rollback_voltage.has_value() == rollback_tracer.has_value(),
              "rollback voltage and tracer must be supplied together");
  if (rollback_voltage.has_value()) {
    TORCH_CHECK(
        (activation_mode == 2 || activation_mode == 3 ||
         activation_mode == 6 ||
         activation_mode == 4 || activation_mode == 7) &&
            rollback_voltage->is_cuda() &&
            rollback_tracer->is_cuda() &&
            rollback_voltage->scalar_type() == torch::kFloat16 &&
            rollback_tracer->scalar_type() == torch::kInt8 &&
            rollback_voltage->is_contiguous() &&
            rollback_tracer->is_contiguous() &&
            rollback_voltage->device() == p_frag.device() &&
            rollback_tracer->device() == p_frag.device() &&
            rollback_voltage->numel() == (int64_t)M * K &&
            rollback_tracer->numel() == (int64_t)M * K,
        "dynamic rollback requires contiguous CUDA FP16 voltage and "
        "INT8 tracer with rows*K elements");
  }

  const c10::cuda::CUDAGuard device_guard(p_frag.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(p_frag.get_device());
  auto output = torch::empty({M, N}, weight_scale.options());
  const uint32_t* positive =
      reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>());
  const uint32_t* negative =
      reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>());
  const uint32_t* weight = reinterpret_cast<const uint32_t*>(
      packed_weight.data_ptr<int32_t>());
  const float* scale = reinterpret_cast<const float*>(
      weight_scale.data_ptr<at::Half>());
  const float* bias_pointer =
      bias.has_value()
          ? reinterpret_cast<const float*>(bias->data_ptr<at::Half>())
          : nullptr;
  float* output_pointer =
      reinterpret_cast<float*>(output.data_ptr<at::Half>());
  const uint8_t* schedule_metadata =
      activation_mode == 7
          ? density_tags.data_ptr<uint8_t>()
          : reinterpret_cast<const uint8_t*>(density_tags.data_ptr<int32_t>());

  const auto launch = [&](auto sign, auto fixed_k_tiles, auto transpose) {
    launch_wna2_fused_linear_geometry<
        kW4Planes, kSparsityDense, 32, true,
        decltype(transpose)::value,
        (decltype(sign)::value == 2 || decltype(sign)::value == 4),
        decltype(fixed_k_tiles)::value, true, false,
        decltype(sign)::value>(
        positive, negative, weight, scale, bias_pointer, output_pointer,
        M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
        schedule_metadata,
        nullptr, nullptr, 0, bias.has_value(), stream,
        rollback_voltage.has_value()
            ? reinterpret_cast<float*>(
                  rollback_voltage->data_ptr<at::Half>())
            : nullptr,
        rollback_tracer.has_value()
            ? static_cast<void*>(rollback_tracer->data_ptr<int8_t>())
            : nullptr);
  };
  const auto launch_s121_fc2 = [&](auto columns) {
    constexpr int kColumns = decltype(columns)::value;
    launch_wna2_fused_linear_geometry<
        kW4Planes, kSparsityDense, 32, true, false, false, 6, true, false, 1,
        kColumns, true, false, false, false, false, false, true, 0,
        kS121Fc2PositiveAReuse>(
        positive, negative, weight, scale, bias_pointer, output_pointer,
        M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
        schedule_metadata, nullptr, nullptr, 0, bias.has_value(), stream);
  };
  const auto launch_tagged_binary_m16 = [&]() {
    launch_wna2_fused_linear_geometry<
        kW4Planes, kSparsityDense, 16, true, false, false, 6, true, false, 3>(
        positive, negative, weight, scale, bias_pointer, output_pointer,
        M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
        reinterpret_cast<const uint8_t*>(density_tags.data_ptr<int32_t>()),
        nullptr, nullptr, 0, bias.has_value(), stream,
        rollback_voltage.has_value()
            ? reinterpret_cast<float*>(
                  rollback_voltage->data_ptr<at::Half>())
            : nullptr,
        rollback_tracer.has_value()
            ? static_cast<void*>(rollback_tracer->data_ptr<int8_t>())
            : nullptr);
  };
  const auto launch_byte_tags_m16n128 = [&]() {
    launch_wna2_fused_linear_geometry<
        kW4Planes, kSparsityDense, 16, true, false, false, 6, true, false, 7,
        128>(
        positive, negative, weight, scale, bias_pointer, output_pointer,
        M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
        schedule_metadata, nullptr, nullptr, 0, bias.has_value(), stream,
        rollback_voltage.has_value()
            ? reinterpret_cast<float*>(
                  rollback_voltage->data_ptr<at::Half>())
            : nullptr,
        rollback_tracer.has_value()
            ? static_cast<void*>(rollback_tracer->data_ptr<int8_t>())
            : nullptr);
  };
  if (K == 3072 && activation_mode == 1) {
    const int s121_columns = s12_1_fc2_tile_columns();
    if (s121_columns == 64) {
      launch_s121_fc2(std::integral_constant<int, 64>{});
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return output;
    }
    if (s121_columns == 32) {
      launch_s121_fc2(std::integral_constant<int, 32>{});
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return output;
    }
  }
  if (K == 768) {
    if (N == 768) {
      if (activation_mode == 1)
        launch(std::integral_constant<int, 1>{},
               std::integral_constant<int, 2>{}, std::true_type{});
      else if (activation_mode == -1)
        launch(std::integral_constant<int, -1>{},
               std::integral_constant<int, 2>{}, std::true_type{});
      else
        launch(std::integral_constant<int, 2>{},
               std::integral_constant<int, 2>{}, std::true_type{});
    } else if (activation_mode == 1) {
      launch(std::integral_constant<int, 1>{},
             std::integral_constant<int, 2>{}, std::false_type{});
    } else if (activation_mode == -1) {
      launch(std::integral_constant<int, -1>{},
             std::integral_constant<int, 2>{}, std::false_type{});
    } else if (activation_mode == 3) {
      launch(std::integral_constant<int, 3>{},
             std::integral_constant<int, 2>{}, std::false_type{});
    } else {
      launch(std::integral_constant<int, 2>{},
             std::integral_constant<int, 2>{}, std::false_type{});
    }
  } else if (activation_mode == 1) {
    launch(std::integral_constant<int, 1>{},
           std::integral_constant<int, 6>{}, std::false_type{});
  } else if (activation_mode == -1) {
    launch(std::integral_constant<int, -1>{},
           std::integral_constant<int, 6>{}, std::false_type{});
  } else if (activation_mode == 3) {
    launch(std::integral_constant<int, 3>{},
           std::integral_constant<int, 6>{}, std::false_type{});
  } else if (activation_mode == 4) {
    launch(std::integral_constant<int, 4>{},
           std::integral_constant<int, 6>{}, std::false_type{});
  } else if (activation_mode == 6) {
    launch(std::integral_constant<int, 6>{},
           std::integral_constant<int, 6>{}, std::false_type{});
  } else if (activation_mode == 7) {
    if (rollback_voltage.has_value()) {
      if (s9_defer_state_commit_enabled()) {
        if (s9_lazy_retained_commit_enabled()) {
          launch_wna2_fused_linear_geometry<
              kW4Planes, kSparsityDense, 32, true, false, false, 6, true,
              false, 7, 64, true, true, true>(
              positive, negative, weight, scale, bias_pointer, output_pointer,
              M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
              schedule_metadata, nullptr, nullptr, 0, bias.has_value(), stream,
              reinterpret_cast<float*>(
                  rollback_voltage->data_ptr<at::Half>()),
              static_cast<void*>(rollback_tracer->data_ptr<int8_t>()));
        } else {
          launch_wna2_fused_linear_geometry<
              kW4Planes, kSparsityDense, 32, true, false, false, 6, true,
              false, 7, 64, true, true>(
              positive, negative, weight, scale, bias_pointer, output_pointer,
              M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
              schedule_metadata, nullptr, nullptr, 0, bias.has_value(), stream,
              reinterpret_cast<float*>(
                  rollback_voltage->data_ptr<at::Half>()),
              static_cast<void*>(rollback_tracer->data_ptr<int8_t>()));
        }
      } else {
        launch(std::integral_constant<int, 7>{},
               std::integral_constant<int, 6>{}, std::false_type{});
      }
    } else {
      // S9.2's state commit is batched outside FC2. Dispatch to the pure
      // M32xN64 W4A1 consumer specialization with all voltage/tracer and
      // retained-state code compiled out. Each K256 then switches among the
      // 00 skip, 01 positive, 10 negative, and 11 dual-plane paths.
      launch_wna2_fused_linear_geometry<
          kW4Planes, kSparsityDense, 32, true, false, false, 6, true,
          false, 7, 64, false>(
          positive, negative, weight, scale, bias_pointer, output_pointer,
          M, N, Npad, K, KW, activation_scale_f, nullptr, nullptr,
          schedule_metadata, nullptr, nullptr, 0, bias.has_value(), stream);
    }
  } else {
    launch(std::integral_constant<int, 2>{},
           std::integral_constant<int, 6>{}, std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

void s9_rollback_batched_cuda(
    std::vector<torch::Tensor> positive,
    std::vector<torch::Tensor> negative,
    std::vector<torch::Tensor> density_tags,
    std::vector<torch::Tensor> voltage,
    std::vector<torch::Tensor> tracer,
    int64_t rows, int64_t in_features, bool retained_only_commit) {
  const size_t layers = positive.size();
  TORCH_CHECK(layers > 0 && layers <= kS9MaxRollbackLayers,
              "S9 batched rollback requires 1..12 layers");
  TORCH_CHECK(negative.size() == layers && density_tags.size() == layers &&
                  voltage.size() == layers && tracer.size() == layers,
              "S9 batched rollback vectors must have equal lengths");
  TORCH_CHECK(rows == 197 && in_features == 3072,
              "S9 batched rollback currently requires rows=197, K=3072");

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int KW = static_cast<int>(round_up(K, BK_BITS)) / 32;
  const int k256_tiles = (K + 255) / 256;
  const auto device = positive[0].device();
  S9RollbackBatchParams params{};
  for (size_t layer = 0; layer < layers; ++layer) {
    TORCH_CHECK(
        positive[layer].is_cuda() && negative[layer].is_cuda() &&
            density_tags[layer].is_cuda() && voltage[layer].is_cuda() &&
            tracer[layer].is_cuda() &&
            positive[layer].device() == device &&
            negative[layer].device() == device &&
            density_tags[layer].device() == device &&
            voltage[layer].device() == device && tracer[layer].device() == device,
        "S9 batched rollback tensors must be CUDA tensors on one device");
    TORCH_CHECK(
        positive[layer].scalar_type() == torch::kInt32 &&
            negative[layer].scalar_type() == torch::kInt32 &&
            density_tags[layer].scalar_type() == torch::kUInt8 &&
            voltage[layer].scalar_type() == torch::kFloat16 &&
            tracer[layer].scalar_type() == torch::kInt8 &&
            positive[layer].is_contiguous() && negative[layer].is_contiguous() &&
            density_tags[layer].is_contiguous() && voltage[layer].is_contiguous() &&
            tracer[layer].is_contiguous(),
        "S9 batched rollback tensors have an invalid dtype or layout");
    TORCH_CHECK(
        positive[layer].numel() == (int64_t)Mpad * KW &&
            negative[layer].numel() == (int64_t)Mpad * KW &&
            density_tags[layer].numel() == (int64_t)(Mpad / 16) * k256_tiles &&
            voltage[layer].numel() == (int64_t)M * K &&
            tracer[layer].numel() == (int64_t)M * K,
        "S9 batched rollback tensor shape mismatch");
    params.positive[layer] = reinterpret_cast<const uint32_t*>(
        positive[layer].data_ptr<int32_t>());
    params.negative[layer] = reinterpret_cast<const uint32_t*>(
        negative[layer].data_ptr<int32_t>());
    params.tags[layer] = density_tags[layer].data_ptr<uint8_t>();
    params.voltage[layer] = reinterpret_cast<__half*>(
        voltage[layer].data_ptr<at::Half>());
    params.tracer[layer] = tracer[layer].data_ptr<int8_t>();
  }
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());
  dim3 grid(Mpad / 32, static_cast<unsigned int>(layers));
  s9_rollback_batch_kernel<<<grid, 256, 0, stream>>>(
      params, M, K, KW, k256_tiles, retained_only_commit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void s9_schedule_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags,
    torch::Tensor fine_flags, torch::Tensor density_tags,
    c10::optional<torch::Tensor> voltage, torch::Tensor tracer,
    int64_t rows, int64_t in_features, int64_t output_layout,
    int64_t heads, int64_t tokens, int64_t head_dim,
    int64_t binary_count) {
  TORCH_CHECK(rows > 0 && rows <= std::numeric_limits<int>::max(),
              "rows are outside the CUDA kernel range");
  TORCH_CHECK(in_features > 0 &&
                  in_features <= std::numeric_limits<int>::max(),
              "in_features are outside the CUDA kernel range");
  TORCH_CHECK(output_layout == 0 || output_layout == 1,
              "output_layout must be identity(0) or heads_to_channels(1)");
  TORCH_CHECK(binary_count > 0 && binary_count <= 4096,
              "binary_count must be in [1,4096]");
  TORCH_CHECK(p_frag.is_cuda() && n_frag.is_cuda() &&
                  p_frag.scalar_type() == torch::kInt32 &&
                  n_frag.scalar_type() == torch::kInt32 &&
                  p_frag.is_contiguous() && n_frag.is_contiguous() &&
                  p_frag.device() == n_frag.device(),
              "P/N fragments must be contiguous CUDA int32 on one device");
  const auto check_fine_flag = [&](const torch::Tensor& tensor,
                                   const char* name) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                    tensor.scalar_type() == torch::kUInt8 &&
                    tensor.device() == p_frag.device(),
                name, " must be contiguous CUDA uint8 on the P/N device");
  };
  check_fine_flag(positive_fine_flags, "positive_fine_flags");
  check_fine_flag(negative_fine_flags, "negative_fine_flags");
  check_fine_flag(fine_flags, "fine_flags");
  TORCH_CHECK(density_tags.is_cuda() && density_tags.is_contiguous() &&
                  density_tags.scalar_type() == torch::kInt32 &&
                  density_tags.device() == p_frag.device(),
              "density_tags must be contiguous CUDA int32 on the P/N device");
  TORCH_CHECK(tracer.is_cuda() && tracer.is_contiguous() &&
                  tracer.scalar_type() == torch::kInt8 &&
                  tracer.device() == p_frag.device() &&
                  tracer.numel() == rows * in_features,
              "tracer must be contiguous CUDA int8 with rows*in_features elements");
  if (voltage.has_value()) {
    TORCH_CHECK(voltage->is_cuda() && voltage->is_contiguous() &&
                    voltage->scalar_type() == torch::kFloat16 &&
                    voltage->device() == p_frag.device() &&
                    voltage->numel() == rows * in_features,
                "voltage must be contiguous CUDA float16 with rows*in_features elements");
  }
  if (output_layout == 1) {
    TORCH_CHECK(heads > 0 && tokens > 0 && head_dim > 0 &&
                    heads * head_dim == in_features &&
                    rows % tokens == 0,
                "heads_to_channels dimensions do not match rows/in_features");
  }

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Kpad = static_cast<int>(round_up(K, BK_BITS));
  const int KW = Kpad / 32;
  const int storage_m16_tiles = Mpad / 16;
  const int storage_k256_tiles = Kpad / 256;
  const int logical_k256_tiles = (K + 255) / 256;
  TORCH_CHECK(p_frag.numel() == (int64_t)Mpad * KW &&
                  n_frag.numel() == (int64_t)Mpad * KW,
              "P/N storage is inconsistent with rows/in_features");
  TORCH_CHECK(positive_fine_flags.numel() ==
                      (int64_t)storage_m16_tiles * storage_k256_tiles &&
                  negative_fine_flags.numel() ==
                      positive_fine_flags.numel() &&
                  fine_flags.numel() == positive_fine_flags.numel(),
              "fine flag storage is inconsistent with rows/in_features");
  TORCH_CHECK(density_tags.numel() == storage_m16_tiles,
              "density_tags must have one int32 word per padded M16 tile");

  const c10::cuda::CUDAGuard device_guard(p_frag.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_frag.get_device());
  s9_density_schedule_kernel<<<storage_m16_tiles, 128, 0, stream>>>(
      reinterpret_cast<uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(n_frag.data_ptr<int32_t>()),
      positive_fine_flags.data_ptr<uint8_t>(),
      negative_fine_flags.data_ptr<uint8_t>(), fine_flags.data_ptr<uint8_t>(),
      reinterpret_cast<uint32_t*>(density_tags.data_ptr<int32_t>()),
      voltage.has_value()
          ? reinterpret_cast<__half*>(voltage->data_ptr<at::Half>())
          : nullptr,
      tracer.data_ptr<int8_t>(), M, K, KW, logical_k256_tiles,
      storage_k256_tiles, static_cast<int>(output_layout),
      static_cast<int>(heads), static_cast<int>(tokens),
      static_cast<int>(head_dim), static_cast<int>(binary_count));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_stbif_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor voltage,
    torch::Tensor tracer, torch::Tensor output_positive,
    torch::Tensor output_negative, double threshold, bool initialize_state,
    c10::optional<torch::Tensor> s8_segment_counts,
    c10::optional<torch::Tensor> s8_segment_entries,
    c10::optional<torch::Tensor> s8_row_headers,
    c10::optional<torch::Tensor> s8_row_entries,
    c10::optional<torch::Tensor> s83_row_headers,
    c10::optional<torch::Tensor> s83_row_k_indices,
    c10::optional<torch::Tensor> s83_row_masks,
    c10::optional<torch::Tensor> s81_k64_flags,
    c10::optional<torch::Tensor> s81_int4_fragments,
    c10::optional<torch::Tensor> s9_block_state,
    c10::optional<torch::Tensor> s9_density_tags,
    c10::optional<torch::Tensor> s9_previous_density_tags) {
  TORCH_CHECK(rows > 0 &&
                  rows <= std::numeric_limits<int>::max() - (BM - 1LL),
              "rows are outside the CUDA kernel range");
  constexpr int64_t kMaxSafeK =
      std::numeric_limits<int>::max() / (1LL << (kW4Planes - 1));
  TORCH_CHECK(in_features > 0 && in_features <= kMaxSafeK,
              "in_features is outside the CUDA kernel range");
  TORCH_CHECK(out_features > 0 &&
                  out_features <= std::numeric_limits<int>::max() - 511LL,
              "out_features is outside the CUDA kernel range");
  TORCH_CHECK(out_features % BK_BITS == 0,
              "the fused W4/ST-BIF path requires out_features divisible by 512");

  const float activation_scale_f = static_cast<float>(activation_scale);
  const float threshold_f = static_cast<float>(threshold);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative, and representable "
              "as float32");
  TORCH_CHECK(std::isfinite(threshold) && threshold > 0.0 &&
                  std::isfinite(threshold_f) && threshold_f > 0.0f,
              "threshold must be finite, positive, and representable as float32");

  TORCH_CHECK(p_frag.is_cuda() && n_frag.is_cuda() &&
                  p_frag.scalar_type() == torch::kInt32 &&
                  n_frag.scalar_type() == torch::kInt32 &&
                  p_frag.is_contiguous() && n_frag.is_contiguous(),
              "P/N fragments must be contiguous CUDA int32 tensors");
  TORCH_CHECK(p_frag.device() == n_frag.device(),
              "P/N fragments must share a CUDA device");
  TORCH_CHECK(packed_weight.is_cuda() &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  packed_weight.is_contiguous() && packed_weight.dim() == 2 &&
                  packed_weight.size(0) == kW4Planes,
              "packed_weight must contain four contiguous CUDA int32 planes");
  const bool fp16_transpose = voltage.scalar_type() == torch::kFloat16;
  TORCH_CHECK(
      voltage.is_cuda() && voltage.is_contiguous() &&
          (voltage.scalar_type() == torch::kFloat32 || fp16_transpose),
      "voltage must be a contiguous CUDA float32 or float16 tensor");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() ==
              (fp16_transpose ? torch::kFloat16 : torch::kFloat32),
      "weight_scale must match the fused FC1 state precision");
  TORCH_CHECK(tracer.is_cuda() && tracer.is_contiguous() &&
                  (tracer.scalar_type() == torch::kFloat32 ||
                   tracer.scalar_type() == torch::kInt8),
              "tracer must be a contiguous CUDA float32 or int8 tensor");
  TORCH_CHECK(!fp16_transpose || tracer.scalar_type() == torch::kInt8,
              "the float16 FC1 path requires an int8 tracer");
  TORCH_CHECK(output_positive.is_cuda() && output_negative.is_cuda() &&
                  output_positive.scalar_type() == torch::kInt32 &&
                  output_negative.scalar_type() == torch::kInt32 &&
                  output_positive.is_contiguous() &&
                  output_negative.is_contiguous(),
              "output P/N fragments must be contiguous CUDA int32 tensors");
  TORCH_CHECK(
      s8_segment_counts.has_value() == s8_segment_entries.has_value(),
      "S8 segment counts and entries must be supplied together");
  TORCH_CHECK(
      s8_row_headers.has_value() == s8_row_entries.has_value(),
      "S8 row-slab headers and entries must be supplied together");
  TORCH_CHECK(
      s83_row_headers.has_value() == s83_row_k_indices.has_value() &&
          s83_row_headers.has_value() == s83_row_masks.has_value(),
      "S8.3 headers, K indices, and masks must be supplied together");
  TORCH_CHECK(
      s81_k64_flags.has_value() == s81_int4_fragments.has_value(),
      "S8.1 K64 bitmap and INT4 fragments must be supplied together");
  TORCH_CHECK(
      s9_block_state.has_value() == s9_density_tags.has_value(),
      "S9 block state and density tags must be supplied together");
  TORCH_CHECK(
      s9_density_tags.has_value() == s9_previous_density_tags.has_value(),
      "S9 current and previous density tags must be supplied together");
  const bool s8_segment_pack = s8_segment_counts.has_value();
  const bool s8_row_slab_pack = s8_row_headers.has_value();
  const bool s83_row_slab_pack = s83_row_headers.has_value();
  TORCH_CHECK(
      static_cast<int>(s8_segment_pack) +
              static_cast<int>(s8_row_slab_pack) +
              static_cast<int>(s83_row_slab_pack) +
              static_cast<int>(s81_k64_flags.has_value()) <=
          1,
      "S8 segments, S8 row-slab, S8.3 M32 row-slab, and S8.1 K64 flags "
      "are mutually exclusive");
  if (s8_segment_pack) {
    TORCH_CHECK(
        fp16_transpose &&
            s8_segment_counts->is_cuda() &&
            s8_segment_entries->is_cuda() &&
            s8_segment_counts->scalar_type() == torch::kInt32 &&
            s8_segment_entries->scalar_type() == torch::kInt32 &&
            s8_segment_counts->is_contiguous() &&
            s8_segment_entries->is_contiguous(),
        "S8 segment outputs require contiguous CUDA int32 tensors and FP16 "
        "FC1 state");
  }
  if (s8_row_slab_pack) {
    TORCH_CHECK(
        fp16_transpose && s8_row_headers->is_cuda() &&
            s8_row_entries->is_cuda() &&
            s8_row_headers->scalar_type() == torch::kInt32 &&
            s8_row_entries->scalar_type() == torch::kInt32 &&
            s8_row_headers->is_contiguous() &&
            s8_row_entries->is_contiguous(),
        "S8 row-slab outputs require contiguous CUDA int32 tensors and FP16 "
        "FC1 state");
  }
  if (s83_row_slab_pack) {
    TORCH_CHECK(
        fp16_transpose && s83_row_headers->is_cuda() &&
            s83_row_k_indices->is_cuda() && s83_row_masks->is_cuda() &&
            s83_row_headers->scalar_type() == torch::kInt32 &&
            s83_row_k_indices->scalar_type() == torch::kInt16 &&
            s83_row_masks->scalar_type() == torch::kInt64 &&
            s83_row_headers->is_contiguous() &&
            s83_row_k_indices->is_contiguous() &&
            s83_row_masks->is_contiguous(),
        "S8.3 outputs require contiguous CUDA int32 headers, int16 K "
        "indices, int64 masks, and FP16 FC1 state");
  }
  if (s81_k64_flags.has_value()) {
    TORCH_CHECK(
        fp16_transpose && s81_k64_flags->is_cuda() &&
            s81_k64_flags->scalar_type() == torch::kUInt8 &&
            s81_k64_flags->is_contiguous() &&
            s81_int4_fragments->is_cuda() &&
            s81_int4_fragments->scalar_type() == torch::kInt32 &&
            s81_int4_fragments->is_contiguous(),
        "S8.1 requires contiguous CUDA uint8 bitmap, int32 INT4 fragments, "
        "and FP16 FC1 state");
  }
  if (s9_block_state.has_value()) {
    TORCH_CHECK(
        fp16_transpose && s9_block_state->is_cuda() &&
            s9_density_tags->is_cuda() &&
            s9_previous_density_tags->is_cuda() &&
            s9_block_state->scalar_type() == torch::kInt32 &&
            s9_density_tags->scalar_type() == torch::kUInt8 &&
            s9_previous_density_tags->scalar_type() == torch::kUInt8 &&
            s9_block_state->is_contiguous() &&
            s9_density_tags->is_contiguous() &&
            s9_previous_density_tags->is_contiguous(),
        "S9 FC1 scheduling requires contiguous CUDA int32 state, uint8 tags, and "
        "FP16 FC1 state");
  }

  const auto device = p_frag.device();
  for (const auto& tensor :
       {packed_weight, weight_scale, voltage, tracer, output_positive,
        output_negative}) {
    TORCH_CHECK(tensor.device() == device,
                "all operands, state, and outputs must share a CUDA device");
  }
  TORCH_CHECK(weight_scale.numel() == out_features,
              "weight_scale element count does not match out_features");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() ==
                (fp16_transpose ? torch::kFloat16 : torch::kFloat32),
        "bias must match the fused FC1 state precision");
    TORCH_CHECK(bias->numel() == out_features && bias->device() == device,
                "bias shape or device does not match the fused linear");
  }

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int N = static_cast<int>(out_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Kpad = static_cast<int>(round_up(K, BK_BITS));
  const int KW = Kpad / 32;
  TORCH_CHECK(p_frag.numel() == (int64_t)Mpad * KW &&
                  n_frag.numel() == (int64_t)Mpad * KW,
              "P/N fragment storage is inconsistent with rows/in_features");
  TORCH_CHECK(packed_weight.size(1) == (int64_t)N * KW,
              "packed weight storage is inconsistent with in/out_features");
  TORCH_CHECK(voltage.numel() == (int64_t)M * N &&
                  tracer.numel() == (int64_t)M * N,
              "ST-BIF state shape is inconsistent with rows/out_features");
  const int64_t output_words = (int64_t)Mpad * (N / 32);
  TORCH_CHECK(output_positive.numel() == output_words &&
                  output_negative.numel() == output_words,
              "output P/N storage is inconsistent with rows/out_features");
  if (s8_segment_pack) {
    const int64_t groups = (M + 7) / 8;
    const int64_t segments = N / 32;
    TORCH_CHECK(
        s8_segment_counts->device() == device &&
            s8_segment_entries->device() == device &&
            s8_segment_counts->numel() == groups * segments &&
            s8_segment_entries->numel() == groups * segments * 32,
        "S8 segment output storage is inconsistent with rows/out_features");
  }
  if (s8_row_slab_pack) {
    const int64_t groups = (M + 7) / 8;
    TORCH_CHECK(
        s8_row_headers->device() == device &&
            s8_row_entries->device() == device &&
            s8_row_headers->numel() == groups &&
            s8_row_entries->numel() == groups * N,
        "S8 row-slab storage is inconsistent with rows/out_features");
  }
  if (s83_row_slab_pack) {
    const int64_t groups = (M + 31) / 32;
    TORCH_CHECK(
        s83_row_headers->device() == device &&
            s83_row_k_indices->device() == device &&
            s83_row_masks->device() == device &&
            s83_row_headers->numel() == groups &&
            s83_row_k_indices->numel() == groups * N &&
            s83_row_masks->numel() == groups * N,
        "S8.3 row-slab storage is inconsistent with rows/out_features");
  }
  if (s81_k64_flags.has_value()) {
    TORCH_CHECK(
        s81_k64_flags->device() == device &&
            s81_int4_fragments->device() == device &&
            s81_k64_flags->numel() == (int64_t)(Mpad / 16) * (N / 64),
        "S8.1 K64 flag storage is inconsistent with rows/out_features");
    TORCH_CHECK(
        s81_int4_fragments->dim() == 4 &&
            s81_int4_fragments->size(0) == Mpad / 16 &&
            s81_int4_fragments->size(1) == N / 64 &&
            s81_int4_fragments->size(2) == 32 &&
            s81_int4_fragments->size(3) == 4,
        "S8.1 INT4 fragments must have shape [Mpad/16,N/64,32,4]");
  }
  if (s9_block_state.has_value()) {
    const int64_t m16_tiles = Mpad / 16;
    const int64_t k256_tiles = N / 256;
    TORCH_CHECK(
        s9_block_state->device() == device &&
            s9_density_tags->device() == device &&
            s9_previous_density_tags->device() == device &&
            s9_block_state->numel() == m16_tiles * k256_tiles &&
            s9_density_tags->numel() == m16_tiles * k256_tiles &&
            s9_previous_density_tags->numel() == m16_tiles * k256_tiles,
        "S9 FC1 scheduling workspace has an invalid shape or device");
  }

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_frag.get_device());
  const float threshold_argument =
      fp16_transpose ? static_cast<float>(1.0 / threshold) : threshold_f;
  TORCH_CHECK(std::isfinite(threshold_argument) &&
                  threshold_argument > 0.0f,
              "inverse threshold must be finite and positive");
  const float* weight_scale_pointer =
      fp16_transpose
          ? reinterpret_cast<const float*>(
                weight_scale.data_ptr<at::Half>())
          : weight_scale.data_ptr<float>();
  const float* bias_pointer =
      !bias.has_value()
          ? nullptr
          : (fp16_transpose
                 ? reinterpret_cast<const float*>(
                       bias->data_ptr<at::Half>())
                 : bias->data_ptr<float>());
  float* voltage_pointer =
      fp16_transpose
          ? reinterpret_cast<float*>(voltage.data_ptr<at::Half>())
          : voltage.data_ptr<float>();
  launch_w4a2_stbif_pack(
      reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      weight_scale_pointer, bias_pointer, voltage_pointer,
      tracer.scalar_type() == torch::kInt8
          ? static_cast<void*>(tracer.data_ptr<int8_t>())
          : static_cast<void*>(tracer.data_ptr<float>()),
      tracer.scalar_type() == torch::kInt8,
      reinterpret_cast<uint32_t*>(output_positive.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(output_negative.data_ptr<int32_t>()),
      s8_segment_pack ? s8_segment_counts->data_ptr<int32_t>() : nullptr,
      s8_segment_pack
          ? reinterpret_cast<uint32_t*>(
                s8_segment_entries->data_ptr<int32_t>())
          : nullptr,
      s8_row_slab_pack
          ? reinterpret_cast<uint32_t*>(
                s8_row_headers->data_ptr<int32_t>())
          : nullptr,
      s8_row_slab_pack
          ? reinterpret_cast<uint32_t*>(
                s8_row_entries->data_ptr<int32_t>())
          : nullptr,
      s83_row_slab_pack
          ? reinterpret_cast<uint32_t*>(
                s83_row_headers->data_ptr<int32_t>())
          : nullptr,
      s83_row_slab_pack ? s83_row_k_indices->data_ptr<int16_t>() : nullptr,
      s83_row_slab_pack
          ? reinterpret_cast<uint64_t*>(
                s83_row_masks->data_ptr<int64_t>())
          : nullptr,
      s81_k64_flags.has_value()
          ? s81_k64_flags->data_ptr<uint8_t>()
          : nullptr,
      s81_int4_fragments.has_value()
          ? reinterpret_cast<uint32_t*>(
                s81_int4_fragments->data_ptr<int32_t>())
          : nullptr,
      s9_block_state.has_value()
          ? reinterpret_cast<uint32_t*>(
                s9_block_state->data_ptr<int32_t>())
          : nullptr,
      s9_density_tags.has_value()
          ? s9_density_tags->data_ptr<uint8_t>()
          : nullptr,
      s9_previous_density_tags.has_value()
          ? s9_previous_density_tags->data_ptr<uint8_t>()
          : nullptr,
      M, N, K, KW, activation_scale_f, threshold_argument,
      bias.has_value(), initialize_state, fp16_transpose, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s81_k256_legacy_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features,
    torch::Tensor k64_flags, torch::Tensor output) {
  TORCH_CHECK(rows == 197 && in_features == 3072,
              "S8.1 FC2 currently requires rows=197 and in_features=3072");
  TORCH_CHECK(out_features > 0 &&
                  out_features <= std::numeric_limits<int>::max() - 63LL,
              "S8.1 out_features are outside the CUDA kernel range");
  const float activation_scale_f = static_cast<float>(activation_scale);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative, and representable "
              "as float32");
  TORCH_CHECK(
      p_frag.is_cuda() && n_frag.is_cuda() &&
          p_frag.scalar_type() == torch::kInt32 &&
          n_frag.scalar_type() == torch::kInt32 &&
          p_frag.is_contiguous() && n_frag.is_contiguous() &&
          p_frag.device() == n_frag.device(),
      "S8.1 P/N fragments must be contiguous CUDA int32 tensors on one device");
  TORCH_CHECK(
      packed_weight.is_cuda() &&
          packed_weight.scalar_type() == torch::kInt32 &&
          packed_weight.is_contiguous() && packed_weight.dim() == 2 &&
          packed_weight.size(0) == kW4Planes &&
          packed_weight.device() == p_frag.device(),
      "S8.1 packed_weight must be the contiguous four-plane S7.2 W4 layout");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features &&
          weight_scale.device() == p_frag.device(),
      "S8.1 weight_scale must be contiguous CUDA float16 [out_features]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features &&
            bias->device() == p_frag.device(),
        "S8.1 bias must be contiguous CUDA float16 [out_features]");
  }
  TORCH_CHECK(
      k64_flags.is_cuda() &&
          k64_flags.scalar_type() == torch::kUInt8 &&
          k64_flags.is_contiguous() &&
          k64_flags.device() == p_frag.device(),
      "S8.1 K64 flags must be a contiguous CUDA uint8 tensor");
  TORCH_CHECK(
      output.is_cuda() && output.scalar_type() == torch::kFloat16 &&
          output.is_contiguous() && output.device() == p_frag.device() &&
          output.numel() == rows * out_features,
      "S8.1 output must be contiguous CUDA float16 [rows,out_features]");

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int N = static_cast<int>(out_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Npad = static_cast<int>(round_up(N, 64));
  const int KW = K / 32;
  TORCH_CHECK(
      p_frag.numel() == (int64_t)Mpad * KW &&
          n_frag.numel() == (int64_t)Mpad * KW,
      "S8.1 P/N storage is inconsistent with rows/in_features");
  TORCH_CHECK(
      packed_weight.size(1) == (int64_t)Npad * KW,
      "S8.1 W4 storage is inconsistent with in/out_features");
  TORCH_CHECK(
      k64_flags.numel() == (int64_t)(Mpad / 16) * (K / 64),
      "S8.1 K64 flag storage is inconsistent with rows/in_features");

  const c10::cuda::CUDAGuard device_guard(p_frag.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_frag.get_device());
  launch_wna2_fused_linear_geometry<
      kW4Planes, kSparsityDense, 32, true, false, true, 6, true, true>(
      reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const float*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const float*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<float*>(output.data_ptr<at::Half>()), M, N, Npad, K,
      KW, activation_scale_f, nullptr, nullptr, k64_flags.data_ptr<uint8_t>(),
      nullptr, nullptr, 0, bias.has_value(), stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_endpoint_stbif_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor residual,
    torch::Tensor residual_output, torch::Tensor scale_over_threshold,
    torch::Tensor endpoint_bias, torch::Tensor cumulative_input,
    torch::Tensor tracer, torch::Tensor output_positive,
    torch::Tensor output_negative, int64_t qmin, int64_t qmax,
    bool initialize_state) {
  TORCH_CHECK(rows > 0 && rows <= std::numeric_limits<int>::max() - 127LL,
              "S7.5.3 rows are outside the CUDA kernel range");
  TORCH_CHECK(in_features == 768 || in_features == 3072,
              "S7.5.3 endpoint fusion requires K=768 or K=3072");
  TORCH_CHECK(out_features == 768,
              "S7.5.3 endpoint fusion currently requires N=768");
  TORCH_CHECK(qmin >= -128 && qmax <= 127 && qmin <= 0 && qmax >= 0 &&
                  qmin <= qmax,
              "S7.5.3 endpoint tracer bounds must fit int8 and straddle zero");
  const float activation_scale_f = static_cast<float>(activation_scale);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative float32");

  TORCH_CHECK(p_frag.is_cuda() && n_frag.is_cuda() &&
                  p_frag.scalar_type() == torch::kInt32 &&
                  n_frag.scalar_type() == torch::kInt32 &&
                  p_frag.is_contiguous() && n_frag.is_contiguous() &&
                  p_frag.device() == n_frag.device(),
              "S7.5.3 P/N fragments must be contiguous CUDA int32");
  const auto device = p_frag.device();
  TORCH_CHECK(packed_weight.is_cuda() &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  packed_weight.is_contiguous() && packed_weight.dim() == 2 &&
                  packed_weight.size(0) == kW4Planes &&
                  packed_weight.device() == device,
              "S7.5.3 packed weight must contain four CUDA int32 planes");
  TORCH_CHECK(weight_scale.is_cuda() && weight_scale.is_contiguous() &&
                  weight_scale.scalar_type() == torch::kFloat16 &&
                  weight_scale.numel() == out_features &&
                  weight_scale.device() == device,
              "S7.5.3 weight_scale must be contiguous CUDA float16 [N]");
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kFloat16 &&
                    bias->numel() == out_features && bias->device() == device,
                "S7.5.3 bias must be contiguous CUDA float16 [N]");
  }

  const int64_t state_elements = rows * out_features;
  for (const auto& item :
       {std::pair<const char*, torch::Tensor>("residual", residual),
        std::pair<const char*, torch::Tensor>("residual_output",
                                              residual_output),
        std::pair<const char*, torch::Tensor>("cumulative_input",
                                              cumulative_input)}) {
    TORCH_CHECK(item.second.is_cuda() && item.second.is_contiguous() &&
                    item.second.scalar_type() == torch::kFloat16 &&
                    item.second.device() == device &&
                    item.second.numel() == state_elements,
                item.first,
                " must be contiguous CUDA float16 with rows*N elements");
  }
  for (const auto& item :
       {std::pair<const char*, torch::Tensor>("scale_over_threshold",
                                              scale_over_threshold),
        std::pair<const char*, torch::Tensor>("endpoint_bias",
                                              endpoint_bias)}) {
    TORCH_CHECK(item.second.is_cuda() && item.second.is_contiguous() &&
                    item.second.scalar_type() == torch::kFloat16 &&
                    item.second.device() == device &&
                    item.second.numel() == out_features,
                item.first, " must be contiguous CUDA float16 [N]");
  }
  TORCH_CHECK(tracer.is_cuda() && tracer.is_contiguous() &&
                  tracer.scalar_type() == torch::kInt8 &&
                  tracer.device() == device &&
                  tracer.numel() == state_elements,
              "S7.5.3 tracer must be contiguous CUDA int8 [rows,N]");
  for (const auto& item :
       {std::pair<const char*, torch::Tensor>("output_positive",
                                              output_positive),
        std::pair<const char*, torch::Tensor>("output_negative",
                                              output_negative)}) {
    TORCH_CHECK(item.second.is_cuda() && item.second.is_contiguous() &&
                    item.second.scalar_type() == torch::kInt32 &&
                    item.second.device() == device,
                item.first, " must be contiguous CUDA int32");
  }

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int N = static_cast<int>(out_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Kpad = static_cast<int>(round_up(K, BK_BITS));
  const int Npad = static_cast<int>(round_up(N, 64));
  const int packed_n = static_cast<int>(round_up(N, BK_BITS));
  const int KW = Kpad / 32;
  TORCH_CHECK(p_frag.numel() == static_cast<int64_t>(Mpad) * KW &&
                  n_frag.numel() == static_cast<int64_t>(Mpad) * KW,
              "S7.5.3 P/N storage is inconsistent with M/K");
  TORCH_CHECK(packed_weight.size(1) == static_cast<int64_t>(Npad) * KW,
              "S7.5.3 W4 storage is inconsistent with K/N");
  const int64_t output_words =
      static_cast<int64_t>(Mpad) * (packed_n / 32);
  TORCH_CHECK(output_positive.numel() == output_words &&
                  output_negative.numel() == output_words,
              "S7.5.3 output P/N storage is inconsistent with M/N");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_frag.get_device());
  launch_w4a2_endpoint_stbif(
      reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const float*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const float*>(bias->data_ptr<at::Half>())
          : nullptr,
      M, N, K, KW, activation_scale_f,
      reinterpret_cast<const __half*>(residual.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(residual_output.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(
          scale_over_threshold.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(endpoint_bias.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(cumulative_input.data_ptr<at::Half>()),
      tracer.data_ptr<int8_t>(),
      reinterpret_cast<uint32_t*>(output_positive.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(output_negative.data_ptr<int32_t>()),
      static_cast<int>(qmin), static_cast<int>(qmax), bias.has_value(),
      initialize_state, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_qkv_stbif_s103_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor voltage,
    torch::Tensor tracer, torch::Tensor codes, torch::Tensor cumulative,
    int64_t batch, int64_t heads, int64_t tokens, int64_t head_dim,
    double q_threshold, double k_threshold, double v_threshold, int64_t q_max,
    int64_t k_max, int64_t v_max, int64_t q_min, int64_t k_min,
    int64_t v_min, double q_prefire, double k_prefire, double v_prefire,
    bool initialize_state, bool emit_aux, bool s10_qkv_tail,
    c10::optional<torch::Tensor> cumulative_qk_s4,
    c10::optional<torch::Tensor> cumulative_v_s4_t) {
  TORCH_CHECK(batch == 1,
              "the fused W4 QKV prototype currently requires batch=1");
  TORCH_CHECK(head_dim == 64,
              "the fused W4 QKV prototype currently requires head_dim=64");
  TORCH_CHECK(tokens > 0 && rows == tokens,
              "rows must equal the positive QKV token count");
  TORCH_CHECK(heads > 0 &&
                  heads <= std::numeric_limits<int>::max() / (3 * 64),
              "heads are outside the fused QKV kernel range");
  TORCH_CHECK(out_features == 3 * heads * head_dim,
              "out_features must equal 3*heads*head_dim");
  TORCH_CHECK(rows <= std::numeric_limits<int>::max() - (BM - 1LL),
              "rows are outside the CUDA kernel range");
  constexpr int64_t kMaxSafeK =
      std::numeric_limits<int>::max() / (1LL << (kW4Planes - 1));
  TORCH_CHECK(in_features > 0 && in_features <= kMaxSafeK,
              "in_features is outside the CUDA kernel range");

  const float activation_scale_f = static_cast<float>(activation_scale);
  const float q_threshold_f = static_cast<float>(q_threshold);
  const float k_threshold_f = static_cast<float>(k_threshold);
  const float v_threshold_f = static_cast<float>(v_threshold);
  TORCH_CHECK(std::isfinite(activation_scale) && activation_scale >= 0.0 &&
                  std::isfinite(activation_scale_f),
              "activation_scale must be finite, nonnegative, and representable "
              "as float32");
  TORCH_CHECK(std::isfinite(q_threshold) && q_threshold > 0.0 &&
                  std::isfinite(q_threshold_f) && q_threshold_f > 0.0f &&
                  std::isfinite(k_threshold) && k_threshold > 0.0 &&
                  std::isfinite(k_threshold_f) && k_threshold_f > 0.0f &&
                  std::isfinite(v_threshold) && v_threshold > 0.0 &&
                  std::isfinite(v_threshold_f) && v_threshold_f > 0.0f,
              "Q/K/V thresholds must be finite positive float32 values");
  TORCH_CHECK(std::isfinite(q_prefire) && std::isfinite(k_prefire) &&
                  std::isfinite(v_prefire),
              "Q/K/V prefire values must be finite");
  const float q_initial = static_cast<float>(0.5 + q_prefire);
  const float k_initial = static_cast<float>(0.5 + k_prefire);
  const float v_initial = static_cast<float>(0.5 + v_prefire);
  TORCH_CHECK(std::isfinite(q_initial) && std::isfinite(k_initial) &&
                  std::isfinite(v_initial),
              "Q/K/V initial voltage must be representable as float32");
  for (const int64_t bound : {q_max, k_max, v_max, q_min, k_min, v_min}) {
    TORCH_CHECK(bound >= -128 && bound <= 127,
                "Q/K/V tracer bounds must fit int8");
  }
  TORCH_CHECK(q_min <= q_max && k_min <= k_max && v_min <= v_max,
              "Q/K/V tracer minima must not exceed maxima");
  TORCH_CHECK(p_frag.is_cuda() && n_frag.is_cuda() &&
                  p_frag.scalar_type() == torch::kInt32 &&
                  n_frag.scalar_type() == torch::kInt32 &&
                  p_frag.is_contiguous() && n_frag.is_contiguous(),
              "P/N fragments must be contiguous CUDA int32 tensors");
  TORCH_CHECK(p_frag.device() == n_frag.device(),
              "P/N fragments must share a CUDA device");
  TORCH_CHECK(packed_weight.is_cuda() &&
                  packed_weight.scalar_type() == torch::kInt32 &&
                  packed_weight.is_contiguous() && packed_weight.dim() == 2 &&
                  packed_weight.size(0) == kW4Planes,
              "packed_weight must contain four contiguous CUDA int32 planes");
  const bool fp16_s75 = weight_scale.scalar_type() == torch::kFloat16;
  const bool produce_s4 =
      cumulative_qk_s4.has_value() || cumulative_v_s4_t.has_value();
  TORCH_CHECK(cumulative_qk_s4.has_value() == cumulative_v_s4_t.has_value(),
              "S10.3 requires both packed Q/K and transposed V tensors");
  if (produce_s4) {
    for (const int64_t bound : {q_max, k_max, v_max, q_min, k_min, v_min}) {
      TORCH_CHECK(bound >= -8 && bound <= 7,
                  "S10.3 Q/K/V tracer bounds must fit signed INT4 [-8,7]");
    }
    TORCH_CHECK(s10_qkv_tail && fp16_s75 && !emit_aux,
                "S10.3 packed QKV output requires the aux-elided FP16 S10 "
                "QKV tail");
    TORCH_CHECK(tokens == 197 || tokens == 1601 || tokens == 3061,
                "S10.3 packed QKV producer requires ViT-B token count "
                "197, 1601, or 3061");
  }
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          (weight_scale.scalar_type() == torch::kFloat32 || fp16_s75),
      "weight_scale must be contiguous CUDA float32 or float16");
  TORCH_CHECK(
      voltage.is_cuda() && voltage.is_contiguous() &&
          voltage.scalar_type() == weight_scale.scalar_type(),
      "voltage must be contiguous CUDA and match weight_scale dtype");
  for (const auto& item :
       {std::pair<const char*, torch::Tensor>("tracer", tracer),
        std::pair<const char*, torch::Tensor>("codes", codes),
        std::pair<const char*, torch::Tensor>("cumulative", cumulative)}) {
    TORCH_CHECK(item.second.is_cuda() &&
                    item.second.scalar_type() == torch::kInt8 &&
                    item.second.is_contiguous(),
                item.first, " must be a contiguous CUDA int8 tensor");
  }

  const auto device = p_frag.device();
  for (const auto& tensor :
       {packed_weight, weight_scale, voltage, tracer, codes, cumulative}) {
    TORCH_CHECK(tensor.device() == device,
                "all operands, state, and outputs must share a CUDA device");
  }
  TORCH_CHECK(weight_scale.numel() == out_features,
              "weight_scale element count does not match out_features");
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == weight_scale.scalar_type(),
                "bias must be contiguous CUDA and match weight_scale dtype");
    TORCH_CHECK(bias->numel() == out_features && bias->device() == device,
                "bias shape or device does not match the fused QKV linear");
  }

  const int64_t padded_tokens = round_up(tokens, 16);
  const int64_t attention_k_padded = round_up(tokens, 64);
  TORCH_CHECK(
      voltage.sizes() ==
          torch::IntArrayRef({3, heads, tokens, head_dim}) &&
          tracer.sizes() == voltage.sizes() && codes.sizes() == voltage.sizes(),
      "QKV state/codes must have shape [3,H,N,64] for batch=1");
  TORCH_CHECK(
      cumulative.sizes() ==
          torch::IntArrayRef({3, heads, padded_tokens, head_dim}),
      "cumulative must have shape [3,H,round_up(N,16),64]");
  if (produce_s4) {
    for (const auto& item :
         {std::pair<const char*, torch::Tensor>("cumulative_qk_s4",
                                                *cumulative_qk_s4),
          std::pair<const char*, torch::Tensor>("cumulative_v_s4_t",
                                                *cumulative_v_s4_t)}) {
      TORCH_CHECK(item.second.is_cuda() && item.second.is_contiguous() &&
                      item.second.scalar_type() == torch::kUInt8 &&
                      item.second.device() == device,
                  item.first, " must be a contiguous CUDA uint8 tensor");
    }
    TORCH_CHECK(
        cumulative_qk_s4->sizes() ==
            torch::IntArrayRef({2, heads, padded_tokens, head_dim / 2}),
        "cumulative_qk_s4 must have shape [2,H,round_up(N,16),32]");
    TORCH_CHECK(
        cumulative_v_s4_t->sizes() ==
            torch::IntArrayRef({heads, head_dim, attention_k_padded / 2}),
        "cumulative_v_s4_t must have shape [H,64,round_up(N,64)/2] "
        "in m16n8k64 fragment-major layout");
  }
  if (s10_qkv_tail && fp16_s75 && !emit_aux) {
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(voltage.data_ptr()) % alignof(uint64_t) ==
            0,
        "S10 QKV voltage must be 8-byte aligned for vector load/store");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(cumulative.data_ptr()) % alignof(char4) ==
            0,
        "S10 QKV cumulative state must be 4-byte aligned");
  }

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int N = static_cast<int>(out_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Kpad = static_cast<int>(round_up(K, BK_BITS));
  const int KW = Kpad / 32;
  TORCH_CHECK(p_frag.numel() == (int64_t)Mpad * KW &&
                  n_frag.numel() == (int64_t)Mpad * KW,
              "P/N fragment storage is inconsistent with rows/in_features");
  TORCH_CHECK(packed_weight.size(1) == (int64_t)N * KW,
              "packed weight storage is inconsistent with QKV dimensions");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(p_frag.get_device());
  launch_w4a2_qkv_stbif(
      reinterpret_cast<const uint32_t*>(p_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(n_frag.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      fp16_s75
          ? reinterpret_cast<const float*>(
                weight_scale.data_ptr<at::Half>())
          : weight_scale.data_ptr<float>(),
      bias.has_value()
          ? (fp16_s75
                 ? reinterpret_cast<const float*>(
                       bias->data_ptr<at::Half>())
                 : bias->data_ptr<float>())
          : nullptr,
      fp16_s75 ? static_cast<void*>(voltage.data_ptr<at::Half>())
               : static_cast<void*>(voltage.data_ptr<float>()),
      tracer.data_ptr<int8_t>(),
      codes.data_ptr<int8_t>(), cumulative.data_ptr<int8_t>(),
      produce_s4 ? cumulative_qk_s4->data_ptr<uint8_t>() : nullptr,
      produce_s4 ? cumulative_v_s4_t->data_ptr<uint8_t>() : nullptr,
      M, N, K, KW,
      static_cast<int>(heads), static_cast<int>(padded_tokens),
      activation_scale_f, q_threshold_f, k_threshold_f, v_threshold_f,
      static_cast<int>(q_max), static_cast<int>(k_max),
      static_cast<int>(v_max), static_cast<int>(q_min),
      static_cast<int>(k_min), static_cast<int>(v_min), q_initial, k_initial,
      v_initial, bias.has_value(), initialize_state, emit_aux, fp16_s75,
      s10_qkv_tail, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_qkv_stbif_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor voltage,
    torch::Tensor tracer, torch::Tensor codes, torch::Tensor cumulative,
    int64_t batch, int64_t heads, int64_t tokens, int64_t head_dim,
    double q_threshold, double k_threshold, double v_threshold, int64_t q_max,
    int64_t k_max, int64_t v_max, int64_t q_min, int64_t k_min,
    int64_t v_min, double q_prefire, double k_prefire, double v_prefire,
    bool initialize_state, bool emit_aux, bool s10_qkv_tail) {
  w4a2_linear_packed_qkv_stbif_s103_out_cuda(
      p_frag, n_frag, packed_weight, weight_scale, bias, activation_scale, rows,
      in_features, out_features, voltage, tracer, codes, cumulative, batch,
      heads, tokens, head_dim, q_threshold, k_threshold, v_threshold, q_max,
      k_max, v_max, q_min, k_min, v_min, q_prefire, k_prefire, v_prefire,
      initialize_state, emit_aux, s10_qkv_tail, c10::nullopt, c10::nullopt);
}
