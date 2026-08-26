#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace {

constexpr int kW4Planes = 4;
constexpr int kBM = 128;
constexpr int kBKW = 16;
constexpr int kBKBits = 512;
constexpr int kFragABlock = kBM * kBKW;
constexpr int kS8TokenGroup = 8;
constexpr int kS8KTile = 256;
constexpr int kS8OutputTile = 64;
constexpr int kS8ConsumerThreads = 128;
constexpr int kS8ConsumerWarps = kS8ConsumerThreads / 32;
constexpr int kS8ConsumerOutputTile = kS8ConsumerWarps * 32;
constexpr int kS8S4Tile = 64;
constexpr int kS8EntryKMask = 0x0fff;
constexpr int kS8PositiveShift = 12;
constexpr int kS8NegativeShift = 20;
constexpr int kS8ProfilePhases = 6;
constexpr uint32_t kS8RowCountMask = 0x0000ffffu;
constexpr int kS8ArchivedRowCountShift = 16;
constexpr int kS83TokenGroup = 32;
constexpr int kS83Subgroups = kS83TokenGroup / kS8TokenGroup;
constexpr int kS83Threads = 256;
constexpr int kS83Warps = kS83Threads / 32;
constexpr int kS83OutputTile = 64;
constexpr int kS83KTile = 256;
constexpr int kS83K64Stages = kS83KTile / 64;
constexpr int kS83ProfilePhases = 6;
constexpr int kS81TokenTile = 16;
constexpr int kS81OutputTile = 64;
constexpr int kS81KTile = 64;
constexpr int kS81K64PerStage = 4;
constexpr int kS81MaxK64Tiles = 48;
constexpr int kS81Warps = kS81OutputTile / 16;
constexpr int kS81Threads = kS81Warps * 32;

int s83_output_tile() {
  const char* value = std::getenv("BGEMM_S83_CTA_N");
  if (value == nullptr || std::strcmp(value, "64") == 0) return 64;
  TORCH_CHECK(
      std::strcmp(value, "32") == 0,
      "BGEMM_S83_CTA_N must be 32 or 64");
  return 32;
}

int s83_consumer_warps() {
  const char* value = std::getenv("BGEMM_S83_CONSUMER_WARPS");
  if (value == nullptr || std::strcmp(value, "8") == 0) return 8;
  TORCH_CHECK(
      std::strcmp(value, "4") == 0,
      "BGEMM_S83_CONSUMER_WARPS must be 4 or 8");
  return 4;
}

enum class S8GatherMode {
  kWarp,
  kPredicatedWarp,
  kCooperativeCTA,
  kCooperativeCTASwizzled,
  kCooperativeCTAAsyncSwizzled,
  kCooperativeCTAFragmentReady,
};

S8GatherMode s8_gather_mode() {
  const char* mode = std::getenv("BGEMM_S8_GATHER_MODE");
  if (mode == nullptr) {
    return S8GatherMode::kCooperativeCTAAsyncSwizzled;
  }
  if (std::strcmp(mode, "warp") == 0) {
    return S8GatherMode::kWarp;
  }
  if (std::strcmp(mode, "predicated") == 0) {
    return S8GatherMode::kPredicatedWarp;
  }
  if (std::strcmp(mode, "cta") == 0) {
    return S8GatherMode::kCooperativeCTA;
  }
  if (std::strcmp(mode, "cta_async_swizzle") == 0) {
    return S8GatherMode::kCooperativeCTAAsyncSwizzled;
  }
  if (std::strcmp(mode, "cta_fragment") == 0) {
    return S8GatherMode::kCooperativeCTAFragmentReady;
  }
  TORCH_CHECK(
      std::strcmp(mode, "cta_swizzle") == 0,
      "BGEMM_S8_GATHER_MODE must be warp, predicated, cta, cta_swizzle, "
      "cta_async_swizzle, or cta_fragment");
  return S8GatherMode::kCooperativeCTASwizzled;
}

int64_t round_up_s8(int64_t value, int64_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

__device__ __forceinline__ int s8_frag_off_a(int row, int word) {
  const int tile_m = row >> 4;
  const int row_in_tile = row & 15;
  const int group = row_in_tile & 7;
  const int half = row_in_tile >> 3;
  const int k256 = word >> 3;
  const int word_in_k256 = word & 7;
  const int thread_in_group = word_in_k256 & 3;
  const int high = word_in_k256 >> 2;
  return (((tile_m * 2 + k256) * 32) +
          (group * 4 + thread_in_group)) *
             4 +
         (half + 2 * high);
}

__device__ __forceinline__ int s8_frag_off_b64(int column, int word) {
  const int tile_n = column >> 3;
  const int group = column & 7;
  const int k256 = word >> 3;
  const int word_in_k256 = word & 7;
  const int thread_in_group = word_in_k256 & 3;
  const int high = word_in_k256 >> 2;
  return (((tile_n * 2 + k256) * 32) +
          (group * 4 + thread_in_group)) *
             2 +
         high;
}

__device__ __forceinline__ void s8_bmma16x8x256(
    int (&accumulator)[4], const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(accumulator[0]), "+r"(accumulator[1]),
        "+r"(accumulator[2]), "+r"(accumulator[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void s8_mma16x8x64_s4(
    int (&accumulator)[4], const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(accumulator[0]), "+r"(accumulator[1]),
        "+r"(accumulator[2]), "+r"(accumulator[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t transpose_warp_32x32(
    uint32_t value, int lane) {
  uint32_t mask = 0x0000ffffu;
#pragma unroll
  for (int distance = 16; distance != 0; distance >>= 1) {
    const uint32_t partner =
        __shfl_xor_sync(0xffffffffu, value, distance);
    if ((lane & distance) == 0) {
      const uint32_t delta =
          (value ^ (partner >> distance)) & mask;
      value ^= delta;
    } else {
      const uint32_t delta =
          (partner ^ (value >> distance)) & mask;
      value ^= delta << distance;
    }
    if (distance > 1) mask ^= mask << (distance >> 1);
  }
  return value;
}

__device__ __forceinline__ int build_s8_segment_prefix(
    const int* __restrict__ segment_counts,
    int* __restrict__ shared_prefix,
    int* __restrict__ shared_warp_offsets,
    int token_group, int KW, int tid, int warp, int lane) {
  int inclusive =
      tid < KW
          ? segment_counts[(int64_t)token_group * KW + tid]
          : 0;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int upstream =
        __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) inclusive += upstream;
  }
  if (lane == 31) shared_warp_offsets[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    const int warp_value =
        lane < kS8ConsumerWarps ? shared_warp_offsets[lane] : 0;
    int warp_inclusive = warp_value;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int upstream =
          __shfl_up_sync(0xffffffffu, warp_inclusive, offset);
      if (lane >= offset) warp_inclusive += upstream;
    }
    if (lane < kS8ConsumerWarps) {
      shared_warp_offsets[lane] = warp_inclusive - warp_value;
    }
  }
  __syncthreads();
  if (tid < KW) {
    shared_prefix[tid + 1] =
        shared_warp_offsets[warp] + inclusive;
  }
  if (tid == 0) shared_prefix[0] = 0;
  __syncthreads();
  return shared_prefix[KW];
}

__global__ void pack_w4_s8_kmajor_kernel(
    const int8_t* __restrict__ qweight,
    uint32_t* __restrict__ packed,
    int N, int K, int N64) {
  const int64_t warp_id =
      ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_warps = (int64_t)N64 * K * kW4Planes * 2;
  if (warp_id >= total_warps) return;

  int64_t index = warp_id;
  const int half = static_cast<int>(index & 1);
  index >>= 1;
  const int plane = static_cast<int>(index % kW4Planes);
  index /= kW4Planes;
  const int k = static_cast<int>(index % K);
  const int n64 = static_cast<int>(index / K);
  const int n = n64 * kS8OutputTile + half * 32 + lane;

  int value = 0;
  if (n < N) value = static_cast<int>(qweight[(int64_t)n * K + k]);
  const uint32_t bits = static_cast<uint32_t>(value) & 0x0fu;
  const uint32_t word =
      __ballot_sync(0xffffffffu, ((bits >> plane) & 1u) != 0);
  if (lane == 0) packed[warp_id] = word;
}

__global__ void pack_w4_s8_int4_kernel(
    const int8_t* __restrict__ qweight,
    uint8_t* __restrict__ packed,
    int N, int K, int packed_n) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)K * packed_n;
  if (index >= total) return;
  const int k = static_cast<int>(index / packed_n);
  const int n_pair = static_cast<int>(index - (int64_t)k * packed_n);
  const int n0 = n_pair * 2;
  const int low =
      n0 < N ? static_cast<int>(qweight[(int64_t)n0 * K + k]) : 0;
  const int high =
      n0 + 1 < N
          ? static_cast<int>(qweight[(int64_t)(n0 + 1) * K + k])
          : 0;
  packed[index] = static_cast<uint8_t>(
      (low & 0x0f) | ((high & 0x0f) << 4));
}

// Prepack one native INT4 Tensor Core B fragment per N8 x K64 weight tile.
// The consumer can therefore branch on the activation bitmap before touching
// either operand and needs no runtime gather, transpose, or shared staging.
__global__ void pack_w4_s81_mma_kernel(
    const int8_t* __restrict__ qweight,
    uint32_t* __restrict__ packed,
    int N, int K, int k64_tiles) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int n8_tiles = N / 8;
  const int64_t total = (int64_t)n8_tiles * k64_tiles * 32;
  if (index >= total) return;

  int64_t tile = index >> 5;
  const int lane = static_cast<int>(index & 31);
  const int k64 = static_cast<int>(tile % k64_tiles);
  const int n8 = static_cast<int>(tile / k64_tiles);
  const int k_lane = lane & 3;
  const int channel = n8 * 8 + (lane >> 2);
  uint32_t fragment[2] = {0u, 0u};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint32_t word = 0u;
#pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int k =
          k64 * kS81KTile + half * 32 + k_lane * 8 + item;
      const uint32_t code = static_cast<uint32_t>(
          qweight[(int64_t)channel * K + k]) & 0x0fu;
      word |= code << (item * 4);
    }
    fragment[half] = word;
  }
  *reinterpret_cast<uint2*>(packed + index * 2) =
      make_uint2(fragment[0], fragment[1]);
}

__device__ __forceinline__ uint32_t load_fragment_word(
    const uint32_t* __restrict__ fragment,
    int row, int word, int k_tiles) {
  const int64_t block =
      (int64_t)(row >> 7) * k_tiles + (word >> 4);
  return fragment[
      block * kFragABlock + s8_frag_off_a(row & 127, word & 15)];
}

// One CTA owns eight tokens. Each warp scans disjoint K32 segments and emits
// one compact entry for every K position active in at least one of the eight
// rows. The entry keeps both sign masks, so reconstruction is bit exact.
__global__ void encode_a2_s8_kernel(
    const uint32_t* __restrict__ positive,
    const uint32_t* __restrict__ negative,
    int* __restrict__ counts,
    uint32_t* __restrict__ entries,
    int M, int K, int KW) {
  const int token_group = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  const int k_tiles = KW / kBKW;

  if (threadIdx.x == 0) counts[token_group] = 0;
  __syncthreads();

  for (int word = warp; word < KW; word += warps) {
    uint32_t positive_mask = 0;
    uint32_t negative_mask = 0;
#pragma unroll
    for (int row_in_group = 0; row_in_group < kS8TokenGroup;
         ++row_in_group) {
      const int row = token_group * kS8TokenGroup + row_in_group;
      uint32_t positive_word = 0;
      uint32_t negative_word = 0;
      if (lane == 0 && row < M) {
        positive_word =
            load_fragment_word(positive, row, word, k_tiles);
        negative_word =
            load_fragment_word(negative, row, word, k_tiles);
      }
      positive_word =
          __shfl_sync(0xffffffffu, positive_word, 0);
      negative_word =
          __shfl_sync(0xffffffffu, negative_word, 0);
      positive_mask |= ((positive_word >> lane) & 1u) << row_in_group;
      negative_mask |= ((negative_word >> lane) & 1u) << row_in_group;
    }

    const bool active = (positive_mask | negative_mask) != 0;
    const uint32_t active_lanes =
        __ballot_sync(0xffffffffu, active);
    const int active_count = __popc(active_lanes);
    int base = 0;
    if (lane == 0 && active_count != 0) {
      base = atomicAdd(counts + token_group, active_count);
    }
    base = __shfl_sync(0xffffffffu, base, 0);
    if (active) {
      const int rank =
          __popc(active_lanes & ((1u << lane) - 1u));
      const uint32_t k = static_cast<uint32_t>(word * 32 + lane);
      entries[(int64_t)token_group * K + base + rank] =
          k | (positive_mask << kS8PositiveShift) |
          (negative_mask << kS8NegativeShift);
    }
  }
}

__global__ void encode_a2_s8_segments_kernel(
    const uint32_t* __restrict__ positive,
    const uint32_t* __restrict__ negative,
    int* __restrict__ segment_counts,
    uint32_t* __restrict__ segment_entries,
    int M, int K, int KW) {
  const int segment = blockIdx.x;
  const int token_group = blockIdx.y;
  const int lane = threadIdx.x;
  const int k_tiles = KW / kBKW;
  uint32_t positive_mask = 0;
  uint32_t negative_mask = 0;
#pragma unroll
  for (int row_in_group = 0; row_in_group < kS8TokenGroup;
       ++row_in_group) {
    const int row = token_group * kS8TokenGroup + row_in_group;
    uint32_t positive_word = 0;
    uint32_t negative_word = 0;
    if (lane == 0 && row < M) {
      positive_word =
          load_fragment_word(positive, row, segment, k_tiles);
      negative_word =
          load_fragment_word(negative, row, segment, k_tiles);
    }
    positive_word =
        __shfl_sync(0xffffffffu, positive_word, 0);
    negative_word =
        __shfl_sync(0xffffffffu, negative_word, 0);
    positive_mask |= ((positive_word >> lane) & 1u) << row_in_group;
    negative_mask |= ((negative_word >> lane) & 1u) << row_in_group;
  }
  const bool active = (positive_mask | negative_mask) != 0;
  const uint32_t active_lanes =
      __ballot_sync(0xffffffffu, active);
  const int active_count = __popc(active_lanes);
  const int64_t segment_index =
      (int64_t)token_group * KW + segment;
  if (lane == 0) segment_counts[segment_index] = active_count;
  if (active) {
    const int rank =
        __popc(active_lanes & ((1u << lane) - 1u));
    const uint32_t k = static_cast<uint32_t>(segment * 32 + lane);
    segment_entries[segment_index * 32 + rank] =
        k | (positive_mask << kS8PositiveShift) |
        (negative_mask << kS8NegativeShift);
  }
}

// Reference S8.3 encoder. One CTA owns M32 and emits one K entry whenever at
// least one of the four M8 subgroups is active. The fused FC1 producer uses
// the same SoA contract without this standalone launch.
__global__ void encode_a2_s83_kernel(
    const uint32_t* __restrict__ positive,
    const uint32_t* __restrict__ negative,
    int* __restrict__ row_headers,
    int16_t* __restrict__ row_k_indices,
    uint64_t* __restrict__ row_masks,
    int M, int K, int KW) {
  const int m32_group = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warps = blockDim.x >> 5;
  const int k_tiles = KW / kBKW;

  if (tid == 0) row_headers[m32_group] = 0;
  __syncthreads();

  for (int word = warp; word < KW; word += warps) {
    uint32_t positive_masks[kS83Subgroups] = {0u, 0u, 0u, 0u};
    uint32_t negative_masks[kS83Subgroups] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int subgroup = 0; subgroup < kS83Subgroups; ++subgroup) {
#pragma unroll
      for (int row_in_group = 0; row_in_group < kS8TokenGroup;
           ++row_in_group) {
        const int row =
            m32_group * kS83TokenGroup + subgroup * kS8TokenGroup +
            row_in_group;
        uint32_t positive_word = 0u;
        uint32_t negative_word = 0u;
        if (lane == 0 && row < M) {
          positive_word =
              load_fragment_word(positive, row, word, k_tiles);
          negative_word =
              load_fragment_word(negative, row, word, k_tiles);
        }
        positive_word =
            __shfl_sync(0xffffffffu, positive_word, 0);
        negative_word =
            __shfl_sync(0xffffffffu, negative_word, 0);
        positive_masks[subgroup] |=
            ((positive_word >> lane) & 1u) << row_in_group;
        negative_masks[subgroup] |=
            ((negative_word >> lane) & 1u) << row_in_group;
      }
    }

    const bool active =
        (positive_masks[0] | negative_masks[0] |
         positive_masks[1] | negative_masks[1] |
         positive_masks[2] | negative_masks[2] |
         positive_masks[3] | negative_masks[3]) != 0u;
    const uint32_t active_lanes =
        __ballot_sync(0xffffffffu, active);
    const int active_count = __popc(active_lanes);
    int row_base = 0;
    if (lane == 0 && active_count != 0) {
      row_base = atomicAdd(row_headers + m32_group, active_count);
    }
    row_base = __shfl_sync(0xffffffffu, row_base, 0);
    if (active) {
      const int rank =
          __popc(active_lanes & ((1u << lane) - 1u));
      const int slot = row_base + rank;
      const int64_t offset = (int64_t)m32_group * K + slot;
      row_k_indices[offset] =
          static_cast<int16_t>(word * 32 + lane);
      uint64_t mask_pack = 0u;
#pragma unroll
      for (int subgroup = 0; subgroup < kS83Subgroups; ++subgroup) {
        mask_pack |=
            static_cast<uint64_t>(positive_masks[subgroup] & 0xffu)
            << (subgroup * 16);
        mask_pack |=
            static_cast<uint64_t>(negative_masks[subgroup] & 0xffu)
            << (subgroup * 16 + 8);
      }
      row_masks[offset] = mask_pack;
    }
  }
}

__global__ void flatten_a2_s8_segments_kernel(
    const int* __restrict__ segment_counts,
    const uint32_t* __restrict__ segment_entries,
    int* __restrict__ counts,
    uint32_t* __restrict__ entries,
    int K, int KW) {
  const int token_group = blockIdx.x;
  __shared__ int prefix[129];
  if (threadIdx.x < KW) {
    prefix[threadIdx.x + 1] =
        segment_counts[(int64_t)token_group * KW + threadIdx.x];
  }
  if (threadIdx.x == 0) prefix[0] = 0;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int segment = 0; segment < KW; ++segment) {
      prefix[segment + 1] += prefix[segment];
    }
    counts[token_group] = prefix[KW];
  }
  __syncthreads();
  if (threadIdx.x < KW) {
    const int segment = threadIdx.x;
    const int count = prefix[segment + 1] - prefix[segment];
    const int source = ((token_group * KW) + segment) * 32;
    const int destination = token_group * K + prefix[segment];
#pragma unroll
    for (int item = 0; item < 32; ++item) {
      if (item < count) {
        entries[destination + item] =
            segment_entries[source + item];
      }
    }
  }
}

template <int Groups, int KW>
__global__ void __launch_bounds__(kS8ConsumerThreads, 4)
s8_segments_to_csr_kernel(
    const int* __restrict__ segment_counts,
    const uint32_t* __restrict__ segment_entries,
    int* __restrict__ csr_row_ptr,
    uint32_t* __restrict__ csr_entries) {
  static_assert(Groups <= 32, "CSR row prefix must fit in one warp");
  static_assert(KW <= kS8ConsumerThreads,
                "CSR row scan must fit in one CTA");
  const int group = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ int prefix[KW + 1];
  __shared__ int warp_offsets[kS8ConsumerWarps];
  __shared__ int warp_sums[kS8ConsumerWarps];
  __shared__ int row_begin;

  // Each M8 row is independent. Its absolute CSR offset equals the sum of
  // all earlier segment counts, so CTAs need neither atomics nor a grid-wide
  // barrier. On SM80+ __reduce_add_sync maps to redux.sync.add.s32.
  int local_offset = 0;
  for (int index = tid; index < group * KW;
       index += kS8ConsumerThreads) {
    local_offset += segment_counts[index];
  }
  const int warp_sum = __reduce_add_sync(0xffffffffu, local_offset);
  if (lane == 0) warp_sums[warp] = warp_sum;
  __syncthreads();
  if (warp == 0) {
    const int value =
        lane < kS8ConsumerWarps ? warp_sums[lane] : 0;
    const int block_sum = __reduce_add_sync(0xffffffffu, value);
    if (lane == 0) row_begin = block_sum;
  }
  __syncthreads();

  const int row_count = build_s8_segment_prefix(
      segment_counts, prefix, warp_offsets, group, KW,
      tid, warp, lane);
  if (tid == 0) {
    csr_row_ptr[group] = row_begin;
    if (group == Groups - 1) {
      csr_row_ptr[Groups] = row_begin + row_count;
    }
  }

  if (tid < KW) {
    const int segment = tid;
    const int begin = prefix[segment];
    const int count = prefix[segment + 1] - begin;
    const int source = (group * KW + segment) * 32;
    const int destination = row_begin + begin;
    for (int entry = 0; entry < count; ++entry) {
      csr_entries[destination + entry] =
          segment_entries[source + entry];
    }
  }
}

// Generic correctness fallback for unit-test and non-ViT-B shapes.  The
// deployed M197/K3072 path below uses the fully unrolled 1024-thread kernel.
__global__ void s8_segments_to_csr_generic_kernel(
    const int* __restrict__ segment_counts,
    const uint32_t* __restrict__ segment_entries,
    int* __restrict__ csr_row_ptr,
    uint32_t* __restrict__ csr_entries,
    int groups, int KW) {
  constexpr int kMaxGroups = 32;
  constexpr int kMaxSegments = 128;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ int prefix[kMaxGroups][kMaxSegments + 1];
  __shared__ int row_counts[kMaxGroups];

  for (int group = warp; group < groups; group += kS8ConsumerWarps) {
    if (lane == 0) prefix[group][0] = 0;
    int carry = 0;
    for (int chunk = 0; chunk < KW; chunk += 32) {
      const int segment = chunk + lane;
      int inclusive =
          segment < KW
              ? segment_counts[(int64_t)group * KW + segment]
              : 0;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int upstream =
            __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) inclusive += upstream;
      }
      if (segment < KW) prefix[group][segment + 1] = carry + inclusive;
      carry += __shfl_sync(0xffffffffu, inclusive, 31);
    }
    if (lane == 0) row_counts[group] = carry;
  }
  __syncthreads();

  if (warp == 0) {
    int inclusive = lane < groups ? row_counts[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int upstream =
          __shfl_up_sync(0xffffffffu, inclusive, offset);
      if (lane >= offset) inclusive += upstream;
    }
    if (lane == 0) csr_row_ptr[0] = 0;
    if (lane < groups) csr_row_ptr[lane + 1] = inclusive;
  }
  __syncthreads();

  for (int linear_segment = tid; linear_segment < groups * KW;
       linear_segment += blockDim.x) {
    const int group = linear_segment / KW;
    const int segment = linear_segment - group * KW;
    const int begin = prefix[group][segment];
    const int count = prefix[group][segment + 1] - begin;
    const int source = linear_segment * 32;
    const int destination = csr_row_ptr[group] + begin;
    for (int item = 0; item < count; ++item) {
      csr_entries[destination + item] = segment_entries[source + item];
    }
  }
}

__device__ __forceinline__ int signed_w4_coefficient(int plane) {
  return plane == 3 ? -8 : (1 << plane);
}

template <bool ProfilePhases, bool ReadCSR = false>
__global__ void __launch_bounds__(kS8ConsumerThreads, 4)
w4a2_sparse_fc2_kernel(
    const int* __restrict__ counts,
    const uint32_t* __restrict__ entries,
    const int* __restrict__ segment_counts,
    const uint32_t* __restrict__ segment_entries,
    const uint32_t* __restrict__ packed_weight,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int M, int N, int K, int KW, __half activation_scale, bool has_bias,
    bool direct_segments,
    int* __restrict__ csr_row_ptr,
    uint32_t* __restrict__ csr_entries,
    unsigned long long* __restrict__ phase_cycles) {
  const int token_group = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int output_n32 = blockIdx.x * kS8ConsumerWarps + warp;
  const int n64 = output_n32 >> 1;
  const int weight_half = output_n32 & 1;
  const bool valid_output_warp = output_n32 * 32 < N;

  __shared__ uint32_t shared_entries[kS8KTile];
  __shared__ uint32_t shared_activation[2][64];
  __shared__ int shared_prefix[129];
  __shared__ int shared_warp_offsets[kS8ConsumerWarps];

  int total[2][4] = {
      {0, 0, 0, 0},
      {0, 0, 0, 0},
  };
  unsigned long long profile_prefix = 0;
  unsigned long long profile_compaction = 0;
  unsigned long long profile_activation = 0;
  unsigned long long profile_weight = 0;
  unsigned long long profile_bmma = 0;
  unsigned long long profile_epilogue = 0;
  unsigned long long profile_start = 0;
  if constexpr (ProfilePhases) profile_start = clock64();
  int active_count = 0;
  int csr_row_begin = 0;
  if constexpr (ReadCSR) {
    csr_row_begin = csr_row_ptr[token_group];
    active_count = csr_row_ptr[token_group + 1] - csr_row_begin;
  } else if (direct_segments) {
    active_count = build_s8_segment_prefix(
        segment_counts, shared_prefix, shared_warp_offsets,
        token_group, KW, tid, warp, lane);
  } else {
    active_count = counts[token_group];
  }
  if constexpr (ProfilePhases) {
    profile_prefix += clock64() - profile_start;
  }
  const int tile_count = (active_count + kS8KTile - 1) / kS8KTile;

  for (int tile = 0; tile < tile_count; ++tile) {
    if constexpr (ProfilePhases) profile_start = clock64();
    if constexpr (ReadCSR) {
#pragma unroll
      for (int copy = 0;
           copy < (kS8KTile + kS8ConsumerThreads - 1) /
                      kS8ConsumerThreads;
           ++copy) {
        const int slot = tid + copy * kS8ConsumerThreads;
        const int active_index = tile * kS8KTile + slot;
        shared_entries[slot] =
            active_index < active_count
                ? csr_entries[csr_row_begin + active_index]
                : 0u;
      }
      __syncthreads();
    } else if (direct_segments) {
#pragma unroll
      for (int copy = 0;
           copy < (kS8KTile + kS8ConsumerThreads - 1) /
                      kS8ConsumerThreads;
           ++copy) {
        const int slot = tid + copy * kS8ConsumerThreads;
        if (slot < kS8KTile) shared_entries[slot] = 0u;
      }
      __syncthreads();
      for (int segment = tid; segment < KW;
           segment += kS8ConsumerThreads) {
        const int begin = shared_prefix[segment];
        const int end = shared_prefix[segment + 1];
        const int tile_begin = tile * kS8KTile;
        const int tile_end = tile_begin + kS8KTile;
        const int copy_begin = max(begin, tile_begin);
        const int copy_end = min(end, tile_end);
        const int source =
            ((token_group * KW) + segment) * 32 +
            (copy_begin - begin);
        const int destination = copy_begin - tile_begin;
        for (int item = 0; item < copy_end - copy_begin; ++item) {
          shared_entries[destination + item] =
              segment_entries[source + item];
        }
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int copy = 0;
           copy < (kS8KTile + kS8ConsumerThreads - 1) /
                      kS8ConsumerThreads;
           ++copy) {
        const int slot = tid + copy * kS8ConsumerThreads;
        const int active_index = tile * kS8KTile + slot;
        shared_entries[slot] =
            active_index < active_count
                ? entries[(int64_t)token_group * K + active_index]
                : 0u;
      }
      __syncthreads();
    }
    if constexpr (ProfilePhases) {
      profile_compaction += clock64() - profile_start;
      profile_start = clock64();
    }

    // B is the compact K256 x N8 activation operand. Two warps each build
    // four token columns directly in the native col-major fragment layout.
    if (warp < 2) {
#pragma unroll
      for (int local_token_index = 0; local_token_index < 4;
           ++local_token_index) {
        const int local_token = warp * 4 + local_token_index;
#pragma unroll
        for (int word = 0; word < 8; ++word) {
          const uint32_t entry = shared_entries[word * 32 + lane];
          const bool positive =
              ((entry >> (kS8PositiveShift + local_token)) & 1u) != 0;
          const bool negative =
              ((entry >> (kS8NegativeShift + local_token)) & 1u) != 0;
          const uint32_t positive_word =
              __ballot_sync(0xffffffffu, positive);
          const uint32_t negative_word =
              __ballot_sync(0xffffffffu, negative);
          if (lane == 0) {
            const int offset = s8_frag_off_b64(local_token, word);
            shared_activation[0][offset] = positive_word;
            shared_activation[1][offset] = negative_word;
          }
        }
      }
    }

    __syncthreads();
    if constexpr (ProfilePhases) {
      profile_activation += clock64() - profile_start;
    }

    if (valid_output_warp) {
#pragma unroll
      for (int plane = 0; plane < kW4Planes; ++plane) {
      if constexpr (ProfilePhases) profile_start = clock64();
      uint32_t a[2][4];
      const int word_low = lane & 3;
      const int row_low = lane >> 2;
#pragma unroll
      for (int word = 0; word < 8; ++word) {
        // The butterfly emits reversed rows. Reversing selected-K lanes before
        // it makes the compact K bits logical; one shuffle then restores the
        // channel row and feeds BMMA's register fragment directly.
        const uint32_t entry =
            shared_entries[word * 32 + (31 - lane)];
        const int k = static_cast<int>(entry & kS8EntryKMask);
        uint32_t row_word =
            packed_weight[
                ((((int64_t)n64 * K + k) * kW4Planes + plane) * 2) +
                weight_half];
        row_word = transpose_warp_32x32(row_word, lane);
        row_word =
            __shfl_sync(0xffffffffu, row_word, 31 - lane);
        const uint32_t row0 =
            __shfl_sync(0xffffffffu, row_word, row_low);
        const uint32_t row8 =
            __shfl_sync(0xffffffffu, row_word, row_low + 8);
        const uint32_t row16 =
            __shfl_sync(0xffffffffu, row_word, row_low + 16);
        const uint32_t row24 =
            __shfl_sync(0xffffffffu, row_word, row_low + 24);
        if (word == word_low) {
          a[0][0] = row0;
          a[0][1] = row8;
          a[1][0] = row16;
          a[1][1] = row24;
        } else if (word == word_low + 4) {
          a[0][2] = row0;
          a[0][3] = row8;
          a[1][2] = row16;
          a[1][3] = row24;
        }
      }
      const uint2 positive_fragment =
          *reinterpret_cast<const uint2*>(
              &shared_activation[0][lane * 2]);
      const uint2 negative_fragment =
          *reinterpret_cast<const uint2*>(
              &shared_activation[1][lane * 2]);
      uint32_t positive_b[2] = {
          positive_fragment.x, positive_fragment.y};
      uint32_t negative_b[2] = {
          negative_fragment.x, negative_fragment.y};
      const int coefficient = signed_w4_coefficient(plane);
      if constexpr (ProfilePhases) {
        profile_weight += clock64() - profile_start;
        profile_start = clock64();
      }
#pragma unroll
      for (int m16_in_warp = 0; m16_in_warp < 2; ++m16_in_warp) {
        int positive_accumulator[4] = {0, 0, 0, 0};
        int negative_accumulator[4] = {0, 0, 0, 0};
        s8_bmma16x8x256(
            positive_accumulator, a[m16_in_warp], positive_b);
        s8_bmma16x8x256(
            negative_accumulator, a[m16_in_warp], negative_b);
#pragma unroll
        for (int value = 0; value < 4; ++value) {
          total[m16_in_warp][value] +=
              coefficient *
              (positive_accumulator[value] -
               negative_accumulator[value]);
        }
      }
      if constexpr (ProfilePhases) {
        profile_bmma += clock64() - profile_start;
      }
      }
    }
    if constexpr (ProfilePhases) profile_start = clock64();
    __syncthreads();
    if constexpr (ProfilePhases) {
      profile_bmma += clock64() - profile_start;
    }
  }

  if constexpr (ProfilePhases) profile_start = clock64();
  const int group = lane >> 2;
  const int token_pair = lane & 3;
  const int token0 = token_group * kS8TokenGroup + token_pair * 2;
  const int token1 = token0 + 1;
#pragma unroll
  for (int m16_in_warp = 0; m16_in_warp < 2; ++m16_in_warp) {
    const int channel0 =
        output_n32 * 32 + m16_in_warp * 16 + group;
    const int channel1 = channel0 + 8;
    if (channel0 < N) {
      const __half scale0 =
          __hmul(activation_scale, weight_scale[channel0]);
      const __half bias0 =
          has_bias ? bias[channel0] : __ushort_as_half(0);
      if (token0 < M) {
        output[(int64_t)token0 * N + channel0] =
            __hadd(
                __hmul(__int2half_rn(total[m16_in_warp][0]), scale0),
                bias0);
      }
      if (token1 < M) {
        output[(int64_t)token1 * N + channel0] =
            __hadd(
                __hmul(__int2half_rn(total[m16_in_warp][1]), scale0),
                bias0);
      }
    }
    if (channel1 < N) {
      const __half scale1 =
          __hmul(activation_scale, weight_scale[channel1]);
      const __half bias1 =
          has_bias ? bias[channel1] : __ushort_as_half(0);
      if (token0 < M) {
        output[(int64_t)token0 * N + channel1] =
            __hadd(
                __hmul(__int2half_rn(total[m16_in_warp][2]), scale1),
                bias1);
      }
      if (token1 < M) {
        output[(int64_t)token1 * N + channel1] =
            __hadd(
                __hmul(__int2half_rn(total[m16_in_warp][3]), scale1),
                bias1);
      }
    }
  }
  if constexpr (ProfilePhases) {
    profile_epilogue += clock64() - profile_start;
    if (lane == 0) {
      const int64_t warp_index =
          (((int64_t)token_group * gridDim.x + blockIdx.x) *
               kS8ConsumerWarps +
           warp) *
          kS8ProfilePhases;
      phase_cycles[warp_index + 0] = profile_prefix;
      phase_cycles[warp_index + 1] = profile_compaction;
      phase_cycles[warp_index + 2] = profile_activation;
      phase_cycles[warp_index + 3] = profile_weight;
      phase_cycles[warp_index + 4] = profile_bmma;
      phase_cycles[warp_index + 5] = profile_epilogue;
    }
  }
}

template <bool SwizzledShared>
__device__ __forceinline__ int s8_shared_weight_index(
    int output_warp, int slot, int component) {
  if constexpr (SwizzledShared) {
    // Component-major storage makes cooperative stores contiguous in bank
    // space; rotating the warp by K8 keeps fragment broadcasts conflict-free.
    const int swizzled_warp =
        (output_warp + (slot >> 3)) & (kS8ConsumerWarps - 1);
    return ((component * kS8S4Tile + slot) * kS8ConsumerWarps) +
           swizzled_warp;
  }
  return ((output_warp * kS8S4Tile + slot) * 4) + component;
}

__device__ __forceinline__ void s8_cp_async_4(
    uint32_t* destination, const uint8_t* source, int source_bytes) {
  const uint32_t shared_address =
      static_cast<uint32_t>(__cvta_generic_to_shared(destination));
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :
      : "r"(shared_address), "l"(source), "r"(source_bytes));
}

__device__ __forceinline__ void s8_cp_async_commit_wait() {
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ int s8_fragment_ready_weight_index(
    int output_warp, int half, int k_lane, int channel) {
  return (((output_warp * 2 + half) * 4 + k_lane) * 32) + channel;
}

template <bool ProfilePhases, bool ReadCSR = false,
          bool CooperativeGather = false, bool PredicatePadding = false,
          bool SwizzledShared = false, bool RowSlab = false,
          bool AsyncGather = false, bool FragmentReadyShared = false>
__global__ void __launch_bounds__(kS8ConsumerThreads, 4)
w4a2_sparse_fc2_s4_kernel(
    const int* __restrict__ segment_counts,
    const uint32_t* __restrict__ segment_entries,
    int* __restrict__ csr_row_ptr,
    const uint32_t* __restrict__ csr_entries,
    const uint8_t* __restrict__ packed_weight,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int M, int N, int K, int KW, int packed_n,
    __half activation_scale, bool has_bias,
    unsigned long long* __restrict__ phase_cycles) {
  const int token_group = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int output_n32 = blockIdx.x * kS8ConsumerWarps + warp;
  const bool valid_output_warp = output_n32 * 32 < N;

  __shared__ uint32_t shared_entries[kS8S4Tile];
  __shared__ int shared_prefix[129];
  __shared__ int shared_warp_offsets[kS8ConsumerWarps];
  __shared__ uint32_t
      shared_weights[kS8ConsumerWarps * kS8S4Tile * 4];

  int total[2][4] = {
      {0, 0, 0, 0},
      {0, 0, 0, 0},
  };
  unsigned long long profile_csr = 0;
  unsigned long long profile_weight_gather = 0;
  unsigned long long profile_activation = 0;
  unsigned long long profile_weight_fragment = 0;
  unsigned long long profile_mma = 0;
  unsigned long long profile_epilogue = 0;
  unsigned long long profile_start = 0;
  if constexpr (ProfilePhases) profile_start = clock64();
  int row_begin = 0;
  int active_count = 0;
  if constexpr (ReadCSR) {
    if constexpr (RowSlab) {
      row_begin = token_group * K;
      active_count = static_cast<int>(
          static_cast<uint32_t>(csr_row_ptr[token_group]) &
          kS8RowCountMask);
    } else {
      row_begin = csr_row_ptr[token_group];
      active_count = csr_row_ptr[token_group + 1] - row_begin;
    }
  } else {
    active_count = build_s8_segment_prefix(
        segment_counts, shared_prefix, shared_warp_offsets,
        token_group, KW, tid, warp, lane);
  }
  if constexpr (ProfilePhases) {
    profile_csr += clock64() - profile_start;
  }
  const int tile_count =
      (active_count + kS8S4Tile - 1) / kS8S4Tile;

  for (int tile = 0; tile < tile_count; ++tile) {
    if constexpr (ProfilePhases) profile_start = clock64();
    if constexpr (ReadCSR) {
      if (tid < kS8S4Tile) {
        const int active_index = tile * kS8S4Tile + tid;
        shared_entries[tid] =
            active_index < active_count
                ? csr_entries[row_begin + active_index]
                : 0u;
      }
      __syncthreads();
    } else {
      if (tid < kS8S4Tile) shared_entries[tid] = 0u;
      __syncthreads();
      for (int segment = tid; segment < KW;
           segment += kS8ConsumerThreads) {
        const int begin = shared_prefix[segment];
        const int end = shared_prefix[segment + 1];
        const int tile_begin = tile * kS8S4Tile;
        const int tile_end = tile_begin + kS8S4Tile;
        const int copy_begin = max(begin, tile_begin);
        const int copy_end = min(end, tile_end);
        const int source =
            ((token_group * KW) + segment) * 32 +
            (copy_begin - begin);
        const int destination = copy_begin - tile_begin;
        for (int item = 0; item < copy_end - copy_begin; ++item) {
          shared_entries[destination + item] =
              segment_entries[source + item];
        }
      }
      __syncthreads();
    }
    if constexpr (ProfilePhases) {
      profile_csr += clock64() - profile_start;
    }

    if constexpr (CooperativeGather) {
      if constexpr (ProfilePhases) profile_start = clock64();
#pragma unroll
      for (int copy = 0; copy < 2; ++copy) {
        const int load_index = tid + copy * kS8ConsumerThreads;
        const int slot = load_index >> 2;
        const int destination_warp = load_index & 3;
        const int destination_n32 =
            blockIdx.x * kS8ConsumerWarps + destination_warp;
        const int active_index = tile * kS8S4Tile + slot;
        const bool valid =
            active_index < active_count && destination_n32 * 32 < N;
        const uint8_t* packed_row_pointer = packed_weight;
        if (valid) {
          const int k = static_cast<int>(
              shared_entries[slot] & kS8EntryKMask);
          packed_row_pointer =
              packed_weight + (int64_t)k * packed_n +
              destination_n32 * 16;
        }
        if constexpr (FragmentReadyShared) {
          uint4 packed_row = {0u, 0u, 0u, 0u};
          if (valid) {
            packed_row =
                *reinterpret_cast<const uint4*>(packed_row_pointer);
          }
          const uint32_t components[4] = {
              packed_row.x, packed_row.y, packed_row.z, packed_row.w};
          const int channel_in_component = lane >> 2;
          const int physical_warp = warp;
#pragma unroll
          for (int component = 0; component < 4; ++component) {
            uint32_t transposed = 0u;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
              const int source_lane = destination_warp + item * 4;
              const uint32_t source_word = __shfl_sync(
                  0xffffffffu, components[component], source_lane);
              transposed |=
                  ((source_word >> (channel_in_component * 4)) & 0x0fu)
                  << (item * 4);
            }
            const int channel = component * 8 + channel_in_component;
            shared_weights[s8_fragment_ready_weight_index(
                destination_warp, copy, physical_warp, channel)] =
                transposed;
          }
        } else if constexpr (AsyncGather) {
#pragma unroll
          for (int component = 0; component < 4; ++component) {
            s8_cp_async_4(
                &shared_weights[
                    s8_shared_weight_index<SwizzledShared>(
                        destination_warp, slot, component)],
                packed_row_pointer + component * 4, valid ? 4 : 0);
          }
        } else {
          uint4 packed_row = {0u, 0u, 0u, 0u};
          if (valid) {
            packed_row =
                *reinterpret_cast<const uint4*>(packed_row_pointer);
          }
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              destination_warp, slot, 0)] = packed_row.x;
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              destination_warp, slot, 1)] = packed_row.y;
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              destination_warp, slot, 2)] = packed_row.z;
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              destination_warp, slot, 3)] = packed_row.w;
        }
      }
      if constexpr (AsyncGather) s8_cp_async_commit_wait();
      __syncthreads();
      if constexpr (ProfilePhases) {
        profile_weight_gather += clock64() - profile_start;
      }
    }

    if (valid_output_warp) {
      if constexpr (!CooperativeGather) {
        if constexpr (ProfilePhases) profile_start = clock64();
        const int packed_byte_base = output_n32 * 16;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int slot = half * 32 + lane;
          const int active_index = tile * kS8S4Tile + slot;
          uint4 packed_row = {0u, 0u, 0u, 0u};
          if constexpr (PredicatePadding) {
            if (active_index < active_count) {
              const int k = static_cast<int>(
                  shared_entries[slot] & kS8EntryKMask);
              packed_row = *reinterpret_cast<const uint4*>(
                  packed_weight + (int64_t)k * packed_n +
                  packed_byte_base);
            }
          } else {
            const int k = static_cast<int>(
                shared_entries[slot] & kS8EntryKMask);
            packed_row = *reinterpret_cast<const uint4*>(
                packed_weight + (int64_t)k * packed_n +
                packed_byte_base);
          }
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              warp, slot, 0)] = packed_row.x;
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              warp, slot, 1)] = packed_row.y;
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              warp, slot, 2)] = packed_row.z;
          shared_weights[s8_shared_weight_index<SwizzledShared>(
              warp, slot, 3)] = packed_row.w;
        }
        __syncwarp();
        if constexpr (ProfilePhases) {
          profile_weight_gather += clock64() - profile_start;
        }
      }
      if constexpr (ProfilePhases) profile_start = clock64();

      const int token = lane >> 2;
      const int k_lane = lane & 3;
      uint32_t b[2] = {0u, 0u};
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t packed_activation = 0u;
#pragma unroll
        for (int item = 0; item < 8; ++item) {
          const uint32_t entry =
              shared_entries[half * 32 + k_lane * 8 + item];
          const uint32_t positive =
              (entry >> (kS8PositiveShift + token)) & 1u;
          const uint32_t negative =
              (entry >> (kS8NegativeShift + token)) & 1u;
          const uint32_t code =
              positive != 0u ? 1u : (negative != 0u ? 0x0fu : 0u);
          packed_activation |= code << (item * 4);
        }
        b[half] = packed_activation;
      }
      if constexpr (ProfilePhases) {
        profile_activation += clock64() - profile_start;
      }

      uint32_t a[2][4] = {};
#pragma unroll
      for (int m16 = 0; m16 < 2; ++m16) {
        if constexpr (ProfilePhases) profile_start = clock64();
        if constexpr (FragmentReadyShared) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int channel_low = m16 * 16 + (lane >> 2);
            const int channel_high = channel_low + 8;
            a[m16][half * 2] = shared_weights[
                s8_fragment_ready_weight_index(
                    warp, half, k_lane, channel_low)];
            a[m16][half * 2 + 1] = shared_weights[
                s8_fragment_ready_weight_index(
                    warp, half, k_lane, channel_high)];
          }
        } else {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            uint32_t row_low = 0u;
            uint32_t row_high = 0u;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
              const int channel_low =
                  m16 * 16 + (lane >> 2);
              const int channel_high = channel_low + 8;
              const int slot = half * 32 + k_lane * 8 + item;
              const uint32_t packed_low = shared_weights[
                  s8_shared_weight_index<SwizzledShared>(
                      warp, slot, channel_low >> 3)];
              const uint32_t packed_high = shared_weights[
                  s8_shared_weight_index<SwizzledShared>(
                      warp, slot, channel_high >> 3)];
              const uint32_t weight_low =
                  (packed_low >> ((channel_low & 7) * 4)) & 0x0fu;
              const uint32_t weight_high =
                  (packed_high >> ((channel_high & 7) * 4)) & 0x0fu;
              row_low |= weight_low << (item * 4);
              row_high |= weight_high << (item * 4);
            }
            a[m16][half * 2] = row_low;
            a[m16][half * 2 + 1] = row_high;
          }
        }
        if constexpr (ProfilePhases) {
          profile_weight_fragment += clock64() - profile_start;
          profile_start = clock64();
        }
        s8_mma16x8x64_s4(total[m16], a[m16], b);
        if constexpr (ProfilePhases) {
          profile_mma += clock64() - profile_start;
        }
      }
    }
    if constexpr (ProfilePhases) profile_start = clock64();
    __syncthreads();
    if constexpr (ProfilePhases) {
      profile_mma += clock64() - profile_start;
    }
  }

  if constexpr (ProfilePhases) profile_start = clock64();
  const int group = lane >> 2;
  const int token_pair = lane & 3;
  const int token0 = token_group * kS8TokenGroup + token_pair * 2;
  const int token1 = token0 + 1;
#pragma unroll
  for (int m16 = 0; m16 < 2; ++m16) {
    const int channel0 =
        output_n32 * 32 + m16 * 16 + group;
    const int channel1 = channel0 + 8;
    if (channel0 < N) {
      const __half scale0 =
          __hmul(activation_scale, weight_scale[channel0]);
      const __half bias0 =
          has_bias ? bias[channel0] : __ushort_as_half(0);
      if (token0 < M) {
        output[(int64_t)token0 * N + channel0] =
            __hadd(
                __hmul(__int2half_rn(total[m16][0]), scale0),
                bias0);
      }
      if (token1 < M) {
        output[(int64_t)token1 * N + channel0] =
            __hadd(
                __hmul(__int2half_rn(total[m16][1]), scale0),
                bias0);
      }
    }
    if (channel1 < N) {
      const __half scale1 =
          __hmul(activation_scale, weight_scale[channel1]);
      const __half bias1 =
          has_bias ? bias[channel1] : __ushort_as_half(0);
      if (token0 < M) {
        output[(int64_t)token0 * N + channel1] =
            __hadd(
                __hmul(__int2half_rn(total[m16][2]), scale1),
                bias1);
      }
      if (token1 < M) {
        output[(int64_t)token1 * N + channel1] =
            __hadd(
                __hmul(__int2half_rn(total[m16][3]), scale1),
                bias1);
      }
    }
  }
  if constexpr (ProfilePhases) {
    profile_epilogue += clock64() - profile_start;
    if (lane == 0) {
      const int64_t warp_index =
          (((int64_t)token_group * gridDim.x + blockIdx.x) *
               kS8ConsumerWarps +
           warp) *
          kS8ProfilePhases;
      phase_cycles[warp_index + 0] = profile_csr;
      phase_cycles[warp_index + 1] = profile_weight_gather;
      phase_cycles[warp_index + 2] = profile_activation;
      phase_cycles[warp_index + 3] = profile_weight_fragment;
      phase_cycles[warp_index + 4] = profile_mma;
      phase_cycles[warp_index + 5] = profile_epilogue;
    }
  }
  if constexpr (RowSlab) {
    // The next producer is stream-ordered after this entire kernel. One CTA
    // can clear the count even if other N CTAs are still retiring; no later
    // kernel observes it until the grid has completed.
    if (blockIdx.x == 0 && tid == 0) {
      atomicExch(
          csr_row_ptr + token_group,
          active_count << kS8ArchivedRowCountShift);
    }
  }
}

template <bool ProfilePhases, bool RowSlab = false>
void launch_w4a2_sparse_fc2_csr_s4(
    int* csr_row_ptr, const uint32_t* csr_entries,
    const uint8_t* packed_weight, const __half* weight_scale,
    const __half* bias, __half* output, int M, int N, int K, int KW,
    int packed_n, __half activation_scale, bool has_bias,
    unsigned long long* phase_cycles, dim3 grid, cudaStream_t stream) {
  const auto mode = s8_gather_mode();
  if (mode == S8GatherMode::kCooperativeCTA) {
    w4a2_sparse_fc2_s4_kernel<
        ProfilePhases, true, true, true, false, RowSlab>
        <<<grid, kS8ConsumerThreads, 0, stream>>>(
        nullptr, nullptr, csr_row_ptr, csr_entries, packed_weight,
        weight_scale, bias, output, M, N, K, KW, packed_n,
        activation_scale, has_bias, phase_cycles);
    return;
  }
  if (mode == S8GatherMode::kCooperativeCTAAsyncSwizzled) {
    w4a2_sparse_fc2_s4_kernel<
        ProfilePhases, true, true, true, true, RowSlab, true>
        <<<grid, kS8ConsumerThreads, 0, stream>>>(
        nullptr, nullptr, csr_row_ptr, csr_entries, packed_weight,
        weight_scale, bias, output, M, N, K, KW, packed_n,
        activation_scale, has_bias, phase_cycles);
    return;
  }
  if (mode == S8GatherMode::kCooperativeCTAFragmentReady) {
    w4a2_sparse_fc2_s4_kernel<
        ProfilePhases, true, true, true, false, RowSlab, false, true>
        <<<grid, kS8ConsumerThreads, 0, stream>>>(
        nullptr, nullptr, csr_row_ptr, csr_entries, packed_weight,
        weight_scale, bias, output, M, N, K, KW, packed_n,
        activation_scale, has_bias, phase_cycles);
    return;
  }
  if (mode == S8GatherMode::kCooperativeCTASwizzled) {
    w4a2_sparse_fc2_s4_kernel<
        ProfilePhases, true, true, true, true, RowSlab>
        <<<grid, kS8ConsumerThreads, 0, stream>>>(
        nullptr, nullptr, csr_row_ptr, csr_entries, packed_weight,
        weight_scale, bias, output, M, N, K, KW, packed_n,
        activation_scale, has_bias, phase_cycles);
    return;
  }
  if (mode == S8GatherMode::kPredicatedWarp) {
    w4a2_sparse_fc2_s4_kernel<
        ProfilePhases, true, false, true, false, RowSlab>
        <<<grid, kS8ConsumerThreads, 0, stream>>>(
        nullptr, nullptr, csr_row_ptr, csr_entries, packed_weight,
        weight_scale, bias, output, M, N, K, KW, packed_n,
        activation_scale, has_bias, phase_cycles);
    return;
  }
  w4a2_sparse_fc2_s4_kernel<
      ProfilePhases, true, false, false, false, RowSlab>
      <<<grid, kS8ConsumerThreads, 0, stream>>>(
      nullptr, nullptr, csr_row_ptr, csr_entries, packed_weight,
      weight_scale, bias, output, M, N, K, KW, packed_n,
      activation_scale, has_bias, phase_cycles);
}

// One CTA computes M16 x N64 and one warp owns two native M16 x N8 output
// tiles. Four K64 activation fragments are staged once per CTA and reused by
// all four warps. Inactive tiles issue no activation/weight global load, no
// shared operand load, and no MMA; accumulators never leave registers before
// the final row-major FP16 epilogue.
__global__ void __launch_bounds__(kS81Threads, 4)
w4a2_sparse_fc2_s81_k64_kernel(
    const uint32_t* __restrict__ activation_fragments,
    const uint8_t* __restrict__ k64_bitmap,
    const uint32_t* __restrict__ weight_fragments,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int M, int N, int k64_tiles,
    __half activation_scale, bool has_bias) {
  const int m16 = blockIdx.y;
  const int n64 = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  int total[2][4] = {
      {0, 0, 0, 0},
      {0, 0, 0, 0},
  };
  const int64_t bitmap_base = (int64_t)m16 * k64_tiles;
  const int64_t activation_tile_base = bitmap_base * 32;
  __shared__ __align__(16) uint32_t
      shared_activation[kS81K64PerStage * 32 * 4];
  __shared__ uint8_t shared_bitmap[kS81MaxK64Tiles];

  for (int k64 = threadIdx.x; k64 < k64_tiles;
       k64 += kS81Threads) {
    shared_bitmap[k64] = __ldg(k64_bitmap + bitmap_base + k64);
  }
  __syncthreads();

#pragma unroll 1
  for (int stage = 0; stage < k64_tiles; stage += kS81K64PerStage) {
    const bool stage_active =
        shared_bitmap[stage] != 0 ||
        shared_bitmap[stage + 1] != 0 ||
        shared_bitmap[stage + 2] != 0 ||
        shared_bitmap[stage + 3] != 0;
    if (!stage_active) continue;

    const int load_k64 = threadIdx.x >> 5;
    if (shared_bitmap[stage + load_k64] != 0) {
      const int64_t activation_index =
          (activation_tile_base +
           (int64_t)(stage + load_k64) * 32 + lane) *
          4;
      const uint4 activation = *reinterpret_cast<const uint4*>(
          activation_fragments + activation_index);
      *reinterpret_cast<uint4*>(
          shared_activation + (load_k64 * 32 + lane) * 4) = activation;
    }
    __syncthreads();

#pragma unroll
    for (int local_k64 = 0; local_k64 < kS81K64PerStage;
         ++local_k64) {
      const int k64 = stage + local_k64;
      if (shared_bitmap[k64] == 0) continue;
      const uint4 activation = *reinterpret_cast<const uint4*>(
          shared_activation + (local_k64 * 32 + lane) * 4);
      uint32_t a[4] = {
          activation.x, activation.y, activation.z, activation.w};
#pragma unroll
      for (int local_n8 = 0; local_n8 < 2; ++local_n8) {
        const int n8 = n64 * 8 + warp * 2 + local_n8;
        const int64_t weight_index =
            ((int64_t)n8 * k64_tiles * 32 +
             (int64_t)k64 * 32 + lane) *
            2;
        const uint2 weight = *reinterpret_cast<const uint2*>(
            weight_fragments + weight_index);
        uint32_t b[2] = {weight.x, weight.y};
        s8_mma16x8x64_s4(total[local_n8], a, b);
      }
    }
    __syncthreads();
  }

  const int token0 = m16 * kS81TokenTile + (lane >> 2);
  const int token1 = token0 + 8;
#pragma unroll
  for (int local_n8 = 0; local_n8 < 2; ++local_n8) {
    const int n8 = n64 * 8 + warp * 2 + local_n8;
    const int channel0 = n8 * 8 + (lane & 3) * 2;
    const int channel1 = channel0 + 1;
    const __half scale0 =
        __hmul(activation_scale, weight_scale[channel0]);
    const __half scale1 =
        __hmul(activation_scale, weight_scale[channel1]);
    const __half bias0 =
        has_bias ? bias[channel0] : __ushort_as_half(0);
    const __half bias1 =
        has_bias ? bias[channel1] : __ushort_as_half(0);
    if (token0 < M) {
      const __half value0 = __hadd(
          __hmul(__int2half_rn(total[local_n8][0]), scale0), bias0);
      const __half value1 = __hadd(
          __hmul(__int2half_rn(total[local_n8][1]), scale1), bias1);
      *reinterpret_cast<__half2*>(
          output + (int64_t)token0 * N + channel0) =
          __halves2half2(value0, value1);
    }
    if (token1 < M) {
      const __half value0 = __hadd(
          __hmul(__int2half_rn(total[local_n8][2]), scale0), bias0);
      const __half value1 = __hadd(
          __hmul(__int2half_rn(total[local_n8][3]), scale1), bias1);
      *reinterpret_cast<__half2*>(
          output + (int64_t)token1 * N + channel0) =
          __halves2half2(value0, value1);
    }
  }
}

template <bool ProfilePhases, bool SplitK = false,
          int OutputTile = kS83OutputTile, bool FourM8PerWarp = false>
__global__ void __launch_bounds__(FourM8PerWarp ? 128 :
                                  (OutputTile == 64 ? 256 : 128), 2)
w4a2_sparse_fc2_s83_kernel(
    int* __restrict__ row_headers,
    const int16_t* __restrict__ row_k_indices,
    const uint64_t* __restrict__ row_masks,
    const uint8_t* __restrict__ packed_weight,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int* __restrict__ partial_output,
    int M, int N, int K, int packed_n,
    int partial_stride,
    __half activation_scale, bool has_bias,
    unsigned long long* __restrict__ phase_cycles) {
  const int m32_group = blockIdx.y;
  const int n64_group = blockIdx.x;
  static_assert(!FourM8PerWarp || OutputTile == 64,
                "four-M8-per-warp mode requires an N64 output tile");
  constexpr int kConsumerThreads =
      FourM8PerWarp ? 128 : (OutputTile == 64 ? 256 : 128);
  constexpr int kConsumerWarps = kConsumerThreads / 32;
  constexpr int kN16Tiles = OutputTile / 16;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n16 = warp % kN16Tiles;
  const int m16_pair = warp / kN16Tiles;
  const int valid_subgroups = min(
      kS83Subgroups,
      max(0, (M - m32_group * kS83TokenGroup + kS8TokenGroup - 1) /
                 kS8TokenGroup));

  __shared__ uint64_t shared_masks[kS83KTile];
  __shared__ uint32_t shared_weights[kN16Tiles][kS83KTile][2];
  __shared__ uint32_t
      shared_activation_fragments[kS83K64Stages][4][2][32];
  __shared__ uint32_t
      shared_weight_fragments[kS83K64Stages][kN16Tiles][4][32];

  int total[FourM8PerWarp ? 4 : 2][4] = {};
  unsigned long long profile_metadata = 0;
  unsigned long long profile_weight_gather = 0;
  unsigned long long profile_activation = 0;
  unsigned long long profile_weight_fragment = 0;
  unsigned long long profile_mma = 0;
  unsigned long long profile_epilogue = 0;
  unsigned long long profile_start = 0;

  if constexpr (ProfilePhases) profile_start = clock64();
  const int full_active_count = static_cast<int>(
      static_cast<uint32_t>(row_headers[m32_group]) & kS8RowCountMask);
  const int split = SplitK ? static_cast<int>(blockIdx.z) : 0;
  const int split_begin =
      SplitK ? (full_active_count * split) / 2 : 0;
  const int split_end =
      SplitK ? (full_active_count * (split + 1)) / 2 : full_active_count;
  const int active_count = split_end - split_begin;
  const int64_t row_begin = (int64_t)m32_group * K + split_begin;
  if constexpr (ProfilePhases) {
    profile_metadata += clock64() - profile_start;
  }
  const int tile_count =
      (active_count + kS83KTile - 1) / kS83KTile;

  for (int tile = 0; tile < tile_count; ++tile) {
    if constexpr (ProfilePhases) profile_start = clock64();
    for (int metadata_index = tid; metadata_index < kS83KTile;
         metadata_index += kConsumerThreads) {
      const int active_index = tile * kS83KTile + metadata_index;
      if (active_index < active_count) {
        shared_masks[metadata_index] = row_masks[row_begin + active_index];
      } else {
        shared_masks[metadata_index] = 0u;
      }
    }
    if constexpr (ProfilePhases) {
      profile_metadata += clock64() - profile_start;
      profile_start = clock64();
    }

    // Four adjacent threads gather the four N16 slices for one selected K.
    // The resulting N64 x K64 W4 working set is materialized once per CTA and
    // reused by both M16 warp pairs (four M8 output tiles).
    if constexpr (OutputTile == 64) {
      constexpr int kGatherCopies =
          (2 * kS83KTile) / kConsumerThreads;
#pragma unroll
      for (int copy = 0; copy < kGatherCopies; ++copy) {
        const int linear = tid + copy * kConsumerThreads;
        const int slot = linear >> 1;
        const int destination_n16 = (linear & 1) * 2;
        const int active_index = tile * kS83KTile + slot;
        uint4 packed_row = {0u, 0u, 0u, 0u};
        if (active_index < active_count) {
          const int k = static_cast<int>(
              row_k_indices[row_begin + active_index]);
          const int packed_byte_base =
              n64_group * OutputTile / 2 + destination_n16 * 8;
          packed_row = *reinterpret_cast<const uint4*>(
              packed_weight + (int64_t)k * packed_n + packed_byte_base);
        }
        shared_weights[destination_n16][slot][0] = packed_row.x;
        shared_weights[destination_n16][slot][1] = packed_row.y;
        shared_weights[destination_n16 + 1][slot][0] = packed_row.z;
        shared_weights[destination_n16 + 1][slot][1] = packed_row.w;
      }
    } else {
#pragma unroll
      for (int copy = 0; copy < kS83K64Stages / 2; ++copy) {
        const int slot = tid + copy * kConsumerThreads;
        const int active_index = tile * kS83KTile + slot;
        uint4 packed_row = {0u, 0u, 0u, 0u};
        if (active_index < active_count) {
          const int k = static_cast<int>(
              row_k_indices[row_begin + active_index]);
          const int packed_byte_base = n64_group * OutputTile / 2;
          packed_row = *reinterpret_cast<const uint4*>(
              packed_weight + (int64_t)k * packed_n + packed_byte_base);
        }
        shared_weights[0][slot][0] = packed_row.x;
        shared_weights[0][slot][1] = packed_row.y;
        shared_weights[1][slot][0] = packed_row.z;
        shared_weights[1][slot][1] = packed_row.w;
      }
    }
    __syncthreads();
    if constexpr (ProfilePhases) {
      profile_weight_gather += clock64() - profile_start;
      profile_start = clock64();
    }

    // B depends on M8 but not N16. Four warps build the four M8 fragments
    // once; all four N16 warps in the corresponding M16 pair reuse them.
    if (warp < valid_subgroups) {
      const int subgroup = warp;
      const int token = lane >> 2;
      const int k_lane = lane & 3;
#pragma unroll
      for (int stage = 0; stage < kS83K64Stages; ++stage) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t packed_activation = 0u;
#pragma unroll
          for (int item = 0; item < 8; ++item) {
            const uint64_t mask_pack = shared_masks[
                stage * 64 + half * 32 + k_lane * 8 + item];
            const uint32_t positive = static_cast<uint32_t>(
                (mask_pack >> (subgroup * 16 + token)) & 1u);
            const uint32_t negative = static_cast<uint32_t>(
                (mask_pack >> (subgroup * 16 + 8 + token)) & 1u);
            const uint32_t code =
                positive != 0u ? 1u : (negative != 0u ? 0x0fu : 0u);
            packed_activation |= code << (item * 4);
          }
          shared_activation_fragments[stage][subgroup][half][lane] =
              packed_activation;
        }
      }
    }
    __syncthreads();
    if constexpr (ProfilePhases) {
      profile_activation += clock64() - profile_start;
      profile_start = clock64();
    }

    // A depends on N16 but not M16. The first four warps build it once, then
    // the second M16 warp pair consumes the same fragment from shared memory.
    if (warp < kN16Tiles) {
      const int fragment_n16 = warp;
      const int k_lane = lane & 3;
#pragma unroll
      for (int stage = 0; stage < kS83K64Stages; ++stage) {
        uint32_t a[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t row_low = 0u;
          uint32_t row_high = 0u;
#pragma unroll
          for (int item = 0; item < 8; ++item) {
            const int weight_slot =
                stage * 64 + half * 32 + k_lane * 8 + item;
            const uint32_t packed_low =
                shared_weights[fragment_n16][weight_slot][0];
            const uint32_t packed_high =
                shared_weights[fragment_n16][weight_slot][1];
            const int channel_low = lane >> 2;
            const int channel_high = channel_low + 8;
            row_low |=
                ((packed_low >> (channel_low * 4)) & 0x0fu) << (item * 4);
            row_high |=
                ((packed_high >> ((channel_high - 8) * 4)) & 0x0fu)
                << (item * 4);
          }
          a[half * 2] = row_low;
          a[half * 2 + 1] = row_high;
        }
        shared_weight_fragments[stage][fragment_n16][0][lane] = a[0];
        shared_weight_fragments[stage][fragment_n16][1][lane] = a[1];
        shared_weight_fragments[stage][fragment_n16][2][lane] = a[2];
        shared_weight_fragments[stage][fragment_n16][3][lane] = a[3];
      }
    }
    __syncthreads();
    if constexpr (ProfilePhases) {
      profile_weight_fragment += clock64() - profile_start;
      profile_start = clock64();
    }
#pragma unroll
    for (int stage = 0; stage < kS83K64Stages; ++stage) {
      if constexpr (FourM8PerWarp) {
        uint32_t a[4] = {
            shared_weight_fragments[stage][n16][0][lane],
            shared_weight_fragments[stage][n16][1][lane],
            shared_weight_fragments[stage][n16][2][lane],
            shared_weight_fragments[stage][n16][3][lane],
        };
        #pragma unroll
        for (int subgroup = 0; subgroup < kS83Subgroups; ++subgroup) {
          if (subgroup < valid_subgroups) {
            uint32_t b[2] = {
                shared_activation_fragments[stage][subgroup][0][lane],
                shared_activation_fragments[stage][subgroup][1][lane],
            };
            s8_mma16x8x64_s4(total[subgroup], a, b);
          }
        }
      } else {
        if (m16_pair * 2 < valid_subgroups) {
          uint32_t a[4] = {
              shared_weight_fragments[stage][n16][0][lane],
              shared_weight_fragments[stage][n16][1][lane],
              shared_weight_fragments[stage][n16][2][lane],
              shared_weight_fragments[stage][n16][3][lane],
          };
          uint32_t b0[2] = {
              shared_activation_fragments[stage][m16_pair * 2][0][lane],
              shared_activation_fragments[stage][m16_pair * 2][1][lane],
          };
          s8_mma16x8x64_s4(total[0], a, b0);
          if (m16_pair * 2 + 1 < valid_subgroups) {
            uint32_t b1[2] = {
                shared_activation_fragments[stage][m16_pair * 2 + 1][0][lane],
                shared_activation_fragments[stage][m16_pair * 2 + 1][1][lane],
            };
            s8_mma16x8x64_s4(total[1], a, b1);
          }
        }
      }
    }
    if constexpr (ProfilePhases) {
      profile_mma += clock64() - profile_start;
    }
  }

  if constexpr (ProfilePhases) profile_start = clock64();
  const int channel0 = n64_group * OutputTile + n16 * 16 + (lane >> 2);
  const int channel1 = channel0 + 8;
  const int token_pair = lane & 3;
  if constexpr (FourM8PerWarp) {
#pragma unroll
    for (int subgroup = 0; subgroup < kS83Subgroups; ++subgroup) {
      const int token0 =
          m32_group * kS83TokenGroup + subgroup * kS8TokenGroup +
          token_pair * 2;
      const int token1 = token0 + 1;
      if (channel0 < N) {
        const __half scale0 =
            __hmul(activation_scale, weight_scale[channel0]);
        const __half bias0 =
            has_bias ? bias[channel0] : __ushort_as_half(0);
        if (token0 < M) {
          output[(int64_t)token0 * N + channel0] = __hadd(
              __hmul(__int2half_rn(total[subgroup][0]), scale0), bias0);
        }
        if (token1 < M) {
          output[(int64_t)token1 * N + channel0] = __hadd(
              __hmul(__int2half_rn(total[subgroup][1]), scale0), bias0);
        }
      }
      if (channel1 < N) {
        const __half scale1 =
            __hmul(activation_scale, weight_scale[channel1]);
        const __half bias1 =
            has_bias ? bias[channel1] : __ushort_as_half(0);
        if (token0 < M) {
          output[(int64_t)token0 * N + channel1] = __hadd(
              __hmul(__int2half_rn(total[subgroup][2]), scale1), bias1);
        }
        if (token1 < M) {
          output[(int64_t)token1 * N + channel1] = __hadd(
              __hmul(__int2half_rn(total[subgroup][3]), scale1), bias1);
        }
      }
    }
  } else {
#pragma unroll
  for (int tile_in_pair = 0; tile_in_pair < 2; ++tile_in_pair) {
    const int subgroup = m16_pair * 2 + tile_in_pair;
    const int token0 =
        m32_group * kS83TokenGroup + subgroup * kS8TokenGroup +
        token_pair * 2;
    const int token1 = token0 + 1;
    if constexpr (SplitK) {
      if (channel0 < N) {
        if (token0 < M) {
          partial_output[
              (int64_t)split * partial_stride + (int64_t)token0 * N +
              channel0] = total[tile_in_pair][0];
        }
        if (token1 < M) {
          partial_output[
              (int64_t)split * partial_stride + (int64_t)token1 * N +
              channel0] = total[tile_in_pair][1];
        }
      }
      if (channel1 < N) {
        if (token0 < M) {
          partial_output[
              (int64_t)split * partial_stride + (int64_t)token0 * N +
              channel1] = total[tile_in_pair][2];
        }
        if (token1 < M) {
          partial_output[
              (int64_t)split * partial_stride + (int64_t)token1 * N +
              channel1] = total[tile_in_pair][3];
        }
      }
    } else if (channel0 < N) {
      const __half scale0 =
          __hmul(activation_scale, weight_scale[channel0]);
      const __half bias0 =
          has_bias ? bias[channel0] : __ushort_as_half(0);
      if (token0 < M) {
        output[(int64_t)token0 * N + channel0] =
            __hadd(__hmul(__int2half_rn(total[tile_in_pair][0]), scale0),
                   bias0);
      }
      if (token1 < M) {
        output[(int64_t)token1 * N + channel0] =
            __hadd(__hmul(__int2half_rn(total[tile_in_pair][1]), scale0),
                   bias0);
      }
    }
    if constexpr (!SplitK) {
    if (channel1 < N) {
      const __half scale1 =
          __hmul(activation_scale, weight_scale[channel1]);
      const __half bias1 =
          has_bias ? bias[channel1] : __ushort_as_half(0);
      if (token0 < M) {
        output[(int64_t)token0 * N + channel1] =
            __hadd(__hmul(__int2half_rn(total[tile_in_pair][2]), scale1),
                   bias1);
      }
      if (token1 < M) {
        output[(int64_t)token1 * N + channel1] =
            __hadd(__hmul(__int2half_rn(total[tile_in_pair][3]), scale1),
                   bias1);
      }
    }
    }
  }
  }
  if constexpr (ProfilePhases) {
    profile_epilogue += clock64() - profile_start;
    if (lane == 0) {
      const int64_t warp_index =
          (((int64_t)m32_group * gridDim.x + n64_group) * kConsumerWarps +
           warp) *
          kS83ProfilePhases;
      phase_cycles[warp_index + 0] = profile_metadata;
      phase_cycles[warp_index + 1] = profile_weight_gather;
      phase_cycles[warp_index + 2] = profile_activation;
      phase_cycles[warp_index + 3] = profile_weight_fragment;
      phase_cycles[warp_index + 4] = profile_mma;
      phase_cycles[warp_index + 5] = profile_epilogue;
    }
  }

  if constexpr (!SplitK) {
  if (n64_group == 0 && tid == 0) {
    atomicExch(
        row_headers + m32_group,
        full_active_count << kS8ArchivedRowCountShift);
  }
  }
}

__global__ void s83_splitk_epilogue_kernel(
    const int* __restrict__ partial_output,
    int* __restrict__ row_headers,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int M, int N, int groups, int partial_stride,
    __half activation_scale, bool has_bias) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int elements = M * N;
  if (index < elements) {
    const int channel = index % N;
    const int value =
        partial_output[index] + partial_output[partial_stride + index];
    const __half scale =
        __hmul(activation_scale, weight_scale[channel]);
    const __half channel_bias =
        has_bias ? bias[channel] : __ushort_as_half(0);
    output[index] = __hadd(
        __hmul(__int2half_rn(value), scale), channel_bias);
  }
  if (index < groups) {
    const int active_count = static_cast<int>(
        static_cast<uint32_t>(row_headers[index]) & kS8RowCountMask);
    row_headers[index] = active_count << kS8ArchivedRowCountShift;
  }
}

__global__ void __launch_bounds__(128, 4)
w4a2_sparse_fc2_scalar_kernel(
    const int* __restrict__ counts,
    const uint32_t* __restrict__ entries,
    const uint8_t* __restrict__ packed_weight,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int M, int N, int K, int packed_n, __half activation_scale,
    bool has_bias) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  const int token_group = blockIdx.y;
  const int active_count = counts[token_group];
  __shared__ uint32_t shared_entries[128];
  int accumulator[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int base = 0; base < active_count; base += 128) {
    const int active_index = base + threadIdx.x;
    if (active_index < active_count) {
      shared_entries[threadIdx.x] =
          entries[(int64_t)token_group * K + active_index];
    }
    __syncthreads();
    const int valid = min(128, active_count - base);
    if (channel < N) {
#pragma unroll 4
      for (int item = 0; item < valid; ++item) {
        const uint32_t entry = shared_entries[item];
        const int k = static_cast<int>(entry & kS8EntryKMask);
        const uint8_t packed =
            packed_weight[(int64_t)k * packed_n + (channel >> 1)];
        int weight =
            (channel & 1) ? static_cast<int>(packed >> 4)
                          : static_cast<int>(packed & 0x0f);
        if (weight >= 8) weight -= 16;
        const uint32_t positive = entry >> kS8PositiveShift;
        const uint32_t negative = entry >> kS8NegativeShift;
#pragma unroll
        for (int token = 0; token < 8; ++token) {
          accumulator[token] +=
              weight *
              (static_cast<int>((positive >> token) & 1u) -
               static_cast<int>((negative >> token) & 1u));
        }
      }
    }
    __syncthreads();
  }

  if (channel >= N) return;
  const __half scale =
      __hmul(activation_scale, weight_scale[channel]);
  const __half channel_bias =
      has_bias ? bias[channel] : __ushort_as_half(0);
#pragma unroll
  for (int token = 0; token < 8; ++token) {
    const int row = token_group * 8 + token;
    if (row < M) {
      output[(int64_t)row * N + channel] =
          __hadd(
              __hmul(__int2half_rn(accumulator[token]), scale),
              channel_bias);
    }
  }
}

void check_cuda_int32_tensor(
    const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(
      tensor.is_cuda() && tensor.scalar_type() == torch::kInt32 &&
          tensor.is_contiguous(),
      name, " must be a contiguous CUDA int32 tensor");
}

void check_cuda_int16_tensor(
    const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(
      tensor.is_cuda() && tensor.scalar_type() == torch::kInt16 &&
          tensor.is_contiguous(),
      name, " must be a contiguous CUDA int16 tensor");
}

void check_cuda_int64_tensor(
    const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(
      tensor.is_cuda() && tensor.scalar_type() == torch::kInt64 &&
          tensor.is_contiguous(),
      name, " must be a contiguous CUDA int64 tensor");
}

}  // namespace

torch::Tensor pack_w4_s8_cuda(torch::Tensor qweight) {
  TORCH_CHECK(
      qweight.is_cuda() && qweight.scalar_type() == torch::kInt8 &&
          qweight.is_contiguous() && qweight.dim() == 2,
      "qweight must be a contiguous CUDA int8 [N,K] tensor");
  const int64_t N64 = round_up_s8(qweight.size(0), kS8OutputTile) /
                      kS8OutputTile;
  const int64_t K = qweight.size(1);
  TORCH_CHECK(
      K > 0 && K <= kS8EntryKMask,
      "S8 requires 0 < K <= 4095");
  auto packed = torch::empty(
      {N64, K, kW4Planes, 2},
      qweight.options().dtype(torch::kInt32));
  const int64_t total_warps = N64 * K * kW4Planes * 2;
  constexpr int threads = 256;
  const int64_t blocks = (total_warps * 32 + threads - 1) / threads;
  const c10::cuda::CUDAGuard device_guard(qweight.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(qweight.get_device());
  pack_w4_s8_kmajor_kernel<<<blocks, threads, 0, stream>>>(
      qweight.data_ptr<int8_t>(),
      reinterpret_cast<uint32_t*>(packed.data_ptr<int32_t>()),
      static_cast<int>(qweight.size(0)), static_cast<int>(K),
      static_cast<int>(N64));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}

torch::Tensor pack_w4_s8_int4_cuda(torch::Tensor qweight) {
  TORCH_CHECK(
      qweight.is_cuda() && qweight.scalar_type() == torch::kInt8 &&
          qweight.is_contiguous() && qweight.dim() == 2,
      "qweight must be a contiguous CUDA int8 [N,K] tensor");
  const int64_t N = qweight.size(0);
  const int64_t K = qweight.size(1);
  TORCH_CHECK(
      N > 0 && K > 0 && K <= kS8EntryKMask,
      "S8 INT4 pack requires positive N and 0 < K <= 4095");
  const int64_t packed_n = (N + 1) / 2;
  auto packed = torch::empty(
      {K, packed_n}, qweight.options().dtype(torch::kUInt8));
  const int64_t total = K * packed_n;
  constexpr int threads = 256;
  const int64_t blocks = (total + threads - 1) / threads;
  const c10::cuda::CUDAGuard device_guard(qweight.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(qweight.get_device());
  pack_w4_s8_int4_kernel<<<blocks, threads, 0, stream>>>(
      qweight.data_ptr<int8_t>(), packed.data_ptr<uint8_t>(),
      static_cast<int>(N), static_cast<int>(K),
      static_cast<int>(packed_n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}

torch::Tensor pack_w4_s81_mma_cuda(torch::Tensor qweight) {
  TORCH_CHECK(
      qweight.is_cuda() && qweight.scalar_type() == torch::kInt8 &&
          qweight.is_contiguous() && qweight.dim() == 2,
      "qweight must be a contiguous CUDA int8 [N,K] tensor");
  const int64_t N = qweight.size(0);
  const int64_t K = qweight.size(1);
  TORCH_CHECK(
      N > 0 && N % 64 == 0 && K > 0 && K % kS81KTile == 0,
      "S8.1 MMA pack requires N divisible by 64 and K divisible by 64");
  const int64_t n8_tiles = N / 8;
  const int64_t k64_tiles = K / kS81KTile;
  auto packed = torch::empty(
      {n8_tiles, k64_tiles, 32, 2},
      qweight.options().dtype(torch::kInt32));
  const int64_t total = n8_tiles * k64_tiles * 32;
  constexpr int threads = 256;
  const int64_t blocks = (total + threads - 1) / threads;
  const c10::cuda::CUDAGuard device_guard(qweight.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(qweight.get_device());
  pack_w4_s81_mma_kernel<<<blocks, threads, 0, stream>>>(
      qweight.data_ptr<int8_t>(),
      reinterpret_cast<uint32_t*>(packed.data_ptr<int32_t>()),
      static_cast<int>(N), static_cast<int>(K),
      static_cast<int>(k64_tiles));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return packed;
}

void encode_a2_s8_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor counts, torch::Tensor entries,
    int64_t rows, int64_t in_features) {
  check_cuda_int32_tensor(positive, "positive");
  check_cuda_int32_tensor(negative, "negative");
  check_cuda_int32_tensor(counts, "counts");
  check_cuda_int32_tensor(entries, "entries");
  TORCH_CHECK(
      positive.device() == negative.device() &&
          positive.device() == counts.device() &&
          positive.device() == entries.device(),
      "S8 activation tensors must share one CUDA device");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 in_features must be divisible by 512 and no larger than 4095");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t padded_rows = round_up_s8(rows, kBM);
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      positive.numel() == padded_rows * KW &&
          negative.numel() == padded_rows * KW,
      "S8 P/N fragment storage does not match rows/in_features");
  TORCH_CHECK(
      counts.numel() == groups &&
          entries.numel() == groups * in_features,
      "S8 count/entry workspace has an invalid shape");

  const c10::cuda::CUDAGuard device_guard(positive.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive.get_device());
  encode_a2_s8_kernel<<<groups, 128, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(positive.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(negative.data_ptr<int32_t>()),
      counts.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(entries.data_ptr<int32_t>()),
      static_cast<int>(rows), static_cast<int>(in_features),
      static_cast<int>(KW));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void encode_a2_s83_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, int64_t rows, int64_t in_features) {
  check_cuda_int32_tensor(positive, "positive");
  check_cuda_int32_tensor(negative, "negative");
  check_cuda_int32_tensor(row_headers, "row_headers");
  check_cuda_int16_tensor(row_k_indices, "row_k_indices");
  check_cuda_int64_tensor(row_masks, "row_masks");
  const auto device = positive.device();
  TORCH_CHECK(
      negative.device() == device && row_headers.device() == device &&
          row_k_indices.device() == device && row_masks.device() == device,
      "S8.3 activation tensors must share one CUDA device");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8.3 rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8.3 in_features must be divisible by 512 and <= 4095");
  const int64_t groups =
      (rows + kS83TokenGroup - 1) / kS83TokenGroup;
  const int64_t padded_rows = round_up_s8(rows, kBM);
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      positive.numel() == padded_rows * KW &&
          negative.numel() == padded_rows * KW,
      "S8.3 P/N fragment storage does not match rows/in_features");
  TORCH_CHECK(
      row_headers.numel() == groups &&
          row_k_indices.numel() == groups * in_features &&
          row_masks.numel() == groups * in_features,
      "S8.3 workspace must contain headers[ceil(M/32)], int16 K indices "
      "and int64 masks with capacity ceil(M/32)*K");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive.get_device());
  encode_a2_s83_kernel<<<groups, kS83Threads, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(positive.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(negative.data_ptr<int32_t>()),
      row_headers.data_ptr<int32_t>(), row_k_indices.data_ptr<int16_t>(),
      reinterpret_cast<uint64_t*>(row_masks.data_ptr<int64_t>()),
      static_cast<int>(rows), static_cast<int>(in_features),
      static_cast<int>(KW));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void encode_a2_s8_segmented_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor counts, torch::Tensor entries,
    int64_t rows, int64_t in_features) {
  check_cuda_int32_tensor(positive, "positive");
  check_cuda_int32_tensor(negative, "negative");
  check_cuda_int32_tensor(segment_counts, "segment_counts");
  check_cuda_int32_tensor(segment_entries, "segment_entries");
  check_cuda_int32_tensor(counts, "counts");
  check_cuda_int32_tensor(entries, "entries");
  const auto device = positive.device();
  for (const auto& tensor :
       {negative, segment_counts, segment_entries, counts, entries}) {
    TORCH_CHECK(
        tensor.device() == device,
        "S8 segmented activation tensors must share one CUDA device");
  }
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 segmented rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 segmented in_features must be divisible by 512 and <= 4095");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t padded_rows = round_up_s8(rows, kBM);
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      positive.numel() == padded_rows * KW &&
          negative.numel() == padded_rows * KW,
      "S8 segmented P/N storage has an invalid shape");
  TORCH_CHECK(
      segment_counts.numel() == groups * KW &&
          segment_entries.numel() == groups * KW * 32 &&
          counts.numel() == groups &&
          entries.numel() == groups * in_features,
      "S8 segmented workspace has an invalid shape");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive.get_device());
  const dim3 segment_grid(
      static_cast<unsigned int>(KW),
      static_cast<unsigned int>(groups));
  encode_a2_s8_segments_kernel<<<segment_grid, 32, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(positive.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(negative.data_ptr<int32_t>()),
      segment_counts.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(segment_entries.data_ptr<int32_t>()),
      static_cast<int>(rows), static_cast<int>(in_features),
      static_cast<int>(KW));
  flatten_a2_s8_segments_kernel<<<groups, 128, 0, stream>>>(
      segment_counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(
          segment_entries.data_ptr<int32_t>()),
      counts.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(entries.data_ptr<int32_t>()),
      static_cast<int>(in_features), static_cast<int>(KW));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void flatten_a2_s8_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor counts, torch::Tensor entries,
    int64_t rows, int64_t in_features) {
  check_cuda_int32_tensor(segment_counts, "segment_counts");
  check_cuda_int32_tensor(segment_entries, "segment_entries");
  check_cuda_int32_tensor(counts, "counts");
  check_cuda_int32_tensor(entries, "entries");
  const auto device = segment_counts.device();
  TORCH_CHECK(
      segment_entries.device() == device && counts.device() == device &&
          entries.device() == device,
      "S8 flatten tensors must share one CUDA device");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 flatten rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 flatten in_features must be divisible by 512 and <= 4095");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      segment_counts.numel() == groups * KW &&
          segment_entries.numel() == groups * KW * 32 &&
          counts.numel() == groups &&
          entries.numel() == groups * in_features,
      "S8 flatten workspace has an invalid shape");
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(segment_counts.get_device());
  flatten_a2_s8_segments_kernel<<<groups, 128, 0, stream>>>(
      segment_counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(
          segment_entries.data_ptr<int32_t>()),
      counts.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(entries.data_ptr<int32_t>()),
      static_cast<int>(in_features), static_cast<int>(KW));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s8_out_cuda(
    torch::Tensor counts, torch::Tensor entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(counts, "counts");
  check_cuda_int32_tensor(entries, "entries");
  check_cuda_int32_tensor(packed_weight, "packed_weight");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 in_features must be divisible by 512 and no larger than 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  TORCH_CHECK(
      counts.numel() == groups &&
          entries.numel() == groups * in_features,
      "S8 count/entry storage does not match rows/in_features");
  TORCH_CHECK(
      packed_weight.dim() == 4 &&
          packed_weight.size(0) == out_features / kS8OutputTile &&
          packed_weight.size(1) == in_features &&
          packed_weight.size(2) == kW4Planes &&
          packed_weight.size(3) == 2,
      "S8 packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 bias must be contiguous CUDA float16 [N]");
  }
  const auto device = counts.device();
  TORCH_CHECK(
      entries.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(counts.get_device());
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + kS8ConsumerOutputTile - 1) /
          kS8ConsumerOutputTile),
      static_cast<unsigned int>(groups));
  w4a2_sparse_fc2_kernel<false><<<grid, kS8ConsumerThreads, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(entries.data_ptr<int32_t>()),
      nullptr, nullptr,
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), 0,
      __float2half(static_cast<float>(activation_scale)),
      bias.has_value(), false, nullptr, nullptr, nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s8_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(segment_counts, "segment_counts");
  check_cuda_int32_tensor(segment_entries, "segment_entries");
  check_cuda_int32_tensor(packed_weight, "packed_weight");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 segment rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 segment in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 segment out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 segment activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      segment_counts.numel() == groups * KW &&
          segment_entries.numel() == groups * KW * 32,
      "S8 segment storage has an invalid shape");
  TORCH_CHECK(
      packed_weight.dim() == 4 &&
          packed_weight.size(0) == out_features / kS8OutputTile &&
          packed_weight.size(1) == in_features &&
          packed_weight.size(2) == kW4Planes &&
          packed_weight.size(3) == 2,
      "S8 segment packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 segment weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 segment output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 segment bias must be contiguous CUDA float16 [N]");
  }
  const auto device = segment_counts.device();
  TORCH_CHECK(
      segment_entries.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 segment operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(segment_counts.get_device());
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + kS8ConsumerOutputTile - 1) /
          kS8ConsumerOutputTile),
      static_cast<unsigned int>(groups));
  w4a2_sparse_fc2_kernel<false><<<grid, kS8ConsumerThreads, 0, stream>>>(
      nullptr, nullptr, segment_counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(
          segment_entries.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(KW),
      __float2half(static_cast<float>(activation_scale)),
      bias.has_value(), true, nullptr, nullptr, nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s8_csr_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor csr_row_ptr, torch::Tensor csr_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(segment_counts, "segment_counts");
  check_cuda_int32_tensor(segment_entries, "segment_entries");
  check_cuda_int32_tensor(csr_row_ptr, "csr_row_ptr");
  check_cuda_int32_tensor(csr_entries, "csr_entries");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous(),
      "S8 CSR packed_weight must be contiguous CUDA storage");
  const bool use_s4 = packed_weight.scalar_type() == torch::kUInt8;
  TORCH_CHECK(
      use_s4 || packed_weight.scalar_type() == torch::kInt32,
      "S8 CSR packed_weight must use the BMMA int32 or S4 uint8 layout");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 CSR rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 CSR in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 CSR out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 CSR activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      groups <= 32 && KW <= 128,
      "S8 CSR compactor supports at most 32 M groups and 4096 K columns");
  TORCH_CHECK(
      segment_counts.numel() == groups * KW &&
          segment_entries.numel() == groups * KW * 32,
      "S8 CSR segment storage has an invalid shape");
  TORCH_CHECK(
      csr_row_ptr.numel() == groups + 1 &&
          csr_entries.numel() >= groups * in_features,
      "S8 CSR workspace must contain int32 row_ptr[groups+1] and "
      "entries capacity >= groups*K");
  if (use_s4) {
    TORCH_CHECK(
        packed_weight.dim() == 2 &&
            packed_weight.size(0) == in_features &&
            packed_weight.size(1) == (out_features + 1) / 2,
        "S8 CSR S4 packed weight has an invalid shape");
  } else {
    TORCH_CHECK(
        packed_weight.dim() == 4 &&
            packed_weight.size(0) == out_features / kS8OutputTile &&
            packed_weight.size(1) == in_features &&
            packed_weight.size(2) == kW4Planes &&
            packed_weight.size(3) == 2,
        "S8 CSR BMMA packed weight has an invalid shape");
  }
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 CSR weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 CSR output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 CSR bias must be contiguous CUDA float16 [N]");
  }
  const auto device = segment_counts.device();
  TORCH_CHECK(
      segment_entries.device() == device && csr_row_ptr.device() == device &&
          csr_entries.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 CSR operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(segment_counts.get_device());
  const int* segment_counts_ptr = segment_counts.data_ptr<int32_t>();
  const uint32_t* segment_entries_ptr =
      reinterpret_cast<const uint32_t*>(segment_entries.data_ptr<int32_t>());
  int* csr_row_ptr_ptr = csr_row_ptr.data_ptr<int32_t>();
  uint32_t* csr_entries_ptr =
      reinterpret_cast<uint32_t*>(csr_entries.data_ptr<int32_t>());

  if (groups == 25 && KW == 96) {
    // ViT-B: M=197 -> 25 M8 rows, K=3072 -> 96 K32 segments. Compile-time
    // specialization removes division/modulo and loop-bound overhead.
    s8_segments_to_csr_kernel<25, 96>
        <<<25, kS8ConsumerThreads, 0, stream>>>(
        segment_counts_ptr, segment_entries_ptr, csr_row_ptr_ptr,
        csr_entries_ptr);
  } else {
    s8_segments_to_csr_generic_kernel
        <<<1, kS8ConsumerThreads, 0, stream>>>(
            segment_counts_ptr, segment_entries_ptr, csr_row_ptr_ptr,
            csr_entries_ptr, static_cast<int>(groups), static_cast<int>(KW));
  }

  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + kS8ConsumerOutputTile - 1) /
          kS8ConsumerOutputTile),
      static_cast<unsigned int>(groups));
  if (use_s4) {
    launch_w4a2_sparse_fc2_csr_s4<false>(
        csr_row_ptr_ptr, csr_entries_ptr,
        packed_weight.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
        bias.has_value()
            ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
            : nullptr,
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
        static_cast<int>(rows), static_cast<int>(out_features),
        static_cast<int>(in_features), static_cast<int>(KW),
        static_cast<int>((out_features + 1) / 2),
        __float2half(static_cast<float>(activation_scale)),
        bias.has_value(), nullptr, grid, stream);
  } else {
    w4a2_sparse_fc2_kernel<false, true>
        <<<grid, kS8ConsumerThreads, 0, stream>>>(
            nullptr, nullptr, nullptr, nullptr,
            reinterpret_cast<const uint32_t*>(
                packed_weight.data_ptr<int32_t>()),
            reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
            bias.has_value()
                ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
            static_cast<int>(rows), static_cast<int>(out_features),
            static_cast<int>(in_features), static_cast<int>(KW),
            __float2half(static_cast<float>(activation_scale)),
            bias.has_value(), false, csr_row_ptr_ptr, csr_entries_ptr, nullptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s8_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(row_headers, "row_headers");
  check_cuda_int32_tensor(row_entries, "row_entries");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8 row-slab packed_weight must be contiguous CUDA uint8 [K,N/2]");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 row-slab rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 row-slab in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 row-slab out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 row-slab activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  TORCH_CHECK(
      row_headers.numel() == groups &&
          row_entries.numel() == groups * in_features,
      "S8 row-slab workspace must contain headers[groups] and "
      "entries[groups,K]");
  TORCH_CHECK(
      packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8 row-slab packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 row-slab weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 row-slab output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 row-slab bias must be contiguous CUDA float16 [N]");
  }
  const auto device = row_headers.device();
  TORCH_CHECK(
      row_entries.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 row-slab operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(row_headers.get_device());
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + kS8ConsumerOutputTile - 1) /
          kS8ConsumerOutputTile),
      static_cast<unsigned int>(groups));
  launch_w4a2_sparse_fc2_csr_s4<false, true>(
      row_headers.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(row_entries.data_ptr<int32_t>()),
      packed_weight.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(in_features / 32),
      static_cast<int>((out_features + 1) / 2),
      __float2half(static_cast<float>(activation_scale)), bias.has_value(),
      nullptr, grid, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor profile_w4a2_linear_packed_s8_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(row_headers, "row_headers");
  check_cuda_int32_tensor(row_entries, "row_entries");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8 row-slab profile weight must be contiguous CUDA uint8 [K,N/2]");
  TORCH_CHECK(
      rows > 0 && in_features > 0 &&
          in_features <= kS8EntryKMask && in_features % kBKBits == 0 &&
          out_features > 0 && out_features % kS8OutputTile == 0,
      "S8 row-slab profile shape is unsupported");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  TORCH_CHECK(
      row_headers.numel() == groups &&
          row_entries.numel() == groups * in_features &&
          packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8 row-slab profile storage has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features && output.is_cuda() &&
          output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 row-slab profile scale/output is invalid");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 row-slab profile bias is invalid");
  }
  const auto device = row_headers.device();
  TORCH_CHECK(
      row_entries.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 row-slab profile operands must share one CUDA device");
  const int64_t grid_x =
      (out_features + kS8ConsumerOutputTile - 1) /
      kS8ConsumerOutputTile;
  auto cycles = torch::empty(
      {groups, grid_x, kS8ConsumerWarps, kS8ProfilePhases},
      row_headers.options().dtype(torch::kInt64));
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(row_headers.get_device());
  const dim3 grid(
      static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(groups));
  launch_w4a2_sparse_fc2_csr_s4<true, true>(
      row_headers.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(row_entries.data_ptr<int32_t>()),
      packed_weight.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(in_features / 32),
      static_cast<int>((out_features + 1) / 2),
      __float2half(static_cast<float>(activation_scale)), bias.has_value(),
      reinterpret_cast<unsigned long long*>(cycles.data_ptr<int64_t>()),
      grid, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return cycles;
}

void w4a2_linear_packed_s81_out_cuda(
    torch::Tensor activation_fragments, torch::Tensor k64_bitmap,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(activation_fragments, "activation_fragments");
  check_cuda_int32_tensor(packed_weight, "packed_weight");
  TORCH_CHECK(
      k64_bitmap.is_cuda() && k64_bitmap.is_contiguous() &&
          k64_bitmap.scalar_type() == torch::kUInt8 &&
          k64_bitmap.dim() == 2,
      "S8.1 bitmap must be contiguous CUDA uint8 [M16,K64]");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max() &&
          in_features > 0 && in_features % 256 == 0 &&
          in_features / kS81KTile <= kS81MaxK64Tiles &&
          out_features > 0 && out_features % kS81OutputTile == 0,
      "S8.1 requires positive M, K divisible by 256 and <= 3072, and "
      "N divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8.1 activation_scale must be finite and nonnegative");
  const int64_t padded_rows = round_up_s8(rows, kBM);
  const int64_t m16_tiles = padded_rows / kS81TokenTile;
  const int64_t logical_m16_tiles =
      (rows + kS81TokenTile - 1) / kS81TokenTile;
  const int64_t k64_tiles = in_features / kS81KTile;
  const int64_t n8_tiles = out_features / 8;
  TORCH_CHECK(
      activation_fragments.dim() == 4 &&
          activation_fragments.size(0) == m16_tiles &&
          activation_fragments.size(1) == k64_tiles &&
          activation_fragments.size(2) == 32 &&
          activation_fragments.size(3) == 4,
      "S8.1 activation fragments must have shape [Mpad/16,K/64,32,4]");
  TORCH_CHECK(
      k64_bitmap.size(0) == m16_tiles &&
          k64_bitmap.size(1) == k64_tiles,
      "S8.1 bitmap shape does not match activation fragments");
  TORCH_CHECK(
      packed_weight.dim() == 4 &&
          packed_weight.size(0) == n8_tiles &&
          packed_weight.size(1) == k64_tiles &&
          packed_weight.size(2) == 32 &&
          packed_weight.size(3) == 2,
      "S8.1 packed weight must have shape [N/8,K/64,32,2]");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8.1 weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8.1 output must be contiguous CUDA float16 [M,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8.1 bias must be contiguous CUDA float16 [N]");
  }
  const auto device = activation_fragments.device();
  TORCH_CHECK(
      k64_bitmap.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8.1 operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(activation_fragments.get_device());
  const dim3 grid(
      static_cast<unsigned int>(out_features / kS81OutputTile),
      static_cast<unsigned int>(logical_m16_tiles));
  w4a2_sparse_fc2_s81_k64_kernel<<<grid, kS81Threads, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(
          activation_fragments.data_ptr<int32_t>()),
      k64_bitmap.data_ptr<uint8_t>(),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(k64_tiles),
      __float2half(static_cast<float>(activation_scale)), bias.has_value());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s83_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, torch::Tensor output) {
  check_cuda_int32_tensor(row_headers, "row_headers");
  check_cuda_int16_tensor(row_k_indices, "row_k_indices");
  check_cuda_int64_tensor(row_masks, "row_masks");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8.3 packed_weight must be contiguous CUDA uint8 [K,N/2]");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8.3 rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8.3 in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS83OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8.3 out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8.3 activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS83TokenGroup - 1) / kS83TokenGroup;
  TORCH_CHECK(
      row_headers.numel() == groups &&
          row_k_indices.numel() == groups * in_features &&
          row_masks.numel() == groups * in_features,
      "S8.3 row-slab workspace has an invalid shape");
  TORCH_CHECK(
      packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8.3 packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8.3 weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8.3 output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8.3 bias must be contiguous CUDA float16 [N]");
  }
  const auto device = row_headers.device();
  TORCH_CHECK(
      row_k_indices.device() == device && row_masks.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8.3 operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(row_headers.get_device());
  const int output_tile = s83_output_tile();
  const int consumer_warps = s83_consumer_warps();
  TORCH_CHECK(
      output_tile == 64 || consumer_warps == 8,
      "S8.3 four-warp mode is defined only for M32xN64");
  const dim3 grid(
      static_cast<unsigned int>(out_features / output_tile),
      static_cast<unsigned int>(groups));
  const auto launch = [&](auto output_tile_tag, auto four_warp_tag) {
    constexpr int kOutputTile = decltype(output_tile_tag)::value;
    constexpr bool kFourWarp = decltype(four_warp_tag)::value;
    constexpr int kThreads =
        kFourWarp ? 128 : (kOutputTile == 64 ? 256 : 128);
    w4a2_sparse_fc2_s83_kernel<false, false, kOutputTile, kFourWarp>
        <<<grid, kThreads, 0, stream>>>(
            row_headers.data_ptr<int32_t>(), row_k_indices.data_ptr<int16_t>(),
            reinterpret_cast<const uint64_t*>(row_masks.data_ptr<int64_t>()),
            packed_weight.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
            bias.has_value()
                ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()), nullptr,
            static_cast<int>(rows), static_cast<int>(out_features),
            static_cast<int>(in_features),
            static_cast<int>((out_features + 1) / 2), 0,
            __float2half(static_cast<float>(activation_scale)),
            bias.has_value(), nullptr);
  };
  if (output_tile == 32)
    launch(std::integral_constant<int, 32>{}, std::false_type{});
  else if (consumer_warps == 4)
    launch(std::integral_constant<int, 64>{}, std::true_type{});
  else
    launch(std::integral_constant<int, 64>{}, std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s83_splitk_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, torch::Tensor partial_output,
    torch::Tensor output) {
  check_cuda_int32_tensor(row_headers, "row_headers");
  check_cuda_int16_tensor(row_k_indices, "row_k_indices");
  check_cuda_int64_tensor(row_masks, "row_masks");
  check_cuda_int32_tensor(partial_output, "partial_output");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8.3 split-K weight must be contiguous CUDA uint8 [K,N/2]");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max() &&
          in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0 && out_features > 0 &&
          out_features % kS83OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8.3 split-K shape is unsupported");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8.3 split-K activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS83TokenGroup - 1) / kS83TokenGroup;
  const int64_t padded_rows = groups * kS83TokenGroup;
  const int64_t partial_stride = padded_rows * out_features;
  TORCH_CHECK(
      row_headers.numel() == groups &&
          row_k_indices.numel() == groups * in_features &&
          row_masks.numel() == groups * in_features &&
          packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8.3 split-K metadata or weight shape is invalid");
  TORCH_CHECK(
      partial_output.numel() == 2 * partial_stride,
      "S8.3 split-K partial workspace must have shape [2,ceil(M/32)*32,N]");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features && output.is_cuda() &&
          output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8.3 split-K scale/output is invalid");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8.3 split-K bias must be contiguous CUDA float16 [N]");
  }
  const auto device = row_headers.device();
  TORCH_CHECK(
      row_k_indices.device() == device && row_masks.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && partial_output.device() == device &&
          output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8.3 split-K operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(row_headers.get_device());
  const dim3 grid(
      static_cast<unsigned int>(out_features / kS83OutputTile),
      static_cast<unsigned int>(groups), 2u);
  w4a2_sparse_fc2_s83_kernel<false, true>
      <<<grid, kS83Threads, 0, stream>>>(
          row_headers.data_ptr<int32_t>(), row_k_indices.data_ptr<int16_t>(),
          reinterpret_cast<const uint64_t*>(row_masks.data_ptr<int64_t>()),
          packed_weight.data_ptr<uint8_t>(),
          reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
          bias.has_value()
              ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
              : nullptr,
          reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
          partial_output.data_ptr<int32_t>(), static_cast<int>(rows),
          static_cast<int>(out_features), static_cast<int>(in_features),
          static_cast<int>((out_features + 1) / 2),
          static_cast<int>(partial_stride),
          __float2half(static_cast<float>(activation_scale)), bias.has_value(),
          nullptr);
  constexpr int threads = 256;
  const int64_t elements = rows * out_features;
  const int64_t blocks = (elements + threads - 1) / threads;
  s83_splitk_epilogue_kernel<<<blocks, threads, 0, stream>>>(
      partial_output.data_ptr<int32_t>(), row_headers.data_ptr<int32_t>(),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(groups), static_cast<int>(partial_stride),
      __float2half(static_cast<float>(activation_scale)), bias.has_value());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor profile_w4a2_linear_packed_s83_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, torch::Tensor output) {
  check_cuda_int32_tensor(row_headers, "row_headers");
  check_cuda_int16_tensor(row_k_indices, "row_k_indices");
  check_cuda_int64_tensor(row_masks, "row_masks");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8.3 profile weight must be contiguous CUDA uint8 [K,N/2]");
  TORCH_CHECK(
      rows > 0 && in_features > 0 &&
          in_features <= kS8EntryKMask && in_features % kBKBits == 0 &&
          out_features > 0 && out_features % kS83OutputTile == 0,
      "S8.3 profile shape is unsupported");
  const int64_t groups =
      (rows + kS83TokenGroup - 1) / kS83TokenGroup;
  TORCH_CHECK(
      row_headers.numel() == groups &&
          row_k_indices.numel() == groups * in_features &&
          row_masks.numel() == groups * in_features &&
          packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8.3 profile storage has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features && output.is_cuda() &&
          output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8.3 profile scale/output is invalid");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8.3 profile bias is invalid");
  }
  const auto device = row_headers.device();
  TORCH_CHECK(
      row_k_indices.device() == device && row_masks.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8.3 profile operands must share one CUDA device");
  const int output_tile = s83_output_tile();
  const int requested_consumer_warps = s83_consumer_warps();
  TORCH_CHECK(
      output_tile == 64 || requested_consumer_warps == 8,
      "S8.3 four-warp profile mode is defined only for M32xN64");
  const int64_t grid_x = out_features / output_tile;
  const int consumer_warps =
      output_tile == 64 ? requested_consumer_warps : 4;
  auto cycles = torch::empty(
      {groups, grid_x, consumer_warps, kS83ProfilePhases},
      row_headers.options().dtype(torch::kInt64));
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(row_headers.get_device());
  const dim3 grid(
      static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(groups));
  const auto launch = [&](auto output_tile_tag, auto four_warp_tag) {
    constexpr int kOutputTile = decltype(output_tile_tag)::value;
    constexpr bool kFourWarp = decltype(four_warp_tag)::value;
    constexpr int kThreads =
        kFourWarp ? 128 : (kOutputTile == 64 ? 256 : 128);
    w4a2_sparse_fc2_s83_kernel<true, false, kOutputTile, kFourWarp>
        <<<grid, kThreads, 0, stream>>>(
            row_headers.data_ptr<int32_t>(), row_k_indices.data_ptr<int16_t>(),
            reinterpret_cast<const uint64_t*>(row_masks.data_ptr<int64_t>()),
            packed_weight.data_ptr<uint8_t>(),
            reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
            bias.has_value()
                ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()), nullptr,
            static_cast<int>(rows), static_cast<int>(out_features),
            static_cast<int>(in_features),
            static_cast<int>((out_features + 1) / 2), 0,
            __float2half(static_cast<float>(activation_scale)),
            bias.has_value(), reinterpret_cast<unsigned long long*>(
                                  cycles.data_ptr<int64_t>()));
  };
  if (output_tile == 32)
    launch(std::integral_constant<int, 32>{}, std::false_type{});
  else if (consumer_warps == 4)
    launch(std::integral_constant<int, 64>{}, std::true_type{});
  else
    launch(std::integral_constant<int, 64>{}, std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return cycles;
}

torch::Tensor profile_w4a2_linear_packed_s8_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(segment_counts, "segment_counts");
  check_cuda_int32_tensor(segment_entries, "segment_entries");
  check_cuda_int32_tensor(packed_weight, "packed_weight");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 profile rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 profile in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 profile out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 profile activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t KW = in_features / 32;
  const int64_t grid_x =
      (out_features + kS8ConsumerOutputTile - 1) /
      kS8ConsumerOutputTile;
  TORCH_CHECK(
      segment_counts.numel() == groups * KW &&
          segment_entries.numel() == groups * KW * 32,
      "S8 profile segment storage has an invalid shape");
  TORCH_CHECK(
      packed_weight.dim() == 4 &&
          packed_weight.size(0) == out_features / kS8OutputTile &&
          packed_weight.size(1) == in_features &&
          packed_weight.size(2) == kW4Planes &&
          packed_weight.size(3) == 2,
      "S8 profile packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 profile weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 profile output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 profile bias must be contiguous CUDA float16 [N]");
  }
  const auto device = segment_counts.device();
  TORCH_CHECK(
      segment_entries.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 profile operands must share one CUDA device");

  auto cycles = torch::empty(
      {groups, grid_x, kS8ConsumerWarps, kS8ProfilePhases},
      segment_counts.options().dtype(torch::kInt64));
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(segment_counts.get_device());
  const dim3 grid(
      static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(groups));
  w4a2_sparse_fc2_kernel<true><<<grid, kS8ConsumerThreads, 0, stream>>>(
      nullptr, nullptr, segment_counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(
          segment_entries.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(KW),
      __float2half(static_cast<float>(activation_scale)),
      bias.has_value(), true, nullptr, nullptr,
      reinterpret_cast<unsigned long long*>(cycles.data_ptr<int64_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return cycles;
}

torch::Tensor profile_w4a2_linear_packed_s8_csr_s4_out_cuda(
    torch::Tensor csr_row_ptr, torch::Tensor csr_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(csr_row_ptr, "csr_row_ptr");
  check_cuda_int32_tensor(csr_entries, "csr_entries");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8 CSR S4 profile packed_weight must be contiguous CUDA uint8 ");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 CSR S4 profile rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 CSR S4 profile in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 CSR S4 profile out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 CSR S4 profile activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t grid_x =
      (out_features + kS8ConsumerOutputTile - 1) /
      kS8ConsumerOutputTile;
  TORCH_CHECK(
      csr_row_ptr.numel() == groups + 1 &&
          csr_entries.numel() >= groups * in_features,
      "S8 CSR S4 profile workspace has an invalid shape");
  TORCH_CHECK(
      packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8 CSR S4 profile packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 CSR S4 profile weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 CSR S4 profile output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 CSR S4 profile bias must be contiguous CUDA float16 [N]");
  }
  const auto device = csr_row_ptr.device();
  TORCH_CHECK(
      csr_entries.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 CSR S4 profile operands must share one CUDA device");

  auto cycles = torch::empty(
      {groups, grid_x, kS8ConsumerWarps, kS8ProfilePhases},
      csr_row_ptr.options().dtype(torch::kInt64));
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(csr_row_ptr.get_device());
  const dim3 grid(
      static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(groups));
  launch_w4a2_sparse_fc2_csr_s4<true>(
      csr_row_ptr.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(csr_entries.data_ptr<int32_t>()),
      packed_weight.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(in_features / 32),
      static_cast<int>((out_features + 1) / 2),
      __float2half(static_cast<float>(activation_scale)),
      bias.has_value(),
      reinterpret_cast<unsigned long long*>(cycles.data_ptr<int64_t>()),
      grid, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return cycles;
}

void w4a2_linear_packed_s8_s4_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(segment_counts, "segment_counts");
  check_cuda_int32_tensor(segment_entries, "segment_entries");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2,
      "S8 S4 packed_weight must be contiguous CUDA uint8 [K,ceil(N/2)]");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 S4 rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 S4 in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features % kS8OutputTile == 0 &&
          out_features <= std::numeric_limits<int>::max(),
      "S8 S4 out_features must be divisible by 64");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 S4 activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t KW = in_features / 32;
  TORCH_CHECK(
      segment_counts.numel() == groups * KW &&
          segment_entries.numel() == groups * KW * 32,
      "S8 S4 segment storage has an invalid shape");
  TORCH_CHECK(
      packed_weight.size(0) == in_features &&
          packed_weight.size(1) == (out_features + 1) / 2,
      "S8 S4 packed weight has an invalid shape");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 S4 weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 S4 output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 S4 bias must be contiguous CUDA float16 [N]");
  }
  const auto device = segment_counts.device();
  TORCH_CHECK(
      segment_entries.device() == device &&
          packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 S4 operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(segment_counts.get_device());
  const dim3 grid(
      static_cast<unsigned int>(
          (out_features + kS8ConsumerOutputTile - 1) /
          kS8ConsumerOutputTile),
      static_cast<unsigned int>(groups));
  w4a2_sparse_fc2_s4_kernel<false, false>
      <<<grid, kS8ConsumerThreads, 0, stream>>>(
      segment_counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(
          segment_entries.data_ptr<int32_t>()),
      nullptr, nullptr,
      packed_weight.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(KW),
      static_cast<int>((out_features + 1) / 2),
      __float2half(static_cast<float>(activation_scale)),
      bias.has_value(), nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void w4a2_linear_packed_s8_scalar_out_cuda(
    torch::Tensor counts, torch::Tensor entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output) {
  check_cuda_int32_tensor(counts, "counts");
  check_cuda_int32_tensor(entries, "entries");
  TORCH_CHECK(
      rows > 0 && rows <= std::numeric_limits<int>::max(),
      "S8 scalar rows are outside the CUDA kernel range");
  TORCH_CHECK(
      in_features > 0 && in_features <= kS8EntryKMask &&
          in_features % kBKBits == 0,
      "S8 scalar in_features must be divisible by 512 and <= 4095");
  TORCH_CHECK(
      out_features > 0 && out_features <= std::numeric_limits<int>::max(),
      "S8 scalar out_features are outside the CUDA kernel range");
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0,
      "S8 scalar activation_scale must be finite and nonnegative");
  const int64_t groups =
      (rows + kS8TokenGroup - 1) / kS8TokenGroup;
  const int64_t packed_n = (out_features + 1) / 2;
  TORCH_CHECK(
      counts.numel() == groups &&
          entries.numel() == groups * in_features,
      "S8 scalar count/entry storage has an invalid shape");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2 &&
          packed_weight.size(0) == in_features &&
          packed_weight.size(1) == packed_n,
      "S8 scalar packed weight must be CUDA uint8 [K,ceil(N/2)]");
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == out_features,
      "S8 scalar weight_scale must be contiguous CUDA float16 [N]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kFloat16 &&
          output.numel() == rows * out_features,
      "S8 scalar output must be contiguous CUDA float16 [rows,N]");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == out_features,
        "S8 scalar bias must be contiguous CUDA float16 [N]");
  }
  const auto device = counts.device();
  TORCH_CHECK(
      entries.device() == device && packed_weight.device() == device &&
          weight_scale.device() == device && output.device() == device &&
          (!bias.has_value() || bias->device() == device),
      "S8 scalar operands must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(counts.get_device());
  const dim3 grid(
      static_cast<unsigned int>((out_features + 127) / 128),
      static_cast<unsigned int>(groups));
  w4a2_sparse_fc2_scalar_kernel<<<grid, 128, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      reinterpret_cast<const uint32_t*>(entries.data_ptr<int32_t>()),
      packed_weight.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias.has_value()
          ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      static_cast<int>(rows), static_cast<int>(out_features),
      static_cast<int>(in_features), static_cast<int>(packed_n),
      __float2half(static_cast<float>(activation_scale)),
      bias.has_value());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
