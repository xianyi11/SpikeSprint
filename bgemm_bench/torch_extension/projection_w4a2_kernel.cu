#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "pack.cuh"
#include "projection_w4a2_cuda_api.h"

// Keep this fixed-shape translation unit independent of the large generic
// BMMA template library.  Pulling all of bmma.cuh into nvcc materially raises
// the CUDA-front-end memory peak on an 8 GiB Jetson.
__device__ __forceinline__ void projection_bmma16x8x256(
    int (&accumulator)[4], const uint32_t (&activation)[4],
    const uint32_t (&weight)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(accumulator[0]), "+r"(accumulator[1]),
        "+r"(accumulator[2]), "+r"(accumulator[3])
      : "r"(activation[0]), "r"(activation[1]), "r"(activation[2]),
        "r"(activation[3]), "r"(weight[0]), "r"(weight[1]));
}

namespace {

constexpr int kM = 197;
constexpr int kN = 768;
constexpr int kMpad = 256;
constexpr int kKpad = 1024;
constexpr int kKW = kKpad / 32;
constexpr int kK512Tiles = 2;
constexpr int kK256Tiles = 3;
constexpr int kWeightPlanes = 4;
constexpr int64_t kWeightPlaneWords = static_cast<int64_t>(kN) * kKW;

enum TernaryVariant : int {
  kT0DualHornerM4N2 = 0,
  kT1ComplementHornerM4N2 = 1,
  kT2ComplementReloadM4N2 = 2,
  kT3ComplementHornerM2N4 = 3,
  kT6DualHornerM4N2N48 = 6,
  kT10DualHornerNChunk2M4N2 = 10,
  kT11ProductionM32N64DualHorner = 11,
  kT12BalancedM64N64DualHorner = 12,
  kT13DualHornerM128N64SharedA = 13,
  kT14BalancedM64N64ComplementHorner = 14,
};

template <int WARP_M_, int WARP_N_, int CTA_N_ = 64, int CTA_M_ = 128>
struct Geometry {
  static constexpr int CTA_M = CTA_M_;
  static constexpr int CTA_N = CTA_N_;
  static constexpr int WARP_M = WARP_M_;
  static constexpr int WARP_N = WARP_N_;
  static constexpr int WARPS = WARP_M * WARP_N;
  static constexpr int THREADS = WARPS * 32;
  static constexpr int MT = CTA_M / (WARP_M * 16);
  static constexpr int NT = CTA_N / (WARP_N * 8);
  static constexpr int SUB_NT = NT > 4 ? 4 : NT;
  static constexpr int A_PLANE_STAGE_WORDS = CTA_M * 8;
  static constexpr int W_PLANE_STAGE_WORDS = CTA_N * 8;
  static constexpr int W_STAGE_WORDS = kWeightPlanes * W_PLANE_STAGE_WORDS;
  static constexpr int STAGE_WORDS =
      2 * A_PLANE_STAGE_WORDS + W_STAGE_WORDS;
  static constexpr int STAGES = kK256Tiles;
  static constexpr int SHARED_BYTES =
      STAGES * STAGE_WORDS * static_cast<int>(sizeof(uint32_t));

  static_assert(WARPS == 8, "ternary Projection uses eight warps");
  static_assert(CTA_N % (WARP_N * 8) == 0,
                "CTA_N must divide evenly across warp-N groups");
  static_assert(MT >= 1 && NT >= 1 && NT % SUB_NT == 0,
                "invalid ternary Projection warp tile");
};

using GM4N2 = Geometry<4, 2>;
using GM2N4 = Geometry<2, 4>;
using GM4N2N48 = Geometry<4, 2, 48>;
using GProductionM32N64 = Geometry<2, 4, 64, 32>;
using GBalancedM64N64 = Geometry<4, 2, 64, 64>;

// For signed W4 coefficients {1,2,4,-8}, sum(coefficients)=-1.  Therefore:
//
//   sum_b c_b [popc(P&W_b) + popc(N&~W_b)] + popc(N)
// = sum_b c_b [popc(P&W_b) - popc(N&W_b)].
//
// COMPLEMENT=true uses this identity to retain one accumulator set.  The
// direct control keeps independent positive/negative Horner accumulators.
template <typename G, bool COMPLEMENT, bool CACHE_ACTIVATION,
          int ACCUMULATOR_NT = G::NT>
__global__ void __launch_bounds__(G::THREADS)
projection_w4a2_horner_kernel(
    const uint32_t* __restrict__ positive_fragments,
    const uint32_t* __restrict__ negative_fragments,
    const uint32_t* __restrict__ packed_weight,
    const int32_t* __restrict__ negative_row_counts,
    int32_t* __restrict__ output) {
  static_assert(ACCUMULATOR_NT >= 1 && G::NT % ACCUMULATOR_NT == 0,
                "accumulator N chunk must divide the warp output tile");
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / G::WARP_N;
  const int warp_n = warp - warp_m * G::WARP_N;
  const int cta_row_base = blockIdx.y * G::CTA_M;
  const int cta_col_base = blockIdx.x * G::CTA_N;
  const int storage_m128 = cta_row_base >> 7;
  const int storage_m16_base = (cta_row_base & 127) >> 4;

  extern __shared__ __align__(16) uint32_t shared_words[];

  // The fixed K768 contract makes all three K256 stages resident.  P, N and
  // all four W planes are issued before one wait/barrier pair.
#pragma unroll
  for (int tile = 0; tile < kK256Tiles; ++tile) {
    const int k512 = tile >> 1;
    const int k256_half = tile & 1;
    uint32_t* stage = shared_words + tile * G::STAGE_WORDS;
    uint32_t* stage_positive = stage;
    uint32_t* stage_negative = stage + G::A_PLANE_STAGE_WORDS;
    uint32_t* stage_weight = stage + 2 * G::A_PLANE_STAGE_WORDS;

#pragma unroll
    for (int copy = 0;
         copy < (G::A_PLANE_STAGE_WORDS + 4 * G::THREADS - 1) /
                    (4 * G::THREADS);
         ++copy) {
      const int destination = (tid + copy * G::THREADS) * 4;
      if (destination < G::A_PLANE_STAGE_WORDS) {
        const int local_m16 = destination / 128;
        const int within_m16 = destination - local_m16 * 128;
        if (cta_row_base + local_m16 * 16 < kM) {
          const int source_offset =
              (storage_m16_base + local_m16) * 256 +
              k256_half * 128 + within_m16;
          const int64_t storage_offset =
              static_cast<int64_t>(storage_m128 * kK512Tiles + k512) *
                  FRAG_A_BLOCK +
              source_offset;
          __pipeline_memcpy_async(
              stage_positive + destination,
              positive_fragments + storage_offset, 16);
          __pipeline_memcpy_async(
              stage_negative + destination,
              negative_fragments + storage_offset, 16);
        }
      }
    }

#pragma unroll
    for (int plane = 0; plane < kWeightPlanes; ++plane) {
#pragma unroll
      for (int copy = 0;
           copy < (G::W_PLANE_STAGE_WORDS + 4 * G::THREADS - 1) /
                      (4 * G::THREADS);
           ++copy) {
        const int destination = (tid + copy * G::THREADS) * 4;
        if (destination < G::W_PLANE_STAGE_WORDS) {
          const int local_n8 = destination / 64;
          const int within_n8 = destination - local_n8 * 64;
          const int global_n8 = blockIdx.x * (G::CTA_N / 8) + local_n8;
          const int global_n64 = global_n8 >> 3;
          const int n8_in_n64 = global_n8 & 7;
          const int source_offset =
              (n8_in_n64 * 2 + k256_half) * 64 + within_n8;
          const uint32_t* source = packed_weight +
              static_cast<int64_t>(plane) * kWeightPlaneWords +
              static_cast<int64_t>(global_n64 * kK512Tiles + k512) *
                  FRAG_B_BLOCK +
              source_offset;
          __pipeline_memcpy_async(
              stage_weight + plane * G::W_PLANE_STAGE_WORDS + destination,
              source, 16);
        }
      }
    }
    __pipeline_commit();
  }
  __pipeline_wait_prior(0);
  __syncthreads();

  uint32_t cached_positive[kK256Tiles][G::MT][4];
  uint32_t cached_negative[kK256Tiles][G::MT][4];
  if constexpr (CACHE_ACTIVATION) {
#pragma unroll
    for (int tile = 0; tile < kK256Tiles; ++tile) {
      const uint32_t* stage = shared_words + tile * G::STAGE_WORDS;
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
        const int local_m16 = warp_m * G::MT + i;
        if (cta_row_base + local_m16 * 16 < kM) {
          const uint4 positive = *reinterpret_cast<const uint4*>(
              stage + (local_m16 * 32 + lane) * 4);
          const uint4 negative = *reinterpret_cast<const uint4*>(
              stage + G::A_PLANE_STAGE_WORDS +
              (local_m16 * 32 + lane) * 4);
          cached_positive[tile][i][0] = positive.x;
          cached_positive[tile][i][1] = positive.y;
          cached_positive[tile][i][2] = positive.z;
          cached_positive[tile][i][3] = positive.w;
          cached_negative[tile][i][0] = negative.x;
          cached_negative[tile][i][1] = negative.y;
          cached_negative[tile][i][2] = negative.z;
          cached_negative[tile][i][3] = negative.w;
        }
      }
    }
  }

  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
#pragma unroll
  for (int output_j_base = 0; output_j_base < G::NT;
       output_j_base += ACCUMULATOR_NT) {
    int total[G::MT][ACCUMULATOR_NT][4];
    int negative_total[G::MT][ACCUMULATOR_NT][4];
#pragma unroll
    for (int i = 0; i < G::MT; ++i)
#pragma unroll
      for (int j = 0; j < ACCUMULATOR_NT; ++j)
#pragma unroll
        for (int value = 0; value < 4; ++value) {
          total[i][j][value] = 0;
          if constexpr (!COMPLEMENT) negative_total[i][j][value] = 0;
        }

#pragma unroll
    for (int plane_step = 0; plane_step < kWeightPlanes; ++plane_step) {
      const int plane = kWeightPlanes - 1 - plane_step;
#pragma unroll
      for (int tile = 0; tile < kK256Tiles; ++tile) {
        const uint32_t* stage = shared_words + tile * G::STAGE_WORDS;
        const uint32_t* stage_positive = stage;
        const uint32_t* stage_negative =
            stage + G::A_PLANE_STAGE_WORDS;
        const uint32_t* stage_weight =
            stage + 2 * G::A_PLANE_STAGE_WORDS;
        uint32_t weight[ACCUMULATOR_NT][2];
#pragma unroll
        for (int j = 0; j < ACCUMULATOR_NT; ++j) {
          const int local_n8 =
              warp_n * G::NT + output_j_base + j;
          const uint2 value = *reinterpret_cast<const uint2*>(
              stage_weight + plane * G::W_PLANE_STAGE_WORDS +
              (local_n8 * 32 + lane) * 2);
          weight[j][0] = value.x;
          weight[j][1] = value.y;
        }

#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const int local_m16 = warp_m * G::MT + i;
          const bool valid_m = cta_row_base + local_m16 * 16 < kM;
          uint32_t positive[4];
          uint32_t negative[4];
          if (valid_m) {
            if constexpr (CACHE_ACTIVATION) {
#pragma unroll
              for (int value = 0; value < 4; ++value) {
                positive[value] = cached_positive[tile][i][value];
                negative[value] = cached_negative[tile][i][value];
              }
            } else {
              const uint4 positive_value = *reinterpret_cast<const uint4*>(
                  stage_positive + (local_m16 * 32 + lane) * 4);
              const uint4 negative_value = *reinterpret_cast<const uint4*>(
                  stage_negative + (local_m16 * 32 + lane) * 4);
              positive[0] = positive_value.x;
              positive[1] = positive_value.y;
              positive[2] = positive_value.z;
              positive[3] = positive_value.w;
              negative[0] = negative_value.x;
              negative[1] = negative_value.y;
              negative[2] = negative_value.z;
              negative[3] = negative_value.w;
            }
          }
#pragma unroll
          for (int j = 0; j < ACCUMULATOR_NT; ++j) {
            if (valid_m) {
              projection_bmma16x8x256(total[i][j], positive, weight[j]);
              if constexpr (COMPLEMENT) {
                uint32_t complement_weight[2] = {
                    ~weight[j][0], ~weight[j][1]};
                projection_bmma16x8x256(
                    total[i][j], negative, complement_weight);
              } else {
                projection_bmma16x8x256(
                    negative_total[i][j], negative, weight[j]);
              }
            }
          }
        }
      }

      if (plane_step != kWeightPlanes - 1) {
        const int multiplier = plane_step == 0 ? -2 : 2;
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < ACCUMULATOR_NT; ++j)
#pragma unroll
            for (int value = 0; value < 4; ++value) {
              total[i][j][value] *= multiplier;
              if constexpr (!COMPLEMENT)
                negative_total[i][j][value] *= multiplier;
            }
      }
    }

#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
      const int local_row0 = (warp_m * G::MT + i) * 16 + group;
      const int local_row1 = local_row0 + 8;
      const int row0 = cta_row_base + local_row0;
      const int row1 = cta_row_base + local_row1;
      const int correction0 =
          COMPLEMENT && row0 < kM ? negative_row_counts[row0] : 0;
      const int correction1 =
          COMPLEMENT && row1 < kM ? negative_row_counts[row1] : 0;
#pragma unroll
      for (int j = 0; j < ACCUMULATOR_NT; ++j) {
        const int local_col =
            (warp_n * G::NT + output_j_base + j) * 8 +
            2 * lane_in_group;
        const int col = cta_col_base + local_col;
        int value0 = total[i][j][0] + correction0;
        int value1 = total[i][j][1] + correction0;
        int value2 = total[i][j][2] + correction1;
        int value3 = total[i][j][3] + correction1;
        if constexpr (!COMPLEMENT) {
          value0 -= negative_total[i][j][0];
          value1 -= negative_total[i][j][1];
          value2 -= negative_total[i][j][2];
          value3 -= negative_total[i][j][3];
        }
        if (row0 < kM)
          *reinterpret_cast<int2*>(
              output + static_cast<int64_t>(row0) * kN + col) =
              make_int2(value0, value1);
        if (row1 < kM)
          *reinterpret_cast<int2*>(
              output + static_cast<int64_t>(row1) * kN + col) =
              make_int2(value2, value3);
      }
    }
  }
}

template <typename G, bool COMPLEMENT, bool CACHE_ACTIVATION,
          int ACCUMULATOR_NT = G::NT>
cudaError_t launch(
    const uint32_t* positive_fragments,
    const uint32_t* negative_fragments,
    const uint32_t* packed_weight,
    const int32_t* negative_row_counts,
    int32_t* output,
    cudaStream_t stream) {
  static bool attribute_set = false;
  if (!attribute_set) {
    const cudaError_t error = cudaFuncSetAttribute(
        projection_w4a2_horner_kernel<
            G, COMPLEMENT, CACHE_ACTIVATION, ACCUMULATOR_NT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, G::SHARED_BYTES);
    if (error != cudaSuccess) return error;
    attribute_set = true;
  }
  const dim3 grid(
      (kN + G::CTA_N - 1) / G::CTA_N,
      (kM + G::CTA_M - 1) / G::CTA_M);
  projection_w4a2_horner_kernel<
      G, COMPLEMENT, CACHE_ACTIVATION, ACCUMULATOR_NT>
      <<<grid, G::THREADS, G::SHARED_BYTES, stream>>>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output);
  return cudaGetLastError();
}

cudaError_t dispatch(
    int variant,
    const uint32_t* positive_fragments,
    const uint32_t* negative_fragments,
    const uint32_t* packed_weight,
    const int32_t* negative_row_counts,
    int32_t* output,
    cudaStream_t stream) {
  switch (variant) {
#if defined(PROJECTION_W4A2_COMPLEMENT_M64N64_ONLY)
    case kT14BalancedM64N64ComplementHorner:
      return launch<GBalancedM64N64, true, true>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#elif defined(PROJECTION_W4A2_DUAL_SHARED_A_ONLY)
    case kT13DualHornerM128N64SharedA:
      return launch<GM4N2, false, false>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#elif defined(PROJECTION_W4A2_BALANCED_M64N64_ONLY)
    case kT12BalancedM64N64DualHorner:
      return launch<GBalancedM64N64, false, true>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#elif defined(PROJECTION_W4A2_PRODUCTION_M32N64_ONLY)
    case kT11ProductionM32N64DualHorner:
      return launch<GProductionM32N64, false, true>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#elif defined(PROJECTION_W4A2_DUAL_NCHUNK2_ONLY)
    case kT10DualHornerNChunk2M4N2:
      return launch<GM4N2, false, true, 2>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#elif defined(PROJECTION_W4A2_DUAL_N48_ONLY)
    case kT6DualHornerM4N2N48:
      return launch<GM4N2N48, false, true>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#elif defined(PROJECTION_W4A2_DUAL_ONLY)
    case kT0DualHornerM4N2:
      return launch<GM4N2, false, true>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#else
    case kT1ComplementHornerM4N2:
      return launch<GM4N2, true, true>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output, stream);
#endif
    default:
      return cudaErrorInvalidValue;
  }
}

template <typename G, bool COMPLEMENT, bool CACHE_ACTIVATION,
          int ACCUMULATOR_NT = G::NT>
cudaError_t resource_record(ProjectionW4A2ResourceRecord* record) {
  cudaError_t error = cudaFuncSetAttribute(
      projection_w4a2_horner_kernel<
          G, COMPLEMENT, CACHE_ACTIVATION, ACCUMULATOR_NT>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, G::SHARED_BYTES);
  if (error != cudaSuccess) return error;
  cudaFuncAttributes attributes{};
  error = cudaFuncGetAttributes(
      &attributes,
      projection_w4a2_horner_kernel<
          G, COMPLEMENT, CACHE_ACTIVATION, ACCUMULATOR_NT>);
  if (error != cudaSuccess) return error;
  int active_blocks = 0;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks,
      projection_w4a2_horner_kernel<
          G, COMPLEMENT, CACHE_ACTIVATION, ACCUMULATOR_NT>,
      G::THREADS, G::SHARED_BYTES);
  if (error != cudaSuccess) return error;
  *record = {
      G::THREADS, G::SHARED_BYTES, attributes.numRegs,
      static_cast<int>(attributes.localSizeBytes), active_blocks,
      (kN + G::CTA_N - 1) / G::CTA_N,
      (kM + G::CTA_M - 1) / G::CTA_M, G::CTA_M, G::CTA_N, G::STAGES,
      COMPLEMENT ? 1 : 0, CACHE_ACTIVATION ? 1 : 0,
      attributes.binaryVersion, attributes.ptxVersion};
  return cudaSuccess;
}

cudaError_t dispatch_resources(
    int variant, ProjectionW4A2ResourceRecord* record) {
  switch (variant) {
#if defined(PROJECTION_W4A2_COMPLEMENT_M64N64_ONLY)
    case kT14BalancedM64N64ComplementHorner:
      return resource_record<GBalancedM64N64, true, true>(record);
#elif defined(PROJECTION_W4A2_DUAL_SHARED_A_ONLY)
    case kT13DualHornerM128N64SharedA:
      return resource_record<GM4N2, false, false>(record);
#elif defined(PROJECTION_W4A2_BALANCED_M64N64_ONLY)
    case kT12BalancedM64N64DualHorner:
      return resource_record<GBalancedM64N64, false, true>(record);
#elif defined(PROJECTION_W4A2_PRODUCTION_M32N64_ONLY)
    case kT11ProductionM32N64DualHorner:
      return resource_record<GProductionM32N64, false, true>(record);
#elif defined(PROJECTION_W4A2_DUAL_NCHUNK2_ONLY)
    case kT10DualHornerNChunk2M4N2:
      return resource_record<GM4N2, false, true, 2>(record);
#elif defined(PROJECTION_W4A2_DUAL_N48_ONLY)
    case kT6DualHornerM4N2N48:
      return resource_record<GM4N2N48, false, true>(record);
#elif defined(PROJECTION_W4A2_DUAL_ONLY)
    case kT0DualHornerM4N2:
      return resource_record<GM4N2, false, true>(record);
#else
    case kT1ComplementHornerM4N2:
      return resource_record<GM4N2, true, true>(record);
#endif
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace

cudaError_t launch_projection_w4a2(
    int variant, const uint32_t* positive_fragments,
    const uint32_t* negative_fragments, const uint32_t* packed_weight,
    const int32_t* negative_row_counts, int32_t* output,
    cudaStream_t stream) {
  return dispatch(
      variant, positive_fragments, negative_fragments, packed_weight,
      negative_row_counts, output, stream);
}

cudaError_t get_projection_w4a2_resources(
    int variant, ProjectionW4A2ResourceRecord* record) {
  return dispatch_resources(variant, record);
}
