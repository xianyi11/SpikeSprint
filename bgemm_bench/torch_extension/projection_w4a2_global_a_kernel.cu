#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "pack.cuh"
#include "projection_w4a2_cuda_api.h"

namespace {

constexpr int kM = 197;
constexpr int kN = 768;
constexpr int kK512Tiles = 2;
constexpr int kK256Tiles = 3;
constexpr int kWeightPlanes = 4;
constexpr int kKW = 1024 / 32;
constexpr int64_t kWeightPlaneWords = static_cast<int64_t>(kN) * kKW;
constexpr int kVariant = 5;

struct Geometry {
  static constexpr int CTA_M = 128;
  static constexpr int CTA_N = 64;
  static constexpr int WARP_M = 4;
  static constexpr int WARP_N = 2;
  static constexpr int THREADS = 256;
  static constexpr int MT = 2;
  static constexpr int NT = 4;
  static constexpr int W_PLANE_STAGE_WORDS = CTA_N * 8;
  static constexpr int W_STAGE_WORDS =
      kWeightPlanes * W_PLANE_STAGE_WORDS;
  static constexpr int SHARED_BYTES =
      kK256Tiles * W_STAGE_WORDS * static_cast<int>(sizeof(uint32_t));
};

__device__ __forceinline__ void bmma16x8x256(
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

__device__ __forceinline__ void load_global_v4(
    const uint32_t* pointer, uint32_t (&value)[4]) {
  asm volatile(
      "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(value[0]), "=r"(value[1]), "=r"(value[2]), "=r"(value[3])
      : "l"(pointer)
      : "memory");
}

// Deliberately reload P/N for each W plane.  This trades L2/global activation
// traffic for a one-wave launch: only W is staged, and launch_bounds caps the
// register footprint so three CTAs can coexist on one Orin SM.
__global__ void __launch_bounds__(Geometry::THREADS, 3)
projection_w4a2_global_a_kernel(
    const uint32_t* __restrict__ positive_fragments,
    const uint32_t* __restrict__ negative_fragments,
    const uint32_t* __restrict__ packed_weight,
    const int32_t* __restrict__ negative_row_counts,
    int32_t* __restrict__ output) {
  using G = Geometry;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / G::WARP_N;
  const int warp_n = warp - warp_m * G::WARP_N;
  const int cta_row_base = blockIdx.y * G::CTA_M;
  const int cta_col_base = blockIdx.x * G::CTA_N;
  const int storage_m128 = cta_row_base >> 7;

  extern __shared__ __align__(16) uint32_t shared_weight[];

#pragma unroll
  for (int tile = 0; tile < kK256Tiles; ++tile) {
    const int k512 = tile >> 1;
    const int k256_half = tile & 1;
    uint32_t* stage_weight = shared_weight + tile * G::W_STAGE_WORDS;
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

  int total[G::MT][G::NT][4];
#pragma unroll
  for (int i = 0; i < G::MT; ++i)
#pragma unroll
    for (int j = 0; j < G::NT; ++j)
#pragma unroll
      for (int value = 0; value < 4; ++value) total[i][j][value] = 0;

#pragma unroll
  for (int plane_step = 0; plane_step < kWeightPlanes; ++plane_step) {
    const int plane = kWeightPlanes - 1 - plane_step;
#pragma unroll
    for (int tile = 0; tile < kK256Tiles; ++tile) {
      const int k512 = tile >> 1;
      const int k256_half = tile & 1;
      const uint32_t* stage_weight =
          shared_weight + tile * G::W_STAGE_WORDS;
      uint32_t weight[G::NT][2];
#pragma unroll
      for (int j = 0; j < G::NT; ++j) {
        const int local_n8 = warp_n * G::NT + j;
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
        if (valid_m) {
          const int source_offset =
              local_m16 * 256 + k256_half * 128 + lane * 4;
          const int64_t storage_offset =
              static_cast<int64_t>(storage_m128 * kK512Tiles + k512) *
                  FRAG_A_BLOCK +
              source_offset;
          uint32_t positive[4];
          uint32_t negative[4];
          load_global_v4(positive_fragments + storage_offset, positive);
          load_global_v4(negative_fragments + storage_offset, negative);
#pragma unroll
          for (int j = 0; j < G::NT; ++j) {
            bmma16x8x256(total[i][j], positive, weight[j]);
            const uint32_t complement_weight[2] = {
                ~weight[j][0], ~weight[j][1]};
            bmma16x8x256(total[i][j], negative, complement_weight);
          }
        }
      }
    }

    if (plane_step != kWeightPlanes - 1) {
      const int multiplier = plane_step == 0 ? -2 : 2;
#pragma unroll
      for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int j = 0; j < G::NT; ++j)
#pragma unroll
          for (int value = 0; value < 4; ++value)
            total[i][j][value] *= multiplier;
    }
  }

  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
#pragma unroll
  for (int i = 0; i < G::MT; ++i) {
    const int local_row0 = (warp_m * G::MT + i) * 16 + group;
    const int local_row1 = local_row0 + 8;
    const int row0 = cta_row_base + local_row0;
    const int row1 = cta_row_base + local_row1;
    const int correction0 = row0 < kM ? negative_row_counts[row0] : 0;
    const int correction1 = row1 < kM ? negative_row_counts[row1] : 0;
#pragma unroll
    for (int j = 0; j < G::NT; ++j) {
      const int col = cta_col_base +
          (warp_n * G::NT + j) * 8 + 2 * lane_in_group;
      if (row0 < kM)
        *reinterpret_cast<int2*>(
            output + static_cast<int64_t>(row0) * kN + col) =
            make_int2(
                total[i][j][0] + correction0,
                total[i][j][1] + correction0);
      if (row1 < kM)
        *reinterpret_cast<int2*>(
            output + static_cast<int64_t>(row1) * kN + col) =
            make_int2(
                total[i][j][2] + correction1,
                total[i][j][3] + correction1);
    }
  }
}

cudaError_t set_attribute() {
  return cudaFuncSetAttribute(
      projection_w4a2_global_a_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, Geometry::SHARED_BYTES);
}

}  // namespace

cudaError_t launch_projection_w4a2(
    int variant, const uint32_t* positive_fragments,
    const uint32_t* negative_fragments, const uint32_t* packed_weight,
    const int32_t* negative_row_counts, int32_t* output,
    cudaStream_t stream) {
  if (variant != kVariant) return cudaErrorInvalidValue;
  static bool attribute_set = false;
  if (!attribute_set) {
    const cudaError_t error = set_attribute();
    if (error != cudaSuccess) return error;
    attribute_set = true;
  }
  const dim3 grid(
      (kN + Geometry::CTA_N - 1) / Geometry::CTA_N,
      (kM + Geometry::CTA_M - 1) / Geometry::CTA_M);
  projection_w4a2_global_a_kernel
      <<<grid, Geometry::THREADS, Geometry::SHARED_BYTES, stream>>>(
          positive_fragments, negative_fragments, packed_weight,
          negative_row_counts, output);
  return cudaGetLastError();
}

cudaError_t get_projection_w4a2_resources(
    int variant, ProjectionW4A2ResourceRecord* record) {
  if (variant != kVariant) return cudaErrorInvalidValue;
  cudaError_t error = set_attribute();
  if (error != cudaSuccess) return error;
  cudaFuncAttributes attributes{};
  error = cudaFuncGetAttributes(
      &attributes, projection_w4a2_global_a_kernel);
  if (error != cudaSuccess) return error;
  int active_blocks = 0;
  error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks, projection_w4a2_global_a_kernel,
      Geometry::THREADS, Geometry::SHARED_BYTES);
  if (error != cudaSuccess) return error;
  *record = {
      Geometry::THREADS,
      Geometry::SHARED_BYTES,
      attributes.numRegs,
      static_cast<int>(attributes.localSizeBytes),
      active_blocks,
      (kN + Geometry::CTA_N - 1) / Geometry::CTA_N,
      (kM + Geometry::CTA_M - 1) / Geometry::CTA_M,
      Geometry::CTA_M,
      Geometry::CTA_N,
      kK256Tiles,
      1,
      0,
      attributes.binaryVersion,
      attributes.ptxVersion,
  };
  return cudaSuccess;
}
