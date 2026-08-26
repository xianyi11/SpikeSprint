#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "bmma.cuh"

namespace {

constexpr int kProjectionM = 197;
constexpr int kProjectionN = 768;
constexpr int kProjectionMpad = 256;
constexpr int kProjectionNpad = 768;
constexpr int kProjectionKpad = 1024;
constexpr int kProjectionKW = kProjectionKpad / 32;
constexpr int kK512Tiles = kProjectionKpad / 512;
constexpr int kK256Tiles = 3;
constexpr int kWeightPlanes = 4;
constexpr int64_t kWeightPlaneWords =
    static_cast<int64_t>(kProjectionNpad) * kProjectionKW;

enum ProjectionVariant : int {
  kLegacyTranspose = 0,
  kDirectM32N64 = 1,
  kReuseM32N64 = 2,
  kG1M32N64W4 = 3,
  kG2M32N128W8 = 4,
  kG3M64N64W8 = 5,
  kG4M64N128W4 = 6,
  kG4M64N128W4Stage3 = 7,
  kG3M64N64W8Stage3 = 8,
  kG3M64N64W8NoReuse = 9,
  kG3M64N64W4 = 10,
  kG4M64N128W8M4N2 = 11,
  kG4M64N128W8M2N4 = 12,
  kG5M128N64HornerM4N2 = 13,
  kG6M128N64HornerM2N4 = 14,
};

template <int CTA_M_, int CTA_N_, int WARP_M_, int WARP_N_, int STAGES_>
struct ProjectionGeometry {
  static constexpr int CTA_M = CTA_M_;
  static constexpr int CTA_N = CTA_N_;
  static constexpr int WARP_M = WARP_M_;
  static constexpr int WARP_N = WARP_N_;
  static constexpr int WARPS = WARP_M * WARP_N;
  static constexpr int THREADS = WARPS * 32;
  static constexpr int MT = CTA_M / (WARP_M * 16);
  static constexpr int NT = CTA_N / (WARP_N * 8);
  static constexpr int SUB_NT = NT > 4 ? 4 : NT;
  static constexpr int A_STAGE_WORDS = CTA_M * 8;
  static constexpr int W_PLANE_STAGE_WORDS = CTA_N * 8;
  static constexpr int W_STAGE_WORDS =
      kWeightPlanes * W_PLANE_STAGE_WORDS;
  static constexpr int STAGE_WORDS = A_STAGE_WORDS + W_STAGE_WORDS;
  static constexpr int STAGES = STAGES_;
  static constexpr int STAGE_BYTES = STAGES * STAGE_WORDS * sizeof(uint32_t);

  static_assert(CTA_M == 32 || CTA_M == 64 || CTA_M == 128,
                "Projection CTA M must be 32, 64 or 128");
  static_assert(CTA_N == 64 || CTA_N == 128,
                "Projection CTA N must be 64 or 128");
  static_assert(WARPS == 4 || WARPS == 8,
                "Projection kernel supports four or eight warps");
  static_assert(MT >= 1 && NT >= 1 && NT % SUB_NT == 0,
                "invalid Projection warp tile");
  static_assert(STAGES == 2 || STAGES == 3,
                "Projection pipeline supports two or three stages");
};

using G0 = ProjectionGeometry<32, 64, 2, 4, 2>;
using G1 = ProjectionGeometry<32, 64, 2, 2, 2>;
using G2 = ProjectionGeometry<32, 128, 2, 4, 2>;
using G3 = ProjectionGeometry<64, 64, 4, 2, 2>;
using G4 = ProjectionGeometry<64, 128, 2, 2, 2>;
using G4Stage3 = ProjectionGeometry<64, 128, 2, 2, 3>;
using G3Stage3 = ProjectionGeometry<64, 64, 4, 2, 3>;
using G3W4 = ProjectionGeometry<64, 64, 2, 2, 2>;
using G4W8M4N2 = ProjectionGeometry<64, 128, 4, 2, 2>;
using G4W8M2N4 = ProjectionGeometry<64, 128, 2, 4, 2>;
using G5HornerM4N2 = ProjectionGeometry<128, 64, 4, 2, 3>;
using G6HornerM2N4 = ProjectionGeometry<128, 64, 2, 4, 3>;

template <typename G, bool SHARED_EPILOGUE>
constexpr int projection_shared_bytes() {
  return G::STAGE_BYTES +
      (SHARED_EPILOGUE ? G::CTA_M * G::CTA_N * sizeof(__half) : 0);
}

__device__ __forceinline__ int w4_plane_coefficient(int plane) {
  return plane == 3 ? -8 : (1 << plane);
}

template <typename G, bool REUSE_A, bool FP16_OUTPUT,
          bool SHARED_EPILOGUE>
__global__ void __launch_bounds__(G::THREADS)
projection_w4a1_kernel(
    const uint32_t* __restrict__ positive_fragments,
    const uint32_t* __restrict__ packed_weight,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    int32_t* __restrict__ int_output,
    __half* __restrict__ half_output,
    __half activation_scale, bool has_bias) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / G::WARP_N;
  const int warp_n = warp - warp_m * G::WARP_N;
  const int m_block = blockIdx.y;
  const int n_block = blockIdx.x;

  extern __shared__ uint32_t shared_words[];
  uint32_t* shared_a = shared_words;
  uint32_t* shared_w = shared_words + G::STAGES * G::A_STAGE_WORDS;
  __half* shared_epilogue = reinterpret_cast<__half*>(
      shared_words + G::STAGES * G::STAGE_WORDS);

  const int cta_row_base = m_block * G::CTA_M;
  const int cta_col_base = n_block * G::CTA_N;
  const int storage_m128 = cta_row_base >> 7;
  const int storage_m16_base = (cta_row_base & 127) >> 4;

  const auto issue_k256 = [&](int tile, int stage) {
    const int k512 = tile >> 1;
    const int k256_half = tile & 1;
    uint32_t* stage_a =
        shared_a + stage * G::A_STAGE_WORDS;
    uint32_t* stage_w =
        shared_w + stage * G::W_STAGE_WORDS;

#pragma unroll
    for (int copy = 0;
         copy < (G::A_STAGE_WORDS + 4 * G::THREADS - 1) /
                    (4 * G::THREADS);
         ++copy) {
      const int destination = (tid + copy * G::THREADS) * 4;
      if (destination < G::A_STAGE_WORDS) {
        const int local_m16 = destination / 128;
        const int within_m16 = destination - local_m16 * 128;
        if (cta_row_base + local_m16 * 16 < kProjectionM) {
          const int source_offset =
              (storage_m16_base + local_m16) * 256 +
              k256_half * 128 + within_m16;
          const uint32_t* source = positive_fragments +
              (storage_m128 * kK512Tiles + k512) * FRAG_A_BLOCK +
              source_offset;
          __pipeline_memcpy_async(stage_a + destination, source, 16);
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
          const int global_n8 = n_block * (G::CTA_N / 8) + local_n8;
          const int global_n64 = global_n8 >> 3;
          const int n8_in_n64 = global_n8 & 7;
          const int source_offset =
              (n8_in_n64 * 2 + k256_half) * 64 + within_n8;
          const uint32_t* source = packed_weight +
              static_cast<int64_t>(plane) * kWeightPlaneWords +
              (global_n64 * kK512Tiles + k512) * FRAG_B_BLOCK +
              source_offset;
          __pipeline_memcpy_async(
              stage_w + plane * G::W_PLANE_STAGE_WORDS + destination,
              source, 16);
        }
      }
    }
  };

  int total[G::MT][G::NT][4];
#pragma unroll
  for (int i = 0; i < G::MT; ++i)
#pragma unroll
    for (int j = 0; j < G::NT; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) total[i][j][v] = 0;

  const auto consume_k256 = [&](int stage) {
    const uint32_t* stage_a =
        shared_a + stage * G::A_STAGE_WORDS;
    const uint32_t* stage_w =
        shared_w + stage * G::W_STAGE_WORDS;
    uint32_t a[G::MT][4];

    if constexpr (REUSE_A) {
#pragma unroll
      for (int i = 0; i < G::MT; ++i) {
        const int local_m16 = warp_m * G::MT + i;
        if (cta_row_base + local_m16 * 16 < kProjectionM) {
          const uint4 value = *reinterpret_cast<const uint4*>(
              stage_a + (local_m16 * 32 + lane) * 4);
          a[i][0] = value.x;
          a[i][1] = value.y;
          a[i][2] = value.z;
          a[i][3] = value.w;
        }
      }
    }

#pragma unroll
    for (int plane = 0; plane < kWeightPlanes; ++plane) {
      if constexpr (!REUSE_A) {
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const int local_m16 = warp_m * G::MT + i;
          if (cta_row_base + local_m16 * 16 < kProjectionM) {
            const uint4 value = *reinterpret_cast<const uint4*>(
                stage_a + (local_m16 * 32 + lane) * 4);
            a[i][0] = value.x;
            a[i][1] = value.y;
            a[i][2] = value.z;
            a[i][3] = value.w;
          }
        }
      }

#pragma unroll
      for (int j_base = 0; j_base < G::NT; j_base += G::SUB_NT) {
        uint32_t b[G::SUB_NT][2];
        int partial[G::MT][G::SUB_NT][4];
#pragma unroll
        for (int j = 0; j < G::SUB_NT; ++j) {
          const int local_n8 = warp_n * G::NT + j_base + j;
          const uint2 value = *reinterpret_cast<const uint2*>(
              stage_w + plane * G::W_PLANE_STAGE_WORDS +
              (local_n8 * 32 + lane) * 2);
          b[j][0] = value.x;
          b[j][1] = value.y;
        }
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::SUB_NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v)
              partial[i][j][v] =
                  plane == 0 ? total[i][j_base + j][v] : 0;

#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const int local_m16 = warp_m * G::MT + i;
          const bool valid_m =
              cta_row_base + local_m16 * 16 < kProjectionM;
#pragma unroll
          for (int j = 0; j < G::SUB_NT; ++j) {
            if (valid_m) bmma16x8x256(partial[i][j], a[i], b[j]);
          }
        }

        const int coefficient = w4_plane_coefficient(plane);
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::SUB_NT; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              if (plane == 0)
                total[i][j_base + j][v] = partial[i][j][v];
              else
                total[i][j_base + j][v] +=
                    coefficient * partial[i][j][v];
            }
      }
    }
  };

  if constexpr (G::STAGES == 2) {
    issue_k256(0, 0);
    __pipeline_commit();
#pragma unroll
    for (int tile = 0; tile < kK256Tiles; ++tile) {
      if (tile + 1 < kK256Tiles) {
        issue_k256(tile + 1, (tile + 1) & 1);
        __pipeline_commit();
        __pipeline_wait_prior(1);
      } else {
        __pipeline_wait_prior(0);
      }
      __syncthreads();
      consume_k256(tile & 1);
      __syncthreads();
    }
  } else {
    issue_k256(0, 0);
    __pipeline_commit();
    issue_k256(1, 1);
    __pipeline_commit();
#pragma unroll
    for (int tile = 0; tile < kK256Tiles; ++tile) {
      if (tile + 2 < kK256Tiles) {
        __pipeline_wait_prior(1);
        __syncthreads();
        issue_k256(tile + 2, tile + 2);
        __pipeline_commit();
      } else if (tile + 1 < kK256Tiles) {
        __pipeline_wait_prior(1);
        __syncthreads();
      } else {
        __pipeline_wait_prior(0);
        __syncthreads();
      }
      consume_k256(tile);
      __syncthreads();
    }
  }

  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const __half2 activation_scale2 = __halves2half2(
      activation_scale, activation_scale);
  const __half zero = __float2half(0.0f);
  const __half2 zero2 = __halves2half2(zero, zero);

  if constexpr (SHARED_EPILOGUE) __syncthreads();
#pragma unroll
  for (int i = 0; i < G::MT; ++i) {
#pragma unroll
    for (int j = 0; j < G::NT; ++j) {
      const int local_row0 =
          (warp_m * G::MT + i) * 16 + group;
      const int local_row1 = local_row0 + 8;
      const int local_col =
          (warp_n * G::NT + j) * 8 + 2 * lane_in_group;
      const int row0 = cta_row_base + local_row0;
      const int row1 = cta_row_base + local_row1;
      const int col = cta_col_base + local_col;

      if constexpr (FP16_OUTPUT) {
        const __half2 scale2 = __hmul2(
            activation_scale2,
            *reinterpret_cast<const __half2*>(weight_scale + col));
        const __half2 bias2 = has_bias
            ? *reinterpret_cast<const __half2*>(bias + col)
            : zero2;
        if (row0 < kProjectionM) {
          const __half2 integers = __halves2half2(
              __int2half_rn(total[i][j][0]),
              __int2half_rn(total[i][j][1]));
          const __half2 value = __hadd2(__hmul2(integers, scale2), bias2);
          if constexpr (SHARED_EPILOGUE)
            *reinterpret_cast<__half2*>(
                shared_epilogue + local_row0 * G::CTA_N + local_col) = value;
          else
            *reinterpret_cast<__half2*>(
                half_output + static_cast<int64_t>(row0) * kProjectionN + col) =
                value;
        }
        if (row1 < kProjectionM) {
          const __half2 integers = __halves2half2(
              __int2half_rn(total[i][j][2]),
              __int2half_rn(total[i][j][3]));
          const __half2 value = __hadd2(__hmul2(integers, scale2), bias2);
          if constexpr (SHARED_EPILOGUE)
            *reinterpret_cast<__half2*>(
                shared_epilogue + local_row1 * G::CTA_N + local_col) = value;
          else
            *reinterpret_cast<__half2*>(
                half_output + static_cast<int64_t>(row1) * kProjectionN + col) =
                value;
        }
      } else {
        if (row0 < kProjectionM)
          *reinterpret_cast<int2*>(
              int_output + static_cast<int64_t>(row0) * kProjectionN + col) =
              make_int2(total[i][j][0], total[i][j][1]);
        if (row1 < kProjectionM)
          *reinterpret_cast<int2*>(
              int_output + static_cast<int64_t>(row1) * kProjectionN + col) =
              make_int2(total[i][j][2], total[i][j][3]);
      }
    }
  }

  if constexpr (SHARED_EPILOGUE) {
    __syncthreads();
    constexpr int kHalf2Items = G::CTA_M * G::CTA_N / 2;
    for (int item = tid; item < kHalf2Items; item += G::THREADS) {
      const int local_element = item * 2;
      const int local_row = local_element / G::CTA_N;
      const int local_col = local_element - local_row * G::CTA_N;
      const int row = cta_row_base + local_row;
      const int col = cta_col_base + local_col;
      if (row < kProjectionM) {
        *reinterpret_cast<__half2*>(
            half_output + static_cast<int64_t>(row) * kProjectionN + col) =
            *reinterpret_cast<const __half2*>(
                shared_epilogue + local_row * G::CTA_N + local_col);
      }
    }
  }
}

// Fixed-K768 Projection mainloop.  All three K256 stages are made resident
// before computation, so one CTA barrier is sufficient.  Processing the W4
// planes from sign to least-significant bit permits Horner accumulation:
//
//   C = (((-2 * P3 + P2) * 2 + P1) * 2 + P0)
//
// BMMA can therefore accumulate each next plane directly into the same C
// fragment.  This avoids both four live plane accumulators and the old
// per-K-tile bit-plane recombination.
template <typename G, bool FP16_OUTPUT>
__global__ void __launch_bounds__(G::THREADS)
projection_w4a1_horner_kernel(
    const uint32_t* __restrict__ positive_fragments,
    const uint32_t* __restrict__ packed_weight,
    const __half* __restrict__ weight_scale,
    const __half* __restrict__ bias,
    int32_t* __restrict__ int_output,
    __half* __restrict__ half_output,
    __half activation_scale, bool has_bias) {
  static_assert(G::CTA_M == 128 && G::CTA_N == 64 && G::STAGES == 3,
                "Horner Projection requires M128xN64 with three K stages");
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / G::WARP_N;
  const int warp_n = warp - warp_m * G::WARP_N;
  const int m_block = blockIdx.y;
  const int n_block = blockIdx.x;
  const int cta_row_base = m_block * G::CTA_M;
  const int cta_col_base = n_block * G::CTA_N;
  const int storage_m128 = cta_row_base >> 7;

  extern __shared__ __align__(16) uint32_t shared_words[];

  // K is fixed at 768, so retain K0/K1/K2 concurrently and synchronize once.
#pragma unroll
  for (int tile = 0; tile < kK256Tiles; ++tile) {
    const int k512 = tile >> 1;
    const int k256_half = tile & 1;
    uint32_t* stage = shared_words + tile * G::STAGE_WORDS;
    uint32_t* stage_a = stage;
    uint32_t* stage_w = stage + G::A_STAGE_WORDS;

#pragma unroll
    for (int copy = 0;
         copy < (G::A_STAGE_WORDS + 4 * G::THREADS - 1) /
                    (4 * G::THREADS);
         ++copy) {
      const int destination = (tid + copy * G::THREADS) * 4;
      if (destination < G::A_STAGE_WORDS) {
        const int local_m16 = destination / 128;
        const int within_m16 = destination - local_m16 * 128;
        if (cta_row_base + local_m16 * 16 < kProjectionM) {
          const int source_offset =
              local_m16 * 256 + k256_half * 128 + within_m16;
          const uint32_t* source = positive_fragments +
              (storage_m128 * kK512Tiles + k512) * FRAG_A_BLOCK +
              source_offset;
          __pipeline_memcpy_async(stage_a + destination, source, 16);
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
          const int global_n8 = n_block * (G::CTA_N / 8) + local_n8;
          const int global_n64 = global_n8 >> 3;
          const int n8_in_n64 = global_n8 & 7;
          const int source_offset =
              (n8_in_n64 * 2 + k256_half) * 64 + within_n8;
          const uint32_t* source = packed_weight +
              static_cast<int64_t>(plane) * kWeightPlaneWords +
              (global_n64 * kK512Tiles + k512) * FRAG_B_BLOCK +
              source_offset;
          __pipeline_memcpy_async(
              stage_w + plane * G::W_PLANE_STAGE_WORDS + destination,
              source, 16);
        }
      }
    }
    __pipeline_commit();
  }
  __pipeline_wait_prior(0);
  __syncthreads();

  // Cache every A fragment once.  Relative to four independent plane
  // accumulators this spends a small, bounded 3*MT*4 registers and preserves
  // a single accumulator set throughout the mainloop.
  uint32_t a[kK256Tiles][G::MT][4];
#pragma unroll
  for (int tile = 0; tile < kK256Tiles; ++tile) {
    const uint32_t* stage_a = shared_words + tile * G::STAGE_WORDS;
#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
      const int local_m16 = warp_m * G::MT + i;
      if (cta_row_base + local_m16 * 16 < kProjectionM) {
        const uint4 value = *reinterpret_cast<const uint4*>(
            stage_a + (local_m16 * 32 + lane) * 4);
        a[tile][i][0] = value.x;
        a[tile][i][1] = value.y;
        a[tile][i][2] = value.z;
        a[tile][i][3] = value.w;
      }
    }
  }

  int total[G::MT][G::NT][4];
#pragma unroll
  for (int i = 0; i < G::MT; ++i)
#pragma unroll
    for (int j = 0; j < G::NT; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) total[i][j][v] = 0;

  // Plane order 3,2,1,0 implements signed-int4 Horner accumulation with
  // three coefficient operations per output instead of three per K tile.
#pragma unroll
  for (int plane_step = 0; plane_step < kWeightPlanes; ++plane_step) {
    constexpr int kLastPlane = kWeightPlanes - 1;
    const int plane = kLastPlane - plane_step;
#pragma unroll
    for (int tile = 0; tile < kK256Tiles; ++tile) {
      const uint32_t* stage_w =
          shared_words + tile * G::STAGE_WORDS + G::A_STAGE_WORDS;
#pragma unroll
      for (int j_base = 0; j_base < G::NT; j_base += G::SUB_NT) {
        uint32_t b[G::SUB_NT][2];
#pragma unroll
        for (int j = 0; j < G::SUB_NT; ++j) {
          const int local_n8 = warp_n * G::NT + j_base + j;
          const uint2 value = *reinterpret_cast<const uint2*>(
              stage_w + plane * G::W_PLANE_STAGE_WORDS +
              (local_n8 * 32 + lane) * 2);
          b[j][0] = value.x;
          b[j][1] = value.y;
        }
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          const int local_m16 = warp_m * G::MT + i;
          const bool valid_m =
              cta_row_base + local_m16 * 16 < kProjectionM;
#pragma unroll
          for (int j = 0; j < G::SUB_NT; ++j) {
            if (valid_m)
              bmma16x8x256(
                  total[i][j_base + j], a[tile][i], b[j]);
          }
        }
      }
    }

    if (plane_step != kLastPlane) {
      const int multiplier = plane_step == 0 ? -2 : 2;
#pragma unroll
      for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int j = 0; j < G::NT; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v)
            total[i][j][v] *= multiplier;
    }
  }

  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const __half2 activation_scale2 = __halves2half2(
      activation_scale, activation_scale);
  const __half zero = __float2half(0.0f);
  const __half2 zero2 = __halves2half2(zero, zero);
#pragma unroll
  for (int i = 0; i < G::MT; ++i) {
#pragma unroll
    for (int j = 0; j < G::NT; ++j) {
      const int local_row0 =
          (warp_m * G::MT + i) * 16 + group;
      const int local_row1 = local_row0 + 8;
      const int local_col =
          (warp_n * G::NT + j) * 8 + 2 * lane_in_group;
      const int row0 = cta_row_base + local_row0;
      const int row1 = cta_row_base + local_row1;
      const int col = cta_col_base + local_col;

      if constexpr (FP16_OUTPUT) {
        const __half2 scale2 = __hmul2(
            activation_scale2,
            *reinterpret_cast<const __half2*>(weight_scale + col));
        const __half2 bias2 = has_bias
            ? *reinterpret_cast<const __half2*>(bias + col)
            : zero2;
        if (row0 < kProjectionM) {
          const __half2 integers = __halves2half2(
              __int2half_rn(total[i][j][0]),
              __int2half_rn(total[i][j][1]));
          *reinterpret_cast<__half2*>(
              half_output + static_cast<int64_t>(row0) * kProjectionN + col) =
              __hadd2(__hmul2(integers, scale2), bias2);
        }
        if (row1 < kProjectionM) {
          const __half2 integers = __halves2half2(
              __int2half_rn(total[i][j][2]),
              __int2half_rn(total[i][j][3]));
          *reinterpret_cast<__half2*>(
              half_output + static_cast<int64_t>(row1) * kProjectionN + col) =
              __hadd2(__hmul2(integers, scale2), bias2);
        }
      } else {
        if (row0 < kProjectionM)
          *reinterpret_cast<int2*>(
              int_output + static_cast<int64_t>(row0) * kProjectionN + col) =
              make_int2(total[i][j][0], total[i][j][1]);
        if (row1 < kProjectionM)
          *reinterpret_cast<int2*>(
              int_output + static_cast<int64_t>(row1) * kProjectionN + col) =
              make_int2(total[i][j][2], total[i][j][3]);
      }
    }
  }
}

template <typename G, bool FP16_OUTPUT>
void launch_projection_horner(
    const uint32_t* positive_fragments,
    const uint32_t* packed_weight,
    const __half* weight_scale,
    const __half* bias,
    int32_t* int_output,
    __half* half_output,
    __half activation_scale,
    bool has_bias,
    cudaStream_t stream) {
  constexpr int kSharedBytes = G::STAGE_BYTES;
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        projection_w4a1_horner_kernel<G, FP16_OUTPUT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  const dim3 grid(
      (kProjectionN + G::CTA_N - 1) / G::CTA_N,
      (kProjectionM + G::CTA_M - 1) / G::CTA_M);
  projection_w4a1_horner_kernel<G, FP16_OUTPUT>
      <<<grid, G::THREADS, kSharedBytes, stream>>>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias);
}

template <typename G, bool REUSE_A, bool FP16_OUTPUT,
          bool SHARED_EPILOGUE>
void launch_projection(
    const uint32_t* positive_fragments,
    const uint32_t* packed_weight,
    const __half* weight_scale,
    const __half* bias,
    int32_t* int_output,
    __half* half_output,
    __half activation_scale,
    bool has_bias,
    cudaStream_t stream) {
  constexpr int kSharedBytes =
      projection_shared_bytes<G, SHARED_EPILOGUE>();
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        projection_w4a1_kernel<G, REUSE_A, FP16_OUTPUT, SHARED_EPILOGUE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  const dim3 grid(
      (kProjectionN + G::CTA_N - 1) / G::CTA_N,
      (kProjectionM + G::CTA_M - 1) / G::CTA_M);
  projection_w4a1_kernel<G, REUSE_A, FP16_OUTPUT, SHARED_EPILOGUE>
      <<<grid, G::THREADS, kSharedBytes, stream>>>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias);
}

template <bool FP16_OUTPUT>
void dispatch_projection(
    int variant,
    const uint32_t* positive_fragments,
    const uint32_t* packed_weight,
    const __half* weight_scale,
    const __half* bias,
    int32_t* int_output,
    __half* half_output,
    __half activation_scale,
    bool has_bias,
    cudaStream_t stream) {
  switch (variant) {
    case kLegacyTranspose:
      TORCH_CHECK(FP16_OUTPUT,
                  "legacy shared epilogue is only defined for FP16 output");
      launch_projection<G0, false, FP16_OUTPUT, true>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kDirectM32N64:
      launch_projection<G0, false, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kReuseM32N64:
      launch_projection<G0, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG1M32N64W4:
      launch_projection<G1, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG2M32N128W8:
      launch_projection<G2, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG3M64N64W8:
      launch_projection<G3, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG4M64N128W4:
      launch_projection<G4, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG4M64N128W4Stage3:
      launch_projection<G4Stage3, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG3M64N64W8Stage3:
      launch_projection<G3Stage3, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG3M64N64W8NoReuse:
      launch_projection<G3, false, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG3M64N64W4:
      launch_projection<G3W4, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG4M64N128W8M4N2:
      launch_projection<G4W8M4N2, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG4M64N128W8M2N4:
      launch_projection<G4W8M2N4, true, FP16_OUTPUT, false>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG5M128N64HornerM4N2:
      launch_projection_horner<G5HornerM4N2, FP16_OUTPUT>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    case kG6M128N64HornerM2N4:
      launch_projection_horner<G6HornerM2N4, FP16_OUTPUT>(
          positive_fragments, packed_weight, weight_scale, bias,
          int_output, half_output, activation_scale, has_bias, stream);
      return;
    default:
      TORCH_CHECK(false, "unknown Projection W4A1 variant: ", variant);
  }
}

void validate_common(
    const torch::Tensor& positive_fragments,
    const torch::Tensor& packed_weight,
    const torch::Tensor& output,
    torch::ScalarType output_type) {
  TORCH_CHECK(
      positive_fragments.is_cuda() && positive_fragments.is_contiguous() &&
          positive_fragments.scalar_type() == torch::kInt32 &&
          positive_fragments.numel() ==
              static_cast<int64_t>(kProjectionMpad) * kProjectionKW,
      "positive_fragments must be the packed contiguous CUDA INT32 "
      "Projection activation");
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kInt32 &&
          packed_weight.dim() == 2 && packed_weight.size(0) == kWeightPlanes &&
          packed_weight.size(1) == kWeightPlaneWords,
      "packed_weight must be contiguous CUDA INT32 [4, 768*32]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == output_type && output.dim() == 2 &&
          output.size(0) == kProjectionM && output.size(1) == kProjectionN,
      "output must be contiguous CUDA [197,768] with the requested dtype");
  TORCH_CHECK(
      positive_fragments.device() == packed_weight.device() &&
          positive_fragments.device() == output.device(),
      "Projection tensors must share one CUDA device");
}

template <typename G, bool REUSE_A, bool FP16_OUTPUT,
          bool SHARED_EPILOGUE>
std::vector<int64_t> resource_record(int variant) {
  constexpr int kSharedBytes =
      projection_shared_bytes<G, SHARED_EPILOGUE>();
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      projection_w4a1_kernel<G, REUSE_A, FP16_OUTPUT, SHARED_EPILOGUE>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
  cudaFuncAttributes attributes{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &attributes,
      projection_w4a1_kernel<G, REUSE_A, FP16_OUTPUT, SHARED_EPILOGUE>));
  int active_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks,
      projection_w4a1_kernel<G, REUSE_A, FP16_OUTPUT, SHARED_EPILOGUE>,
      G::THREADS, kSharedBytes));
  return {
      variant,
      FP16_OUTPUT ? 1 : 0,
      G::THREADS,
      kSharedBytes,
      attributes.numRegs,
      static_cast<int64_t>(attributes.localSizeBytes),
      active_blocks,
      (kProjectionN + G::CTA_N - 1) / G::CTA_N,
      (kProjectionM + G::CTA_M - 1) / G::CTA_M,
      G::CTA_M,
      G::CTA_N,
      G::STAGES,
      attributes.binaryVersion,
      attributes.ptxVersion,
  };
}

template <typename G, bool FP16_OUTPUT>
std::vector<int64_t> horner_resource_record(int variant) {
  constexpr int kSharedBytes = G::STAGE_BYTES;
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      projection_w4a1_horner_kernel<G, FP16_OUTPUT>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
  cudaFuncAttributes attributes{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &attributes, projection_w4a1_horner_kernel<G, FP16_OUTPUT>));
  int active_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks, projection_w4a1_horner_kernel<G, FP16_OUTPUT>,
      G::THREADS, kSharedBytes));
  return {
      variant,
      FP16_OUTPUT ? 1 : 0,
      G::THREADS,
      kSharedBytes,
      attributes.numRegs,
      static_cast<int64_t>(attributes.localSizeBytes),
      active_blocks,
      (kProjectionN + G::CTA_N - 1) / G::CTA_N,
      (kProjectionM + G::CTA_M - 1) / G::CTA_M,
      G::CTA_M,
      G::CTA_N,
      G::STAGES,
      attributes.binaryVersion,
      attributes.ptxVersion,
  };
}

template <bool FP16_OUTPUT>
std::vector<int64_t> dispatch_resources(int variant) {
  switch (variant) {
    case kLegacyTranspose:
      TORCH_CHECK(FP16_OUTPUT,
                  "legacy shared epilogue is only defined for FP16 output");
      return resource_record<G0, false, FP16_OUTPUT, true>(variant);
    case kDirectM32N64:
      return resource_record<G0, false, FP16_OUTPUT, false>(variant);
    case kReuseM32N64:
      return resource_record<G0, true, FP16_OUTPUT, false>(variant);
    case kG1M32N64W4:
      return resource_record<G1, true, FP16_OUTPUT, false>(variant);
    case kG2M32N128W8:
      return resource_record<G2, true, FP16_OUTPUT, false>(variant);
    case kG3M64N64W8:
      return resource_record<G3, true, FP16_OUTPUT, false>(variant);
    case kG4M64N128W4:
      return resource_record<G4, true, FP16_OUTPUT, false>(variant);
    case kG4M64N128W4Stage3:
      return resource_record<G4Stage3, true, FP16_OUTPUT, false>(variant);
    case kG3M64N64W8Stage3:
      return resource_record<G3Stage3, true, FP16_OUTPUT, false>(variant);
    case kG3M64N64W8NoReuse:
      return resource_record<G3, false, FP16_OUTPUT, false>(variant);
    case kG3M64N64W4:
      return resource_record<G3W4, true, FP16_OUTPUT, false>(variant);
    case kG4M64N128W8M4N2:
      return resource_record<G4W8M4N2, true, FP16_OUTPUT, false>(variant);
    case kG4M64N128W8M2N4:
      return resource_record<G4W8M2N4, true, FP16_OUTPUT, false>(variant);
    case kG5M128N64HornerM4N2:
      return horner_resource_record<G5HornerM4N2, FP16_OUTPUT>(variant);
    case kG6M128N64HornerM2N4:
      return horner_resource_record<G6HornerM2N4, FP16_OUTPUT>(variant);
    default:
      TORCH_CHECK(false, "unknown Projection W4A1 variant: ", variant);
  }
}

}  // namespace

void projection_w4a1_gemm_out_cuda(
    torch::Tensor positive_fragments, torch::Tensor packed_weight,
    torch::Tensor output, int64_t variant) {
  validate_common(
      positive_fragments, packed_weight, output, torch::kInt32);
  TORCH_CHECK(variant != kLegacyTranspose,
              "variant 0 is an FP16 shared-epilogue control only");
  const c10::cuda::CUDAGuard guard(positive_fragments.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive_fragments.get_device());
  dispatch_projection<false>(
      static_cast<int>(variant),
      reinterpret_cast<const uint32_t*>(
          positive_fragments.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      nullptr, nullptr, output.data_ptr<int32_t>(), nullptr,
      __float2half(1.0f), false, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void projection_w4a1_linear_out_cuda(
    torch::Tensor positive_fragments, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor output, double activation_scale, int64_t variant) {
  validate_common(
      positive_fragments, packed_weight, output, torch::kFloat16);
  TORCH_CHECK(
      weight_scale.is_cuda() && weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat16 &&
          weight_scale.numel() == kProjectionN &&
          weight_scale.device() == positive_fragments.device(),
      "weight_scale must be contiguous CUDA FP16 [768]");
  const __half* bias_pointer = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_cuda() && bias->is_contiguous() &&
            bias->scalar_type() == torch::kFloat16 &&
            bias->numel() == kProjectionN &&
            bias->device() == positive_fragments.device(),
        "bias must be contiguous CUDA FP16 [768]");
    bias_pointer = reinterpret_cast<const __half*>(
        bias->data_ptr<at::Half>());
  }
  const float activation_scale_f = static_cast<float>(activation_scale);
  TORCH_CHECK(
      std::isfinite(activation_scale) && activation_scale >= 0.0 &&
          std::isfinite(activation_scale_f),
      "activation_scale must be finite and nonnegative");
  const c10::cuda::CUDAGuard guard(positive_fragments.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive_fragments.get_device());
  dispatch_projection<true>(
      static_cast<int>(variant),
      reinterpret_cast<const uint32_t*>(
          positive_fragments.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(weight_scale.data_ptr<at::Half>()),
      bias_pointer, nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      __float2half(activation_scale_f), bias.has_value(), stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> projection_w4a1_resources_cuda(
    int64_t variant, bool fp16_output) {
  return fp16_output
      ? dispatch_resources<true>(static_cast<int>(variant))
      : dispatch_resources<false>(static_cast<int>(variant));
}
