// common.cuh — shared utilities for the binary/ternary SNN GEMM benchmark
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(x)                                                        \
  do {                                                                       \
    cudaError_t err__ = (x);                                                 \
    if (err__ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,\
              cudaGetErrorString(err__));                                    \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

#define CUBLAS_CHECK(x)                                                      \
  do {                                                                       \
    cublasStatus_t st__ = (x);                                               \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "cuBLAS error %d at %s:%d (%s)\n", (int)st__,          \
              __FILE__, __LINE__, #x);                                       \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

#define CUSPARSE_CHECK(x)                                                    \
  do {                                                                       \
    cusparseStatus_t st__ = (x);                                             \
    if (st__ != CUSPARSE_STATUS_SUCCESS) {                                   \
      fprintf(stderr, "cuSPARSE error %d at %s:%d (%s)\n", (int)st__,        \
              __FILE__, __LINE__, #x);                                       \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// ---------------------------------------------------------------------------
// Tile configuration shared by packing/occupancy and the b1 kernels.
// mma.sync.aligned.m16n8k256.s32.b1.b1.s32.and.popc  (sm_80+)
// CTA rows and K-step are fixed; CTA cols / warp tiling / pipeline depth are
// per-PLANES (see BGeom in bmma.cuh). N must be a multiple of BN_MAX.
// ---------------------------------------------------------------------------
constexpr int BM = 128;       // CTA rows
constexpr int BN_MAX = 128;   // largest CTA-col tile across geometries
constexpr int BK_BITS = 512;  // CTA K-step in bits
constexpr int BKW = BK_BITS / 32;  // 16 u32 words per row per K-step
constexpr int N_THREADS = 256;

// ---------------------------------------------------------------------------
// Deterministic hash-based RNG (reproducible, no curand dependency)
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU;
  x ^= x >> 15; x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
__host__ __device__ __forceinline__ uint32_t hash2(uint32_t a, uint32_t b) {
  return hash_u32(a * 0x9E3779B9U + b + 0x85EBCA6BU);
}
// uniform float in [0,1)
__host__ __device__ __forceinline__ float hash_unit(uint32_t a, uint32_t b) {
  return (hash2(a, b) >> 8) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// GPU timing: per-repetition CUDA events, median-of-reps
// ---------------------------------------------------------------------------
struct TimeStats { float ms_median, ms_mean, ms_min; };

template <typename F>
TimeStats time_kernel(F&& launch, int warmup, int reps) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<cudaEvent_t> ev(2 * reps);
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
  for (int i = 0; i < reps; ++i) {
    CUDA_CHECK(cudaEventRecord(ev[2 * i]));
    launch();
    CUDA_CHECK(cudaEventRecord(ev[2 * i + 1]));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i)
    CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[2 * i], ev[2 * i + 1]));
  for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
  std::vector<float> s = ms;
  std::sort(s.begin(), s.end());
  float med = (reps & 1) ? s[reps / 2] : 0.5f * (s[reps / 2 - 1] + s[reps / 2]);
  float mean = 0; for (float v : ms) mean += v; mean /= reps;
  return {med, mean, s.front()};
}

// ---------------------------------------------------------------------------
// Device buffer helper
// ---------------------------------------------------------------------------
template <typename T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  void alloc(size_t count) {
    if (count <= n) return;
    release();
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
    n = count;
  }
  void zero() { if (p) CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T))); }
  void release() { if (p) { cudaFree(p); p = nullptr; n = 0; } }
  ~DevBuf() { release(); }
};
