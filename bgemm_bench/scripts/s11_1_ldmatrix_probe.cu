#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kWordsPerWarp = 128;

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    const cudaError_t status = (expr);                                         \
    if (status != cudaSuccess) {                                               \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(status));                                \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

__device__ __forceinline__ void load_direct(
    const uint32_t* pointer, uint32_t (&value)[4]) {
  const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value[0]), "=r"(value[1]), "=r"(value[2]),
                 "=r"(value[3])
               : "r"(address));
}

__device__ __forceinline__ void load_ldmatrix(
    const uint32_t* pointer, uint32_t (&value)[4]) {
  const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(value[0]), "=r"(value[1]), "=r"(value[2]), "=r"(value[3])
      : "r"(address));
}

template <bool LDMATRIX, int REPEATS>
__global__ void fragment_load_probe(uint32_t* output) {
  __shared__ __align__(16) uint32_t storage[kWarps * kWordsPerWarp];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  uint32_t* warp_storage = storage + warp * kWordsPerWarp;
  for (int word = lane; word < kWordsPerWarp; word += 32) {
    warp_storage[word] = static_cast<uint32_t>(word);
  }
  __syncthreads();

  uint32_t accumulator[4] = {};
#pragma unroll 1
  for (int repeat = 0; repeat < REPEATS; ++repeat) {
    uint32_t value[4];
    if constexpr (LDMATRIX) {
      // x4 consumes four row-address groups. Each group describes one 8x8
      // matrix of b16 elements, i.e. 128 bytes per matrix and 512 bytes total.
      const int matrix = lane >> 3;
      const int row = lane & 7;
      load_ldmatrix(warp_storage + matrix * 32 + row * 4, value);
    } else {
      load_direct(warp_storage + lane * 4, value);
    }
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      accumulator[item] += value[item] ^ static_cast<uint32_t>(repeat);
    }
  }
  const int output_base =
      (static_cast<int>(blockIdx.x) * kThreads + tid) * 4;
#pragma unroll
  for (int item = 0; item < 4; ++item) output[output_base + item] = accumulator[item];
}

template <bool LDMATRIX, int REPEATS>
float measure(uint32_t* output, int blocks, int rounds) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  for (int warmup = 0; warmup < 10; ++warmup) {
    fragment_load_probe<LDMATRIX, REPEATS><<<blocks, kThreads>>>(output);
  }
  CUDA_CHECK(cudaEventRecord(start));
  for (int round = 0; round < rounds; ++round) {
    fragment_load_probe<LDMATRIX, REPEATS><<<blocks, kThreads>>>(output);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return elapsed_ms * 1000.0f / static_cast<float>(rounds);
}

}  // namespace

int main() {
  constexpr int kBlocks = 256;
  constexpr int kRounds = 100;
  constexpr int kRepeats = 1024;
  uint32_t* output = nullptr;
  CUDA_CHECK(cudaMalloc(&output, kBlocks * kThreads * 4 * sizeof(uint32_t)));

  const float direct_us = measure<false, kRepeats>(output, kBlocks, kRounds);
  const float ldmatrix_us = measure<true, kRepeats>(output, kBlocks, kRounds);

  // A single-repeat dump exposes the lane/register permutation independently
  // of timing. Both paths must cover the same 512-byte multiset.
  fragment_load_probe<false, 1><<<1, kThreads>>>(output);
  std::vector<uint32_t> direct(kThreads * 4);
  CUDA_CHECK(cudaMemcpy(direct.data(), output, direct.size() * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  fragment_load_probe<true, 1><<<1, kThreads>>>(output);
  std::vector<uint32_t> matrix(kThreads * 4);
  CUDA_CHECK(cudaMemcpy(matrix.data(), output, matrix.size() * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  std::vector<uint32_t> direct_warp(direct.begin(), direct.begin() + 128);
  std::vector<uint32_t> matrix_warp(matrix.begin(), matrix.begin() + 128);
  int same_lane_register = 0;
  for (int item = 0; item < 128; ++item) {
    same_lane_register += direct_warp[item] == matrix_warp[item];
  }
  std::sort(direct_warp.begin(), direct_warp.end());
  std::sort(matrix_warp.begin(), matrix_warp.end());

  std::printf(
      "{\"direct_us\":%.6f,\"ldmatrix_us\":%.6f,"
      "\"ldmatrix_over_direct\":%.6f,\"same_lane_register\":%d,"
      "\"register_count\":128,\"same_word_multiset\":%s}\n",
      direct_us, ldmatrix_us, ldmatrix_us / direct_us, same_lane_register,
      direct_warp == matrix_warp ? "true" : "false");
  CUDA_CHECK(cudaFree(output));
  return 0;
}
