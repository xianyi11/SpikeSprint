// checks.cuh — correctness verification kernels
//
// Ground truth for all b1 paths is a scalar popc loop over the same packed
// words the tensor-core kernels consume; bit order cancels out in AND+popc,
// so any mismatch is a real layout/logic bug.
#pragma once
#include "common.cuh"

struct MismatchInfo {
  unsigned long long count;
  int m, n, got, want;
};

// Verify s32 C or packed 1-bit OutBits over a subset of rows (all columns).
__global__ void bgemm_check_kernel(const uint32_t* __restrict__ P,
                                   const uint32_t* __restrict__ Nn,
                                   const uint32_t* __restrict__ Wbits,
                                   const int* __restrict__ C,
                                   const uint32_t* __restrict__ OutBits,
                                   const int* __restrict__ rows, int n_rows,
                                   int N, int KW, int planes, int fused,
                                   int theta, MismatchInfo* info) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)n_rows * N) return;
  int m = rows[idx / N];
  int n = (int)(idx % N);
  int accP = 0, accN = 0;
  for (int w = 0; w < KW; ++w) {
    uint32_t wb = Wbits[(int64_t)n * KW + w];
    accP += __popc(P[(int64_t)m * KW + w] & wb);
    if (planes == 2) accN += __popc(Nn[(int64_t)m * KW + w] & wb);
  }
  int want = accP - accN;
  int got;
  if (fused) {
    got = (OutBits[(int64_t)m * (N >> 5) + (n >> 5)] >> (n & 31)) & 1;
    want = want > theta;
  } else {
    got = C[(int64_t)m * N + n];
  }
  if (got != want) {
    unsigned long long c = atomicAdd(&info->count, 1ULL);
    if (c == 0) { info->m = m; info->n = n; info->got = got; info->want = want; }
  }
}

// Sampled check for fp16 outputs (cuBLAS HGEMM / cuSPARSE SpMM / cuSPARSELt):
// recompute sample entries in double from the planes and fp16 weights.
__global__ void fp_sample_check_kernel(const uint32_t* __restrict__ P,
                                       const uint32_t* __restrict__ Nn,
                                       const __half* __restrict__ Wf16,
                                       const __half* __restrict__ Cf16,
                                       const int2* __restrict__ samples,
                                       int n_samples, int N, int K, int KW,
                                       int planes, float* __restrict__ err) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_samples) return;
  int m = samples[s].x, n = samples[s].y;
  double ref = 0.0;
  for (int w = 0; w < KW; ++w) {
    uint32_t pw = P[(int64_t)m * KW + w];
    uint32_t nw = planes == 2 ? Nn[(int64_t)m * KW + w] : 0u;
    uint32_t any = pw | nw;
    while (any) {
      int b = __ffs(any) - 1;
      any &= any - 1;
      int k = w * 32 + b;
      double wv = (double)__half2float(Wf16[(int64_t)k * N + n]);
      ref += ((pw >> b) & 1) ? wv : -wv;
    }
  }
  float got = __half2float(Cf16[(int64_t)m * N + n]);
  err[s] = fabsf(got - (float)ref) / (float)fmax(1.0, fabs(ref));
}

// Exact check for the s32 INT8 path (weights = Ws8T [N][K])
__global__ void int8_sample_check_kernel(const uint32_t* __restrict__ P,
                                         const uint32_t* __restrict__ Nn,
                                         const int8_t* __restrict__ Ws8T,
                                         const int* __restrict__ C,
                                         const int2* __restrict__ samples,
                                         int n_samples, int N, int KW,
                                         int planes, MismatchInfo* info) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_samples) return;
  int m = samples[s].x, n = samples[s].y;
  long long ref = 0;
  for (int w = 0; w < KW; ++w) {
    uint32_t pw = P[(int64_t)m * KW + w];
    uint32_t nw = planes == 2 ? Nn[(int64_t)m * KW + w] : 0u;
    uint32_t any = pw | nw;
    while (any) {
      int b = __ffs(any) - 1;
      any &= any - 1;
      int k = w * 32 + b;
      int wv = Ws8T[(int64_t)n * (KW * 32) + k];
      ref += ((pw >> b) & 1) ? wv : -wv;
    }
  }
  int got = C[(int64_t)m * N + n];
  if (got != (int)ref) {
    unsigned long long c = atomicAdd(&info->count, 1ULL);
    if (c == 0) { info->m = m; info->n = n; info->got = got; info->want = (int)ref; }
  }
}
