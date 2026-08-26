// mma_rate.cu — pure tensor-core issue-rate microbench for sm_80+.
// Measures the silicon exchange rate between b1 / s4 / s8 mma.sync paths:
// register-resident operands, no memory traffic, 4 independent accumulator
// chains per warp so latency never gates issue. This pins the "b1 = 8x INT8?"
// assumption that every bit-serial cost model depends on.
//
//   nvcc -O3 -arch=sm_89 src/mma_rate.cu -o mma_rate && ./mma_rate
#include <cstdio>
#include <cuda_runtime.h>

#define ITERS 512
#define UNROLL 16
#define BLOCKS 512
#define THREADS 256

template <int OP>  // 0 = b1(k256) and.popc, 1 = s4(k64), 2 = s8(k32)
__global__ void rate_kernel(int* sink, int magic) {
  unsigned a0 = threadIdx.x * 2654435761u, a1 = a0 ^ 0x55555555u;
  unsigned a2 = a0 + 0x9E3779B9u, a3 = a1 + 0x85EBCA6Bu;
  unsigned b0 = a2 ^ a1, b1r = a3 ^ a0;
  int c[4][4] = {};
  for (int it = 0; it < ITERS; ++it) {
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      int(&cc)[4] = c[u & 3];
      if (OP == 0)
        asm volatile(
            "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
      else if (OP == 1)
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
      else
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
    }
  }
  int s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
  if (s == magic) sink[0] = s;  // dead in practice; defeats elimination
}

template <int OP>
double run(const char* name, int K) {
  int* sink;
  cudaMalloc(&sink, 4);
  rate_kernel<OP><<<BLOCKS, THREADS>>>(sink, 0x7fffffff);  // warmup
  cudaDeviceSynchronize();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int r = 0; r < 5; ++r) rate_kernel<OP><<<BLOCKS, THREADS>>>(sink, 0x7fffffff);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  double mmas = 5.0 * BLOCKS * (THREADS / 32.0) * ITERS * UNROLL;
  double ops = mmas * 2.0 * 16 * 8 * K;
  double tops = ops / (ms * 1e-3) / 1e12;
  printf("%-14s k=%3d  %8.2f TOPS\n", name, K, tops);
  cudaFree(sink);
  return tops;
}

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("GPU: %s, %d SMs\n", p.name, p.multiProcessorCount);
  double b1 = run<0>("b1.and.popc", 256);
  double s4 = run<1>("s4", 64);
  double s8 = run<2>("s8", 32);
  printf("\nsilicon ratios:  b1/s8 = %.2fx   s4/s8 = %.2fx   b1/s4 = %.2fx\n",
         b1 / s8, s4 / s8, b1 / s4);
  return 0;
}
