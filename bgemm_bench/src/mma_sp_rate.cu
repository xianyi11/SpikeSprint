// mma_sp_rate.cu — issue-rate microbench for Ada's 2:4 STRUCTURED-SPARSE tensor
// core paths, measured against the dense paths that src/mma_rate.cu already pinned.
//
// Why this matters: a W4A2 SNN timestep costs 4x2 = 8 b1 plane-pairs = exactly one
// dense-s8 GEMM, i.e. per-timestep PARITY with a dense-s8 QANN forward. Beating QANN
// with 3-4 timesteps therefore needs a per-timestep instruction cheaper than dense s8.
// `mma.sp` is the only sm_89 path that offers that without dropping bits: the sparse
// operand may be the ACTIVATION, and an SNN can make the activation satisfy 2:4 for
// free by DEFERRING the overflow spikes to the next timestep (charge is conserved, so
// the terminal state is unchanged) — a move a dense ANN cannot make, since for it the
// same transform is lossy pruning.
//
// Measures logical-K throughput: a sparse m16n8k64 instruction is credited with
// 16*8*64 MACs even though only half the A values are stored, because that is the
// GEMM work it retires.
//
//   nvcc -O3 -arch=sm_89 src/mma_sp_rate.cu -o mma_sp_rate && ./mma_sp_rate
#include <cstdio>
#include <cuda_runtime.h>

#define ITERS 512
#define UNROLL 16
#define BLOCKS 512
#define THREADS 256

// OP: 0 = dense s8 k32, 1 = sparse s8 k64, 2 = dense s4 k64, 3 = sparse s4 k128,
//     4 = b1 and.popc k256, 5 = dense f16 k16, 6 = sparse f16 k32
template <int OP>
__global__ void rate_kernel(int* sink, int magic) {
  unsigned a0 = threadIdx.x * 2654435761u, a1 = a0 ^ 0x55555555u;
  unsigned a2 = a0 + 0x9E3779B9u, a3 = a1 + 0x85EBCA6Bu;
  unsigned b0 = a2 ^ a1, b1r = a3 ^ a0, b2 = a0 ^ 0x27220A95u, b3 = a1 + 0x165667B1u;
  // 2:4 metadata: each 2-bit field selects one of 4 lanes; 0b_11_10_01_00... The
  // pattern is irrelevant to issue rate, only its presence as an operand is.
  unsigned e = 0x44444444u;
  int c[4][4] = {};
  for (int it = 0; it < ITERS; ++it) {
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      int(&cc)[4] = c[u & 3];
      if (OP == 0)
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
      else if (OP == 1)
        asm volatile(
            "mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r), "r"(b2), "r"(b3),
              "r"(e));
      else if (OP == 2)
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
      else if (OP == 3)
        asm volatile(
            "mma.sp.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r), "r"(b2), "r"(b3),
              "r"(e));
      else if (OP == 4)
        asm volatile(
            "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
      else if (OP == 5)
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(*(float*)&cc[0]), "+f"(*(float*)&cc[1]), "+f"(*(float*)&cc[2]),
              "+f"(*(float*)&cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r));
      else
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(*(float*)&cc[0]), "+f"(*(float*)&cc[1]), "+f"(*(float*)&cc[2]),
              "+f"(*(float*)&cc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1r), "r"(b2), "r"(b3),
              "r"(e));
    }
  }
  int s = c[0][0] + c[1][1] + c[2][2] + c[3][3];
  if (s == magic) sink[0] = s;  // dead in practice; defeats elimination
}

template <int OP>
double run(const char* name, int K, double ref) {
  int* sink;
  cudaMalloc(&sink, 4);
  rate_kernel<OP><<<BLOCKS, THREADS>>>(sink, 0x7fffffff);  // warmup
  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    printf("%-22s k=%3d  UNSUPPORTED (%s)\n", name, K, cudaGetErrorString(err));
    cudaFree(sink);
    return 0.0;
  }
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
  double ops = mmas * 2.0 * 16 * 8 * K;  // logical K: sparse is credited full work
  double tops = ops / (ms * 1e-3) / 1e12;
  printf("%-22s k=%3d  %8.2f TOPS", name, K, tops);
  if (ref > 0) printf("   %5.2fx s8", tops / ref);
  printf("\n");
  cudaFree(sink);
  return tops;
}

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("GPU: %s, %d SMs, sm_%d%d\n\n", p.name, p.multiProcessorCount, p.major, p.minor);
  double s8 = run<0>("s8 dense", 32, 0);
  run<1>("s8 SPARSE (mma.sp)", 64, s8);
  run<2>("s4 dense", 64, s8);
  run<3>("s4 SPARSE (mma.sp)", 128, s8);
  run<4>("b1 and.popc", 256, s8);
  double f16 = run<5>("f16 dense", 16, s8);
  run<6>("f16 SPARSE (mma.sp)", 32, s8);
  printf("\nf16 dense = %.2f TFLOPS (sanity: 4090 spec ~165 non-sparse)\n", f16);
  return 0;
}
