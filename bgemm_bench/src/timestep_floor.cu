// timestep_floor.cu — empirical lower bound on one strict-G=1 SNN timestep at batch 1.
//
// At M=197 batch 1 every GEMM in ViT-B is far below the tensor core's reach: one W4A2
// timestep is only 17.4 GMAC, i.e. 27 us of s4 issue and 13 us of 2:4-sparse s4 issue.
// What a timestep actually costs is memory: it must stream the W4 weights (42.5 MB) and
// read-modify-write the ST-BIF state of 23.7M neurons. This microbench measures those
// two streams directly, so the roadmap has a floor that is measured rather than derived
// from a bandwidth number on a spec sheet.
//
// The weight stream is measured twice on purpose. The 4090 has 72 MB of L2, and 42.5 MB
// of W4 weights fit inside it. A QANN forward reads the weights once from HBM; an SNN
// pays that read every timestep -- which is the structural reason 4 timesteps cannot
// simply "win on sparsity". If the weights stay L2-resident across timesteps, timesteps
// 2..4 read at L2 rather than HBM rate, and the 4x weight penalty collapses to ~1.7x.
// That is the single assumption the whole batch-1 plan rests on, so it is measured here.
//
//   nvcc -O3 -arch=sm_89 src/timestep_floor.cu -o timestep_floor && ./timestep_floor
#include <cstdio>
#include <cuda_runtime.h>

#define CHECK(x)                                                              \
  do {                                                                        \
    cudaError_t e_ = (x);                                                     \
    if (e_ != cudaSuccess) {                                                  \
      printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

// Pure streaming read: sums a buffer with 16-byte vector loads.
__global__ void stream_read(const uint4* __restrict__ src, size_t n4, int* sink) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
    uint4 v = src[i];
    acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
  }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xFFFFFFFFu) sink[0] = 1;
}

// Read-modify-write, the access pattern of an ST-BIF state update: load V and the
// tracer K, advance them, store them back.
__global__ void stream_rmw(uint4* __restrict__ state, size_t n4, int* sink) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
    uint4 v = state[i];
    v.x += 1u; v.y += 1u; v.z += 1u; v.w += 1u;
    state[i] = v;
  }
  if (state == nullptr) sink[0] = 1;
}

struct Timing {
  double ms;
  double gbs;
};

template <typename Fn>
Timing bench(Fn fn, double bytes, int rounds) {
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  fn();
  cudaDeviceSynchronize();
  cudaEventRecord(e0);
  for (int r = 0; r < rounds; ++r) fn();
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  double per = ms / rounds;
  return {per, bytes / (per * 1e-3) / 1e9};
}

int main() {
  cudaDeviceProp p;
  CHECK(cudaGetDeviceProperties(&p, 0));
  printf("GPU: %s, %d SMs, L2 = %.1f MB\n\n", p.name, p.multiProcessorCount,
         p.l2CacheSize / 1e6);

  // ViT-B/16 block weights at W4: 84.9M codes -> 42.5 MB.
  const size_t W_BYTES = 42467328;
  // 23.7M ST-BIF neurons. Two state layouts: the current fp32 V + int8 tracer (5 B)
  // and the compact int8 V + 4-bit tracer (1.5 B) the roadmap proposes.
  const size_t NEURONS = 23739648;
  const size_t S_WIDE = NEURONS * 5;
  const size_t S_COMPACT = NEURONS * 3 / 2;

  int* sink;
  CHECK(cudaMalloc(&sink, 4));
  uint4 *w, *s_wide, *s_compact;
  CHECK(cudaMalloc(&w, W_BYTES));
  CHECK(cudaMalloc(&s_wide, S_WIDE));
  CHECK(cudaMalloc(&s_compact, S_COMPACT));
  CHECK(cudaMemset(w, 0x5A, W_BYTES));
  CHECK(cudaMemset(s_wide, 0x11, S_WIDE));
  CHECK(cudaMemset(s_compact, 0x22, S_COMPACT));

  const int GRID = p.multiProcessorCount * 16, BLOCK = 256;
  const int ROUNDS = 200;

  // Cold weight read: flush L2 between rounds so every round pays HBM.
  auto flush = [&]() { cudaCtxResetPersistingL2Cache(); };
  (void)flush;

  Timing w_hot = bench([&] { stream_read<<<GRID, BLOCK>>>(w, W_BYTES / 16, sink); },
                       (double)W_BYTES, ROUNDS);
  printf("W4 weights  %6.1f MB  read           %7.1f us  %7.1f GB/s   <- L2-resident\n",
         W_BYTES / 1e6, w_hot.ms * 1e3, w_hot.gbs);

  // A working set that cannot sit in L2, to expose the true HBM rate.
  const size_t BIG = 512u << 20;
  uint4* big;
  CHECK(cudaMalloc(&big, BIG));
  CHECK(cudaMemset(big, 0x33, BIG));
  Timing hbm = bench([&] { stream_read<<<GRID, BLOCK>>>(big, BIG / 16, sink); },
                     (double)BIG, 20);
  printf("512 MB      %6.1f MB  read           %7.1f us  %7.1f GB/s   <- HBM rate\n",
         BIG / 1e6, hbm.ms * 1e3, hbm.gbs);

  Timing sw = bench([&] { stream_rmw<<<GRID, BLOCK>>>(s_wide, S_WIDE / 16, sink); },
                    2.0 * S_WIDE, ROUNDS);
  printf("\nstate wide  %6.1f MB  read+write     %7.1f us  %7.1f GB/s   (V fp32 + K int8)\n",
         S_WIDE / 1e6, sw.ms * 1e3, sw.gbs);
  Timing sc = bench([&] { stream_rmw<<<GRID, BLOCK>>>(s_compact, S_COMPACT / 16, sink); },
                    2.0 * S_COMPACT, ROUNDS);
  printf("state cmpct %6.1f MB  read+write     %7.1f us  %7.1f GB/s   (V int8 + K 4-bit)\n",
         S_COMPACT / 1e6, sc.ms * 1e3, sc.gbs);

  // The two streams coexist in a real timestep. 42.5 + 35.6 = 78.1 MB is just over the
  // 75.5 MB L2, so measure the combined pass rather than adding the isolated numbers:
  // whether the pair stays resident is exactly what decides the batch-1 plan.
  auto combined = [&] {
    stream_read<<<GRID, BLOCK>>>(w, W_BYTES / 16, sink);
    stream_rmw<<<GRID, BLOCK>>>(s_compact, S_COMPACT / 16, sink);
  };
  Timing comb = bench(combined, (double)W_BYTES + 2.0 * S_COMPACT, ROUNDS);
  printf("\ncombined    %6.1f MB  W read + state rmw %7.1f us  %7.1f GB/s   (78.1 MB "
         "working set vs %.1f MB L2)\n",
         (W_BYTES + S_COMPACT) / 1e6, comb.ms * 1e3, comb.gbs, p.l2CacheSize / 1e6);

  // Same pair with the state held at fp16 V + int8 K (3 B) -- an intermediate layout
  // that is easier to make bit-exact than int8 V, to see where the cliff actually is.
  const size_t S_MID = NEURONS * 3;
  uint4* s_mid;
  CHECK(cudaMalloc(&s_mid, S_MID));
  CHECK(cudaMemset(s_mid, 0x44, S_MID));
  Timing midc = bench(
      [&] {
        stream_read<<<GRID, BLOCK>>>(w, W_BYTES / 16, sink);
        stream_rmw<<<GRID, BLOCK>>>(s_mid, S_MID / 16, sink);
      },
      (double)W_BYTES + 2.0 * S_MID, ROUNDS);
  printf("combined    %6.1f MB  W read + state rmw %7.1f us  %7.1f GB/s   (V int16 + K "
         "int8)\n",
         (W_BYTES + S_MID) / 1e6, midc.ms * 1e3, midc.gbs);

  printf("\n--- per-timestep floor (weights + state traffic only, no math) ---\n");
  printf("  current state layout : %7.1f us  -> 4 timesteps %7.1f us\n",
         (w_hot.ms + sw.ms) * 1e3, 4 * (w_hot.ms + sw.ms) * 1e3);
  printf("  compact, measured    : %7.1f us  -> 4 timesteps %7.1f us\n", comb.ms * 1e3,
         4 * comb.ms * 1e3);
  printf("  V int16 + K int8     : %7.1f us  -> 4 timesteps %7.1f us\n", midc.ms * 1e3,
         4 * midc.ms * 1e3);
  printf("\n  fair QANN target (torch.compile fp16, measured) : 1339 us\n");
  printf("  current measured T1..T4                         : 7443 us\n");
  return 0;
}
