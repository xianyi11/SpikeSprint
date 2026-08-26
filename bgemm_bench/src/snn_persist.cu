// snn_persist.cu — prototype: the SNN temporal loop mapped onto the mma
// accumulator.  V_mem lives in the mma C-operand registers across all T
// timesteps of a layer; per timestep the kernel integrates I_t = popc(A_t & W)
// directly into V (the "+C" of mma IS the integration), thresholds, emits
// packed spikes via a register-only shfl-butterfly pack (no smem, so the
// epilogue never collides with in-flight cp.async prefetches of the next
// timestep), applies soft reset in registers, and keeps going.
//
// Per-timestep off-chip traffic: A planes in (M*K/8 B) + spikes out (M*N/8 B).
// The V read-modify-write (3 x 4B*M*N per step in a GEMM+neuron-kernel
// pipeline) is gone structurally, and T*KT fuses into one long pipeline.
//
// Weight-bit semantics match the bench (w in {0,1}); bipolar +-1 weights need
// the rank-1 row-popcount correction in the epilogue (cheap, not done here).
//
//   nvcc -O3 -std=c++17 -arch=sm_89 --extended-lambda src/snn_persist.cu \
//        -lcublas -lcusparse -o snn_persist
#include "common.cuh"
#include "pack.cuh"
#include "bmma.cuh"

// ---------------------------------------------------------------------------
template <int PLANES>
__global__ void __launch_bounds__(N_THREADS, 2)
snn_persist_kernel(const uint32_t* __restrict__ Pfrag,   // [T] planes stacked
                   const uint32_t* __restrict__ Nfrag,
                   const uint32_t* __restrict__ Wfrag,
                   uint32_t* __restrict__ OutBits,       // [T][M][N/32]
                   int M, int N, int KW, int T, int theta) {
  using G = BGeom<PLANES>;
  static_assert(BGeom<PLANES>::STAGES >= 3 || PLANES == 2,
                "single-barrier pipeline needs >=3 stages");
  constexpr int S = PLANES == 1 ? 3 : 2;  // ternary smem budget caps at 2
  const int mB = blockIdx.y, nB = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp / G::WN, wn = warp % G::WN;
  const int g = lane >> 2, tig = lane & 3;
  const int KT = KW / BKW;
  const int64_t plane_stride = (int64_t)M * KW;   // words per timestep
  const int64_t out_stride = (int64_t)M * (N >> 5);

  extern __shared__ uint32_t smem[];
  const uint32_t* planes[2] = {Pfrag, Nfrag};

  auto stage_load = [&](int s, int gidx) {  // gidx in [0, T*KT)
    int tt = gidx / KT, kt = gidx % KT;
    uint32_t* sA = smem + s * G::STAGE_WORDS;
    uint32_t* sB = sA + PLANES * G::A_WORDS;
#pragma unroll
    for (int pl = 0; pl < PLANES; ++pl) {
      const uint32_t* src = planes[pl] + (int64_t)tt * plane_stride +
                            ((int64_t)mB * KT + kt) * FRAG_A_BLOCK;
#pragma unroll
      for (int i = 0; i < G::A_WORDS / (4 * N_THREADS); ++i) {
        int o = (tid + i * N_THREADS) * 4;
        __pipeline_memcpy_async(sA + pl * G::A_WORDS + o, src + o, 16);
      }
    }
#pragma unroll
    for (int h = 0; h < G::NB64; ++h) {
      const uint32_t* src =
          Wfrag + ((int64_t)(nB * G::NB64 + h) * KT + kt) * FRAG_B_BLOCK;
      __pipeline_memcpy_async(sB + h * FRAG_B_BLOCK + tid * 4, src + tid * 4, 16);
    }
  };

  int acc[PLANES][G::MT][G::NT][4];  // acc[0] IS the membrane potential
#pragma unroll
  for (int pl = 0; pl < PLANES; ++pl)
#pragma unroll
    for (int i = 0; i < G::MT; ++i)
#pragma unroll
      for (int j = 0; j < G::NT; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) acc[pl][i][j][v] = 0;

  auto compute = [&](int s) {
    const uint32_t* sA = smem + s * G::STAGE_WORDS;
    const uint32_t* sB = sA + PLANES * G::A_WORDS;
#pragma unroll
    for (int pl = 0; pl < PLANES; ++pl) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t a[G::MT][4];
        uint32_t b[G::NT][2];
#pragma unroll
        for (int i = 0; i < G::MT; ++i) {
          int tm = wm * G::MT + i;
          const uint4 v = *(const uint4*)&sA[pl * G::A_WORDS +
                                             ((tm * 2 + ks) * 32 + lane) * 4];
          a[i][0] = v.x; a[i][1] = v.y; a[i][2] = v.z; a[i][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
          int tn = wn * G::NT + j;
          const uint2 v = *(const uint2*)&sB[(tn >> 3) * FRAG_B_BLOCK +
                                             (((tn & 7) * 2 + ks) * 32 + lane) * 2];
          b[j][0] = v.x; b[j][1] = v.y;
        }
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j) bmma16x8x256(acc[pl][i][j], a[i], b[j]);
      }
    }
  };

  // register-only spike epilogue for timestep tt: threshold, emit, soft reset
  auto fire = [&](int tt) {
#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t mask = 0;
#pragma unroll
        for (int j = 0; j < G::NT; ++j) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            int v = half * 2 + b;  // v0,v1 -> row g ; v2,v3 -> row g+8
            int val = acc[0][i][j][v];
            if (PLANES == 2) {
              val -= acc[1][i][j][v];  // fold N-plane into V
              acc[1][i][j][v] = 0;
            }
            int sp = val > theta;
            acc[0][i][j][v] = val - (sp ? theta : 0);  // soft reset, V persists
            mask |= (uint32_t)sp << (j * 8 + 2 * tig + b);
          }
        }
        // butterfly over the tig quad -> every lane holds the full row word
        mask |= __shfl_xor_sync(0xffffffffu, mask, 1);
        mask |= __shfl_xor_sync(0xffffffffu, mask, 2);
        if (tig == 0) {
          int row_g = mB * BM + wm * (G::MT * 16) + i * 16 + half * 8 + g;
          int wcol = (nB * G::BN + wn * 32) >> 5;
          OutBits[tt * out_stride + (int64_t)row_g * (N >> 5) + wcol] = mask;
        }
      }
    }
  };

  const int total = T * KT;
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < total) stage_load(s, s);
    __pipeline_commit();
  }
  for (int it = 0; it < total; ++it) {
    if (S >= 3) {
      __pipeline_wait_prior(S - 2);
      __syncthreads();
      int pf = it + S - 1;
      if (pf < total) stage_load(pf % S, pf);
      __pipeline_commit();
      compute(it % S);
    } else {
      int pf = it + S - 1;
      if (pf < total) stage_load(pf % S, pf);
      __pipeline_commit();
      __pipeline_wait_prior(S - 1);
      __syncthreads();
      compute(it % S);
      __syncthreads();
    }
    if ((it + 1) % KT == 0) fire((it + 1) / KT - 1);  // registers only: no
                                                      // hazard with prefetch
  }
}

// ---------------------------------------------------------------------------
// framework-style baseline pieces: s32 GEMM (from bmma.cuh) + V-update kernel
__global__ void vupdate_kernel(const int* __restrict__ I, int* __restrict__ V,
                               uint32_t* __restrict__ OutBits, int64_t total,
                               int Nw, int theta) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int sp = 0;
  if (i < total) {
    int v = V[i] + I[i];
    sp = v > theta;
    V[i] = v - (sp ? theta : 0);
  }
  uint32_t w = __ballot_sync(0xffffffffu, sp);
  if (i < total && (i & 31) == 0) OutBits[i >> 5] = w;
}

__global__ void gen_words_kernel(uint32_t* w, int64_t n, uint32_t seed) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) w[i] = hash2(seed, (uint32_t)i) & hash2(seed ^ 0xA5A5A5A5u, (uint32_t)(i >> 32) ^ (uint32_t)i * 3u);
}

// exact reference: simulate IF dynamics on sampled rows
__global__ void ref_check_kernel(const uint32_t* P, const uint32_t* Nn,
                                 const uint32_t* Wbits,
                                 const uint32_t* OutBits, const int* rows,
                                 int n_rows, int M, int N, int KW, int T,
                                 int theta, unsigned long long* mism) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)n_rows * N) return;
  int m = rows[idx / N], n = (int)(idx % N);
  int64_t pstride = (int64_t)M * KW, ostride = (int64_t)M * (N >> 5);
  long long V = 0;
  for (int t = 0; t < T; ++t) {
    int accP = 0, accN = 0;
    for (int w = 0; w < KW; ++w) {
      uint32_t wb = Wbits[(int64_t)n * KW + w];
      accP += __popc(P[t * pstride + (int64_t)m * KW + w] & wb);
      accN += __popc(Nn[t * pstride + (int64_t)m * KW + w] & wb);
    }
    V += accP - accN;
    int sp = V > theta;
    V -= sp ? theta : 0;
    int got = (OutBits[t * ostride + (int64_t)m * (N >> 5) + (n >> 5)] >> (n & 31)) & 1;
    if (got != sp) atomicAdd(mism, 1ULL);
  }
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  int M = 4096, N = 4096, K = 4096, T = 3, reps = 50;
  float sparsity = 0.9f;
  int ternary = 1;
  uint32_t seed = 1234;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] { return std::string(argv[++i]); };
    if (a == "--M") M = atoi(next().c_str());
    else if (a == "--N") N = atoi(next().c_str());
    else if (a == "--K") K = atoi(next().c_str());
    else if (a == "--T") T = atoi(next().c_str());
    else if (a == "--act") ternary = next() == "ternary";
    else if (a == "--sparsity") sparsity = (float)atof(next().c_str());
    else if (a == "--reps") reps = atoi(next().c_str());
  }
  int KW = K / 32, KT = KW / BKW;
  int planes = ternary ? 2 : 1;
  printf("SNN persistent-V prototype: M=%d N=%d K=%d T=%d act=%s s=%.2f\n", M,
         N, K, T, ternary ? "ternary" : "binary", sparsity);

  DevBuf<uint32_t> P, Nn, Pf, Nf, Wb, Wf, Out;
  P.alloc((size_t)T * M * KW); Nn.alloc((size_t)T * M * KW);
  Pf.alloc((size_t)T * M * KW); Nf.alloc((size_t)T * M * KW);
  Wb.alloc((size_t)N * KW); Wf.alloc((size_t)N * KW);
  Out.alloc((size_t)T * M * (N / 32));
  int64_t ew = (int64_t)M * K;
  for (int t = 0; t < T; ++t) {
    gen_planes_kernel<<<(unsigned)((ew + 255) / 256), 256>>>(
        P.p + (int64_t)t * M * KW, Nn.p + (int64_t)t * M * KW, M, K, KW,
        1 - sparsity, 0, ternary, seed + 977 * t);
    repack_A_frag_kernel<<<(unsigned)((ew / 32 + 255) / 256), 256>>>(
        P.p + (int64_t)t * M * KW, Pf.p + (int64_t)t * M * KW, M, KW);
    repack_A_frag_kernel<<<(unsigned)((ew / 32 + 255) / 256), 256>>>(
        Nn.p + (int64_t)t * M * KW, Nf.p + (int64_t)t * M * KW, M, KW);
  }
  gen_words_kernel<<<(unsigned)(((int64_t)N * KW + 255) / 256), 256>>>(
      Wb.p, (int64_t)N * KW, seed ^ 0xBEEF);
  repack_B_frag_kernel<<<(unsigned)(((int64_t)N * KW + 255) / 256), 256>>>(
      Wb.p, Wf.p, N, KW);
  CUDA_CHECK(cudaDeviceSynchronize());
  int theta = (int)llround((double)K * (1 - sparsity) * 0.5 * (ternary ? 0.1 : 1.0));

  auto launch_persist = [&] {
    dim3 grid(N / (planes == 1 ? 128 : 64), M / BM);
    size_t sm = planes == 1 ? BGeom<1>::SMEM_BYTES : BGeom<2>::SMEM_BYTES;
    if (planes == 1) {
      static bool once = [&] {
        cudaFuncSetAttribute(snn_persist_kernel<1>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        return true; }();
      (void)once;
      snn_persist_kernel<1><<<grid, N_THREADS, sm>>>(Pf.p, Nf.p, Wf.p, Out.p, M,
                                                     N, KW, T, theta);
    } else {
      static bool once = [&] {
        cudaFuncSetAttribute(snn_persist_kernel<2>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        return true; }();
      (void)once;
      snn_persist_kernel<2><<<grid, N_THREADS, sm>>>(Pf.p, Nf.p, Wf.p, Out.p, M,
                                                     N, KW, T, theta);
    }
  };

  // correctness (exact, sampled rows, full IF dynamics over T)
  launch_persist();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    int n_rows = std::min(M, 512);
    std::vector<int> rows(n_rows);
    for (int i = 0; i < n_rows; ++i) rows[i] = (int)(((int64_t)i * M) / n_rows);
    DevBuf<int> drows; drows.alloc(n_rows);
    CUDA_CHECK(cudaMemcpy(drows.p, rows.data(), n_rows * 4, cudaMemcpyHostToDevice));
    DevBuf<unsigned long long> mism; mism.alloc(1); mism.zero();
    int64_t nt = (int64_t)n_rows * N;
    ref_check_kernel<<<(unsigned)((nt + 255) / 256), 256>>>(
        P.p, Nn.p, Wb.p, Out.p, drows.p, n_rows, M, N, KW, T, theta, mism.p);
    unsigned long long h;
    CUDA_CHECK(cudaMemcpy(&h, mism.p, 8, cudaMemcpyDeviceToHost));
    printf("exact IF-dynamics check over %d rows x %d cols x T: %s (%llu mismatches)\n",
           n_rows, N, h ? "FAIL" : "PASS", h);
    if (h) return 2;
  }

  auto t_persist = time_kernel(launch_persist, 5, reps);

  // baseline 1: T stateless fused-GEMM launches (no V semantics at all)
  BgemmArgs ba{Pf.p, Nf.p, Wf.p, nullptr, Out.p, M, N, KW, theta, nullptr,
               nullptr, 0};
  auto t_stateless = time_kernel(
      [&] {
        for (int t = 0; t < T; ++t) {
          BgemmArgs b = ba;
          b.Pf = Pf.p + (int64_t)t * M * KW;
          b.Nf = Nf.p + (int64_t)t * M * KW;
          b.OutBits = Out.p + (int64_t)t * M * (N / 32);
          if (planes == 1) launch_bgemm_b1<1, true, false>(b);
          else             launch_bgemm_b1<2, true, false>(b);
        }
      },
      5, reps);

  // baseline 2: framework style — per t: s32 GEMM + V-update kernel
  DevBuf<int> C, V;
  C.alloc((size_t)M * N); V.alloc((size_t)M * N); V.zero();
  auto t_framework = time_kernel(
      [&] {
        for (int t = 0; t < T; ++t) {
          BgemmArgs b = ba;
          b.Pf = Pf.p + (int64_t)t * M * KW;
          b.Nf = Nf.p + (int64_t)t * M * KW;
          b.C = C.p;
          if (planes == 1) launch_bgemm_b1<1, false, false>(b);
          else             launch_bgemm_b1<2, false, false>(b);
          int64_t tot = (int64_t)M * N;
          vupdate_kernel<<<(unsigned)((tot + 255) / 256), 256>>>(
              C.p, V.p, Out.p + (int64_t)t * M * (N / 32), tot, N / 32, theta);
        }
      },
      5, reps);

  double flop = 2.0 * M * N * K * T;
  printf("\n  %-34s %8.3f ms   %8.1f eff-TOPS\n", "persistent-V (1 launch, T inside)",
         t_persist.ms_median, flop / t_persist.ms_median / 1e9);
  printf("  %-34s %8.3f ms   %8.1f eff-TOPS   (no V semantics!)\n",
         "T x stateless fused GEMM", t_stateless.ms_median,
         flop / t_stateless.ms_median / 1e9);
  printf("  %-34s %8.3f ms   %8.1f eff-TOPS\n", "T x (s32 GEMM + V-update kernel)",
         t_framework.ms_median, flop / t_framework.ms_median / 1e9);
  printf("\n  speedup vs framework-style: %.2fx   vs stateless fused: %.2fx\n",
         t_framework.ms_median / t_persist.ms_median,
         t_stateless.ms_median / t_persist.ms_median);
  return 0;
}
