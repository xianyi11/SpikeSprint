// stbif_aw.cu — SpikeZIP-TF AW layer prototype: W4 (two's-complement bit
// planes) x ternary spike frames -> full ST-BIF+ neuron, G-blocked waves,
// weight-plane laddering with exact deferred correction.
//
//   I_t = W · x_t,  W = -8·w3 + 4·w2 + 2·w1 + w0   (planes MSB-first)
//   ST-BIF+: sp = +1 if (V+I >= th && S < Smax) ; -1 if (V+I < 0 && S > Smin)
//            V += I - th·sp ;  S += sp            (bipolar, tracer-clamped)
//
// Kernel: per (wp, act-plane) pair the popc partial goes into a tiny temp via
// mma with C = zero registers (D != C, so no zeroing pass), then immediately
// V += (popcP - popcN)·c_wp (IMAD, FMA pipe). V and the packed tracer live in
// registers across all G waves of a block; state is loaded/stored once per
// launch (the elastic-inference wavefront granularity).
//
// Laddering: waves < tau run with WP=2 (planes -8,+4 only); at tau the exact
// correction I_corr = S_in · W_lsb (one s8 IMMA GEMM, S_in = accumulated input
// spikes) is added to V, after which waves run WP=4 — equilibrium is bit-exact
// vs the full-precision run (negative spikes absorb early overshoot).
//
//   nvcc -O3 -std=c++17 -arch=sm_89 --extended-lambda src/stbif_aw.cu \
//        -lcublas -lcusparse -o stbif_aw
#include "common.cuh"
#include "pack.cuh"
#include "baselines.cuh"
#include <cuda_pipeline.h>

constexpr int BK2 = 256, BK2W = BK2 / 32;         // 256-bit k-step
constexpr int ACT_TILE_W = BM * BK2W;             // 1024 words per act plane
constexpr int W_TILE_W = 64 * BK2W;               // 512 words per weight plane
constexpr int MT2 = 2, NT2 = 4, WN2 = 2;          // warp tile 32x32, CTA 128x64
constexpr int STG = 3;

// 256-bit-granular fragment-major layout (K only needs to divide 256, so
// ViT's K=768 works): one A block = 128 rows x 256 bits = [tm 8][lane 32][4]
// = 1024 words; one B block = 64 cols x 256 bits = [tn 8][lane 32][2] = 512.
__device__ __forceinline__ int frag256_off_A(int r, int w) {  // w in [0,8)
  int tm = r >> 4, rr = r & 15, g = rr & 7, half = rr >> 3;
  int tig = w & 3, hi = w >> 2;
  return (tm * 32 + g * 4 + tig) * 4 + (half + 2 * hi);
}
__device__ __forceinline__ int frag256_off_B(int c, int w) {
  int tn = c >> 3, g = c & 7;
  int tig = w & 3, hi = w >> 2;
  return (tn * 32 + g * 4 + tig) * 2 + hi;
}
__global__ void repack_A_frag256_kernel(const uint32_t* __restrict__ plain,
                                        uint32_t* __restrict__ frag,
                                        int M, int KW) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)M * KW) return;
  int m = (int)(idx / KW), w = (int)(idx % KW);
  int KT2 = KW / BK2W;
  int64_t blk = (int64_t)(m >> 7) * KT2 + (w >> 3);
  frag[blk * ACT_TILE_W + frag256_off_A(m & 127, w & 7)] = plain[idx];
}
__global__ void repack_B_frag256_kernel(const uint32_t* __restrict__ plain,
                                        uint32_t* __restrict__ frag,
                                        int N, int KW) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)N * KW) return;
  int n = (int)(idx / KW), w = (int)(idx % KW);
  int KT2 = KW / BK2W;
  int64_t blk = (int64_t)(n >> 6) * KT2 + (w >> 3);
  frag[blk * W_TILE_W + frag256_off_B(n & 63, w & 7)] = plain[idx];
}


// tile-major state, [slot][lane] transposed so every warp access is a
// contiguous 64/128B line: entry = ((tile*8+warp)*32 + slot)*32 + lane,
// slot = (i*NT2+j)*4 + v. The u4 tracer packs the v-pair (v0|v1, v2|v3) of a
// thread into one byte: byte = ((tile*8+warp)*16 + bslot)*32 + lane.
__host__ __device__ __forceinline__ void state_coords(int m, int n, int N,
                                                      int64_t& wbase, int& slot,
                                                      int& lane) {
  int mb = m >> 7, r = m & 127, nb = n >> 6, c = n & 63;
  int wm = r >> 5, ri = r & 31, i = ri >> 4, rr = ri & 15;
  int g8 = rr & 7, hb = rr >> 3;
  int wn = c >> 5, ci = c & 31, j = ci >> 3, cc = ci & 7;
  int tig = cc >> 1, b = cc & 1;
  wbase = ((int64_t)mb * (N >> 6) + nb) * 8 + wm * WN2 + wn;
  slot = (i * NT2 + j) * 4 + hb * 2 + b;
  lane = g8 * 4 + tig;
}
__host__ __device__ __forceinline__ int64_t state_idx(int m, int n, int N) {
  int64_t wb; int sl, ln;
  state_coords(m, n, N, wb, sl, ln);
  return (wb * 32 + sl) * 32 + ln;
}
__host__ __device__ __forceinline__ int64_t state_nib(int m, int n, int N) {
  int64_t wb; int sl, ln;
  state_coords(m, n, N, wb, sl, ln);
  return ((wb * 16 + (sl >> 1)) * 32 + ln) * 2 + (sl & 1);
}

__device__ __forceinline__ void bmma_z(int (&d)[4], const uint32_t (&a)[4],
                                       const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(0));
}

// ---------------------------------------------------------------------------
// WP = weight planes used this launch (1/2 = ladder prefixes, 4 = full)
// CST = compact state: V as s16, tracer as u4 (two cols per byte); needs
//       K*8 + theta < 32767 so V cannot overflow s16 (holds for ViT shapes)
// SK  = small-K mode: the whole K extent lives in smem — weights are loaded
//       ONCE and stay resident across all G waves, each wave streams only its
//       act frames; no pipeline, so short-K fill/drain cost disappears.
template <int WP, bool CST, bool SK>
__global__ void __launch_bounds__(N_THREADS, 2)
stbif_aw_kernel(const uint32_t* __restrict__ Pfrag,  // [T][M*KW] act frames
                const uint32_t* __restrict__ Nfrag,
                const uint32_t* __restrict__ Wplanes,  // [4][N*KW] frag, MSB 1st
                void* __restrict__ Vst, void* __restrict__ Sst,
                uint32_t* __restrict__ OutP,  // [T][M*(N/32)] ternary out
                uint32_t* __restrict__ OutN,
                int M, int N, int KW, int t0, int G, int theta, int smin,
                int smax) {
  const int mB = blockIdx.y, nB = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp / WN2, wn = warp % WN2;
  const int g8 = lane >> 2, tig = lane & 3;
  const int KT2 = KW / BK2W;                    // 256-bit tiles per row
  const int64_t fstride = (int64_t)M * KW;      // words per frame plane
  const int64_t wstride = (int64_t)N * KW;      // words per weight plane
  const int64_t ostride = (int64_t)M * (N >> 5);
  const int stage_words = 2 * ACT_TILE_W + WP * W_TILE_W;

  extern __shared__ uint32_t smem[];

  // ---- load one 256-bit k-tile of wave (t0+g) into stage s ----
  // frag256 layout makes both sides pure linear copies.
  auto stage_load = [&](int s, int gidx) {  // gidx in [0, G*KT2)
    int gg = gidx / KT2, kt2 = gidx % KT2;
    uint32_t* sA = smem + s * stage_words;
    uint32_t* sW = sA + 2 * ACT_TILE_W;
    int64_t ablk = (int64_t)(t0 + gg) * fstride +
                   ((int64_t)mB * KT2 + kt2) * ACT_TILE_W;
    __pipeline_memcpy_async(sA + tid * 4, Pfrag + ablk + tid * 4, 16);
    __pipeline_memcpy_async(sA + ACT_TILE_W + tid * 4, Nfrag + ablk + tid * 4,
                            16);
    int64_t wblk = ((int64_t)nB * KT2 + kt2) * W_TILE_W;
#pragma unroll
    for (int p = 0; p < WP; ++p)
      __pipeline_memcpy_async(sW + p * W_TILE_W + tid * 2,
                              Wplanes + p * wstride + wblk + tid * 2, 8);
  };

  // ---- membrane potential + packed tracer, resident across all G waves ----
  // tile-major state: this thread's 32 neurons are one contiguous 64B (V s16)
  // or 128B (V s32) run; tracer u4 = one 16B run.
  int V[MT2][NT2][4];
  uint32_t Spk[MT2][NT2];  // 4 tracers per reg (byte lanes, biased +128)
  const int64_t wtile =
      ((int64_t)mB * (N >> 6) + nB) * 8 + warp;  // warp state block
  if (CST) {
    const int16_t* Vp = (const int16_t*)Vst;
    const uint8_t* Sp = (const uint8_t*)Sst;
#pragma unroll
    for (int i = 0; i < MT2; ++i)
#pragma unroll
      for (int j = 0; j < NT2; ++j) {
        int sl = (i * NT2 + j) * 4;
#pragma unroll
        for (int v = 0; v < 4; ++v)
          V[i][j][v] = Vp[(wtile * 32 + sl + v) * 32 + lane];
        uint32_t b0 = Sp[(wtile * 16 + (sl >> 1)) * 32 + lane];
        uint32_t b1 = Sp[(wtile * 16 + (sl >> 1) + 1) * 32 + lane];
        Spk[i][j] = ((b0 & 15) + 128) | (((b0 >> 4) + 128) << 8) |
                    (((b1 & 15) + 128) << 16) | (((b1 >> 4) + 128) << 24);
      }
  } else {
    const int* Vp = (const int*)Vst;
    const int8_t* Sp = (const int8_t*)Sst;
#pragma unroll
    for (int i = 0; i < MT2; ++i)
#pragma unroll
      for (int j = 0; j < NT2; ++j) {
        int sl = (i * NT2 + j) * 4;
#pragma unroll
        for (int v = 0; v < 4; ++v)
          V[i][j][v] = Vp[(wtile * 32 + sl + v) * 32 + lane];
        uint32_t four = 0;
#pragma unroll
        for (int v = 0; v < 4; ++v)
          four |= (uint32_t)(uint8_t)(Sp[(wtile * 32 + sl + v) * 32 + lane] +
                                      128)
                  << (8 * v);
        Spk[i][j] = four;
      }
  }

  const int cwp[4] = {-8, 4, 2, 1};  // two's-complement plane weights

  // one 256-bit k-tile given tile-offset pointers; wPS = plane stride in sW
  auto compute_at = [&](const uint32_t* pP, const uint32_t* pN,
                        const uint32_t* sW, int wPS) {
    uint32_t aP[MT2][4], aN[MT2][4];
#pragma unroll
    for (int i = 0; i < MT2; ++i) {
      int tm = wm * MT2 + i;
      uint4 v = *(const uint4*)&pP[(tm * 32 + lane) * 4];
      aP[i][0] = v.x; aP[i][1] = v.y; aP[i][2] = v.z; aP[i][3] = v.w;
      v = *(const uint4*)&pN[(tm * 32 + lane) * 4];
      aN[i][0] = v.x; aN[i][1] = v.y; aN[i][2] = v.z; aN[i][3] = v.w;
    }
#pragma unroll
    for (int p = 0; p < WP; ++p) {
      uint32_t b[NT2][2];
#pragma unroll
      for (int j = 0; j < NT2; ++j) {
        int tn = wn * NT2 + j;
        uint2 v = *(const uint2*)&sW[p * wPS + (tn * 32 + lane) * 2];
        b[j][0] = v.x; b[j][1] = v.y;
      }
#pragma unroll
      for (int i = 0; i < MT2; ++i)
#pragma unroll
        for (int j = 0; j < NT2; ++j) {
          int tp[4], tn4[4];
          bmma_z(tp, aP[i], b[j]);
          bmma_z(tn4, aN[i], b[j]);
#pragma unroll
          for (int v = 0; v < 4; ++v)
            V[i][j][v] += (tp[v] - tn4[v]) * cwp[p];
        }
    }
  };
  auto compute = [&](int s) {
    const uint32_t* sA = smem + s * stage_words;
    compute_at(sA, sA + ACT_TILE_W, sA + 2 * ACT_TILE_W, W_TILE_W);
  };

  // ---- ST-BIF+ fire for wave (t0+gg): bipolar spike, tracer clamp ----
  auto fire = [&](int gg) {
#pragma unroll
    for (int i = 0; i < MT2; ++i) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t mp = 0, mn = 0;
#pragma unroll
        for (int j = 0; j < NT2; ++j) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            int v = half * 2 + b;
            int byte_idx = v;  // Spk byte order matches the c-fragment order
            int S = (int)((Spk[i][j] >> (8 * byte_idx)) & 0xffu) - 128;
            int val = V[i][j][v];
            int sp = 0;
            if (val >= theta && S < smax) sp = 1;
            else if (val < 0 && S > smin) sp = -1;
            V[i][j][v] = val - theta * sp;
            S += sp;
            Spk[i][j] = (Spk[i][j] & ~(0xffu << (8 * byte_idx))) |
                        ((uint32_t)(uint8_t)(S + 128) << (8 * byte_idx));
            int cl = j * 8 + 2 * tig + b;
            mp |= (uint32_t)(sp == 1) << cl;
            mn |= (uint32_t)(sp == -1) << cl;
          }
        }
        mp |= __shfl_xor_sync(~0u, mp, 1); mp |= __shfl_xor_sync(~0u, mp, 2);
        mn |= __shfl_xor_sync(~0u, mn, 1); mn |= __shfl_xor_sync(~0u, mn, 2);
        if (tig == 0) {
          int row_g = mB * BM + wm * 32 + i * 16 + half * 8 + g8;
          int64_t o = (int64_t)(t0 + gg) * ostride +
                      (int64_t)row_g * (N >> 5) + ((nB * 64 + wn * 32) >> 5);
          OutP[o] = mp;
          OutN[o] = mn;
        }
      }
    }
  };

  if (SK) {
    // ---- small-K: weights resident once, act streamed per wave ----
    const int wWords = KT2 * W_TILE_W;    // per plane, this CTA's 64 cols
    const int aWords = KT2 * ACT_TILE_W;  // per act plane, this row-block
    uint32_t* sW0 = smem;                 // [WP][wWords]
    uint32_t* sAct = smem + WP * wWords;  // [2][aWords]
#pragma unroll
    for (int p = 0; p < WP; ++p) {
      const uint32_t* src = Wplanes + p * wstride + (int64_t)nB * wWords;
      for (int o = tid * 4; o < wWords; o += N_THREADS * 4)
        __pipeline_memcpy_async(sW0 + p * wWords + o, src + o, 16);
    }
    auto load_act = [&](int g) {
      int64_t ab = (int64_t)(t0 + g) * fstride + (int64_t)mB * aWords;
      for (int o = tid * 4; o < aWords; o += N_THREADS * 4) {
        __pipeline_memcpy_async(sAct + o, Pfrag + ab + o, 16);
        __pipeline_memcpy_async(sAct + aWords + o, Nfrag + ab + o, 16);
      }
      __pipeline_commit();
    };
    load_act(0);
    __pipeline_commit();
    for (int g = 0; g < G; ++g) {
      __pipeline_wait_prior(0);
      __syncthreads();
      for (int kt = 0; kt < KT2; ++kt)
        compute_at(sAct + kt * ACT_TILE_W, sAct + aWords + kt * ACT_TILE_W,
                   sW0 + kt * W_TILE_W, wWords);
      __syncthreads();  // every warp done reading this wave's frames
      if (g + 1 < G) load_act(g + 1);  // same buffer — dead after compute;
      fire(g);                         // register-only fire hides the load
    }
  } else {
    const int total = G * KT2;
#pragma unroll
    for (int s = 0; s < STG - 1; ++s) {
      if (s < total) stage_load(s, s);
      __pipeline_commit();
    }
    for (int it = 0; it < total; ++it) {
      __pipeline_wait_prior(STG - 2);
      __syncthreads();
      int pf = it + STG - 1;
      if (pf < total) stage_load(pf % STG, pf);
      __pipeline_commit();
      compute(it % STG);
      if ((it + 1) % KT2 == 0) fire((it + 1) / KT2 - 1);
    }
  }

  // ---- state writeback (tile-major [slot][lane], coalesced) ----
  if (CST) {
    int16_t* Vp = (int16_t*)Vst;
    uint8_t* Sp = (uint8_t*)Sst;
#pragma unroll
    for (int i = 0; i < MT2; ++i)
#pragma unroll
      for (int j = 0; j < NT2; ++j) {
        int sl = (i * NT2 + j) * 4;
#pragma unroll
        for (int v = 0; v < 4; ++v)
          Vp[(wtile * 32 + sl + v) * 32 + lane] = (int16_t)V[i][j][v];
        uint32_t sp = Spk[i][j];
        Sp[(wtile * 16 + (sl >> 1)) * 32 + lane] =
            (uint8_t)(((sp & 0xff) - 128) | ((((sp >> 8) & 0xff) - 128) << 4));
        Sp[(wtile * 16 + (sl >> 1) + 1) * 32 + lane] =
            (uint8_t)((((sp >> 16) & 0xff) - 128) |
                      ((((sp >> 24) & 0xff) - 128) << 4));
      }
  } else {
    int* Vp = (int*)Vst;
    int8_t* Sp = (int8_t*)Sst;
#pragma unroll
    for (int i = 0; i < MT2; ++i)
#pragma unroll
      for (int j = 0; j < NT2; ++j) {
        int sl = (i * NT2 + j) * 4;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          Vp[(wtile * 32 + sl + v) * 32 + lane] = V[i][j][v];
          Sp[(wtile * 32 + sl + v) * 32 + lane] =
              (int8_t)((int)((Spk[i][j] >> (8 * v)) & 0xff) - 128);
        }
      }
  }
}

// ---------------------------------------------------------------------------
// data generation: Xq in [-8,7]; phase frames x_t = sgn(Xq)·[t < |Xq|]
__global__ void gen_xq_kernel(int8_t* Xq, int64_t n, uint32_t seed) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) Xq[i] = (int8_t)((int)(hash2(seed, (uint32_t)i) & 15) - 8);
}
__global__ void gen_frame_kernel(const int8_t* __restrict__ Xq,
                                 uint32_t* __restrict__ P, uint32_t* __restrict__ Nn,
                                 int M, int K, int KW, int t) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)M * K) return;
  int q = Xq[idx];
  bool pos = q > 0 && t < q, neg = q < 0 && t < -q;
  uint32_t pw = __ballot_sync(~0u, pos), nw = __ballot_sync(~0u, neg);
  int k = (int)(idx % K);
  if ((k & 31) == 0) {
    int m = (int)(idx / K);
    P[(int64_t)m * KW + (k >> 5)] = pw;
    Nn[(int64_t)m * KW + (k >> 5)] = nw;
  }
}
// weights: s4 in [-8,7]; plane p bit = bit (3-p) of (w & 0xF); plain [N][KW]
__global__ void gen_wplane_kernel(const int8_t* __restrict__ W,  // [K][N]
                                  uint32_t* __restrict__ plane,  // [N][KW]
                                  int K, int N, int KW, int p) {
  int64_t wid = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (wid >= (int64_t)N * KW) return;
  int n = (int)(wid / KW), w = (int)(wid % KW);
  int k = w * 32 + lane;
  int val = W[(int64_t)k * N + n] & 0xF;
  bool bit = (val >> (3 - p)) & 1;
  uint32_t word = __ballot_sync(~0u, bit);
  if (lane == 0) plane[(int64_t)n * KW + w] = word;
}
__global__ void gen_w_kernel(int8_t* W, int8_t* WlsbT, int8_t* Wp2T, int K,
                             int N, uint32_t seed) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)K * N) return;
  int k = (int)(i / N), n = (int)(i % N);
  int8_t w = (int8_t)((int)(hash2(seed ^ 0x77113355u, (uint32_t)i) & 15) - 8);
  W[i] = w;
  WlsbT[(int64_t)n * K + k] = (int8_t)(w & 3);        // planes +2,+1
  Wp2T[(int64_t)n * K + k] = (int8_t)(((w >> 2) & 1) * 4);  // plane +4
}
__global__ void qann_act_kernel(const int* __restrict__ C,
                                int8_t* __restrict__ A, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int v = C[i] >> 6;                       // scale
  A[i] = (int8_t)max(-128, min(127, v));   // requantized activation
}
// S_in at ladder time tau: sgn(Xq)·min(|Xq|, tau)
__global__ void sin_kernel(const int8_t* Xq, int8_t* Sin, int64_t n, int tau) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int q = Xq[i];
  Sin[i] = (int8_t)(q > 0 ? min(q, tau) : -min(-q, tau));
}
__global__ void addV_kernel(int* V, const int* C, int M, int N) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * N) return;
  V[state_idx((int)(i / N), (int)(i % N), N)] += C[i];
}
__global__ void addV16_kernel(int16_t* V, const int* C, int M, int N) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * N) return;
  int64_t si = state_idx((int)(i / N), (int)(i % N), N);
  V[si] = (int16_t)(V[si] + C[i]);
}
__global__ void export_S_kernel(const void* St, int8_t* S, int M, int N,
                                int compact) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)M * N) return;
  int m = (int)(i / N), n = (int)(i % N);
  if (compact) {
    int64_t nib = state_nib(m, n, N);
    uint8_t b = ((const uint8_t*)St)[nib >> 1];
    S[i] = (int8_t)((nib & 1) ? (b >> 4) : (b & 15));
  } else {
    S[i] = ((const int8_t*)St)[state_idx(m, n, N)];
  }
}

// exact ST-BIF reference over sampled rows; checks frames and final tracer
__global__ void ref_kernel(const uint32_t* P, const uint32_t* Nn,  // [T] plain
                           const uint32_t* Wpl,  // [4][N*KW] plain
                           const uint32_t* OutP, const uint32_t* OutN,
                           const int8_t* Sst, const int* rows, int n_rows,
                           int M, int N, int KW, int T, int theta, int smin,
                           int smax, int check_frames,
                           unsigned long long* mism) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)n_rows * N) return;
  int m = rows[idx / N], n = (int)(idx % N);
  int64_t fs = (int64_t)M * KW, ws = (int64_t)N * KW, os = (int64_t)M * (N >> 5);
  const int c[4] = {-8, 4, 2, 1};
  long long V = 0; int S = 0;
  for (int t = 0; t < T; ++t) {
    long long I = 0;
    for (int p = 0; p < 4; ++p)
      for (int w = 0; w < KW; ++w) {
        uint32_t wb = Wpl[p * ws + (int64_t)n * KW + w];
        I += (long long)c[p] *
             (__popc(P[t * fs + (int64_t)m * KW + w] & wb) -
              __popc(Nn[t * fs + (int64_t)m * KW + w] & wb));
      }
    V += I;
    int sp = 0;
    if (V >= theta && S < smax) sp = 1;
    else if (V < 0 && S > smin) sp = -1;
    V -= (long long)theta * sp;
    S += sp;
    if (check_frames) {
      int gp = (OutP[t * os + (int64_t)m * (N >> 5) + (n >> 5)] >> (n & 31)) & 1;
      int gn = (OutN[t * os + (int64_t)m * (N >> 5) + (n >> 5)] >> (n & 31)) & 1;
      if (gp - gn != sp) atomicAdd(mism, 1ULL);
    }
  }
  if (Sst[(int64_t)m * N + n] != (int8_t)S) atomicAdd(mism + 1, 1ULL);
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  int M = 4096, N = 4096, K = 4096, T = 24, tau = 4, reps = 20, B = 1;
  bool w1first = false;
  uint32_t seed = 42;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&] { return std::string(argv[++i]); };
    if (a == "--M") M = atoi(nx().c_str());
    else if (a == "--N") N = atoi(nx().c_str());
    else if (a == "--K") K = atoi(nx().c_str());
    else if (a == "--T") T = atoi(nx().c_str());
    else if (a == "--tau") tau = atoi(nx().c_str());
    else if (a == "--reps") reps = atoi(nx().c_str());
    else if (a == "--B") B = atoi(nx().c_str());
    else if (a == "--w1first") w1first = true;
  }
  M *= B;  // batch folds into rows
  const int KW = K / 32, smin = 0, smax = 15;
  const int theta = K / 8;
  const bool cst = (int64_t)K * 8 + theta < 30000;  // s16-V safe range
  printf("ST-BIF+ AW layer: M=%d N=%d K=%d T=%d tau=%d theta=%d levels=[%d,%d] "
         "state=%s\n",
         M, N, K, T, tau, theta, smin, smax, cst ? "s16V+u4S" : "s32V+s8S");

  DevBuf<int8_t> Xq, W, WlsbT, Wp2T, Sin, Sst, Aq;
  DevBuf<uint32_t> P, Nn, Pf, Nf, Wpl, Wplf, OutP, OutN;
  DevBuf<int> Vst, Corr;
  Xq.alloc((size_t)M * K); W.alloc((size_t)K * N); WlsbT.alloc((size_t)N * K);
  Wp2T.alloc((size_t)N * K); Sin.alloc((size_t)M * K); Sst.alloc((size_t)M * N);
  Aq.alloc((size_t)M * N);
  P.alloc((size_t)T * M * KW); Nn.alloc((size_t)T * M * KW);
  Pf.alloc((size_t)T * M * KW); Nf.alloc((size_t)T * M * KW);
  Wpl.alloc((size_t)4 * N * KW); Wplf.alloc((size_t)4 * N * KW);
  OutP.alloc((size_t)T * M * (N / 32)); OutN.alloc((size_t)T * M * (N / 32));
  Vst.alloc((size_t)M * N); Corr.alloc((size_t)M * N);

  int64_t ew = (int64_t)M * K, wn_ = (int64_t)K * N;
  gen_xq_kernel<<<(unsigned)((ew + 255) / 256), 256>>>(Xq.p, ew, seed);
  gen_w_kernel<<<(unsigned)((wn_ + 255) / 256), 256>>>(W.p, WlsbT.p, Wp2T.p, K,
                                                       N, seed * 7);
  for (int t = 0; t < T; ++t) {
    gen_frame_kernel<<<(unsigned)((ew + 255) / 256), 256>>>(
        Xq.p, P.p + (int64_t)t * M * KW, Nn.p + (int64_t)t * M * KW, M, K, KW, t);
    repack_A_frag256_kernel<<<(unsigned)((ew / 32 + 255) / 256), 256>>>(
        P.p + (int64_t)t * M * KW, Pf.p + (int64_t)t * M * KW, M, KW);
    repack_A_frag256_kernel<<<(unsigned)((ew / 32 + 255) / 256), 256>>>(
        Nn.p + (int64_t)t * M * KW, Nf.p + (int64_t)t * M * KW, M, KW);
  }
  for (int p = 0; p < 4; ++p) {
    gen_wplane_kernel<<<(unsigned)(((int64_t)N * KW * 32 + 255) / 256), 256>>>(
        W.p, Wpl.p + (int64_t)p * N * KW, K, N, KW, p);
    repack_B_frag256_kernel<<<(unsigned)(((int64_t)N * KW + 255) / 256), 256>>>(
        Wpl.p + (int64_t)p * N * KW, Wplf.p + (int64_t)p * N * KW, N, KW);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  DevBuf<uint8_t> Sc;          // compact tracer (tile-major u4)
  DevBuf<int8_t> Sst8;         // non-compact tracer (tile-major s8)
  Sc.alloc((size_t)M * N / 2);
  Sst8.alloc((size_t)M * N);
  const int KT2h = KW / BK2W;
#define SET_ATTR(WPv, CSTv, SKv)                                              \
  CUDA_CHECK(cudaFuncSetAttribute(stbif_aw_kernel<WPv, CSTv, SKv>,            \
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,\
                                  49152));
  SET_ATTR(1, false, false) SET_ATTR(1, false, true)
  SET_ATTR(1, true, false)  SET_ATTR(1, true, true)
  SET_ATTR(2, false, false) SET_ATTR(2, false, true)
  SET_ATTR(2, true, false)  SET_ATTR(2, true, true)
  SET_ATTR(4, false, false) SET_ATTR(4, false, true)
  SET_ATTR(4, true, false)  SET_ATTR(4, true, true)
#undef SET_ATTR
  dim3 grid(N / 64, M / BM);

  auto wave = [&](int wp, int t0, int G) {
    void* vp = Vst.p;
    void* sp = cst ? (void*)Sc.p : (void*)Sst8.p;
    size_t smem_sk =
        ((size_t)wp * KT2h * W_TILE_W + 2 * (size_t)KT2h * ACT_TILE_W) * 4;
    bool sk = smem_sk <= 49152;
    size_t smem =
        sk ? smem_sk : (size_t)STG * (2 * ACT_TILE_W + wp * W_TILE_W) * 4;
#define LNCH(WPv, CSTv, SKv)                                                  \
  stbif_aw_kernel<WPv, CSTv, SKv><<<grid, N_THREADS, smem>>>(                 \
      Pf.p, Nf.p, Wplf.p, vp, sp, OutP.p, OutN.p, M, N, KW, t0, G, theta,     \
      smin, smax)
    if (cst) {
      if (sk) { if (wp == 4) LNCH(4, true, true); else if (wp == 2) LNCH(2, true, true); else LNCH(1, true, true); }
      else    { if (wp == 4) LNCH(4, true, false); else if (wp == 2) LNCH(2, true, false); else LNCH(1, true, false); }
    } else {
      if (sk) { if (wp == 4) LNCH(4, false, true); else if (wp == 2) LNCH(2, false, true); else LNCH(1, false, true); }
      else    { if (wp == 4) LNCH(4, false, false); else if (wp == 2) LNCH(2, false, false); else LNCH(1, false, false); }
    }
#undef LNCH
  };
  auto wp_of = [&](int t) {
    if (w1first && t == 0) return 1;
    return t < tau ? 2 : 4;
  };
  auto sync_S = [&] {  // materialize tracer as plain row-major s8 for checks
    export_S_kernel<<<(unsigned)(((int64_t)M * N + 255) / 256), 256>>>(
        cst ? (void*)Sc.p : (void*)Sst8.p, Sst.p, M, N, cst ? 1 : 0);
  };
  auto zero_state = [&] { Vst.zero(); Sst.zero(); Sc.zero(); Sst8.zero(); };

  // ---------------- full-precision run + exact check --------------------
  zero_state();
  std::vector<float> wave_ms(T);
  for (int t = 0; t < T; ++t) {
    auto s = time_kernel([&] { wave(4, t, 1); }, 0, 1);
    wave_ms[t] = s.ms_min;
  }
  {
    int n_rows = std::min(M, M >= 4096 ? 128 : M);
    std::vector<int> rows(n_rows);
    for (int i = 0; i < n_rows; ++i) rows[i] = (int)(((int64_t)i * M) / n_rows);
    DevBuf<int> dr; dr.alloc(n_rows);
    CUDA_CHECK(cudaMemcpy(dr.p, rows.data(), n_rows * 4, cudaMemcpyHostToDevice));
    sync_S();
    DevBuf<unsigned long long> mm; mm.alloc(2); mm.zero();
    ref_kernel<<<(unsigned)(((int64_t)n_rows * N + 255) / 256), 256>>>(
        P.p, Nn.p, Wpl.p, OutP.p, OutN.p, Sst.p, dr.p, n_rows, M, N, KW, T,
        theta, smin, smax, 1, mm.p);
    unsigned long long h[2];
    CUDA_CHECK(cudaMemcpy(h, mm.p, 16, cudaMemcpyDeviceToHost));
    printf("full-precision: frames %s (%llu), final tracer %s (%llu)\n",
           h[0] ? "FAIL" : "bit-exact", h[0], h[1] ? "FAIL" : "bit-exact", h[1]);
    if (h[0] || h[1]) return 2;
  }
  // reference equilibrium tracer for the ladder comparison
  std::vector<int8_t> S_ref((size_t)M * N);
  CUDA_CHECK(cudaMemcpy(S_ref.data(), Sst.p, (size_t)M * N, cudaMemcpyDeviceToHost));

  // ---------------- ladder run: WP=2 for t<tau, correct, WP=4 after -----
  zero_state();
  std::vector<float> ladder_ms(T);
  float corr_ms = 0;
  Int8Runner corr_r, corr2_r;
  corr_r.init(WlsbT.p, nullptr, Sin.p, Corr.p, M, N, K);  // handle setup once
  corr2_r.init(Wp2T.p, nullptr, Sin.p, Corr.p, M, N, K);
  auto apply_corr = [&](Int8Runner& r, int upto) {
    sin_kernel<<<(unsigned)((ew + 255) / 256), 256>>>(Xq.p, Sin.p, ew, upto);
    r.run();
    if (cst)
      addV16_kernel<<<(unsigned)(((int64_t)M * N + 255) / 256), 256>>>(
          (int16_t*)Vst.p, Corr.p, M, N);
    else
      addV_kernel<<<(unsigned)(((int64_t)M * N + 255) / 256), 256>>>(
          Vst.p, Corr.p, M, N);
  };
  for (int t = 0; t < T; ++t) {
    if (w1first && t == 1) apply_corr(corr2_r, 1);  // missed +4 plane of wave 0
    if (t == tau) {  // exact deferred LSB correction: V += S_in · W_lsb
      cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
      cudaEventRecord(e0);
      sin_kernel<<<(unsigned)((ew + 255) / 256), 256>>>(Xq.p, Sin.p, ew, tau);
      corr_r.run();
      if (cst)
        addV16_kernel<<<(unsigned)(((int64_t)M * N + 255) / 256), 256>>>(
            (int16_t*)Vst.p, Corr.p, M, N);
      else
        addV_kernel<<<(unsigned)(((int64_t)M * N + 255) / 256), 256>>>(
            Vst.p, Corr.p, M, N);
      cudaEventRecord(e1); cudaEventSynchronize(e1);
      cudaEventElapsedTime(&corr_ms, e0, e1);
    }
    auto s = time_kernel([&] { wave(wp_of(t), t, 1); }, 0, 1);
    ladder_ms[t] = s.ms_min;
  }
  corr_r.destroy(); corr2_r.destroy();
  {
    sync_S();
    std::vector<int8_t> S_lad((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(S_lad.data(), Sst.p, (size_t)M * N, cudaMemcpyDeviceToHost));
    int64_t diff = 0;
    for (int64_t i = 0; i < (int64_t)M * N; ++i) diff += S_lad[i] != S_ref[i];
    printf("ladder(tau=%d): equilibrium tracer vs full-precision: %s (%lld diff), corr=%.3fms\n",
           tau, diff ? "MISMATCH" : "bit-exact", (long long)diff, corr_ms);
    if (diff) return 2;
  }

  // ---------------- steady-state timing: G-block curve ------------------
  printf("\nper-wave ms (median of %d):\n  t     full-W4   ladder\n", reps);
  float lad0 = 0;
  for (int t = 0; t < std::min(T, 8); ++t) {
    zero_state();
    auto f = time_kernel([&] { wave(4, t, 1); }, 3, reps);
    auto l = time_kernel([&] { wave(wp_of(t), t, 1); }, 3, reps);
    if (t == 0) lad0 = l.ms_median;
    printf("  %2d    %7.4f   %7.4f\n", t, f.ms_median, l.ms_median);
  }
  printf("\nG-block amortization (full-W4, %d-wave block):\n", T);
  for (int G : {1, 2, 4}) {
    zero_state();
    auto s = time_kernel(
        [&] { for (int t = 0; t < 8; t += G) wave(4, t, G); }, 3, reps);
    printf("  G=%d: 8 waves in %.4f ms  (%.4f ms/wave)\n", G, s.ms_median,
           s.ms_median / 8);
  }

  // QANN INT8 anchor (same layer, one pass)
  {
    DevBuf<int8_t> A8; A8.alloc((size_t)M * K);
    CUDA_CHECK(cudaMemcpy(A8.p, Xq.p, (size_t)M * K, cudaMemcpyDeviceToDevice));
    Int8Runner r; r.init(WlsbT.p /*any s8 [N][K]*/, nullptr, A8.p, Corr.p, M, N, K);
    r.run(); CUDA_CHECK(cudaDeviceSynchronize());
    auto q = time_kernel([&] { r.run(); }, 3, reps);
    auto qf = time_kernel(
        [&] {
          r.run();
          qann_act_kernel<<<(unsigned)(((int64_t)M * N + 255) / 256), 256>>>(
              Corr.p, Aq.p, (int64_t)M * N);
        },
        3, reps);
    printf("\nQANN anchor: INT8 GEMM %.4f ms; +act epilogue %.4f ms\n",
           q.ms_median, qf.ms_median);
    printf("HEADLINE: SNN wave-1 (ladder) %.4f ms vs QANN-fair %.4f ms = "
           "%.2fx\n", lad0, qf.ms_median, qf.ms_median / lad0);
    printf("SUMMARY M=%d N=%d K=%d wave1=%.4f qann=%.4f qann_fair=%.4f "
           "ratio=%.3f\n",
           M, N, K, lad0, q.ms_median, qf.ms_median, qf.ms_median / lad0);
    r.destroy();
  }
  return 0;
}
