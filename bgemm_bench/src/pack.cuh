// pack.cuh — spike/weight generation, bit-packing, CSR build, tile occupancy
//
// Single source of truth for the activation is the pair of packed bit planes
//   P (bit=1 where a==+1)   N (bit=1 where a==-1; empty for binary act)
// stored row-major [M][KW] u32, bit i of word w <=> k = w*32+i.
// Everything else (fp16 dense, int8 dense, CSR) is expanded from the planes,
// so all kernels consume bit-identical data.
#pragma once
#include "common.cuh"

enum class Act { Binary, Ternary };
enum class Pattern { Random, ColBlock };

// ---------------------------------------------------------------------------
// Spike generation directly into packed planes via __ballot_sync.
// pattern Random  : element-wise Bernoulli(1-s)
// pattern ColBlock: aligned groups of BK_BITS input neurons are fully silent;
//                   the silent groups are chosen deterministically on the host
//                   (exact count round(g*KB), passed as a bitmask; K <= 32768)
//                   and active groups fire at rate r.
//                   For target overall sparsity s: s>=0.5 -> g=2s-1, r=0.5
//                                                  s< 0.5 -> g=0,    r=1-s
// Ternary: fired spikes are +1/-1 with probability 1/2 each.
// ---------------------------------------------------------------------------
__global__ void gen_planes_kernel(uint32_t* __restrict__ P,
                                  uint32_t* __restrict__ Nn,
                                  int M, int K, int KW,
                                  float fire_rate, uint64_t silent_mask,
                                  int ternary, uint32_t seed) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // element id
  int64_t total = (int64_t)M * K;
  if (idx >= total) return;
  int m = (int)(idx / K);
  int k = (int)(idx % K);

  float rate = fire_rate;
  int kg = k / BK_BITS;
  if ((silent_mask >> (kg & 63)) & 1ull) rate = 0.0f;
  bool fire = hash_unit(seed, (uint32_t)(idx & 0xffffffff) ^ (uint32_t)(idx >> 32) * 0x9E3779B9u) < rate;
  bool pos = fire, neg = false;
  if (ternary && fire) {
    bool sgn = (hash2(seed ^ 0x5EED5EEDu, (uint32_t)idx) & 1u) != 0;
    pos = sgn; neg = !sgn;
  }
  uint32_t pw = __ballot_sync(0xffffffffu, pos);
  uint32_t nw = __ballot_sync(0xffffffffu, neg);
  if ((k & 31) == 0) {  // lane owning bit 0 of this word writes it
    int w = k >> 5;
    P[(int64_t)m * KW + w] = pw;
    Nn[(int64_t)m * KW + w] = nw;
  }
}

// Expand planes -> dense fp16 and int8 activation matrices (row-major M x K)
__global__ void expand_act_kernel(const uint32_t* __restrict__ P,
                                  const uint32_t* __restrict__ Nn,
                                  __half* __restrict__ Af16,
                                  int8_t* __restrict__ As8,
                                  int M, int K, int KW) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)M * K) return;
  int m = (int)(idx / K), k = (int)(idx % K);
  uint32_t pw = P[(int64_t)m * KW + (k >> 5)];
  uint32_t nw = Nn[(int64_t)m * KW + (k >> 5)];
  int b = k & 31;
  int v = ((pw >> b) & 1) - (int)((nw >> b) & 1);
  Af16[idx] = __int2half_rn(v);
  As8[idx] = (int8_t)v;
}

// Weights: fp16 uniform in [-1,1] excluding tiny values, row-major K x N.
// Also emits:  Ws8T  [N][K] int8 (round(w*63), K-major for IMMA TN gemm)
//              Wbits [N][KW] packed sign plane (bit=1 iff w>0), K-major
__global__ void gen_weights_kernel(__half* __restrict__ Wf16,
                                   int8_t* __restrict__ Ws8T,
                                   int K, int N, uint32_t seed) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)K * N) return;
  int k = (int)(idx / N), n = (int)(idx % N);
  float u = hash_unit(seed ^ 0x77E1647Du, (uint32_t)idx) * 2.0f - 1.0f;
  if (fabsf(u) < 1.0f / 64.0f) u = (u >= 0 ? 1.0f : -1.0f) / 64.0f;  // avoid ~0
  Wf16[idx] = __float2half(u);
  Ws8T[(int64_t)n * K + k] = (int8_t)lrintf(u * 63.0f);
}

__global__ void pack_weight_bits_kernel(const __half* __restrict__ Wf16,
                                        uint32_t* __restrict__ Wbits,
                                        int K, int N, int KW) {
  // one warp packs 32 consecutive k for one column n
  int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int64_t n_words = (int64_t)N * KW;
  if (warp_id >= n_words) return;
  int n = (int)(warp_id / KW);
  int w = (int)(warp_id % KW);
  int k = w * 32 + lane;
  bool bit = __half2float(Wf16[(int64_t)k * N + n]) > 0.0f;
  uint32_t word = __ballot_sync(0xffffffffu, bit);
  if (lane == 0) Wbits[(int64_t)n * KW + w] = word;
}

// ---------------------------------------------------------------------------
// Fragment-major global layout for the b1 kernels: the packed planes are
// stored per (row-block, k-tile) exactly in the order the mma fragments are
// consumed, so gmem->smem staging is a pure linear 16B cp.async stream.
// Word index inside one 128x512-bit A block (2048 words = 8 KB):
//   frag_off_A(r, w) with r in [0,128), w in [0,16)   (same math as smem)
// B blocks are 64 cols x 512 bits (1024 words = 4 KB), a 128-col CTA reads
// two consecutive blocks.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int frag_off_A(int r, int w) {
  int tm = r >> 4, rr = r & 15, g = rr & 7, half = rr >> 3;
  int ks = w >> 3, ww = w & 7, tig = ww & 3, hi = ww >> 2;
  return (((tm * 2 + ks) * 32) + (g * 4 + tig)) * 4 + (half + 2 * hi);
}
__device__ __forceinline__ int frag_off_B64(int c, int w) {  // c in [0,64)
  int tn = c >> 3, g = c & 7;
  int ks = w >> 3, ww = w & 7, tig = ww & 3, hi = ww >> 2;
  return (((tn * 2 + ks) * 32) + (g * 4 + tig)) * 2 + hi;
}
constexpr int FRAG_A_BLOCK = BM * BKW;  // 2048 words per (mb, kt)
constexpr int FRAG_B_BLOCK = 64 * BKW;  // 1024 words per (nb64, kt)

// plain [M][KW] -> frag [mb][kt][2048]
__global__ void repack_A_frag_kernel(const uint32_t* __restrict__ plain,
                                     uint32_t* __restrict__ frag,
                                     int M, int KW) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)M * KW) return;
  int m = (int)(idx / KW), w = (int)(idx % KW);
  int KT = KW / BKW;
  int64_t blk = (int64_t)(m >> 7) * KT + (w >> 4);
  frag[blk * FRAG_A_BLOCK + frag_off_A(m & 127, w & 15)] = plain[idx];
}

// plain [N][KW] -> frag [nb64][kt][1024]
__global__ void repack_B_frag_kernel(const uint32_t* __restrict__ plain,
                                     uint32_t* __restrict__ frag,
                                     int N, int KW) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)N * KW) return;
  int n = (int)(idx / KW), w = (int)(idx % KW);
  int KT = KW / BKW;
  int64_t blk = (int64_t)(n >> 6) * KT + (w >> 4);
  frag[blk * FRAG_B_BLOCK + frag_off_B64(n & 63, w & 15)] = plain[idx];
}

// Standalone pack pass fp16 dense -> fragment-major bit planes (the cost a
// non-fused pipeline would pay before every BGEMM call; writing the frag
// layout instead of row-major is pure addressing, same ballot count)
__global__ void pack_act_from_f16_kernel(const __half* __restrict__ A,
                                         uint32_t* __restrict__ Pfrag,
                                         uint32_t* __restrict__ Nfrag,
                                         int M, int K, int KW) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)M * K) return;
  float v = __half2float(A[idx]);
  uint32_t pw = __ballot_sync(0xffffffffu, v > 0.0f);
  uint32_t nw = __ballot_sync(0xffffffffu, v < 0.0f);
  int k = (int)(idx % K);
  if ((k & 31) == 0) {
    int m = (int)(idx / K);
    int w = k >> 5;
    int KT = KW / BKW;
    int64_t blk = (int64_t)(m >> 7) * KT + (w >> 4);
    int64_t off = blk * FRAG_A_BLOCK + frag_off_A(m & 127, w & 15);
    Pfrag[off] = pw;
    Nfrag[off] = nw;
  }
}

// ---------------------------------------------------------------------------
// CSR build from planes (values +1/-1 as fp16), row-major A of shape M x K
// ---------------------------------------------------------------------------
__global__ void row_nnz_kernel(const uint32_t* __restrict__ P,
                               const uint32_t* __restrict__ Nn,
                               int* __restrict__ cnt, int M, int KW) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int c = 0;
  for (int w = 0; w < KW; ++w)
    c += __popc(P[(int64_t)m * KW + w] | Nn[(int64_t)m * KW + w]);
  cnt[m] = c;
}

__global__ void fill_csr_kernel(const uint32_t* __restrict__ P,
                                const uint32_t* __restrict__ Nn,
                                const int* __restrict__ rowptr,
                                int* __restrict__ colind,
                                __half* __restrict__ vals, int M, int KW) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int pos = rowptr[m];
  for (int w = 0; w < KW; ++w) {
    uint32_t pw = P[(int64_t)m * KW + w], nw = Nn[(int64_t)m * KW + w];
    uint32_t any = pw | nw;
    while (any) {
      int b = __ffs(any) - 1;
      any &= any - 1;
      colind[pos] = w * 32 + b;
      vals[pos] = ((pw >> b) & 1) ? __float2half(1.0f) : __float2half(-1.0f);
      ++pos;
    }
  }
}

// ---------------------------------------------------------------------------
// Tile occupancy for the block-sparse BGEMM:
// flag[mb][kb] = 1 iff any bit of P|N set in rows [mb*BM,+BM) x bits [kb*BK,+BK)
// One CTA per (mb, kb); 256 threads OR-reduce 2*BM*BKW words.
// ---------------------------------------------------------------------------
__global__ void tile_occupancy_kernel(const uint32_t* __restrict__ P,
                                      const uint32_t* __restrict__ Nn,
                                      uint8_t* __restrict__ flags,
                                      int M, int KW, int KB) {
  int mb = blockIdx.y, kb = blockIdx.x;
  uint32_t acc = 0;
  for (int i = threadIdx.x; i < BM * BKW; i += blockDim.x) {
    int r = mb * BM + i / BKW;
    int w = kb * BKW + i % BKW;
    if (r < M) acc |= P[(int64_t)r * KW + w] | Nn[(int64_t)r * KW + w];
  }
  __shared__ uint32_t red[N_THREADS / 32];
  for (int off = 16; off; off >>= 1) acc |= __shfl_down_sync(~0u, acc, off);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t total = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) total |= red[i];
    flags[(int64_t)mb * KB + kb] = total != 0;
  }
}

// Count set bits of P|N (actual nnz) — block-reduced atomic
__global__ void popcount_planes_kernel(const uint32_t* __restrict__ P,
                                       const uint32_t* __restrict__ Nn,
                                       int64_t n_words,
                                       unsigned long long* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned v = 0;
  if (i < n_words) v = __popc(P[i] | Nn[i]);
  for (int off = 16; off; off >>= 1) v += __shfl_down_sync(~0u, v, off);
  if ((threadIdx.x & 31) == 0 && v) atomicAdd(out, (unsigned long long)v);
}
