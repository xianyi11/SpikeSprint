// bmma.cuh — custom b1 tensor-core GEMM kernels (sm_80+ mma.sync path)
//
//   D(s32) = popc(A & B) + C     via mma.sync.aligned.m16n8k256.s32.b1.b1.s32.and.popc
//
// Activation planes: P (+1 bits) and, for ternary, N (-1 bits):
//   acc = popc(P & W) - popc(N & W)
//
// Variants (template):
//   PLANES  : 1 = binary {0,1} act, 2 = ternary {-1,0,1} act
//   FUSED   : false = write s32 C ; true = threshold -> packed 1-bit spike out
//   SPARSE  : false = dense K loop ; true = per-row-block list of non-empty
//             K-tiles (block-sparse over BM x BK_BITS activation tiles)
//
// Data path (v3):
//   * Operands live in gmem in FRAGMENT-MAJOR layout (see pack.cuh): each
//     (row-block, k-tile) is one contiguous 8 KB (A) / 4 KB (B64) blob in
//     exactly the order fragments are consumed. gmem->smem staging is a pure
//     linear 16B cp.async stream (2-4 ops/thread/tile), and inner-loop
//     ld.shared.v4/v2 are conflict-free by construction (no ldmatrix for b1).
//   * STAGES>=3 runs a single-barrier pipeline: the prefetch target stage is
//     the one read two iterations ago, so the top-of-loop barrier already
//     orders writes after reads and the end-of-compute barrier disappears.
//   * Geometry per PLANES (measured on RTX 4090): binary CTA 128x128, warp
//     tile 64x32; ternary CTA 128x64, warp tile 32x32 (B tile shared across
//     planes; wider tiles exceed the 128-reg budget).
#pragma once
#include <cuda_pipeline.h>
#include "common.cuh"
#include "pack.cuh"

#ifndef BGEMM_BSTAGES
#define BGEMM_BSTAGES 3  // pipeline depth for PLANES=1 (>=3 -> single barrier)
#endif
#ifndef BGEMM_TSTAGES
#define BGEMM_TSTAGES 2  // pipeline depth for PLANES=2
#endif

template <int PLANES>
struct BGeom {
  static constexpr int BN = PLANES == 1 ? 128 : 64;  // CTA cols
  static constexpr int WM = PLANES == 1 ? 2 : 4;     // warp grid M
  static constexpr int WN = PLANES == 1 ? 4 : 2;     // warp grid N
  static constexpr int MT = PLANES == 1 ? 4 : 2;     // m16 tiles per warp
  static constexpr int NT = 4;                       // n8 tiles per warp
  static constexpr int NB64 = BN / 64;               // 64-col B blocks per CTA
  static constexpr int STAGES = PLANES == 1 ? BGEMM_BSTAGES : BGEMM_TSTAGES;
  static constexpr int A_WORDS = FRAG_A_BLOCK;       // 2048 per plane per stage
  static constexpr int B_WORDS = NB64 * FRAG_B_BLOCK;
  static constexpr int STAGE_WORDS = PLANES * A_WORDS + B_WORDS;
  static constexpr size_t SMEM_BYTES = (size_t)STAGES * STAGE_WORDS * 4;
};

// s32 += popc(a & b) over one 16x8x256-bit tile
__device__ __forceinline__ void bmma16x8x256(int (&c)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------------------
template <int PLANES, bool FUSED, bool SPARSE>
__global__ void __launch_bounds__(N_THREADS, 2)
bgemm_b1_kernel(const uint32_t* __restrict__ Pfrag,
                const uint32_t* __restrict__ Nfrag,
                const uint32_t* __restrict__ Wfrag,
                int* __restrict__ C, uint32_t* __restrict__ OutBits,
                int M, int N, int KW,  // KW = K/32
                int theta,
                const int* __restrict__ tile_list,  // [MB][max_tiles] (SPARSE)
                const int* __restrict__ tile_cnt,   // [MB]            (SPARSE)
                int max_tiles) {
  using G = BGeom<PLANES>;
  const int mB = blockIdx.y, nB = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp / G::WN, wn = warp % G::WN;
  const int KT = KW / BKW;

  extern __shared__ uint32_t smem[];
  const uint32_t* planes[2] = {Pfrag, Nfrag};

  int n_tiles;
  if (SPARSE) n_tiles = tile_cnt[mB];
  else        n_tiles = KT;

  auto tile_at = [&](int i) -> int {
    if (SPARSE) return tile_list[(int64_t)mB * max_tiles + i];
    return i;
  };

  // ---- linear 16B async copy of one K-tile into stage s ----
  auto stage_load = [&](int s, int kt) {
    uint32_t* sA = smem + s * G::STAGE_WORDS;
    uint32_t* sB = sA + PLANES * G::A_WORDS;
#pragma unroll
    for (int pl = 0; pl < PLANES; ++pl) {
      const uint32_t* src =
          planes[pl] + ((int64_t)mB * KT + kt) * FRAG_A_BLOCK;
#pragma unroll
      for (int i = 0; i < G::A_WORDS / (4 * N_THREADS); ++i) {  // 2x 16B
        int o = (tid + i * N_THREADS) * 4;
        __pipeline_memcpy_async(sA + pl * G::A_WORDS + o, src + o, 16);
      }
    }
#pragma unroll
    for (int h = 0; h < G::NB64; ++h) {
      const uint32_t* src =
          Wfrag + ((int64_t)(nB * G::NB64 + h) * KT + kt) * FRAG_B_BLOCK;
      __pipeline_memcpy_async(sB + h * FRAG_B_BLOCK + tid * 4, src + tid * 4,
                              16);  // 1024 words / 256 thr = one 16B each
    }
  };

  int acc[PLANES][G::MT][G::NT][4];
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
                                             (((tn & 7) * 2 + ks) * 32 + lane) *
                                                 2];
          b[j][0] = v.x; b[j][1] = v.y;
        }
#pragma unroll
        for (int i = 0; i < G::MT; ++i)
#pragma unroll
          for (int j = 0; j < G::NT; ++j) bmma16x8x256(acc[pl][i][j], a[i], b[j]);
      }
    }
  };

  if (n_tiles > 0) {
#pragma unroll
    for (int s = 0; s < G::STAGES - 1; ++s) {
      if (s < n_tiles) stage_load(s, tile_at(s));
      __pipeline_commit();
    }
    if (G::STAGES >= 3) {
      // single-barrier schedule: the prefetch target (stage (it-1)%S) was
      // last read in compute(it-1), which every warp finished before this
      // iteration's barrier.
      for (int it = 0; it < n_tiles; ++it) {
        __pipeline_wait_prior(G::STAGES - 2);
        __syncthreads();
        int pf = it + G::STAGES - 1;
        if (pf < n_tiles) stage_load(pf % G::STAGES, tile_at(pf));
        __pipeline_commit();
        compute(it % G::STAGES);
      }
    } else {
      for (int it = 0; it < n_tiles; ++it) {
        int pf = it + G::STAGES - 1;
        if (pf < n_tiles) stage_load(pf % G::STAGES, tile_at(pf));
        __pipeline_commit();
        __pipeline_wait_prior(G::STAGES - 1);
        __syncthreads();
        compute(it % G::STAGES);
        __syncthreads();  // this stage is the prefetch target next iteration
      }
    }
  }

  // ---- epilogue ----
  const int g = lane >> 2, tig = lane & 3;
  if (!FUSED) {
#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
#pragma unroll
      for (int j = 0; j < G::NT; ++j) {
        int v0 = acc[0][i][j][0], v1 = acc[0][i][j][1];
        int v2 = acc[0][i][j][2], v3 = acc[0][i][j][3];
        if (PLANES == 2) {
          v0 -= acc[1][i][j][0]; v1 -= acc[1][i][j][1];
          v2 -= acc[1][i][j][2]; v3 -= acc[1][i][j][3];
        }
        int row0 = mB * BM + wm * (G::MT * 16) + i * 16 + g;
        int col = nB * G::BN + wn * (G::NT * 8) + j * 8 + 2 * tig;
        *(int2*)&C[(int64_t)row0 * N + col] = make_int2(v0, v1);
        *(int2*)&C[(int64_t)(row0 + 8) * N + col] = make_int2(v2, v3);
      }
    }
  } else {
    // threshold -> packed 1-bit output, staged through smem
    // (per-warp MT*16 rows x 32 cols of predicate bytes)
    __syncthreads();  // everyone done with main-loop smem
    constexpr int ROWS = G::MT * 16;
    uint8_t* pred = (uint8_t*)smem + warp * (ROWS * 32);
#pragma unroll
    for (int i = 0; i < G::MT; ++i) {
#pragma unroll
      for (int j = 0; j < G::NT; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          int val = acc[0][i][j][v];
          if (PLANES == 2) val -= acc[1][i][j][v];
          int rl = i * 16 + (v >> 1) * 8 + g;   // v0,v1 row g ; v2,v3 row g+8
          int cl = j * 8 + 2 * tig + (v & 1);
          pred[rl * 32 + cl] = val > theta;
        }
      }
    }
    __syncwarp();
    // each lane packs rows lane, lane+32, ... into one u32 word per row
#pragma unroll
    for (int rr = lane; rr < ROWS; rr += 32) {
      uint32_t word = 0;
#pragma unroll
      for (int c2 = 0; c2 < 32; ++c2) word |= (uint32_t)pred[rr * 32 + c2] << c2;
      int row_g = mB * BM + wm * ROWS + rr;
      int wcol = (nB * G::BN + wn * 32) >> 5;
      OutBits[(int64_t)row_g * (N >> 5) + wcol] = word;
    }
  }
}

// ---------------------------------------------------------------------------
// launch helpers
// ---------------------------------------------------------------------------
struct BgemmArgs {
  const uint32_t *Pf, *Nf;    // fragment-major packed activation planes
  const uint32_t* Wf;         // fragment-major packed weight sign plane
  int* C;                     // s32 out
  uint32_t* OutBits;          // packed 1-bit out
  int M, Ncols, KW, theta;
  const int* tile_list;
  const int* tile_cnt;
  int max_tiles;
};

template <int PLANES, bool FUSED, bool SPARSE>
void launch_bgemm_b1(const BgemmArgs& a, cudaStream_t stream = 0) {
  using G = BGeom<PLANES>;
  static bool attr_set = false;
  if (!attr_set) {
    CUDA_CHECK(cudaFuncSetAttribute(bgemm_b1_kernel<PLANES, FUSED, SPARSE>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)G::SMEM_BYTES));
    attr_set = true;
  }
  dim3 grid(a.Ncols / G::BN, a.M / BM);
  bgemm_b1_kernel<PLANES, FUSED, SPARSE><<<grid, N_THREADS, G::SMEM_BYTES,
                                           stream>>>(
      a.Pf, a.Nf, a.Wf, a.C, a.OutBits, a.M, a.Ncols, a.KW, a.theta,
      a.tile_list, a.tile_cnt, a.max_tiles);
}
