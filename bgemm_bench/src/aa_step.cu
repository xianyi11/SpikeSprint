// aa_step.cu — SpikeZIP-TF AA multiply prototype (attention path).
//
// Per timestep, using the two-GEMM simplification of the paper's三项式
// (substitute S_Q,t = S_Q,t-1 + Q_s,t):
//   scores:  A_acc += S_Q,t-1 · K_s,t^T + Q_s,t · S_K,t^T      (S_K current-incl.)
//   AttnV :  AV    += S_A,t-1 · V_s,t   + A_s,t · S_V,t
// Every term is (integer counter) x (ternary spike frame) -> batched s8 IMMA
// with beta=1 accumulating straight into the s32 score/output state.
// Between the two halves sits the fused epilogue: softmax over the ACCUMULATED
// scores, diff vs previous softmax output (Spike-Softmax), and a 16-level
// ST-BIF quantizer emitting the ternary attention frames A_s,t.
//
// Identity checks (exact, integer): A_acc(T) == (Sum Q frames)(Sum K frames)^T
// and AV(T) == S_A,final · S_V,final — these validate the two-GEMM order
// (term1 must see the pre-update counter).
//
//   nvcc -O3 -std=c++17 -arch=sm_89 --extended-lambda src/aa_step.cu \
//        -lcublas -o aa_step
#include <cublas_v2.h>
#include "common.cuh"

constexpr int NTOK = 256;   // padded tokens (197 -> 256)
constexpr int DH = 64;      // head dim

// phase-coded ground truth in [-8,7]; frame t = sgn(q)*[t<|q|]
__global__ void gen_q_kernel(int8_t* q, int64_t n, uint32_t seed) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) q[i] = (int8_t)((int)(hash2(seed, (uint32_t)i) & 15) - 8);
}
__global__ void gen_frame_kernel(const int8_t* q, int8_t* f, int64_t n, int t) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int v = q[i];
  f[i] = (int8_t)(v > 0 && t < v ? 1 : (v < 0 && t < -v ? -1 : 0));
}
__global__ void add_s8_kernel(int8_t* acc, const int8_t* f, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) acc[i] = (int8_t)(acc[i] + f[i]);
}

// fused Spike-Softmax + 16-level ST-BIF quantizer epilogue.
// one block per (bh, row): softmax over the accumulated scores, diff vs the
// stored previous output, integrate into the quantizer neuron, emit ternary
// attention frame + update the attention counter S_A.
__global__ void softmax_neuron_kernel(const int* __restrict__ Aacc,
                                      float* __restrict__ Oprev,
                                      float* __restrict__ Vsm,
                                      int8_t* __restrict__ SA,
                                      int8_t* __restrict__ frameA,
                                      int n_real, float sc, float theta_a) {
  int64_t row = blockIdx.x;  // bh * NTOK + i
  int j = threadIdx.x;
  int i = (int)(row % NTOK);
  int64_t base = row * NTOK;
  __shared__ float red[NTOK / 32];
  float x = (i < n_real && j < n_real) ? sc * (float)Aacc[base + j] : -1e30f;
  // block max
  float m = x;
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_down_sync(~0u, m, o));
  if ((j & 31) == 0) red[j >> 5] = m;
  __syncthreads();
  if (j < 32) {
    float t = j < NTOK / 32 ? red[j] : -1e30f;
    for (int o = 4; o; o >>= 1) t = fmaxf(t, __shfl_down_sync(~0u, t, o));
    if (j == 0) red[0] = t;
  }
  __syncthreads();
  float mx = red[0];
  float e = (i < n_real && j < n_real) ? __expf(x - mx) : 0.f;
  __syncthreads();
  // block sum
  float ssum = e;
  for (int o = 16; o; o >>= 1) ssum += __shfl_down_sync(~0u, ssum, o);
  if ((j & 31) == 0) red[j >> 5] = ssum;
  __syncthreads();
  if (j < 32) {
    float t = j < NTOK / 32 ? red[j] : 0.f;
    for (int o = 4; o; o >>= 1) t += __shfl_down_sync(~0u, t, o);
    if (j == 0) red[0] = t;
  }
  __syncthreads();
  float O = (i < n_real && j < n_real) ? e / red[0] : 0.f;
  float d = O - Oprev[base + j];
  Oprev[base + j] = O;
  float v = Vsm[base + j] + d;
  int S = SA[base + j];
  int sp = 0;
  if (v >= theta_a && S < 15) sp = 1;
  else if (v < 0.f && S > 0) sp = -1;
  Vsm[base + j] = v - theta_a * sp;
  SA[base + j] = (int8_t)(S + sp);
  frameA[base + j] = (int8_t)sp;
}

// sampled integer identity check: C[i,j] ?= sum_k A[i,k]*B[j,k]
__global__ void check_prod_kernel(const int* __restrict__ C,
                                  const int8_t* __restrict__ A,
                                  const int8_t* __restrict__ B, int rows,
                                  int cols, int kdim, int64_t strideC,
                                  int64_t strideA, int64_t strideB, int batch,
                                  uint32_t seed, int n_samples,
                                  unsigned long long* mism) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_samples) return;
  int bh = (int)(hash2(seed, s) % batch);
  int i = (int)(hash2(seed ^ 1u, s) % rows);
  int j = (int)(hash2(seed ^ 2u, s) % cols);
  long long ref = 0;
  for (int k = 0; k < kdim; ++k)
    ref += (int)A[strideA * bh + (int64_t)i * kdim + k] *
           (int)B[strideB * bh + (int64_t)j * kdim + k];
  if (C[strideC * bh + (int64_t)i * cols + j] != (int)ref)
    atomicAdd(mism, 1ULL);
}


// ---------------------------------------------------------------------------
// Fused AA wave: all four GEMM terms + Spike-Softmax + quantizer neuron in
// ONE kernel. One CTA per (bh, 128-row block); counters/frames live in smem;
// O_prev is recomputed from A_acc_prev (read anyway), the quantizer V is
// eliminated via the soft-reset telescope V_t == O_t - theta*S_t, so the only
// per-element states are A_acc (s16) and SA (s8). Counters ping-pong between
// launches so no CTA races another head-half.
constexpr int RB = 128, PNL = 32;
constexpr int KP = 68;    // padded row bytes for [*][64] s8 operands
constexpr int VP = 260;   // padded row bytes for [64][256] s8 operands
__device__ __forceinline__ int dot16(const int* a, const int* b) {
  int s = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) s = __dp4a(a[k], b[k], s);
  return s;
}
__device__ __forceinline__ int dot64(const int* a, const int* b) {
  int s = 0;
#pragma unroll
  for (int k = 0; k < 64; ++k) s = __dp4a(a[k], b[k], s);
  return s;
}

template <int RBv>
__global__ void __launch_bounds__(256, 1)
fused_aa_kernel(const int8_t* __restrict__ Qs, const int8_t* __restrict__ Ks,
                const int8_t* __restrict__ VTs,
                const int8_t* __restrict__ SQi, const int8_t* __restrict__ SKi,
                const int8_t* __restrict__ SVTi, int8_t* __restrict__ SQo,
                int8_t* __restrict__ SKo, int8_t* __restrict__ SVTo,
                int16_t* __restrict__ A16, int8_t* __restrict__ SA,
                int* __restrict__ AV, int8_t* __restrict__ frameA,
                int n_real, float sc, float theta_a) {
  constexpr int NRB = NTOK / RBv;
  const int bh = blockIdx.x / NRB, rb = blockIdx.x % NRB, row0 = rb * RBv;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int64_t nd = (int64_t)bh * NTOK * DH;
  const int64_t nn = (int64_t)bh * NTOK * NTOK;
  const int64_t nv = (int64_t)bh * NTOK * DH;  // AV block (n x d)

  extern __shared__ uint8_t sm[];
  uint8_t* s_Ks = sm;                       // [256][KP]
  uint8_t* s_SKn = sm + 256 * KP;           // [256][KP]
  uint8_t* s_VT = s_SKn + 256 * KP;         // [64][VP]
  uint8_t* s_SVTn = s_VT + 64 * VP;         // [64][VP]
  uint8_t* s_SQp = s_SVTn + 64 * VP;        // [PNL][KP]
  uint8_t* s_Qsp = s_SQp + PNL * KP;        // [PNL][KP]
  int8_t* s_SAp = (int8_t*)(s_Qsp + PNL * KP);  // [PNL][256]
  int8_t* s_sp = s_SAp + PNL * 256;             // [PNL][256]

  // ---- shared operands: Ks, SK_new, VT, SVT_new ----
  for (int idx = tid; idx < 256 * 16; idx += 256) {
    int r = idx >> 4, w = idx & 15;
    int kk = ((const int*)(Ks + nd))[r * 16 + w];
    int sk = ((const int*)(SKi + nd))[r * 16 + w];
    *(int*)(s_Ks + r * KP + w * 4) = kk;
    *(int*)(s_SKn + r * KP + w * 4) = __vadd4(sk, kk);
  }
  for (int idx = tid; idx < 64 * 64; idx += 256) {
    int r = idx >> 6, w = idx & 63;
    int vv = ((const int*)(VTs + nd))[r * 64 + w];
    int sv = ((const int*)(SVTi + nd))[r * 64 + w];
    *(int*)(s_VT + r * VP + w * 4) = vv;
    *(int*)(s_SVTn + r * VP + w * 4) = __vadd4(sv, vv);
  }
  __syncthreads();
  if (rb == 0) {  // one CTA per head persists the shared counters
    for (int idx = tid; idx < 256 * 16; idx += 256) {
      int r = idx >> 4, w = idx & 15;
      ((int*)(SKo + nd))[r * 16 + w] = *(const int*)(s_SKn + r * KP + w * 4);
    }
    for (int idx = tid; idx < 64 * 64; idx += 256) {
      int r = idx >> 6, w = idx & 63;
      ((int*)(SVTo + nd))[r * 64 + w] = *(const int*)(s_SVTn + r * VP + w * 4);
    }
  }

  for (int p = 0; p < RBv / PNL; ++p) {
    // panel row operands SQ_prev / Qs (+ SQ_out update)
    for (int idx = tid; idx < PNL * 16; idx += 256) {
      int r = idx >> 4, w = idx & 15;
      int64_t g = nd + (int64_t)(row0 + p * PNL + r) * DH;
      int sq = ((const int*)(SQi + g))[w];
      int qq = ((const int*)(Qs + g))[w];
      *(int*)(s_SQp + r * KP + w * 4) = sq;
      *(int*)(s_Qsp + r * KP + w * 4) = qq;
      ((int*)(SQo + g))[w] = __vadd4(sq, qq);
    }
    __syncthreads();

    // ---- scores + softmax(prev & new) + quantizer, one warp per row ----
    for (int it = 0; it < PNL / 8; ++it) {
      int r = it * 8 + warp;              // panel-local row
      int gi = row0 + p * PNL + r;        // global row
      float an[8];
      int8_t sap[8], spv[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        int j = lane + q * 32;
        int d1 = dot16((const int*)(s_SQp + r * KP), (const int*)(s_Ks + j * KP));
        int d2 = dot16((const int*)(s_Qsp + r * KP), (const int*)(s_SKn + j * KP));
        int16_t* pa = &A16[nn + (int64_t)gi * NTOK + j];
        int neu = *pa + d1 + d2;
        *pa = (int16_t)neu;
        an[q] = (gi < n_real && j < n_real) ? sc * neu : -1e30f;
      }
      // warp softmax of the ACCUMULATED scores; the quantizer needs only
      // O_t and S (soft-reset telescope V_pre = O_t - theta*S_{t-1})
      float mn = -1e30f;
#pragma unroll
      for (int q = 0; q < 8; ++q) mn = fmaxf(mn, an[q]);
      for (int o = 16; o; o >>= 1) mn = fmaxf(mn, __shfl_xor_sync(~0u, mn, o));
      float sn_ = 0.f, en[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        en[q] = an[q] > -1e29f ? __expf(an[q] - mn) : 0.f;
        sn_ += en[q];
      }
      for (int o = 16; o; o >>= 1) sn_ += __shfl_xor_sync(~0u, sn_, o);
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        int j = lane + q * 32;
        float On = sn_ > 0.f ? en[q] / sn_ : 0.f;
        int S = SA[nn + (int64_t)gi * NTOK + j];
        int spk = 0;
        if (gi < n_real && j < n_real) {
          float v = On - theta_a * S;
          if (v >= theta_a && S < 15) spk = 1;
          else if (v < 0.f && S > 0) spk = -1;
        }
        sap[q] = (int8_t)S;
        spv[q] = (int8_t)spk;
        if (spk) SA[nn + (int64_t)gi * NTOK + j] = (int8_t)(S + spk);
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        int j = lane + q * 32;
        s_SAp[r * 256 + j] = sap[q];
        s_sp[r * 256 + j] = spv[q];
        if (frameA) frameA[nn + (int64_t)gi * NTOK + j] = spv[q];
      }
    }
    __syncthreads();

    // ---- AttnV for the panel: AV += SA_prev·Vs + sp·SV_new ----
    {
      int ii = tid >> 6, c = tid & 63;
      for (int rr = ii; rr < PNL; rr += 4) {
        int gi = row0 + p * PNL + rr;
        int a1 = dot64((const int*)(s_SAp + rr * 256), (const int*)(s_VT + c * VP));
        int a2 = dot64((const int*)(s_sp + rr * 256), (const int*)(s_SVTn + c * VP));
        AV[nv + (int64_t)gi * DH + c] += a1 + a2;
      }
    }
    __syncthreads();
  }
}

struct BatchedTN {  // C[rows x cols] += Bmat[rows x k] * Amat[cols x k]^T
  cublasHandle_t h;
  void init() { CUBLAS_CHECK(cublasCreate(&h)); }
  void run(const int8_t* Amat, const int8_t* Bmat, int* C, int rows, int cols,
           int k, int batch, int beta) {
    const int one = 1;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, k, &one, Amat, CUDA_R_8I, k,
        (int64_t)cols * k, Bmat, CUDA_R_8I, k, (int64_t)rows * k, &beta, C,
        CUDA_R_32I, cols, (int64_t)rows * cols, batch, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT));
  }
};

int main(int argc, char** argv) {
  int heads = 12, B = 8, T = 20, n_real = 197, reps = 30;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&] { return std::string(argv[++i]); };
    if (a == "--heads") heads = atoi(nx().c_str());
    else if (a == "--B") B = atoi(nx().c_str());
    else if (a == "--T") T = atoi(nx().c_str());
    else if (a == "--reps") reps = atoi(nx().c_str());
  }
  const int BH = heads * B;
  const int64_t nd = (int64_t)BH * NTOK * DH, nn = (int64_t)BH * NTOK * NTOK;
  const float sc = 1.f / 512.f, theta_a = 1.f / 16.f;
  printf("AA step: heads=%d B=%d (batch=%d) n=%d(real %d) d=%d T=%d\n", heads,
         B, BH, NTOK, n_real, DH, T);

  DevBuf<int8_t> Qq, Kq, Qs, Ks, VTs, SQ, SK, SVT, SA, frameA, VTq;
  DevBuf<int> Aacc, AVacc;
  DevBuf<float> Oprev, Vsm;
  Qq.alloc(nd); Kq.alloc(nd); VTq.alloc(nd);
  Qs.alloc(nd); Ks.alloc(nd); VTs.alloc(nd);
  SQ.alloc(nd); SK.alloc(nd); SVT.alloc(nd);
  SA.alloc(nn); frameA.alloc(nn);
  Aacc.alloc(nn); AVacc.alloc((int64_t)BH * NTOK * DH);
  Oprev.alloc(nn); Vsm.alloc(nn);

  gen_q_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Qq.p, nd, 11);
  gen_q_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Kq.p, nd, 22);
  gen_q_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(VTq.p, nd, 33);

  BatchedTN g; g.init();
  auto upd = [&](int8_t* acc, const int8_t* f, int64_t n) {
    add_s8_kernel<<<(unsigned)((n + 255) / 256), 256>>>(acc, f, n);
  };
  auto frames = [&](int t) {
    gen_frame_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Qq.p, Qs.p, nd, t);
    gen_frame_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Kq.p, Ks.p, nd, t);
    gen_frame_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(VTq.p, VTs.p, nd, t);
  };
  // one full AA wave (scores + Spike-Softmax neuron + AttnV)
  auto aa_wave = [&](int t) {
    frames(t);
    g.run(Ks.p, SQ.p, Aacc.p, NTOK, NTOK, DH, BH, 1);   // S_Q,t-1 · K_s,t^T
    upd(SK.p, Ks.p, nd);
    g.run(SK.p, Qs.p, Aacc.p, NTOK, NTOK, DH, BH, 1);   // Q_s,t · S_K,t^T
    upd(SQ.p, Qs.p, nd);
    g.run(VTs.p, SA.p, AVacc.p, NTOK, DH, NTOK, BH, 1); // S_A,t-1 · V_s,t
    softmax_neuron_kernel<<<(unsigned)((int64_t)BH * NTOK), NTOK>>>(
        Aacc.p, Oprev.p, Vsm.p, SA.p, frameA.p, n_real, sc, theta_a);
    upd(SVT.p, VTs.p, nd);
    g.run(SVT.p, frameA.p, AVacc.p, NTOK, DH, NTOK, BH, 1);  // A_s,t · S_V,t
  };

  // ---- run T waves, then integer identity checks ----
  Aacc.zero(); AVacc.zero(); SQ.zero(); SK.zero(); SVT.zero();
  SA.zero(); Oprev.zero(); Vsm.zero();
  for (int t = 0; t < T; ++t) aa_wave(t);
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    DevBuf<unsigned long long> mm; mm.alloc(2); mm.zero();
    check_prod_kernel<<<16, 256>>>(Aacc.p, SQ.p, SK.p, NTOK, NTOK, DH,
                                   (int64_t)NTOK * NTOK, (int64_t)NTOK * DH,
                                   (int64_t)NTOK * DH, BH, 77, 4096, mm.p);
    check_prod_kernel<<<16, 256>>>(AVacc.p, SA.p, SVT.p, NTOK, DH, NTOK,
                                   (int64_t)NTOK * DH, (int64_t)NTOK * NTOK,
                                   (int64_t)NTOK * DH, BH, 88, 4096, mm.p + 1);
    unsigned long long h[2];
    CUDA_CHECK(cudaMemcpy(h, mm.p, 16, cudaMemcpyDeviceToHost));
    printf("identity checks: scores %s (%llu), AttnV %s (%llu)\n",
           h[0] ? "FAIL" : "exact", h[0], h[1] ? "FAIL" : "exact", h[1]);
    if (h[0] || h[1]) return 2;
  }

  // ---- fused kernel: run, verify vs unfused, time ----
  DevBuf<int16_t> A16; A16.alloc(nn);
  DevBuf<int8_t> SAf, frameAf, SQa, SQb, SKa, SKb, SVTa, SVTb;
  DevBuf<int> AVf;
  SAf.alloc(nn); frameAf.alloc(nn); AVf.alloc((int64_t)BH * NTOK * DH);
  SQa.alloc(nd); SQb.alloc(nd); SKa.alloc(nd); SKb.alloc(nd);
  SVTa.alloc(nd); SVTb.alloc(nd);
  const size_t FSM = 256 * KP * 2 + 64 * VP * 2 + PNL * KP * 2 + PNL * 256 * 2;
  CUDA_CHECK(cudaFuncSetAttribute(fused_aa_kernel<128>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)FSM));
  CUDA_CHECK(cudaFuncSetAttribute(fused_aa_kernel<32>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)FSM));
  const bool small_grid = BH * 2 < 128;  // fill the SMs at small batch
  auto fused_wave = [&](int t) {
    frames(t);
    int8_t* qi = (t & 1) ? SQb.p : SQa.p; int8_t* qo = (t & 1) ? SQa.p : SQb.p;
    int8_t* ki = (t & 1) ? SKb.p : SKa.p; int8_t* ko = (t & 1) ? SKa.p : SKb.p;
    int8_t* vi = (t & 1) ? SVTb.p : SVTa.p; int8_t* vo = (t & 1) ? SVTa.p : SVTb.p;
    if (small_grid)
      fused_aa_kernel<32><<<BH * 8, 256, FSM>>>(Qs.p, Ks.p, VTs.p, qi, ki, vi,
                                                qo, ko, vo, A16.p, SAf.p,
                                                AVf.p, frameAf.p, n_real, sc,
                                                theta_a);
    else
      fused_aa_kernel<128><<<BH * 2, 256, FSM>>>(Qs.p, Ks.p, VTs.p, qi, ki, vi,
                                                 qo, ko, vo, A16.p, SAf.p,
                                                 AVf.p, frameAf.p, n_real, sc,
                                                 theta_a);
  };
  A16.zero(); SAf.zero(); AVf.zero();
  SQa.zero(); SQb.zero(); SKa.zero(); SKb.zero(); SVTa.zero(); SVTb.zero();
  for (int t = 0; t < T; ++t) fused_wave(t);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    // integer states must match the unfused reference exactly
    std::vector<int> a32((size_t)nn); std::vector<int16_t> a16((size_t)nn);
    CUDA_CHECK(cudaMemcpy(a32.data(), Aacc.p, nn * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(a16.data(), A16.p, nn * 2, cudaMemcpyDeviceToHost));
    int64_t bad = 0;
    for (int64_t i = 0; i < nn; ++i) bad += a32[i] != (int)a16[i];
    std::vector<int8_t> c1(nd), c2(nd);
    int8_t* qfin = (T & 1) ? SQb.p : SQa.p;
    CUDA_CHECK(cudaMemcpy(c1.data(), qfin, nd, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(c2.data(), SQ.p, nd, cudaMemcpyDeviceToHost));
    int64_t badc = 0;
    for (int64_t i = 0; i < nd; ++i) badc += c1[i] != c2[i];
    // SA / AV are fp-boundary sensitive: report diff counts + AV identity
    std::vector<int8_t> s1((size_t)nn), s2((size_t)nn);
    CUDA_CHECK(cudaMemcpy(s1.data(), SAf.p, nn, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s2.data(), SA.p, nn, cudaMemcpyDeviceToHost));
    int64_t bads = 0;
    for (int64_t i = 0; i < nn; ++i) bads += s1[i] != s2[i];
    DevBuf<unsigned long long> mm; mm.alloc(1); mm.zero();
    int8_t* vfin = (T & 1) ? SVTb.p : SVTa.p;
    check_prod_kernel<<<16, 256>>>(AVf.p, SAf.p, vfin, NTOK, DH, NTOK,
                                   (int64_t)NTOK * DH, (int64_t)NTOK * NTOK,
                                   (int64_t)NTOK * DH, BH, 99, 4096, mm.p);
    unsigned long long hv;
    CUDA_CHECK(cudaMemcpy(&hv, mm.p, 8, cudaMemcpyDeviceToHost));
    printf("fused vs unfused: A_acc %s (%lld), counters %s (%lld), "
           "SA diffs %lld/%lld (fp-boundary), AV identity %s (%llu)\n",
           bad ? "FAIL" : "exact", (long long)bad, badc ? "FAIL" : "exact",
           (long long)badc, (long long)bads, (long long)nn,
           hv ? "FAIL" : "exact", hv);
    if (bad || badc || hv) return 2;
  }
  auto tf = time_kernel([&] { fused_wave(3); }, 3, reps);

  // ---- timing: SNN AA wave vs QANN attention pass ----
  auto tw = time_kernel([&] { aa_wave(3); }, 3, reps);
  // QANN: Q·K^T + softmax(+quant, reuse neuron kernel as its epilogue) + A·V
  auto tq = time_kernel(
      [&] {
        g.run(Kq.p, Qq.p, Aacc.p, NTOK, NTOK, DH, BH, 0);
        softmax_neuron_kernel<<<(unsigned)((int64_t)BH * NTOK), NTOK>>>(
            Aacc.p, Oprev.p, Vsm.p, SA.p, frameA.p, n_real, sc, theta_a);
        g.run(VTq.p, frameA.p, AVacc.p, NTOK, DH, NTOK, BH, 0);
      },
      3, reps);
  printf("SNN AA wave  = %.4f ms (4 s8 GEMMs + fused softmax-neuron)\n",
         tw.ms_median);
  printf("QANN attn    = %.4f ms (2 s8 GEMMs + softmax epilogue)\n",
         tq.ms_median);
  printf("fused AA wave = %.4f ms (single kernel)\n", tf.ms_median);
  printf("SUMMARY heads=%d B=%d aa_unfused=%.4f aa_fused=%.4f qann_attn=%.4f "
         "fused_speedup=%.2fx ratio_vs_qann=%.3f\n",
         heads, B, tw.ms_median, tf.ms_median, tq.ms_median,
         tw.ms_median / tf.ms_median, tq.ms_median / tf.ms_median);
  return 0;
}
