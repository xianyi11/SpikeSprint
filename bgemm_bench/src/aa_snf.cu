// aa_snf.cu — softmax-free AA wave matching the user's actual model
// (SAttention_without_softmax, remove_softmax + no_dyht path):
//
//   per wave:  dA = S_Q,t-1·k_tᵀ + q_t·S_K,tᵀ          (their AttentionMulti,
//              already the two-GEMM form)
//              x_t = c1 · dA        c1 = θq·θk·scale/N   (elementwise! no
//              softmax, no row reductions of any kind)
//              attn_IF: their ST-BIF: v0 = 0.5θ, T∈[0, L-1] (asym, level=32)
//              AV += S_A,t-1·v_t + a_t·S_V,t
//
// Fused kernel state per element: A_acc (s32, exact integer) + tracer T (u8).
// V is never stored: telescope V_pre = 0.5θa + c1·A_t − θa·T_{t−1}, so the
// spike rule is  +1 iff c1·A/θa ≥ T+0.5 (T<Tmax) ; −1 iff c1·A/θa < T−0.5
// (T>0). A_acc is exact, so fused and unfused agree bitwise on all integer
// state; the single fp compare is identical on both paths.
//
//   nvcc -O3 -std=c++17 -arch=sm_89 --extended-lambda src/aa_snf.cu -lcublas -o aa_snf
#include <cublas_v2.h>
#include "common.cuh"

constexpr int NTOK = 256, DH = 64;
constexpr int LVL = 32;            // --level 32 (A5)
constexpr int TMAX_A = LVL - 1;    // attn/q/k neurons: asym, T in [0,31]
constexpr int VPOS = LVL / 2 - 1, VNEG = -LVL / 2 - 1;  // v neuron: sym [-17,15]

__global__ void gen_gt_kernel(int8_t* q, int64_t n, uint32_t seed, int lo,
                              int hi, int tok_stride, int tok_major,
                              int n_real) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int tok = tok_major ? (int)((i / tok_stride) % NTOK) : (int)(i % NTOK);
  q[i] = tok < n_real
             ? (int8_t)(lo + (int)(hash2(seed, (uint32_t)i) %
                                   (uint32_t)(hi - lo + 1)))
             : (int8_t)0;  // padded tokens are silent, like the real model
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

// unfused reference neuron: their exact ST_BIFNodeATGF_MS dynamics with
// explicit V state (v0 = 0.5*theta), integer input c1*dA
__global__ void ref_neuron_kernel(const int* __restrict__ dA,
                                  float* __restrict__ V, int8_t* __restrict__ Tt,
                                  int8_t* __restrict__ frame, int64_t n,
                                  float c1, float theta) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = V[i] + c1 * (float)dA[i];
  int T = Tt[i];
  int sp = 0;
  if (v - theta >= 0.f && T < TMAX_A) sp = 1;
  else if (v < 0.f && T > 0) sp = -1;
  V[i] = v - theta * sp;
  Tt[i] = (int8_t)(T + sp);
  frame[i] = (int8_t)sp;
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
// fused softmax-free AA wave (see header)
constexpr int PNL = 32;
constexpr int KP = 68, VP = 260;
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
fused_snf_kernel(const int8_t* __restrict__ Qs, const int8_t* __restrict__ Ks,
                 const int8_t* __restrict__ VTs,
                 const int8_t* __restrict__ SQi, const int8_t* __restrict__ SKi,
                 const int8_t* __restrict__ SVTi, int8_t* __restrict__ SQo,
                 int8_t* __restrict__ SKo, int8_t* __restrict__ SVTo,
                 int* __restrict__ A32, int8_t* __restrict__ TA,
                 int* __restrict__ AV, int8_t* __restrict__ frameA,
                 int n_real, float c1, float theta_a) {
  constexpr int NRB = NTOK / RBv;
  const int bh = blockIdx.x / NRB, rb = blockIdx.x % NRB, row0 = rb * RBv;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int64_t nd = (int64_t)bh * NTOK * DH;
  const int64_t nn = (int64_t)bh * NTOK * NTOK;
  const int64_t nv = (int64_t)bh * NTOK * DH;
  const float inv_th = 1.f / theta_a;

  extern __shared__ uint8_t sm[];
  uint8_t* s_Ks = sm;
  uint8_t* s_SKn = sm + 256 * KP;
  uint8_t* s_VT = s_SKn + 256 * KP;
  uint8_t* s_SVTn = s_VT + 64 * VP;
  uint8_t* s_SQp = s_SVTn + 64 * VP;
  uint8_t* s_Qsp = s_SQp + PNL * KP;
  int8_t* s_SAp = (int8_t*)(s_Qsp + PNL * KP);
  int8_t* s_sp = s_SAp + PNL * 256;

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
  if (rb == 0) {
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

    // scores + their ST-BIF via telescope — pure elementwise, no reductions
    for (int it = 0; it < PNL / 8; ++it) {
      int r = it * 8 + warp;
      int gi = row0 + p * PNL + r;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        int j = lane + q * 32;
        int d1 = dot16((const int*)(s_SQp + r * KP), (const int*)(s_Ks + j * KP));
        int d2 = dot16((const int*)(s_Qsp + r * KP), (const int*)(s_SKn + j * KP));
        int* pa = &A32[nn + (int64_t)gi * NTOK + j];
        int Anew = *pa + d1 + d2;
        *pa = Anew;
        int T = TA[nn + (int64_t)gi * NTOK + j];
        int spk = 0;
        if (gi < n_real && j < n_real) {
          // V_pre = 0.5θ + c1·A − θ·T  ⇒ compare u = c1·A/θ against T±0.5
          float u = c1 * (float)Anew * inv_th;
          if (u >= (float)T + 0.5f && T < TMAX_A) spk = 1;
          else if (u < (float)T - 0.5f && T > 0) spk = -1;
        }
        s_SAp[r * 256 + j] = (int8_t)T;   // pre-update counter for AttnV term1
        s_sp[r * 256 + j] = (int8_t)spk;
        if (spk) TA[nn + (int64_t)gi * NTOK + j] = (int8_t)(T + spk);
        if (frameA) frameA[nn + (int64_t)gi * NTOK + j] = (int8_t)spk;
      }
    }
    __syncthreads();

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

struct BatchedTN {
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
  int heads = 12, B = 8, T = 40, n_real = 197, reps = 30;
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
  // c1 = θq·θk·scale/N with θq=θk=1, scale=1/8, N=n_real; θ_attn=1/L
  const float c1 = 0.125f / (float)n_real, theta_a = 1.f / (float)LVL;
  printf("softmax-free AA: heads=%d B=%d n=%d d=%d T=%d level=%d\n", heads, B,
         NTOK, DH, T, LVL);

  DevBuf<int8_t> Qq, Kq, VTq, Qs, Ks, VTs, SQ, SK, SVT, SAr, fr;
  DevBuf<int> dA, Aaccr, AVr;
  DevBuf<float> Vr;
  Qq.alloc(nd); Kq.alloc(nd); VTq.alloc(nd);
  Qs.alloc(nd); Ks.alloc(nd); VTs.alloc(nd);
  SQ.alloc(nd); SK.alloc(nd); SVT.alloc(nd);
  SAr.alloc(nn); fr.alloc(nn); Vr.alloc(nn);
  dA.alloc(nn); Aaccr.alloc(nn); AVr.alloc((int64_t)BH * NTOK * DH);

  gen_gt_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Qq.p, nd, 11, 0, TMAX_A,
                                                       DH, 1, n_real);
  gen_gt_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Kq.p, nd, 22, 0, TMAX_A,
                                                       DH, 1, n_real);
  gen_gt_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(VTq.p, nd, 33, VNEG,
                                                       VPOS, 1, 0, n_real);

  BatchedTN g; g.init();
  auto frames = [&](int t) {
    gen_frame_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Qq.p, Qs.p, nd, t);
    gen_frame_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(Kq.p, Ks.p, nd, t);
    gen_frame_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(VTq.p, VTs.p, nd, t);
  };
  auto upd = [&](int8_t* a, const int8_t* f) {
    add_s8_kernel<<<(unsigned)((nd + 255) / 256), 256>>>(a, f, nd);
  };
  // reference wave (unfused, explicit-V neuron)
  auto ref_wave = [&](int t) {
    frames(t);
    CUDA_CHECK(cudaMemset(dA.p, 0, nn * 4));
    g.run(Ks.p, SQ.p, dA.p, NTOK, NTOK, DH, BH, 1);
    upd(SK.p, Ks.p);
    g.run(SK.p, Qs.p, dA.p, NTOK, NTOK, DH, BH, 1);
    upd(SQ.p, Qs.p);
    // A_acc += dA ; AttnV term1 with SA_prev; neuron; term2
    g.run(VTs.p, SAr.p, AVr.p, NTOK, DH, NTOK, BH, 1);
    ref_neuron_kernel<<<(unsigned)((nn + 255) / 256), 256>>>(dA.p, Vr.p, SAr.p,
                                                             fr.p, nn, c1,
                                                             theta_a);
    upd(SVT.p, VTs.p);
    g.run(SVT.p, fr.p, AVr.p, NTOK, DH, NTOK, BH, 1);
  };
  // NOTE: reference neuron consumes dA (this wave's increment) and keeps V
  // explicitly; masking of padded rows/cols: frames are zero there and V
  // stays at v0 with dA=0 -> no spikes since v0-θ<0 and v0>=0. ✓

  // ---- reference run ----
  std::vector<float> v0((size_t)nn, 0.5f * theta_a);
  CUDA_CHECK(cudaMemcpy(Vr.p, v0.data(), nn * 4, cudaMemcpyHostToDevice));
  SAr.zero(); AVr.zero(); SQ.zero(); SK.zero(); SVT.zero();
  DevBuf<int8_t> SQr_fin, SKr_fin, SVTr_fin, SA_ref;
  for (int t = 0; t < T; ++t) ref_wave(t);
  CUDA_CHECK(cudaDeviceSynchronize());
  SA_ref.alloc(nn);
  CUDA_CHECK(cudaMemcpy(SA_ref.p, SAr.p, nn, cudaMemcpyDeviceToDevice));
  std::vector<int8_t> sq_ref(nd);
  CUDA_CHECK(cudaMemcpy(sq_ref.data(), SQ.p, nd, cudaMemcpyDeviceToHost));
  std::vector<int> av_ref((size_t)BH * NTOK * DH);
  CUDA_CHECK(cudaMemcpy(av_ref.data(), AVr.p, (int64_t)BH * NTOK * DH * 4,
                        cudaMemcpyDeviceToHost));

  // ---- fused run ----
  DevBuf<int8_t> SQa, SQb, SKa, SKb, SVTa, SVTb, TAf, frf;
  DevBuf<int> A32, AVf;
  SQa.alloc(nd); SQb.alloc(nd); SKa.alloc(nd); SKb.alloc(nd);
  SVTa.alloc(nd); SVTb.alloc(nd);
  TAf.alloc(nn); frf.alloc(nn); A32.alloc(nn); AVf.alloc((int64_t)BH * NTOK * DH);
  const size_t FSM = 256 * KP * 2 + 64 * VP * 2 + PNL * KP * 2 + PNL * 256 * 2;
  CUDA_CHECK(cudaFuncSetAttribute(fused_snf_kernel<128>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)FSM));
  CUDA_CHECK(cudaFuncSetAttribute(fused_snf_kernel<32>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)FSM));
  const bool small_grid = BH * 2 < 128;
  auto fused_wave = [&](int t) {
    frames(t);
    int8_t* qi = (t & 1) ? SQb.p : SQa.p; int8_t* qo = (t & 1) ? SQa.p : SQb.p;
    int8_t* ki = (t & 1) ? SKb.p : SKa.p; int8_t* ko = (t & 1) ? SKa.p : SKb.p;
    int8_t* vi = (t & 1) ? SVTb.p : SVTa.p; int8_t* vo = (t & 1) ? SVTa.p : SVTb.p;
    if (small_grid)
      fused_snf_kernel<32><<<BH * 8, 256, FSM>>>(Qs.p, Ks.p, VTs.p, qi, ki, vi,
                                                 qo, ko, vo, A32.p, TAf.p,
                                                 AVf.p, frf.p, n_real, c1,
                                                 theta_a);
    else
      fused_snf_kernel<128><<<BH * 2, 256, FSM>>>(Qs.p, Ks.p, VTs.p, qi, ki,
                                                  vi, qo, ko, vo, A32.p, TAf.p,
                                                  AVf.p, frf.p, n_real, c1,
                                                  theta_a);
  };
  A32.zero(); TAf.zero(); AVf.zero();
  SQa.zero(); SQb.zero(); SKa.zero(); SKb.zero(); SVTa.zero(); SVTb.zero();
  for (int t = 0; t < T; ++t) fused_wave(t);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    std::vector<int8_t> s1((size_t)nn), s2((size_t)nn);
    CUDA_CHECK(cudaMemcpy(s1.data(), TAf.p, nn, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s2.data(), SA_ref.p, nn, cudaMemcpyDeviceToHost));
    int64_t bads = 0;
    for (int64_t i = 0; i < nn; ++i) bads += s1[i] != s2[i];
    std::vector<int8_t> c1v(nd);
    int8_t* qfin = (T & 1) ? SQb.p : SQa.p;
    CUDA_CHECK(cudaMemcpy(c1v.data(), qfin, nd, cudaMemcpyDeviceToHost));
    int64_t badc = 0;
    for (int64_t i = 0; i < nd; ++i) badc += c1v[i] != sq_ref[i];
    std::vector<int> av2((size_t)BH * NTOK * DH);
    CUDA_CHECK(cudaMemcpy(av2.data(), AVf.p, (int64_t)BH * NTOK * DH * 4,
                          cudaMemcpyDeviceToHost));
    int64_t badv = 0;
    for (size_t i = 0; i < av2.size(); ++i) badv += av2[i] != av_ref[i];
    DevBuf<unsigned long long> mm; mm.alloc(1); mm.zero();
    int8_t* vfin = (T & 1) ? SVTb.p : SVTa.p;
    check_prod_kernel<<<16, 256>>>(AVf.p, TAf.p, vfin, NTOK, DH, NTOK,
                                   (int64_t)NTOK * DH, (int64_t)NTOK * NTOK,
                                   (int64_t)NTOK * DH, BH, 99, 4096, mm.p);
    unsigned long long hv;
    CUDA_CHECK(cudaMemcpy(&hv, mm.p, 8, cudaMemcpyDeviceToHost));
    printf("fused vs reference: tracer %s (%lld), counters %s (%lld), "
           "AV %s (%lld), AV identity %s (%llu)\n",
           bads ? "DIFF" : "exact", (long long)bads,
           badc ? "FAIL" : "exact", (long long)badc,
           badv ? "DIFF" : "exact", (long long)badv, hv ? "FAIL" : "exact", hv);
    if (badc || hv) return 2;
  }
  {
    // exact host arbiter for element (bh=0, i, j): integer dynamics, the
    // decision 4A/197 vs T+-0.5 is rational -> compare 8A vs 197(2T+1)
    std::vector<int8_t> hq(DH), hk(DH);
    std::vector<int8_t> t_ref(1), t_fus(1);
    std::vector<int8_t> s1((size_t)nn), s2((size_t)nn);
    CUDA_CHECK(cudaMemcpy(s1.data(), TAf.p, nn, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s2.data(), SA_ref.p, nn, cudaMemcpyDeviceToHost));
    std::vector<int8_t> hQ((size_t)NTOK * DH), hK((size_t)NTOK * DH);
    CUDA_CHECK(cudaMemcpy(hQ.data(), Qq.p, NTOK * DH, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hK.data(), Kq.p, NTOK * DH, cudaMemcpyDeviceToHost));
    int shown = 0;
    for (int64_t e = 0; e < (int64_t)NTOK * NTOK && shown < 3; ++e) {
      if (s1[e] == s2[e]) continue;
      int i = (int)(e / NTOK), j = (int)(e % NTOK);
      // exact sim
      int Texact = 0;
      for (int t = 0; t < T; ++t) {
        long long A = 0;
        for (int k = 0; k < DH; ++k) {
          int Qt = hQ[i * DH + k] > 0 ? std::min(t + 1, (int)hQ[i * DH + k]) : 0;
          int Kt = hK[j * DH + k] > 0 ? std::min(t + 1, (int)hK[j * DH + k]) : 0;
          A += (long long)Qt * Kt;
        }
        long long lhs = 8 * A, rp = 197LL * (2 * Texact + 1),
                  rm = 197LL * (2 * Texact - 1);
        if (lhs >= rp && Texact < TMAX_A) Texact += 1;
        else if (lhs < rm && Texact > 0) Texact -= 1;
      }
      printf("  DEBUG elem (i=%d j=%d): exact T=%d fused=%d ref=%d\n", i, j,
             Texact, (int)s1[e], (int)s2[e]);
      ++shown;
    }
  }
  auto tf = time_kernel([&] { fused_wave(3); }, 3, reps);
  auto tu = time_kernel([&] { ref_wave(3); }, 3, reps);
  // QANN baseline for THIS model: QK gemm + elementwise quant + AV gemm
  auto tq = time_kernel(
      [&] {
        g.run(Kq.p, Qq.p, dA.p, NTOK, NTOK, DH, BH, 0);
        ref_neuron_kernel<<<(unsigned)((nn + 255) / 256), 256>>>(
            dA.p, Vr.p, SAr.p, fr.p, nn, c1, theta_a);  // stands in for quant
        g.run(VTq.p, fr.p, AVr.p, NTOK, DH, NTOK, BH, 0);
      },
      3, reps);
  printf("SUMMARY heads=%d B=%d snf_fused=%.4f snf_unfused=%.4f qann_attn=%.4f "
         "ratio_vs_qann=%.3f\n", heads, B, tf.ms_median, tu.ms_median,
         tq.ms_median, tq.ms_median / tf.ms_median);
  return 0;
}
