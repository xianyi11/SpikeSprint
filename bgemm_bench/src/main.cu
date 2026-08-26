// main.cu — benchmark driver
//
// Measures, at a given activation sparsity, the speed of:
//   gemm_fp16_tc          cuBLAS HGEMM (dense fp16 tensor core, fp32 accum)
//   gemm_int8_tc          cuBLAS s8*s8->s32 (the "temporal folding" anchor)
//   spmm_csr_fp16         cuSPARSE SpMM, activation as CSR sparse matrix
//   bgemm_b1_tc           custom b1 mma.sync tensor-core GEMM, s32 out
//   bgemm_b1_tc_fused     + threshold->packed-1-bit-spike epilogue
//   bgemm_b1_tc_sparse    + K-tile skipping (block-sparse activation tiles)
//   bgemm_b1_tc_sparse_fused
//   spmm_24_fp16_tc       cuSPARSELt 2:4 structured (optional, lossy prune)
//   pack_act_f16_to_b1    standalone pack pass cost (context row)
//   csr_build             CSR construction cost (context row)
//
// Binary act = {0,1} (1 bit plane), Ternary act = {-1,0,1} (2 bit planes).
// Weights are always fp16; the b1 paths consume the weight sign plane, so
// their numerics correspond to 1-bit weights (multi-bit weights scale the b1
// cost linearly with the plane count — see README).
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <cmath>
#include <random>
#include <functional>
#include <fstream>
#include <sstream>

#include "common.cuh"
#include "pack.cuh"
#include "bmma.cuh"
#include "checks.cuh"
#include "baselines.cuh"

struct RunConfig {
  int M = 4096, N = 4096, K = 4096;
  Act act = Act::Binary;
  Pattern pat = Pattern::Random;
  float sparsity = 0.9f;
  uint32_t seed = 1234;
  int reps = 50, warmup = 10;
  bool check = true;
  std::string csv, kernels = "all";
  bool selftest = false;
};

struct DataSet {
  int M, N, K, KW, planes, theta;
  double s_actual = 0, active_tile_frac = 1;
  int64_t nnz = 0;
  DevBuf<uint32_t> P, Nn, Wbits, OutBits;
  DevBuf<uint32_t> Pfrag, Nfrag, Wfrag;  // fragment-major copies for the b1 path
  float repack_ms = 0;
  DevBuf<__half> Af16, Wf16, Cf16, csr_vals;
  DevBuf<int8_t> As8, Ws8, Ws8T;
  DevBuf<int> Cs32, rowptr, colind, tile_list, tile_cnt;
  DevBuf<int> check_rows;
  DevBuf<int2> samples;
  int n_check_rows = 0, n_samples = 0, max_tiles = 0;
  float csr_ms = 0, occ_ms = 0;
};

static const char* act_name(Act a) { return a == Act::Binary ? "binary" : "ternary"; }
static const char* pat_name(Pattern p) { return p == Pattern::Random ? "random" : "colblock"; }

// ---------------------------------------------------------------------------
static void build_dataset(const RunConfig& cfg, DataSet& ds) {
  const int M = cfg.M, N = cfg.N, K = cfg.K, KW = K / 32;
  ds.M = M; ds.N = N; ds.K = K; ds.KW = KW;
  ds.planes = cfg.act == Act::Ternary ? 2 : 1;

  ds.P.alloc((size_t)M * KW); ds.Nn.alloc((size_t)M * KW);
  ds.Wbits.alloc((size_t)N * KW);
  ds.Af16.alloc((size_t)M * K); ds.Wf16.alloc((size_t)K * N);
  ds.Cf16.alloc((size_t)M * N);
  ds.As8.alloc((size_t)M * K); ds.Ws8.alloc((size_t)K * N);
  ds.Ws8T.alloc((size_t)N * K);
  ds.Cs32.alloc((size_t)M * N);
  ds.OutBits.alloc((size_t)M * (N / 32));

  // --- spikes ---
  float rate, gfrac;
  if (cfg.pat == Pattern::ColBlock) {
    if (cfg.sparsity >= 0.5f) { gfrac = 2 * cfg.sparsity - 1; rate = 0.5f; }
    else                      { gfrac = 0.f; rate = 1 - cfg.sparsity; }
  } else { gfrac = 0.f; rate = 1 - cfg.sparsity; }

  // deterministic silent-group selection, ranked by hash so the set is stable
  // and nested across sparsity levels. floor() keeps >=1 group active, and the
  // active-group fire rate is re-derived so the OVERALL zero fraction hits the
  // target exactly despite the 1/(K/512) group quantization.
  uint64_t silent_mask = 0;
  if (gfrac > 0.f) {
    int KBg = K / BK_BITS;
    if (KBg > 64) { fprintf(stderr, "colblock needs K<=32768\n"); exit(1); }
    std::vector<std::pair<uint32_t, int>> rank(KBg);
    for (int kg = 0; kg < KBg; ++kg)
      rank[kg] = {hash2(cfg.seed ^ 0xC01B10CFu, (uint32_t)kg), kg};
    std::sort(rank.begin(), rank.end());
    int n_silent = (int)floor((double)gfrac * KBg);
    if (n_silent >= KBg) n_silent = KBg - 1;
    for (int i = 0; i < n_silent; ++i) silent_mask |= 1ull << rank[i].second;
    double active_frac = 1.0 - (double)n_silent / KBg;
    rate = (float)std::min(1.0, (1.0 - (double)cfg.sparsity) / active_frac);
  }

  int64_t total = (int64_t)M * K;
  int64_t blocks = (total + 255) / 256;
  gen_planes_kernel<<<(unsigned)blocks, 256>>>(
      ds.P.p, ds.Nn.p, M, K, KW, rate, silent_mask,
      cfg.act == Act::Ternary ? 1 : 0, cfg.seed);
  expand_act_kernel<<<(unsigned)blocks, 256>>>(ds.P.p, ds.Nn.p, ds.Af16.p,
                                               ds.As8.p, M, K, KW);
  // --- weights ---
  int64_t wtotal = (int64_t)K * N;
  gen_weights_kernel<<<(unsigned)((wtotal + 255) / 256), 256>>>(
      ds.Wf16.p, ds.Ws8T.p, K, N, cfg.seed);
  CUDA_CHECK(cudaGetLastError());

  pack_weight_bits_kernel<<<(unsigned)(((int64_t)N * KW * 32 + 255) / 256), 256>>>(
      ds.Wf16.p, ds.Wbits.p, K, N, KW);

  // fragment-major copies consumed by the b1 kernels (timed)
  ds.Pfrag.alloc((size_t)M * KW); ds.Nfrag.alloc((size_t)M * KW);
  ds.Wfrag.alloc((size_t)N * KW);
  {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    int64_t aw = (int64_t)M * KW, bw = (int64_t)N * KW;
    repack_A_frag_kernel<<<(unsigned)((aw + 255) / 256), 256>>>(ds.P.p, ds.Pfrag.p, M, KW);
    repack_A_frag_kernel<<<(unsigned)((aw + 255) / 256), 256>>>(ds.Nn.p, ds.Nfrag.p, M, KW);
    repack_B_frag_kernel<<<(unsigned)((bw + 255) / 256), 256>>>(ds.Wbits.p, ds.Wfrag.p, N, KW);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ds.repack_ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }

  // --- actual sparsity ---
  DevBuf<unsigned long long> dnnz; dnnz.alloc(1); dnnz.zero();
  int64_t n_words = (int64_t)M * KW;
  popcount_planes_kernel<<<(unsigned)((n_words + 255) / 256), 256>>>(
      ds.P.p, ds.Nn.p, n_words, dnnz.p);
  unsigned long long h_nnz = 0;
  CUDA_CHECK(cudaMemcpy(&h_nnz, dnnz.p, 8, cudaMemcpyDeviceToHost));
  ds.nnz = (int64_t)h_nnz;
  ds.s_actual = 1.0 - (double)h_nnz / (double)total;
  ds.theta = cfg.act == Act::Binary
                 ? (int)llround((double)K * (1.0 - ds.s_actual) * 0.5)
                 : 0;

  // --- CSR (timed) ---
  ds.rowptr.alloc(M + 1);
  ds.colind.alloc(h_nnz ? h_nnz : 1);
  ds.csr_vals.alloc(h_nnz ? h_nnz : 1);
  {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    row_nnz_kernel<<<(M + 255) / 256, 256>>>(ds.P.p, ds.Nn.p, ds.rowptr.p, M, KW);
    CUDA_CHECK(cudaMemset(ds.rowptr.p + M, 0, sizeof(int)));
    thrust::exclusive_scan(thrust::device, ds.rowptr.p, ds.rowptr.p + M + 1,
                           ds.rowptr.p);
    fill_csr_kernel<<<(M + 255) / 256, 256>>>(ds.P.p, ds.Nn.p, ds.rowptr.p,
                                              ds.colind.p, ds.csr_vals.p, M, KW);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ds.csr_ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
  }

  // --- tile occupancy for block-sparse bgemm (timed) ---
  const int MB = M / BM, KB = K / BK_BITS;
  ds.max_tiles = KB;
  ds.tile_list.alloc((size_t)MB * KB);
  ds.tile_cnt.alloc(MB);
  {
    DevBuf<uint8_t> flags; flags.alloc((size_t)MB * KB);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    dim3 og(KB, MB);
    tile_occupancy_kernel<<<og, N_THREADS>>>(ds.P.p, ds.Nn.p, flags.p, M, KW, KB);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&ds.occ_ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    std::vector<uint8_t> h_flags((size_t)MB * KB);
    CUDA_CHECK(cudaMemcpy(h_flags.data(), flags.p, h_flags.size(),
                          cudaMemcpyDeviceToHost));
    std::vector<int> h_list((size_t)MB * KB), h_cnt(MB);
    int64_t active = 0;
    for (int mb = 0; mb < MB; ++mb) {
      int c = 0;
      for (int kb = 0; kb < KB; ++kb)
        if (h_flags[(size_t)mb * KB + kb]) h_list[(size_t)mb * KB + c++] = kb;
      h_cnt[mb] = c;
      active += c;
    }
    ds.active_tile_frac = (double)active / ((double)MB * KB);
    CUDA_CHECK(cudaMemcpy(ds.tile_list.p, h_list.data(),
                          h_list.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds.tile_cnt.p, h_cnt.data(), MB * sizeof(int),
                          cudaMemcpyHostToDevice));
  }

  // --- check rows & fp samples ---
  std::mt19937 rng(cfg.seed ^ 0xC0FFEE);
  ds.n_check_rows = std::min(M, 1024);
  std::vector<int> rows(M);
  for (int i = 0; i < M; ++i) rows[i] = i;
  std::shuffle(rows.begin(), rows.end(), rng);
  rows.resize(ds.n_check_rows);
  ds.check_rows.alloc(ds.n_check_rows);
  CUDA_CHECK(cudaMemcpy(ds.check_rows.p, rows.data(),
                        ds.n_check_rows * sizeof(int), cudaMemcpyHostToDevice));
  ds.n_samples = 4096;
  std::vector<int2> smp(ds.n_samples);
  for (auto& s : smp) s = make_int2((int)(rng() % M), (int)(rng() % N));
  ds.samples.alloc(ds.n_samples);
  CUDA_CHECK(cudaMemcpy(ds.samples.p, smp.data(), smp.size() * sizeof(int2),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());
}

// int8 [K][N] from [N][K]
__global__ void transpose_s8_kernel(const int8_t* __restrict__ src,
                                    int8_t* __restrict__ dst, int K, int N) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)K * N) return;
  int k = (int)(i / N), n = (int)(i % N);
  dst[i] = src[(int64_t)n * K + k];
}

// ---------------------------------------------------------------------------
struct ResultRow {
  std::string kernel, notes, check = "-";
  TimeStats t{0, 0, 0};
  double eff_tops = 0;
};

static bool check_bgemm(const RunConfig& cfg, DataSet& ds, bool fused,
                        std::string& out) {
  if (!cfg.check) { out = "skipped"; return true; }
  DevBuf<MismatchInfo> info; info.alloc(1); info.zero();
  int64_t nthreads = (int64_t)ds.n_check_rows * ds.N;
  bgemm_check_kernel<<<(unsigned)((nthreads + 255) / 256), 256>>>(
      ds.P.p, ds.Nn.p, ds.Wbits.p, ds.Cs32.p, ds.OutBits.p, ds.check_rows.p,
      ds.n_check_rows, ds.N, ds.KW, ds.planes, fused ? 1 : 0, ds.theta, info.p);
  MismatchInfo h;
  CUDA_CHECK(cudaMemcpy(&h, info.p, sizeof(h), cudaMemcpyDeviceToHost));
  if (h.count == 0) { out = "PASS"; return true; }
  char buf[160];
  snprintf(buf, sizeof(buf), "FAIL(%llu, first m=%d n=%d got=%d want=%d)",
           (unsigned long long)h.count, h.m, h.n, h.got, h.want);
  out = buf;
  return false;
}

// tol 0.03 suffices for fp32-accumulated cuBLAS; cuSPARSE's fp16 SpMM path
// shows ~50x larger accumulation error (reduced-precision accumulate), so its
// tolerance is 0.25 — layout/indexing bugs produce O(|ref|) errors and still
// trip it.
static bool check_fp16(const RunConfig& cfg, DataSet& ds, std::string& out,
                       float tol) {
  if (!cfg.check) { out = "skipped"; return true; }
  DevBuf<float> err; err.alloc(ds.n_samples);
  fp_sample_check_kernel<<<(ds.n_samples + 255) / 256, 256>>>(
      ds.P.p, ds.Nn.p, ds.Wf16.p, ds.Cf16.p, ds.samples.p, ds.n_samples, ds.N,
      ds.K, ds.KW, ds.planes, err.p);
  std::vector<float> h(ds.n_samples);
  CUDA_CHECK(cudaMemcpy(h.data(), err.p, ds.n_samples * 4, cudaMemcpyDeviceToHost));
  float mx = 0; for (float v : h) mx = std::max(mx, v);
  char buf[64];
  if (mx <= tol) { snprintf(buf, sizeof(buf), "PASS(rel=%.2e)", mx); out = buf; return true; }
  snprintf(buf, sizeof(buf), "FAIL(rel=%.2e)", mx); out = buf;
  return false;
}

static bool check_int8(const RunConfig& cfg, DataSet& ds, std::string& out) {
  if (!cfg.check) { out = "skipped"; return true; }
  DevBuf<MismatchInfo> info; info.alloc(1); info.zero();
  int8_sample_check_kernel<<<(ds.n_samples + 255) / 256, 256>>>(
      ds.P.p, ds.Nn.p, ds.Ws8T.p, ds.Cs32.p, ds.samples.p, ds.n_samples, ds.N,
      ds.KW, ds.planes, info.p);
  MismatchInfo h;
  CUDA_CHECK(cudaMemcpy(&h, info.p, sizeof(h), cudaMemcpyDeviceToHost));
  if (h.count == 0) { out = "PASS"; return true; }
  char buf[160];
  snprintf(buf, sizeof(buf), "FAIL(%llu, first m=%d n=%d got=%d want=%d)",
           (unsigned long long)h.count, h.m, h.n, h.got, h.want);
  out = buf;
  return false;
}

template <bool FUSED, bool SPARSE>
static void launch_dispatch(int planes, const BgemmArgs& a) {
  if (planes == 1) launch_bgemm_b1<1, FUSED, SPARSE>(a);
  else             launch_bgemm_b1<2, FUSED, SPARSE>(a);
}

static bool kernel_selected(const RunConfig& cfg, const char* name) {
  if (cfg.kernels == "all") return true;
  std::stringstream ss(cfg.kernels);
  std::string tok;
  while (std::getline(ss, tok, ','))
    if (!tok.empty() && std::string(name).find(tok) != std::string::npos)
      return true;
  return false;
}

// ---------------------------------------------------------------------------
static int run_config(const RunConfig& cfg, std::vector<std::string>& csv_rows,
                      int& fails) {
  if (cfg.M % BM || cfg.N % BN_MAX || cfg.K % BK_BITS) {
    fprintf(stderr, "M must be /%d, N /%d, K /%d\n", BM, BN_MAX, BK_BITS);
    return 1;
  }
  DataSet ds;
  build_dataset(cfg, ds);
  transpose_s8_kernel<<<(unsigned)(((int64_t)cfg.K * cfg.N + 255) / 256), 256>>>(
      ds.Ws8T.p, ds.Ws8.p, cfg.K, cfg.N);
  CUDA_CHECK(cudaDeviceSynchronize());

  printf("== M=%d N=%d K=%d act=%s pattern=%s s_target=%.3f s_actual=%.4f "
         "nnz=%lld active_tiles=%.4f theta=%d ==\n",
         cfg.M, cfg.N, cfg.K, act_name(cfg.act), pat_name(cfg.pat),
         cfg.sparsity, ds.s_actual, (long long)ds.nnz, ds.active_tile_frac,
         ds.theta);
  printf("   (repack_to_frag=%.3fms csr_build=%.3fms occupancy=%.3fms)\n",
         ds.repack_ms, ds.csr_ms, ds.occ_ms);
  if (ds.nnz == 0)
    printf("WARNING: activation is entirely zero — degenerate config, "
           "sparse-kernel timings measure pure overhead\n");
  if (std::fabs(ds.s_actual - cfg.sparsity) > 0.02)
    printf("WARNING: s_actual deviates from s_target by %.3f\n",
           ds.s_actual - cfg.sparsity);

  const double flop = 2.0 * cfg.M * cfg.N * cfg.K;
  std::vector<ResultRow> rows;
  auto add_row = [&](const char* name, TimeStats t, const std::string& check,
                     const std::string& notes) {
    ResultRow r; r.kernel = name; r.t = t; r.check = check; r.notes = notes;
    r.eff_tops = flop / (t.ms_median * 1e-3) / 1e12;
    rows.push_back(r);
  };

  BgemmArgs ba{ds.Pfrag.p, ds.Nfrag.p, ds.Wfrag.p, ds.Cs32.p, ds.OutBits.p,
               cfg.M, cfg.N, ds.KW, ds.theta, ds.tile_list.p, ds.tile_cnt.p,
               ds.max_tiles};

  // ---- cuBLAS HGEMM ----
  if (kernel_selected(cfg, "gemm_fp16_tc")) {
    HgemmRunner r; r.init(ds.Wf16.p, ds.Af16.p, ds.Cf16.p, cfg.M, cfg.N, cfg.K);
    r.run(); CUDA_CHECK(cudaDeviceSynchronize());
    auto t = time_kernel([&] { r.run(); }, cfg.warmup, cfg.reps);
    std::string chk; if (!check_fp16(cfg, ds, chk, 0.03f)) ++fails;
    add_row("gemm_fp16_tc", t, chk, "out=f16;acc=f32");
    r.destroy();
  }
  // ---- cuBLAS INT8 ----
  if (kernel_selected(cfg, "gemm_int8_tc")) {
    Int8Runner r;
    r.init(ds.Ws8T.p, ds.Ws8.p, ds.As8.p, ds.Cs32.p, cfg.M, cfg.N, cfg.K);
    r.run(); CUDA_CHECK(cudaDeviceSynchronize());
    auto t = time_kernel([&] { r.run(); }, cfg.warmup, cfg.reps);
    std::string chk; if (!check_int8(cfg, ds, chk)) ++fails;
    add_row("gemm_int8_tc", t, chk,
            std::string("out=s32;layout=") + (r.use_tn ? "tn" : "nn"));
    r.destroy();
  }
  // ---- cuSPARSE SpMM ----
  if (kernel_selected(cfg, "spmm_csr_fp16")) {
    SpmmRunner r;
    if (r.init(cfg.M, cfg.N, cfg.K, ds.nnz, ds.rowptr.p, ds.colind.p,
               ds.csr_vals.p, ds.Wf16.p, ds.Cf16.p)) {
      r.run(); CUDA_CHECK(cudaDeviceSynchronize());
      auto t = time_kernel([&] { r.run(); }, cfg.warmup, cfg.reps);
      std::string chk; if (!check_fp16(cfg, ds, chk, 0.25f)) ++fails;
      char nb[96];
      snprintf(nb, sizeof(nb), "out=f16;dtype=%s;nnz=%lld;csr_build_ms=%.3f",
               r.dtype.c_str(), (long long)ds.nnz, ds.csr_ms);
      add_row("spmm_csr_fp16", t, chk, nb);
    } else {
      fprintf(stderr, "spmm_csr_fp16: fp16 SpMM unsupported, skipping\n");
    }
    r.destroy();
  }
  // ---- custom b1 kernels ----
  auto run_bgemm = [&](const char* name, bool fused, bool sparse) {
    if (!kernel_selected(cfg, name)) return;
    auto launch = [&] {
      if (fused) { if (sparse) launch_dispatch<true, true>(ds.planes, ba);
                   else        launch_dispatch<true, false>(ds.planes, ba); }
      else       { if (sparse) launch_dispatch<false, true>(ds.planes, ba);
                   else        launch_dispatch<false, false>(ds.planes, ba); }
    };
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t = time_kernel(launch, cfg.warmup, cfg.reps);
    std::string chk;
    if (!check_bgemm(cfg, ds, fused, chk)) ++fails;
    char nb[128];
    snprintf(nb, sizeof(nb), "out=%s;planes=%d;active_tiles=%.4f;occ_ms=%.3f",
             fused ? "u1" : "s32", ds.planes,
             sparse ? ds.active_tile_frac : 1.0, sparse ? ds.occ_ms : 0.0f);
    add_row(name, t, chk, nb);
  };
  run_bgemm("bgemm_b1_tc", false, false);
  run_bgemm("bgemm_b1_tc_fused", true, false);
  run_bgemm("bgemm_b1_tc_sparse", false, true);
  run_bgemm("bgemm_b1_tc_sparse_fused", true, true);

#ifdef HAVE_CUSPARSELT
  // ---- cuSPARSELt 2:4 (lossy for spike data; speed reference only) ----
  if (kernel_selected(cfg, "spmm_24_fp16_tc")) {
    DevBuf<__half> Apruned; Apruned.alloc((size_t)cfg.M * cfg.K);
    SpmmLtRunner r;
    if (r.init(cfg.M, cfg.N, cfg.K, ds.Af16.p, Apruned.p, ds.Wf16.p, ds.Cf16.p)) {
      r.run(); CUDA_CHECK(cudaDeviceSynchronize());
      auto t = time_kernel([&] { r.run(); }, cfg.warmup, cfg.reps);
      DevBuf<unsigned long long> dn; dn.alloc(1); dn.zero();
      count_nonzero_f16_kernel<<<(unsigned)(((int64_t)cfg.M * cfg.K + 255) / 256),
                                 256>>>(Apruned.p, (int64_t)cfg.M * cfg.K, dn.p);
      unsigned long long kept = 0;
      CUDA_CHECK(cudaMemcpy(&kept, dn.p, 8, cudaMemcpyDeviceToHost));
      double drop = ds.nnz ? 1.0 - (double)kept / (double)ds.nnz : 0.0;
      char nb[96];
      snprintf(nb, sizeof(nb), "out=f16;prune_drop=%.4f;LOSSY", drop);
      add_row("spmm_24_fp16_tc", t, "lossy(2:4)", nb);
    } else {
      fprintf(stderr, "spmm_24_fp16_tc: cusparseLt init failed, skipping\n");
    }
    r.destroy();
  }
#endif

  // ---- context rows: conversion costs ----
  if (kernel_selected(cfg, "pack_act_f16_to_b1")) {
    int64_t total = (int64_t)cfg.M * cfg.K;
    auto t = time_kernel(
        [&] {
          pack_act_from_f16_kernel<<<(unsigned)((total + 255) / 256), 256>>>(
              ds.Af16.p, ds.Pfrag.p, ds.Nfrag.p, cfg.M, cfg.K, ds.KW);
        },
        cfg.warmup, cfg.reps);
    add_row("pack_act_f16_to_b1", t, "-", "context;ballot_pack_fragmajor");
  }

  // ---- report ----
  for (auto& r : rows) {
    printf("  %-26s med %9.3f ms  min %9.3f ms  eff %9.2f TOPS  %-18s %s\n",
           r.kernel.c_str(), r.t.ms_median, r.t.ms_min, r.eff_tops,
           r.check.c_str(), r.notes.c_str());
    char line[512];
    snprintf(line, sizeof(line),
             "%s,%s,%s,%.4f,%.6f,%d,%d,%d,%d,%.5f,%.5f,%.5f,%.3f,\"%s\",\"%s\"",
             r.kernel.c_str(), act_name(cfg.act), pat_name(cfg.pat),
             cfg.sparsity, ds.s_actual, cfg.M, cfg.N, cfg.K, ds.planes,
             r.t.ms_median, r.t.ms_mean, r.t.ms_min, r.eff_tops,
             r.check.c_str(), r.notes.c_str());
    csv_rows.push_back(line);
  }
  return 0;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  RunConfig cfg;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
      return argv[++i];
    };
    if (a == "--M") cfg.M = atoi(next().c_str());
    else if (a == "--N") cfg.N = atoi(next().c_str());
    else if (a == "--K") cfg.K = atoi(next().c_str());
    else if (a == "--act") cfg.act = next() == "ternary" ? Act::Ternary : Act::Binary;
    else if (a == "--pattern") cfg.pat = next() == "colblock" ? Pattern::ColBlock : Pattern::Random;
    else if (a == "--sparsity") cfg.sparsity = (float)atof(next().c_str());
    else if (a == "--seed") cfg.seed = (uint32_t)atoll(next().c_str());
    else if (a == "--reps") cfg.reps = atoi(next().c_str());
    else if (a == "--warmup") cfg.warmup = atoi(next().c_str());
    else if (a == "--check") cfg.check = atoi(next().c_str()) != 0;
    else if (a == "--csv") cfg.csv = next();
    else if (a == "--kernels") cfg.kernels = next();
    else if (a == "--selftest") cfg.selftest = true;
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s (sm_%d%d), %d SMs\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount);
  if (prop.major < 8) { fprintf(stderr, "needs sm_80+ (b1 mma AND)\n"); return 1; }

  std::vector<std::string> csv_rows;
  int fails = 0;

  if (cfg.selftest) {
    int n_cfg = 0;
    for (int shape = 0; shape < 2; ++shape)
      for (int act = 0; act < 2; ++act)
        for (int pat = 0; pat < 2; ++pat)
          for (float s : {0.0f, 0.5f, 0.9f, 0.97f}) {
            RunConfig c = cfg;
            c.M = shape ? 384 : 128; c.N = shape ? 256 : 128;
            c.K = shape ? 1536 : 512;
            c.act = act ? Act::Ternary : Act::Binary;
            c.pat = pat ? Pattern::ColBlock : Pattern::Random;
            c.sparsity = s; c.reps = 3; c.warmup = 1; c.check = true;
            c.seed = cfg.seed + n_cfg * 7919;
            run_config(c, csv_rows, fails);
            ++n_cfg;
          }
    printf("\nSELFTEST %s (%d configs, %d failing checks)\n",
           fails == 0 ? "PASS" : "FAIL", n_cfg, fails);
    return fails == 0 ? 0 : 2;
  }

  int rc = run_config(cfg, csv_rows, fails);
  if (rc) return rc;

  if (!cfg.csv.empty()) {
    bool need_header = true;
    { std::ifstream f(cfg.csv); need_header = !f.good() || f.peek() == EOF; }
    std::ofstream f(cfg.csv, std::ios::app);
    if (need_header)
      f << "kernel,act,pattern,s_target,s_actual,M,N,K,planes,ms_median,"
           "ms_mean,ms_min,eff_tops,check,notes\n";
    for (auto& r : csv_rows) f << r << "\n";
  }
  return fails ? 2 : 0;
}
