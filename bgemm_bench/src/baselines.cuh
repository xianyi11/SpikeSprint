// baselines.cuh — cuBLAS FP16 / INT8 and cuSPARSE SpMM wrappers
//
// All logical matrices are row-major: A[M][K] (activations), W[K][N], C[M][N].
// cuBLAS is column-major, so C_rm = A_rm * W_rm is computed as the col-major
// product C^T = W^T * A^T using the untransposed buffers.
#pragma once
#include <cublas_v2.h>
#include <cusparse.h>
#include "common.cuh"

struct HgemmRunner {
  cublasHandle_t h;
  const __half *W, *A;
  __half* C;
  int M, N, K;
  void init(const __half* Wf16, const __half* Af16, __half* Cf16, int M_, int N_, int K_) {
    CUBLAS_CHECK(cublasCreate(&h));
    W = Wf16; A = Af16; C = Cf16; M = M_; N = N_; K = K_;
  }
  void run() {
    const float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                              W, CUDA_R_16F, N, A, CUDA_R_16F, K, &beta,
                              C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT));
  }
  void destroy() { cublasDestroy(h); }
};

struct Int8Runner {
  cublasHandle_t h;
  const int8_t *Ws8T, *Ws8, *A;
  int* C;
  int M, N, K;
  bool use_tn = true;
  void init(const int8_t* Ws8T_, const int8_t* Ws8_, const int8_t* As8, int* Cs32,
            int M_, int N_, int K_) {
    CUBLAS_CHECK(cublasCreate(&h));
    Ws8T = Ws8T_; Ws8 = Ws8_; A = As8; C = Cs32; M = M_; N = N_; K = K_;
    // Prefer the K-major (TN) IMMA-native layout; fall back to NN.
    const int alpha = 1, beta = 0;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, Ws8T, CUDA_R_8I, K,
        A, CUDA_R_8I, K, &beta, C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
        CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
      use_tn = false;
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                Ws8, CUDA_R_8I, N, A, CUDA_R_8I, K, &beta,
                                C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
                                CUBLAS_GEMM_DEFAULT));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void run() {
    const int alpha = 1, beta = 0;
    if (use_tn)
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                Ws8T, CUDA_R_8I, K, A, CUDA_R_8I, K, &beta,
                                C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
                                CUBLAS_GEMM_DEFAULT));
    else
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                Ws8, CUDA_R_8I, N, A, CUDA_R_8I, K, &beta,
                                C, CUDA_R_32I, N, CUBLAS_COMPUTE_32I,
                                CUBLAS_GEMM_DEFAULT));
  }
  void destroy() { cublasDestroy(h); }
};

// cuSPARSE SpMM: sparse activation (CSR) x dense fp16 weights.
// Tries fp16 values / fp32 compute first; reports the dtype actually used.
struct SpmmRunner {
  cusparseHandle_t h = nullptr;
  cusparseSpMatDescr_t matA = nullptr;
  cusparseDnMatDescr_t matB = nullptr, matC = nullptr;
  void* dbuf = nullptr;
  float alpha = 1.f, beta = 0.f;
  std::string dtype = "f16f16f16_c32f";
  bool ok = false;

  bool init(int M, int N, int K, int64_t nnz, int* rowptr, int* colind,
            __half* vals, __half* W, __half* C) {
    CUSPARSE_CHECK(cusparseCreate(&h));
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, M, K, nnz, rowptr, colind, vals,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
    CUSPARSE_CHECK(cusparseCreateDnMat(&matB, K, N, N, W, CUDA_R_16F,
                                       CUSPARSE_ORDER_ROW));
    CUSPARSE_CHECK(cusparseCreateDnMat(&matC, M, N, N, C, CUDA_R_16F,
                                       CUSPARSE_ORDER_ROW));
    size_t sz = 0;
    cusparseStatus_t st = cusparseSpMM_bufferSize(
        h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_ALG_DEFAULT, &sz);
    if (st != CUSPARSE_STATUS_SUCCESS) return false;
    CUDA_CHECK(cudaMalloc(&dbuf, sz ? sz : 16));
    st = cusparseSpMM_preprocess(
        h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_ALG_DEFAULT, dbuf);
    if (st != CUSPARSE_STATUS_SUCCESS && st != CUSPARSE_STATUS_NOT_SUPPORTED)
      return false;
    ok = true;
    return true;
  }
  void run() {
    CUSPARSE_CHECK(cusparseSpMM(
        h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_ALG_DEFAULT, dbuf));
  }
  void destroy() {
    if (matA) cusparseDestroySpMat(matA);
    if (matB) cusparseDestroyDnMat(matB);
    if (matC) cusparseDestroyDnMat(matC);
    if (dbuf) cudaFree(dbuf);
    if (h) cusparseDestroy(h);
    matA = nullptr; matB = nullptr; matC = nullptr; dbuf = nullptr; h = nullptr;
  }
};

#ifdef HAVE_CUSPARSELT
#include <cusparseLt.h>
// cuSPARSELt 2:4 structured-sparse fp16 matmul (activation is the structured
// operand, pruned 2:4 along K — semantics are lossy whenever a window of 4
// activations holds >2 spikes; the dropped-spike fraction is reported).
struct SpmmLtRunner {
  cusparseLtHandle_t h;
  cusparseLtMatDescriptor_t mA, mB, mC;
  cusparseLtMatmulDescriptor_t op;
  cusparseLtMatmulAlgSelection_t alg;
  cusparseLtMatmulPlan_t plan;
  void* dws = nullptr;
  __half* A_compressed = nullptr;
  void* d_compressed_buf = nullptr;
  float alpha = 1.f, beta = 0.f;
  const __half *B_;
  __half *C_;
  bool ok = false;

  // A_pruned: workspace [M][K] fp16 that receives the 2:4-pruned copy of A.
  bool init(int M, int N, int K, const __half* A, __half* A_pruned,
            const __half* B, __half* C) {
    B_ = B; C_ = C;
    if (cusparseLtInit(&h) != CUSPARSE_STATUS_SUCCESS) return false;
    auto ck = [](cusparseStatus_t s) { return s == CUSPARSE_STATUS_SUCCESS; };
    if (!ck(cusparseLtStructuredDescriptorInit(&h, &mA, M, K, K, 16, CUDA_R_16F,
                                               CUSPARSE_ORDER_ROW,
                                               CUSPARSELT_SPARSITY_50_PERCENT)))
      return false;
    if (!ck(cusparseLtDenseDescriptorInit(&h, &mB, K, N, N, 16, CUDA_R_16F,
                                          CUSPARSE_ORDER_ROW))) return false;
    if (!ck(cusparseLtDenseDescriptorInit(&h, &mC, M, N, N, 16, CUDA_R_16F,
                                          CUSPARSE_ORDER_ROW))) return false;
    if (!ck(cusparseLtMatmulDescriptorInit(&h, &op,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &mA, &mB, &mC, &mC,
                                           CUSPARSE_COMPUTE_32F))) return false;
    if (!ck(cusparseLtMatmulAlgSelectionInit(&h, &alg, &op,
                                             CUSPARSELT_MATMUL_ALG_DEFAULT)))
      return false;
    if (!ck(cusparseLtMatmulPlanInit(&h, &plan, &op, &alg))) return false;
    if (!ck(cusparseLtSpMMAPrune(&h, &op, A, A_pruned,
                                 CUSPARSELT_PRUNE_SPMMA_STRIP, 0))) return false;
    size_t comp_sz = 0, comp_buf_sz = 0;
    if (!ck(cusparseLtSpMMACompressedSize(&h, &plan, &comp_sz, &comp_buf_sz)))
      return false;
    CUDA_CHECK(cudaMalloc((void**)&A_compressed, comp_sz));
    CUDA_CHECK(cudaMalloc(&d_compressed_buf, comp_buf_sz ? comp_buf_sz : 16));
    if (!ck(cusparseLtSpMMACompress(&h, &plan, A_pruned, A_compressed,
                                    d_compressed_buf, 0))) return false;
    size_t ws = 0;
    if (!ck(cusparseLtMatmulGetWorkspace(&h, &plan, &ws))) return false;
    CUDA_CHECK(cudaMalloc(&dws, ws ? ws : 16));
    ok = true;
    return true;
  }
  void run() {
    cusparseLtMatmul(&h, &plan, &alpha, A_compressed, B_, &beta, C_, C_, dws,
                     nullptr, 0);
  }
  void destroy() {
    if (!ok) return;
    cusparseLtMatmulPlanDestroy(&plan);
    cusparseLtDestroy(&h);
    if (dws) cudaFree(dws);
    if (A_compressed) cudaFree(A_compressed);
    if (d_compressed_buf) cudaFree(d_compressed_buf);
  }
};

__global__ void count_nonzero_f16_kernel(const __half* __restrict__ A,
                                         int64_t n, unsigned long long* out) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned v = 0;
  if (i < n) v = __half2float(A[i]) != 0.0f;
  for (int off = 16; off; off >>= 1) v += __shfl_down_sync(~0u, v, off);
  if ((threadIdx.x & 31) == 0 && v) atomicAdd(out, (unsigned long long)v);
}
#endif  // HAVE_CUSPARSELT
