#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cstdint>

// Use the official APNN-TC v78 W1A4 kernel verbatim.  Only its standalone
// benchmark entry point is renamed so it can coexist with a PyTorch module.
// The repository revision is pinned by third_party/p4/SOURCE_LOCK.json.
#define main sks_apnn_v78_standalone_main_unused
#include "78_bmmaTensorCoreGemm.cu"
#undef main

namespace {

constexpr int kThreads = 256;
constexpr int kSharedBytes = 65536;

void check_int32_cuda(const torch::Tensor& value, const char* name) {
  TORCH_CHECK(value.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(value.scalar_type() == torch::kInt32,
              name, " must use INT32 storage");
}

struct Shape {
  int padded_m;
  int n;
  int k;
};

Shape validate_core(
    const torch::Tensor& activation, const torch::Tensor& unsigned_weight,
    const torch::Tensor& output) {
  check_int32_cuda(activation, "activation");
  check_int32_cuda(unsigned_weight, "unsigned_weight");
  check_int32_cuda(output, "output");
  TORCH_CHECK(activation.dim() == 2,
              "activation must have shape [padded_M,K/32]");
  TORCH_CHECK(unsigned_weight.dim() == 3 && unsigned_weight.size(0) == 4,
              "unsigned_weight must have shape [4,N,K/32]");
  const int padded_m = activation.size(0);
  const int words = activation.size(1);
  const int n = unsigned_weight.size(1);
  TORCH_CHECK(unsigned_weight.size(2) == words,
              "activation/weight K mismatch");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == padded_m &&
                  output.size(1) == n,
              "raw APNN output must have shape [padded_M,N]");
  TORCH_CHECK(activation.device() == unsigned_weight.device() &&
                  activation.device() == output.device(),
              "all APNN tensors must share a device");
  TORCH_CHECK(padded_m > 0 && padded_m % 64 == 0,
              "APNN padded_M must be a positive multiple of 64");
  TORCH_CHECK(n > 0 && n % 16 == 0,
              "APNN N must be a positive multiple of 16");
  TORCH_CHECK(words > 0 && (words * 32) % 128 == 0,
              "APNN K must be a positive multiple of 128");
  return {padded_m, n, words * 32};
}

void configure_apnn_kernel_once(int device) {
  static std::array<bool, 32> configured{};
  TORCH_CHECK(device >= 0 && device < static_cast<int>(configured.size()),
              "unsupported CUDA device index");
  if (!configured[device]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        apmm_w1a4, cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedBytes));
    configured[device] = true;
  }
}

void launch_core(
    const torch::Tensor& activation, const torch::Tensor& unsigned_weight,
    const torch::Tensor& output, const Shape& shape, cudaStream_t stream) {
  const int device = activation.get_device();
  configure_apnn_kernel_once(device);
  int blocks = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &blocks, cudaDevAttrMultiProcessorCount, device));
  apmm_w1a4<<<blocks, kThreads, kSharedBytes, stream>>>(
      reinterpret_cast<const int4*>(activation.data_ptr<int32_t>()),
      reinterpret_cast<const int4*>(unsigned_weight.data_ptr<int32_t>()),
      output.data_ptr<int32_t>(), shape.padded_m, shape.n, shape.k, 1, 4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void signed_w4_correction_kernel(
    const int32_t* __restrict__ raw_positive,
    const int32_t* __restrict__ raw_negative,
    const int32_t* __restrict__ signed_row_sum,
    int32_t* __restrict__ output, int logical_m, int n, bool ternary) {
  const int64_t elements = static_cast<int64_t>(logical_m) * n;
  for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
       index < elements;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int row = index / n;
    int value = raw_positive[index];
    if (ternary) {
      value -= raw_negative[index];
    }
    // APNN evaluates the unsigned code u=w+8.  For binary A this subtracts
    // 8*sum(A); for ternary P-N it subtracts 8*(sum(P)-sum(N)).
    output[index] = value - 8 * signed_row_sum[row];
  }
}

}  // namespace

void sks_apnn_w4_gemm_core_out_cuda(
    torch::Tensor activation, torch::Tensor unsigned_weight,
    torch::Tensor output) {
  const Shape shape = validate_core(activation, unsigned_weight, output);
  const c10::cuda::CUDAGuard guard(activation.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_core(activation, unsigned_weight, output, shape, stream);
}

void sks_apnn_w4_gemm_complete_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor unsigned_weight, torch::Tensor signed_row_sum,
    torch::Tensor raw_positive, torch::Tensor raw_negative,
    torch::Tensor output, bool ternary) {
  const Shape shape = validate_core(positive, unsigned_weight, raw_positive);
  check_int32_cuda(negative, "negative");
  check_int32_cuda(raw_negative, "raw_negative");
  check_int32_cuda(signed_row_sum, "signed_row_sum");
  check_int32_cuda(output, "output");
  TORCH_CHECK(negative.sizes() == positive.sizes(),
              "positive/negative activation shape mismatch");
  TORCH_CHECK(raw_negative.sizes() == raw_positive.sizes(),
              "positive/negative raw output shape mismatch");
  TORCH_CHECK(signed_row_sum.dim() == 1,
              "signed_row_sum must have shape [logical_M]");
  const int logical_m = signed_row_sum.numel();
  TORCH_CHECK(logical_m > 0 && logical_m <= shape.padded_m,
              "logical_M must be in (0,padded_M]");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == logical_m &&
                  output.size(1) == shape.n,
              "corrected output must have shape [logical_M,N]");
  TORCH_CHECK(positive.device() == negative.device() &&
                  positive.device() == raw_negative.device() &&
                  positive.device() == signed_row_sum.device() &&
                  positive.device() == output.device(),
              "all APNN tensors must share a device");

  const c10::cuda::CUDAGuard guard(positive.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_core(positive, unsigned_weight, raw_positive, shape, stream);
  if (ternary) {
    launch_core(negative, unsigned_weight, raw_negative, shape, stream);
  }
  const int64_t elements = static_cast<int64_t>(logical_m) * shape.n;
  const int blocks = std::min<int64_t>((elements + 255) / 256, 4096);
  signed_w4_correction_kernel<<<blocks, 256, 0, stream>>>(
      raw_positive.data_ptr<int32_t>(), raw_negative.data_ptr<int32_t>(),
      signed_row_sum.data_ptr<int32_t>(), output.data_ptr<int32_t>(),
      logical_m, shape.n, ternary);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
