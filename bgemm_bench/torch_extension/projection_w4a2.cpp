#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include "projection_w4a2_cuda_api.h"

namespace {

constexpr int kM = 197;
constexpr int kN = 768;
constexpr int kMpad = 256;
constexpr int kKpadWords = 1024 / 32;
constexpr int kWeightPlanes = 4;
constexpr int64_t kWeightPlaneWords = static_cast<int64_t>(kN) * kKpadWords;

void validate(
    const torch::Tensor& positive_fragments,
    const torch::Tensor& negative_fragments,
    const torch::Tensor& packed_weight,
    const torch::Tensor& negative_row_counts,
    const torch::Tensor& output) {
  const int64_t activation_words = static_cast<int64_t>(kMpad) * kKpadWords;
  for (const auto* activation : {&positive_fragments, &negative_fragments}) {
    TORCH_CHECK(
        activation->is_cuda() && activation->is_contiguous() &&
            activation->scalar_type() == torch::kInt32 &&
            activation->numel() == activation_words,
        "P/N fragments must be packed contiguous CUDA INT32 Projection data");
  }
  TORCH_CHECK(
      packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kInt32 &&
          packed_weight.dim() == 2 && packed_weight.size(0) == kWeightPlanes &&
          packed_weight.size(1) == kWeightPlaneWords,
      "packed_weight must be contiguous CUDA INT32 [4,768*32]");
  TORCH_CHECK(
      negative_row_counts.is_cuda() && negative_row_counts.is_contiguous() &&
          negative_row_counts.scalar_type() == torch::kInt32 &&
          negative_row_counts.numel() == kM,
      "negative_row_counts must be contiguous CUDA INT32 [197]");
  TORCH_CHECK(
      output.is_cuda() && output.is_contiguous() &&
          output.scalar_type() == torch::kInt32 && output.dim() == 2 &&
          output.size(0) == kM && output.size(1) == kN,
      "output must be contiguous CUDA INT32 [197,768]");
  TORCH_CHECK(
      positive_fragments.device() == negative_fragments.device() &&
          positive_fragments.device() == packed_weight.device() &&
          positive_fragments.device() == negative_row_counts.device() &&
          positive_fragments.device() == output.device(),
      "all ternary Projection tensors must share one CUDA device");
}

}  // namespace

void projection_w4a2_gemm_out_cuda(
    torch::Tensor positive_fragments, torch::Tensor negative_fragments,
    torch::Tensor packed_weight, torch::Tensor negative_row_counts,
    torch::Tensor output, int64_t variant) {
  validate(
      positive_fragments, negative_fragments, packed_weight,
      negative_row_counts, output);
  const c10::cuda::CUDAGuard guard(positive_fragments.device());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive_fragments.get_device());
  C10_CUDA_CHECK(launch_projection_w4a2(
      static_cast<int>(variant),
      reinterpret_cast<const uint32_t*>(positive_fragments.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(negative_fragments.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(packed_weight.data_ptr<int32_t>()),
      negative_row_counts.data_ptr<int32_t>(), output.data_ptr<int32_t>(),
      stream));
}

std::vector<int64_t> projection_w4a2_resources_cuda(int64_t variant) {
  ProjectionW4A2ResourceRecord record{};
  C10_CUDA_CHECK(get_projection_w4a2_resources(
      static_cast<int>(variant), &record));
  return {
      variant,
      record.threads,
      record.dynamic_smem_bytes,
      record.registers_per_thread,
      record.local_bytes_per_thread,
      record.active_ctas_per_sm,
      record.grid_x,
      record.grid_y,
      record.cta_m,
      record.cta_n,
      record.stages,
      record.complement_identity,
      record.cache_activation,
      record.binary_version,
      record.ptx_version,
  };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "gemm_out", &projection_w4a2_gemm_out_cuda,
      "Projection W4A2 exact INT32 GEMM into preallocated output (CUDA)");
  module.def(
      "resources", &projection_w4a2_resources_cuda,
      "Projection W4A2 static CUDA resource record");
}
