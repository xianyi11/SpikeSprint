#include <torch/extension.h>

void sks_apnn_w4_gemm_complete_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor unsigned_weight, torch::Tensor signed_row_sum,
    torch::Tensor raw_positive, torch::Tensor raw_negative,
    torch::Tensor output, bool ternary);

void sks_apnn_w4_gemm_core_out_cuda(
    torch::Tensor activation, torch::Tensor unsigned_weight,
    torch::Tensor output);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "gemm_complete_out", &sks_apnn_w4_gemm_complete_out_cuda,
      "APNN-TC W1A4 with exact signed-W4 binary/ternary correction (CUDA)");
  module.def(
      "gemm_core_out", &sks_apnn_w4_gemm_core_out_cuda,
      "Unmodified APNN-TC unsigned W1A4 core launch (CUDA)");
}
