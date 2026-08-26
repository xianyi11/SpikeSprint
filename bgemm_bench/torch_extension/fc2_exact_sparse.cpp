#include <torch/extension.h>

void fc2_exact_sparse_out_cuda(
    torch::Tensor positive, torch::Tensor negative, torch::Tensor weight_kn,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor output, int64_t rows, int64_t in_features,
    double activation_scale);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "linear_out", &fc2_exact_sparse_out_cuda,
      "Exact one-launch fragment P/N sparse FC2 with caller-owned output");
}
