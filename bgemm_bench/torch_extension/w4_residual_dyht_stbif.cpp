#include <torch/extension.h>

#include <cstdint>

void w4_residual_dyht_stbif_step_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, torch::Tensor residual_delta,
    torch::Tensor alpha, torch::Tensor beta, torch::Tensor gamma,
    torch::Tensor residual_output, torch::Tensor cumulative_input,
    torch::Tensor previous_output, torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor output_positive, torch::Tensor output_negative,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, double threshold, int64_t qmin, int64_t qmax,
    bool initialize_state);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "step_out", &w4_residual_dyht_stbif_step_cuda,
      "Strict one-step W4 + residual + Delta-DyHT + FP32 ST-BIF + P/N (CUDA)");
}
