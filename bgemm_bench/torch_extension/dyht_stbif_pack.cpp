#include <torch/extension.h>

#include <cstdint>

void dyht_stbif_pack_step_cuda(
    torch::Tensor input_delta, c10::optional<torch::Tensor> residual_in,
    c10::optional<torch::Tensor> residual_out,
    torch::Tensor alpha, torch::Tensor beta,
    torch::Tensor gamma, torch::Tensor cumulative_input,
    torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor spike, torch::Tensor positive, torch::Tensor negative,
    torch::Tensor coarse_flags, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags,
    torch::Tensor tile_list, torch::Tensor tile_count, double threshold,
    int64_t qmin, int64_t qmax, bool initialize_state, bool emit_dense,
    bool emit_fine, bool build_coarse);

void dyht_endpoint_stbif_pack_step_cuda(
    torch::Tensor input_delta, c10::optional<torch::Tensor> residual_in,
    c10::optional<torch::Tensor> residual_out,
    torch::Tensor scale_over_threshold, torch::Tensor endpoint_bias,
    torch::Tensor cumulative_input, torch::Tensor tracer,
    torch::Tensor spike, torch::Tensor positive, torch::Tensor negative,
    torch::Tensor coarse_flags, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags,
    torch::Tensor tile_list, torch::Tensor tile_count, double threshold,
    int64_t qmin, int64_t qmax, bool initialize_state, bool emit_dense,
    bool emit_fine, bool build_coarse);

void dyht_endpoint_residual_mean_stbif_step_cuda(
    torch::Tensor residual, torch::Tensor branch,
    torch::Tensor scale_over_threshold, torch::Tensor endpoint_bias,
    torch::Tensor cumulative_input, torch::Tensor tracer,
    torch::Tensor spike, double threshold, int64_t qmin, int64_t qmax,
    bool initialize_state);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "step_out", &dyht_stbif_pack_step_cuda,
      "Strict single-step Delta-DyHT + ST-BIF + A2 fragment producer (CUDA)");
  module.def(
      "endpoint_step_out", &dyht_endpoint_stbif_pack_step_cuda,
      "S7 endpoint DyHT + ST-BIF + A2 fragment producer (CUDA)");
  module.def(
      "endpoint_residual_mean_step_out",
      &dyht_endpoint_residual_mean_stbif_step_cuda,
      "S7.3 final residual + non-CLS mean + endpoint ST-BIF (CUDA)");
}
