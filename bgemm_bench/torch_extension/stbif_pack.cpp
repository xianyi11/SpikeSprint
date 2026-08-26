#include <torch/extension.h>

#include <cstdint>

void stbif_pack_step_cuda(
    torch::Tensor input_delta, torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor spike, torch::Tensor positive, torch::Tensor negative,
    torch::Tensor coarse_flags, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags,
    torch::Tensor tile_list, torch::Tensor tile_count, double threshold,
    int64_t qmin, int64_t qmax, int64_t output_layout, bool initialize_state,
    bool emit_dense, bool emit_fine, bool build_coarse);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "step_out", &stbif_pack_step_cuda,
      "Inference-only ST-BIF step with FP32/FP32 or FP16/INT8 state and direct A2 "
      "fragment packing (CUDA)");
}
