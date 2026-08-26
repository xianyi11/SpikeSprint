#include <torch/extension.h>

#include <cstdint>
#include <vector>

void projection_w4a1_gemm_out_cuda(
    torch::Tensor positive_fragments, torch::Tensor packed_weight,
    torch::Tensor output, int64_t variant);

void projection_w4a1_linear_out_cuda(
    torch::Tensor positive_fragments, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor output, double activation_scale, int64_t variant);

std::vector<int64_t> projection_w4a1_resources_cuda(
    int64_t variant, bool fp16_output);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_out", &projection_w4a1_gemm_out_cuda,
        "Projection W4A1 INT32 GEMM into preallocated output (CUDA)");
  m.def("linear_out", &projection_w4a1_linear_out_cuda,
        "Projection W4A1 FP16 linear into preallocated output (CUDA)");
  m.def("resources", &projection_w4a1_resources_cuda,
        "Projection W4A1 static CUDA resource record");
}
