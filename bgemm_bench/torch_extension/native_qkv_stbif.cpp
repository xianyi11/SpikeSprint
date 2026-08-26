#include <torch/extension.h>

#include <cstdint>

void qkv_stbif_reset_cuda(torch::Tensor voltage, torch::Tensor tracer,
                          double q_prefire, double k_prefire,
                          double v_prefire);

void qkv_stbif_step_out_cuda(
    torch::Tensor qkv, torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor codes, torch::Tensor cumulative,
    int64_t batch, int64_t heads, int64_t tokens, int64_t head_dim,
    double q_threshold, double k_threshold, double v_threshold,
    int64_t q_max, int64_t k_max, int64_t v_max, int64_t q_min,
    int64_t k_min, int64_t v_min, double q_prefire, double k_prefire,
    double v_prefire, bool initialize_state, bool emit_aux);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("reset_", &qkv_stbif_reset_cuda,
        "Reset fused Q/K/V ST-BIF state (CUDA)");
  m.def("step_out_", &qkv_stbif_step_out_cuda,
        "Fused Q/K/V ST-BIF producer into fixed output workspace (CUDA)");
}
