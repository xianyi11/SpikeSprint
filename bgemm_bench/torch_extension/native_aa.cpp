#include <torch/extension.h>

#include <cstdint>
#include <vector>

std::vector<torch::Tensor> native_aa_step_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor score_accumulator, torch::Tensor attention_state,
    torch::Tensor av_accumulator, int64_t timestep, int64_t score_scale_num,
    int64_t score_scale_den, int64_t attention_max, int64_t mode);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("step_", &native_aa_step_cuda,
        "Stateful level-6 small-integer attention step (CUDA)");
}
