#include <torch/extension.h>

#include <cstdint>
#include <vector>

std::vector<torch::Tensor> imma_aa_step_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor score, torch::Tensor attention_state,
    torch::Tensor av_state, int64_t tokens, int64_t timestep,
    int64_t score_scale_num, int64_t score_scale_den,
    int64_t attention_max);

void imma_aa_step_out_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor score, torch::Tensor attention_state,
    torch::Tensor av_state, torch::Tensor attention_frame,
    torch::Tensor av_delta, torch::Tensor scaled_av_delta,
    int64_t tokens, int64_t timestep,
    int64_t score_scale_num, int64_t score_scale_den,
    int64_t attention_max, double output_scale, bool states_preupdated);

void imma_aa_after_attn_pack_step_out_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor qk_s4, torch::Tensor v_s4_t,
    torch::Tensor score, torch::Tensor attention_state,
    torch::Tensor av_state, torch::Tensor attention_frame,
    torch::Tensor av_delta, torch::Tensor scaled_av_delta,
    torch::Tensor after_attn_voltage, torch::Tensor after_attn_tracer,
    torch::Tensor after_attn_packed_state,
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor attention_bias_prefix,
    torch::Tensor after_attn_bias,
    torch::Tensor attention_cutoffs,
    int64_t tokens, int64_t timestep,
    int64_t score_scale_num, int64_t score_scale_den,
    int64_t attention_max, double output_scale,
    double after_attn_threshold, int64_t qmin, int64_t qmax,
    int64_t batch, int64_t heads, bool states_preupdated,
    bool emit_av_delta, bool emit_scaled_av_delta,
    bool emit_auxiliary_outputs, int64_t optimization_mode,
    bool has_bias_allocation);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("step_", &imma_aa_step_cuda,
        "Stateful cumulative s8 Tensor Core attention step (CUDA)");
  m.def("step_out_", &imma_aa_step_out_cuda,
        "Allocation-free stateful cumulative s8 Tensor Core attention step (CUDA)");
  m.def(
      "step_after_attn_pack_out_",
      &imma_aa_after_attn_pack_step_out_cuda,
      "Single-step cumulative AA plus projection ST-BIF P/N pack (CUDA)");
}
