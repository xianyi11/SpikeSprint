#include <torch/extension.h>

void qann_w4a4_linear_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor packed_activation, torch::Tensor output,
    double activation_scale, int64_t qmin, int64_t qmax);

void qann_w4a4_linear_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    double activation_scale, int64_t qmin, int64_t qmax);

void qann_w4a4_linear_fused_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    c10::optional<torch::Tensor> residual,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    double activation_scale, int64_t qmin, int64_t qmax,
    int64_t transform_mode);

void qann_w4a4_linear_prepacked_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    double activation_scale, int64_t qmin, int64_t qmax);

void qann_w4a4_linear_pipeline_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    c10::optional<torch::Tensor> residual,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    torch::Tensor next_packed_activation,
    c10::optional<torch::Tensor> next_dyht_alpha,
    c10::optional<torch::Tensor> next_dyht_beta,
    c10::optional<torch::Tensor> next_dyht_gamma,
    torch::Tensor next_quant_thresholds,
    double activation_scale, int64_t qmin, int64_t qmax,
    int64_t transform_mode, double next_activation_scale,
    int64_t next_qmin, int64_t next_qmax,
    int64_t next_transform_mode, bool skip_current_pack);

void qann_w4a4_attention_out_fp16_cuda(
    torch::Tensor qkv, torch::Tensor q_thresholds,
    torch::Tensor k_thresholds, torch::Tensor v_thresholds,
    torch::Tensor attention_code_table,
    torch::Tensor av_value_table, torch::Tensor av_code_table,
    torch::Tensor packed_q, torch::Tensor packed_k,
    torch::Tensor packed_v, torch::Tensor output,
    torch::Tensor projection_packed, bool write_projection_packed);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "linear_out", &qann_w4a4_linear_out_cuda,
      "Quantize/pack A4 and run signed W4A4 Tensor Core linear (CUDA)");
  module.def(
      "linear_out_fp16", &qann_w4a4_linear_out_fp16_cuda,
      "FP16-I/O quantize/pack A4 and signed W4A4 Tensor Core linear (CUDA)");
  module.def(
      "linear_fused_out_fp16",
      &qann_w4a4_linear_fused_out_fp16_cuda,
      "FP16-I/O DyHT/ReLU-pack-W4A4-residual fused linear (CUDA)");
  module.def(
      "linear_prepacked_out_fp16",
      &qann_w4a4_linear_prepacked_out_fp16_cuda,
      "FP16-I/O prepacked signed W4A4 Tensor Core linear (CUDA)");
  module.def(
      "linear_pipeline_out_fp16",
      &qann_w4a4_linear_pipeline_out_fp16_cuda,
      "FP16-I/O W4A4 linear with next-A4 producer epilogue (CUDA)");
  module.def(
      "attention_out_fp16", &qann_w4a4_attention_out_fp16_cuda,
      "Exact fixed-shape native signed-INT4 Tensor Core attention (CUDA)");
}
