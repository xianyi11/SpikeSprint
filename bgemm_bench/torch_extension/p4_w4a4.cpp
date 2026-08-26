#include <torch/extension.h>

void p4_w4a4_gemm_out_cuda(
    torch::Tensor packed_a, torch::Tensor packed_b, torch::Tensor output,
    int64_t backend);

void p4_w4a4_linear_out_cuda(
    torch::Tensor packed_a, torch::Tensor packed_b,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual, torch::Tensor accumulator,
    torch::Tensor output,
    double activation_scale, int64_t backend);

void p4_w4a4_epilogue_out_fp16_cuda(
    torch::Tensor accumulator, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual, torch::Tensor output,
    double activation_scale);

void p4_w4a4_pipeline_epilogue_out_fp16_cuda(
    torch::Tensor accumulator, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual, torch::Tensor output,
    torch::Tensor next_packed, torch::Tensor quant_thresholds,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    double activation_scale, int64_t qmin, int64_t qmax,
    int64_t transform_mode);

void p4_w4a4_pack_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed,
    torch::Tensor quant_thresholds,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    int64_t qmin, int64_t qmax, int64_t transform_mode);

void p4_w4a4_attention_qk_epilogue_cuda(
    torch::Tensor qk_accumulator, torch::Tensor attention_code_table,
    torch::Tensor packed_attention);

void p4_w4a4_attention_pack_qkv_cuda(
    torch::Tensor qkv, torch::Tensor q_thresholds,
    torch::Tensor k_thresholds, torch::Tensor v_thresholds,
    torch::Tensor packed_q, torch::Tensor packed_k,
    torch::Tensor packed_v);

void p4_w4a4_attention_av_epilogue_cuda(
    torch::Tensor av_accumulator, torch::Tensor av_value_table,
    torch::Tensor av_code_table, torch::Tensor output,
    torch::Tensor projection_packed, bool write_projection_packed);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "gemm_out", &p4_w4a4_gemm_out_cuda,
      "P4 signed W4A4 GEMM to INT32 (CUDA)");
  module.def(
      "linear_out", &p4_w4a4_linear_out_cuda,
      "P4 signed W4A4 GEMM plus QANN FP16 epilogue (CUDA)");
  module.def(
      "epilogue_out_fp16", &p4_w4a4_epilogue_out_fp16_cuda,
      "P4 QANN INT32-to-FP16 scale/bias/residual epilogue (CUDA)");
  module.def(
      "pipeline_epilogue_out_fp16",
      &p4_w4a4_pipeline_epilogue_out_fp16_cuda,
      "P4 P3-aligned epilogue plus next-layer A4 producer (CUDA)");
  module.def(
      "pack_out_fp16", &p4_w4a4_pack_out_fp16_cuda,
      "P4 canonical FP16 activation transform/quantize/pack (CUDA)");
  module.def(
      "attention_pack_qkv", &p4_w4a4_attention_pack_qkv_cuda,
      "P4 fixed-shape Q/K/V signed-A4 pack (CUDA)");
  module.def(
      "attention_qk_epilogue", &p4_w4a4_attention_qk_epilogue_cuda,
      "P4 QK INT32 lookup and A4 pack (CUDA)");
  module.def(
      "attention_av_epilogue", &p4_w4a4_attention_av_epilogue_cuda,
      "P4 AV INT32 lookup, FP16 output, and projection pack (CUDA)");
}
