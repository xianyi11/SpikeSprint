#include <torch/extension.h>

#include <cstdint>
#include <vector>

torch::Tensor pack_w5_cuda(torch::Tensor qweight);
torch::Tensor pack_w4_cuda(torch::Tensor qweight);
torch::Tensor pack_w4_s8_cuda(torch::Tensor qweight);
torch::Tensor pack_w4_s8_int4_cuda(torch::Tensor qweight);
torch::Tensor pack_w4_s81_mma_cuda(torch::Tensor qweight);

std::vector<torch::Tensor> pack_a2_cuda(torch::Tensor input);

std::vector<torch::Tensor> w5a1_linear_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats);

std::vector<torch::Tensor> w5a2_linear_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats);

std::vector<torch::Tensor> w4a2_linear_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats);

std::vector<torch::Tensor> w5a2_linear_legacy_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t in_features, int64_t out_features,
    bool sparse, bool collect_stats);

torch::Tensor w5a2_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t sparsity_mode,
    torch::Tensor tile_list, torch::Tensor tile_count, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags);

torch::Tensor w4a2_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, int64_t sparsity_mode,
    torch::Tensor tile_list, torch::Tensor tile_count, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags);

torch::Tensor w4a1_linear_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag, torch::Tensor density_tags,
    c10::optional<torch::Tensor> rollback_voltage,
    c10::optional<torch::Tensor> rollback_tracer,
    torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, int64_t activation_mode);

void s9_schedule_packed_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags,
    torch::Tensor fine_flags, torch::Tensor density_tags,
    c10::optional<torch::Tensor> voltage, torch::Tensor tracer,
    int64_t rows, int64_t in_features, int64_t output_layout,
    int64_t heads, int64_t tokens, int64_t head_dim,
    int64_t binary_count);

void s9_rollback_batched_cuda(
    std::vector<torch::Tensor> positive,
    std::vector<torch::Tensor> negative,
    std::vector<torch::Tensor> density_tags,
    std::vector<torch::Tensor> voltage,
    std::vector<torch::Tensor> tracer,
    int64_t rows, int64_t in_features, bool retained_only_commit);

void w4a2_linear_packed_stbif_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor voltage,
    torch::Tensor tracer, torch::Tensor output_positive,
    torch::Tensor output_negative, double threshold, bool initialize_state,
    c10::optional<torch::Tensor> s8_segment_counts,
    c10::optional<torch::Tensor> s8_segment_entries,
    c10::optional<torch::Tensor> s8_row_headers,
    c10::optional<torch::Tensor> s8_row_entries,
    c10::optional<torch::Tensor> s83_row_headers,
    c10::optional<torch::Tensor> s83_row_k_indices,
    c10::optional<torch::Tensor> s83_row_masks,
    c10::optional<torch::Tensor> s81_k64_flags,
    c10::optional<torch::Tensor> s81_int4_fragments,
    c10::optional<torch::Tensor> s9_block_state,
    c10::optional<torch::Tensor> s9_density_tags,
    c10::optional<torch::Tensor> s9_previous_density_tags);

void w4a2_linear_packed_s81_out_cuda(
    torch::Tensor activation_fragments, torch::Tensor k64_bitmap,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void encode_a2_s8_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor counts, torch::Tensor entries,
    int64_t rows, int64_t in_features);

void encode_a2_s83_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, int64_t rows, int64_t in_features);

void encode_a2_s8_segmented_out_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor counts, torch::Tensor entries,
    int64_t rows, int64_t in_features);

void flatten_a2_s8_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor counts, torch::Tensor entries,
    int64_t rows, int64_t in_features);

void w4a2_linear_packed_s8_out_cuda(
    torch::Tensor counts, torch::Tensor entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_s8_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_s8_csr_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor csr_row_ptr, torch::Tensor csr_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_s8_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

torch::Tensor profile_w4a2_linear_packed_s8_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_s83_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, torch::Tensor output);

void w4a2_linear_packed_s83_splitk_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, torch::Tensor partial_output,
    torch::Tensor output);

torch::Tensor profile_w4a2_linear_packed_s83_rowslab_out_cuda(
    torch::Tensor row_headers, torch::Tensor row_k_indices,
    torch::Tensor row_masks, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, torch::Tensor output);

torch::Tensor profile_w4a2_linear_packed_s8_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

torch::Tensor profile_w4a2_linear_packed_s8_csr_s4_out_cuda(
    torch::Tensor csr_row_ptr, torch::Tensor csr_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_s8_s4_segments_out_cuda(
    torch::Tensor segment_counts, torch::Tensor segment_entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_s8_scalar_out_cuda(
    torch::Tensor counts, torch::Tensor entries,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale,
    int64_t rows, int64_t in_features, int64_t out_features,
    torch::Tensor output);

void w4a2_linear_packed_qkv_stbif_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor voltage,
    torch::Tensor tracer, torch::Tensor codes, torch::Tensor cumulative,
    int64_t batch, int64_t heads, int64_t tokens, int64_t head_dim,
    double q_threshold, double k_threshold, double v_threshold, int64_t q_max,
    int64_t k_max, int64_t v_max, int64_t q_min, int64_t k_min,
    int64_t v_min, double q_prefire, double k_prefire, double v_prefire,
    bool initialize_state, bool emit_aux, bool s10_qkv_tail);

void w4a2_linear_packed_qkv_stbif_s103_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor voltage,
    torch::Tensor tracer, torch::Tensor codes, torch::Tensor cumulative,
    int64_t batch, int64_t heads, int64_t tokens, int64_t head_dim,
    double q_threshold, double k_threshold, double v_threshold, int64_t q_max,
    int64_t k_max, int64_t v_max, int64_t q_min, int64_t k_min,
    int64_t v_min, double q_prefire, double k_prefire, double v_prefire,
    bool initialize_state, bool emit_aux, bool s10_qkv_tail,
    c10::optional<torch::Tensor> cumulative_qk_s4,
    c10::optional<torch::Tensor> cumulative_v_s4_t);

void w4a2_linear_packed_endpoint_stbif_out_cuda(
    torch::Tensor p_frag, torch::Tensor n_frag,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, double activation_scale, int64_t rows,
    int64_t in_features, int64_t out_features, torch::Tensor residual,
    torch::Tensor residual_output, torch::Tensor scale_over_threshold,
    torch::Tensor endpoint_bias, torch::Tensor cumulative_input,
    torch::Tensor tracer, torch::Tensor output_positive,
    torch::Tensor output_negative, int64_t qmin, int64_t qmax,
    bool initialize_state);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_w5", &pack_w5_cuda,
        "Pack signed W5 weights into five BMMA fragment planes (CUDA)");
  m.def("pack_w4", &pack_w4_cuda,
        "Pack signed W4 weights into four BMMA fragment planes (CUDA)");
  m.def("pack_w4_s8", &pack_w4_s8_cuda,
        "Pack signed W4 weights into the S8 K-major gather layout (CUDA)");
  m.def("pack_w4_s8_int4", &pack_w4_s8_int4_cuda,
        "Pack signed W4 weights into the S8 K-major INT4 layout (CUDA)");
  m.def("pack_w4_s81_mma", &pack_w4_s81_mma_cuda,
        "Pack signed W4 weights into fragment-ready m16n8k64 INT4 B tiles "
        "(CUDA)");
  m.def("pack_a2", &pack_a2_cuda,
        "Pack ternary activation P/N fragments and tile hierarchy (CUDA)");
  m.def("w5a1_linear", &w5a1_linear_cuda,
        "Compatibility alias for fused W5 x A2 BMMA linear (CUDA)");
  m.def("w5a2_linear", &w5a2_linear_cuda,
        "Fused W5 x A2 P/N BMMA linear (CUDA)");
  m.def("w4a2_linear", &w4a2_linear_cuda,
        "Fused W4 x A2 P/N BMMA linear (CUDA)");
  m.def("w5a2_linear_legacy", &w5a2_linear_legacy_cuda,
        "Legacy 11-kernel W5 x A2 BMMA linear (CUDA)");
  m.def("w5a2_linear_packed", &w5a2_linear_packed_cuda,
        "Fused W5 x prepacked-A2 P/N BMMA linear (CUDA)");
  m.def("w4a2_linear_packed", &w4a2_linear_packed_cuda,
        "Fused W4 x prepacked-A2 P/N BMMA linear (CUDA)");
  m.def("w4a1_linear_packed", &w4a1_linear_packed_cuda,
        "S9 single-plane W4 x A1 K256 BMMA linear (CUDA)");
  m.def("s9_schedule_packed", &s9_schedule_packed_cuda,
        "S9 aggressive M16xK256 density scheduling and state rollback (CUDA)");
  m.def("s9_rollback_batched", &s9_rollback_batched_cuda,
        "S9 one-launch deferred state update for all FC1 layers (CUDA)");
  m.def("w4a2_linear_packed_stbif_out",
        &w4a2_linear_packed_stbif_out_cuda,
        "Fused W4 x prepacked-A2 BMMA, one ST-BIF step, and P/N pack (CUDA)");
  m.def("w4a2_linear_packed_s81_out",
        &w4a2_linear_packed_s81_out_cuda,
        "Consume fragment-ready INT4 activation tiles and skip all-zero "
        "M16xK64 FC2 tiles (CUDA)");
  m.def("encode_a2_s8_out", &encode_a2_s8_out_cuda,
        "Encode fragment-major P/N into compact transposed 8x1 slots (CUDA)");
  m.def("encode_a2_s83_out", &encode_a2_s83_out_cuda,
        "Encode four adjacent M8 groups into one S8.3 M32 union (CUDA)");
  m.def("encode_a2_s8_segmented_out",
        &encode_a2_s8_segmented_out_cuda,
        "Encode S8 slots per K32 segment and flatten them (CUDA)");
  m.def("flatten_a2_s8_segments_out",
        &flatten_a2_s8_segments_out_cuda,
        "Flatten fused S8 K32 segment slots into group-major entries (CUDA)");
  m.def("w4a2_linear_packed_s8_out",
        &w4a2_linear_packed_s8_out_cuda,
        "Consume compact S8 8x1 slots with transposed W4 BMMA (CUDA)");
  m.def("w4a2_linear_packed_s8_segments_out",
        &w4a2_linear_packed_s8_segments_out_cuda,
        "Consume fused S8 K32 segments with transposed W4 BMMA (CUDA)");
  m.def("w4a2_linear_packed_s8_csr_out",
        &w4a2_linear_packed_s8_csr_out_cuda,
        "Build int32 row-major S8 CSR and consume it with direct INT4 MMA "
        "(CUDA)");
  m.def("w4a2_linear_packed_s8_rowslab_out",
        &w4a2_linear_packed_s8_rowslab_out_cuda,
        "Consume producer-native S8 row-slab entries with direct INT4 MMA "
        "(CUDA)");
  m.def("profile_w4a2_linear_packed_s8_rowslab_out",
        &profile_w4a2_linear_packed_s8_rowslab_out_cuda,
        "Profile producer-native S8 row-slab FC2 phases (CUDA)");
  m.def("w4a2_linear_packed_s83_rowslab_out",
        &w4a2_linear_packed_s83_rowslab_out_cuda,
        "Consume an S8.3 M32 union with one CTA-shared N64 W4 cache (CUDA)");
  m.def("w4a2_linear_packed_s83_splitk_out",
        &w4a2_linear_packed_s83_splitk_out_cuda,
        "Consume an S8.3 M32 union with two K-split M32xN64 CTAs (CUDA)");
  m.def("profile_w4a2_linear_packed_s83_rowslab_out",
        &profile_w4a2_linear_packed_s83_rowslab_out_cuda,
        "Profile S8.3 metadata, W4 gather, A/W fragments, MMA, and epilogue "
        "cycles (CUDA)");
  m.def("profile_w4a2_linear_packed_s8_segments_out",
        &profile_w4a2_linear_packed_s8_segments_out_cuda,
        "Profile S8 FC2 prefix, compaction, activation, weight, BMMA, and "
        "epilogue warp cycles (CUDA)");
  m.def("profile_w4a2_linear_packed_s8_csr_s4_out",
        &profile_w4a2_linear_packed_s8_csr_s4_out_cuda,
        "Profile direct-CSR S8 FC2 metadata, W4 gather, fragments, INT4 MMA, "
        "and epilogue warp cycles (CUDA)");
  m.def("w4a2_linear_packed_s8_s4_segments_out",
        &w4a2_linear_packed_s8_s4_segments_out_cuda,
        "Consume fused S8 K32 segments with native INT4 MMA (CUDA)");
  m.def("w4a2_linear_packed_s8_scalar_out",
        &w4a2_linear_packed_s8_scalar_out_cuda,
        "Consume compact S8 8x1 slots with K-major INT4 SIMD (CUDA)");
  m.def("w4a2_linear_packed_qkv_stbif_out",
        &w4a2_linear_packed_qkv_stbif_out_cuda,
        "Fused W4 QKV BMMA and three single-step ST-BIF routes (CUDA)");
  m.def("w4a2_linear_packed_qkv_stbif_s103_out",
        &w4a2_linear_packed_qkv_stbif_s103_out_cuda,
        "S10.3 fused W4 QKV/ST-BIF with direct signed-INT4 state (CUDA)");
  m.def("w4a2_linear_packed_endpoint_stbif_out",
        &w4a2_linear_packed_endpoint_stbif_out_cuda,
        "S7.5.3 fused W4A2 linear, residual, endpoint ST-BIF, and P/N pack "
        "(CUDA)");
}
