#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace {

constexpr int kRowsPerCoarseTile = 128;
constexpr int kColumnsPerCoarseTile = 512;
constexpr int kRowsPerFineTile = 16;
constexpr int kWordsPerCoarseRow = kColumnsPerCoarseTile / 32;
constexpr int kFragmentWords =
    kRowsPerCoarseTile * kWordsPerCoarseRow;
constexpr int kProducerThreads = 256;

int64_t round_up(int64_t value, int64_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

__device__ __forceinline__ int fragment_a_offset(int row, int word) {
  const int tile_m = row >> 4;
  const int row_in_tile = row & 15;
  const int group = row_in_tile & 7;
  const int half = row_in_tile >> 3;
  const int k_step = word >> 3;
  const int word_in_step = word & 7;
  const int thread_in_group = word_in_step & 3;
  const int high = word_in_step >> 2;
  return (((tile_m * 2 + k_step) * 32) +
          (group * 4 + thread_in_group)) *
             4 +
         (half + 2 * high);
}

template <typename ScalarT, int kRowsPerBlock, bool kDeployOnly>
__global__ void dyht_stbif_pack_producer_kernel(
    const ScalarT* __restrict__ input_delta,
    // Optional fused residual: when residual_in != nullptr the effective input is
    // input_delta + residual_in (same fp32 add, same order, as the standalone
    // at::add this replaces), and the sum is stored to residual_out for the next
    // branch. Bytes are unchanged (the add kernel read 2 wrote 1 too); what this
    // removes is the separate launch and its scheduling gap.
    const ScalarT* __restrict__ residual_in,
    ScalarT* __restrict__ residual_out,
    const ScalarT* __restrict__ alpha, const ScalarT* __restrict__ beta,
    const ScalarT* __restrict__ gamma,
    ScalarT* __restrict__ cumulative_input, ScalarT* __restrict__ voltage,
    int8_t* __restrict__ tracer, ScalarT* __restrict__ spike,
    uint32_t* __restrict__ positive, uint32_t* __restrict__ negative,
    uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ positive_fine_flags,
    uint8_t* __restrict__ negative_fine_flags, int rows, int columns,
    int coarse_k_tiles, float threshold, float inverse_threshold,
    int qmin, int qmax,
    bool initialize_state, bool emit_dense, bool emit_fine) {
  static_assert(
      kRowsPerBlock == 4 || kRowsPerBlock == 8 ||
          kRowsPerBlock == kRowsPerFineTile,
      "supported row-block sizes are 4, 8, and 16");
  const int row_block = blockIdx.y;
  const int fine_column_tile = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int fine_k_tiles = coarse_k_tiles * 2;
  __shared__ uint32_t warp_positive[8];
  __shared__ uint32_t warp_negative[8];
  uint32_t any_positive = 0;
  uint32_t any_negative = 0;

  // Grouped two-phase schedule: batch the independent global loads of four
  // rows before any of their dependent arithmetic. Each element's own op
  // order is unchanged (bit-identical); only inter-element load issue order
  // moves, quadrupling the per-warp memory-level parallelism that the
  // long-scoreboard stall profile says this kernel is starved of.
  constexpr int kGroup = 4;
  static_assert(kRowsPerBlock % kGroup == 0 || kRowsPerBlock < kGroup,
                "row block must tile by the load group");
#pragma unroll
  for (int group_base = 0; group_base < kRowsPerBlock;
       group_base += kGroup) {
    ScalarT group_input[kGroup];
    ScalarT group_prev_cum[kGroup];
    ScalarT group_voltage[kGroup];
    int group_tracer[kGroup];
    int64_t group_index[kGroup];
    bool group_active[kGroup];
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
      const int iteration = group_base + g;
      group_active[g] = false;
      if (iteration >= kRowsPerBlock) continue;
      const int item = warp + iteration * 8;
      const int row = row_block * kRowsPerBlock + item / 8;
      const int word = fine_column_tile * 8 + item % 8;
      const int column = word * 32 + lane;
      if (row < rows && column < columns) {
        const int64_t index = (int64_t)row * columns + column;
        group_index[g] = index;
        group_active[g] = true;
        ScalarT input_value = input_delta[index];
        if (residual_in != nullptr) {
          if constexpr (std::is_same_v<ScalarT, __half>) {
            input_value = __hadd(residual_in[index], input_value);
          } else {
            input_value = __fadd_rn(residual_in[index], input_value);
          }
          residual_out[index] = input_value;
        }
        group_input[g] = input_value;
        if (initialize_state) {
          if constexpr (std::is_same_v<ScalarT, __half>) {
            group_prev_cum[g] = __float2half(0.0f);
            group_voltage[g] = __float2half(0.5f);
          } else {
            group_prev_cum[g] = 0.0f;
            group_voltage[g] = 0.5f;
          }
        } else {
          group_prev_cum[g] = cumulative_input[index];
          group_voltage[g] = voltage[index];
        }
        group_tracer[g] =
            initialize_state ? 0 : static_cast<int>(tracer[index]);
      }
    }
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
      const int iteration = group_base + g;
      if (iteration >= kRowsPerBlock) break;
      const int item = warp + iteration * 8;
      const int row = row_block * kRowsPerBlock + item / 8;
      const int word = fine_column_tile * 8 + item % 8;
      const int column = word * 32 + lane;
      int code = 0;
      if (group_active[g]) {
        const int64_t index = group_index[g];
        const ScalarT previous_cumulative = group_prev_cum[g];
        ScalarT cumulative = group_input[g];
        if (!initialize_state) {
          if constexpr (std::is_same_v<ScalarT, __half>) {
            cumulative = __hadd(previous_cumulative, group_input[g]);
          } else {
            cumulative = __fadd_rn(previous_cumulative, group_input[g]);
          }
        }
        cumulative_input[index] = cumulative;

        ScalarT output_delta;
        if constexpr (std::is_same_v<ScalarT, __half>) {
          const __half minus_one = __float2half(-1.0f);
          const __half one = __float2half(1.0f);
          const __half scaled = __hmul(alpha[column], cumulative);
          const __half shifted = __hadd(scaled, beta[column]);
          const __half clipped =
              __hlt(shifted, minus_one)
                  ? minus_one
                  : (__hgt(shifted, one) ? one : shifted);
          const __half output = __hmul(clipped, gamma[0]);
          output_delta = output;
          if (!initialize_state) {
            const __half previous_scaled =
                __hmul(alpha[column], previous_cumulative);
            const __half previous_shifted =
                __hadd(previous_scaled, beta[column]);
            const __half previous_clipped =
                __hlt(previous_shifted, minus_one)
                    ? minus_one
                    : (__hgt(previous_shifted, one) ? one
                                                   : previous_shifted);
            output_delta =
                __hsub(output, __hmul(previous_clipped, gamma[0]));
          }
        } else {
          // Intrinsics keep the frozen FP32 eager operation order and avoid FMA.
          const float scaled = __fmul_rn(alpha[column], cumulative);
          const float shifted = __fadd_rn(scaled, beta[column]);
          const float clipped = fminf(fmaxf(shifted, -1.0f), 1.0f);
          const float output = __fmul_rn(clipped, gamma[0]);
          output_delta = output;
          if (!initialize_state) {
            const float previous_scaled =
                __fmul_rn(alpha[column], previous_cumulative);
            const float previous_shifted =
                __fadd_rn(previous_scaled, beta[column]);
            const float previous_clipped =
                fminf(fmaxf(previous_shifted, -1.0f), 1.0f);
            const float previous_dyht =
                __fmul_rn(previous_clipped, gamma[0]);
            output_delta = __fsub_rn(output, previous_dyht);
          }
        }

        ScalarT normalized;
        ScalarT accumulated;
        if constexpr (std::is_same_v<ScalarT, __half>) {
          normalized =
              __hmul(output_delta, __float2half(inverse_threshold));
          accumulated = __hadd(group_voltage[g], normalized);
        } else {
          normalized = __fdiv_rn(output_delta, threshold);
          accumulated = __fadd_rn(group_voltage[g], normalized);
        }
        const int old_tracer = group_tracer[g];
        float accumulated_float;
        if constexpr (std::is_same_v<ScalarT, __half>) {
          accumulated_float = __half2float(accumulated);
        } else {
          accumulated_float = accumulated;
        }
        if (accumulated_float >= 1.0f && old_tracer < qmax) {
          code = 1;
        } else if (accumulated_float < 0.0f && old_tracer > qmin) {
          code = -1;
        }
        if constexpr (std::is_same_v<ScalarT, __half>) {
          voltage[index] = __hsub(accumulated, __int2half_rn(code));
        } else {
          voltage[index] =
              __fsub_rn(accumulated, static_cast<float>(code));
        }
        tracer[index] = static_cast<int8_t>(old_tracer + code);
        if constexpr (!kDeployOnly) {
          if (emit_dense) {
            if constexpr (std::is_same_v<ScalarT, __half>) {
              spike[index] =
                  __hmul(__int2half_rn(code), __float2half(threshold));
            } else {
              spike[index] =
                  __fmul_rn(static_cast<float>(code), threshold);
            }
          }
        }
      }

      const uint32_t positive_word =
          __ballot_sync(0xffffffffu, code > 0);
      const uint32_t negative_word =
          __ballot_sync(0xffffffffu, code < 0);
      if constexpr (!kDeployOnly) {
        if (emit_fine) {
          any_positive |= positive_word;
          any_negative |= negative_word;
        }
      }
      if (lane == 0) {
        const int coarse_row_tile = row >> 7;
        const int coarse_k_tile = word >> 4;
        const int64_t block =
            (int64_t)coarse_row_tile * coarse_k_tiles + coarse_k_tile;
        const int64_t offset =
            block * kFragmentWords +
            fragment_a_offset(row & 127, word & 15);
        positive[offset] = positive_word;
        negative[offset] = negative_word;
      }
    }
  }

  if constexpr (!kDeployOnly) {
    if (emit_fine) {
      if (lane == 0) {
        warp_positive[warp] = any_positive;
        warp_negative[warp] = any_negative;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        uint32_t tile_positive = 0;
        uint32_t tile_negative = 0;
#pragma unroll
        for (int index = 0; index < 8; ++index) {
          tile_positive |= warp_positive[index];
          tile_negative |= warp_negative[index];
        }
        const int64_t flag_index =
            (int64_t)row_block * fine_k_tiles + fine_column_tile;
        positive_fine_flags[flag_index] = tile_positive != 0;
        negative_fine_flags[flag_index] = tile_negative != 0;
        fine_flags[flag_index] =
            (tile_positive | tile_negative) != 0;
      }
    }
  }
}

template <typename ScalarT, int kRowsPerBlock, bool kDeployOnly>
__global__ void dyht_endpoint_stbif_pack_producer_kernel(
    const ScalarT* __restrict__ input_delta,
    const ScalarT* __restrict__ residual_in,
    ScalarT* __restrict__ residual_out,
    const ScalarT* __restrict__ scale_over_threshold,
    const ScalarT* __restrict__ endpoint_bias,
    ScalarT* __restrict__ cumulative_input,
    int8_t* __restrict__ tracer, ScalarT* __restrict__ spike,
    uint32_t* __restrict__ positive, uint32_t* __restrict__ negative,
    uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ positive_fine_flags,
    uint8_t* __restrict__ negative_fine_flags, int rows, int columns,
    int coarse_k_tiles, float threshold, int qmin, int qmax,
    bool initialize_state, bool emit_dense, bool emit_fine) {
  static_assert(
      kRowsPerBlock == 4 || kRowsPerBlock == 8 ||
          kRowsPerBlock == kRowsPerFineTile,
      "supported row-block sizes are 4, 8, and 16");
  const int row_block = blockIdx.y;
  const int fine_column_tile = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int fine_k_tiles = coarse_k_tiles * 2;
  __shared__ uint32_t warp_positive[8];
  __shared__ uint32_t warp_negative[8];
  uint32_t any_positive = 0;
  uint32_t any_negative = 0;

  constexpr int kGroup = 4;
  static_assert(kRowsPerBlock % kGroup == 0 || kRowsPerBlock < kGroup,
                "row block must tile by the load group");
#pragma unroll
  for (int group_base = 0; group_base < kRowsPerBlock;
       group_base += kGroup) {
    ScalarT group_input[kGroup];
    ScalarT group_prev_cum[kGroup];
    int group_tracer[kGroup];
    int64_t group_index[kGroup];
    bool group_active[kGroup];
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
      const int iteration = group_base + g;
      group_active[g] = false;
      if (iteration >= kRowsPerBlock) continue;
      const int item = warp + iteration * 8;
      const int row = row_block * kRowsPerBlock + item / 8;
      const int word = fine_column_tile * 8 + item % 8;
      const int column = word * 32 + lane;
      if (row < rows && column < columns) {
        const int64_t index = (int64_t)row * columns + column;
        group_index[g] = index;
        group_active[g] = true;
        ScalarT input_value = input_delta[index];
        if (residual_in != nullptr) {
          if constexpr (std::is_same_v<ScalarT, __half>) {
            input_value = __hadd(residual_in[index], input_value);
          } else {
            input_value = __fadd_rn(residual_in[index], input_value);
          }
          residual_out[index] = input_value;
        }
        group_input[g] = input_value;
        if (initialize_state) {
          if constexpr (std::is_same_v<ScalarT, __half>) {
            group_prev_cum[g] = __float2half(0.0f);
          } else {
            group_prev_cum[g] = 0.0f;
          }
          group_tracer[g] = 0;
        } else {
          group_prev_cum[g] = cumulative_input[index];
          group_tracer[g] = static_cast<int>(tracer[index]);
        }
      }
    }
#pragma unroll
    for (int g = 0; g < kGroup; ++g) {
      const int iteration = group_base + g;
      if (iteration >= kRowsPerBlock) break;
      const int item = warp + iteration * 8;
      const int row = row_block * kRowsPerBlock + item / 8;
      const int word = fine_column_tile * 8 + item % 8;
      const int column = word * 32 + lane;
      int code = 0;
      if (group_active[g]) {
        const int64_t index = group_index[g];
        ScalarT cumulative = group_input[g];
        if (!initialize_state) {
          if constexpr (std::is_same_v<ScalarT, __half>) {
            cumulative = __hadd(group_prev_cum[g], group_input[g]);
          } else {
            cumulative = __fadd_rn(group_prev_cum[g], group_input[g]);
          }
        }
        cumulative_input[index] = cumulative;

        const int old_tracer = group_tracer[g];
        float endpoint_float;
        if constexpr (std::is_same_v<ScalarT, __half>) {
          // S7 stores state and parameters in FP16 but evaluates the two-term
          // endpoint in FP32 registers. This avoids a second FP16 rounding
          // exactly at the discrete 0/1 firing boundaries without adding any
          // persistent FP32 tensor or global-memory traffic.
          const float scaled = __fmul_rn(
              __half2float(scale_over_threshold[column]),
              __half2float(cumulative));
          const float shifted = __fadd_rn(
              scaled, __half2float(endpoint_bias[column]));
          endpoint_float =
              __fsub_rn(shifted, static_cast<float>(old_tracer));
        } else {
          const float scaled =
              __fmul_rn(scale_over_threshold[column], cumulative);
          const float shifted = __fadd_rn(scaled, endpoint_bias[column]);
          endpoint_float =
              __fsub_rn(shifted, static_cast<float>(old_tracer));
        }
        if (endpoint_float >= 1.0f && old_tracer < qmax) {
          code = 1;
        } else if (endpoint_float < 0.0f && old_tracer > qmin) {
          code = -1;
        }
        tracer[index] = static_cast<int8_t>(old_tracer + code);
        if constexpr (!kDeployOnly) {
          if (emit_dense) {
            if constexpr (std::is_same_v<ScalarT, __half>) {
              spike[index] =
                  __hmul(__int2half_rn(code), __float2half(threshold));
            } else {
              spike[index] =
                  __fmul_rn(static_cast<float>(code), threshold);
            }
          }
        }
      }

      const uint32_t positive_word =
          __ballot_sync(0xffffffffu, code > 0);
      const uint32_t negative_word =
          __ballot_sync(0xffffffffu, code < 0);
      if constexpr (!kDeployOnly) {
        if (emit_fine) {
          any_positive |= positive_word;
          any_negative |= negative_word;
        }
      }
      if (lane == 0) {
        const int coarse_row_tile = row >> 7;
        const int coarse_k_tile = word >> 4;
        const int64_t block =
            (int64_t)coarse_row_tile * coarse_k_tiles + coarse_k_tile;
        const int64_t offset =
            block * kFragmentWords +
            fragment_a_offset(row & 127, word & 15);
        positive[offset] = positive_word;
        negative[offset] = negative_word;
      }
    }
  }

  if constexpr (!kDeployOnly) {
    if (emit_fine) {
      if (lane == 0) {
        warp_positive[warp] = any_positive;
        warp_negative[warp] = any_negative;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        uint32_t tile_positive = 0;
        uint32_t tile_negative = 0;
#pragma unroll
        for (int index = 0; index < 8; ++index) {
          tile_positive |= warp_positive[index];
          tile_negative |= warp_negative[index];
        }
        const int64_t flag_index =
            (int64_t)row_block * fine_k_tiles + fine_column_tile;
        positive_fine_flags[flag_index] = tile_positive != 0;
        negative_fine_flags[flag_index] = tile_negative != 0;
        fine_flags[flag_index] =
            (tile_positive | tile_negative) != 0;
      }
    }
  }
}

// The classifier tail has one fixed reduction contract: add the two final
// residual streams in FP16, exclude the CLS token, accumulate the 196 image
// tokens in FP32, round the mean once to FP16, then advance the canonical S7
// endpoint recurrence. One thread owns one (batch, channel), so adjacent
// threads issue coalesced loads for every token and the reduction order matches
// torch.mean for this contiguous [B, N, C] layout.
__global__ void dyht_endpoint_residual_mean_stbif_kernel_fp16(
    const __half* __restrict__ residual,
    const __half* __restrict__ branch,
    const __half* __restrict__ scale_over_threshold,
    const __half* __restrict__ endpoint_bias,
    __half* __restrict__ cumulative_input,
    int8_t* __restrict__ tracer,
    __half* __restrict__ spike,
    int batch, int tokens, int channels, float threshold,
    int qmin, int qmax, bool initialize_state) {
  const int output_index = blockIdx.x * blockDim.x + threadIdx.x;
  const int output_elements = batch * channels;
  if (output_index >= output_elements) {
    return;
  }

  const int sample = output_index / channels;
  const int channel = output_index - sample * channels;
  float sum = 0.0f;
  const int64_t sample_offset =
      static_cast<int64_t>(sample) * tokens * channels;
  for (int token = 1; token < tokens; ++token) {
    const int64_t input_index =
        sample_offset + static_cast<int64_t>(token) * channels + channel;
    const __half merged = __hadd(residual[input_index], branch[input_index]);
    sum = __fadd_rn(sum, __half2float(merged));
  }
  const __half pooled = __float2half_rn(
      __fdiv_rn(sum, static_cast<float>(tokens - 1)));

  __half cumulative = pooled;
  int old_tracer = 0;
  if (!initialize_state) {
    cumulative = __hadd(cumulative_input[output_index], pooled);
    old_tracer = static_cast<int>(tracer[output_index]);
  }
  cumulative_input[output_index] = cumulative;

  const float scaled = __fmul_rn(
      __half2float(scale_over_threshold[channel]),
      __half2float(cumulative));
  const float shifted = __fadd_rn(
      scaled, __half2float(endpoint_bias[channel]));
  const float endpoint = __fsub_rn(shifted, static_cast<float>(old_tracer));
  int code = 0;
  if (endpoint >= 1.0f && old_tracer < qmax) {
    code = 1;
  } else if (endpoint < 0.0f && old_tracer > qmin) {
    code = -1;
  }
  tracer[output_index] = static_cast<int8_t>(old_tracer + code);
  spike[output_index] = __hmul(
      __int2half_rn(code), __float2half_rn(threshold));
}

__global__ void compact_coarse_tiles_kernel(
    const uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ coarse_flags, int* __restrict__ tile_list,
    int* __restrict__ tile_count, int coarse_row_tiles,
    int coarse_k_tiles) {
  const int coarse_row_tile = blockIdx.x * blockDim.x + threadIdx.x;
  if (coarse_row_tile >= coarse_row_tiles) return;
  int count = 0;
  for (int coarse_k_tile = 0; coarse_k_tile < coarse_k_tiles;
       ++coarse_k_tile) {
    uint8_t active = 0;
#pragma unroll
    for (int fine_row = 0; fine_row < 8; ++fine_row) {
      const int64_t base =
          (int64_t)(coarse_row_tile * 8 + fine_row) *
              (coarse_k_tiles * 2) +
          coarse_k_tile * 2;
      active |= fine_flags[base];
      active |= fine_flags[base + 1];
    }
    coarse_flags[(int64_t)coarse_row_tile * coarse_k_tiles +
                 coarse_k_tile] = active;
    if (active) {
      tile_list[(int64_t)coarse_row_tile * coarse_k_tiles + count++] =
          coarse_k_tile;
    }
  }
  for (int index = count; index < coarse_k_tiles; ++index) {
    tile_list[(int64_t)coarse_row_tile * coarse_k_tiles + index] = -1;
  }
  tile_count[coarse_row_tile] = count;
}

void check_cuda_floating(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32 ||
                  tensor.scalar_type() == torch::kFloat16,
              name, " must have dtype float32 or float16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_cuda_dtype(const torch::Tensor& tensor, torch::ScalarType dtype,
                      const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

int deploy_rows_per_block() {
  static const int rows = [] {
    const char* value = std::getenv("BGEMM_DYHT_DEPLOY_ROWS");
    if (value == nullptr || value[0] == '\0') return 4;
    if (value[0] == '4' && value[1] == '\0') return 4;
    if (value[0] == '8' && value[1] == '\0') return 8;
    if (value[0] == '1' && value[1] == '6' && value[2] == '\0') return 16;
    return 4;
  }();
  return rows;
}

}  // namespace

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
    bool emit_fine, bool build_coarse) {
  TORCH_CHECK(residual_in.has_value() == residual_out.has_value(),
              "residual_in and residual_out must be provided together");
  check_cuda_floating(input_delta, "input_delta");
  const auto scalar_type = input_delta.scalar_type();
  if (residual_in.has_value()) {
    check_cuda_floating(*residual_in, "residual_in");
    check_cuda_floating(*residual_out, "residual_out");
    TORCH_CHECK(residual_in->numel() == input_delta.numel() &&
                    residual_out->numel() == input_delta.numel() &&
                    residual_in->device() == input_delta.device() &&
                    residual_out->device() == input_delta.device() &&
                    residual_in->scalar_type() == scalar_type &&
                    residual_out->scalar_type() == scalar_type,
                "fused residual tensors must match input_delta");
  }
  for (const auto& item :
       {std::pair<const char*, torch::Tensor>("alpha", alpha),
        std::pair<const char*, torch::Tensor>("beta", beta),
        std::pair<const char*, torch::Tensor>("gamma", gamma),
        std::pair<const char*, torch::Tensor>("cumulative_input",
                                              cumulative_input),
        std::pair<const char*, torch::Tensor>("voltage", voltage),
        std::pair<const char*, torch::Tensor>("spike", spike)}) {
    check_cuda_floating(item.second, item.first);
    TORCH_CHECK(item.second.scalar_type() == scalar_type,
                item.first, " must match input_delta dtype");
  }
  check_cuda_dtype(tracer, torch::kInt8, "tracer");
  check_cuda_dtype(positive, torch::kInt32, "positive");
  check_cuda_dtype(negative, torch::kInt32, "negative");
  check_cuda_dtype(coarse_flags, torch::kUInt8, "coarse_flags");
  check_cuda_dtype(fine_flags, torch::kUInt8, "fine_flags");
  check_cuda_dtype(positive_fine_flags, torch::kUInt8,
                   "positive_fine_flags");
  check_cuda_dtype(negative_fine_flags, torch::kUInt8,
                   "negative_fine_flags");
  check_cuda_dtype(tile_list, torch::kInt32, "tile_list");
  check_cuda_dtype(tile_count, torch::kInt32, "tile_count");
  TORCH_CHECK(input_delta.dim() == 3 && input_delta.size(-1) > 0,
              "strict single-step input_delta must have shape [B,N,C]");
  TORCH_CHECK(input_delta.numel() <= std::numeric_limits<int64_t>::max(),
              "input is too large");
  TORCH_CHECK(input_delta.numel() == cumulative_input.numel() &&
                  input_delta.numel() == voltage.numel() &&
                  input_delta.numel() == tracer.numel() &&
                  input_delta.numel() == spike.numel(),
              "input, recurrent state, and spike sizes must match");
  TORCH_CHECK(alpha.numel() == input_delta.size(-1) &&
                  beta.numel() == input_delta.size(-1) &&
                  gamma.numel() == 1,
              "DyHT parameter sizes do not match the input channels");
  TORCH_CHECK(std::isfinite(threshold) && threshold > 0.0,
              "threshold must be finite and positive");
  TORCH_CHECK(qmin <= 0 && qmax >= 0 && qmin <= qmax,
              "qmin/qmax must straddle zero");
  TORCH_CHECK(qmin >= -128 && qmax <= 127,
              "qmin/qmax must fit int8 tracer");
  TORCH_CHECK(!build_coarse || emit_fine,
              "coarse metadata requires fine occupancy");
  TORCH_CHECK(input_delta.numel() / input_delta.size(-1) <=
                  std::numeric_limits<int>::max() &&
                  input_delta.size(-1) <= std::numeric_limits<int>::max(),
              "flattened dimensions exceed the kernel range");

  const c10::cuda::CUDAGuard device_guard(input_delta.device());
  const auto device = input_delta.device();
  for (const auto& tensor :
       {alpha, beta, gamma, cumulative_input, voltage, tracer,
        spike, positive, negative, coarse_flags, fine_flags,
        positive_fine_flags, negative_fine_flags, tile_list, tile_count}) {
    TORCH_CHECK(tensor.device() == device,
                "all tensors must share the input device");
  }

  const int rows =
      static_cast<int>(input_delta.numel() / input_delta.size(-1));
  const int columns = static_cast<int>(input_delta.size(-1));
  const int padded_rows = static_cast<int>(round_up(rows, 128));
  const int padded_columns = static_cast<int>(round_up(columns, 512));
  const int coarse_row_tiles = padded_rows / 128;
  const int coarse_k_tiles = padded_columns / 512;
  const int fine_row_tiles = padded_rows / 16;
  const int fine_k_tiles = padded_columns / 256;
  const int64_t packed_words =
      (int64_t)padded_rows * (padded_columns / 32);
  TORCH_CHECK(positive.numel() == packed_words &&
                  negative.numel() == packed_words,
              "positive/negative workspace has the wrong size");
  TORCH_CHECK(fine_flags.numel() ==
                  (int64_t)fine_row_tiles * fine_k_tiles &&
                  positive_fine_flags.numel() == fine_flags.numel() &&
                  negative_fine_flags.numel() == fine_flags.numel(),
              "fine occupancy workspace has the wrong size");
  TORCH_CHECK(coarse_flags.numel() ==
                  (int64_t)coarse_row_tiles * coarse_k_tiles &&
                  tile_list.numel() == coarse_flags.numel() &&
                  tile_count.numel() == coarse_row_tiles,
              "coarse occupancy workspace has the wrong size");

  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(input_delta.get_device());
  const auto launch_producer_fp32 = [&](auto row_count, auto deploy_only) {
    constexpr int kRowsPerBlock = decltype(row_count)::value;
    constexpr bool kDeployOnly = decltype(deploy_only)::value;
    const dim3 producer_grid(
        fine_k_tiles, padded_rows / kRowsPerBlock);
    dyht_stbif_pack_producer_kernel<float, kRowsPerBlock, kDeployOnly>
        <<<producer_grid, kProducerThreads, 0, stream>>>(
            input_delta.data_ptr<float>(),
            residual_in.has_value() ? residual_in->data_ptr<float>() : nullptr,
            residual_out.has_value() ? residual_out->data_ptr<float>() : nullptr,
            alpha.data_ptr<float>(),
            beta.data_ptr<float>(), gamma.data_ptr<float>(),
            cumulative_input.data_ptr<float>(), voltage.data_ptr<float>(),
            tracer.data_ptr<int8_t>(), spike.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
            fine_flags.data_ptr<uint8_t>(),
            positive_fine_flags.data_ptr<uint8_t>(),
            negative_fine_flags.data_ptr<uint8_t>(), rows, columns,
            coarse_k_tiles, static_cast<float>(threshold),
            1.0f / static_cast<float>(threshold),
            static_cast<int>(qmin), static_cast<int>(qmax),
            initialize_state, emit_dense, emit_fine);
  };
  const auto launch_producer_fp16 = [&](auto row_count, auto deploy_only) {
    constexpr int kRowsPerBlock = decltype(row_count)::value;
    constexpr bool kDeployOnly = decltype(deploy_only)::value;
    const dim3 producer_grid(
        fine_k_tiles, padded_rows / kRowsPerBlock);
    dyht_stbif_pack_producer_kernel<__half, kRowsPerBlock, kDeployOnly>
        <<<producer_grid, kProducerThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(
                input_delta.data_ptr<at::Half>()),
            residual_in.has_value()
                ? reinterpret_cast<const __half*>(
                      residual_in->data_ptr<at::Half>())
                : nullptr,
            residual_out.has_value()
                ? reinterpret_cast<__half*>(
                      residual_out->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<const __half*>(alpha.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(beta.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(gamma.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(
                cumulative_input.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(voltage.data_ptr<at::Half>()),
            tracer.data_ptr<int8_t>(),
            reinterpret_cast<__half*>(spike.data_ptr<at::Half>()),
            reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
            fine_flags.data_ptr<uint8_t>(),
            positive_fine_flags.data_ptr<uint8_t>(),
            negative_fine_flags.data_ptr<uint8_t>(), rows, columns,
            coarse_k_tiles, static_cast<float>(threshold),
            1.0f / static_cast<float>(threshold),
            static_cast<int>(qmin), static_cast<int>(qmax),
            initialize_state, emit_dense, emit_fine);
  };
  const auto launch_producer = [&](auto row_count, auto deploy_only) {
    if (scalar_type == torch::kFloat16) {
      launch_producer_fp16(row_count, deploy_only);
    } else {
      launch_producer_fp32(row_count, deploy_only);
    }
  };
  const bool deploy_only = !emit_dense && !emit_fine && !build_coarse;
  if (deploy_only) {
    switch (deploy_rows_per_block()) {
      case 4:
        launch_producer(
            std::integral_constant<int, 4>{},
            std::integral_constant<bool, true>{});
        break;
      case 8:
        launch_producer(
            std::integral_constant<int, 8>{},
            std::integral_constant<bool, true>{});
        break;
      default:
        launch_producer(
            std::integral_constant<int, 16>{},
            std::integral_constant<bool, true>{});
        break;
    }
  } else {
    launch_producer(
        std::integral_constant<int, 16>{},
        std::integral_constant<bool, false>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (build_coarse) {
    constexpr int compact_threads = 128;
    const int compact_blocks =
        (coarse_row_tiles + compact_threads - 1) / compact_threads;
    compact_coarse_tiles_kernel<<<compact_blocks, compact_threads, 0, stream>>>(
        fine_flags.data_ptr<uint8_t>(), coarse_flags.data_ptr<uint8_t>(),
        tile_list.data_ptr<int>(), tile_count.data_ptr<int>(), coarse_row_tiles,
        coarse_k_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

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
    bool emit_fine, bool build_coarse) {
  TORCH_CHECK(residual_in.has_value() == residual_out.has_value(),
              "residual_in and residual_out must be provided together");
  check_cuda_floating(input_delta, "input_delta");
  const auto scalar_type = input_delta.scalar_type();
  if (residual_in.has_value()) {
    check_cuda_floating(*residual_in, "residual_in");
    check_cuda_floating(*residual_out, "residual_out");
    TORCH_CHECK(residual_in->numel() == input_delta.numel() &&
                    residual_out->numel() == input_delta.numel() &&
                    residual_in->device() == input_delta.device() &&
                    residual_out->device() == input_delta.device() &&
                    residual_in->scalar_type() == scalar_type &&
                    residual_out->scalar_type() == scalar_type,
                "fused residual tensors must match input_delta");
  }
  for (const auto& item :
       {std::pair<const char*, torch::Tensor>(
            "scale_over_threshold", scale_over_threshold),
        std::pair<const char*, torch::Tensor>(
            "endpoint_bias", endpoint_bias),
        std::pair<const char*, torch::Tensor>(
            "cumulative_input", cumulative_input),
        std::pair<const char*, torch::Tensor>("spike", spike)}) {
    check_cuda_floating(item.second, item.first);
    TORCH_CHECK(item.second.scalar_type() == scalar_type,
                item.first, " must match input_delta dtype");
  }
  check_cuda_dtype(tracer, torch::kInt8, "tracer");
  check_cuda_dtype(positive, torch::kInt32, "positive");
  check_cuda_dtype(negative, torch::kInt32, "negative");
  check_cuda_dtype(coarse_flags, torch::kUInt8, "coarse_flags");
  check_cuda_dtype(fine_flags, torch::kUInt8, "fine_flags");
  check_cuda_dtype(positive_fine_flags, torch::kUInt8,
                   "positive_fine_flags");
  check_cuda_dtype(negative_fine_flags, torch::kUInt8,
                   "negative_fine_flags");
  check_cuda_dtype(tile_list, torch::kInt32, "tile_list");
  check_cuda_dtype(tile_count, torch::kInt32, "tile_count");
  TORCH_CHECK(input_delta.dim() == 3 && input_delta.size(-1) > 0,
              "strict single-step input_delta must have shape [B,N,C]");
  TORCH_CHECK(input_delta.numel() <= std::numeric_limits<int64_t>::max(),
              "input is too large");
  TORCH_CHECK(input_delta.numel() == cumulative_input.numel() &&
                  input_delta.numel() == tracer.numel() &&
                  input_delta.numel() == spike.numel(),
              "input, recurrent state, and spike sizes must match");
  TORCH_CHECK(scale_over_threshold.numel() == input_delta.size(-1) &&
                  endpoint_bias.numel() == input_delta.size(-1),
              "S7 endpoint parameter sizes do not match input channels");
  TORCH_CHECK(std::isfinite(threshold) && threshold > 0.0,
              "threshold must be finite and positive");
  TORCH_CHECK(qmin <= 0 && qmax >= 0 && qmin <= qmax,
              "qmin/qmax must straddle zero");
  TORCH_CHECK(qmin >= -128 && qmax <= 127,
              "qmin/qmax must fit int8 tracer");
  TORCH_CHECK(!build_coarse || emit_fine,
              "coarse metadata requires fine occupancy");
  TORCH_CHECK(input_delta.numel() / input_delta.size(-1) <=
                  std::numeric_limits<int>::max() &&
                  input_delta.size(-1) <= std::numeric_limits<int>::max(),
              "flattened dimensions exceed the kernel range");

  const c10::cuda::CUDAGuard device_guard(input_delta.device());
  const auto device = input_delta.device();
  for (const auto& tensor :
       {scale_over_threshold, endpoint_bias, cumulative_input, tracer,
        spike, positive, negative, coarse_flags, fine_flags,
        positive_fine_flags, negative_fine_flags, tile_list, tile_count}) {
    TORCH_CHECK(tensor.device() == device,
                "all tensors must share the input device");
  }

  const int rows =
      static_cast<int>(input_delta.numel() / input_delta.size(-1));
  const int columns = static_cast<int>(input_delta.size(-1));
  const int padded_rows = static_cast<int>(round_up(rows, 128));
  const int padded_columns = static_cast<int>(round_up(columns, 512));
  const int coarse_row_tiles = padded_rows / 128;
  const int coarse_k_tiles = padded_columns / 512;
  const int fine_row_tiles = padded_rows / 16;
  const int fine_k_tiles = padded_columns / 256;
  const int64_t packed_words =
      (int64_t)padded_rows * (padded_columns / 32);
  TORCH_CHECK(positive.numel() == packed_words &&
                  negative.numel() == packed_words,
              "positive/negative workspace has the wrong size");
  TORCH_CHECK(fine_flags.numel() ==
                  (int64_t)fine_row_tiles * fine_k_tiles &&
                  positive_fine_flags.numel() == fine_flags.numel() &&
                  negative_fine_flags.numel() == fine_flags.numel(),
              "fine occupancy workspace has the wrong size");
  TORCH_CHECK(coarse_flags.numel() ==
                  (int64_t)coarse_row_tiles * coarse_k_tiles &&
                  tile_list.numel() == coarse_flags.numel() &&
                  tile_count.numel() == coarse_row_tiles,
              "coarse occupancy workspace has the wrong size");

  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(input_delta.get_device());
  const auto launch_producer_fp32 = [&](auto row_count, auto deploy_only) {
    constexpr int kRowsPerBlock = decltype(row_count)::value;
    constexpr bool kDeployOnly = decltype(deploy_only)::value;
    const dim3 producer_grid(
        fine_k_tiles, padded_rows / kRowsPerBlock);
    dyht_endpoint_stbif_pack_producer_kernel<
        float, kRowsPerBlock, kDeployOnly>
        <<<producer_grid, kProducerThreads, 0, stream>>>(
            input_delta.data_ptr<float>(),
            residual_in.has_value() ? residual_in->data_ptr<float>() : nullptr,
            residual_out.has_value() ? residual_out->data_ptr<float>() : nullptr,
            scale_over_threshold.data_ptr<float>(),
            endpoint_bias.data_ptr<float>(),
            cumulative_input.data_ptr<float>(), tracer.data_ptr<int8_t>(),
            spike.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
            fine_flags.data_ptr<uint8_t>(),
            positive_fine_flags.data_ptr<uint8_t>(),
            negative_fine_flags.data_ptr<uint8_t>(), rows, columns,
            coarse_k_tiles, static_cast<float>(threshold),
            static_cast<int>(qmin), static_cast<int>(qmax),
            initialize_state, emit_dense, emit_fine);
  };
  const auto launch_producer_fp16 = [&](auto row_count, auto deploy_only) {
    constexpr int kRowsPerBlock = decltype(row_count)::value;
    constexpr bool kDeployOnly = decltype(deploy_only)::value;
    const dim3 producer_grid(
        fine_k_tiles, padded_rows / kRowsPerBlock);
    dyht_endpoint_stbif_pack_producer_kernel<
        __half, kRowsPerBlock, kDeployOnly>
        <<<producer_grid, kProducerThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(
                input_delta.data_ptr<at::Half>()),
            residual_in.has_value()
                ? reinterpret_cast<const __half*>(
                      residual_in->data_ptr<at::Half>())
                : nullptr,
            residual_out.has_value()
                ? reinterpret_cast<__half*>(
                      residual_out->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<const __half*>(
                scale_over_threshold.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(
                endpoint_bias.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(
                cumulative_input.data_ptr<at::Half>()),
            tracer.data_ptr<int8_t>(),
            reinterpret_cast<__half*>(spike.data_ptr<at::Half>()),
            reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
            fine_flags.data_ptr<uint8_t>(),
            positive_fine_flags.data_ptr<uint8_t>(),
            negative_fine_flags.data_ptr<uint8_t>(), rows, columns,
            coarse_k_tiles, static_cast<float>(threshold),
            static_cast<int>(qmin), static_cast<int>(qmax),
            initialize_state, emit_dense, emit_fine);
  };
  const auto launch_producer = [&](auto row_count, auto deploy_only) {
    if (scalar_type == torch::kFloat16) {
      launch_producer_fp16(row_count, deploy_only);
    } else {
      launch_producer_fp32(row_count, deploy_only);
    }
  };
  const bool deploy_only = !emit_dense && !emit_fine && !build_coarse;
  if (deploy_only) {
    switch (deploy_rows_per_block()) {
      case 4:
        launch_producer(
            std::integral_constant<int, 4>{},
            std::integral_constant<bool, true>{});
        break;
      case 8:
        launch_producer(
            std::integral_constant<int, 8>{},
            std::integral_constant<bool, true>{});
        break;
      default:
        launch_producer(
            std::integral_constant<int, 16>{},
            std::integral_constant<bool, true>{});
        break;
    }
  } else {
    launch_producer(
        std::integral_constant<int, 16>{},
        std::integral_constant<bool, false>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (build_coarse) {
    constexpr int compact_threads = 128;
    const int compact_blocks =
        (coarse_row_tiles + compact_threads - 1) / compact_threads;
    compact_coarse_tiles_kernel<<<compact_blocks, compact_threads, 0, stream>>>(
        fine_flags.data_ptr<uint8_t>(), coarse_flags.data_ptr<uint8_t>(),
        tile_list.data_ptr<int>(), tile_count.data_ptr<int>(), coarse_row_tiles,
        coarse_k_tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void dyht_endpoint_residual_mean_stbif_step_cuda(
    torch::Tensor residual, torch::Tensor branch,
    torch::Tensor scale_over_threshold, torch::Tensor endpoint_bias,
    torch::Tensor cumulative_input, torch::Tensor tracer,
    torch::Tensor spike, double threshold, int64_t qmin, int64_t qmax,
    bool initialize_state) {
  check_cuda_floating(residual, "residual");
  check_cuda_floating(branch, "branch");
  check_cuda_floating(scale_over_threshold, "scale_over_threshold");
  check_cuda_floating(endpoint_bias, "endpoint_bias");
  check_cuda_floating(cumulative_input, "cumulative_input");
  check_cuda_floating(spike, "spike");
  check_cuda_dtype(tracer, torch::kInt8, "tracer");
  TORCH_CHECK(residual.scalar_type() == torch::kFloat16,
              "S7.3 residual-mean endpoint requires FP16 tensors");
  TORCH_CHECK(branch.scalar_type() == torch::kFloat16 &&
                  scale_over_threshold.scalar_type() == torch::kFloat16 &&
                  endpoint_bias.scalar_type() == torch::kFloat16 &&
                  cumulative_input.scalar_type() == torch::kFloat16 &&
                  spike.scalar_type() == torch::kFloat16,
              "all S7.3 floating tensors must be FP16");
  TORCH_CHECK(residual.dim() == 3 && residual.size(1) > 1 &&
                  residual.size(2) > 0,
              "residual must have shape [B,N,C] with N > 1");
  TORCH_CHECK(branch.sizes() == residual.sizes(),
              "branch must match residual shape");
  const int64_t outputs = residual.size(0) * residual.size(2);
  TORCH_CHECK(cumulative_input.numel() == outputs &&
                  tracer.numel() == outputs && spike.numel() == outputs,
              "S7.3 recurrent state and spike must contain B*C elements");
  TORCH_CHECK(scale_over_threshold.numel() == residual.size(2) &&
                  endpoint_bias.numel() == residual.size(2),
              "S7.3 endpoint parameters must contain C elements");
  TORCH_CHECK(std::isfinite(threshold) && threshold > 0.0,
              "threshold must be finite and positive");
  TORCH_CHECK(qmin <= 0 && qmax >= 0 && qmin <= qmax &&
                  qmin >= -128 && qmax <= 127,
              "qmin/qmax must straddle zero and fit int8");
  const auto device = residual.device();
  for (const auto& tensor :
       {branch, scale_over_threshold, endpoint_bias, cumulative_input,
        tracer, spike}) {
    TORCH_CHECK(tensor.device() == device,
                "all S7.3 endpoint tensors must share one CUDA device");
  }
  TORCH_CHECK(outputs <= std::numeric_limits<int>::max() &&
                  residual.size(0) <= std::numeric_limits<int>::max() &&
                  residual.size(1) <= std::numeric_limits<int>::max() &&
                  residual.size(2) <= std::numeric_limits<int>::max(),
              "S7.3 endpoint dimensions exceed the kernel range");

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(residual.get_device());
  constexpr int threads = 256;
  const int blocks = (static_cast<int>(outputs) + threads - 1) / threads;
  dyht_endpoint_residual_mean_stbif_kernel_fp16<<<
      blocks, threads, 0, stream>>>(
      reinterpret_cast<const __half*>(residual.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(branch.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(
          scale_over_threshold.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(endpoint_bias.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(cumulative_input.data_ptr<at::Half>()),
      tracer.data_ptr<int8_t>(),
      reinterpret_cast<__half*>(spike.data_ptr<at::Half>()),
      static_cast<int>(residual.size(0)),
      static_cast<int>(residual.size(1)),
      static_cast<int>(residual.size(2)), static_cast<float>(threshold),
      static_cast<int>(qmin), static_cast<int>(qmax), initialize_state);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
