#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace {

namespace wmma = nvcuda::wmma;
using s4 = wmma::experimental::precision::s4;

constexpr int kM = 8;
constexpr int kN = 8;
constexpr int kK = 32;
constexpr int kWarpsPerCTA = 4;
constexpr int kThreads = 32 * kWarpsPerCTA;
constexpr int kAttentionTokens224 = 197;
constexpr int kAttentionRowsPadded224 = 200;
constexpr int kAttentionKPadded224 = 224;
constexpr int kAttentionTokens640 = 1601;
constexpr int kAttentionRowsPadded640 = 1608;
constexpr int kAttentionKPadded640 = 1632;
constexpr int kAttentionTokens720p = 3061;
constexpr int kAttentionRowsPadded720p = 3064;
constexpr int kAttentionKPadded720p = 3072;
constexpr int kAttentionHeads = 12;
constexpr int kAttentionDim = 64;
constexpr int kAttentionChannels =
    kAttentionHeads * kAttentionDim;
constexpr int kAttentionWarps = 8;
constexpr int kAttentionThreads = 32 * kAttentionWarps;
constexpr int kAttentionQKDotMax =
    kAttentionDim * 2 * 2;

inline int64_t round_up(int64_t value, int64_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

void check_cuda_contiguous(const torch::Tensor& tensor,
                           c10::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an invalid dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

template <typename Input>
__device__ __forceinline__ float load_input_as_float(
    const Input* input, int64_t index);

template <>
__device__ __forceinline__ float load_input_as_float<float>(
    const float* input, int64_t index) {
  return input[index];
}

template <>
__device__ __forceinline__ float load_input_as_float<__half>(
    const __half* input, int64_t index) {
  return __half2float(input[index]);
}

template <typename Input>
__device__ __forceinline__ float apply_dyht(
    Input value, Input alpha, Input beta, Input gamma);

__device__ __forceinline__ __half hmul_rn_no_contract(
    __half lhs, __half rhs) {
  unsigned short result;
  const unsigned short lhs_bits = __half_as_ushort(lhs);
  const unsigned short rhs_bits = __half_as_ushort(rhs);
  asm volatile(
      "mul.rn.f16 %0, %1, %2;"
      : "=h"(result)
      : "h"(lhs_bits), "h"(rhs_bits));
  return __ushort_as_half(result);
}

__device__ __forceinline__ __half hadd_rn_no_contract(
    __half lhs, __half rhs) {
  unsigned short result;
  const unsigned short lhs_bits = __half_as_ushort(lhs);
  const unsigned short rhs_bits = __half_as_ushort(rhs);
  asm volatile(
      "add.rn.f16 %0, %1, %2;"
      : "=h"(result)
      : "h"(lhs_bits), "h"(rhs_bits));
  return __ushort_as_half(result);
}

template <typename Input>
__device__ __forceinline__ int quantize_to_int(
    float value, float scale, const Input* thresholds,
    int threshold_count, int qmin);

template <>
__device__ __forceinline__ int quantize_to_int<float>(
    float value, float scale, const float*, int, int) {
  return (int)floorf(value / scale + 0.5f);
}

template <>
__device__ __forceinline__ int quantize_to_int<__half>(
    float value, float, const __half* thresholds,
    int threshold_count, int qmin) {
  // The thresholds are derived exhaustively over all finite FP16 values
  // from Quan.forward. Comparisons are therefore exact but avoid division
  // and floor in the deployment hot path.
  const __half half_value = __float2half_rn(value);
  int code = qmin;
  if (threshold_count == 2) {
    code += __hge(half_value, thresholds[0]);
    code += __hge(half_value, thresholds[1]);
  } else if (threshold_count == 4) {
    code += __hge(half_value, thresholds[0]);
    code += __hge(half_value, thresholds[1]);
    code += __hge(half_value, thresholds[2]);
    code += __hge(half_value, thresholds[3]);
  } else {
    for (int index = 0; index < threshold_count; ++index) {
      code += __hge(half_value, thresholds[index]);
    }
  }
  return code;
}

template <>
__device__ __forceinline__ float apply_dyht<float>(
    float value, float alpha, float beta, float gamma) {
  return fminf(
             1.0f,
             fmaxf(-1.0f, __fadd_rn(__fmul_rn(alpha, value), beta))) *
         gamma;
}

template <>
__device__ __forceinline__ float apply_dyht<__half>(
    __half value, __half alpha, __half beta, __half gamma) {
  // Match the unfused blanket-FP16 graph's dtype boundaries: mul, add,
  // clamp, and the final gamma multiply each produce an FP16 value.
  const __half affine =
      hadd_rn_no_contract(hmul_rn_no_contract(alpha, value), beta);
  const float clamped =
      fminf(1.0f, fmaxf(-1.0f, __half2float(affine)));
  return __half2float(
      hmul_rn_no_contract(__float2half_rn(clamped), gamma));
}

template <typename Output>
__device__ __forceinline__ void store_output_from_float(
    Output* output, const Output* residual, int64_t index, float value);

template <>
__device__ __forceinline__ void store_output_from_float<float>(
    float* output, const float* residual, int64_t index, float value) {
  output[index] =
      residual == nullptr ? value : __fadd_rn(value, residual[index]);
}

template <>
__device__ __forceinline__ void store_output_from_float<__half>(
    __half* output, const __half* residual, int64_t index, float value) {
  const __half rounded = __float2half_rn(value);
  output[index] =
      residual == nullptr ? rounded : __hadd(rounded, residual[index]);
}

template <typename Input>
__device__ __forceinline__ uint8_t quantize_pack_pair(
    const Input* __restrict__ input, int row, int byte_col,
    int features, float scale,
    int qmin, int qmax, int transform_mode,
    const Input* __restrict__ dyht_alpha,
    const Input* __restrict__ dyht_beta,
    const Input* __restrict__ dyht_gamma,
    const Input* __restrict__ quant_thresholds,
    int threshold_count) {
  const int col0 = byte_col << 1;
  const int64_t base = (int64_t)row * features + col0;
  float x0 = load_input_as_float(input, base);
  float x1 = load_input_as_float(input, base + 1);
  if (transform_mode == 1) {
    x0 = apply_dyht(
        input[base], dyht_alpha[col0], dyht_beta[col0],
        dyht_gamma[0]);
    x1 = apply_dyht(
        input[base + 1], dyht_alpha[col0 + 1],
        dyht_beta[col0 + 1], dyht_gamma[0]);
  } else if (transform_mode == 2) {
    x0 = fmaxf(x0, 0.0f);
    x1 = fmaxf(x1, 0.0f);
  }
  int code0 = quantize_to_int<Input>(
      x0, scale, quant_thresholds, threshold_count, qmin);
  int code1 = quantize_to_int<Input>(
      x1, scale, quant_thresholds, threshold_count, qmin);
  code0 = max(qmin, min(qmax, code0));
  code1 = max(qmin, min(qmax, code1));
  return (uint8_t)((code0 & 0xf) | ((code1 & 0xf) << 4));
}

template <typename Input>
__global__ void quantize_pack_s4_kernel(
    const Input* __restrict__ input, uint8_t* __restrict__ packed,
    int rows, int padded_rows, int features, float scale,
    int qmin, int qmax, int transform_mode,
    const Input* __restrict__ dyht_alpha,
    const Input* __restrict__ dyht_beta,
    const Input* __restrict__ dyht_gamma,
    const Input* __restrict__ quant_thresholds,
    int threshold_count) {
  const int packed_features = features >> 1;
  const int64_t elements = (int64_t)padded_rows * packed_features;
  for (int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += (int64_t)blockDim.x * gridDim.x) {
    const int row = (int)(index / packed_features);
    const int byte_col = (int)(index - (int64_t)row * packed_features);
    uint8_t packed_value = 0;
    if (row < rows) {
      packed_value = quantize_pack_pair(
          input, row, byte_col, features, scale, qmin, qmax,
          transform_mode, dyht_alpha, dyht_beta, dyht_gamma,
          quant_thresholds, threshold_count);
    }
    packed[index] = packed_value;
  }
}

// Packs the three dynamic Q/K/V operands once. Q and K use
// [head,token,dim] row-major layout; V is transposed to
// [head,dim,padded-token] so it can be consumed as the B operand of AV.
template <int AttentionTokens, int AttentionRowsPadded,
          int AttentionKPadded>
__global__ void qann_pack_qkv_s4_fp16_kernel(
    const __half* __restrict__ qkv,
    const __half* __restrict__ q_thresholds,
    const __half* __restrict__ k_thresholds,
    const __half* __restrict__ v_thresholds,
    uint8_t* __restrict__ packed_q,
    uint8_t* __restrict__ packed_k,
    uint8_t* __restrict__ packed_v) {
  constexpr int qk_bytes_per_head =
      AttentionRowsPadded * kAttentionDim / 2;
  constexpr int v_bytes_per_head =
      kAttentionDim * AttentionKPadded / 2;
  constexpr int qk_elements =
      kAttentionHeads * qk_bytes_per_head;
  constexpr int v_elements =
      kAttentionHeads * v_bytes_per_head;
  constexpr int total_elements = 2 * qk_elements + v_elements;
  for (int index = (int)blockIdx.x * blockDim.x + threadIdx.x;
       index < total_elements;
       index += blockDim.x * gridDim.x) {
    if (index < 2 * qk_elements) {
      const bool is_k = index >= qk_elements;
      const int local_index =
          is_k ? index - qk_elements : index;
      const int head = local_index / qk_bytes_per_head;
      const int head_offset =
          local_index - head * qk_bytes_per_head;
      const int token = head_offset / (kAttentionDim / 2);
      const int byte_dim =
          head_offset - token * (kAttentionDim / 2);
      uint8_t value = 0;
      if (token < AttentionTokens) {
        const int dim0 = byte_dim * 2;
        const int qkv_plane = is_k ? 1 : 0;
        const int64_t base =
            ((int64_t)token * 3 * kAttentionChannels +
             (qkv_plane * kAttentionHeads + head) *
                 kAttentionDim +
             dim0);
        const __half* thresholds =
            is_k ? k_thresholds : q_thresholds;
        int code0 = quantize_to_int<__half>(
            __half2float(qkv[base]), 1.0f, thresholds, 4, -2);
        int code1 = quantize_to_int<__half>(
            __half2float(qkv[base + 1]), 1.0f, thresholds, 4, -2);
        code0 = max(-2, min(2, code0));
        code1 = max(-2, min(2, code1));
        value = (uint8_t)(
            (code0 & 0xf) | ((code1 & 0xf) << 4));
      }
      (is_k ? packed_k : packed_q)[local_index] = value;
    } else {
      const int local_index = index - 2 * qk_elements;
      const int head = local_index / v_bytes_per_head;
      const int head_offset =
          local_index - head * v_bytes_per_head;
      const int dim = head_offset / (AttentionKPadded / 2);
      const int byte_token =
          head_offset - dim * (AttentionKPadded / 2);
      const int token0 = byte_token * 2;
      uint8_t value = 0;
      if (token0 < AttentionTokens) {
        const int64_t base0 =
            ((int64_t)token0 * 3 * kAttentionChannels +
             (2 * kAttentionHeads + head) * kAttentionDim + dim);
        int code0 = quantize_to_int<__half>(
            __half2float(qkv[base0]), 1.0f, v_thresholds, 4, -2);
        code0 = max(-2, min(2, code0));
        int code1 = 0;
        if (token0 + 1 < AttentionTokens) {
          const int64_t base1 =
              ((int64_t)(token0 + 1) * 3 * kAttentionChannels +
               (2 * kAttentionHeads + head) * kAttentionDim + dim);
          code1 = quantize_to_int<__half>(
              __half2float(qkv[base1]), 1.0f, v_thresholds, 4, -2);
          code1 = max(-2, min(2, code1));
        }
        value = (uint8_t)(
            (code0 & 0xf) | ((code1 & 0xf) << 4));
      }
      packed_v[local_index] = value;
    }
  }
}

// Fixed ViT-B attention on standard signed-s4 Tensor Cores. The checkpoint
// Q/K/V and attention code ranges fit in signed INT4; they are not bit-serial
// operands. Eight warps cooperate on one M8 query-row tile. Lookup tables
// preserve the checkpoint's exact FP16 rescale/round/requantize contract.
template <int AttentionTokens, int AttentionRowsPadded,
          int AttentionKPadded>
__global__ __launch_bounds__(kAttentionThreads)
void qann_int4_attention_fused_fp16_kernel(
    const uint8_t* __restrict__ packed_q,
    const uint8_t* __restrict__ packed_k,
    const uint8_t* __restrict__ packed_v,
    const int8_t* __restrict__ attention_code_table,
    const __half* __restrict__ av_value_table,
    const int8_t* __restrict__ av_code_table,
    __half* __restrict__ output,
    uint8_t* __restrict__ projection_packed,
    bool write_projection_packed) {
  constexpr int attention_row_bytes = AttentionKPadded / 2;
  constexpr int qk_bytes_per_head =
      AttentionRowsPadded * kAttentionDim / 2;
  constexpr int v_bytes_per_head =
      kAttentionDim * attention_row_bytes;
  __shared__ __align__(32)
      uint8_t attention[kM * attention_row_bytes];
  __shared__ int32_t accumulator_tiles[
      kAttentionWarps * kM * kN];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (int)blockIdx.y * kM;
  const int head = (int)blockIdx.z;
  const uint8_t* q_head =
      packed_q + (int64_t)head * qk_bytes_per_head;
  const uint8_t* k_head =
      packed_k + (int64_t)head * qk_bytes_per_head;
  const uint8_t* v_head =
      packed_v + (int64_t)head * v_bytes_per_head;

  for (int token_tile = warp;
       token_tile < AttentionKPadded / kN;
       token_tile += kAttentionWarps) {
    const int col0 = token_tile * kN;
    wmma::fragment<wmma::accumulator, kM, kN, kK, int> accumulator;
    wmma::fill_fragment(accumulator, 0);
    for (int k0 = 0; k0 < kAttentionDim; k0 += kK) {
      wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                     wmma::row_major>
          q_fragment;
      wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                     wmma::col_major>
          k_fragment;
      const int64_t q_element =
          (int64_t)row0 * kAttentionDim + k0;
      const int64_t k_element =
          (int64_t)col0 * kAttentionDim + k0;
      wmma::load_matrix_sync(
          q_fragment, q_head + (q_element >> 1),
          kAttentionDim);
      wmma::load_matrix_sync(
          k_fragment, k_head + (k_element >> 1),
          kAttentionDim);
      wmma::mma_sync(
          accumulator, q_fragment, k_fragment, accumulator);
    }
    int32_t* tile =
        accumulator_tiles + warp * kM * kN;
    wmma::store_matrix_sync(
        tile, accumulator, kN, wmma::mem_row_major);
    __syncwarp();
    const int local_row = lane >> 2;
    const int pair = lane & 3;
    const int item0 = local_row * kN + pair * 2;
    const int item1 = item0 + 1;
    const int token0 = col0 + pair * 2;
    uint8_t packed_codes = 0;
    if (row0 + local_row < AttentionTokens &&
        token0 < AttentionTokens) {
      const int dot0 = max(
          -kAttentionQKDotMax,
          min(kAttentionQKDotMax, tile[item0]));
      const int code0 =
          (int)attention_code_table[
              dot0 + kAttentionQKDotMax];
      int code1 = 0;
      if (token0 + 1 < AttentionTokens) {
        const int dot1 = max(
            -kAttentionQKDotMax,
            min(kAttentionQKDotMax, tile[item1]));
        code1 =
            (int)attention_code_table[
                dot1 + kAttentionQKDotMax];
      }
      packed_codes =
          (uint8_t)((code0 & 0xf) | ((code1 & 0xf) << 4));
    }
    attention[
        local_row * attention_row_bytes + (token0 >> 1)] =
        packed_codes;
  }
  __syncthreads();

  const int feature0 = warp * kN;
  wmma::fragment<wmma::accumulator, kM, kN, kK, int> av_accumulator;
  wmma::fill_fragment(av_accumulator, 0);
  for (int k0 = 0; k0 < AttentionKPadded; k0 += kK) {
    wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                   wmma::row_major>
        attention_fragment;
    wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                   wmma::col_major>
        v_fragment;
    const int64_t attention_element = k0;
    const int64_t v_element =
        (int64_t)feature0 * AttentionKPadded + k0;
    wmma::load_matrix_sync(
        attention_fragment,
        attention + (attention_element >> 1),
        AttentionKPadded);
    wmma::load_matrix_sync(
        v_fragment, v_head + (v_element >> 1),
        AttentionKPadded);
    wmma::mma_sync(
        av_accumulator, attention_fragment, v_fragment,
        av_accumulator);
  }
  int32_t* av_tile =
      accumulator_tiles + warp * kM * kN;
  wmma::store_matrix_sync(
      av_tile, av_accumulator, kN, wmma::mem_row_major);
  __syncwarp();
  const int local_row = lane >> 2;
  const int pair = lane & 3;
  const int item0 = local_row * kN + pair * 2;
  const int item1 = item0 + 1;
  const int row = row0 + local_row;
  const int feature = feature0 + pair * 2;
  const int channel = head * kAttentionDim + feature;
  const int64_t projection_index =
      (int64_t)row * (kAttentionChannels / 2) + (channel >> 1);
  if (row < AttentionTokens) {
    constexpr int attention_av_dot_max = AttentionTokens * 2 * 2;
    const int dot0 = max(
        -attention_av_dot_max,
        min(attention_av_dot_max, av_tile[item0]));
    const int dot1 = max(
        -attention_av_dot_max,
        min(attention_av_dot_max, av_tile[item1]));
    const int table0 = dot0 + attention_av_dot_max;
    const int table1 = dot1 + attention_av_dot_max;
    const int64_t output0 =
        (int64_t)row * kAttentionChannels + channel;
    output[output0] = av_value_table[table0];
    output[output0 + 1] = av_value_table[table1];
    const int code0 = (int)av_code_table[table0];
    const int code1 = (int)av_code_table[table1];
    if (write_projection_packed) {
      projection_packed[projection_index] =
          (uint8_t)((code0 & 0xf) | ((code1 & 0xf) << 4));
    }
  } else if (write_projection_packed) {
    projection_packed[projection_index] = 0;
  }
}

template <typename Output>
__global__ __launch_bounds__(kThreads) void w4a4_linear_kernel(
    const uint8_t* __restrict__ packed_activation,
    const uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    const Output* __restrict__ residual, Output* __restrict__ output,
    int rows, int padded_rows, int out_features, int in_features,
    float activation_scale, bool has_bias) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (int)blockIdx.y * kM;
  const int col0 =
      ((int)blockIdx.x * kWarpsPerCTA + warp) * kN;
  if (col0 >= out_features) return;

  wmma::fragment<wmma::accumulator, kM, kN, kK, int> accumulator;
  wmma::fill_fragment(accumulator, 0);
  for (int k0 = 0; k0 < in_features; k0 += kK) {
    wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                   wmma::row_major>
        activation_fragment;
    wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                   wmma::col_major>
        weight_fragment;
    const int64_t activation_element =
        (int64_t)row0 * in_features + k0;
    const int64_t weight_element =
        (int64_t)col0 * in_features + k0;
    wmma::load_matrix_sync(
        activation_fragment,
        packed_activation + (activation_element >> 1), in_features);
    wmma::load_matrix_sync(
        weight_fragment, packed_weight + (weight_element >> 1),
        in_features);
    wmma::mma_sync(
        accumulator, activation_fragment, weight_fragment, accumulator);
  }

  __shared__ int32_t accumulator_tiles[
      kWarpsPerCTA * kM * kN];
  int32_t* tile = accumulator_tiles + warp * kM * kN;
  wmma::store_matrix_sync(
      tile, accumulator, kN, wmma::mem_row_major);
  __syncwarp();
  for (int item = lane; item < kM * kN; item += 32) {
    const int row = row0 + item / kN;
    const int col = col0 + item % kN;
    if (row < rows && col < out_features) {
      const float integer_value = __int2float_rn(tile[item]);
      const float dequantized =
          __fmul_rn(
              __fmul_rn(integer_value, activation_scale),
              weight_scale[col]);
      const float value =
          has_bias ? __fadd_rn(dequantized, bias[col]) : dequantized;
      store_output_from_float(
          output, residual, (int64_t)row * out_features + col, value);
    }
  }
}

// FP16 producer/consumer pipeline. The current GEMM consumes an already
// packed activation and can emit the next Linear's exact FP16-Quan codes
// directly from its epilogue. This removes the next standalone pack kernel
// without repeating quantization across output-column CTAs.
__global__ __launch_bounds__(kThreads)
void w4a4_linear_pipeline_fp16_kernel(
    const uint8_t* __restrict__ packed_activation,
    const uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ output,
    uint8_t* __restrict__ next_packed_activation,
    const __half* __restrict__ next_dyht_alpha,
    const __half* __restrict__ next_dyht_beta,
    const __half* __restrict__ next_dyht_gamma,
    const __half* __restrict__ next_quant_thresholds,
    int rows, int padded_rows, int out_features, int in_features,
    float activation_scale, bool has_bias,
    float next_activation_scale, int next_qmin, int next_qmax,
    int next_transform_mode, int next_threshold_count) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (int)blockIdx.y * kM;
  const int col0 =
      ((int)blockIdx.x * kWarpsPerCTA + warp) * kN;
  if (col0 >= out_features) return;

  wmma::fragment<wmma::accumulator, kM, kN, kK, int> accumulator;
  wmma::fill_fragment(accumulator, 0);
  for (int k0 = 0; k0 < in_features; k0 += kK) {
    wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                   wmma::row_major>
        activation_fragment;
    wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                   wmma::col_major>
        weight_fragment;
    const int64_t activation_element =
        (int64_t)row0 * in_features + k0;
    const int64_t weight_element =
        (int64_t)col0 * in_features + k0;
    wmma::load_matrix_sync(
        activation_fragment,
        packed_activation + (activation_element >> 1), in_features);
    wmma::load_matrix_sync(
        weight_fragment, packed_weight + (weight_element >> 1),
        in_features);
    wmma::mma_sync(
        accumulator, activation_fragment, weight_fragment, accumulator);
  }

  __shared__ int32_t accumulator_tiles[
      kWarpsPerCTA * kM * kN];
  int32_t* tile = accumulator_tiles + warp * kM * kN;
  wmma::store_matrix_sync(
      tile, accumulator, kN, wmma::mem_row_major);
  __syncwarp();

  // One lane owns one adjacent output pair. It stores both FP16 values and,
  // when requested, immediately applies the next DyHT/ReLU+Quan contract.
  const int local_row = lane >> 2;
  const int pair_in_row = lane & 3;
  const int item0 = local_row * kN + pair_in_row * 2;
  const int item1 = item0 + 1;
  const int row = row0 + local_row;
  const int col = col0 + pair_in_row * 2;
  if (row < rows && col + 1 < out_features) {
    const int64_t output0 = (int64_t)row * out_features + col;
    const int64_t output1 = output0 + 1;
    float value0 =
        __fmul_rn(
            __fmul_rn(
                __int2float_rn(tile[item0]), activation_scale),
            weight_scale[col]);
    float value1 =
        __fmul_rn(
            __fmul_rn(
                __int2float_rn(tile[item1]), activation_scale),
            weight_scale[col + 1]);
    if (has_bias) {
      value0 = __fadd_rn(value0, bias[col]);
      value1 = __fadd_rn(value1, bias[col + 1]);
    }
    store_output_from_float(output, residual, output0, value0);
    store_output_from_float(output, residual, output1, value1);
    if (next_packed_activation != nullptr) {
      next_packed_activation[
          (int64_t)row * (out_features >> 1) + (col >> 1)] =
          quantize_pack_pair(
              output, row, col >> 1, out_features,
              next_activation_scale, next_qmin, next_qmax,
              next_transform_mode, next_dyht_alpha, next_dyht_beta,
              next_dyht_gamma, next_quant_thresholds,
              next_threshold_count);
    }
  } else if (
      next_packed_activation != nullptr && row < padded_rows &&
      col + 1 < out_features) {
    next_packed_activation[
        (int64_t)row * (out_features >> 1) + (col >> 1)] = 0;
  }
}

constexpr int kP2M = 32;
constexpr int kP2N = 64;
constexpr int kP2K = 768;
constexpr int kP5FC2K = 3072;
constexpr int kP2Warps = 8;
constexpr int kP2Threads = kP2Warps * 32;
constexpr int kP2NFragmentsPerWarp = 4;
constexpr int kP2PackedK = kP2K / 2;
constexpr int kP2ActivationBytes = kP2M * kP2PackedK;
constexpr int kP2WeightBytes = kP2N * kP2PackedK;
constexpr int kP2AccumulatorElements = kP2M * kP2N;
constexpr int kP2SharedBytes =
    kP2ActivationBytes + kP2WeightBytes +
    kP2AccumulatorElements * sizeof(int32_t);

// P3 keeps P2's M32xN64 CTA ownership, but streams K in K128 stages. Each
// stage is stored as four standard K32 WMMA tiles so the hot load has a fixed
// ldm=32 instead of walking the full K=768 leading dimension. The P3 modes are
// cumulative: 2=tile-major shared layout, 3=register prefetch, 4=fixed-shape
// index specialization, and 5=two shared stages (the final P3 candidate).
constexpr int kP3KStage = 128;
constexpr int kP3VectorBytes = sizeof(uint4);
constexpr int kP5ProjectionKStage = 256;

template <int kStageK>
struct P35StageTraits {
  static_assert(kStageK % kK == 0,
                "P3/P5 K stage must contain complete WMMA K tiles");
  static constexpr int kSubtiles = kStageK / kK;
  static constexpr int kVectorsPerRow =
      (kStageK / 2) / kP3VectorBytes;
  static constexpr int kActivationVectors =
      kP2M * kVectorsPerRow;
  static constexpr int kWeightVectors =
      kP2N * kVectorsPerRow;
  static constexpr int kStageVectors =
      kActivationVectors + kWeightVectors;
  static constexpr int kRegisterSlots =
      (kStageVectors + kP2Threads - 1) / kP2Threads;
  static constexpr int kActivationStageBytes =
      kActivationVectors * kP3VectorBytes;
  static constexpr int kStageBytes =
      kStageVectors * kP3VectorBytes;
  static constexpr int kAccumulatorBytes =
      kP2AccumulatorElements * sizeof(int32_t);
  static constexpr int kSingleBufferSharedBytes =
      kStageBytes + kAccumulatorBytes;
  static constexpr int kDoubleBufferSharedBytes =
      2 * kStageBytes + kAccumulatorBytes;
};

template <int kStageK>
struct P3StageRegisters {
  uint4 values[P35StageTraits<kStageK>::kRegisterSlots];
};

template <int kInputK, int kStageK, bool kOptimizeIndices>
__device__ __forceinline__ P3StageRegisters<kStageK> p3_prefetch_stage(
    const uint8_t* __restrict__ packed_activation,
    const uint8_t* __restrict__ packed_weight,
    int cta_row, int cta_col, int padded_rows, int stage) {
  using Traits = P35StageTraits<kStageK>;
  static_assert(kInputK % kStageK == 0,
                "P3/P5 input K must be divisible by the K stage");
  constexpr int kPackedInputK = kInputK / 2;
  P3StageRegisters<kStageK> registers;
  const int tid = (int)threadIdx.x;
#pragma unroll
  for (int slot = 0; slot < Traits::kRegisterSlots; ++slot) {
    const int vector = tid + slot * kP2Threads;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (vector < Traits::kStageVectors) {
      if (vector < Traits::kActivationVectors) {
        const int local_row = vector / Traits::kVectorsPerRow;
        const int k_vector = kOptimizeIndices
                                 ? vector & (Traits::kVectorsPerRow - 1)
                                 : vector - local_row * Traits::kVectorsPerRow;
        const int row = cta_row + local_row;
        if (row < padded_rows) {
          const int stage_byte = stage * (kStageK / 2);
          const int vector_byte = k_vector * kP3VectorBytes;
          const uint8_t* source =
              kOptimizeIndices
                  ? packed_activation + (int64_t)cta_row * kPackedInputK +
                        local_row * kPackedInputK + stage_byte + vector_byte
                  : packed_activation + (int64_t)row * kPackedInputK +
                        stage_byte + vector_byte;
          value = *reinterpret_cast<const uint4*>(source);
        }
      } else {
        const int weight_vector =
            vector - Traits::kActivationVectors;
        const int local_col =
            weight_vector / Traits::kVectorsPerRow;
        const int k_vector =
            kOptimizeIndices
                ? weight_vector & (Traits::kVectorsPerRow - 1)
                : weight_vector - local_col * Traits::kVectorsPerRow;
        const int stage_byte = stage * (kStageK / 2);
        const int vector_byte = k_vector * kP3VectorBytes;
        const uint8_t* source =
            kOptimizeIndices
                ? packed_weight + (int64_t)cta_col * kPackedInputK +
                      local_col * kPackedInputK + stage_byte + vector_byte
                : packed_weight +
                      (int64_t)(cta_col + local_col) * kPackedInputK +
                      stage_byte + vector_byte;
        value = *reinterpret_cast<const uint4*>(source);
      }
    }
    registers.values[slot] = value;
  }
  return registers;
}

// Convert the coalesced [row][K32] global ownership into the no-padding
// [K32][row] shared layout consumed by fixed-ldm WMMA loads.
template <int kStageK>
__device__ __forceinline__ void p3_store_stage(
    const P3StageRegisters<kStageK>& registers,
    uint8_t* shared_stage) {
  using Traits = P35StageTraits<kStageK>;
  const int tid = (int)threadIdx.x;
#pragma unroll
  for (int slot = 0; slot < Traits::kRegisterSlots; ++slot) {
    const int vector = tid + slot * kP2Threads;
    if (vector < Traits::kStageVectors) {
      int shared_vector;
      if (vector < Traits::kActivationVectors) {
        const int local_row = vector / Traits::kVectorsPerRow;
        const int k_subtile = vector & (Traits::kSubtiles - 1);
        shared_vector = k_subtile * kP2M + local_row;
      } else {
        const int weight_vector =
            vector - Traits::kActivationVectors;
        const int local_col =
            weight_vector / Traits::kVectorsPerRow;
        const int k_subtile = weight_vector & (Traits::kSubtiles - 1);
        shared_vector = Traits::kActivationVectors +
                        k_subtile * kP2N + local_col;
      }
      *reinterpret_cast<uint4*>(
          shared_stage + shared_vector * kP3VectorBytes) =
          registers.values[slot];
    }
  }
}

// P2 specializes the two K=768 high-N shapes (QKV and FC1). One CTA stages
// M32xK activation and N64xK weight tiles once, then eight warps reuse them
// for the complete M32xN64 output tile. The original P1 kernel loads the
// activation and weight fragments independently for every M8xN8 warp tile.
__global__ __launch_bounds__(kP2Threads, 2)
void w4a4_linear_p2_m32n64_fp16_kernel(
    const uint8_t* __restrict__ packed_activation,
    const uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ output,
    uint8_t* __restrict__ next_packed_activation,
    const __half* __restrict__ next_dyht_alpha,
    const __half* __restrict__ next_dyht_beta,
    const __half* __restrict__ next_dyht_gamma,
    const __half* __restrict__ next_quant_thresholds,
    int rows, int padded_rows, int out_features,
    float activation_scale, bool has_bias,
    float next_activation_scale, int next_qmin, int next_qmax,
    int next_transform_mode, int next_threshold_count) {
  extern __shared__ __align__(16) uint8_t shared[];
  uint8_t* shared_activation = shared;
  uint8_t* shared_weight = shared + kP2ActivationBytes;
  int32_t* shared_accumulator = reinterpret_cast<int32_t*>(
      shared + kP2ActivationBytes + kP2WeightBytes);

  const int cta_row = (int)blockIdx.y * kP2M;
  const int cta_col = (int)blockIdx.x * kP2N;

  // All source rows are 16-byte aligned because K/2=384.
  for (int byte = threadIdx.x * 16; byte < kP2ActivationBytes;
       byte += blockDim.x * 16) {
    const int local_row = byte / kP2PackedK;
    const int byte_col = byte - local_row * kP2PackedK;
    const int row = cta_row + local_row;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (row < padded_rows) {
      value = *reinterpret_cast<const uint4*>(
          packed_activation + (int64_t)row * kP2PackedK + byte_col);
    }
    *reinterpret_cast<uint4*>(shared_activation + byte) = value;
  }
  for (int byte = threadIdx.x * 16; byte < kP2WeightBytes;
       byte += blockDim.x * 16) {
    const int local_col = byte / kP2PackedK;
    const int byte_k = byte - local_col * kP2PackedK;
    const int col = cta_col + local_col;
    const uint4 value = *reinterpret_cast<const uint4*>(
        packed_weight + (int64_t)col * kP2PackedK + byte_k);
    *reinterpret_cast<uint4*>(shared_weight + byte) = value;
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int local_row0 = warp_m * kM;
  const int local_col0 = warp_n * (kP2N / 2);
  wmma::fragment<wmma::accumulator, kM, kN, kK, int>
      accumulators[kP2NFragmentsPerWarp];
#pragma unroll
  for (int fragment = 0; fragment < kP2NFragmentsPerWarp; ++fragment) {
    wmma::fill_fragment(accumulators[fragment], 0);
  }

  for (int k0 = 0; k0 < kP2K; k0 += kK) {
    wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                   wmma::row_major>
        activation_fragment;
    wmma::load_matrix_sync(
        activation_fragment,
        shared_activation +
            (((int64_t)local_row0 * kP2K + k0) >> 1),
        kP2K);
#pragma unroll
    for (int fragment = 0; fragment < kP2NFragmentsPerWarp; ++fragment) {
      wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                     wmma::col_major>
          weight_fragment;
      const int local_col = local_col0 + fragment * kN;
      wmma::load_matrix_sync(
          weight_fragment,
          shared_weight + (((int64_t)local_col * kP2K + k0) >> 1),
          kP2K);
      wmma::mma_sync(
          accumulators[fragment], activation_fragment, weight_fragment,
          accumulators[fragment]);
    }
  }

#pragma unroll
  for (int fragment = 0; fragment < kP2NFragmentsPerWarp; ++fragment) {
    const int local_col = local_col0 + fragment * kN;
    wmma::store_matrix_sync(
        shared_accumulator + local_row0 * kP2N + local_col,
        accumulators[fragment], kP2N, wmma::mem_row_major);
  }
  __syncthreads();

  for (int item = threadIdx.x; item < kP2AccumulatorElements;
       item += blockDim.x) {
    const int local_row = item / kP2N;
    const int local_col = item - local_row * kP2N;
    const int row = cta_row + local_row;
    const int col = cta_col + local_col;
    if (row < rows) {
      const int64_t output_index = (int64_t)row * out_features + col;
      float value = __fmul_rn(
          __fmul_rn(
              __int2float_rn(shared_accumulator[item]),
              activation_scale),
          weight_scale[col]);
      if (has_bias) value = __fadd_rn(value, bias[col]);
      store_output_from_float(output, residual, output_index, value);
    }
  }

  if (next_packed_activation == nullptr) return;
  // Preserve P1's exact FP16 boundary: finish the output stores before the
  // existing checkpoint quantizer reloads and packs adjacent output pairs.
  __syncthreads();
  constexpr int kPairsPerTile = kP2AccumulatorElements / 2;
  for (int pair = threadIdx.x; pair < kPairsPerTile;
       pair += blockDim.x) {
    const int local_row = pair / (kP2N / 2);
    const int local_pair = pair - local_row * (kP2N / 2);
    const int row = cta_row + local_row;
    const int col = cta_col + local_pair * 2;
    if (row < padded_rows) {
      next_packed_activation[
          (int64_t)row * (out_features / 2) + (col >> 1)] =
          row < rows
              ? quantize_pack_pair(
                    output, row, col >> 1, out_features,
                    next_activation_scale, next_qmin, next_qmax,
                    next_transform_mode, next_dyht_alpha, next_dyht_beta,
                    next_dyht_gamma, next_quant_thresholds,
                    next_threshold_count)
              : 0;
    }
  }
}

template <int kInputK, int kStageK, bool kPrefetchRegisters,
          bool kOptimizeIndices, bool kDoubleBuffer>
__global__ __launch_bounds__(kP2Threads, 2)
void w4a4_linear_p3_m32n64_fp16_kernel(
    const uint8_t* __restrict__ packed_activation,
    const uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    const __half* __restrict__ residual,
    __half* __restrict__ output,
    uint8_t* __restrict__ next_packed_activation,
    const __half* __restrict__ next_dyht_alpha,
    const __half* __restrict__ next_dyht_beta,
    const __half* __restrict__ next_dyht_gamma,
    const __half* __restrict__ next_quant_thresholds,
    int rows, int padded_rows, int out_features,
    float activation_scale, bool has_bias,
    float next_activation_scale, int next_qmin, int next_qmax,
    int next_transform_mode, int next_threshold_count) {
  using Traits = P35StageTraits<kStageK>;
  static_assert(kInputK % kStageK == 0,
                "P3/P5 input K must be divisible by its K stage");
  extern __shared__ __align__(16) uint8_t shared[];
  constexpr int kSharedStages = kDoubleBuffer ? 2 : 1;
  int32_t* shared_accumulator = reinterpret_cast<int32_t*>(
      shared + kSharedStages * Traits::kStageBytes);

  const int cta_row = (int)blockIdx.y * kP2M;
  const int cta_col = (int)blockIdx.x * kP2N;
  const int warp = (int)threadIdx.x >> 5;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int local_row0 = warp_m * kM;
  const int local_col0 = warp_n * (kP2N / 2);

  wmma::fragment<wmma::accumulator, kM, kN, kK, int>
      accumulators[kP2NFragmentsPerWarp];
#pragma unroll
  for (int fragment = 0; fragment < kP2NFragmentsPerWarp; ++fragment) {
    wmma::fill_fragment(accumulators[fragment], 0);
  }

  // Prologue: all modes use 16-byte LDG/STS vectors. P3.3 and later keep the
  // following stage in these registers while Tensor Cores consume this one.
  const P3StageRegisters<kStageK> first_stage =
      p3_prefetch_stage<kInputK, kStageK, kOptimizeIndices>(
          packed_activation, packed_weight, cta_row, cta_col,
          padded_rows, 0);
  p3_store_stage<kStageK>(first_stage, shared);
  __syncthreads();

  constexpr int kStages = kInputK / kStageK;
#pragma unroll
  for (int stage = 0; stage < kStages; ++stage) {
    P3StageRegisters<kStageK> next_stage;
    if constexpr (kPrefetchRegisters) {
      if (stage + 1 < kStages) {
        next_stage =
            p3_prefetch_stage<kInputK, kStageK, kOptimizeIndices>(
            packed_activation, packed_weight, cta_row, cta_col,
            padded_rows, stage + 1);
      }
    }

    const int shared_buffer = kDoubleBuffer ? (stage & 1) : 0;
    const uint8_t* shared_stage =
        shared + shared_buffer * Traits::kStageBytes;
    const uint8_t* shared_activation = shared_stage;
    const uint8_t* shared_weight =
        shared_stage + Traits::kActivationStageBytes;

#pragma unroll
    for (int k_subtile = 0; k_subtile < Traits::kSubtiles;
         ++k_subtile) {
      wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                     wmma::row_major>
          activation_fragment;
      wmma::load_matrix_sync(
          activation_fragment,
          shared_activation +
              (k_subtile * kP2M + local_row0) * kP3VectorBytes,
          kK);
#pragma unroll
      for (int fragment = 0; fragment < kP2NFragmentsPerWarp; ++fragment) {
        wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                       wmma::col_major>
            weight_fragment;
        const int local_col = local_col0 + fragment * kN;
        wmma::load_matrix_sync(
            weight_fragment,
            shared_weight +
                (k_subtile * kP2N + local_col) * kP3VectorBytes,
            kK);
        wmma::mma_sync(
            accumulators[fragment], activation_fragment, weight_fragment,
            accumulators[fragment]);
      }
    }

    if (stage + 1 < kStages) {
      if constexpr (kDoubleBuffer) {
        if constexpr (!kPrefetchRegisters) {
          next_stage =
              p3_prefetch_stage<kInputK, kStageK, kOptimizeIndices>(
              packed_activation, packed_weight, cta_row, cta_col,
              padded_rows, stage + 1);
        }
        // The previous transition barrier proves the inactive buffer is no
        // longer read. This store can therefore overlap the current compute.
        p3_store_stage<kStageK>(
            next_stage,
            shared + ((stage + 1) & 1) * Traits::kStageBytes);
        __syncthreads();
      } else {
        // A single shared stage needs one barrier before overwrite and one
        // after refill. P3.5 removes the first with ping-pong ownership.
        __syncthreads();
        if constexpr (!kPrefetchRegisters) {
          next_stage =
              p3_prefetch_stage<kInputK, kStageK, kOptimizeIndices>(
              packed_activation, packed_weight, cta_row, cta_col,
              padded_rows, stage + 1);
        }
        p3_store_stage<kStageK>(next_stage, shared);
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int fragment = 0; fragment < kP2NFragmentsPerWarp; ++fragment) {
    const int local_col = local_col0 + fragment * kN;
    wmma::store_matrix_sync(
        shared_accumulator + local_row0 * kP2N + local_col,
        accumulators[fragment], kP2N, wmma::mem_row_major);
  }
  __syncthreads();

  if constexpr (kOptimizeIndices) {
    // Eight fixed rows per thread remove integer division/modulo and make each
    // half-warp own contiguous output channels.
    const int local_col = (int)threadIdx.x & (kP2N - 1);
    const int first_local_row = (int)threadIdx.x >> 6;
#pragma unroll
    for (int row_group = 0; row_group < kP2M / 4; ++row_group) {
      const int local_row = first_local_row + row_group * 4;
      const int row = cta_row + local_row;
      const int col = cta_col + local_col;
      if (row < rows) {
        const int item = local_row * kP2N + local_col;
        const int64_t output_index = (int64_t)row * out_features + col;
        float value = __fmul_rn(
            __fmul_rn(
                __int2float_rn(shared_accumulator[item]),
                activation_scale),
            weight_scale[col]);
        if (has_bias) value = __fadd_rn(value, bias[col]);
        store_output_from_float(output, residual, output_index, value);
      }
    }
  } else {
    for (int item = threadIdx.x; item < kP2AccumulatorElements;
         item += blockDim.x) {
      const int local_row = item / kP2N;
      const int local_col = item - local_row * kP2N;
      const int row = cta_row + local_row;
      const int col = cta_col + local_col;
      if (row < rows) {
        const int64_t output_index = (int64_t)row * out_features + col;
        float value = __fmul_rn(
            __fmul_rn(
                __int2float_rn(shared_accumulator[item]),
                activation_scale),
            weight_scale[col]);
        if (has_bias) value = __fadd_rn(value, bias[col]);
        store_output_from_float(output, residual, output_index, value);
      }
    }
  }

  if (next_packed_activation == nullptr) return;
  __syncthreads();
  if constexpr (kOptimizeIndices) {
    const int local_pair = (int)threadIdx.x & ((kP2N / 2) - 1);
    const int first_local_row = (int)threadIdx.x >> 5;
#pragma unroll
    for (int row_group = 0; row_group < kP2M / 8; ++row_group) {
      const int local_row = first_local_row + row_group * 8;
      const int row = cta_row + local_row;
      const int col = cta_col + local_pair * 2;
      if (row < padded_rows) {
        next_packed_activation[
            (int64_t)row * (out_features / 2) + (col >> 1)] =
            row < rows
                ? quantize_pack_pair(
                      output, row, col >> 1, out_features,
                      next_activation_scale, next_qmin, next_qmax,
                      next_transform_mode, next_dyht_alpha,
                      next_dyht_beta, next_dyht_gamma,
                      next_quant_thresholds, next_threshold_count)
                : 0;
      }
    }
  } else {
    constexpr int kPairsPerTile = kP2AccumulatorElements / 2;
    for (int pair = threadIdx.x; pair < kPairsPerTile;
         pair += blockDim.x) {
      const int local_row = pair / (kP2N / 2);
      const int local_pair = pair - local_row * (kP2N / 2);
      const int row = cta_row + local_row;
      const int col = cta_col + local_pair * 2;
      if (row < padded_rows) {
        next_packed_activation[
            (int64_t)row * (out_features / 2) + (col >> 1)] =
            row < rows
                ? quantize_pack_pair(
                      output, row, col >> 1, out_features,
                      next_activation_scale, next_qmin, next_qmax,
                      next_transform_mode, next_dyht_alpha,
                      next_dyht_beta, next_dyht_gamma,
                      next_quant_thresholds, next_threshold_count)
                : 0;
      }
    }
  }
}

struct P3LaunchParams {
  const uint8_t* packed_activation;
  const uint8_t* packed_weight;
  const float* weight_scale;
  const float* bias;
  const __half* residual;
  __half* output;
  uint8_t* next_packed_activation;
  const __half* next_dyht_alpha;
  const __half* next_dyht_beta;
  const __half* next_dyht_gamma;
  const __half* next_quant_thresholds;
  int rows;
  int padded_rows;
  int out_features;
  float activation_scale;
  bool has_bias;
  float next_activation_scale;
  int next_qmin;
  int next_qmax;
  int next_transform_mode;
  int next_threshold_count;
};

template <int kInputK, int kStageK, bool kPrefetchRegisters,
          bool kOptimizeIndices, bool kDoubleBuffer>
void launch_w4a4_linear_p3(
    dim3 grid, cudaStream_t stream, const P3LaunchParams& params) {
  using Traits = P35StageTraits<kStageK>;
  constexpr int kSharedBytes =
      kDoubleBuffer ? Traits::kDoubleBufferSharedBytes
                    : Traits::kSingleBufferSharedBytes;
  w4a4_linear_p3_m32n64_fp16_kernel<
      kInputK, kStageK, kPrefetchRegisters, kOptimizeIndices,
      kDoubleBuffer>
      <<<grid, kP2Threads, kSharedBytes, stream>>>(
          params.packed_activation, params.packed_weight,
          params.weight_scale, params.bias, params.residual,
          params.output, params.next_packed_activation,
          params.next_dyht_alpha, params.next_dyht_beta,
          params.next_dyht_gamma, params.next_quant_thresholds,
          params.rows, params.padded_rows, params.out_features,
          params.activation_scale, params.has_bias,
          params.next_activation_scale, params.next_qmin,
          params.next_qmax, params.next_transform_mode,
          params.next_threshold_count);
}

constexpr int kFusedWarps = 8;
constexpr int kFusedThreads = kFusedWarps * 32;
constexpr int kFusedNPerCTA = 256;
constexpr int kFusedNTiles = kFusedNPerCTA / kN;

// Single-launch experimental path. Each CTA owns M8 x N256, packs its M8
// activation rows once into shared memory, then reuses those codes across
// all output-column tiles. It removes both the global packed-activation
// round trip and the separate pack launch.
__global__ __launch_bounds__(kFusedThreads)
void w4a4_pack_linear_fused_fp16_kernel(
    const __half* __restrict__ input,
    const uint8_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    const __half* __restrict__ dyht_alpha,
    const __half* __restrict__ dyht_beta,
    const __half* __restrict__ dyht_gamma,
    const __half* __restrict__ quant_thresholds,
    const __half* __restrict__ residual,
    __half* __restrict__ output, int rows, int out_features,
    int in_features, float activation_scale, int qmin, int qmax,
    int transform_mode, int threshold_count, bool has_bias) {
  extern __shared__ __align__(32) uint8_t shared_activation[];
  __shared__ int32_t accumulator_tiles[
      kFusedWarps * kM * kN];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (int)blockIdx.y * kM;
  const int packed_features = in_features >> 1;
  const int packed_elements = kM * packed_features;

  for (int index = threadIdx.x; index < packed_elements;
       index += blockDim.x) {
    const int local_row = index / packed_features;
    const int byte_col = index - local_row * packed_features;
    const int row = row0 + local_row;
    shared_activation[index] =
        row < rows
            ? quantize_pack_pair(
                  input, row, byte_col, in_features, activation_scale,
                  qmin, qmax, transform_mode, dyht_alpha, dyht_beta,
                  dyht_gamma, quant_thresholds, threshold_count)
            : 0;
  }
  __syncthreads();

  for (int tile_index = warp; tile_index < kFusedNTiles;
       tile_index += kFusedWarps) {
    const int col0 =
        (int)blockIdx.x * kFusedNPerCTA + tile_index * kN;
    if (col0 >= out_features) continue;
    wmma::fragment<wmma::accumulator, kM, kN, kK, int> accumulator;
    wmma::fill_fragment(accumulator, 0);
    for (int k0 = 0; k0 < in_features; k0 += kK) {
      wmma::fragment<wmma::matrix_a, kM, kN, kK, s4,
                     wmma::row_major>
          activation_fragment;
      wmma::fragment<wmma::matrix_b, kM, kN, kK, s4,
                     wmma::col_major>
          weight_fragment;
      wmma::load_matrix_sync(
          activation_fragment, shared_activation + (k0 >> 1),
          in_features);
      const int64_t weight_element =
          (int64_t)col0 * in_features + k0;
      wmma::load_matrix_sync(
          weight_fragment, packed_weight + (weight_element >> 1),
          in_features);
      wmma::mma_sync(
          accumulator, activation_fragment, weight_fragment, accumulator);
    }

    int32_t* tile = accumulator_tiles + warp * kM * kN;
    wmma::store_matrix_sync(
        tile, accumulator, kN, wmma::mem_row_major);
    __syncwarp();
    for (int item = lane; item < kM * kN; item += 32) {
      const int row = row0 + item / kN;
      const int col = col0 + item % kN;
      if (row < rows && col < out_features) {
        const float integer_value = __int2float_rn(tile[item]);
        const float dequantized =
            __fmul_rn(
                __fmul_rn(integer_value, activation_scale),
                weight_scale[col]);
        const float value =
            has_bias ? __fadd_rn(dequantized, bias[col]) : dequantized;
        store_output_from_float(
            output, residual, (int64_t)row * out_features + col, value);
      }
    }
  }
}

int blocks_for(int64_t elements) {
  constexpr int threads = 256;
  return (int)std::min<int64_t>(
      (elements + threads - 1) / threads, 4096);
}

bool use_single_kernel_w4a4() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("BGEMM_QANN_W4A4_SINGLE_KERNEL");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool use_p2_m32n64_w4a4() {
  const char* value =
      std::getenv("BGEMM_QANN_W4A4_P2_M32N64");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

bool use_p5_orin_m32n64_w4a4() {
  const char* value =
      std::getenv("BGEMM_QANN_W4A4_P5_ORIN_M32N64");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

int optimization_mode_from_environment(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0' || value[1] != '\0' ||
      value[0] < '0' || value[0] > '7') {
    return 0;
  }
  return value[0] - '0';
}

int p3_optimization_mode() {
  return optimization_mode_from_environment(
      "BGEMM_QANN_W4A4_P3_MODE");
}

int p5_optimization_mode(int in_features) {
  return optimization_mode_from_environment(
      in_features == kP5FC2K
          ? "BGEMM_QANN_W4A4_P5_FC2_MODE"
          : "BGEMM_QANN_W4A4_P5_PROJ_MODE");
}

template <int kInputK>
void launch_w4a4_linear_p35_mode(
    int mode, dim3 grid, cudaStream_t stream,
    const P3LaunchParams& params) {
  switch (mode) {
    case 2:
      launch_w4a4_linear_p3<kInputK, kP3KStage, false, false, false>(
          grid, stream, params);
      break;
    case 3:
      launch_w4a4_linear_p3<kInputK, kP3KStage, true, false, false>(
          grid, stream, params);
      break;
    case 4:
      launch_w4a4_linear_p3<kInputK, kP3KStage, true, true, false>(
          grid, stream, params);
      break;
    case 5:
      launch_w4a4_linear_p3<kInputK, kP3KStage, true, true, true>(
          grid, stream, params);
      break;
    case 6:
      if constexpr (kInputK == kP2K) {
        launch_w4a4_linear_p3<
            kInputK, kP5ProjectionKStage, false, true, false>(
                grid, stream, params);
      } else {
        TORCH_CHECK(false, "P5 mode 6 is Projection-only");
      }
      break;
    case 7:
      if constexpr (kInputK == kP2K) {
        launch_w4a4_linear_p3<
            kInputK, kP5ProjectionKStage, true, true, true>(
                grid, stream, params);
      } else {
        TORCH_CHECK(false, "P5 mode 7 is Projection-only");
      }
      break;
    default:
      TORCH_CHECK(false, "unsupported P3/P5 optimization mode");
  }
}

}  // namespace

void qann_w4a4_linear_out_cuda_impl(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor packed_activation, torch::Tensor output,
    double activation_scale_64, int64_t qmin_64, int64_t qmax_64,
    bool fp16_io, int64_t transform_mode_64,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    c10::optional<torch::Tensor> residual,
    c10::optional<torch::Tensor> quant_thresholds,
    bool skip_current_pack,
    c10::optional<torch::Tensor> next_packed_activation,
    c10::optional<torch::Tensor> next_dyht_alpha,
    c10::optional<torch::Tensor> next_dyht_beta,
    c10::optional<torch::Tensor> next_dyht_gamma,
    c10::optional<torch::Tensor> next_quant_thresholds,
    double next_activation_scale_64, int64_t next_qmin_64,
    int64_t next_qmax_64, int64_t next_transform_mode_64) {
  const auto io_dtype = fp16_io ? torch::kFloat16 : torch::kFloat32;
  check_cuda_contiguous(input, io_dtype, "input");
  check_cuda_contiguous(packed_weight, torch::kUInt8, "packed_weight");
  check_cuda_contiguous(weight_scale, torch::kFloat32, "weight_scale");
  check_cuda_contiguous(
      packed_activation, torch::kUInt8, "packed_activation");
  check_cuda_contiguous(output, io_dtype, "output");
  TORCH_CHECK(input.dim() >= 2, "input must have rank at least two");
  TORCH_CHECK(packed_weight.dim() == 2,
              "packed_weight must have shape [N,K/2]");
  const int64_t in_features_64 = input.size(-1);
  const int64_t rows_64 = input.numel() / in_features_64;
  const int64_t out_features_64 = packed_weight.size(0);
  const int64_t padded_rows_64 = round_up(rows_64, kM);
  TORCH_CHECK(in_features_64 > 0 && in_features_64 % 32 == 0,
              "in_features must be a positive multiple of 32");
  TORCH_CHECK(out_features_64 > 0 && out_features_64 % 8 == 0,
              "out_features must be a positive multiple of 8");
  TORCH_CHECK(
      in_features_64 <= std::numeric_limits<int>::max() &&
          out_features_64 <= std::numeric_limits<int>::max() &&
          padded_rows_64 <= std::numeric_limits<int>::max(),
      "matrix dimensions exceed the CUDA kernel range");
  TORCH_CHECK(packed_weight.size(1) == in_features_64 / 2,
              "packed_weight K dimension does not match input");
  TORCH_CHECK(weight_scale.numel() == out_features_64,
              "weight_scale must contain one value per output");
  TORCH_CHECK(
      packed_activation.numel() ==
          padded_rows_64 * (in_features_64 / 2),
      "packed_activation workspace has the wrong size");
  TORCH_CHECK(output.numel() == rows_64 * out_features_64,
              "output workspace has the wrong size");
  TORCH_CHECK(
      std::isfinite(activation_scale_64) && activation_scale_64 > 0.0 &&
          std::isfinite((float)activation_scale_64),
      "activation_scale must be finite, positive, and float32");
  TORCH_CHECK(
      qmin_64 >= -8 && qmax_64 <= 7 && qmin_64 <= 0 &&
          qmax_64 >= 0 && qmin_64 <= qmax_64,
      "qmin/qmax must define a signed-s4 range straddling zero");
  const auto device = input.device();
  for (const auto& tensor :
       {packed_weight, weight_scale, packed_activation, output}) {
    TORCH_CHECK(tensor.device() == device,
                "all W4A4 operands must share one CUDA device");
  }
  if (bias.has_value()) {
    check_cuda_contiguous(*bias, torch::kFloat32, "bias");
    TORCH_CHECK(
        bias->device() == device && bias->numel() == out_features_64,
        "bias shape or device does not match output");
  }
  TORCH_CHECK(
      transform_mode_64 >= 0 && transform_mode_64 <= 2,
      "transform_mode must be 0 (none), 1 (DyHT), or 2 (ReLU)");
  if (transform_mode_64 == 1) {
    TORCH_CHECK(
        dyht_alpha.has_value() && dyht_beta.has_value() &&
            dyht_gamma.has_value(),
        "DyHT transform requires alpha, beta, and gamma");
    for (const auto& tensor : {*dyht_alpha, *dyht_beta}) {
      check_cuda_contiguous(tensor, io_dtype, "DyHT channel parameter");
      TORCH_CHECK(
          tensor.device() == device &&
              tensor.numel() == in_features_64,
          "DyHT alpha/beta must match the input channels");
    }
    check_cuda_contiguous(*dyht_gamma, io_dtype, "DyHT gamma");
    TORCH_CHECK(
        dyht_gamma->device() == device && dyht_gamma->numel() == 1,
        "DyHT gamma must be a scalar on the input device");
  }
  if (residual.has_value()) {
    check_cuda_contiguous(*residual, io_dtype, "residual");
    TORCH_CHECK(
        residual->device() == device &&
            residual->numel() == output.numel(),
        "residual must match the output shape and device");
  }
  if (fp16_io) {
    TORCH_CHECK(
        quant_thresholds.has_value(),
        "FP16 W4A4 requires exact quantization thresholds");
    check_cuda_contiguous(
        *quant_thresholds, torch::kFloat16, "quant_thresholds");
    TORCH_CHECK(
        quant_thresholds->device() == device &&
            quant_thresholds->numel() == qmax_64 - qmin_64,
        "quant_thresholds must have qmax-qmin FP16 entries");
  }
  if (skip_current_pack) {
    TORCH_CHECK(
        fp16_io,
        "prepacked W4A4 activation consumption requires FP16 outer I/O");
  }
  if (next_packed_activation.has_value()) {
    TORCH_CHECK(
        fp16_io,
        "W4A4 producer epilogue packing requires FP16 outer I/O");
    check_cuda_contiguous(
        *next_packed_activation, torch::kUInt8,
        "next_packed_activation");
    TORCH_CHECK(
        next_packed_activation->device() == device &&
            next_packed_activation->numel() ==
                padded_rows_64 * (out_features_64 / 2),
        "next_packed_activation must store padded output rows");
    TORCH_CHECK(
        std::isfinite(next_activation_scale_64) &&
            next_activation_scale_64 > 0.0 &&
            std::isfinite((float)next_activation_scale_64),
        "next_activation_scale must be finite, positive, and float32");
    TORCH_CHECK(
        next_qmin_64 >= -8 && next_qmax_64 <= 7 &&
            next_qmin_64 <= 0 && next_qmax_64 >= 0 &&
            next_qmin_64 <= next_qmax_64,
        "next qmin/qmax must fit signed s4 and straddle zero");
    TORCH_CHECK(
        next_transform_mode_64 >= 0 &&
            next_transform_mode_64 <= 2,
        "next transform_mode must be 0 (none), 1 (DyHT), or 2 (ReLU)");
    TORCH_CHECK(
        next_quant_thresholds.has_value(),
        "next FP16 W4A4 quantizer requires exact thresholds");
    check_cuda_contiguous(
        *next_quant_thresholds, torch::kFloat16,
        "next_quant_thresholds");
    TORCH_CHECK(
        next_quant_thresholds->device() == device &&
            next_quant_thresholds->numel() ==
                next_qmax_64 - next_qmin_64,
        "next_quant_thresholds must have next_qmax-next_qmin entries");
    if (next_transform_mode_64 == 1) {
      TORCH_CHECK(
          next_dyht_alpha.has_value() && next_dyht_beta.has_value() &&
              next_dyht_gamma.has_value(),
          "next DyHT transform requires alpha, beta, and gamma");
      for (const auto& tensor :
           {*next_dyht_alpha, *next_dyht_beta}) {
        check_cuda_contiguous(
            tensor, torch::kFloat16, "next DyHT channel parameter");
        TORCH_CHECK(
            tensor.device() == device &&
                tensor.numel() == out_features_64,
            "next DyHT alpha/beta must match current output channels");
      }
      check_cuda_contiguous(
          *next_dyht_gamma, torch::kFloat16, "next DyHT gamma");
      TORCH_CHECK(
          next_dyht_gamma->device() == device &&
              next_dyht_gamma->numel() == 1,
          "next DyHT gamma must be a scalar");
    }
  }

  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(input.get_device());
  const int rows = (int)rows_64;
  const int padded_rows = (int)padded_rows_64;
  const int out_features = (int)out_features_64;
  const int in_features = (int)in_features_64;
  const int64_t packed_elements =
      padded_rows_64 * (in_features_64 / 2);
  if (fp16_io && !skip_current_pack &&
      !next_packed_activation.has_value() &&
      use_single_kernel_w4a4()) {
    const dim3 fused_grid(
        (out_features + kFusedNPerCTA - 1) / kFusedNPerCTA,
        padded_rows / kM);
    const size_t shared_bytes =
        (size_t)kM * (size_t)in_features / 2;
    w4a4_pack_linear_fused_fp16_kernel
        <<<fused_grid, kFusedThreads, shared_bytes, stream>>>(
            reinterpret_cast<const __half*>(
                input.data_ptr<at::Half>()),
            packed_weight.data_ptr<uint8_t>(),
            weight_scale.data_ptr<float>(),
            bias.has_value() ? bias->data_ptr<float>() : nullptr,
            dyht_alpha.has_value()
                ? reinterpret_cast<const __half*>(
                      dyht_alpha->data_ptr<at::Half>())
                : nullptr,
            dyht_beta.has_value()
                ? reinterpret_cast<const __half*>(
                      dyht_beta->data_ptr<at::Half>())
                : nullptr,
            dyht_gamma.has_value()
                ? reinterpret_cast<const __half*>(
                      dyht_gamma->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<const __half*>(
                quant_thresholds->data_ptr<at::Half>()),
            residual.has_value()
                ? reinterpret_cast<const __half*>(
                      residual->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<__half*>(
                output.data_ptr<at::Half>()),
            rows, out_features, in_features,
            (float)activation_scale_64, (int)qmin_64, (int)qmax_64,
            (int)transform_mode_64,
            (int)quant_thresholds->numel(), bias.has_value());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (!skip_current_pack && fp16_io) {
    quantize_pack_s4_kernel<__half>
        <<<blocks_for(packed_elements), 256, 0, stream>>>(
            reinterpret_cast<const __half*>(
                input.data_ptr<at::Half>()),
            packed_activation.data_ptr<uint8_t>(), rows, padded_rows,
            in_features, (float)activation_scale_64, (int)qmin_64,
            (int)qmax_64, (int)transform_mode_64,
            dyht_alpha.has_value()
                ? reinterpret_cast<const __half*>(
                      dyht_alpha->data_ptr<at::Half>())
                : nullptr,
            dyht_beta.has_value()
                ? reinterpret_cast<const __half*>(
                      dyht_beta->data_ptr<at::Half>())
                : nullptr,
            dyht_gamma.has_value()
                ? reinterpret_cast<const __half*>(
                      dyht_gamma->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<const __half*>(
                quant_thresholds->data_ptr<at::Half>()),
            (int)quant_thresholds->numel());
  } else if (!skip_current_pack) {
    quantize_pack_s4_kernel<float>
        <<<blocks_for(packed_elements), 256, 0, stream>>>(
            input.data_ptr<float>(),
            packed_activation.data_ptr<uint8_t>(), rows, padded_rows,
            in_features, (float)activation_scale_64, (int)qmin_64,
            (int)qmax_64, (int)transform_mode_64,
            dyht_alpha.has_value()
                ? dyht_alpha->data_ptr<float>()
                : nullptr,
            dyht_beta.has_value()
                ? dyht_beta->data_ptr<float>()
                : nullptr,
            dyht_gamma.has_value()
                ? dyht_gamma->data_ptr<float>()
                : nullptr,
            nullptr, 0);
  }
  if (!skip_current_pack) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  const bool p2_shape =
      fp16_io && in_features == kP2K && out_features >= 2304 &&
      out_features % kP2N == 0;
  const int p5_mode = p5_optimization_mode(in_features);
  const bool p5_shape =
      fp16_io && out_features == 768 &&
      (in_features == kP2K || in_features == kP5FC2K) &&
      use_p5_orin_m32n64_w4a4() && p5_mode >= 2;
  const P3LaunchParams params{
      packed_activation.data_ptr<uint8_t>(),
      packed_weight.data_ptr<uint8_t>(),
      weight_scale.data_ptr<float>(),
      bias.has_value() ? bias->data_ptr<float>() : nullptr,
      residual.has_value()
          ? reinterpret_cast<const __half*>(
                residual->data_ptr<at::Half>())
          : nullptr,
      reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
      next_packed_activation.has_value()
          ? next_packed_activation->data_ptr<uint8_t>()
          : nullptr,
      next_dyht_alpha.has_value()
          ? reinterpret_cast<const __half*>(
                next_dyht_alpha->data_ptr<at::Half>())
          : nullptr,
      next_dyht_beta.has_value()
          ? reinterpret_cast<const __half*>(
                next_dyht_beta->data_ptr<at::Half>())
          : nullptr,
      next_dyht_gamma.has_value()
          ? reinterpret_cast<const __half*>(
                next_dyht_gamma->data_ptr<at::Half>())
          : nullptr,
      next_quant_thresholds.has_value()
          ? reinterpret_cast<const __half*>(
                next_quant_thresholds->data_ptr<at::Half>())
          : nullptr,
      rows,
      padded_rows,
      out_features,
      (float)activation_scale_64,
      bias.has_value(),
      (float)next_activation_scale_64,
      (int)next_qmin_64,
      (int)next_qmax_64,
      (int)next_transform_mode_64,
      next_quant_thresholds.has_value()
          ? (int)next_quant_thresholds->numel()
          : 0};
  if (p5_shape) {
    const dim3 p5_grid(
        out_features / kP2N,
        (padded_rows + kP2M - 1) / kP2M);
    if (in_features == kP5FC2K) {
      launch_w4a4_linear_p35_mode<kP5FC2K>(
          p5_mode, p5_grid, stream, params);
    } else {
      launch_w4a4_linear_p35_mode<kP2K>(
          p5_mode, p5_grid, stream, params);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int p3_mode = p3_optimization_mode();
  if (p2_shape && p3_mode >= 2) {
    const dim3 p3_grid(
        out_features / kP2N,
        (padded_rows + kP2M - 1) / kP2M);
    launch_w4a4_linear_p35_mode<kP2K>(
        p3_mode, p3_grid, stream, params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const bool use_p2 = p2_shape && use_p2_m32n64_w4a4();
  if (use_p2) {
    const dim3 p2_grid(
        out_features / kP2N,
        (padded_rows + kP2M - 1) / kP2M);
    w4a4_linear_p2_m32n64_fp16_kernel
        <<<p2_grid, kP2Threads, kP2SharedBytes, stream>>>(
            packed_activation.data_ptr<uint8_t>(),
            packed_weight.data_ptr<uint8_t>(),
            weight_scale.data_ptr<float>(),
            bias.has_value() ? bias->data_ptr<float>() : nullptr,
            residual.has_value()
                ? reinterpret_cast<const __half*>(
                      residual->data_ptr<at::Half>())
                : nullptr,
            reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
            next_packed_activation.has_value()
                ? next_packed_activation->data_ptr<uint8_t>()
                : nullptr,
            next_dyht_alpha.has_value()
                ? reinterpret_cast<const __half*>(
                      next_dyht_alpha->data_ptr<at::Half>())
                : nullptr,
            next_dyht_beta.has_value()
                ? reinterpret_cast<const __half*>(
                      next_dyht_beta->data_ptr<at::Half>())
                : nullptr,
            next_dyht_gamma.has_value()
                ? reinterpret_cast<const __half*>(
                      next_dyht_gamma->data_ptr<at::Half>())
                : nullptr,
            next_quant_thresholds.has_value()
                ? reinterpret_cast<const __half*>(
                      next_quant_thresholds->data_ptr<at::Half>())
                : nullptr,
            rows, padded_rows, out_features,
            (float)activation_scale_64, bias.has_value(),
            (float)next_activation_scale_64, (int)next_qmin_64,
            (int)next_qmax_64, (int)next_transform_mode_64,
            next_quant_thresholds.has_value()
                ? (int)next_quant_thresholds->numel()
                : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const dim3 grid(
      (out_features + kWarpsPerCTA * kN - 1) /
          (kWarpsPerCTA * kN),
      padded_rows / kM);
  if (next_packed_activation.has_value()) {
    w4a4_linear_pipeline_fp16_kernel<<<grid, kThreads, 0, stream>>>(
        packed_activation.data_ptr<uint8_t>(),
        packed_weight.data_ptr<uint8_t>(),
        weight_scale.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        residual.has_value()
            ? reinterpret_cast<const __half*>(
                  residual->data_ptr<at::Half>())
            : nullptr,
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
        next_packed_activation->data_ptr<uint8_t>(),
        next_dyht_alpha.has_value()
            ? reinterpret_cast<const __half*>(
                  next_dyht_alpha->data_ptr<at::Half>())
            : nullptr,
        next_dyht_beta.has_value()
            ? reinterpret_cast<const __half*>(
                  next_dyht_beta->data_ptr<at::Half>())
            : nullptr,
        next_dyht_gamma.has_value()
            ? reinterpret_cast<const __half*>(
                  next_dyht_gamma->data_ptr<at::Half>())
            : nullptr,
        reinterpret_cast<const __half*>(
            next_quant_thresholds->data_ptr<at::Half>()),
        rows, padded_rows, out_features, in_features,
        (float)activation_scale_64, bias.has_value(),
        (float)next_activation_scale_64, (int)next_qmin_64,
        (int)next_qmax_64, (int)next_transform_mode_64,
        (int)next_quant_thresholds->numel());
  } else if (fp16_io) {
    w4a4_linear_kernel<__half><<<grid, kThreads, 0, stream>>>(
        packed_activation.data_ptr<uint8_t>(),
        packed_weight.data_ptr<uint8_t>(),
        weight_scale.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        residual.has_value()
            ? reinterpret_cast<const __half*>(
                  residual->data_ptr<at::Half>())
            : nullptr,
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()), rows,
        padded_rows, out_features, in_features,
        (float)activation_scale_64, bias.has_value());
  } else {
    w4a4_linear_kernel<float><<<grid, kThreads, 0, stream>>>(
        packed_activation.data_ptr<uint8_t>(),
        packed_weight.data_ptr<uint8_t>(),
        weight_scale.data_ptr<float>(),
        bias.has_value() ? bias->data_ptr<float>() : nullptr,
        residual.has_value() ? residual->data_ptr<float>() : nullptr,
        output.data_ptr<float>(), rows, padded_rows, out_features,
        in_features, (float)activation_scale_64, bias.has_value());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qann_w4a4_linear_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor packed_activation, torch::Tensor output,
    double activation_scale_64, int64_t qmin_64, int64_t qmax_64) {
  qann_w4a4_linear_out_cuda_impl(
      input, packed_weight, weight_scale, bias, packed_activation,
      output, activation_scale_64, qmin_64, qmax_64, false, 0,
      c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
      c10::nullopt, false, c10::nullopt, c10::nullopt,
      c10::nullopt, c10::nullopt, c10::nullopt, 1.0, -8, 7, 0);
}

void qann_w4a4_linear_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    double activation_scale_64, int64_t qmin_64, int64_t qmax_64) {
  qann_w4a4_linear_out_cuda_impl(
      input, packed_weight, weight_scale, bias, packed_activation,
      output, activation_scale_64, qmin_64, qmax_64, true, 0,
      c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt,
      quant_thresholds, false, c10::nullopt, c10::nullopt,
      c10::nullopt, c10::nullopt, c10::nullopt, 1.0, -8, 7, 0);
}

void qann_w4a4_linear_fused_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    c10::optional<torch::Tensor> residual,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    double activation_scale_64, int64_t qmin_64, int64_t qmax_64,
    int64_t transform_mode_64) {
  qann_w4a4_linear_out_cuda_impl(
      input, packed_weight, weight_scale, bias, packed_activation,
      output, activation_scale_64, qmin_64, qmax_64, true,
      transform_mode_64, dyht_alpha, dyht_beta, dyht_gamma, residual,
      quant_thresholds, false, c10::nullopt, c10::nullopt,
      c10::nullopt, c10::nullopt, c10::nullopt, 1.0, -8, 7, 0);
}

void qann_w4a4_linear_prepacked_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual,
    torch::Tensor packed_activation, torch::Tensor output,
    c10::optional<torch::Tensor> quant_thresholds,
    double activation_scale_64, int64_t qmin_64, int64_t qmax_64) {
  qann_w4a4_linear_out_cuda_impl(
      input, packed_weight, weight_scale, bias, packed_activation,
      output, activation_scale_64, qmin_64, qmax_64, true, 0,
      c10::nullopt, c10::nullopt, c10::nullopt, residual,
      quant_thresholds, true, c10::nullopt, c10::nullopt,
      c10::nullopt, c10::nullopt, c10::nullopt, 1.0, -8, 7, 0);
}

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
    double activation_scale_64, int64_t qmin_64, int64_t qmax_64,
    int64_t transform_mode_64, double next_activation_scale_64,
    int64_t next_qmin_64, int64_t next_qmax_64,
    int64_t next_transform_mode_64, bool skip_current_pack) {
  qann_w4a4_linear_out_cuda_impl(
      input, packed_weight, weight_scale, bias, packed_activation,
      output, activation_scale_64, qmin_64, qmax_64, true,
      transform_mode_64, dyht_alpha, dyht_beta, dyht_gamma, residual,
      quant_thresholds, skip_current_pack, next_packed_activation,
      next_dyht_alpha, next_dyht_beta, next_dyht_gamma,
      next_quant_thresholds, next_activation_scale_64, next_qmin_64,
      next_qmax_64, next_transform_mode_64);
}

void qann_w4a4_attention_out_fp16_cuda(
    torch::Tensor qkv, torch::Tensor q_thresholds,
    torch::Tensor k_thresholds, torch::Tensor v_thresholds,
    torch::Tensor attention_code_table,
    torch::Tensor av_value_table, torch::Tensor av_code_table,
    torch::Tensor packed_q, torch::Tensor packed_k,
    torch::Tensor packed_v, torch::Tensor output,
    torch::Tensor projection_packed, bool write_projection_packed) {
  check_cuda_contiguous(qkv, torch::kFloat16, "qkv");
  check_cuda_contiguous(q_thresholds, torch::kFloat16, "q_thresholds");
  check_cuda_contiguous(k_thresholds, torch::kFloat16, "k_thresholds");
  check_cuda_contiguous(v_thresholds, torch::kFloat16, "v_thresholds");
  check_cuda_contiguous(
      attention_code_table, torch::kInt8, "attention_code_table");
  check_cuda_contiguous(av_value_table, torch::kFloat16, "av_value_table");
  check_cuda_contiguous(av_code_table, torch::kInt8, "av_code_table");
  check_cuda_contiguous(packed_q, torch::kUInt8, "packed_q");
  check_cuda_contiguous(packed_k, torch::kUInt8, "packed_k");
  check_cuda_contiguous(packed_v, torch::kUInt8, "packed_v");
  check_cuda_contiguous(output, torch::kFloat16, "output");
  check_cuda_contiguous(
      projection_packed, torch::kUInt8, "projection_packed");
  TORCH_CHECK(
      qkv.dim() == 3 && qkv.size(0) == 1 &&
          qkv.size(2) == 3 * kAttentionChannels,
      "qkv must have shape [1,tokens,2304]");
  const int64_t tokens = qkv.size(1);
  TORCH_CHECK(
      tokens == kAttentionTokens224 || tokens == kAttentionTokens640 ||
          tokens == kAttentionTokens720p,
      "native P3 attention supports 197, 1601, or 3061 tokens, got ", tokens);
  const int64_t rows_padded = tokens == kAttentionTokens224
      ? kAttentionRowsPadded224
      : (tokens == kAttentionTokens640 ? kAttentionRowsPadded640
                                      : kAttentionRowsPadded720p);
  const int64_t k_padded = tokens == kAttentionTokens224
      ? kAttentionKPadded224
      : (tokens == kAttentionTokens640 ? kAttentionKPadded640
                                      : kAttentionKPadded720p);
  const int64_t attention_av_dot_max = tokens * 2 * 2;
  TORCH_CHECK(
      q_thresholds.numel() == 4 && k_thresholds.numel() == 4 &&
          v_thresholds.numel() == 4,
      "Q/K/V threshold tables must each contain four FP16 values");
  TORCH_CHECK(
      attention_code_table.numel() == 2 * kAttentionQKDotMax + 1,
      "attention code table has the wrong size");
  TORCH_CHECK(
      av_value_table.numel() == 2 * attention_av_dot_max + 1 &&
          av_code_table.numel() == 2 * attention_av_dot_max + 1,
      "AV lookup tables have the wrong size");
  const int64_t qk_bytes =
      (int64_t)kAttentionHeads * rows_padded * kAttentionDim / 2;
  const int64_t v_bytes =
      (int64_t)kAttentionHeads * kAttentionDim * k_padded / 2;
  TORCH_CHECK(
      packed_q.numel() == qk_bytes && packed_k.numel() == qk_bytes &&
          packed_v.numel() == v_bytes,
      "packed Q/K/V workspaces have the wrong size");
  TORCH_CHECK(
      output.sizes() ==
          torch::IntArrayRef({1, tokens, kAttentionChannels}),
      "attention output must have shape [1,tokens,768]");
  TORCH_CHECK(
      projection_packed.numel() ==
          rows_padded * kAttentionChannels / 2,
      "projection packed workspace has the wrong size");
  const auto device = qkv.device();
  for (const auto& tensor :
       {q_thresholds, k_thresholds, v_thresholds,
        attention_code_table, av_value_table, av_code_table,
        packed_q, packed_k, packed_v, output, projection_packed}) {
    TORCH_CHECK(
        tensor.device() == device,
        "all native INT4 attention operands must share one device");
  }
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(qkv.get_device());
  const int total_elements = 2 * qk_bytes + v_bytes;
#define LAUNCH_P3_ATTENTION(TOKENS, ROWS_PADDED, K_PADDED)                  \
  qann_pack_qkv_s4_fp16_kernel<TOKENS, ROWS_PADDED, K_PADDED>             \
      <<<blocks_for(total_elements), 256, 0, stream>>>(                    \
          reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),      \
          reinterpret_cast<const __half*>(q_thresholds.data_ptr<at::Half>()), \
          reinterpret_cast<const __half*>(k_thresholds.data_ptr<at::Half>()), \
          reinterpret_cast<const __half*>(v_thresholds.data_ptr<at::Half>()), \
          packed_q.data_ptr<uint8_t>(), packed_k.data_ptr<uint8_t>(),     \
          packed_v.data_ptr<uint8_t>());                                  \
  C10_CUDA_KERNEL_LAUNCH_CHECK();                                         \
  qann_int4_attention_fused_fp16_kernel<TOKENS, ROWS_PADDED, K_PADDED>    \
      <<<dim3(1, ROWS_PADDED / kM, kAttentionHeads),                      \
         kAttentionThreads, 0, stream>>>(                                 \
          packed_q.data_ptr<uint8_t>(), packed_k.data_ptr<uint8_t>(),     \
          packed_v.data_ptr<uint8_t>(),                                   \
          attention_code_table.data_ptr<int8_t>(),                        \
          reinterpret_cast<const __half*>(av_value_table.data_ptr<at::Half>()), \
          av_code_table.data_ptr<int8_t>(),                               \
          reinterpret_cast<__half*>(output.data_ptr<at::Half>()),         \
          projection_packed.data_ptr<uint8_t>(), write_projection_packed)
  if (tokens == kAttentionTokens224) {
    LAUNCH_P3_ATTENTION(
        kAttentionTokens224, kAttentionRowsPadded224,
        kAttentionKPadded224);
  } else if (tokens == kAttentionTokens640) {
    LAUNCH_P3_ATTENTION(
        kAttentionTokens640, kAttentionRowsPadded640,
        kAttentionKPadded640);
  } else {
    LAUNCH_P3_ATTENTION(
        kAttentionTokens720p, kAttentionRowsPadded720p,
        kAttentionKPadded720p);
  }
#undef LAUNCH_P3_ATTENTION
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
