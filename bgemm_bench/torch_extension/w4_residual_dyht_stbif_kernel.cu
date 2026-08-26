#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "bmma.cuh"

namespace {

constexpr int kWeightPlanes = 4;
constexpr int kCtaRows = 64;
constexpr int kCtaColumns = 64;
constexpr int kWarpColumns = 2;
constexpr int kMTiles = 1;
constexpr int kNTiles = 4;
constexpr int kActivationWords = kCtaRows * BKW;
constexpr int kOutputFeatures = 768;

int64_t round_up(int64_t value, int64_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

template <int WEIGHT_BITS>
__host__ __device__ constexpr int signed_plane_coefficient(int plane) {
  return plane == WEIGHT_BITS - 1 ? -(1 << (WEIGHT_BITS - 1))
                                  : (1 << plane);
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

__global__ void __launch_bounds__(N_THREADS, 2)
w4_residual_dyht_stbif_kernel(
    const uint32_t* __restrict__ positive,
    const uint32_t* __restrict__ negative,
    const uint32_t* __restrict__ packed_weight,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    const float* __restrict__ residual_delta,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ gamma, float* __restrict__ residual_output,
    float* __restrict__ cumulative_input,
    float* __restrict__ previous_output, float* __restrict__ voltage,
    float* __restrict__ tracer, uint32_t* __restrict__ output_positive,
    uint32_t* __restrict__ output_negative, int rows, int columns,
    int padded_output_columns, int input_features, int input_words,
    float activation_scale, float threshold, float qmin, float qmax,
    bool has_bias, bool initialize_state) {
  const int row_block = blockIdx.y;
  const int storage_row_block = (row_block * kCtaRows) / BM;
  const int storage_m16_base = ((row_block * kCtaRows) % BM) / 16;
  const int column_block = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / kWarpColumns;
  const int warp_n = warp % kWarpColumns;
  const int k_tiles = input_words / BKW;
  const int k256_tiles = (input_features + 255) / 256;
  const int64_t weight_plane_words = (int64_t)columns * input_words;

  constexpr int kSharedActivationWords = 2 * kActivationWords;
  constexpr int kSharedWeightWords = kWeightPlanes * FRAG_B_BLOCK;
  extern __shared__ uint32_t shared[];
  uint32_t* shared_activation = shared;
  uint32_t* shared_weight = shared + kSharedActivationWords;
  float* shared_values =
      reinterpret_cast<float*>(shared + kSharedActivationWords +
                               kSharedWeightWords);

  for (int index = tid; index < kCtaRows * kCtaColumns;
       index += N_THREADS) {
    shared_values[index] = 0.0f;
  }
  __syncthreads();

  int total[kMTiles][kNTiles][4];
#pragma unroll
  for (int i = 0; i < kMTiles; ++i)
#pragma unroll
    for (int j = 0; j < kNTiles; ++j)
#pragma unroll
      for (int value = 0; value < 4; ++value)
        total[i][j][value] = 0;

  for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
    const int valid_k256 = min(2, k256_tiles - 2 * k_tile);

#pragma unroll
    for (int activation_plane = 0; activation_plane < 2;
         ++activation_plane) {
#pragma unroll
      for (int copy = 0;
           copy < kActivationWords / (4 * N_THREADS); ++copy) {
        const int offset = (tid + copy * N_THREADS) * 4;
        const int m16 = offset / 256;
        const int k256 = (offset / 128) & 1;
        if (row_block * kCtaRows + m16 * 16 < rows &&
            k256 < valid_k256) {
          const uint32_t* source =
              (activation_plane == 0 ? positive : negative) +
              ((int64_t)storage_row_block * k_tiles + k_tile) *
                  FRAG_A_BLOCK +
              storage_m16_base * (FRAG_A_BLOCK / 8) + offset;
          __pipeline_memcpy_async(
              shared_activation + activation_plane * kActivationWords +
                  offset,
              source, 16);
        }
      }
    }

#pragma unroll
    for (int weight_plane = 0; weight_plane < kWeightPlanes;
         ++weight_plane) {
      const int offset = tid * 4;
      const int n8 = offset / 128;
      const int k256 = (offset / 64) & 1;
      if (column_block * kCtaColumns + n8 * 8 < columns &&
          k256 < valid_k256) {
        const uint32_t* source =
            packed_weight +
            (int64_t)weight_plane * weight_plane_words +
            ((int64_t)column_block * k_tiles + k_tile) * FRAG_B_BLOCK +
            offset;
        __pipeline_memcpy_async(
            shared_weight + weight_plane * FRAG_B_BLOCK + offset,
            source, 16);
      }
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

#pragma unroll 1
    for (int weight_plane = 0; weight_plane < kWeightPlanes;
         ++weight_plane) {
      const int coefficient =
          signed_plane_coefficient<kWeightPlanes>(weight_plane);
#pragma unroll 1
      for (int activation_plane = 0; activation_plane < 2;
           ++activation_plane) {
        int partial[kMTiles][kNTiles][4];
#pragma unroll
        for (int i = 0; i < kMTiles; ++i)
#pragma unroll
          for (int j = 0; j < kNTiles; ++j)
#pragma unroll
            for (int value = 0; value < 4; ++value)
              partial[i][j][value] = 0;

#pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
          if (k_step >= valid_k256) continue;
          uint32_t a[kMTiles][4];
          uint32_t b[kNTiles][2];
#pragma unroll
          for (int i = 0; i < kMTiles; ++i) {
            const int m16 = warp_m * kMTiles + i;
            if (row_block * kCtaRows + m16 * 16 < rows) {
              const uint4 value =
                  *(const uint4*)&shared_activation[
                      activation_plane * kActivationWords +
                      ((m16 * 2 + k_step) * 32 + lane) * 4];
              a[i][0] = value.x;
              a[i][1] = value.y;
              a[i][2] = value.z;
              a[i][3] = value.w;
            }
          }
#pragma unroll
          for (int j = 0; j < kNTiles; ++j) {
            const int n8 = warp_n * kNTiles + j;
            if (column_block * kCtaColumns + n8 * 8 < columns) {
              const uint2 value =
                  *(const uint2*)&shared_weight[
                      weight_plane * FRAG_B_BLOCK +
                      ((n8 * 2 + k_step) * 32 + lane) * 2];
              b[j][0] = value.x;
              b[j][1] = value.y;
            }
          }
#pragma unroll
          for (int i = 0; i < kMTiles; ++i) {
            const bool valid_m =
                row_block * kCtaRows +
                    (warp_m * kMTiles + i) * 16 <
                rows;
#pragma unroll
            for (int j = 0; j < kNTiles; ++j) {
              const bool valid_n =
                  column_block * kCtaColumns +
                      (warp_n * kNTiles + j) * 8 <
                  columns;
              if (valid_m && valid_n)
                bmma16x8x256(partial[i][j], a[i], b[j]);
            }
          }
        }

        const int signed_coefficient =
            activation_plane == 0 ? coefficient : -coefficient;
#pragma unroll
        for (int i = 0; i < kMTiles; ++i)
#pragma unroll
          for (int j = 0; j < kNTiles; ++j)
#pragma unroll
            for (int value = 0; value < 4; ++value)
              total[i][j][value] +=
                  signed_coefficient * partial[i][j][value];
      }
    }
    __syncthreads();
  }

  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
#pragma unroll
  for (int i = 0; i < kMTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kNTiles; ++j) {
      const int row0 =
          row_block * kCtaRows +
          warp_m * (kMTiles * 16) + i * 16 + group;
      const int row1 = row0 + 8;
      const int column0 =
          column_block * kCtaColumns +
          warp_n * (kNTiles * 8) + j * 8 + 2 * thread_in_group;
      const int column1 = column0 + 1;
      if (column0 < columns) {
        const float scale0 =
            __fmul_rn(activation_scale, weight_scale[column0]);
        const float bias0 = has_bias ? bias[column0] : 0.0f;
        if (row0 < rows) {
          shared_values[(row0 - row_block * kCtaRows) * kCtaColumns +
                        column0 - column_block * kCtaColumns] =
              __fmaf_rn(static_cast<float>(total[i][j][0]), scale0,
                        bias0);
        }
        if (row1 < rows) {
          shared_values[(row1 - row_block * kCtaRows) * kCtaColumns +
                        column0 - column_block * kCtaColumns] =
              __fmaf_rn(static_cast<float>(total[i][j][2]), scale0,
                        bias0);
        }
      }
      if (column1 < columns) {
        const float scale1 =
            __fmul_rn(activation_scale, weight_scale[column1]);
        const float bias1 = has_bias ? bias[column1] : 0.0f;
        if (row0 < rows) {
          shared_values[(row0 - row_block * kCtaRows) * kCtaColumns +
                        column1 - column_block * kCtaColumns] =
              __fmaf_rn(static_cast<float>(total[i][j][1]), scale1,
                        bias1);
        }
        if (row1 < rows) {
          shared_values[(row1 - row_block * kCtaRows) * kCtaColumns +
                        column1 - column_block * kCtaColumns] =
              __fmaf_rn(static_cast<float>(total[i][j][3]), scale1,
                        bias1);
        }
      }
    }
  }

  __syncthreads();
  const int output_k_tiles = padded_output_columns / BK_BITS;
#pragma unroll
  for (int iteration = 0; iteration < 16; ++iteration) {
    const int item = warp + iteration * 8;
    const int local_row = item >> 1;
    const int local_word = item & 1;
    const int row = row_block * kCtaRows + local_row;
    const int local_column = local_word * 32 + lane;
    const int column = column_block * kCtaColumns + local_column;
    int code = 0;
    if (row < rows && column < columns) {
      const int64_t index = (int64_t)row * columns + column;
      const float linear_value =
          shared_values[local_row * kCtaColumns + local_column];
      const float combined =
          __fadd_rn(linear_value, residual_delta[index]);
      residual_output[index] = combined;
      const float cumulative =
          initialize_state
              ? combined
              : __fadd_rn(cumulative_input[index], combined);
      cumulative_input[index] = cumulative;

      const float scaled = __fmul_rn(alpha[column], cumulative);
      const float shifted = __fadd_rn(scaled, beta[column]);
      const float clipped = fminf(fmaxf(shifted, -1.0f), 1.0f);
      const float normalized_output = __fmul_rn(clipped, gamma[0]);
      const float normalized_delta =
          initialize_state
              ? normalized_output
              : __fsub_rn(normalized_output, previous_output[index]);
      previous_output[index] = normalized_output;

      const float old_voltage =
          initialize_state ? 0.5f : voltage[index];
      const float old_tracer =
          initialize_state ? 0.0f : tracer[index];
      const float normalized =
          __fdiv_rn(normalized_delta, threshold);
      const float accumulated = __fadd_rn(old_voltage, normalized);
      if (accumulated >= 1.0f && old_tracer < qmax) {
        code = 1;
      } else if (accumulated < 0.0f && old_tracer > qmin) {
        code = -1;
      }
      voltage[index] =
          __fsub_rn(accumulated, static_cast<float>(code));
      tracer[index] =
          __fadd_rn(old_tracer, static_cast<float>(code));
    }

    const uint32_t positive_word =
        __ballot_sync(0xffffffffu, code > 0);
    const uint32_t negative_word =
        __ballot_sync(0xffffffffu, code < 0);
    if (lane == 0) {
      const int word = column_block * 2 + local_word;
      const int64_t block =
          (int64_t)(row >> 7) * output_k_tiles + (word >> 4);
      const int64_t offset =
          block * FRAG_A_BLOCK +
          fragment_a_offset(row & 127, word & 15);
      output_positive[offset] = positive_word;
      output_negative[offset] = negative_word;
    }
  }

  // N=768 has eight padded words up to K=1024. The first four logical N64
  // blocks each own two of those words, so every padded row/column is
  // overwritten on every call, including a poisoned timestep zero.
  const int logical_column_blocks = columns / kCtaColumns;
  const int padded_column_blocks =
      padded_output_columns / kCtaColumns;
  const int padding_blocks =
      padded_column_blocks - logical_column_blocks;
  if (column_block < padding_blocks) {
#pragma unroll
    for (int iteration = 0; iteration < 16; ++iteration) {
      const int item = warp + iteration * 8;
      const int local_row = item >> 1;
      const int local_word = item & 1;
      const int row = row_block * kCtaRows + local_row;
      if (lane == 0) {
        const int word =
            columns / 32 + column_block * 2 + local_word;
        const int64_t block =
            (int64_t)(row >> 7) * output_k_tiles + (word >> 4);
        const int64_t offset =
            block * FRAG_A_BLOCK +
            fragment_a_offset(row & 127, word & 15);
        output_positive[offset] = 0;
        output_negative[offset] = 0;
      }
    }
  }
}

void check_cuda_float(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32,
              name, " must have dtype float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_cuda_int32(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32,
              name, " must have dtype int32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void w4_residual_dyht_stbif_step_cuda(
    torch::Tensor positive, torch::Tensor negative,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias, torch::Tensor residual_delta,
    torch::Tensor alpha, torch::Tensor beta, torch::Tensor gamma,
    torch::Tensor residual_output, torch::Tensor cumulative_input,
    torch::Tensor previous_output, torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor output_positive, torch::Tensor output_negative,
    double activation_scale, int64_t rows, int64_t in_features,
    int64_t out_features, double threshold, int64_t qmin, int64_t qmax,
    bool initialize_state) {
  check_cuda_int32(positive, "positive");
  check_cuda_int32(negative, "negative");
  check_cuda_int32(packed_weight, "packed_weight");
  check_cuda_float(weight_scale, "weight_scale");
  check_cuda_float(residual_delta, "residual_delta");
  check_cuda_float(alpha, "alpha");
  check_cuda_float(beta, "beta");
  check_cuda_float(gamma, "gamma");
  check_cuda_float(residual_output, "residual_output");
  check_cuda_float(cumulative_input, "cumulative_input");
  check_cuda_float(previous_output, "previous_output");
  check_cuda_float(voltage, "voltage");
  check_cuda_float(tracer, "tracer");
  check_cuda_int32(output_positive, "output_positive");
  check_cuda_int32(output_negative, "output_negative");
  if (bias.has_value()) check_cuda_float(*bias, "bias");

  TORCH_CHECK(rows > 0 &&
                  rows <= std::numeric_limits<int>::max() - (BM - 1LL),
              "rows are outside the CUDA kernel range");
  TORCH_CHECK(in_features > 0 &&
                  in_features <=
                      std::numeric_limits<int>::max() / 8LL,
              "in_features are outside the CUDA kernel range");
  TORCH_CHECK(out_features == kOutputFeatures,
              "the prototype requires out_features=768");
  TORCH_CHECK(std::isfinite(activation_scale) &&
                  activation_scale >= 0.0 &&
                  std::isfinite(static_cast<float>(activation_scale)),
              "activation_scale must be finite, nonnegative float32");
  TORCH_CHECK(std::isfinite(threshold) && threshold > 0.0 &&
                  std::isfinite(static_cast<float>(threshold)),
              "threshold must be finite, positive float32");
  TORCH_CHECK(qmin <= 0 && qmax >= 0 && qmin <= qmax,
              "qmin/qmax must straddle zero");

  const int M = static_cast<int>(rows);
  const int K = static_cast<int>(in_features);
  const int N = static_cast<int>(out_features);
  const int Mpad = static_cast<int>(round_up(M, BM));
  const int Kpad = static_cast<int>(round_up(K, BK_BITS));
  const int output_padded_columns =
      static_cast<int>(round_up(N, BK_BITS));
  const int KW = Kpad / 32;
  const int64_t state_elements = (int64_t)M * N;
  const int64_t activation_words = (int64_t)Mpad * KW;
  const int64_t weight_words = (int64_t)N * KW;
  const int64_t output_words =
      (int64_t)Mpad * (output_padded_columns / 32);

  TORCH_CHECK(positive.numel() == activation_words &&
                  negative.numel() == activation_words,
              "packed activation storage is inconsistent");
  TORCH_CHECK(packed_weight.dim() == 2 &&
                  packed_weight.size(0) == kWeightPlanes &&
                  packed_weight.size(1) == weight_words,
              "packed W4 storage is inconsistent");
  TORCH_CHECK(weight_scale.numel() == N && alpha.numel() == N &&
                  beta.numel() == N && gamma.numel() == 1,
              "scale or DyHT parameter size is inconsistent");
  if (bias.has_value()) {
    TORCH_CHECK(bias->numel() == N, "bias size is inconsistent");
  }
  for (const auto& tensor :
       {residual_delta, residual_output, cumulative_input, previous_output,
        voltage, tracer}) {
    TORCH_CHECK(tensor.numel() == state_elements,
                "dense residual/state size is inconsistent");
  }
  TORCH_CHECK(output_positive.numel() == output_words &&
                  output_negative.numel() == output_words,
              "padded P/N output storage is inconsistent");

  const c10::cuda::CUDAGuard device_guard(positive.device());
  const auto device = positive.device();
  for (const auto& tensor :
       {negative, packed_weight, weight_scale, residual_delta, alpha, beta,
        gamma, residual_output, cumulative_input, previous_output, voltage,
        tracer, output_positive, output_negative}) {
    TORCH_CHECK(tensor.device() == device,
                "all tensors must share the packed activation device");
  }
  if (bias.has_value()) {
    TORCH_CHECK(bias->device() == device,
                "bias must share the packed activation device");
  }

  constexpr int kSharedBytes =
      (2 * kActivationWords + kWeightPlanes * FRAG_B_BLOCK) *
          sizeof(uint32_t) +
      kCtaRows * kCtaColumns * sizeof(float);
  static bool attribute_set = false;
  if (!attribute_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        w4_residual_dyht_stbif_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    attribute_set = true;
  }
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive.get_device());
  const dim3 grid(N / kCtaColumns, Mpad / kCtaRows);
  w4_residual_dyht_stbif_kernel
      <<<grid, N_THREADS, kSharedBytes, stream>>>(
          reinterpret_cast<const uint32_t*>(
              positive.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(
              negative.data_ptr<int32_t>()),
          reinterpret_cast<const uint32_t*>(
              packed_weight.data_ptr<int32_t>()),
          weight_scale.data_ptr<float>(),
          bias.has_value() ? bias->data_ptr<float>() : nullptr,
          residual_delta.data_ptr<float>(), alpha.data_ptr<float>(),
          beta.data_ptr<float>(), gamma.data_ptr<float>(),
          residual_output.data_ptr<float>(),
          cumulative_input.data_ptr<float>(),
          previous_output.data_ptr<float>(), voltage.data_ptr<float>(),
          tracer.data_ptr<float>(),
          reinterpret_cast<uint32_t*>(
              output_positive.data_ptr<int32_t>()),
          reinterpret_cast<uint32_t*>(
              output_negative.data_ptr<int32_t>()),
          M, N, output_padded_columns, K, KW,
          static_cast<float>(activation_scale),
          static_cast<float>(threshold), static_cast<float>(qmin),
          static_cast<float>(qmax), bias.has_value(), initialize_state);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
