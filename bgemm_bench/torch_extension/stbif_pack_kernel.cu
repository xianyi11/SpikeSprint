#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <limits>

namespace {

constexpr int kRowsPerCoarseTile = 128;
constexpr int kColumnsPerCoarseTile = 512;
constexpr int kRowsPerFineTile = 16;
constexpr int kColumnsPerFineTile = 256;
constexpr int kWordsPerCoarseRow = kColumnsPerCoarseTile / 32;
constexpr int kFragmentWords =
    kRowsPerCoarseTile * kWordsPerCoarseRow;
constexpr int kProducerThreads = 256;
constexpr int kLayoutIdentity = 0;
constexpr int kLayoutHeadsToChannels = 1;

int64_t round_up(int64_t value, int64_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

// Matches src/pack.cuh exactly. Each M128xK512 block is already laid out in
// the order consumed by mma.sync.m16n8k256 b1 fragments.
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

__global__ void stbif_pack_producer_kernel(
    const float* __restrict__ input_delta, float* __restrict__ voltage,
    float* __restrict__ tracer, float* __restrict__ spike,
    uint32_t* __restrict__ positive, uint32_t* __restrict__ negative,
    uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ positive_fine_flags,
    uint8_t* __restrict__ negative_fine_flags, int rows, int columns,
    int coarse_k_tiles, float threshold, float qmin, float qmax,
    int output_layout, int heads, int tokens, int head_dim,
    int64_t input_stride_0, int64_t input_stride_1,
    int64_t input_stride_2, int64_t input_stride_3,
    bool initialize_state, bool emit_dense, bool emit_fine) {
  const int fine_row_tile = blockIdx.y;
  const int fine_column_tile = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int fine_k_tiles = coarse_k_tiles * 2;
  __shared__ uint32_t warp_positive[8];
  __shared__ uint32_t warp_negative[8];
  uint32_t any_positive = 0;
  uint32_t any_negative = 0;

  // One warp produces one packed 32-bit word per iteration. Eight warps and
  // sixteen iterations cover an M16xK256 tile exactly once.
#pragma unroll
  for (int iteration = 0; iteration < 16; ++iteration) {
    const int item = warp + iteration * 8;
    const int row = fine_row_tile * kRowsPerFineTile + item / 8;
    const int word = fine_column_tile * 8 + item % 8;
    const int column = word * 32 + lane;
    int code = 0;
    if (row < rows && column < columns) {
      int64_t index;
      int64_t input_index;
      if (output_layout == kLayoutHeadsToChannels) {
        const int batch = row / tokens;
        const int token = row - batch * tokens;
        const int head = column / head_dim;
        const int dimension = column - head * head_dim;
        index = (((int64_t)batch * heads + head) * tokens + token) *
                    head_dim +
                dimension;
        input_index = (int64_t)batch * input_stride_0 +
                      (int64_t)head * input_stride_1 +
                      (int64_t)token * input_stride_2 +
                      (int64_t)dimension * input_stride_3;
      } else {
        index = (int64_t)row * columns + column;
        input_index = index;
      }
      const float old_voltage = initialize_state ? 0.5f : voltage[index];
      const float old_tracer = initialize_state ? 0.0f : tracer[index];
      const float accumulated =
          old_voltage + input_delta[input_index] / threshold;
      if (accumulated >= 1.0f && old_tracer < qmax) {
        code = 1;
      } else if (accumulated < 0.0f && old_tracer > qmin) {
        code = -1;
      }
      voltage[index] = accumulated - static_cast<float>(code);
      tracer[index] = old_tracer + static_cast<float>(code);
      if (emit_dense) spike[index] = static_cast<float>(code) * threshold;
    }

    const uint32_t positive_word =
        __ballot_sync(0xffffffffu, code > 0);
    const uint32_t negative_word =
        __ballot_sync(0xffffffffu, code < 0);
    if (emit_fine) {
      any_positive |= positive_word;
      any_negative |= negative_word;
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
          (int64_t)fine_row_tile * fine_k_tiles + fine_column_tile;
      positive_fine_flags[flag_index] = tile_positive != 0;
      negative_fine_flags[flag_index] = tile_negative != 0;
      fine_flags[flag_index] = (tile_positive | tile_negative) != 0;
    }
  }
}

// S7.5.1 standalone FC1 neuron path.  It deliberately mirrors the mature
// QKV ST-BIF state contract: FP16 normalized voltage, INT8 cumulative tracer,
// a precomputed FP16 reciprocal, and a compile-time T1/steady-state split.
// Keeping the fragment writer identical to the FP32 producer preserves the
// downstream FC2 packed-A2 contract exactly.
template <bool kInitializeState, bool kEmitDense, bool kEmitFine>
__global__ void stbif_pack_producer_half_kernel(
    const __half* __restrict__ input_delta, __half* __restrict__ voltage,
    int8_t* __restrict__ tracer, __half* __restrict__ spike,
    uint32_t* __restrict__ positive, uint32_t* __restrict__ negative,
    uint8_t* __restrict__ fine_flags,
    uint8_t* __restrict__ positive_fine_flags,
    uint8_t* __restrict__ negative_fine_flags, int rows, int columns,
    int coarse_k_tiles, __half inverse_threshold, __half threshold,
    int qmin, int qmax, int output_layout, int heads, int tokens,
    int head_dim, int64_t input_stride_0, int64_t input_stride_1,
    int64_t input_stride_2, int64_t input_stride_3) {
  const int fine_row_tile = blockIdx.y;
  const int fine_column_tile = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int fine_k_tiles = coarse_k_tiles * 2;
  __shared__ uint32_t warp_positive[8];
  __shared__ uint32_t warp_negative[8];
  uint32_t any_positive = 0;
  uint32_t any_negative = 0;
  const __half zero = __ushort_as_half(0x0000);
  const __half half = __ushort_as_half(0x3800);
  const __half one = __ushort_as_half(0x3c00);

#pragma unroll
  for (int iteration = 0; iteration < 16; ++iteration) {
    const int item = warp + iteration * 8;
    const int row = fine_row_tile * kRowsPerFineTile + item / 8;
    const int word = fine_column_tile * 8 + item % 8;
    const int column = word * 32 + lane;
    int code = 0;
    if (row < rows && column < columns) {
      int64_t index;
      int64_t input_index;
      if (output_layout == kLayoutHeadsToChannels) {
        const int batch = row / tokens;
        const int token = row - batch * tokens;
        const int head_index = column / head_dim;
        const int dimension = column - head_index * head_dim;
        index = (((int64_t)batch * heads + head_index) * tokens + token) *
                    head_dim +
                dimension;
        input_index = (int64_t)batch * input_stride_0 +
                      (int64_t)head_index * input_stride_1 +
                      (int64_t)token * input_stride_2 +
                      (int64_t)dimension * input_stride_3;
      } else {
        index = (int64_t)row * columns + column;
        input_index = index;
      }
      const __half old_voltage =
          kInitializeState ? half : voltage[index];
      const int old_tracer =
          kInitializeState ? 0 : static_cast<int>(tracer[index]);
      const __half accumulated = __hadd(
          old_voltage, __hmul(input_delta[input_index], inverse_threshold));
      if (__hge(accumulated, one) && old_tracer < qmax) {
        code = 1;
      } else if (__hlt(accumulated, zero) && old_tracer > qmin) {
        code = -1;
      }
      const __half code_half =
          code > 0 ? one : (code < 0 ? __hneg(one) : zero);
      voltage[index] = __hsub(accumulated, code_half);
      tracer[index] = static_cast<int8_t>(old_tracer + code);
      if constexpr (kEmitDense) {
        spike[index] = __hmul(code_half, threshold);
      }
    }

    const uint32_t positive_word =
        __ballot_sync(0xffffffffu, code > 0);
    const uint32_t negative_word =
        __ballot_sync(0xffffffffu, code < 0);
    if constexpr (kEmitFine) {
      any_positive |= positive_word;
      any_negative |= negative_word;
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

  if constexpr (kEmitFine) {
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
          (int64_t)fine_row_tile * fine_k_tiles + fine_column_tile;
      positive_fine_flags[flag_index] = tile_positive != 0;
      negative_fine_flags[flag_index] = tile_negative != 0;
      fine_flags[flag_index] = (tile_positive | tile_negative) != 0;
    }
  }
}

// Coarse occupancy and its compact K list span sixteen producer CTAs, so this
// is intentionally a second launch rather than an atomic in the producer.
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

void check_cuda_float(const torch::Tensor& tensor, const char* name,
                      bool require_contiguous = true) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32,
              name, " must have dtype float32");
  TORCH_CHECK(!require_contiguous || tensor.is_contiguous(), name,
              " must be contiguous");
}

void check_cuda_dtype(const torch::Tensor& tensor, torch::ScalarType dtype,
                      const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void stbif_pack_step_cuda(
    torch::Tensor input_delta, torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor spike, torch::Tensor positive, torch::Tensor negative,
    torch::Tensor coarse_flags, torch::Tensor fine_flags,
    torch::Tensor positive_fine_flags, torch::Tensor negative_fine_flags,
    torch::Tensor tile_list, torch::Tensor tile_count, double threshold,
    int64_t qmin, int64_t qmax, int64_t output_layout, bool initialize_state,
    bool emit_dense, bool emit_fine, bool build_coarse) {
  TORCH_CHECK(input_delta.is_cuda() &&
                  (input_delta.scalar_type() == torch::kFloat32 ||
                   input_delta.scalar_type() == torch::kFloat16),
              "input_delta must be CUDA float32 or float16");
  const bool fp16_state = input_delta.scalar_type() == torch::kFloat16;
  if (fp16_state) {
    check_cuda_dtype(voltage, torch::kFloat16, "voltage");
    check_cuda_dtype(tracer, torch::kInt8, "tracer");
    check_cuda_dtype(spike, torch::kFloat16, "spike");
    TORCH_CHECK(qmin >= std::numeric_limits<int8_t>::min() &&
                    qmax <= std::numeric_limits<int8_t>::max(),
                "FP16/INT8 ST-BIF qrange exceeds the INT8 tracer range");
  } else {
    check_cuda_float(voltage, "voltage");
    check_cuda_float(tracer, "tracer");
    check_cuda_float(spike, "spike");
  }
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
  TORCH_CHECK(input_delta.dim() >= 2 && input_delta.size(-1) > 0,
              "input_delta must have rank >=2 and a nonzero last dimension");
  TORCH_CHECK(input_delta.numel() == voltage.numel() &&
                  input_delta.numel() == tracer.numel() &&
                  input_delta.numel() == spike.numel(),
              "input/state/spike tensors must have matching element counts");
  TORCH_CHECK(std::isfinite(threshold) && threshold > 0.0,
              "threshold must be finite and positive");
  TORCH_CHECK(qmin <= 0 && qmax >= 0 && qmin <= qmax,
              "qmin/qmax must straddle zero");
  TORCH_CHECK(output_layout == kLayoutIdentity ||
                  output_layout == kLayoutHeadsToChannels,
              "unsupported output layout");
  TORCH_CHECK(output_layout != kLayoutHeadsToChannels || input_delta.dim() == 4,
              "heads_to_channels requires input shape [B,H,N,D]");
  TORCH_CHECK(input_delta.is_contiguous() ||
                  output_layout == kLayoutHeadsToChannels,
              "non-contiguous input is only supported for heads_to_channels");
  TORCH_CHECK(!build_coarse || emit_fine,
              "coarse metadata requires fine occupancy generation");
  TORCH_CHECK(input_delta.numel() / input_delta.size(-1) <=
                  std::numeric_limits<int>::max() &&
                  input_delta.size(-1) <= std::numeric_limits<int>::max(),
              "flattened input dimensions exceed the CUDA kernel range");

  const c10::cuda::CUDAGuard device_guard(input_delta.device());
  const auto device = input_delta.device();
  for (const auto& tensor :
       {voltage, tracer, spike, positive, negative, coarse_flags, fine_flags,
        positive_fine_flags, negative_fine_flags, tile_list, tile_count}) {
    TORCH_CHECK(tensor.device() == device,
                "all inputs, state, and workspace tensors must share a device");
  }

  int heads = 1;
  int tokens = 1;
  int head_dim = static_cast<int>(input_delta.size(-1));
  int rows;
  int columns;
  if (output_layout == kLayoutHeadsToChannels) {
    heads = static_cast<int>(input_delta.size(1));
    tokens = static_cast<int>(input_delta.size(2));
    rows = static_cast<int>(input_delta.size(0)) * tokens;
    columns = heads * head_dim;
  } else {
    rows = static_cast<int>(input_delta.numel() / input_delta.size(-1));
    columns = static_cast<int>(input_delta.size(-1));
  }
  const int padded_rows = static_cast<int>(round_up(rows, 128));
  const int padded_columns = static_cast<int>(round_up(columns, 512));
  const int coarse_row_tiles = padded_rows / 128;
  const int coarse_k_tiles = padded_columns / 512;
  const int fine_row_tiles = padded_rows / 16;
  const int fine_k_tiles = padded_columns / 256;
  const int64_t packed_words = (int64_t)padded_rows * (padded_columns / 32);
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
  const dim3 producer_grid(fine_k_tiles, fine_row_tiles);
  if (fp16_state) {
    const __half inverse_threshold =
        __float2half(static_cast<float>(1.0 / threshold));
    const __half threshold_half = __float2half(static_cast<float>(threshold));
#define LAUNCH_STBIF_HALF(INITIALIZE, DENSE, FINE)                         \
    stbif_pack_producer_half_kernel<INITIALIZE, DENSE, FINE>              \
        <<<producer_grid, kProducerThreads, 0, stream>>>(                  \
            reinterpret_cast<const __half*>(                              \
                input_delta.data_ptr<at::Half>()),                         \
            reinterpret_cast<__half*>(voltage.data_ptr<at::Half>()),      \
            tracer.data_ptr<int8_t>(),                                     \
            reinterpret_cast<__half*>(spike.data_ptr<at::Half>()),        \
            reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),    \
            reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),    \
            fine_flags.data_ptr<uint8_t>(),                               \
            positive_fine_flags.data_ptr<uint8_t>(),                      \
            negative_fine_flags.data_ptr<uint8_t>(), rows, columns,       \
            coarse_k_tiles, inverse_threshold, threshold_half,            \
            static_cast<int>(qmin), static_cast<int>(qmax),               \
            static_cast<int>(output_layout), heads, tokens, head_dim,     \
            input_delta.stride(0),                                         \
            output_layout == kLayoutHeadsToChannels                       \
                ? input_delta.stride(1)                                    \
                : 0,                                                       \
            output_layout == kLayoutHeadsToChannels                       \
                ? input_delta.stride(2)                                    \
                : 0,                                                       \
            output_layout == kLayoutHeadsToChannels                       \
                ? input_delta.stride(3)                                    \
                : 0)
    if (initialize_state) {
      if (emit_dense) {
        if (emit_fine) {
          LAUNCH_STBIF_HALF(true, true, true);
        } else {
          LAUNCH_STBIF_HALF(true, true, false);
        }
      } else if (emit_fine) {
        LAUNCH_STBIF_HALF(true, false, true);
      } else {
        LAUNCH_STBIF_HALF(true, false, false);
      }
    } else if (emit_dense) {
      if (emit_fine) {
        LAUNCH_STBIF_HALF(false, true, true);
      } else {
        LAUNCH_STBIF_HALF(false, true, false);
      }
    } else if (emit_fine) {
      LAUNCH_STBIF_HALF(false, false, true);
    } else {
      LAUNCH_STBIF_HALF(false, false, false);
    }
#undef LAUNCH_STBIF_HALF
  } else {
    stbif_pack_producer_kernel<<<producer_grid, kProducerThreads, 0, stream>>>(
        input_delta.data_ptr<float>(), voltage.data_ptr<float>(),
        tracer.data_ptr<float>(), spike.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
        fine_flags.data_ptr<uint8_t>(),
        positive_fine_flags.data_ptr<uint8_t>(),
        negative_fine_flags.data_ptr<uint8_t>(), rows, columns, coarse_k_tiles,
        static_cast<float>(threshold), static_cast<float>(qmin),
        static_cast<float>(qmax), static_cast<int>(output_layout), heads,
        tokens, head_dim, input_delta.stride(0),
        output_layout == kLayoutHeadsToChannels ? input_delta.stride(1) : 0,
        output_layout == kLayoutHeadsToChannels ? input_delta.stride(2) : 0,
        output_layout == kLayoutHeadsToChannels ? input_delta.stride(3) : 0,
        initialize_state, emit_dense, emit_fine);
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
