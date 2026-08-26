#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <torch/extension.h>

#include "stbif_vec4.cuh"

#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

namespace wmma = nvcuda::wmma;

template <typename T>
__device__ __forceinline__ float load_float(const T* values, int64_t index) {
  return static_cast<float>(values[index]);
}

template <>
__device__ __forceinline__ float load_float<__half>(
    const __half* values, int64_t index) {
  return __half2float(values[index]);
}

template <typename T>
__device__ __forceinline__ __half load_half(
    const T* values, int64_t index) {
  return __float2half_rn(load_float(values, index));
}

template <>
__device__ __forceinline__ __half load_half<__half>(
    const __half* values, int64_t index) {
  return values[index];
}

template <typename T>
__device__ __forceinline__ void store_float(
    T* values, int64_t index, float value) {
  values[index] = static_cast<T>(value);
}

template <bool kCompactInt16>
__device__ __forceinline__ int32_t load_av_state(
    const int32_t* values, int64_t index) {
  if constexpr (kCompactInt16) {
    return static_cast<int32_t>(
        reinterpret_cast<const int16_t*>(values)[index]);
  }
  return values[index];
}

template <bool kCompactInt16>
__device__ __forceinline__ void store_av_state(
    int32_t* values, int64_t index, int32_t value) {
  if constexpr (kCompactInt16) {
    reinterpret_cast<int16_t*>(values)[index] = static_cast<int16_t>(value);
  } else {
    values[index] = value;
  }
}

__device__ __forceinline__ uint32_t expand_attention_u2(uint8_t packed) {
  uint32_t expanded = 0;
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    expanded |= static_cast<uint32_t>((packed >> (item * 2)) & 0x3u)
                << (item * 8);
  }
  return expanded;
}

__device__ __forceinline__ uint8_t compact_attention_u2(uint32_t expanded) {
  uint8_t packed = 0;
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    packed |= static_cast<uint8_t>((expanded >> (item * 8)) & 0x3u)
              << (item * 2);
  }
  return packed;
}

template <>
__device__ __forceinline__ void store_float<__half>(
    __half* values, int64_t index, float value) {
  values[index] = __float2half_rn(value);
}

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kTile = 16;
constexpr int kVitTokensPadded = 208;
constexpr int kVitHeadDim = 64;
constexpr int kVitAvWarps = kVitHeadDim / kTile;
constexpr int kVitAvThreads = kVitAvWarps * kWarp;
constexpr int kPackRowsPerCoarseTile = 128;
constexpr int kPackColumnsPerCoarseTile = 512;
constexpr int kPackWordsPerCoarseRow = kPackColumnsPerCoarseTile / 32;
constexpr int kPackFragmentWords =
    kPackRowsPerCoarseTile * kPackWordsPerCoarseRow;
constexpr int kVitProjectionColumns = 12 * kVitHeadDim;
constexpr int kVitProjectionPaddedColumns = 1024;
constexpr int kVitProjectionWords = kVitProjectionColumns / 32;
constexpr int kVitProjectionPaddedWords =
    kVitProjectionPaddedColumns / 32;
constexpr int kVitProjectionCoarseKTiles =
    kVitProjectionPaddedColumns / kPackColumnsPerCoarseTile;

struct AttentionCutoffs {
  int positive[3];
  int negative[3];
};

// Matches src/pack.cuh and stbif_pack_kernel.cu exactly.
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

__device__ __forceinline__ int64_t packed_projection_offset(
    int row, int word) {
  const int64_t block =
      (int64_t)(row >> 7) * kVitProjectionCoarseKTiles + (word >> 4);
  return block * kPackFragmentWords +
         fragment_a_offset(row & 127, word & 15);
}

void check_cuda_contiguous(const torch::Tensor& tensor,
                           c10::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an invalid dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

__global__ void update_padded_states_kernel(
    const int8_t* __restrict__ q_frame,
    const int8_t* __restrict__ k_frame,
    const int8_t* __restrict__ v_frame, int8_t* __restrict__ q_state,
    int8_t* __restrict__ k_state, int8_t* __restrict__ v_state,
    int32_t* __restrict__ av_state,
    int batch_heads, int tokens, int tokens_padded, int head_dim,
    bool initialize_state) {
  const int state_tokens = initialize_state ? tokens_padded : tokens;
  const int64_t elements =
      (int64_t)batch_heads * state_tokens * head_dim;
  for (int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += (int64_t)blockDim.x * gridDim.x) {
    const int channel = (int)(index % head_dim);
    const int64_t row = index / head_dim;
    const int token = (int)(row % state_tokens);
    const int bh = (int)(row / state_tokens);
    const int64_t padded =
        ((int64_t)bh * tokens_padded + token) * head_dim + channel;
    if (initialize_state) {
      av_state[padded] = 0;
      if (token < tokens) {
        const int64_t frame =
            ((int64_t)bh * tokens + token) * head_dim + channel;
        q_state[padded] = q_frame[frame];
        k_state[padded] = k_frame[frame];
        v_state[padded] = v_frame[frame];
      } else {
        q_state[padded] = 0;
        k_state[padded] = 0;
        v_state[padded] = 0;
      }
    } else {
      q_state[padded] =
          (int8_t)((int)q_state[padded] + (int)q_frame[index]);
      k_state[padded] =
          (int8_t)((int)k_state[padded] + (int)k_frame[index]);
      v_state[padded] =
          (int8_t)((int)v_state[padded] + (int)v_frame[index]);
    }
  }
}

// C = Q K^T. Q is row-major and K^T is viewed as a column-major matrix
// without materializing a transpose. Each mma_sync becomes an integer Tensor
// Core instruction (IMMA in the generated SASS on Ada).
__global__ void qk_imma_kernel(const int8_t* __restrict__ q_state,
                               const int8_t* __restrict__ k_state,
                               int32_t* __restrict__ score,
                               int tokens_padded, int head_dim) {
  const int bh = (int)blockIdx.z;
  const int row0 = (int)blockIdx.y * kTile;
  const int col0 = (int)blockIdx.x * kTile;
  const int64_t frame_stride = (int64_t)tokens_padded * head_dim;
  const int64_t score_stride = (int64_t)tokens_padded * tokens_padded;
  const int8_t* q = q_state + (int64_t)bh * frame_stride;
  const int8_t* k = k_state + (int64_t)bh * frame_stride;
  int32_t* c = score + (int64_t)bh * score_stride;

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, int> c_frag;
  wmma::fill_fragment(c_frag, 0);
  for (int k0 = 0; k0 < head_dim; k0 += kTile) {
    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, signed char,
                   wmma::row_major>
        a_frag;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, signed char,
                   wmma::col_major>
        b_frag;
    wmma::load_matrix_sync(a_frag, q + (int64_t)row0 * head_dim + k0,
                           head_dim);
    // K[N,D] row-major is K^T[D,N] column-major with leading dimension D.
    wmma::load_matrix_sync(b_frag, k + (int64_t)col0 * head_dim + k0,
                           head_dim);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }
  wmma::store_matrix_sync(c + (int64_t)row0 * tokens_padded + col0,
                          c_frag, tokens_padded, wmma::mem_row_major);
}

__global__ void attention_neuron_kernel(
    const int32_t* __restrict__ score, int8_t* __restrict__ attention_state,
    int8_t* __restrict__ attention_frame, int batch_heads, int tokens,
    int tokens_padded, int64_t score_scale_num, int64_t score_scale_den,
    int attention_max, bool initialize_state) {
  const int state_tokens = initialize_state ? tokens_padded : tokens;
  const int64_t elements =
      (int64_t)batch_heads * state_tokens * state_tokens;
  for (int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += (int64_t)blockDim.x * gridDim.x) {
    const int j = (int)(index % state_tokens);
    const int64_t row = index / state_tokens;
    const int i = (int)(row % state_tokens);
    const int bh = (int)(row / state_tokens);
    const int64_t padded =
        ((int64_t)bh * tokens_padded + i) * tokens_padded + j;
    if (initialize_state && (i >= tokens || j >= tokens)) {
      attention_state[padded] = 0;
      continue;
    }
    const int tracer = initialize_state ? 0 : (int)attention_state[padded];
    const int64_t lhs = 2LL * score_scale_num * (int64_t)score[padded];
    const int64_t positive_boundary =
        score_scale_den * (int64_t)(2 * tracer + 1);
    const int64_t negative_boundary =
        score_scale_den * (int64_t)(2 * tracer - 1);
    int spike = 0;
    if (lhs >= positive_boundary && tracer < attention_max) {
      spike = 1;
    } else if (lhs < negative_boundary && tracer > 0) {
      spike = -1;
    }
    attention_state[padded] = (int8_t)(tracer + spike);
    const int64_t output_index =
        ((int64_t)bh * tokens + i) * tokens + j;
    attention_frame[output_index] = (int8_t)spike;
  }
}

// O = A V. Both operands use their persistent padded row-major layouts. The
// one-warp epilogue computes the delta against the previous cumulative AV and
// gathers only the real 197 rows into the public output.
template <typename FloatT>
__global__ void av_imma_legacy_kernel(
    const int8_t* __restrict__ attention_state,
    const int8_t* __restrict__ v_state, int32_t* __restrict__ av_state,
    int32_t* __restrict__ av_delta,
    FloatT* __restrict__ scaled_av_delta, float output_scale,
    int tokens, int tokens_padded, int head_dim, bool initialize_state) {
  const int bh = (int)blockIdx.z;
  const int row0 = (int)blockIdx.y * kTile;
  const int col0 = (int)blockIdx.x * kTile;
  const int64_t attention_stride =
      (int64_t)tokens_padded * tokens_padded;
  const int64_t frame_stride = (int64_t)tokens_padded * head_dim;
  const int8_t* a = attention_state + (int64_t)bh * attention_stride;
  const int8_t* v = v_state + (int64_t)bh * frame_stride;
  int32_t* previous = av_state + (int64_t)bh * frame_stride;

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, int> c_frag;
  wmma::fill_fragment(c_frag, 0);
  for (int k0 = 0; k0 < tokens_padded; k0 += kTile) {
    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, signed char,
                   wmma::row_major>
        a_frag;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, signed char,
                   wmma::row_major>
        b_frag;
    wmma::load_matrix_sync(a_frag,
                           a + (int64_t)row0 * tokens_padded + k0,
                           tokens_padded);
    wmma::load_matrix_sync(b_frag, v + (int64_t)k0 * head_dim + col0,
                           head_dim);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }

  __shared__ __align__(32) int32_t tile[kTile * kTile];
  wmma::store_matrix_sync(tile, c_frag, kTile, wmma::mem_row_major);
  __syncwarp();
  for (int item = threadIdx.x; item < kTile * kTile; item += kWarp) {
    const int local_row = item / kTile;
    const int local_col = item % kTile;
    const int row = row0 + local_row;
    const int col = col0 + local_col;
    const int64_t padded = (int64_t)row * head_dim + col;
    if (row < tokens && col < head_dim) {
      const int32_t current = tile[item];
      const int32_t old = initialize_state ? 0 : previous[padded];
      previous[padded] = current;
      const int64_t output_index =
          ((int64_t)bh * tokens + row) * head_dim + col;
      const int32_t delta = current - old;
      av_delta[output_index] = delta;
      store_float(
          scaled_av_delta, output_index, (float)delta * output_scale);
    } else if (initialize_state && col < head_dim) {
      previous[padded] = 0;
    }
  }
}

// ViT-B has D=64, so all four output-column tiles for one 16-row tile can
// share the same A tile. This preserves the per-output k0 accumulation order
// while reducing the CTA count by 4x and loading A only once per row tile.
__global__ __launch_bounds__(kVitAvThreads) void av_imma_grouped_vitb_kernel(
    const int8_t* __restrict__ attention_state,
    const int8_t* __restrict__ v_state, int32_t* __restrict__ av_state,
    int32_t* __restrict__ av_delta,
    float* __restrict__ scaled_av_delta, float output_scale,
    int tokens, bool initialize_state) {
  const int bh = (int)blockIdx.z;
  const int row0 = (int)blockIdx.y * kTile;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int col0 = warp * kTile;
  constexpr int64_t attention_stride =
      (int64_t)kVitTokensPadded * kVitTokensPadded;
  constexpr int64_t frame_stride =
      (int64_t)kVitTokensPadded * kVitHeadDim;
  const int8_t* a =
      attention_state + (int64_t)bh * attention_stride;
  const int8_t* v = v_state + (int64_t)bh * frame_stride;
  int32_t* previous = av_state + (int64_t)bh * frame_stride;

  __shared__ __align__(32)
      int8_t a_tile[kTile * kVitTokensPadded];
  __shared__ __align__(32)
      int32_t c_tiles[kVitAvWarps * kTile * kTile];
  constexpr int vector_bytes = sizeof(int4);
  constexpr int a_tile_vectors =
      (kTile * kVitTokensPadded) / vector_bytes;
  const int4* a_vectors = reinterpret_cast<const int4*>(
      a + (int64_t)row0 * kVitTokensPadded);
  int4* shared_vectors = reinterpret_cast<int4*>(a_tile);
  for (int item = threadIdx.x; item < a_tile_vectors;
       item += kVitAvThreads) {
    shared_vectors[item] = a_vectors[item];
  }
  __syncthreads();

  wmma::fragment<wmma::accumulator, kTile, kTile, kTile, int> c_frag;
  wmma::fill_fragment(c_frag, 0);
  for (int k0 = 0; k0 < kVitTokensPadded; k0 += kTile) {
    wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, signed char,
                   wmma::row_major>
        a_frag;
    wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, signed char,
                   wmma::row_major>
        b_frag;
    wmma::load_matrix_sync(a_frag, a_tile + k0, kVitTokensPadded);
    wmma::load_matrix_sync(
        b_frag, v + (int64_t)k0 * kVitHeadDim + col0, kVitHeadDim);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }

  int32_t* c_tile = c_tiles + warp * kTile * kTile;
  wmma::store_matrix_sync(
      c_tile, c_frag, kTile, wmma::mem_row_major);
  __syncwarp();
  for (int item = lane; item < kTile * kTile; item += kWarp) {
    const int local_row = item / kTile;
    const int local_col = item % kTile;
    const int row = row0 + local_row;
    const int col = col0 + local_col;
    const int64_t padded = (int64_t)row * kVitHeadDim + col;
    if (row < tokens) {
      const int32_t current = c_tile[item];
      const int32_t old = initialize_state ? 0 : previous[padded];
      previous[padded] = current;
      const int64_t output_index =
          ((int64_t)bh * tokens + row) * kVitHeadDim + col;
      const int32_t delta = current - old;
      av_delta[output_index] = delta;
      scaled_av_delta[output_index] = (float)delta * output_scale;
    } else if (initialize_state) {
      previous[padded] = 0;
    }
  }
}

// One timestep remains one externally observable state transition. For the
// fixed ViT-B geometry, one CTA owns an attention row tile and can therefore
// keep the newly quantized A row in shared memory until AV consumes it. QK,
// the attention neuron, and AV preserve the legacy per-output accumulation
// order while collapsing three dependent launches into one.
__device__ __forceinline__ void aa_mma16x8x64_s4(
    int (&accumulator)[4], const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(accumulator[0]), "+r"(accumulator[1]),
        "+r"(accumulator[2]), "+r"(accumulator[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

template <int kFusedWarps, bool kPackAfterAttn = false,
          bool kEmitAuxiliaryOutputs = true, typename FloatT = float,
          typename TracerT = FloatT, bool kExactCutoff = false,
          bool kPrunePadding = false, bool kDirectCumulative = false,
          bool kUseReciprocal = false, bool kPackedAfterState = false,
          bool kBiasFP16Math = false, bool kBiasExactCutoff = false,
          bool kVec4STBIF = false, bool kS10InitializeState = false,
          bool kS4TensorCore = false, bool kCompactAVInt16 = false,
          bool kCompactAttentionU2 = false,
          bool kInitPositiveCutoffOnly = false,
          int kRowTilesPerCTA = 1,
          int kAttentionTokens = 197,
          int kAttentionTokensPadded = kVitTokensPadded>
__global__ __launch_bounds__(kFusedWarps * kWarp) void
aa_row_fused_vitb_kernel(
    const int8_t* __restrict__ q_state,
    const int8_t* __restrict__ k_state,
    const int8_t* __restrict__ v_state,
    const uint8_t* __restrict__ qk_s4,
    const uint8_t* __restrict__ v_s4_t,
    int32_t* __restrict__ score,
    int8_t* __restrict__ attention_state,
    int32_t* __restrict__ av_state,
    int8_t* __restrict__ attention_frame,
    int32_t* __restrict__ av_delta,
    FloatT* __restrict__ scaled_av_delta, float output_scale, int tokens,
    int64_t score_scale_num, int64_t score_scale_den, int attention_max,
    __half score_scale_fp16,
    bool initialize_state, FloatT* __restrict__ after_attn_voltage,
    TracerT* __restrict__ after_attn_tracer,
    uint32_t* __restrict__ after_attn_packed_state,
    uint32_t* __restrict__ packed_positive,
    uint32_t* __restrict__ packed_negative,
    const FloatT* __restrict__ attention_bias_prefix,
    const FloatT* __restrict__ after_attn_bias,
    const int32_t* __restrict__ attention_bias_cutoffs,
    float after_attn_threshold, float after_attn_reciprocal,
    int after_attn_qmin, int after_attn_qmax,
    int batch, int heads, bool emit_av_delta,
    bool emit_scaled_av_delta, AttentionCutoffs cutoffs,
    bool has_bias_allocation) {
  const int bh = (int)blockIdx.z;
  const int physical_warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  static_assert(kRowTilesPerCTA == 1 || kRowTilesPerCTA == 2,
                "AA supports one or two M16 row tiles per CTA");
  static_assert(kFusedWarps % kRowTilesPerCTA == 0,
                "AA warp groups must divide the CTA evenly");
  constexpr int kWarpsPerRowTile = kFusedWarps / kRowTilesPerCTA;
  const int row_tile_in_cta = physical_warp / kWarpsPerRowTile;
  const int warp = physical_warp - row_tile_in_cta * kWarpsPerRowTile;
  const int local_thread = warp * kWarp + lane;
  const int row_tile =
      static_cast<int>(blockIdx.y) * kRowTilesPerCTA + row_tile_in_cta;
  static_assert(kAttentionTokens > 0 &&
                    kAttentionTokens <= kAttentionTokensPadded,
                "AA token specialization is invalid");
  static_assert(kAttentionTokensPadded % kTile == 0,
                "AA padded tokens must be M16 aligned");
  constexpr int kVitRowTiles = kAttentionTokensPadded / kTile;
  const bool row_tile_valid = row_tile < kVitRowTiles;
  const int row0 = row_tile * kTile;
  const int head = bh % heads;
  static_assert(
      kFusedWarps == 4 || kFusedWarps == 8 || kFusedWarps == 16,
      "supported fused AA warp counts are 4, 8, and 16");
  static_assert(
      !kS10InitializeState || kVec4STBIF,
      "compile-time init state is reserved for the S10 vec4 path");
  static_assert(!kS4TensorCore ||
                    ((kFusedWarps == 8 || kFusedWarps == 16) &&
                     kPackAfterAttn && kVec4STBIF && kBiasExactCutoff &&
                     !kEmitAuxiliaryOutputs),
                "S10.3 INT4 AA requires the production mode-13 contract");
  static_assert(!kCompactAVInt16 || kS4TensorCore,
                "compact AV state is only valid for the signed-INT4 AA path");
  static_assert(!kCompactAttentionU2 || kS4TensorCore,
                "compact attention state requires the signed-INT4 AA path");
  static_assert(!kInitPositiveCutoffOnly ||
                    (kCompactAttentionU2 && kS10InitializeState),
                "the positive-only cutoff table is an init-only specialization");
  static_assert(kRowTilesPerCTA == 1 ||
                    (kS4TensorCore && kFusedWarps == 16 &&
                     kWarpsPerRowTile == 8),
                "M32 AA requires two independent 8-warp INT4 groups");
  // M197 keeps the established S10 fused-FP32 tail. Large-M deployment must
  // match the previous generic high-resolution path, whose materialized
  // FP16 AA delta, bias add, reciprocal, and voltage update each round at
  // the same half-precision boundaries.
  constexpr bool kStandaloneFP16Tail =
      kS4TensorCore && kAttentionTokensPadded > kVitTokensPadded &&
      std::is_same<FloatT, __half>::value;
  // Mode 13 launches distinct init and steady template instances. Other
  // modes retain the runtime state transition used by the legacy API.
  const bool state_is_initializing =
      kVec4STBIF ? kS10InitializeState : initialize_state;
  constexpr int kColumnTiles = kAttentionTokensPadded / kTile;
  constexpr int64_t frame_stride =
      (int64_t)kAttentionTokensPadded * kVitHeadDim;
  constexpr int64_t attention_stride =
      (int64_t)kAttentionTokensPadded * kAttentionTokensPadded;
  const int8_t* q = q_state + (int64_t)bh * frame_stride;
  const int8_t* k = k_state + (int64_t)bh * frame_stride;
  const int8_t* v = v_state + (int64_t)bh * frame_stride;
  int32_t* score_bh = score + (int64_t)bh * attention_stride;
  int8_t* attention_bh =
      attention_state + (int64_t)bh * attention_stride;
  constexpr int64_t kCompactAttentionStride =
      (kAttentionTokensPadded / kTile) *
      (kAttentionTokensPadded / 8) * kWarp;
  uint8_t* compact_attention_bh =
      reinterpret_cast<uint8_t*>(attention_state) +
      (int64_t)bh * kCompactAttentionStride;
  const int64_t av_bh_offset = (int64_t)bh * frame_stride;

  constexpr int kS4AVK =
      ((kAttentionTokens + 63) / 64) * 64;
  // M32 mode pairs two row tiles from the same head. Stage K/V once per CTA
  // so both 8-warp groups reuse the exact same fragments instead of issuing
  // duplicate global loads. The M16 production path keeps register ping-pong,
  // where a full-resident copy has no cross-row reuse and was measured slower.
  constexpr bool kS4FullResident = kRowTilesPerCTA == 2;
  constexpr bool kS4AsyncSharedPipeline = false;
  constexpr int kS4QKWaveRows = kFusedWarps * 8;
  constexpr int kS4QKStageBytes = kS4QKWaveRows * kVitHeadDim / 2;
  // AV rounds the real token extent to K32. The remaining half-byte, K32,
  // and producer K64 padding is identically zero.
  constexpr int kS4AttentionK =
      ((kAttentionTokens + 31) / 32) * 32;
  constexpr int kS4AttentionStrideBytes = kS4AttentionK / 2;
  constexpr int kS4QStrideBytes = 48;
  constexpr int kATileBytes =
      kS4TensorCore ? kTile * kS4AttentionStrideBytes
                    : kTile * kAttentionTokensPadded;
  constexpr int kAccumulatorTilesPerRow =
      kS4TensorCore ? kVitAvWarps : kWarpsPerRowTile;
  __shared__ __align__(32)
      uint8_t a_tile_storage_all[kRowTilesPerCTA][kATileBytes];
  __shared__ __align__(32)
      uint8_t q_s4_shared_all
          [kRowTilesPerCTA][kS4TensorCore ? kTile * kS4QStrideBytes : 1];
  using CutoffSharedT = typename std::conditional<
      kInitPositiveCutoffOnly, int16_t, int32_t>::type;
  // For N=1601/3061 the full cutoff table would consume 19/36 KiB per CTA.
  // It is shared by every row CTA and stays hot in L2, so high-resolution
  // specializations read it directly from global memory instead.
  constexpr bool kGlobalAttentionCutoffs =
      kAttentionTokensPadded > kVitTokensPadded;
  __shared__ __align__(32) CutoffSharedT attention_cutoffs_shared[
      kS4TensorCore && !kGlobalAttentionCutoffs
          ? (kInitPositiveCutoffOnly ? kAttentionTokensPadded
                                     : kAttentionTokensPadded * 3)
          : 1];
  // Rejected cp.async/full-resident candidates retain compile-time-dead
  // storage declarations for reproducible ablations. The accepted path uses
  // register ping-pong for the non-reused K/V fragments instead.
  __shared__ __align__(32) uint8_t v_s4_stages[
      kS4TensorCore && kS4AsyncSharedPipeline
          ? 2 * kVitHeadDim * (64 / 2)
          : 1];
  __shared__ __align__(32) uint8_t k_s4_large_stages[
      kS4TensorCore && kS4AsyncSharedPipeline && kFusedWarps == 16
          ? 2 * kS4QKStageBytes
          : 1];
  __shared__ __align__(32) uint8_t init_k_s4[
      kS4TensorCore && kS4FullResident
          ? kAttentionTokensPadded * kVitHeadDim / 2
          : 1];
  __shared__ __align__(32) uint8_t init_v_s4_t[
      kS4TensorCore && kS4FullResident
          ? kVitHeadDim * kS4AVK / 2
          : 1];
  using AVSharedT = typename std::conditional<
      kCompactAVInt16, int16_t, int32_t>::type;
  __shared__ __align__(32)
      AVSharedT c_tiles_all
          [kRowTilesPerCTA][kAccumulatorTilesPerRow * kTile * kTile];
  __shared__ uint32_t packed_positive_halves_all
      [kRowTilesPerCTA][kVitAvWarps][kTile];
  __shared__ uint32_t packed_negative_halves_all
      [kRowTilesPerCTA][kVitAvWarps][kTile];
  uint8_t* a_tile_storage = a_tile_storage_all[row_tile_in_cta];
  uint8_t* q_s4_shared = q_s4_shared_all[row_tile_in_cta];
  int8_t* a_tile = reinterpret_cast<int8_t*>(a_tile_storage);
  AVSharedT* c_tiles = c_tiles_all[row_tile_in_cta];
  uint32_t (*packed_positive_halves)[kTile] =
      packed_positive_halves_all[row_tile_in_cta];
  uint32_t (*packed_negative_halves)[kTile] =
      packed_negative_halves_all[row_tile_in_cta];
  AVSharedT* c_tile =
      c_tiles + (kS4TensorCore ? (warp & (kVitAvWarps - 1)) : warp) *
                    kTile * kTile;

  if constexpr (!kS4TensorCore) {
  for (int column_tile = warp; column_tile < kColumnTiles;
       column_tile += kFusedWarps) {
    const int col0 = column_tile * kTile;
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, int> c_frag;
    wmma::fill_fragment(c_frag, 0);
    for (int k0 = 0; k0 < kVitHeadDim; k0 += kTile) {
      wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, signed char,
                     wmma::row_major>
          q_frag;
      wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, signed char,
                     wmma::col_major>
          k_frag;
      wmma::load_matrix_sync(
          q_frag, q + (int64_t)row0 * kVitHeadDim + k0, kVitHeadDim);
      wmma::load_matrix_sync(
          k_frag, k + (int64_t)col0 * kVitHeadDim + k0, kVitHeadDim);
      wmma::mma_sync(c_frag, q_frag, k_frag, c_frag);
    }
    wmma::store_matrix_sync(
        c_tile, c_frag, kTile, wmma::mem_row_major);
    __syncwarp();
    if constexpr (kVec4STBIF) {
      // A lane owns eight QK outputs at one column and alternating rows.
      // Preserve that warp layout, but update each group of four INT8
      // attention tracers with the common packed-byte ST-BIF primitive.
      static_assert(
          kBiasExactCutoff,
          "vec4 attention state requires the exact INT32 cutoff path");
      constexpr int kGroup = 4;
#pragma unroll 1
      for (int base_item = lane; base_item < kTile * kTile;
           base_item += kGroup * kWarp) {
        uint32_t trace_bits = 0;
        uint32_t positive_candidates = 0;
        uint32_t negative_candidates = 0;
        uint32_t active_bytes = 0;
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
          const int item = base_item + g * kWarp;
          const int local_row = item / kTile;
          const int local_col = item % kTile;
          const int row = row0 + local_row;
          const int col = col0 + local_col;
          const int64_t padded =
              (int64_t)row * kAttentionTokensPadded + col;
          const int current_score = c_tile[item];
          if constexpr (kEmitAuxiliaryOutputs) {
            score_bh[padded] = current_score;
          }
          const bool active = row < tokens && col < tokens;
          int tracer = 0;
          if constexpr (!kS10InitializeState) {
            if (active) tracer = static_cast<int>(attention_bh[padded]);
          }
          const int shift = g * 8;
          if constexpr (!kS10InitializeState) {
            trace_bits |= static_cast<uint32_t>(
                              static_cast<uint8_t>(tracer))
                          << shift;
          }
          active_bytes |=
              ((0u - static_cast<uint32_t>(active)) & 0xffu) << shift;
          if (active) {
            const uint32_t packed_cutoffs = static_cast<uint32_t>(
                attention_bias_cutoffs[col * 3 + tracer]);
            const int positive_cutoff =
                static_cast<int16_t>(packed_cutoffs & 0xffffu);
            positive_candidates |=
                ((0u - static_cast<uint32_t>(
                           current_score >= positive_cutoff)) &
                 0xffu)
                << shift;
            if constexpr (!kS10InitializeState) {
              const int negative_cutoff =
                  static_cast<int16_t>(packed_cutoffs >> 16);
              negative_candidates |=
                  ((0u - static_cast<uint32_t>(
                             current_score < negative_cutoff)) &
                   0xffu)
                  << shift;
            }
          }
        }
        stbif_vec4::TraceUpdate state_update;
        if constexpr (kS10InitializeState) {
          // At T1 trace is exactly zero, so a negative spike is impossible.
          // Keep only the positive candidate/code; the updated tracer and
          // emitted attention code are the same packed 0/1 bytes.
          const uint32_t positive = positive_candidates & active_bytes;
          const uint32_t codes = positive & stbif_vec4::kByteLsb;
          state_update = {positive, 0u, codes, codes};
        } else {
          state_update = stbif_vec4::update_trace(
              trace_bits, positive_candidates, negative_candidates,
              0, attention_max, active_bytes);
        }
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
          const int item = base_item + g * kWarp;
          const int local_row = item / kTile;
          const int local_col = item % kTile;
          const int row = row0 + local_row;
          const int col = col0 + local_col;
          const int64_t padded =
              (int64_t)row * kAttentionTokensPadded + col;
          const int8_t next_tracer =
              stbif_vec4::byte_as_int8(state_update.trace, g);
          const int8_t spike =
              stbif_vec4::byte_as_int8(state_update.codes, g);
          const bool active = row < tokens && col < tokens;
          if (active) {
            if constexpr (kEmitAuxiliaryOutputs) {
              const int64_t output_index =
                  ((int64_t)bh * tokens + row) * tokens + col;
              attention_frame[output_index] = spike;
            }
          }
          if (active || state_is_initializing || !kPrunePadding) {
            attention_bh[padded] = next_tracer;
          }
          a_tile[(int64_t)local_row * kAttentionTokensPadded + col] =
              next_tracer;
        }
      }
    } else {
      for (int item = lane; item < kTile * kTile; item += kWarp) {
        const int local_row = item / kTile;
        const int local_col = item % kTile;
        const int row = row0 + local_row;
        const int col = col0 + local_col;
        const int64_t padded =
            (int64_t)row * kAttentionTokensPadded + col;
        const int current_score = c_tile[item];
        if constexpr (kEmitAuxiliaryOutputs) {
          score_bh[padded] = current_score;
        }

        int tracer = 0;
        int spike = 0;
        const bool active = row < tokens && col < tokens;
        if (active) {
          tracer = state_is_initializing ? 0 : (int)attention_bh[padded];
          if (has_bias_allocation) {
            if constexpr (kBiasExactCutoff) {
              const uint32_t packed_cutoffs = static_cast<uint32_t>(
                  attention_bias_cutoffs[col * 3 + tracer]);
              const int positive_cutoff =
                  static_cast<int16_t>(packed_cutoffs & 0xffffu);
              const int negative_cutoff =
                  static_cast<int16_t>(packed_cutoffs >> 16);
              if (current_score >= positive_cutoff &&
                  tracer < attention_max) {
                spike = 1;
              } else if (
                  current_score < negative_cutoff && tracer > 0) {
                spike = -1;
              }
            } else {
            float normalized_score;
            if constexpr (kBiasFP16Math) {
              const __half normalized_score_fp16 = __hfma(
                  __int2half_rn(current_score), score_scale_fp16,
                  load_half(attention_bias_prefix, col));
              normalized_score = __half2float(normalized_score_fp16);
            } else {
              normalized_score = __fadd_rn(
                  __fdiv_rn(
                      __fmul_rn(
                          static_cast<float>(score_scale_num),
                          __int2float_rn(current_score)),
                      static_cast<float>(score_scale_den)),
                  load_float(attention_bias_prefix, col));
            }
            if (
                normalized_score >= static_cast<float>(tracer) + 0.5f &&
                tracer < attention_max) {
              spike = 1;
            } else if (
                normalized_score < static_cast<float>(tracer) - 0.5f &&
                tracer > 0) {
              spike = -1;
            }
            }
          } else if constexpr (kExactCutoff) {
            if (current_score >= cutoffs.positive[tracer] &&
                tracer < attention_max) {
              spike = 1;
            } else if (
                current_score < cutoffs.negative[tracer] && tracer > 0) {
              spike = -1;
            }
          } else {
            const int64_t lhs =
                2LL * score_scale_num * (int64_t)current_score;
            const int64_t positive_boundary =
                score_scale_den * (int64_t)(2 * tracer + 1);
            const int64_t negative_boundary =
                score_scale_den * (int64_t)(2 * tracer - 1);
            if (lhs >= positive_boundary && tracer < attention_max) {
              spike = 1;
            } else if (lhs < negative_boundary && tracer > 0) {
              spike = -1;
            }
          }
          tracer += spike;
          if constexpr (kEmitAuxiliaryOutputs) {
            const int64_t output_index =
                ((int64_t)bh * tokens + row) * tokens + col;
            attention_frame[output_index] = (int8_t)spike;
          }
        }
        if (active || state_is_initializing || !kPrunePadding) {
          attention_bh[padded] = (int8_t)tracer;
        }
        a_tile[(int64_t)local_row * kAttentionTokensPadded + col] =
            (int8_t)tracer;
      }
    }
    __syncwarp();
  }
  } else {
    // The producer already supplies signed-s4 Q/K. One warp owns one N8 QK
    // tile at a time; Q's K64 fragment is reused while K advances across N.
    const int safe_row0 = row_tile_valid ? row0 : 0;
    const uint8_t* q_s4_global =
        qk_s4 + ((int64_t)bh * kAttentionTokensPadded + safe_row0) * 32;
    const uint8_t* k_s4 =
        qk_s4 + (int64_t)batch * heads * kAttentionTokensPadded * 32 +
        (int64_t)bh * kAttentionTokensPadded * 32;
    if constexpr (kS4FullResident) {
      // The init path has little state arithmetic to hide repeated CTA
      // barriers.  Load its complete 6.5-KiB K and 8-KiB V operands once,
      // then reuse them through QK and AV without stage transitions.
      constexpr int kKBytes = kAttentionTokensPadded * kVitHeadDim / 2;
      constexpr int kVBytes = kVitHeadDim * kS4AVK / 2;
      for (int offset = threadIdx.x * 16; offset < kKBytes;
           offset += blockDim.x * 16) {
        __pipeline_memcpy_async(init_k_s4 + offset, k_s4 + offset, 16);
      }
      const uint8_t* v_s4_bh =
          v_s4_t + (int64_t)bh * kVitHeadDim * (kS4AVK / 2);
      for (int offset = threadIdx.x * 16; offset < kVBytes;
           offset += blockDim.x * 16) {
        __pipeline_memcpy_async(init_v_s4_t + offset, v_s4_bh + offset, 16);
      }
      __pipeline_commit();
    }
    constexpr int kRealAttentionBytes = (kAttentionTokens + 1) / 2;
    constexpr int kAttentionPaddingBytes =
        kS4AttentionStrideBytes - kRealAttentionBytes;
    if (row_tile_valid) {
      for (int byte = local_thread;
           byte < kTile * kAttentionPaddingBytes;
           byte += kWarpsPerRowTile * kWarp) {
        const int row = byte / kAttentionPaddingBytes;
        const int padding_byte = byte - row * kAttentionPaddingBytes;
        a_tile_storage[row * kS4AttentionStrideBytes + kRealAttentionBytes +
                       padding_byte] = 0;
      }
    } else {
      for (int byte = local_thread; byte < kATileBytes;
           byte += kWarpsPerRowTile * kWarp) {
        a_tile_storage[byte] = 0;
      }
    }
    if constexpr (!kS10InitializeState) {
    if (row_tile_valid && local_thread < kTile * 8) {
      const int q_row = local_thread >> 3;
      const int q_word = local_thread & 7;
      *reinterpret_cast<uint32_t*>(
          q_s4_shared + q_row * kS4QStrideBytes + q_word * 4) =
          *reinterpret_cast<const uint32_t*>(
              q_s4_global + q_row * 32 + q_word * 4);
    }
    }
    if constexpr (!kGlobalAttentionCutoffs) {
      if constexpr (kInitPositiveCutoffOnly) {
        for (int col = threadIdx.x; col < kAttentionTokensPadded;
             col += blockDim.x) {
          attention_cutoffs_shared[col] =
              col < tokens
                  ? static_cast<int16_t>(static_cast<uint32_t>(
                        attention_bias_cutoffs[col * 3]) & 0xffffu)
                  : 0;
        }
      } else {
        for (int item = threadIdx.x; item < kAttentionTokensPadded * 3;
             item += blockDim.x) {
          attention_cutoffs_shared[item] =
              item < tokens * 3 ? attention_bias_cutoffs[item] : 0;
        }
      }
    }
    if constexpr (kS4FullResident) {
      __pipeline_wait_prior(0);
    }
    __syncthreads();
    constexpr int kQKNTiles = (kAttentionTokens + 7) / 8;
    constexpr int kCompactNTiles = kAttentionTokensPadded / 8;
    const int group = lane >> 2;
    const int k_lane = lane & 3;
    uint32_t q_fragment[4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (!row_tile_valid) {
        q_fragment[half * 2] = 0;
        q_fragment[half * 2 + 1] = 0;
      } else if constexpr (kS10InitializeState) {
        q_fragment[half * 2] = *reinterpret_cast<const uint32_t*>(
            q_s4_global + (int64_t)group * 32 + half * 16 + k_lane * 4);
        q_fragment[half * 2 + 1] = *reinterpret_cast<const uint32_t*>(
            q_s4_global + (int64_t)(group + 8) * 32 + half * 16 +
            k_lane * 4);
      } else {
        q_fragment[half * 2] = *reinterpret_cast<const uint32_t*>(
            q_s4_shared + (int64_t)group * kS4QStrideBytes + half * 16 +
            k_lane * 4);
        q_fragment[half * 2 + 1] = *reinterpret_cast<const uint32_t*>(
            q_s4_shared + (int64_t)(group + 8) * kS4QStrideBytes + half * 16 +
            k_lane * 4);
      }
    }
    // K has no cross-warp reuse: each N8 fragment belongs to one warp. Keep
    // two fragments in registers and issue the next global load before the
    // current MMA/state update, avoiding CTA-wide pipeline barriers.
    uint32_t k_fragments[2][2];
    auto load_k_fragment = [&](int n8, int stage) {
      if (row_tile_valid && n8 < kQKNTiles) {
        const uint8_t* k_source =
            kS4FullResident ? init_k_s4 : k_s4;
        const uint8_t* k_fragment =
            k_source + (((int64_t)n8 * 2) * 32) * sizeof(uint32_t);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          k_fragments[stage][half] = *reinterpret_cast<const uint32_t*>(
              k_fragment + (half * 32 + lane) * sizeof(uint32_t));
        }
      } else {
        k_fragments[stage][0] = 0;
        k_fragments[stage][1] = 0;
      }
    };
    load_k_fragment(warp, 0);
    constexpr int kQKWaves =
        (kQKNTiles + kWarpsPerRowTile - 1) / kWarpsPerRowTile;
    uint32_t* attention_lane_words =
        reinterpret_cast<uint32_t*>(attention_bh);
    if constexpr (kS10InitializeState) {
      if (row_tile_valid) {
        for (int item = local_thread;
             item < (kCompactNTiles - kQKNTiles) * kWarp;
             item += kWarpsPerRowTile * kWarp) {
          const int n8 = kQKNTiles + item / kWarp;
          const int state_lane = item & (kWarp - 1);
          const int64_t padding_index =
              (((int64_t)row_tile * kCompactNTiles + n8) * kWarp +
               state_lane);
          if constexpr (kCompactAttentionU2) {
            compact_attention_bh[padding_index] = 0;
          } else {
            attention_lane_words[padding_index] = 0;
          }
        }
      }
    }
#pragma unroll
    for (int wave = 0; wave < kQKWaves; ++wave) {
      const int n8 = warp + wave * kWarpsPerRowTile;
      const int next_n8 = n8 + kWarpsPerRowTile;
      if (wave + 1 < kQKWaves) {
        load_k_fragment(next_n8, (wave + 1) & 1);
      }
      if (row_tile_valid && n8 < kQKNTiles) {
        const int col0 = n8 * 8;
        int accumulator[4] = {0, 0, 0, 0};
        aa_mma16x8x64_s4(
            accumulator, q_fragment, k_fragments[wave & 1]);
        const int64_t lane_word_index =
            (((int64_t)row_tile * kCompactNTiles + n8) * kWarp + lane);
        uint32_t trace_bits = 0;
        if constexpr (!kS10InitializeState) {
          if constexpr (kCompactAttentionU2) {
            trace_bits =
                expand_attention_u2(compact_attention_bh[lane_word_index]);
          } else {
            trace_bits = attention_lane_words[lane_word_index];
          }
        }
        uint32_t positive_candidates = 0;
        uint32_t negative_candidates = 0;
        uint32_t active_bytes = 0;
#pragma unroll
        for (int item = 0; item < 4; ++item) {
          const int row_half = item >> 1;
          const int col_item = item & 1;
          const int row = row0 + group + row_half * 8;
          const int col = col0 + 2 * k_lane + col_item;
          const bool active = row < tokens && col < tokens;
          int tracer = 0;
          if constexpr (!kS10InitializeState) {
            tracer = static_cast<int8_t>(trace_bits >> (item * 8));
          }
          active_bytes |=
              ((0u - static_cast<uint32_t>(active)) & 0xffu) << (item * 8);
          if (active) {
            uint32_t packed_cutoffs = 0;
            int positive_cutoff = 0;
            if constexpr (kInitPositiveCutoffOnly) {
              positive_cutoff = kGlobalAttentionCutoffs
                  ? static_cast<int16_t>(static_cast<uint32_t>(
                        attention_bias_cutoffs[col * 3]) & 0xffffu)
                  : attention_cutoffs_shared[col];
            } else {
              packed_cutoffs = static_cast<uint32_t>(
                  kGlobalAttentionCutoffs
                      ? attention_bias_cutoffs[col * 3 + tracer]
                      : attention_cutoffs_shared[col * 3 + tracer]);
              positive_cutoff =
                  static_cast<int16_t>(packed_cutoffs & 0xffffu);
            }
            positive_candidates |=
                ((0u - static_cast<uint32_t>(
                           accumulator[item] >= positive_cutoff)) &
                 0xffu)
                << (item * 8);
            if constexpr (!kS10InitializeState) {
              const int negative_cutoff =
                  static_cast<int16_t>(packed_cutoffs >> 16);
              negative_candidates |=
                  ((0u - static_cast<uint32_t>(
                             accumulator[item] < negative_cutoff)) &
                   0xffu)
                  << (item * 8);
            }
          }
        }
        stbif_vec4::TraceUpdate state_update;
        if constexpr (kS10InitializeState) {
          const uint32_t positive = positive_candidates & active_bytes;
          const uint32_t codes = positive & stbif_vec4::kByteLsb;
          state_update = {positive, 0u, codes, codes};
      } else {
        state_update = stbif_vec4::update_trace(
              trace_bits, positive_candidates, negative_candidates, 0,
            attention_max, active_bytes);
      }
      if constexpr (kCompactAttentionU2) {
        compact_attention_bh[lane_word_index] =
            compact_attention_u2(state_update.trace);
      } else {
        attention_lane_words[lane_word_index] = state_update.trace;
      }
#pragma unroll
      for (int row_half = 0; row_half < 2; ++row_half) {
          const int local_row = group + row_half * 8;
          const int row = row0 + local_row;
          const int col_a = col0 + 2 * k_lane;
          const int item = row_half * 2;
          const int8_t trace0 =
              stbif_vec4::byte_as_int8(state_update.trace, item);
          const int8_t trace1 =
              stbif_vec4::byte_as_int8(state_update.trace, item + 1);
          a_tile_storage[(int64_t)local_row * kS4AttentionStrideBytes +
                         col0 / 2 +
                         k_lane] =
              static_cast<uint8_t>(trace0 & 0x0f) |
              static_cast<uint8_t>((trace1 & 0x0f) << 4);
        }
      }
    }
  }
  __syncthreads();

  if constexpr (!kS4TensorCore) {
  if (warp < kVitAvWarps) {
    const int col0 = warp * kTile;
    wmma::fragment<wmma::accumulator, kTile, kTile, kTile, int> av_frag;
    wmma::fill_fragment(av_frag, 0);
    for (int k0 = 0; k0 < kAttentionTokensPadded; k0 += kTile) {
      wmma::fragment<wmma::matrix_a, kTile, kTile, kTile, signed char,
                     wmma::row_major>
          a_frag;
      wmma::fragment<wmma::matrix_b, kTile, kTile, kTile, signed char,
                     wmma::row_major>
          v_frag;
      wmma::load_matrix_sync(
          a_frag, a_tile + k0, kAttentionTokensPadded);
      wmma::load_matrix_sync(
          v_frag, v + (int64_t)k0 * kVitHeadDim + col0, kVitHeadDim);
      wmma::mma_sync(av_frag, a_frag, v_frag, av_frag);
    }
    wmma::store_matrix_sync(
        c_tile, av_frag, kTile, wmma::mem_row_major);
  }
  } else {
    // Eight warps cover all eight output N8 tiles. Compile-time K64 stages
    // consume the packed attention tile and producer-transposed V directly.
    const int group = lane >> 2;
    const int k_lane = lane & 3;
    int accumulator[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    uint32_t v_fragments[2][2];
    auto load_v_fragment = [&](int k64, int stage) {
      const uint8_t* v_fragment = kS4FullResident
          ? init_v_s4_t +
                (((warp * (kS4AVK / 64) + k64) * 2) * 128)
          : v_s4_t +
                ((((int64_t)bh * 8 + warp) * (kS4AVK / 64) + k64) *
                 2) * 128;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        v_fragments[stage][half] =
            row_tile_valid
                ? *reinterpret_cast<const uint32_t*>(
                      v_fragment + half * 128 + lane * 4)
                : 0;
      }
    };
    load_v_fragment(0, 0);
#pragma unroll
    for (int k64 = 0; k64 < kS4AVK / 64; ++k64) {
      if (k64 + 1 < kS4AVK / 64) {
        load_v_fragment(k64 + 1, (k64 + 1) & 1);
      }
      if (row_tile_valid && warp < kVitHeadDim / 8) {
      uint32_t attention_fragment[4];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (k64 * 32 + half * 16 < kS4AttentionStrideBytes) {
          attention_fragment[half * 2] =
              *reinterpret_cast<const uint32_t*>(
                  a_tile_storage +
                  (int64_t)group * kS4AttentionStrideBytes + k64 * 32 +
                  half * 16 + k_lane * 4);
          attention_fragment[half * 2 + 1] =
              *reinterpret_cast<const uint32_t*>(
                  a_tile_storage +
                  (int64_t)(group + 8) * kS4AttentionStrideBytes +
                  k64 * 32 + half * 16 + k_lane * 4);
        } else {
          attention_fragment[half * 2] = 0;
          attention_fragment[half * 2 + 1] = 0;
        }
      }
      aa_mma16x8x64_s4(
          accumulator[k64 & 1], attention_fragment,
          v_fragments[k64 & 1]);
      }
    }
    if (row_tile_valid && warp < kVitHeadDim / 8) {
    if constexpr (false) {
    // Consume the native m16n8 accumulator layout directly.  The older
    // mode-14 prototype wrote all 512 INT32 values to c_tiles, synchronized,
    // and read them back in a different warp layout.  Each lane already owns
    // exactly four independent neuron updates, so keeping them in registers
    // removes that round-trip and its CTA barrier.
    int32_t current[4];
    int32_t old[4];
    float voltage[4];
    float tracer[4];
    bool active[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int row = row0 + group + (item >> 1) * 8;
      const int col = warp * 8 + 2 * k_lane + (item & 1);
      const int64_t padded = (int64_t)row * kVitHeadDim + col;
      active[item] = row < tokens;
      current[item] = accumulator[0][item] + accumulator[1][item];
      if (active[item]) {
        const int64_t output_index =
            ((int64_t)bh * tokens + row) * kVitHeadDim + col;
        old[item] = kS10InitializeState
                        ? 0
                        : load_av_state<kCompactAVInt16>(
                              av_state, av_bh_offset + padded);
        voltage[item] =
            kS10InitializeState
                ? 0.5f
                : load_float(after_attn_voltage, output_index);
        tracer[item] =
            kS10InitializeState
                ? 0.0f
                : load_float(after_attn_tracer, output_index);
      } else {
        old[item] = 0;
        voltage[item] = 0.0f;
        tracer[item] = 0.0f;
      }
    }
    uint32_t positive_candidates = 0;
    uint32_t negative_candidates = 0;
    uint32_t active_bytes = 0;
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int row = row0 + group + (item >> 1) * 8;
      const int col = warp * 8 + 2 * k_lane + (item & 1);
      const int64_t padded = (int64_t)row * kVitHeadDim + col;
      const int shift = item * 8;
      active_bytes |=
          ((0u - static_cast<uint32_t>(active[item])) & 0xffu) << shift;
      if (active[item]) {
        const int64_t output_index =
            ((int64_t)bh * tokens + row) * kVitHeadDim + col;
        store_av_state<kCompactAVInt16>(
            av_state, av_bh_offset + padded, current[item]);
        const int32_t delta = current[item] - old[item];
        const float scaled = __fadd_rn(
            __fmul_rn(__int2float_rn(delta), output_scale),
            has_bias_allocation
                ? load_float(after_attn_bias, head * kVitHeadDim + col)
                : 0.0f);
        voltage[item] = __fadd_rn(
            voltage[item], __fmul_rn(scaled, after_attn_reciprocal));
        positive_candidates |=
            ((0u - static_cast<uint32_t>(voltage[item] >= 1.0f)) & 0xffu)
            << shift;
        negative_candidates |=
            ((0u - static_cast<uint32_t>(voltage[item] < 0.0f)) & 0xffu)
            << shift;
      } else if constexpr (kS10InitializeState) {
        store_av_state<kCompactAVInt16>(
            av_state, av_bh_offset + padded, 0);
      }
    }
    uint32_t trace_bits = 0;
    if constexpr (!kS10InitializeState) {
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        trace_bits |=
            static_cast<uint32_t>(static_cast<uint8_t>(
                static_cast<int8_t>(tracer[item])))
            << (item * 8);
      }
    }
    const auto state_update = stbif_vec4::update_trace(
        trace_bits, positive_candidates, negative_candidates,
        after_attn_qmin, after_attn_qmax, active_bytes);
    int8_t codes[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      codes[item] = stbif_vec4::byte_as_int8(state_update.codes, item);
      if (active[item]) {
        const int row = row0 + group + (item >> 1) * 8;
        const int col = warp * 8 + 2 * k_lane + (item & 1);
        const int64_t output_index =
            ((int64_t)bh * tokens + row) * kVitHeadDim + col;
        store_float(
            after_attn_voltage, output_index,
            __fsub_rn(voltage[item], static_cast<float>(codes[item])));
        store_float(
            after_attn_tracer, output_index,
            static_cast<float>(
                stbif_vec4::byte_as_int8(state_update.trace, item)));
      }
    }
    const uint32_t positive_even0 =
        __ballot_sync(0xffffffffu, codes[0] > 0);
    const uint32_t positive_odd0 =
        __ballot_sync(0xffffffffu, codes[1] > 0);
    const uint32_t positive_even1 =
        __ballot_sync(0xffffffffu, codes[2] > 0);
    const uint32_t positive_odd1 =
        __ballot_sync(0xffffffffu, codes[3] > 0);
    const uint32_t negative_even0 =
        __ballot_sync(0xffffffffu, codes[0] < 0);
    const uint32_t negative_odd0 =
        __ballot_sync(0xffffffffu, codes[1] < 0);
    const uint32_t negative_even1 =
        __ballot_sync(0xffffffffu, codes[2] < 0);
    const uint32_t negative_odd1 =
        __ballot_sync(0xffffffffu, codes[3] < 0);
    if (k_lane == 0) {
      auto interleave_octet = [&](uint32_t even, uint32_t odd) {
        const int shift = group * 4;
        even = (even >> shift) & 0xfu;
        odd = (odd >> shift) & 0xfu;
        uint32_t octet = 0;
#pragma unroll
        for (int bit = 0; bit < 4; ++bit) {
          octet |= ((even >> bit) & 1u) << (bit * 2);
          octet |= ((odd >> bit) & 1u) << (bit * 2 + 1);
        }
        return static_cast<uint8_t>(octet);
      };
      uint8_t* positive_octets =
          reinterpret_cast<uint8_t*>(packed_positive_halves);
      uint8_t* negative_octets =
          reinterpret_cast<uint8_t*>(packed_negative_halves);
      positive_octets[warp * kTile + group] =
          interleave_octet(positive_even0, positive_odd0);
      positive_octets[warp * kTile + group + 8] =
          interleave_octet(positive_even1, positive_odd1);
      negative_octets[warp * kTile + group] =
          interleave_octet(negative_even0, negative_odd0);
      negative_octets[warp * kTile + group + 8] =
          interleave_octet(negative_even1, negative_odd1);
    }
    }
    const int n16 = warp >> 1;
    const int n8_in_n16 = warp & 1;
    AVSharedT* output_tile = c_tiles + n16 * kTile * kTile;
    const int col0 = n8_in_n16 * 8 + 2 * k_lane;
    output_tile[group * kTile + col0] = accumulator[0][0] + accumulator[1][0];
    output_tile[group * kTile + col0 + 1] =
        accumulator[0][1] + accumulator[1][1];
    output_tile[(group + 8) * kTile + col0] =
        accumulator[0][2] + accumulator[1][2];
    output_tile[(group + 8) * kTile + col0 + 1] =
        accumulator[0][3] + accumulator[1][3];
    }
  }
  // The epilogue carries 72% of this kernel's memory traffic (previous_av,
  // after-attn V/K, packed planes) but used to run on the 4 AV warps only.
  // Cross the barrier and let all 8 warps consume it: warp w and warp w+4
  // split the 8 row-pairs of column tile (w & 3), doubling the in-flight
  // memory transactions per SM without touching CTA count (which fig14
  // showed is not the lever for this kernel).
  if constexpr (true) {
    __syncthreads();
  {
    if (warp < kVitHeadDim / 8) {
    const int column_warp = warp & (kVitAvWarps - 1);
    const int row_half = warp / kVitAvWarps;  // 0: pairs 0..3, 1: pairs 4..7
    const int col0 = column_warp * kTile;
    AVSharedT* c_tile_e = c_tiles + column_warp * kTile * kTile;

    if constexpr (kPackAfterAttn) {
      // Grouped two-phase schedule: the previous_av / V / K loads of the four
      // row-pairs this warp owns are independent, so issue them all before any
      // dependent arithmetic. Per-element op order is unchanged (bit-exact).
      constexpr int kGroup = 4;
      int32_t group_current[kGroup];
      int32_t group_old[kGroup];
      float group_voltage[kGroup];
      float group_tracer[kGroup];
      bool group_active[kGroup];
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        const int row_pair = row_half * 4 + g;
        const int local_row = row_pair * 2 + (lane >> 4);
        const int local_col = lane & 15;
        const int row = row0 + local_row;
        const int col = col0 + local_col;
        const int item = local_row * kTile + local_col;
        const int64_t padded = (int64_t)row * kVitHeadDim + col;
        group_active[g] = row < tokens;
        if (group_active[g]) {
          const int64_t output_index =
              ((int64_t)bh * tokens + row) * kVitHeadDim + col;
          group_current[g] = c_tile_e[item];
          if constexpr (!kDirectCumulative) {
            group_old[g] =
                state_is_initializing
                    ? 0
                    : load_av_state<kCompactAVInt16>(
                          av_state, av_bh_offset + padded);
            if constexpr (kPackedAfterState) {
              const uint32_t packed = state_is_initializing
                                          ? 0x00003800u
                                          : after_attn_packed_state[output_index];
              group_voltage[g] =
                  __half2float(__ushort_as_half(packed & 0xffffu));
            } else {
              group_voltage[g] =
                  state_is_initializing
                      ? 0.5f
                      : load_float(after_attn_voltage, output_index);
            }
          }
          if constexpr (kPackedAfterState) {
            const uint32_t packed = state_is_initializing
                                        ? 0x00003800u
                                        : after_attn_packed_state[output_index];
            group_tracer[g] =
                static_cast<float>(static_cast<int8_t>(packed >> 16));
          } else {
            group_tracer[g] =
                state_is_initializing
                    ? 0.0f
                    : load_float(after_attn_tracer, output_index);
          }
        } else {
          group_current[g] = 0;
          group_old[g] = 0;
          group_voltage[g] = 0.0f;
          group_tracer[g] = 0.0f;
        }
      }
      if constexpr (kVec4STBIF) {
        // The four row-pairs already form a load group. Collapse their INT8
        // tracer limits/code update into one packed operation.
        uint32_t positive_candidates = 0;
        uint32_t negative_candidates = 0;
        uint32_t active_bytes = 0;
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
          const int row_pair = row_half * 4 + g;
          const int local_row = row_pair * 2 + (lane >> 4);
          const int local_col = lane & 15;
          const int row = row0 + local_row;
          const int col = col0 + local_col;
          const int64_t padded = (int64_t)row * kVitHeadDim + col;
          const int shift = g * 8;
          active_bytes |=
              ((0u - static_cast<uint32_t>(group_active[g])) & 0xffu)
              << shift;
          if (group_active[g]) {
            const int32_t current = group_current[g];
            const int64_t output_index =
                ((int64_t)bh * tokens + row) * kVitHeadDim + col;
            store_av_state<kCompactAVInt16>(
                av_state, av_bh_offset + padded, current);
            const int32_t delta = current - group_old[g];
            float scaled;
            if constexpr (kStandaloneFP16Tail) {
              const __half scaled_delta = __float2half_rn(
                  __fmul_rn(__int2float_rn(delta), output_scale));
              const __half biased = has_bias_allocation
                  ? __hadd(
                        scaled_delta,
                        load_half(
                            after_attn_bias,
                            head * kVitHeadDim + col))
                  : scaled_delta;
              scaled = __half2float(biased);
              const __half normalized = __hmul(
                  biased, __float2half_rn(after_attn_reciprocal));
              group_voltage[g] = __half2float(__hadd(
                  __float2half_rn(group_voltage[g]), normalized));
            } else {
              scaled = __fadd_rn(
                  __fmul_rn(__int2float_rn(delta), output_scale),
                  has_bias_allocation
                      ? load_float(
                            after_attn_bias,
                            head * kVitHeadDim + col)
                      : 0.0f);
              const float normalized =
                  kUseReciprocal
                      ? __fmul_rn(scaled, after_attn_reciprocal)
                      : __fdiv_rn(scaled, after_attn_threshold);
              group_voltage[g] =
                  __fadd_rn(group_voltage[g], normalized);
            }
            if constexpr (kEmitAuxiliaryOutputs) {
              if (emit_av_delta) av_delta[output_index] = delta;
              if (emit_scaled_av_delta) {
                store_float(scaled_av_delta, output_index, scaled);
              }
            }
            positive_candidates |=
                ((0u - static_cast<uint32_t>(group_voltage[g] >= 1.0f)) &
                 0xffu)
                << shift;
            negative_candidates |=
                ((0u - static_cast<uint32_t>(group_voltage[g] < 0.0f)) &
                 0xffu)
                << shift;
          } else if (state_is_initializing && row_tile_valid) {
            // Preserve full padded AV-state overwrite when Q/K/V state is
            // supplied by the fused producer.
            store_av_state<kCompactAVInt16>(
                av_state, av_bh_offset + padded, 0);
          }
        }
        uint32_t trace_bits = 0;
        if constexpr (!kS10InitializeState) {
          trace_bits =
              static_cast<uint32_t>(static_cast<uint8_t>(
                  static_cast<int8_t>(group_tracer[0]))) |
              (static_cast<uint32_t>(static_cast<uint8_t>(
                   static_cast<int8_t>(group_tracer[1]))) << 8) |
              (static_cast<uint32_t>(static_cast<uint8_t>(
                   static_cast<int8_t>(group_tracer[2]))) << 16) |
              (static_cast<uint32_t>(static_cast<uint8_t>(
                   static_cast<int8_t>(group_tracer[3]))) << 24);
        }
        const auto state_update = stbif_vec4::update_trace(
            trace_bits, positive_candidates, negative_candidates,
            after_attn_qmin, after_attn_qmax, active_bytes);
#pragma unroll
        for (int g = 0; g < kGroup; ++g) {
          const int row_pair = row_half * 4 + g;
          const int local_row = row_pair * 2 + (lane >> 4);
          const int local_col = lane & 15;
          const int row = row0 + local_row;
          const int col = col0 + local_col;
          const int8_t code =
              stbif_vec4::byte_as_int8(state_update.codes, g);
          if (group_active[g]) {
            const int64_t output_index =
                ((int64_t)bh * tokens + row) * kVitHeadDim + col;
            if constexpr (kStandaloneFP16Tail) {
              const __half code_half =
                  code > 0 ? __float2half_rn(1.0f)
                           : (code < 0 ? __float2half_rn(-1.0f)
                                       : __float2half_rn(0.0f));
              after_attn_voltage[output_index] = __hsub(
                  __float2half_rn(group_voltage[g]), code_half);
            } else {
              const float new_voltage = __fsub_rn(
                  group_voltage[g], static_cast<float>(code));
              store_float(after_attn_voltage, output_index, new_voltage);
            }
            store_float(
                after_attn_tracer, output_index,
                static_cast<float>(
                    stbif_vec4::byte_as_int8(state_update.trace, g)));
          }
          const uint32_t positive_pair =
              __ballot_sync(0xffffffffu, code > 0);
          const uint32_t negative_pair =
              __ballot_sync(0xffffffffu, code < 0);
          if (lane == 0) {
            packed_positive_halves[column_warp][row_pair * 2] =
                positive_pair & 0xffffu;
            packed_positive_halves[column_warp][row_pair * 2 + 1] =
                positive_pair >> 16;
            packed_negative_halves[column_warp][row_pair * 2] =
                negative_pair & 0xffffu;
            packed_negative_halves[column_warp][row_pair * 2 + 1] =
                negative_pair >> 16;
          }
        }
      } else {
#pragma unroll
      for (int g = 0; g < kGroup; ++g) {
        const int row_pair = row_half * 4 + g;
        const int local_row = row_pair * 2 + (lane >> 4);
        const int local_col = lane & 15;
        const int row = row0 + local_row;
        const int col = col0 + local_col;
        const int64_t padded = (int64_t)row * kVitHeadDim + col;
        int code = 0;
        if (group_active[g]) {
          const int32_t current = group_current[g];
          const int64_t output_index =
              ((int64_t)bh * tokens + row) * kVitHeadDim + col;
          const float old_tracer = group_tracer[g];
          if constexpr (kDirectCumulative) {
            const float scaled_current =
                __fmul_rn(__int2float_rn(current), output_scale);
            const float normalized_current =
                kUseReciprocal
                    ? __fmul_rn(scaled_current, after_attn_reciprocal)
                    : __fdiv_rn(scaled_current, after_attn_threshold);
            const float charge = __fadd_rn(0.5f, normalized_current);
            const float residual = __fsub_rn(charge, old_tracer);
            if (residual >= 1.0f && old_tracer < after_attn_qmax) {
              code = 1;
            } else if (
                residual < 0.0f && old_tracer > after_attn_qmin) {
              code = -1;
            }
          } else {
            store_av_state<kCompactAVInt16>(
                av_state, av_bh_offset + padded, current);
            const int32_t delta = current - group_old[g];
            const float scaled = __fadd_rn(
                __fmul_rn(__int2float_rn(delta), output_scale),
                has_bias_allocation
                    ? load_float(
                          after_attn_bias,
                          head * kVitHeadDim + col)
                    : 0.0f);
            if constexpr (kEmitAuxiliaryOutputs) {
              if (emit_av_delta) av_delta[output_index] = delta;
              if (emit_scaled_av_delta) {
                store_float(scaled_av_delta, output_index, scaled);
              }
            }
            const float old_voltage = group_voltage[g];
            const float normalized =
                kUseReciprocal
                    ? __fmul_rn(scaled, after_attn_reciprocal)
                    : __fdiv_rn(scaled, after_attn_threshold);
            const float accumulated = __fadd_rn(old_voltage, normalized);
            if (accumulated >= 1.0f && old_tracer < after_attn_qmax) {
              code = 1;
            } else if (
                accumulated < 0.0f && old_tracer > after_attn_qmin) {
              code = -1;
            }
            const float new_voltage =
                __fsub_rn(accumulated, static_cast<float>(code));
            if constexpr (!kPackedAfterState) {
              store_float(after_attn_voltage, output_index, new_voltage);
            } else {
              const uint32_t voltage_bits = static_cast<uint32_t>(
                  __half_as_ushort(__float2half_rn(new_voltage)));
              const uint32_t tracer_bits = static_cast<uint32_t>(
                  static_cast<uint8_t>(
                      static_cast<int8_t>(old_tracer + code)));
              after_attn_packed_state[output_index] =
                  voltage_bits | (tracer_bits << 16);
            }
          }
          if constexpr (!kPackedAfterState) {
            store_float(
                after_attn_tracer,
                output_index,
                __fadd_rn(old_tracer, static_cast<float>(code)));
          }
        } else if (
            state_is_initializing && row_tile_valid && !kDirectCumulative) {
          // Preserve full padded AV-state overwrite even when Q/K/V state
          // arrives preupdated from this timestep's QKV producer.
          store_av_state<kCompactAVInt16>(
              av_state, av_bh_offset + padded, 0);
        }
        const uint32_t positive_pair =
            __ballot_sync(0xffffffffu, code > 0);
        const uint32_t negative_pair =
            __ballot_sync(0xffffffffu, code < 0);
        if (lane == 0) {
          packed_positive_halves[column_warp][row_pair * 2] =
              positive_pair & 0xffffu;
          packed_positive_halves[column_warp][row_pair * 2 + 1] =
              positive_pair >> 16;
          packed_negative_halves[column_warp][row_pair * 2] =
              negative_pair & 0xffffu;
          packed_negative_halves[column_warp][row_pair * 2 + 1] =
              negative_pair >> 16;
        }
      }
      }
    } else {
      const int item_begin = row_half * (kTile * kTile / 2);
      const int item_end = item_begin + kTile * kTile / 2;
      for (int item = item_begin + lane; item < item_end; item += kWarp) {
        const int local_row = item / kTile;
        const int local_col = item % kTile;
        const int row = row0 + local_row;
        const int col = col0 + local_col;
        const int64_t padded = (int64_t)row * kVitHeadDim + col;
        if (row < tokens) {
          const int32_t current = c_tile_e[item];
          const int32_t old =
              state_is_initializing
                  ? 0
                  : load_av_state<kCompactAVInt16>(
                        av_state, av_bh_offset + padded);
          store_av_state<kCompactAVInt16>(
              av_state, av_bh_offset + padded, current);
          const int64_t output_index =
              ((int64_t)bh * tokens + row) * kVitHeadDim + col;
          const int32_t delta = current - old;
          av_delta[output_index] = delta;
          store_float(
              scaled_av_delta,
              output_index,
              static_cast<float>(delta) * output_scale);
        } else if (state_is_initializing) {
          store_av_state<kCompactAVInt16>(
              av_state, av_bh_offset + padded, 0);
        }
      }
    }
    }
  }
  }

  if constexpr (kPackAfterAttn) {
    // All warps must reach this barrier; extra QK warps cannot return after
    // the earlier A-tile synchronization.
    __syncthreads();
    const int batch_index = bh / heads;
    const int head = bh - batch_index * heads;
    if (warp == 0 && lane < kTile) {
      const int row = row0 + lane;
      if (row < tokens) {
        const int packed_row = batch_index * tokens + row;
        const int first_word = head * 2;
        uint32_t positive0;
        uint32_t positive1;
        uint32_t negative0;
        uint32_t negative1;
        if constexpr (false && kS4TensorCore) {
          const uint8_t* positive_octets =
              reinterpret_cast<const uint8_t*>(packed_positive_halves);
          const uint8_t* negative_octets =
              reinterpret_cast<const uint8_t*>(packed_negative_halves);
          positive0 = static_cast<uint32_t>(positive_octets[lane]) |
                      (static_cast<uint32_t>(positive_octets[kTile + lane])
                       << 8) |
                      (static_cast<uint32_t>(positive_octets[2 * kTile + lane])
                       << 16) |
                      (static_cast<uint32_t>(positive_octets[3 * kTile + lane])
                       << 24);
          positive1 =
              static_cast<uint32_t>(positive_octets[4 * kTile + lane]) |
              (static_cast<uint32_t>(positive_octets[5 * kTile + lane])
               << 8) |
              (static_cast<uint32_t>(positive_octets[6 * kTile + lane])
               << 16) |
              (static_cast<uint32_t>(positive_octets[7 * kTile + lane])
               << 24);
          negative0 = static_cast<uint32_t>(negative_octets[lane]) |
                      (static_cast<uint32_t>(negative_octets[kTile + lane])
                       << 8) |
                      (static_cast<uint32_t>(negative_octets[2 * kTile + lane])
                       << 16) |
                      (static_cast<uint32_t>(negative_octets[3 * kTile + lane])
                       << 24);
          negative1 =
              static_cast<uint32_t>(negative_octets[4 * kTile + lane]) |
              (static_cast<uint32_t>(negative_octets[5 * kTile + lane])
               << 8) |
              (static_cast<uint32_t>(negative_octets[6 * kTile + lane])
               << 16) |
              (static_cast<uint32_t>(negative_octets[7 * kTile + lane])
               << 24);
        } else {
          positive0 = packed_positive_halves[0][lane] |
                      (packed_positive_halves[1][lane] << 16);
          positive1 = packed_positive_halves[2][lane] |
                      (packed_positive_halves[3][lane] << 16);
          negative0 = packed_negative_halves[0][lane] |
                      (packed_negative_halves[1][lane] << 16);
          negative1 = packed_negative_halves[2][lane] |
                      (packed_negative_halves[3][lane] << 16);
        }
        packed_positive[packed_projection_offset(packed_row, first_word)] =
            positive0;
        packed_positive[packed_projection_offset(packed_row, first_word + 1)] =
            positive1;
        packed_negative[packed_projection_offset(packed_row, first_word)] =
            negative0;
        packed_negative[packed_projection_offset(packed_row, first_word + 1)] =
            negative1;
      }
    }

    if (head == 0) {
      const int real_rows =
          min(kTile, max(0, tokens - row0));
      constexpr int padding_words =
          kVitProjectionPaddedWords - kVitProjectionWords;
      for (int item = threadIdx.x; item < real_rows * padding_words;
           item += blockDim.x) {
        const int row = row0 + item / padding_words;
        const int word =
            kVitProjectionWords + item % padding_words;
        const int packed_row = batch_index * tokens + row;
        const int64_t offset =
            packed_projection_offset(packed_row, word);
        packed_positive[offset] = 0;
        packed_negative[offset] = 0;
      }
    }

    // Spread final row padding across row-owner CTAs so no single CTA becomes
    // the dependency tail before the projection consumer can start.
    const int rows = batch * tokens;
    const int padded_rows =
        ((rows + kPackRowsPerCoarseTile - 1) /
         kPackRowsPerCoarseTile) *
        kPackRowsPerCoarseTile;
    const int trailing_words =
        (padded_rows - rows) * kVitProjectionPaddedWords;
    constexpr int row_tiles = kAttentionTokensPadded / kTile;
    const int cta = bh * row_tiles + (int)blockIdx.y;
    const int ctas = batch * heads * row_tiles;
    if (warp == 0) {
      for (int item = cta * kWarp + lane; item < trailing_words;
           item += ctas * kWarp) {
        const int row = rows + item / kVitProjectionPaddedWords;
        const int word = item % kVitProjectionPaddedWords;
        const int64_t offset = packed_projection_offset(row, word);
        packed_positive[offset] = 0;
        packed_negative[offset] = 0;
      }
    }
  }
}

// Exact incremental AA using logical W3 cumulative state and ternary A2
// deltas. Physical storage is signed-s4 because Ada Tensor Cores expose s4,
// not s3:
//   S_t - S_{t-1} = Q_t dK_t^T + dQ_t K_{t-1}^T
//   O_t - O_{t-1} = A_t dV_t   + dA_t V_{t-1}
// Every product is therefore W3A2. All operands are packed into CTA-local
// shared memory, so no additional global workspace or launch is introduced.
using wmma_s4 = wmma::experimental::precision::s4;
constexpr int kW3Tile = 8;
constexpr int kW3K = 32;
constexpr int kW3Warps = 8;
constexpr int kW3Threads = kW3Warps * kWarp;
constexpr int kW3AvK = 224;  // ceil(197 / 32) * 32

__device__ __forceinline__ uint8_t pack_signed_s4_pair(int low, int high) {
  return static_cast<uint8_t>((low & 0xf) | ((high & 0xf) << 4));
}

struct __align__(32) W3QKScratch {
  uint8_t q[kTile * kVitHeadDim / 2];
  uint8_t dq[kTile * kVitHeadDim / 2];
  uint8_t dk[kVitTokensPadded * kVitHeadDim / 2];
  uint8_t k_previous[kVitTokensPadded * kVitHeadDim / 2];
};

struct __align__(32) W3AVScratch {
  uint8_t attention[kTile * kW3AvK / 2];
  uint8_t d_attention[kTile * kW3AvK / 2];
  uint8_t dv[kVitHeadDim * kW3AvK / 2];
  uint8_t v_previous[kVitHeadDim * kW3AvK / 2];
};

union __align__(32) W3OperandScratch {
  W3QKScratch qk;
  W3AVScratch av;
};

template <bool kEmitAuxiliaryOutputs, typename FloatT = float>
__global__ __launch_bounds__(kW3Threads) void
aa_row_w3a2_fused_vitb_pack_kernel(
    const int8_t* __restrict__ q_frame,
    const int8_t* __restrict__ k_frame,
    const int8_t* __restrict__ v_frame,
    const int8_t* __restrict__ q_state,
    const int8_t* __restrict__ k_state,
    const int8_t* __restrict__ v_state,
    int32_t* __restrict__ score,
    int8_t* __restrict__ attention_state,
    int32_t* __restrict__ av_state,
    int8_t* __restrict__ attention_frame,
    int32_t* __restrict__ av_delta,
    FloatT* __restrict__ scaled_av_delta, float output_scale, int tokens,
    int64_t score_scale_num, int64_t score_scale_den, int attention_max,
    bool initialize_state, FloatT* __restrict__ after_attn_voltage,
    FloatT* __restrict__ after_attn_tracer,
    uint32_t* __restrict__ packed_positive,
    uint32_t* __restrict__ packed_negative,
    float after_attn_threshold, int after_attn_qmin, int after_attn_qmax,
    int batch, int heads, bool emit_av_delta,
    bool emit_scaled_av_delta) {
  const int bh = static_cast<int>(blockIdx.z);
  const int row0 = static_cast<int>(blockIdx.y) * kTile;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  constexpr int kQKColumnTiles = kVitTokensPadded / kW3Tile;
  constexpr int kQKTiles = 2 * kQKColumnTiles;
  constexpr int kAVColumnTiles = kVitHeadDim / kW3Tile;
  constexpr int kAVTiles = 2 * kAVColumnTiles;
  constexpr int64_t frame_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitHeadDim;
  constexpr int64_t score_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitTokensPadded;
  const int8_t* q = q_state + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* k = k_state + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* v = v_state + static_cast<int64_t>(bh) * frame_stride;
  const int64_t real_frame_stride =
      static_cast<int64_t>(tokens) * kVitHeadDim;
  const int8_t* dq_global =
      q_frame + static_cast<int64_t>(bh) * real_frame_stride;
  const int8_t* dk_global =
      k_frame + static_cast<int64_t>(bh) * real_frame_stride;
  const int8_t* dv_global =
      v_frame + static_cast<int64_t>(bh) * real_frame_stride;
  int32_t* score_bh = score + static_cast<int64_t>(bh) * score_stride;
  int8_t* attention_bh =
      attention_state + static_cast<int64_t>(bh) * score_stride;
  int32_t* previous_av =
      av_state + static_cast<int64_t>(bh) * frame_stride;

  __shared__ W3OperandScratch operands;
  __shared__ __align__(32)
      int8_t attention_current[kTile * kW3AvK];
  __shared__ __align__(32)
      int8_t attention_increment[kTile * kW3AvK];
  __shared__ __align__(32)
      int32_t accumulator_tiles[kW3Warps * kW3Tile * kW3Tile];
  __shared__ __align__(32)
      int8_t after_attn_codes[kTile * kVitHeadDim];

  for (int index = threadIdx.x; index < kTile * kW3AvK;
       index += blockDim.x) {
    attention_current[index] = 0;
    attention_increment[index] = 0;
  }
  constexpr int kQBytes = kTile * kVitHeadDim / 2;
  for (int index = threadIdx.x; index < kQBytes;
       index += blockDim.x) {
    const int local_row = index / (kVitHeadDim / 2);
    const int byte_col = index % (kVitHeadDim / 2);
    const int row = row0 + local_row;
    const int col0 = byte_col * 2;
    int q0 = 0, q1 = 0, dq0 = 0, dq1 = 0;
    if (row < kVitTokensPadded) {
      q0 = static_cast<int>(q[static_cast<int64_t>(row) * kVitHeadDim + col0]);
      q1 = static_cast<int>(
          q[static_cast<int64_t>(row) * kVitHeadDim + col0 + 1]);
    }
    if (row < tokens) {
      dq0 = static_cast<int>(
          dq_global[static_cast<int64_t>(row) * kVitHeadDim + col0]);
      dq1 = static_cast<int>(
          dq_global[static_cast<int64_t>(row) * kVitHeadDim + col0 + 1]);
    }
    operands.qk.q[index] = pack_signed_s4_pair(q0, q1);
    operands.qk.dq[index] = pack_signed_s4_pair(dq0, dq1);
  }
  constexpr int kKBytes =
      kVitTokensPadded * kVitHeadDim / 2;
  for (int index = threadIdx.x; index < kKBytes;
       index += blockDim.x) {
    const int row = index / (kVitHeadDim / 2);
    const int byte_col = index % (kVitHeadDim / 2);
    const int col0 = byte_col * 2;
    const int k0 = static_cast<int>(
        k[static_cast<int64_t>(row) * kVitHeadDim + col0]);
    const int k1 = static_cast<int>(
        k[static_cast<int64_t>(row) * kVitHeadDim + col0 + 1]);
    int dk0 = 0, dk1 = 0;
    if (row < tokens) {
      dk0 = static_cast<int>(
          dk_global[static_cast<int64_t>(row) * kVitHeadDim + col0]);
      dk1 = static_cast<int>(
          dk_global[static_cast<int64_t>(row) * kVitHeadDim + col0 + 1]);
    }
    operands.qk.dk[index] = pack_signed_s4_pair(dk0, dk1);
    operands.qk.k_previous[index] =
        pack_signed_s4_pair(k0 - dk0, k1 - dk1);
  }
  __syncthreads();

  int32_t* accumulator_tile =
      accumulator_tiles + warp * kW3Tile * kW3Tile;
  for (int tile_index = warp; tile_index < kQKTiles;
       tile_index += kW3Warps) {
    const int row_half = tile_index / kQKColumnTiles;
    const int column_tile = tile_index % kQKColumnTiles;
    const int local_row0 = row_half * kW3Tile;
    const int col0 = column_tile * kW3Tile;
    wmma::fragment<wmma::accumulator, kW3Tile, kW3Tile, kW3K, int>
        accumulator;
    wmma::fill_fragment(accumulator, 0);
#pragma unroll
    for (int k0 = 0; k0 < kVitHeadDim; k0 += kW3K) {
      wmma::fragment<wmma::matrix_a, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::row_major>
          q_fragment;
      wmma::fragment<wmma::matrix_b, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::col_major>
          dk_fragment;
      wmma::fragment<wmma::matrix_a, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::row_major>
          dq_fragment;
      wmma::fragment<wmma::matrix_b, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::col_major>
          k_previous_fragment;
      wmma::load_matrix_sync(
          q_fragment,
          operands.qk.q +
              ((local_row0 * kVitHeadDim + k0) >> 1),
          kVitHeadDim);
      wmma::load_matrix_sync(
          dk_fragment,
          operands.qk.dk +
              ((col0 * kVitHeadDim + k0) >> 1),
          kVitHeadDim);
      wmma::mma_sync(
          accumulator, q_fragment, dk_fragment, accumulator);
      wmma::load_matrix_sync(
          dq_fragment,
          operands.qk.dq +
              ((local_row0 * kVitHeadDim + k0) >> 1),
          kVitHeadDim);
      wmma::load_matrix_sync(
          k_previous_fragment,
          operands.qk.k_previous +
              ((col0 * kVitHeadDim + k0) >> 1),
          kVitHeadDim);
      wmma::mma_sync(
          accumulator, dq_fragment, k_previous_fragment, accumulator);
    }
    wmma::store_matrix_sync(
        accumulator_tile, accumulator, kW3Tile, wmma::mem_row_major);
    __syncwarp();
    for (int item = lane; item < kW3Tile * kW3Tile;
         item += kWarp) {
      const int local_row = local_row0 + item / kW3Tile;
      const int row = row0 + local_row;
      const int col = col0 + item % kW3Tile;
      const int64_t padded =
          static_cast<int64_t>(row) * kVitTokensPadded + col;
      const int previous_score =
          initialize_state ? 0 : score_bh[padded];
      const int current_score =
          previous_score + accumulator_tile[item];
      score_bh[padded] = current_score;
      int tracer = 0;
      int spike = 0;
      if (row < tokens && col < tokens) {
        tracer = initialize_state ? 0 : static_cast<int>(attention_bh[padded]);
        const int64_t lhs =
            2LL * score_scale_num * static_cast<int64_t>(current_score);
        const int64_t positive_boundary =
            score_scale_den * static_cast<int64_t>(2 * tracer + 1);
        const int64_t negative_boundary =
            score_scale_den * static_cast<int64_t>(2 * tracer - 1);
        if (lhs >= positive_boundary && tracer < attention_max) {
          spike = 1;
        } else if (lhs < negative_boundary && tracer > 0) {
          spike = -1;
        }
        tracer += spike;
        if constexpr (kEmitAuxiliaryOutputs) {
          const int64_t output_index =
              (static_cast<int64_t>(bh) * tokens + row) * tokens + col;
          attention_frame[output_index] = static_cast<int8_t>(spike);
        }
      }
      attention_bh[padded] = static_cast<int8_t>(tracer);
      attention_current[local_row * kW3AvK + col] =
          static_cast<int8_t>(tracer);
      attention_increment[local_row * kW3AvK + col] =
          static_cast<int8_t>(spike);
    }
    __syncwarp();
  }
  __syncthreads();

  constexpr int kABytes = kTile * kW3AvK / 2;
  for (int index = threadIdx.x; index < kABytes;
       index += blockDim.x) {
    const int local_row = index / (kW3AvK / 2);
    const int byte_col = index % (kW3AvK / 2);
    const int col0 = byte_col * 2;
    operands.av.attention[index] = pack_signed_s4_pair(
        static_cast<int>(attention_current[local_row * kW3AvK + col0]),
        static_cast<int>(attention_current[local_row * kW3AvK + col0 + 1]));
    operands.av.d_attention[index] = pack_signed_s4_pair(
        static_cast<int>(attention_increment[local_row * kW3AvK + col0]),
        static_cast<int>(attention_increment[local_row * kW3AvK + col0 + 1]));
  }
  constexpr int kVBytes = kVitHeadDim * kW3AvK / 2;
  for (int index = threadIdx.x; index < kVBytes;
       index += blockDim.x) {
    const int col = index / (kW3AvK / 2);
    const int byte_k = index % (kW3AvK / 2);
    const int k0 = byte_k * 2;
    int v0 = 0, v1 = 0, dv0 = 0, dv1 = 0;
    if (k0 < kVitTokensPadded) {
      v0 = static_cast<int>(
          v[static_cast<int64_t>(k0) * kVitHeadDim + col]);
      v1 = static_cast<int>(
          v[static_cast<int64_t>(k0 + 1) * kVitHeadDim + col]);
    }
    if (k0 < tokens) {
      dv0 = static_cast<int>(
          dv_global[static_cast<int64_t>(k0) * kVitHeadDim + col]);
      if (k0 + 1 < tokens) {
        dv1 = static_cast<int>(
            dv_global[static_cast<int64_t>(k0 + 1) * kVitHeadDim + col]);
      }
    }
    operands.av.dv[index] = pack_signed_s4_pair(dv0, dv1);
    operands.av.v_previous[index] =
        pack_signed_s4_pair(v0 - dv0, v1 - dv1);
  }
  __syncthreads();

  for (int tile_index = warp; tile_index < kAVTiles;
       tile_index += kW3Warps) {
    const int row_half = tile_index / kAVColumnTiles;
    const int column_tile = tile_index % kAVColumnTiles;
    const int local_row0 = row_half * kW3Tile;
    const int col0 = column_tile * kW3Tile;
    wmma::fragment<wmma::accumulator, kW3Tile, kW3Tile, kW3K, int>
        accumulator;
    wmma::fill_fragment(accumulator, 0);
    for (int k0 = 0; k0 < kW3AvK; k0 += kW3K) {
      wmma::fragment<wmma::matrix_a, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::row_major>
          attention_fragment;
      wmma::fragment<wmma::matrix_b, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::col_major>
          dv_fragment;
      wmma::fragment<wmma::matrix_a, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::row_major>
          d_attention_fragment;
      wmma::fragment<wmma::matrix_b, kW3Tile, kW3Tile, kW3K,
                     wmma_s4, wmma::col_major>
          v_previous_fragment;
      wmma::load_matrix_sync(
          attention_fragment,
          operands.av.attention +
              ((local_row0 * kW3AvK + k0) >> 1),
          kW3AvK);
      wmma::load_matrix_sync(
          dv_fragment,
          operands.av.dv + ((col0 * kW3AvK + k0) >> 1),
          kW3AvK);
      wmma::mma_sync(
          accumulator, attention_fragment, dv_fragment, accumulator);
      wmma::load_matrix_sync(
          d_attention_fragment,
          operands.av.d_attention +
              ((local_row0 * kW3AvK + k0) >> 1),
          kW3AvK);
      wmma::load_matrix_sync(
          v_previous_fragment,
          operands.av.v_previous +
              ((col0 * kW3AvK + k0) >> 1),
          kW3AvK);
      wmma::mma_sync(
          accumulator, d_attention_fragment, v_previous_fragment,
          accumulator);
    }
    wmma::store_matrix_sync(
        accumulator_tile, accumulator, kW3Tile, wmma::mem_row_major);
    __syncwarp();
    for (int item = lane; item < kW3Tile * kW3Tile;
         item += kWarp) {
      const int local_row = local_row0 + item / kW3Tile;
      const int row = row0 + local_row;
      const int col = col0 + item % kW3Tile;
      const int64_t padded =
          static_cast<int64_t>(row) * kVitHeadDim + col;
      int code = 0;
      if (row < tokens) {
        const int delta = accumulator_tile[item];
        previous_av[padded] =
            initialize_state ? delta : previous_av[padded] + delta;
        const int64_t output_index =
            (static_cast<int64_t>(bh) * tokens + row) * kVitHeadDim + col;
        const float scaled =
            __fmul_rn(__int2float_rn(delta), output_scale);
        if constexpr (kEmitAuxiliaryOutputs) {
          if (emit_av_delta) av_delta[output_index] = delta;
          if (emit_scaled_av_delta) {
            store_float(scaled_av_delta, output_index, scaled);
          }
        }
        const float old_voltage =
            initialize_state
                ? 0.5f
                : load_float(after_attn_voltage, output_index);
        const float old_tracer =
            initialize_state
                ? 0.0f
                : load_float(after_attn_tracer, output_index);
        const float normalized =
            __fdiv_rn(scaled, after_attn_threshold);
        const float accumulated = __fadd_rn(old_voltage, normalized);
        if (accumulated >= 1.0f && old_tracer < after_attn_qmax) {
          code = 1;
        } else if (accumulated < 0.0f && old_tracer > after_attn_qmin) {
          code = -1;
        }
        store_float(
            after_attn_voltage,
            output_index,
            __fsub_rn(accumulated, static_cast<float>(code)));
        store_float(
            after_attn_tracer,
            output_index,
            __fadd_rn(old_tracer, static_cast<float>(code)));
      } else if (initialize_state) {
        previous_av[padded] = 0;
      }
      after_attn_codes[local_row * kVitHeadDim + col] =
          static_cast<int8_t>(code);
    }
    __syncwarp();
  }
  __syncthreads();

  const int batch_index = bh / heads;
  const int head = bh - batch_index * heads;
  if (warp < kTile / 2) {
#pragma unroll
    for (int row_item = 0; row_item < 2; ++row_item) {
      const int local_row = warp * 2 + row_item;
      const int row = row0 + local_row;
      const int code0 = static_cast<int>(
          after_attn_codes[local_row * kVitHeadDim + lane]);
      const int code1 = static_cast<int>(
          after_attn_codes[
              local_row * kVitHeadDim + lane + kWarp]);
      const uint32_t positive0 =
          __ballot_sync(0xffffffffu, code0 > 0);
      const uint32_t negative0 =
          __ballot_sync(0xffffffffu, code0 < 0);
      const uint32_t positive1 =
          __ballot_sync(0xffffffffu, code1 > 0);
      const uint32_t negative1 =
          __ballot_sync(0xffffffffu, code1 < 0);
      if (lane == 0 && row < tokens) {
        const int packed_row = batch_index * tokens + row;
        const int first_word = head * 2;
        packed_positive[
            packed_projection_offset(packed_row, first_word)] = positive0;
        packed_positive[
            packed_projection_offset(packed_row, first_word + 1)] = positive1;
        packed_negative[
            packed_projection_offset(packed_row, first_word)] = negative0;
        packed_negative[
            packed_projection_offset(packed_row, first_word + 1)] = negative1;
      }
    }
  }
  if (head == 0) {
    const int real_rows = min(kTile, max(0, tokens - row0));
    constexpr int padding_words =
        kVitProjectionPaddedWords - kVitProjectionWords;
    for (int item = threadIdx.x; item < real_rows * padding_words;
         item += blockDim.x) {
      const int row = row0 + item / padding_words;
      const int word = kVitProjectionWords + item % padding_words;
      const int packed_row = batch_index * tokens + row;
      const int64_t offset = packed_projection_offset(packed_row, word);
      packed_positive[offset] = 0;
      packed_negative[offset] = 0;
    }
  }
  const int rows = batch * tokens;
  const int padded_rows =
      ((rows + kPackRowsPerCoarseTile - 1) /
       kPackRowsPerCoarseTile) *
      kPackRowsPerCoarseTile;
  const int trailing_words =
      (padded_rows - rows) * kVitProjectionPaddedWords;
  constexpr int row_tiles = kVitTokensPadded / kTile;
  const int cta = bh * row_tiles + static_cast<int>(blockIdx.y);
  const int ctas = batch * heads * row_tiles;
  if (warp == 0) {
    for (int item = cta * kWarp + lane; item < trailing_words;
         item += ctas * kWarp) {
      const int row = rows + item / kVitProjectionPaddedWords;
      const int word = item % kVitProjectionPaddedWords;
      const int64_t offset = packed_projection_offset(row, word);
      packed_positive[offset] = 0;
      packed_negative[offset] = 0;
    }
  }
}

// Bit-serial W3A2 attention. This is deliberately the same arithmetic family
// as the existing W4A2 linear path: each logical integer is decomposed into
// bit planes and every plane pair is evaluated by b1 AND+POPC Tensor Cores.
//
//   W3 = b0 + 2*b1 - 4*b2
//   A2 = P - N
//   W3*A2 = sum_i coeff[i] * (popc(bi&P) - popc(bi&N))
//
// The incremental identities require two W3A2 products for QK and two for AV,
// so one output tile executes 2 * 3 * 2 = 12 BMMA instructions. K is padded to
// the native m16n8k256 b1 instruction width; padded bits remain zero.
constexpr int kBmmaKBits = 256;
constexpr int kBmmaWords = kBmmaKBits / 32;
constexpr int kBmmaNTile = 8;
constexpr int kBmmaPlanes = 5;  // W3: 3 planes, A2: P/N.
constexpr int kBmmaAFragmentWords = kTile * kBmmaWords;
constexpr int kBmmaBFragmentWords = kBmmaNTile * kBmmaWords;
constexpr int kBmmaQKColumnTiles = kVitTokensPadded / kBmmaNTile;
constexpr int kBmmaAVColumnTiles = kVitHeadDim / kBmmaNTile;
constexpr int kBmmaWarps = 8;
constexpr int kBmmaThreads = kBmmaWarps * kWarp;

__device__ __forceinline__ int fragment_b8_offset(int column, int word) {
  const int group_lane = column * 4 + (word & 3);
  const int high = word >> 2;
  return group_lane * 2 + high;
}

__device__ __forceinline__ int signed_bit_plane(int value, int plane) {
  return static_cast<int>(
      (static_cast<unsigned int>(value) >> plane) & 1u);
}

__device__ __forceinline__ void bmma16x8x256_popc(
    int (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void bmma_scaled_accumulate(
    int (&accumulator)[4], const uint32_t* __restrict__ a_fragment,
    const uint32_t* __restrict__ b_fragment, int coefficient, int lane) {
  const uint32_t a[4] = {
      a_fragment[lane * 4],
      a_fragment[lane * 4 + 1],
      a_fragment[lane * 4 + 2],
      a_fragment[lane * 4 + 3],
  };
  const uint32_t b[2] = {
      b_fragment[lane * 2],
      b_fragment[lane * 2 + 1],
  };
  int partial[4] = {0, 0, 0, 0};
  bmma16x8x256_popc(partial, a, b);
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    accumulator[item] += coefficient * partial[item];
  }
}

struct __align__(32) W3BmmaQKScratch {
  uint32_t a[kBmmaPlanes][kBmmaAFragmentWords];
  uint32_t b[kBmmaQKColumnTiles][kBmmaPlanes]
            [kBmmaBFragmentWords];
};

struct __align__(32) W3BmmaAVScratch {
  uint32_t a[kBmmaPlanes][kBmmaAFragmentWords];
  uint32_t b[kBmmaAVColumnTiles][kBmmaPlanes]
            [kBmmaBFragmentWords];
};

union __align__(32) W3BmmaOperandScratch {
  W3BmmaQKScratch qk;
  W3BmmaAVScratch av;
};

template <bool kEmitAuxiliaryOutputs, typename FloatT = float>
__global__ __launch_bounds__(kBmmaThreads) void
aa_row_w3a2_bmma_fused_vitb_pack_kernel(
    const int8_t* __restrict__ q_frame,
    const int8_t* __restrict__ k_frame,
    const int8_t* __restrict__ v_frame,
    const int8_t* __restrict__ q_state,
    const int8_t* __restrict__ k_state,
    const int8_t* __restrict__ v_state,
    int32_t* __restrict__ score,
    int8_t* __restrict__ attention_state,
    int32_t* __restrict__ av_state,
    int8_t* __restrict__ attention_frame,
    int32_t* __restrict__ av_delta,
    FloatT* __restrict__ scaled_av_delta, float output_scale, int tokens,
    int64_t score_scale_num, int64_t score_scale_den, int attention_max,
    bool initialize_state, FloatT* __restrict__ after_attn_voltage,
    FloatT* __restrict__ after_attn_tracer,
    uint32_t* __restrict__ packed_positive,
    uint32_t* __restrict__ packed_negative,
    float after_attn_threshold, int after_attn_qmin, int after_attn_qmax,
    int batch, int heads, bool emit_av_delta,
    bool emit_scaled_av_delta) {
  const int bh = static_cast<int>(blockIdx.z);
  const int row0 = static_cast<int>(blockIdx.y) * kTile;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  constexpr int64_t frame_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitHeadDim;
  constexpr int64_t score_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitTokensPadded;
  const int64_t real_frame_stride =
      static_cast<int64_t>(tokens) * kVitHeadDim;
  const int8_t* q = q_state + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* k = k_state + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* v = v_state + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* dq_global =
      q_frame + static_cast<int64_t>(bh) * real_frame_stride;
  const int8_t* dk_global =
      k_frame + static_cast<int64_t>(bh) * real_frame_stride;
  const int8_t* dv_global =
      v_frame + static_cast<int64_t>(bh) * real_frame_stride;
  int32_t* score_bh = score + static_cast<int64_t>(bh) * score_stride;
  int8_t* attention_bh =
      attention_state + static_cast<int64_t>(bh) * score_stride;
  int32_t* previous_av =
      av_state + static_cast<int64_t>(bh) * frame_stride;

  __shared__ W3BmmaOperandScratch operands;
  __shared__ __align__(32)
      int8_t attention_current[kTile * kBmmaKBits];
  __shared__ __align__(32)
      int8_t attention_increment[kTile * kBmmaKBits];
  __shared__ __align__(32)
      int8_t after_attn_codes[kTile * kVitHeadDim];

  constexpr int kQKScratchWords =
      sizeof(W3BmmaQKScratch) / sizeof(uint32_t);
  uint32_t* qk_words = reinterpret_cast<uint32_t*>(&operands.qk);
  for (int index = threadIdx.x; index < kQKScratchWords;
       index += blockDim.x) {
    qk_words[index] = 0;
  }
  for (int index = threadIdx.x; index < kTile * kBmmaKBits;
       index += blockDim.x) {
    attention_current[index] = 0;
    attention_increment[index] = 0;
  }
  __syncthreads();

  // A fragments for Q_t (W3) and dQ_t (A2). Two K words are real; the
  // remaining six words in the native K=256 fragment stay zero.
  for (int local_row = warp; local_row < kTile;
       local_row += kBmmaWarps) {
    const int row = row0 + local_row;
#pragma unroll
    for (int word = 0; word < kVitHeadDim / 32; ++word) {
      const int column = word * 32 + lane;
      const int q_value =
          static_cast<int>(q[static_cast<int64_t>(row) * kVitHeadDim +
                             column]);
      const int dq_value =
          row < tokens
              ? static_cast<int>(
                    dq_global[static_cast<int64_t>(row) * kVitHeadDim +
                              column])
              : 0;
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(q_value, plane) != 0);
        if (lane == 0) {
          operands.qk.a[plane][fragment_a_offset(local_row, word)] =
              bits;
        }
      }
      const uint32_t positive =
          __ballot_sync(0xffffffffu, dq_value > 0);
      const uint32_t negative =
          __ballot_sync(0xffffffffu, dq_value < 0);
      if (lane == 0) {
        operands.qk.a[3][fragment_a_offset(local_row, word)] =
            positive;
        operands.qk.a[4][fragment_a_offset(local_row, word)] =
            negative;
      }
    }
  }

  // B fragments for dK_t (A2) and K_(t-1) (W3). Each warp owns one
  // column inside every N8 tile, producing coalesced 32-lane ballots.
  for (int column_token = warp; column_token < kVitTokensPadded;
       column_token += kBmmaWarps) {
    const int tile = column_token / kBmmaNTile;
    const int local_column = column_token % kBmmaNTile;
#pragma unroll
    for (int word = 0; word < kVitHeadDim / 32; ++word) {
      const int feature = word * 32 + lane;
      const int k_value = static_cast<int>(
          k[static_cast<int64_t>(column_token) * kVitHeadDim + feature]);
      const int dk_value =
          column_token < tokens
              ? static_cast<int>(
                    dk_global[static_cast<int64_t>(column_token) *
                                  kVitHeadDim +
                              feature])
              : 0;
      const int previous = k_value - dk_value;
      const int offset = fragment_b8_offset(local_column, word);
      const uint32_t positive =
          __ballot_sync(0xffffffffu, dk_value > 0);
      const uint32_t negative =
          __ballot_sync(0xffffffffu, dk_value < 0);
      if (lane == 0) {
        operands.qk.b[tile][0][offset] = positive;
        operands.qk.b[tile][1][offset] = negative;
      }
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(previous, plane) != 0);
        if (lane == 0) {
          operands.qk.b[tile][2 + plane][offset] = bits;
        }
      }
    }
  }
  __syncthreads();

  constexpr int kWeightCoefficient[3] = {1, 2, -4};
  for (int tile = warp; tile < kBmmaQKColumnTiles;
       tile += kBmmaWarps) {
    int accumulator[4] = {0, 0, 0, 0};
#pragma unroll
    for (int plane = 0; plane < 3; ++plane) {
      const int coefficient = kWeightCoefficient[plane];
      // Q_t(W3) * dK_t(A2).
      bmma_scaled_accumulate(
          accumulator, operands.qk.a[plane],
          operands.qk.b[tile][0], coefficient, lane);
      bmma_scaled_accumulate(
          accumulator, operands.qk.a[plane],
          operands.qk.b[tile][1], -coefficient, lane);
      // dQ_t(A2) * K_(t-1)(W3).
      bmma_scaled_accumulate(
          accumulator, operands.qk.a[3],
          operands.qk.b[tile][2 + plane], coefficient, lane);
      bmma_scaled_accumulate(
          accumulator, operands.qk.a[4],
          operands.qk.b[tile][2 + plane], -coefficient, lane);
    }

    const int group = lane >> 2;
    const int thread_in_group = lane & 3;
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int local_row = group + (item >= 2 ? 8 : 0);
      const int row = row0 + local_row;
      const int col =
          tile * kBmmaNTile + 2 * thread_in_group + (item & 1);
      const int64_t padded =
          static_cast<int64_t>(row) * kVitTokensPadded + col;
      const int previous_score =
          initialize_state ? 0 : score_bh[padded];
      const int current_score = previous_score + accumulator[item];
      score_bh[padded] = current_score;

      int tracer = 0;
      int spike = 0;
      if (row < tokens && col < tokens) {
        tracer =
            initialize_state ? 0 : static_cast<int>(attention_bh[padded]);
        const int64_t lhs =
            2LL * score_scale_num * static_cast<int64_t>(current_score);
        const int64_t positive_boundary =
            score_scale_den * static_cast<int64_t>(2 * tracer + 1);
        const int64_t negative_boundary =
            score_scale_den * static_cast<int64_t>(2 * tracer - 1);
        if (lhs >= positive_boundary && tracer < attention_max) {
          spike = 1;
        } else if (lhs < negative_boundary && tracer > 0) {
          spike = -1;
        }
        tracer += spike;
        if constexpr (kEmitAuxiliaryOutputs) {
          const int64_t output_index =
              (static_cast<int64_t>(bh) * tokens + row) * tokens + col;
          attention_frame[output_index] = static_cast<int8_t>(spike);
        }
      }
      attention_bh[padded] = static_cast<int8_t>(tracer);
      attention_current[local_row * kBmmaKBits + col] =
          static_cast<int8_t>(tracer);
      attention_increment[local_row * kBmmaKBits + col] =
          static_cast<int8_t>(spike);
    }
  }
  __syncthreads();

  // Reuse the operand storage for AV.
  constexpr int kAVScratchWords =
      sizeof(W3BmmaAVScratch) / sizeof(uint32_t);
  uint32_t* av_words = reinterpret_cast<uint32_t*>(&operands.av);
  for (int index = threadIdx.x; index < kAVScratchWords;
       index += blockDim.x) {
    av_words[index] = 0;
  }
  __syncthreads();

  // A_t(W3) and dA_t(A2), with logical K=208 zero-padded to 256.
  for (int local_row = warp; local_row < kTile;
       local_row += kBmmaWarps) {
#pragma unroll
    for (int word = 0; word < kBmmaWords; ++word) {
      const int token = word * 32 + lane;
      const int attention_value = static_cast<int>(
          attention_current[local_row * kBmmaKBits + token]);
      const int increment_value = static_cast<int>(
          attention_increment[local_row * kBmmaKBits + token]);
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t bits = __ballot_sync(
            0xffffffffu,
            signed_bit_plane(attention_value, plane) != 0);
        if (lane == 0) {
          operands.av.a[plane][fragment_a_offset(local_row, word)] =
              bits;
        }
      }
      const uint32_t positive =
          __ballot_sync(0xffffffffu, increment_value > 0);
      const uint32_t negative =
          __ballot_sync(0xffffffffu, increment_value < 0);
      if (lane == 0) {
        operands.av.a[3][fragment_a_offset(local_row, word)] =
            positive;
        operands.av.a[4][fragment_a_offset(local_row, word)] =
            negative;
      }
    }
  }

  // dV_t(A2) and V_(t-1)(W3).
  for (int output_column = warp; output_column < kVitHeadDim;
       output_column += kBmmaWarps) {
    const int tile = output_column / kBmmaNTile;
    const int local_column = output_column % kBmmaNTile;
#pragma unroll
    for (int word = 0; word < kBmmaWords; ++word) {
      const int token = word * 32 + lane;
      const int v_value =
          token < kVitTokensPadded
              ? static_cast<int>(
                    v[static_cast<int64_t>(token) * kVitHeadDim +
                      output_column])
              : 0;
      const int dv_value =
          token < tokens
              ? static_cast<int>(
                    dv_global[static_cast<int64_t>(token) * kVitHeadDim +
                              output_column])
              : 0;
      const int previous = v_value - dv_value;
      const int offset = fragment_b8_offset(local_column, word);
      const uint32_t positive =
          __ballot_sync(0xffffffffu, dv_value > 0);
      const uint32_t negative =
          __ballot_sync(0xffffffffu, dv_value < 0);
      if (lane == 0) {
        operands.av.b[tile][0][offset] = positive;
        operands.av.b[tile][1][offset] = negative;
      }
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(previous, plane) != 0);
        if (lane == 0) {
          operands.av.b[tile][2 + plane][offset] = bits;
        }
      }
    }
  }
  __syncthreads();

  const int tile = warp;
  int accumulator[4] = {0, 0, 0, 0};
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    const int coefficient = kWeightCoefficient[plane];
    // A_t(W3) * dV_t(A2).
    bmma_scaled_accumulate(
        accumulator, operands.av.a[plane],
        operands.av.b[tile][0], coefficient, lane);
    bmma_scaled_accumulate(
        accumulator, operands.av.a[plane],
        operands.av.b[tile][1], -coefficient, lane);
    // dA_t(A2) * V_(t-1)(W3).
    bmma_scaled_accumulate(
        accumulator, operands.av.a[3],
        operands.av.b[tile][2 + plane], coefficient, lane);
    bmma_scaled_accumulate(
        accumulator, operands.av.a[4],
        operands.av.b[tile][2 + plane], -coefficient, lane);
  }

  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int local_row = group + (item >= 2 ? 8 : 0);
    const int row = row0 + local_row;
    const int col =
        tile * kBmmaNTile + 2 * thread_in_group + (item & 1);
    const int64_t padded =
        static_cast<int64_t>(row) * kVitHeadDim + col;
    int code = 0;
    if (row < tokens) {
      const int delta = accumulator[item];
      previous_av[padded] =
          initialize_state ? delta : previous_av[padded] + delta;
      const int64_t output_index =
          (static_cast<int64_t>(bh) * tokens + row) * kVitHeadDim + col;
      const float scaled =
          __fmul_rn(__int2float_rn(delta), output_scale);
      if constexpr (kEmitAuxiliaryOutputs) {
        if (emit_av_delta) av_delta[output_index] = delta;
        if (emit_scaled_av_delta) {
          store_float(scaled_av_delta, output_index, scaled);
        }
      }
      const float old_voltage =
          initialize_state
              ? 0.5f
              : load_float(after_attn_voltage, output_index);
      const float old_tracer =
          initialize_state
              ? 0.0f
              : load_float(after_attn_tracer, output_index);
      const float normalized =
          __fdiv_rn(scaled, after_attn_threshold);
      const float accumulated = __fadd_rn(old_voltage, normalized);
      if (accumulated >= 1.0f && old_tracer < after_attn_qmax) {
        code = 1;
      } else if (
          accumulated < 0.0f && old_tracer > after_attn_qmin) {
        code = -1;
      }
      store_float(
          after_attn_voltage,
          output_index,
          __fsub_rn(accumulated, static_cast<float>(code)));
      store_float(
          after_attn_tracer,
          output_index,
          __fadd_rn(old_tracer, static_cast<float>(code)));
    } else if (initialize_state) {
      previous_av[padded] = 0;
    }
    after_attn_codes[local_row * kVitHeadDim + col] =
        static_cast<int8_t>(code);
  }
  __syncthreads();

  const int batch_index = bh / heads;
  const int head = bh - batch_index * heads;
  if (warp < kTile / 2) {
#pragma unroll
    for (int row_item = 0; row_item < 2; ++row_item) {
      const int local_row = warp * 2 + row_item;
      const int row = row0 + local_row;
      const int code0 = static_cast<int>(
          after_attn_codes[local_row * kVitHeadDim + lane]);
      const int code1 = static_cast<int>(
          after_attn_codes[local_row * kVitHeadDim + lane + kWarp]);
      const uint32_t positive0 =
          __ballot_sync(0xffffffffu, code0 > 0);
      const uint32_t negative0 =
          __ballot_sync(0xffffffffu, code0 < 0);
      const uint32_t positive1 =
          __ballot_sync(0xffffffffu, code1 > 0);
      const uint32_t negative1 =
          __ballot_sync(0xffffffffu, code1 < 0);
      if (lane == 0 && row < tokens) {
        const int packed_row = batch_index * tokens + row;
        const int first_word = head * 2;
        packed_positive[
            packed_projection_offset(packed_row, first_word)] = positive0;
        packed_positive[
            packed_projection_offset(packed_row, first_word + 1)] = positive1;
        packed_negative[
            packed_projection_offset(packed_row, first_word)] = negative0;
        packed_negative[
            packed_projection_offset(packed_row, first_word + 1)] = negative1;
      }
    }
  }
  if (head == 0) {
    const int real_rows = min(kTile, max(0, tokens - row0));
    constexpr int padding_words =
        kVitProjectionPaddedWords - kVitProjectionWords;
    for (int item = threadIdx.x; item < real_rows * padding_words;
         item += blockDim.x) {
      const int row = row0 + item / padding_words;
      const int word = kVitProjectionWords + item % padding_words;
      const int packed_row = batch_index * tokens + row;
      const int64_t offset = packed_projection_offset(packed_row, word);
      packed_positive[offset] = 0;
      packed_negative[offset] = 0;
    }
  }
  const int rows = batch * tokens;
  const int padded_rows =
      ((rows + kPackRowsPerCoarseTile - 1) /
       kPackRowsPerCoarseTile) *
      kPackRowsPerCoarseTile;
  const int trailing_words =
      (padded_rows - rows) * kVitProjectionPaddedWords;
  constexpr int row_tiles = kVitTokensPadded / kTile;
  const int cta = bh * row_tiles + static_cast<int>(blockIdx.y);
  const int ctas = batch * heads * row_tiles;
  if (warp == 0) {
    for (int item = cta * kWarp + lane; item < trailing_words;
         item += ctas * kWarp) {
      const int row = rows + item / kVitProjectionPaddedWords;
      const int word = item % kVitProjectionPaddedWords;
      const int64_t offset = packed_projection_offset(row, word);
      packed_positive[offset] = 0;
      packed_negative[offset] = 0;
    }
  }
}

// Optimized bit-serial path: pack Q/K/V once per attention layer/timestep
// into compact logical bit planes, then let all 13 row CTAs reuse them.
// The first BMMA prototype above repacked K/V in every row CTA, which is
// correct but unlike the producer-packed W4A2 data path and unnecessarily
// repeats most of the packing work.
constexpr int kCompactQKWordsPerRow = kVitHeadDim / 32;
constexpr int kCompactQKPlaneWords =
    kVitTokensPadded * kCompactQKWordsPerRow;
constexpr int kCompactQKWordsPerBH =
    kBmmaPlanes * kCompactQKPlaneWords;
constexpr int kCompactVWordsPerColumn = kBmmaWords;
constexpr int kCompactVPlaneWords =
    kVitHeadDim * kCompactVWordsPerColumn;
constexpr int kCompactVWordsPerBH =
    kBmmaPlanes * kCompactVPlaneWords;

__device__ __forceinline__ void bmma_scaled_accumulate_registers(
    int (&accumulator)[4], const uint32_t (&a)[4],
    const uint32_t (&b)[2], int coefficient) {
  int partial[4] = {0, 0, 0, 0};
  bmma16x8x256_popc(partial, a, b);
#pragma unroll
  for (int item = 0; item < 4; ++item) {
    accumulator[item] += coefficient * partial[item];
  }
}

__global__ __launch_bounds__(kBmmaThreads)
void pack_w3a2_compact_qkv_kernel(
    const int8_t* __restrict__ q_frame,
    const int8_t* __restrict__ k_frame,
    const int8_t* __restrict__ v_frame,
    const int8_t* __restrict__ q_state,
    const int8_t* __restrict__ k_state,
    const int8_t* __restrict__ v_state,
    uint32_t* __restrict__ q_packed,
    uint32_t* __restrict__ k_packed,
    uint32_t* __restrict__ v_packed, int tokens) {
  const int bh = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  constexpr int64_t padded_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitHeadDim;
  const int64_t frame_stride =
      static_cast<int64_t>(tokens) * kVitHeadDim;
  const int8_t* q = q_state + static_cast<int64_t>(bh) * padded_stride;
  const int8_t* k = k_state + static_cast<int64_t>(bh) * padded_stride;
  const int8_t* v = v_state + static_cast<int64_t>(bh) * padded_stride;
  const int8_t* dq =
      q_frame + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* dk =
      k_frame + static_cast<int64_t>(bh) * frame_stride;
  const int8_t* dv =
      v_frame + static_cast<int64_t>(bh) * frame_stride;
  uint32_t* q_out =
      q_packed + static_cast<int64_t>(bh) * kCompactQKWordsPerBH;
  uint32_t* k_out =
      k_packed + static_cast<int64_t>(bh) * kCompactQKWordsPerBH;
  uint32_t* v_out =
      v_packed + static_cast<int64_t>(bh) * kCompactVWordsPerBH;

  for (int row = warp; row < kVitTokensPadded; row += kBmmaWarps) {
#pragma unroll
    for (int word = 0; word < kCompactQKWordsPerRow; ++word) {
      const int feature = word * 32 + lane;
      const int64_t padded_index =
          static_cast<int64_t>(row) * kVitHeadDim + feature;
      const int q_value = static_cast<int>(q[padded_index]);
      const int k_value = static_cast<int>(k[padded_index]);
      int dq_value = 0;
      int dk_value = 0;
      if (row < tokens) {
        const int64_t frame_index =
            static_cast<int64_t>(row) * kVitHeadDim + feature;
        dq_value = static_cast<int>(dq[frame_index]);
        dk_value = static_cast<int>(dk[frame_index]);
      }
      const int k_previous = k_value - dk_value;
      const int offset = row * kCompactQKWordsPerRow + word;
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t q_bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(q_value, plane) != 0);
        const uint32_t k_bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(k_previous, plane) != 0);
        if (lane == 0) {
          q_out[plane * kCompactQKPlaneWords + offset] = q_bits;
          k_out[(2 + plane) * kCompactQKPlaneWords + offset] =
              k_bits;
        }
      }
      const uint32_t dq_positive =
          __ballot_sync(0xffffffffu, dq_value > 0);
      const uint32_t dq_negative =
          __ballot_sync(0xffffffffu, dq_value < 0);
      const uint32_t dk_positive =
          __ballot_sync(0xffffffffu, dk_value > 0);
      const uint32_t dk_negative =
          __ballot_sync(0xffffffffu, dk_value < 0);
      if (lane == 0) {
        q_out[3 * kCompactQKPlaneWords + offset] = dq_positive;
        q_out[4 * kCompactQKPlaneWords + offset] = dq_negative;
        k_out[offset] = dk_positive;
        k_out[kCompactQKPlaneWords + offset] = dk_negative;
      }
    }
  }

  for (int column = warp; column < kVitHeadDim;
       column += kBmmaWarps) {
#pragma unroll
    for (int word = 0; word < kCompactVWordsPerColumn; ++word) {
      const int token = word * 32 + lane;
      int v_value = 0;
      int dv_value = 0;
      if (token < kVitTokensPadded) {
        v_value = static_cast<int>(
            v[static_cast<int64_t>(token) * kVitHeadDim + column]);
      }
      if (token < tokens) {
        dv_value = static_cast<int>(
            dv[static_cast<int64_t>(token) * kVitHeadDim + column]);
      }
      const int previous = v_value - dv_value;
      const int offset = column * kCompactVWordsPerColumn + word;
      const uint32_t positive =
          __ballot_sync(0xffffffffu, dv_value > 0);
      const uint32_t negative =
          __ballot_sync(0xffffffffu, dv_value < 0);
      if (lane == 0) {
        v_out[offset] = positive;
        v_out[kCompactVPlaneWords + offset] = negative;
      }
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(previous, plane) != 0);
        if (lane == 0) {
          v_out[(2 + plane) * kCompactVPlaneWords + offset] = bits;
        }
      }
    }
  }
}

template <bool kEmitAuxiliaryOutputs, typename FloatT = float>
__global__ __launch_bounds__(kBmmaThreads)
void aa_row_w3a2_bmma_compact_fused_vitb_pack_kernel(
    const uint32_t* __restrict__ q_packed,
    const uint32_t* __restrict__ k_packed,
    const uint32_t* __restrict__ v_packed,
    int32_t* __restrict__ score,
    int8_t* __restrict__ attention_state,
    int32_t* __restrict__ av_state,
    int8_t* __restrict__ attention_frame,
    int32_t* __restrict__ av_delta,
    FloatT* __restrict__ scaled_av_delta, float output_scale, int tokens,
    int64_t score_scale_num, int64_t score_scale_den, int attention_max,
    bool initialize_state, FloatT* __restrict__ after_attn_voltage,
    FloatT* __restrict__ after_attn_tracer,
    uint32_t* __restrict__ packed_positive,
    uint32_t* __restrict__ packed_negative,
    float after_attn_threshold, int after_attn_qmin, int after_attn_qmax,
    int batch, int heads, bool emit_av_delta,
    bool emit_scaled_av_delta) {
  const int bh = static_cast<int>(blockIdx.z);
  const int row0 = static_cast<int>(blockIdx.y) * kTile;
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int group = lane >> 2;
  const int thread_in_group = lane & 3;
  constexpr int64_t frame_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitHeadDim;
  constexpr int64_t score_stride =
      static_cast<int64_t>(kVitTokensPadded) * kVitTokensPadded;
  const uint32_t* q_bits =
      q_packed + static_cast<int64_t>(bh) * kCompactQKWordsPerBH;
  const uint32_t* k_bits =
      k_packed + static_cast<int64_t>(bh) * kCompactQKWordsPerBH;
  const uint32_t* v_bits =
      v_packed + static_cast<int64_t>(bh) * kCompactVWordsPerBH;
  int32_t* score_bh = score + static_cast<int64_t>(bh) * score_stride;
  int8_t* attention_bh =
      attention_state + static_cast<int64_t>(bh) * score_stride;
  int32_t* previous_av =
      av_state + static_cast<int64_t>(bh) * frame_stride;

  __shared__ __align__(32)
      int8_t attention_current[kTile * kBmmaKBits];
  __shared__ __align__(32)
      int8_t attention_increment[kTile * kBmmaKBits];
  __shared__ __align__(32)
      uint32_t attention_bits[kBmmaPlanes][kTile][kBmmaWords];
  __shared__ __align__(32)
      int8_t after_attn_codes[kTile * kVitHeadDim];

  for (int index = threadIdx.x; index < kTile * kBmmaKBits;
       index += blockDim.x) {
    attention_current[index] = 0;
    attention_increment[index] = 0;
  }
  __syncthreads();

  uint32_t q_fragment[3][4];
  uint32_t dq_fragment[2][4];
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    const uint32_t* plane_bits =
        q_bits + plane * kCompactQKPlaneWords;
    q_fragment[plane][0] =
        thread_in_group < kCompactQKWordsPerRow
            ? plane_bits[(row0 + group) * kCompactQKWordsPerRow +
                         thread_in_group]
            : 0;
    q_fragment[plane][1] =
        thread_in_group < kCompactQKWordsPerRow
            ? plane_bits[(row0 + group + 8) * kCompactQKWordsPerRow +
                         thread_in_group]
            : 0;
    q_fragment[plane][2] = 0;
    q_fragment[plane][3] = 0;
  }
#pragma unroll
  for (int plane = 0; plane < 2; ++plane) {
    const uint32_t* plane_bits =
        q_bits + (3 + plane) * kCompactQKPlaneWords;
    dq_fragment[plane][0] =
        thread_in_group < kCompactQKWordsPerRow
            ? plane_bits[(row0 + group) * kCompactQKWordsPerRow +
                         thread_in_group]
            : 0;
    dq_fragment[plane][1] =
        thread_in_group < kCompactQKWordsPerRow
            ? plane_bits[(row0 + group + 8) * kCompactQKWordsPerRow +
                         thread_in_group]
            : 0;
    dq_fragment[plane][2] = 0;
    dq_fragment[plane][3] = 0;
  }

  constexpr int kWeightCoefficient[3] = {1, 2, -4};
  for (int tile = warp; tile < kBmmaQKColumnTiles;
       tile += kBmmaWarps) {
    uint32_t dk_fragment[2][2];
    uint32_t k_previous_fragment[3][2];
    const int column = tile * kBmmaNTile + group;
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
      const uint32_t* plane_bits =
          k_bits + plane * kCompactQKPlaneWords;
      dk_fragment[plane][0] =
          thread_in_group < kCompactQKWordsPerRow
              ? plane_bits[column * kCompactQKWordsPerRow +
                           thread_in_group]
              : 0;
      dk_fragment[plane][1] = 0;
    }
#pragma unroll
    for (int plane = 0; plane < 3; ++plane) {
      const uint32_t* plane_bits =
          k_bits + (2 + plane) * kCompactQKPlaneWords;
      k_previous_fragment[plane][0] =
          thread_in_group < kCompactQKWordsPerRow
              ? plane_bits[column * kCompactQKWordsPerRow +
                           thread_in_group]
              : 0;
      k_previous_fragment[plane][1] = 0;
    }

    int accumulator[4] = {0, 0, 0, 0};
#pragma unroll
    for (int plane = 0; plane < 3; ++plane) {
      const int coefficient = kWeightCoefficient[plane];
      bmma_scaled_accumulate_registers(
          accumulator, q_fragment[plane], dk_fragment[0],
          coefficient);
      bmma_scaled_accumulate_registers(
          accumulator, q_fragment[plane], dk_fragment[1],
          -coefficient);
      bmma_scaled_accumulate_registers(
          accumulator, dq_fragment[0], k_previous_fragment[plane],
          coefficient);
      bmma_scaled_accumulate_registers(
          accumulator, dq_fragment[1], k_previous_fragment[plane],
          -coefficient);
    }

#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const int local_row = group + (item >= 2 ? 8 : 0);
      const int row = row0 + local_row;
      const int col =
          tile * kBmmaNTile + 2 * thread_in_group + (item & 1);
      const int64_t padded =
          static_cast<int64_t>(row) * kVitTokensPadded + col;
      const int previous_score =
          initialize_state ? 0 : score_bh[padded];
      const int current_score = previous_score + accumulator[item];
      score_bh[padded] = current_score;
      int tracer = 0;
      int spike = 0;
      if (row < tokens && col < tokens) {
        tracer =
            initialize_state ? 0 : static_cast<int>(attention_bh[padded]);
        const int64_t lhs =
            2LL * score_scale_num * static_cast<int64_t>(current_score);
        const int64_t positive_boundary =
            score_scale_den * static_cast<int64_t>(2 * tracer + 1);
        const int64_t negative_boundary =
            score_scale_den * static_cast<int64_t>(2 * tracer - 1);
        if (lhs >= positive_boundary && tracer < attention_max) {
          spike = 1;
        } else if (lhs < negative_boundary && tracer > 0) {
          spike = -1;
        }
        tracer += spike;
        if constexpr (kEmitAuxiliaryOutputs) {
          const int64_t output_index =
              (static_cast<int64_t>(bh) * tokens + row) * tokens + col;
          attention_frame[output_index] = static_cast<int8_t>(spike);
        }
      }
      attention_bh[padded] = static_cast<int8_t>(tracer);
      attention_current[local_row * kBmmaKBits + col] =
          static_cast<int8_t>(tracer);
      attention_increment[local_row * kBmmaKBits + col] =
          static_cast<int8_t>(spike);
    }
  }
  __syncthreads();

  for (int local_row = warp; local_row < kTile;
       local_row += kBmmaWarps) {
#pragma unroll
    for (int word = 0; word < kBmmaWords; ++word) {
      const int token = word * 32 + lane;
      const int current = static_cast<int>(
          attention_current[local_row * kBmmaKBits + token]);
      const int increment = static_cast<int>(
          attention_increment[local_row * kBmmaKBits + token]);
#pragma unroll
      for (int plane = 0; plane < 3; ++plane) {
        const uint32_t bits = __ballot_sync(
            0xffffffffu, signed_bit_plane(current, plane) != 0);
        if (lane == 0) {
          attention_bits[plane][local_row][word] = bits;
        }
      }
      const uint32_t positive =
          __ballot_sync(0xffffffffu, increment > 0);
      const uint32_t negative =
          __ballot_sync(0xffffffffu, increment < 0);
      if (lane == 0) {
        attention_bits[3][local_row][word] = positive;
        attention_bits[4][local_row][word] = negative;
      }
    }
  }
  __syncthreads();

  uint32_t attention_fragment[3][4];
  uint32_t d_attention_fragment[2][4];
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    attention_fragment[plane][0] =
        attention_bits[plane][group][thread_in_group];
    attention_fragment[plane][1] =
        attention_bits[plane][group + 8][thread_in_group];
    attention_fragment[plane][2] =
        attention_bits[plane][group][thread_in_group + 4];
    attention_fragment[plane][3] =
        attention_bits[plane][group + 8][thread_in_group + 4];
  }
#pragma unroll
  for (int plane = 0; plane < 2; ++plane) {
    d_attention_fragment[plane][0] =
        attention_bits[3 + plane][group][thread_in_group];
    d_attention_fragment[plane][1] =
        attention_bits[3 + plane][group + 8][thread_in_group];
    d_attention_fragment[plane][2] =
        attention_bits[3 + plane][group][thread_in_group + 4];
    d_attention_fragment[plane][3] =
        attention_bits[3 + plane][group + 8][thread_in_group + 4];
  }

  const int tile = warp;
  const int column = tile * kBmmaNTile + group;
  uint32_t dv_fragment[2][2];
  uint32_t v_previous_fragment[3][2];
#pragma unroll
  for (int plane = 0; plane < 2; ++plane) {
    const uint32_t* plane_bits =
        v_bits + plane * kCompactVPlaneWords;
    dv_fragment[plane][0] =
        plane_bits[column * kCompactVWordsPerColumn +
                   thread_in_group];
    dv_fragment[plane][1] =
        plane_bits[column * kCompactVWordsPerColumn +
                   thread_in_group + 4];
  }
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    const uint32_t* plane_bits =
        v_bits + (2 + plane) * kCompactVPlaneWords;
    v_previous_fragment[plane][0] =
        plane_bits[column * kCompactVWordsPerColumn +
                   thread_in_group];
    v_previous_fragment[plane][1] =
        plane_bits[column * kCompactVWordsPerColumn +
                   thread_in_group + 4];
  }

  int accumulator[4] = {0, 0, 0, 0};
#pragma unroll
  for (int plane = 0; plane < 3; ++plane) {
    const int coefficient = kWeightCoefficient[plane];
    bmma_scaled_accumulate_registers(
        accumulator, attention_fragment[plane], dv_fragment[0],
        coefficient);
    bmma_scaled_accumulate_registers(
        accumulator, attention_fragment[plane], dv_fragment[1],
        -coefficient);
    bmma_scaled_accumulate_registers(
        accumulator, d_attention_fragment[0],
        v_previous_fragment[plane], coefficient);
    bmma_scaled_accumulate_registers(
        accumulator, d_attention_fragment[1],
        v_previous_fragment[plane], -coefficient);
  }

#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int local_row = group + (item >= 2 ? 8 : 0);
    const int row = row0 + local_row;
    const int col =
        tile * kBmmaNTile + 2 * thread_in_group + (item & 1);
    const int64_t padded =
        static_cast<int64_t>(row) * kVitHeadDim + col;
    int code = 0;
    if (row < tokens) {
      const int delta = accumulator[item];
      previous_av[padded] =
          initialize_state ? delta : previous_av[padded] + delta;
      const int64_t output_index =
          (static_cast<int64_t>(bh) * tokens + row) * kVitHeadDim + col;
      const float scaled =
          __fmul_rn(__int2float_rn(delta), output_scale);
      if constexpr (kEmitAuxiliaryOutputs) {
        if (emit_av_delta) av_delta[output_index] = delta;
        if (emit_scaled_av_delta) {
          store_float(scaled_av_delta, output_index, scaled);
        }
      }
      const float old_voltage =
          initialize_state
              ? 0.5f
              : load_float(after_attn_voltage, output_index);
      const float old_tracer =
          initialize_state
              ? 0.0f
              : load_float(after_attn_tracer, output_index);
      const float normalized =
          __fdiv_rn(scaled, after_attn_threshold);
      const float accumulated = __fadd_rn(old_voltage, normalized);
      if (accumulated >= 1.0f && old_tracer < after_attn_qmax) {
        code = 1;
      } else if (
          accumulated < 0.0f && old_tracer > after_attn_qmin) {
        code = -1;
      }
      store_float(
          after_attn_voltage,
          output_index,
          __fsub_rn(accumulated, static_cast<float>(code)));
      store_float(
          after_attn_tracer,
          output_index,
          __fadd_rn(old_tracer, static_cast<float>(code)));
    } else if (initialize_state) {
      previous_av[padded] = 0;
    }
    after_attn_codes[local_row * kVitHeadDim + col] =
        static_cast<int8_t>(code);
  }
  __syncthreads();

  const int batch_index = bh / heads;
  const int head = bh - batch_index * heads;
  if (warp < kTile / 2) {
#pragma unroll
    for (int row_item = 0; row_item < 2; ++row_item) {
      const int local_row = warp * 2 + row_item;
      const int row = row0 + local_row;
      const int code0 = static_cast<int>(
          after_attn_codes[local_row * kVitHeadDim + lane]);
      const int code1 = static_cast<int>(
          after_attn_codes[local_row * kVitHeadDim + lane + kWarp]);
      const uint32_t positive0 =
          __ballot_sync(0xffffffffu, code0 > 0);
      const uint32_t negative0 =
          __ballot_sync(0xffffffffu, code0 < 0);
      const uint32_t positive1 =
          __ballot_sync(0xffffffffu, code1 > 0);
      const uint32_t negative1 =
          __ballot_sync(0xffffffffu, code1 < 0);
      if (lane == 0 && row < tokens) {
        const int packed_row = batch_index * tokens + row;
        const int first_word = head * 2;
        packed_positive[
            packed_projection_offset(packed_row, first_word)] = positive0;
        packed_positive[
            packed_projection_offset(packed_row, first_word + 1)] = positive1;
        packed_negative[
            packed_projection_offset(packed_row, first_word)] = negative0;
        packed_negative[
            packed_projection_offset(packed_row, first_word + 1)] = negative1;
      }
    }
  }
  if (head == 0) {
    const int real_rows = min(kTile, max(0, tokens - row0));
    constexpr int padding_words =
        kVitProjectionPaddedWords - kVitProjectionWords;
    for (int item = threadIdx.x; item < real_rows * padding_words;
         item += blockDim.x) {
      const int row = row0 + item / padding_words;
      const int word = kVitProjectionWords + item % padding_words;
      const int packed_row = batch_index * tokens + row;
      const int64_t offset = packed_projection_offset(packed_row, word);
      packed_positive[offset] = 0;
      packed_negative[offset] = 0;
    }
  }
  const int rows = batch * tokens;
  const int padded_rows =
      ((rows + kPackRowsPerCoarseTile - 1) /
       kPackRowsPerCoarseTile) *
      kPackRowsPerCoarseTile;
  const int trailing_words =
      (padded_rows - rows) * kVitProjectionPaddedWords;
  constexpr int row_tiles = kVitTokensPadded / kTile;
  const int cta = bh * row_tiles + static_cast<int>(blockIdx.y);
  const int ctas = batch * heads * row_tiles;
  if (warp == 0) {
    for (int item = cta * kWarp + lane; item < trailing_words;
         item += ctas * kWarp) {
      const int row = rows + item / kVitProjectionPaddedWords;
      const int word = item % kVitProjectionPaddedWords;
      const int64_t offset = packed_projection_offset(row, word);
      packed_positive[offset] = 0;
      packed_negative[offset] = 0;
    }
  }
}

bool use_w3a2_bmma_aa() {
  static const bool enabled = [] {
    const char* value = std::getenv("BGEMM_IMMA_AA_W3A2");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool use_w3a2_bmma_compact_aa() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("BGEMM_IMMA_AA_W3A2_COMPACT");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool use_w3a2_s4_aa() {
  static const bool enabled = [] {
    const char* value = std::getenv("BGEMM_IMMA_AA_W3A2_S4");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool force_legacy_av() {
  static const bool enabled = [] {
    const char* value = std::getenv("BGEMM_IMMA_AV_LEGACY");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool force_unfused_aa() {
  static const bool enabled = [] {
    const char* value = std::getenv("BGEMM_IMMA_AA_UNFUSED");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

int fused_aa_warps() {
  static const int warps = [] {
    const char* value = std::getenv("BGEMM_IMMA_AA_FUSED_WARPS");
    if (value == nullptr || value[0] == '\0') return 8;
    if (value[0] == '4' && value[1] == '\0') return 4;
    if (value[0] == '8' && value[1] == '\0') return 8;
    if (value[0] == '1' && value[1] == '6' && value[2] == '\0') return 16;
    return 8;
  }();
  return warps;
}

int blocks_for(int64_t elements) {
  const int64_t requested = (elements + kThreads - 1) / kThreads;
  return (int)std::min<int64_t>(requested, 4096);
}

int64_t ceil_div_positive_denominator(int64_t numerator, int64_t denominator) {
  TORCH_CHECK(denominator > 0, "cutoff denominator must be positive");
  const int64_t quotient = numerator / denominator;
  const int64_t remainder = numerator % denominator;
  return quotient + (remainder > 0 ? 1 : 0);
}

AttentionCutoffs make_attention_cutoffs(
    int64_t score_scale_num, int64_t score_scale_den) {
  AttentionCutoffs cutoffs{};
  const int64_t denominator = 2LL * score_scale_num;
  for (int tracer = 0; tracer <= 2; ++tracer) {
    const int64_t positive = ceil_div_positive_denominator(
        score_scale_den * static_cast<int64_t>(2 * tracer + 1),
        denominator);
    const int64_t negative = ceil_div_positive_denominator(
        score_scale_den * static_cast<int64_t>(2 * tracer - 1),
        denominator);
    TORCH_CHECK(
        positive >= std::numeric_limits<int>::min() &&
            positive <= std::numeric_limits<int>::max() &&
            negative >= std::numeric_limits<int>::min() &&
            negative <= std::numeric_limits<int>::max(),
        "attention cutoff exceeds INT32");
    cutoffs.positive[tracer] = static_cast<int>(positive);
    cutoffs.negative[tracer] = static_cast<int>(negative);
  }
  return cutoffs;
}

}  // namespace

void imma_aa_step_out_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor score, torch::Tensor attention_state,
    torch::Tensor av_state, torch::Tensor attention_frame,
    torch::Tensor av_delta, torch::Tensor scaled_av_delta,
    int64_t tokens_64, int64_t timestep,
    int64_t score_scale_num, int64_t score_scale_den,
    int64_t attention_max, double output_scale, bool states_preupdated) {
  check_cuda_contiguous(q_frame, torch::kInt8, "q_frame");
  check_cuda_contiguous(k_frame, torch::kInt8, "k_frame");
  check_cuda_contiguous(v_frame, torch::kInt8, "v_frame");
  check_cuda_contiguous(q_state, torch::kInt8, "q_state");
  check_cuda_contiguous(k_state, torch::kInt8, "k_state");
  check_cuda_contiguous(v_state, torch::kInt8, "v_state");
  check_cuda_contiguous(score, torch::kInt32, "score");
  check_cuda_contiguous(attention_state, torch::kInt8, "attention_state");
  check_cuda_contiguous(av_state, torch::kInt32, "av_state");
  check_cuda_contiguous(attention_frame, torch::kInt8, "attention_frame");
  check_cuda_contiguous(av_delta, torch::kInt32, "av_delta");
  TORCH_CHECK(
      scaled_av_delta.is_cuda() && scaled_av_delta.is_contiguous() &&
          (scaled_av_delta.scalar_type() == torch::kFloat32 ||
           scaled_av_delta.scalar_type() == torch::kFloat16),
      "scaled_av_delta must be contiguous CUDA float32 or float16");

  TORCH_CHECK(q_frame.dim() == 3,
              "Q/K/V frames must have shape [batch_heads,tokens,head_dim]");
  TORCH_CHECK(q_frame.sizes() == k_frame.sizes() &&
                  q_frame.sizes() == v_frame.sizes(),
              "Q/K/V frames must have identical shapes");
  const int64_t batch_heads_64 = q_frame.size(0);
  const int64_t frame_tokens_64 = q_frame.size(1);
  const int64_t head_dim_64 = q_frame.size(2);
  TORCH_CHECK(tokens_64 == frame_tokens_64,
              "tokens must match the frame shape");
  TORCH_CHECK(batch_heads_64 > 0 && tokens_64 > 0 && head_dim_64 > 0,
              "AA dimensions must be nonzero");
  TORCH_CHECK(head_dim_64 % kTile == 0,
              "head_dim must be a multiple of 16 for IMMA");
  const int64_t tokens_padded_64 = ((tokens_64 + kTile - 1) / kTile) * kTile;
  TORCH_CHECK(q_state.sizes() == torch::IntArrayRef(
                                      {batch_heads_64, tokens_padded_64,
                                       head_dim_64}) &&
                  k_state.sizes() == q_state.sizes() &&
                  v_state.sizes() == q_state.sizes(),
              "padded Q/K/V state shapes are invalid");
  TORCH_CHECK(score.sizes() == torch::IntArrayRef(
                                   {batch_heads_64, tokens_padded_64,
                                    tokens_padded_64}),
              "padded score shape is invalid");
  TORCH_CHECK(attention_state.sizes() == score.sizes(),
              "padded attention state shape is invalid");
  TORCH_CHECK(av_state.sizes() == q_state.sizes(),
              "padded AV state shape is invalid");
  TORCH_CHECK(attention_frame.sizes() == torch::IntArrayRef(
                                             {batch_heads_64, tokens_64,
                                              tokens_64}),
              "attention output workspace shape is invalid");
  TORCH_CHECK(av_delta.sizes() == torch::IntArrayRef(
                                    {batch_heads_64, tokens_64, head_dim_64}),
              "AV output workspace shape is invalid");
  TORCH_CHECK(scaled_av_delta.sizes() == av_delta.sizes(),
              "scaled AV output workspace shape is invalid");
  TORCH_CHECK(timestep >= 0, "timestep must be nonnegative");
  TORCH_CHECK(score_scale_num > 0 && score_scale_num <= 1000000000LL,
              "score_scale_num must be in [1,1e9]");
  TORCH_CHECK(score_scale_den > 0 && score_scale_den <= 1000000000LL,
              "score_scale_den must be in [1,1e9]");
  TORCH_CHECK(attention_max > 0 && attention_max <= 127,
              "attention_max must be in [1,127]");
  TORCH_CHECK(std::isfinite(output_scale) && output_scale > 0.0,
              "output_scale must be finite and positive");
  TORCH_CHECK(batch_heads_64 <= 65535 && tokens_padded_64 <= 65535 &&
                  head_dim_64 <= 65535,
              "AA dimensions exceed the CUDA launch range");

  const auto device = q_frame.device();
  for (const auto& tensor : {k_frame, v_frame, q_state, k_state, v_state,
                             score, attention_state, av_state,
                             attention_frame, av_delta, scaled_av_delta}) {
    TORCH_CHECK(tensor.device() == device,
                "all AA tensors must share one CUDA device");
  }
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_frame.get_device());
  const int batch_heads = (int)batch_heads_64;
  const int tokens = (int)tokens_64;
  const int tokens_padded = (int)tokens_padded_64;
  const int head_dim = (int)head_dim_64;
  const bool initialize_state = timestep == 0;
  const bool use_fused_vitb =
      tokens_padded == kVitTokensPadded && head_dim == kVitHeadDim &&
      !force_unfused_aa();

  if (!states_preupdated) {
    const int64_t frame_elements =
        initialize_state ? q_state.numel() : q_frame.numel();
    update_padded_states_kernel<<<blocks_for(frame_elements), kThreads, 0,
                                  stream>>>(
        q_frame.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(),
        v_frame.data_ptr<int8_t>(), q_state.data_ptr<int8_t>(),
        k_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
        av_state.data_ptr<int32_t>(), batch_heads, tokens, tokens_padded,
        head_dim, initialize_state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  if (use_fused_vitb) {
    const dim3 fused_grid(1, tokens_padded / kTile, batch_heads);
    const __half score_scale_fp16 = __float2half_rn(
        static_cast<float>(score_scale_num) /
        static_cast<float>(score_scale_den));
    const auto launch_fused = [&](auto warp_count) {
      constexpr int kFusedWarps = decltype(warp_count)::value;
      aa_row_fused_vitb_kernel<kFusedWarps, false, true, float>
          <<<fused_grid, kFusedWarps * kWarp, 0, stream>>>(
              q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
              v_state.data_ptr<int8_t>(),
              reinterpret_cast<const uint8_t*>(q_state.data_ptr<int8_t>()),
              reinterpret_cast<const uint8_t*>(v_state.data_ptr<int8_t>()),
              score.data_ptr<int32_t>(),
              attention_state.data_ptr<int8_t>(),
              av_state.data_ptr<int32_t>(),
              attention_frame.data_ptr<int8_t>(),
              av_delta.data_ptr<int32_t>(),
              scaled_av_delta.data_ptr<float>(), (float)output_scale, tokens,
              score_scale_num, score_scale_den, (int)attention_max,
              score_scale_fp16, initialize_state,
              static_cast<float*>(nullptr),
              static_cast<float*>(nullptr),
              static_cast<uint32_t*>(nullptr),
              static_cast<uint32_t*>(nullptr),
              static_cast<uint32_t*>(nullptr),
              static_cast<const float*>(nullptr),
              static_cast<const float*>(nullptr),
              static_cast<const int32_t*>(nullptr),
              1.0f, 1.0f, 0, 0, 0, 0,
              true, true, AttentionCutoffs{}, false);
    };
    switch (fused_aa_warps()) {
      case 4:
        launch_fused(std::integral_constant<int, 4>{});
        break;
      case 16:
        launch_fused(std::integral_constant<int, 16>{});
        break;
      default:
        launch_fused(std::integral_constant<int, 8>{});
        break;
    }
  } else {
    const dim3 qk_grid(tokens_padded / kTile, tokens_padded / kTile,
                       batch_heads);
    qk_imma_kernel<<<qk_grid, kWarp, 0, stream>>>(
        q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
        score.data_ptr<int32_t>(), tokens_padded, head_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t attention_elements =
        initialize_state ? attention_state.numel() : attention_frame.numel();
    attention_neuron_kernel<<<blocks_for(attention_elements), kThreads, 0,
                              stream>>>(
        score.data_ptr<int32_t>(), attention_state.data_ptr<int8_t>(),
        attention_frame.data_ptr<int8_t>(), batch_heads, tokens,
        tokens_padded, score_scale_num, score_scale_den,
        (int)attention_max, initialize_state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (tokens_padded == kVitTokensPadded && head_dim == kVitHeadDim &&
        !force_legacy_av()) {
      const dim3 av_grid(1, tokens_padded / kTile, batch_heads);
      av_imma_grouped_vitb_kernel<<<av_grid, kVitAvThreads, 0, stream>>>(
          attention_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
          av_state.data_ptr<int32_t>(), av_delta.data_ptr<int32_t>(),
          scaled_av_delta.data_ptr<float>(), (float)output_scale, tokens,
          initialize_state);
    } else {
      const dim3 av_grid(head_dim / kTile, tokens_padded / kTile,
                         batch_heads);
      if (scaled_av_delta.scalar_type() == torch::kFloat16) {
        av_imma_legacy_kernel<__half><<<av_grid, kWarp, 0, stream>>>(
            attention_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
            av_state.data_ptr<int32_t>(), av_delta.data_ptr<int32_t>(),
            reinterpret_cast<__half*>(
                scaled_av_delta.data_ptr<at::Half>()),
            (float)output_scale, tokens, tokens_padded, head_dim,
            initialize_state);
      } else {
        av_imma_legacy_kernel<float><<<av_grid, kWarp, 0, stream>>>(
            attention_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
            av_state.data_ptr<int32_t>(), av_delta.data_ptr<int32_t>(),
            scaled_av_delta.data_ptr<float>(), (float)output_scale, tokens,
            tokens_padded, head_dim, initialize_state);
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

}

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
    torch::Tensor attention_bias_cutoffs,
    int64_t tokens_64, int64_t timestep,
    int64_t score_scale_num, int64_t score_scale_den,
    int64_t attention_max, double output_scale,
    double after_attn_threshold, int64_t qmin, int64_t qmax,
    int64_t batch_64, int64_t heads_64, bool states_preupdated,
    bool emit_av_delta, bool emit_scaled_av_delta,
    bool emit_auxiliary_outputs, int64_t optimization_mode,
    bool has_bias_allocation) {
  const bool compact_av_state =
      optimization_mode >= 15 &&
      attention_max * tokens_64 * 8 <=
          std::numeric_limits<int16_t>::max();
  const bool compact_attention_state = optimization_mode >= 16;
  check_cuda_contiguous(q_frame, torch::kInt8, "q_frame");
  check_cuda_contiguous(k_frame, torch::kInt8, "k_frame");
  check_cuda_contiguous(v_frame, torch::kInt8, "v_frame");
  check_cuda_contiguous(q_state, torch::kInt8, "q_state");
  check_cuda_contiguous(k_state, torch::kInt8, "k_state");
  check_cuda_contiguous(v_state, torch::kInt8, "v_state");
  TORCH_CHECK(
      optimization_mode < 14 ||
          (qk_s4.is_cuda() && qk_s4.is_contiguous() &&
           qk_s4.scalar_type() == torch::kUInt8 &&
           v_s4_t.is_cuda() && v_s4_t.is_contiguous() &&
           v_s4_t.scalar_type() == torch::kUInt8),
      "S10.3 packed Q/K/V state must be contiguous CUDA uint8");
  check_cuda_contiguous(score, torch::kInt32, "score");
  check_cuda_contiguous(
      attention_state,
      compact_attention_state ? torch::kUInt8 : torch::kInt8,
      "attention_state");
  check_cuda_contiguous(
      av_state, compact_av_state ? torch::kInt16 : torch::kInt32, "av_state");
  check_cuda_contiguous(attention_frame, torch::kInt8, "attention_frame");
  check_cuda_contiguous(av_delta, torch::kInt32, "av_delta");
  TORCH_CHECK(
      scaled_av_delta.is_cuda() && scaled_av_delta.is_contiguous() &&
          (scaled_av_delta.scalar_type() == torch::kFloat32 ||
           scaled_av_delta.scalar_type() == torch::kFloat16),
      "scaled_av_delta must be contiguous CUDA float32 or float16");
  TORCH_CHECK(
      after_attn_voltage.is_cuda() && after_attn_voltage.is_contiguous() &&
          after_attn_voltage.scalar_type() == scaled_av_delta.scalar_type(),
      "after_attn_voltage must match scaled_av_delta dtype");
  TORCH_CHECK(
      after_attn_tracer.is_cuda() && after_attn_tracer.is_contiguous() &&
          (after_attn_tracer.scalar_type() ==
               scaled_av_delta.scalar_type() ||
           (optimization_mode >= 3 &&
            after_attn_tracer.scalar_type() == torch::kInt8)),
      "after_attn_tracer must match scaled_av_delta dtype or use S5 int8");
  check_cuda_contiguous(
      after_attn_packed_state, torch::kInt32, "after_attn_packed_state");
  check_cuda_contiguous(positive, torch::kInt32, "positive");
  check_cuda_contiguous(negative, torch::kInt32, "negative");
  TORCH_CHECK(
      attention_bias_prefix.is_cuda() &&
          attention_bias_prefix.is_contiguous() &&
          attention_bias_prefix.scalar_type() ==
              scaled_av_delta.scalar_type(),
      "attention_bias_prefix must match scaled_av_delta dtype");
  TORCH_CHECK(
      after_attn_bias.is_cuda() && after_attn_bias.is_contiguous() &&
          after_attn_bias.scalar_type() == scaled_av_delta.scalar_type(),
      "after_attn_bias must match scaled_av_delta dtype");

  TORCH_CHECK(q_frame.dim() == 3,
              "Q/K/V frames must have shape [batch_heads,tokens,head_dim]");
  TORCH_CHECK(q_frame.sizes() == k_frame.sizes() &&
                  q_frame.sizes() == v_frame.sizes(),
              "Q/K/V frames must have identical shapes");
  const int64_t batch_heads_64 = q_frame.size(0);
  const int64_t frame_tokens_64 = q_frame.size(1);
  const int64_t head_dim_64 = q_frame.size(2);
  TORCH_CHECK(tokens_64 == frame_tokens_64,
              "tokens must match the frame shape");
  TORCH_CHECK(
      (tokens_64 == 197 || tokens_64 == 1601 || tokens_64 == 3061) &&
          head_dim_64 == kVitHeadDim,
      "fused after-attn pack requires ViT-B D=64 and "
      "N in {197,1601,3061}");
  TORCH_CHECK(batch_64 > 0 && heads_64 > 0 &&
                  batch_heads_64 == batch_64 * heads_64,
              "batch/heads do not match Q/K/V frames");
  TORCH_CHECK(heads_64 * head_dim_64 == kVitProjectionColumns,
              "fused after-attn pack requires H*D=768");
  TORCH_CHECK(batch_heads_64 <= 65535,
              "batch_heads exceeds the CUDA launch range");
  const int64_t tokens_padded_64 =
      ((tokens_64 + kTile - 1) / kTile) * kTile;
  const int64_t attention_k_padded_64 =
      ((tokens_64 + 63) / 64) * 64;
  TORCH_CHECK(q_state.sizes() == torch::IntArrayRef(
                                      {batch_heads_64, tokens_padded_64,
                                       head_dim_64}) &&
                  k_state.sizes() == q_state.sizes() &&
                  v_state.sizes() == q_state.sizes(),
              "padded Q/K/V state shapes are invalid");
  TORCH_CHECK(
      optimization_mode < 14 ||
          (qk_s4.device() == q_frame.device() &&
           v_s4_t.device() == q_frame.device() &&
           qk_s4.sizes() == torch::IntArrayRef(
               {2, batch_heads_64, tokens_padded_64, kVitHeadDim / 2}) &&
           v_s4_t.sizes() == torch::IntArrayRef(
               {batch_heads_64, kVitHeadDim,
                attention_k_padded_64 / 2})),
      "S10.3 packed state shapes must use M16 Q/K padding and M64 V padding");
  TORCH_CHECK(
      optimization_mode < 14 ||
          (states_preupdated && !emit_auxiliary_outputs &&
           !emit_av_delta && !emit_scaled_av_delta && batch_64 == 1 &&
           heads_64 == 12),
      "S10.3 INT4 AA requires B1/H12 preupdated production state and no diagnostics");
  const std::vector<int64_t> score_shape = {
      batch_heads_64, tokens_padded_64, tokens_padded_64};
  TORCH_CHECK(
      (!emit_auxiliary_outputs && score.numel() >= 1) ||
          score.sizes() == score_shape,
      "padded score shape is invalid");
  TORCH_CHECK(
      compact_attention_state
          ? attention_state.sizes() == torch::IntArrayRef(
                {batch_heads_64, tokens_padded_64 / kTile,
                 tokens_padded_64 / 8, kWarp})
          : attention_state.sizes() == score_shape,
      "padded/compact attention state shape is invalid");
  TORCH_CHECK(av_state.sizes() == q_state.sizes(),
              "padded AV state shape is invalid");
  const std::vector<int64_t> attention_frame_shape = {
      batch_heads_64, tokens_64, tokens_64};
  const std::vector<int64_t> av_output_shape = {
      batch_heads_64, tokens_64, head_dim_64};
  TORCH_CHECK(
      (!emit_auxiliary_outputs && attention_frame.numel() >= 1) ||
          attention_frame.sizes() == attention_frame_shape,
      "attention output workspace shape is invalid");
  TORCH_CHECK(
      (!emit_auxiliary_outputs && av_delta.numel() >= 1 &&
       scaled_av_delta.numel() >= 1) ||
          (av_delta.sizes() == av_output_shape &&
           scaled_av_delta.sizes() == av_output_shape),
      "AV output workspace shapes are invalid");
  const bool uses_packed_after_state =
      optimization_mode == 9 || optimization_mode == 10;
  TORCH_CHECK(
      uses_packed_after_state ||
          (after_attn_voltage.sizes() ==
              torch::IntArrayRef(
                  {batch_64, heads_64, tokens_64, head_dim_64}) &&
           after_attn_tracer.sizes() == after_attn_voltage.sizes()),
      "after-attn state must have shape [B,H,N,D]");
  TORCH_CHECK(
      (!uses_packed_after_state && after_attn_packed_state.numel() >= 1) ||
          after_attn_packed_state.sizes() ==
              torch::IntArrayRef(
                  {batch_64, heads_64, tokens_64, head_dim_64}),
      "packed after-attn state has an invalid shape");
  const int64_t rows = batch_64 * tokens_64;
  const int64_t padded_rows =
      ((rows + kPackRowsPerCoarseTile - 1) /
       kPackRowsPerCoarseTile) *
      kPackRowsPerCoarseTile;
  const int64_t packed_words =
      padded_rows * kVitProjectionPaddedWords;
  TORCH_CHECK(positive.numel() == packed_words &&
                  negative.numel() == packed_words,
              "positive/negative packed workspaces have the wrong size");
  TORCH_CHECK(timestep >= 0, "timestep must be nonnegative");
  TORCH_CHECK(score_scale_num > 0 && score_scale_num <= 1000000000LL,
              "score_scale_num must be in [1,1e9]");
  TORCH_CHECK(score_scale_den > 0 && score_scale_den <= 1000000000LL,
              "score_scale_den must be in [1,1e9]");
  TORCH_CHECK(attention_max > 0 && attention_max <= 127,
              "attention_max must be in [1,127]");
  TORCH_CHECK(std::isfinite(output_scale) && output_scale > 0.0,
              "output_scale must be finite and positive");
  TORCH_CHECK(std::isfinite(after_attn_threshold) &&
                  after_attn_threshold > 0.0,
              "after_attn_threshold must be finite and positive");
  TORCH_CHECK(qmin <= 0 && qmax >= 0 && qmin <= qmax,
              "qmin/qmax must straddle zero");
  TORCH_CHECK(
      optimization_mode >= 0 && optimization_mode <= 18,
      "optimization_mode must be in [0,18]");
  TORCH_CHECK(
      !has_bias_allocation || optimization_mode != 4,
      "direct-cumulative AA mode does not support current bias allocation");
  TORCH_CHECK(
      optimization_mode != 11 ||
          (has_bias_allocation &&
           scaled_av_delta.scalar_type() == torch::kFloat16),
      "S7.1 FP16 attention-bias mode requires bias allocation and FP16 state");
  TORCH_CHECK(
      (optimization_mode < 12 || optimization_mode > 18) ||
          (has_bias_allocation &&
           scaled_av_delta.scalar_type() == torch::kFloat16 &&
           attention_max == 2),
      "S7.2/S10 integer attention-cutoff modes require bias allocation, "
      "FP16 state, and attention_max=2");
  TORCH_CHECK(
      attention_bias_prefix.numel() == tokens_64,
      "attention_bias_prefix must have one value per token");
  TORCH_CHECK(
      (optimization_mode < 12 || optimization_mode > 18) ||
          (attention_bias_cutoffs.is_cuda() &&
           attention_bias_cutoffs.get_device() == q_frame.get_device() &&
           attention_bias_cutoffs.scalar_type() == torch::kInt32 &&
           attention_bias_cutoffs.is_contiguous() &&
           attention_bias_cutoffs.sizes() ==
               torch::IntArrayRef({tokens_64, attention_max + 1})),
      "S7.2 attention cutoffs must be contiguous CUDA INT32 "
      "[tokens,attention_max+1] on the input device");
  TORCH_CHECK(
      optimization_mode < 13 ||
          (qmin >= std::numeric_limits<int8_t>::min() &&
           qmax <= std::numeric_limits<int8_t>::max()),
      "S10 vec4 qmin/qmax must fit signed INT8");
  TORCH_CHECK(
      after_attn_bias.numel() == heads_64 * q_frame.size(2),
      "after_attn_bias must have one value per H*D channel");
  TORCH_CHECK(
      optimization_mode != 4 ||
          (states_preupdated && !emit_auxiliary_outputs &&
           !emit_av_delta && !emit_scaled_av_delta),
      "direct-cumulative mode requires preupdated state and elided outputs");
  const bool uses_int8_tracer =
      optimization_mode == 3 || optimization_mode == 4 ||
      optimization_mode == 6 || optimization_mode == 8 ||
      optimization_mode == 9 || optimization_mode == 10 ||
      optimization_mode == 11 || optimization_mode == 12 ||
      (optimization_mode >= 13 && optimization_mode <= 18);
  TORCH_CHECK(
      !uses_int8_tracer ||
          after_attn_tracer.scalar_type() == torch::kInt8,
      "S5/S7/S10 modes 3/4/6/8/9/10/11/12/13/14 require an int8 tracer");
  TORCH_CHECK(
      !compact_av_state || attention_max * tokens_64 * 8 <=
                               std::numeric_limits<int16_t>::max(),
      "S10.4 INT16 AV state can overflow for this attention_max");
  TORCH_CHECK(
      !compact_attention_state || attention_max <= 3,
      "S10.4 compact attention state requires attention_max <= 3");
  TORCH_CHECK(
      (optimization_mode != 15 && optimization_mode != 16) ||
          compact_av_state,
      "S10.4 modes 15/16 require INT16 AV state; mode 17 provides the "
      "safe INT32 fallback");
  TORCH_CHECK(
      optimization_mode != 18 || tokens_64 == 197,
      "S11.2 M32 AA mode 18 is retained only for N=197");
  TORCH_CHECK(
      uses_int8_tracer ||
          after_attn_tracer.scalar_type() != torch::kInt8,
      "the selected S4.3/S5 mode requires a floating tracer");
  TORCH_CHECK(
      batch_64 <= std::numeric_limits<int>::max() &&
          heads_64 <= std::numeric_limits<int>::max(),
      "batch/heads exceed the CUDA kernel range");

  const auto device = q_frame.device();
  for (const auto& tensor :
       {k_frame, v_frame, q_state, k_state, v_state, score,
        attention_state, av_state, attention_frame, av_delta,
        scaled_av_delta, after_attn_voltage, after_attn_tracer,
        after_attn_packed_state,
        positive, negative, attention_bias_prefix, after_attn_bias,
        attention_bias_cutoffs}) {
    TORCH_CHECK(tensor.device() == device,
                "all AA/after-attn tensors must share one CUDA device");
  }
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_frame.get_device());
  const int batch_heads = static_cast<int>(batch_heads_64);
  const int tokens = static_cast<int>(tokens_64);
  const int batch = static_cast<int>(batch_64);
  const int heads = static_cast<int>(heads_64);
  const bool initialize_state = timestep == 0;
  const AttentionCutoffs cutoffs =
      make_attention_cutoffs(score_scale_num, score_scale_den);
  const __half score_scale_fp16 = __float2half_rn(
      static_cast<float>(score_scale_num) /
      static_cast<float>(score_scale_den));

  if (!states_preupdated) {
    const int64_t frame_elements =
        initialize_state ? q_state.numel() : q_frame.numel();
    update_padded_states_kernel<<<blocks_for(frame_elements), kThreads, 0,
                                  stream>>>(
        q_frame.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(),
        v_frame.data_ptr<int8_t>(), q_state.data_ptr<int8_t>(),
        k_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
        av_state.data_ptr<int32_t>(), batch_heads, tokens,
        kVitTokensPadded, kVitHeadDim, initialize_state);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const auto launch_for_types = [&](auto* scaled_ptr, auto* voltage_ptr,
                                    auto* tracer_ptr) {
    using FloatT =
        typename std::remove_pointer<decltype(scaled_ptr)>::type;
    using TracerT =
        typename std::remove_pointer<decltype(tracer_ptr)>::type;
    // Legacy W3 paths are only reachable in mode 0, where tracer and voltage
    // share FloatT. The cast keeps the unreachable int8 instantiation valid.
    FloatT* legacy_tracer_ptr = reinterpret_cast<FloatT*>(tracer_ptr);
    if (
        optimization_mode == 0 && !has_bias_allocation &&
        use_w3a2_bmma_aa()) {
      const dim3 w3a2_grid(1, kVitTokensPadded / kTile, batch_heads);
      const auto launch_w3a2_bmma_local = [&](auto emit_auxiliary) {
        constexpr bool kEmitAuxiliaryOutputs =
            decltype(emit_auxiliary)::value;
        aa_row_w3a2_bmma_fused_vitb_pack_kernel<
            kEmitAuxiliaryOutputs, FloatT>
            <<<w3a2_grid, kBmmaThreads, 0, stream>>>(
                q_frame.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(),
                v_frame.data_ptr<int8_t>(), q_state.data_ptr<int8_t>(),
                k_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
                score.data_ptr<int32_t>(),
                attention_state.data_ptr<int8_t>(),
                av_state.data_ptr<int32_t>(),
                attention_frame.data_ptr<int8_t>(),
                av_delta.data_ptr<int32_t>(), scaled_ptr,
                static_cast<float>(output_scale), tokens, score_scale_num,
                score_scale_den, static_cast<int>(attention_max),
                initialize_state, voltage_ptr, legacy_tracer_ptr,
                reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
                static_cast<float>(after_attn_threshold),
                static_cast<int>(qmin), static_cast<int>(qmax), batch,
                heads, emit_av_delta, emit_scaled_av_delta);
      };
      if (emit_auxiliary_outputs) {
        launch_w3a2_bmma_local(std::true_type{});
      } else if (!use_w3a2_bmma_compact_aa()) {
        launch_w3a2_bmma_local(std::false_type{});
      } else {
        constexpr bool kFloatWorkspace =
            std::is_same<FloatT, float>::value;
        TORCH_CHECK(
            kFloatWorkspace,
            "compact W3A2 scratch requires an FP32 scaled workspace");
        uint32_t* q_packed = reinterpret_cast<uint32_t*>(
            attention_frame.data_ptr<int8_t>());
        uint32_t* k_packed = reinterpret_cast<uint32_t*>(
            av_delta.data_ptr<int32_t>());
        uint32_t* v_packed = reinterpret_cast<uint32_t*>(scaled_ptr);
        pack_w3a2_compact_qkv_kernel
            <<<batch_heads, kBmmaThreads, 0, stream>>>(
                q_frame.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(),
                v_frame.data_ptr<int8_t>(), q_state.data_ptr<int8_t>(),
                k_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
                q_packed, k_packed, v_packed, tokens);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        aa_row_w3a2_bmma_compact_fused_vitb_pack_kernel<false, FloatT>
            <<<w3a2_grid, kBmmaThreads, 0, stream>>>(
                q_packed, k_packed, v_packed, score.data_ptr<int32_t>(),
                attention_state.data_ptr<int8_t>(),
                av_state.data_ptr<int32_t>(),
                attention_frame.data_ptr<int8_t>(),
                av_delta.data_ptr<int32_t>(), scaled_ptr,
                static_cast<float>(output_scale), tokens, score_scale_num,
                score_scale_den, static_cast<int>(attention_max),
                initialize_state, voltage_ptr, legacy_tracer_ptr,
                reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
                static_cast<float>(after_attn_threshold),
                static_cast<int>(qmin), static_cast<int>(qmax), batch,
                heads, false, false);
      }
      return;
    }

    if (
        optimization_mode == 0 && !has_bias_allocation &&
        use_w3a2_s4_aa()) {
      const dim3 w3a2_grid(1, kVitTokensPadded / kTile, batch_heads);
      const auto launch_w3a2 = [&](auto emit_auxiliary) {
        constexpr bool kEmitAuxiliaryOutputs =
            decltype(emit_auxiliary)::value;
        aa_row_w3a2_fused_vitb_pack_kernel<
            kEmitAuxiliaryOutputs, FloatT>
            <<<w3a2_grid, kW3Threads, 0, stream>>>(
                q_frame.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(),
                v_frame.data_ptr<int8_t>(), q_state.data_ptr<int8_t>(),
                k_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
                score.data_ptr<int32_t>(),
                attention_state.data_ptr<int8_t>(),
                av_state.data_ptr<int32_t>(),
                attention_frame.data_ptr<int8_t>(),
                av_delta.data_ptr<int32_t>(), scaled_ptr,
                static_cast<float>(output_scale), tokens, score_scale_num,
                score_scale_den, static_cast<int>(attention_max),
                initialize_state, voltage_ptr, legacy_tracer_ptr,
                reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
                reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
                static_cast<float>(after_attn_threshold),
                static_cast<int>(qmin), static_cast<int>(qmax), batch,
                heads, emit_av_delta, emit_scaled_av_delta);
      };
      if (emit_auxiliary_outputs) launch_w3a2(std::true_type{});
      else launch_w3a2(std::false_type{});
      return;
    }

    const dim3 fused_grid(1, kVitTokensPadded / kTile, batch_heads);
    const auto launch_fused = [&](auto warp_count, auto emit_auxiliary,
                                  auto exact_cutoff, auto prune_padding,
                                  auto direct_cumulative,
                                  auto use_reciprocal,
                                  auto packed_after_state,
                                  auto bias_fp16_math,
                                  auto bias_exact_cutoff,
                                  auto vec4_stbif,
                                  auto s10_initialize_state) {
      constexpr int kFusedWarps = decltype(warp_count)::value;
      constexpr bool kEmitAuxiliaryOutputs =
          decltype(emit_auxiliary)::value;
      constexpr bool kExactCutoff = decltype(exact_cutoff)::value;
      constexpr bool kPrunePadding = decltype(prune_padding)::value;
      constexpr bool kDirectCumulative =
          decltype(direct_cumulative)::value;
      constexpr bool kUseReciprocal =
          decltype(use_reciprocal)::value;
      constexpr bool kPackedAfterState =
          decltype(packed_after_state)::value;
      constexpr bool kBiasFP16Math =
          decltype(bias_fp16_math)::value;
      constexpr bool kBiasExactCutoff =
          decltype(bias_exact_cutoff)::value;
      constexpr bool kVec4STBIF = decltype(vec4_stbif)::value;
      constexpr bool kS10InitializeState =
          decltype(s10_initialize_state)::value;
      aa_row_fused_vitb_kernel<
          kFusedWarps, true, kEmitAuxiliaryOutputs, FloatT, TracerT,
          kExactCutoff, kPrunePadding, kDirectCumulative, kUseReciprocal,
          kPackedAfterState, kBiasFP16Math, kBiasExactCutoff, kVec4STBIF,
          kS10InitializeState>
          <<<fused_grid, kFusedWarps * kWarp, 0, stream>>>(
              q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
              v_state.data_ptr<int8_t>(), qk_s4.data_ptr<uint8_t>(),
              v_s4_t.data_ptr<uint8_t>(), score.data_ptr<int32_t>(),
              attention_state.data_ptr<int8_t>(),
              av_state.data_ptr<int32_t>(),
              attention_frame.data_ptr<int8_t>(),
              av_delta.data_ptr<int32_t>(), scaled_ptr,
              static_cast<float>(output_scale), tokens, score_scale_num,
              score_scale_den, static_cast<int>(attention_max),
              score_scale_fp16, initialize_state, voltage_ptr, tracer_ptr,
              reinterpret_cast<uint32_t*>(
                  after_attn_packed_state.data_ptr<int32_t>()),
              reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
              reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
              reinterpret_cast<const FloatT*>(
                  attention_bias_prefix.data_ptr()),
              reinterpret_cast<const FloatT*>(after_attn_bias.data_ptr()),
              attention_bias_cutoffs.data_ptr<int32_t>(),
              static_cast<float>(after_attn_threshold),
              1.0f / static_cast<float>(after_attn_threshold),
              static_cast<int>(qmin), static_cast<int>(qmax), batch, heads,
              emit_av_delta, emit_scaled_av_delta, cutoffs,
              has_bias_allocation);
    };
    const auto launch_selected = [&](auto warp_count, auto exact_cutoff,
                                     auto prune_padding,
                                     auto direct_cumulative,
                                     auto use_reciprocal,
                                     auto packed_after_state) {
      if (emit_auxiliary_outputs) {
        launch_fused(
            warp_count, std::true_type{}, exact_cutoff, prune_padding,
            direct_cumulative, use_reciprocal, packed_after_state,
            std::false_type{}, std::false_type{}, std::false_type{},
            std::false_type{});
      } else {
        launch_fused(
            warp_count, std::false_type{}, exact_cutoff, prune_padding,
            direct_cumulative, use_reciprocal, packed_after_state,
            std::false_type{}, std::false_type{}, std::false_type{},
            std::false_type{});
      }
    };
    const auto launch_selected_fp16_bias =
        [&](auto warp_count, auto exact_cutoff, auto prune_padding,
            auto direct_cumulative, auto use_reciprocal,
            auto packed_after_state) {
          if (emit_auxiliary_outputs) {
            launch_fused(
                warp_count, std::true_type{}, exact_cutoff, prune_padding,
                direct_cumulative, use_reciprocal, packed_after_state,
                std::true_type{}, std::false_type{}, std::false_type{},
                std::false_type{});
          } else {
            launch_fused(
                warp_count, std::false_type{}, exact_cutoff, prune_padding,
                direct_cumulative, use_reciprocal, packed_after_state,
                std::true_type{}, std::false_type{}, std::false_type{},
                std::false_type{});
          }
        };
    const auto launch_selected_bias_cutoff =
        [&](auto warp_count, auto exact_cutoff, auto prune_padding,
            auto direct_cumulative, auto use_reciprocal,
            auto packed_after_state, auto vec4_stbif,
            auto s10_initialize_state) {
          if (emit_auxiliary_outputs) {
            launch_fused(
                warp_count, std::true_type{}, exact_cutoff, prune_padding,
                direct_cumulative, use_reciprocal, packed_after_state,
                std::false_type{}, std::true_type{}, vec4_stbif,
                s10_initialize_state);
          } else {
            launch_fused(
                warp_count, std::false_type{}, exact_cutoff, prune_padding,
                direct_cumulative, use_reciprocal, packed_after_state,
                std::false_type{}, std::true_type{}, vec4_stbif,
                s10_initialize_state);
          }
        };
    const auto launch_s4_aa =
        [&](auto compact_av, auto compact_attention,
            auto init_positive_cutoff_only, auto row_tiles_per_cta) {
          constexpr bool kCompactAVInt16 = decltype(compact_av)::value;
          constexpr bool kCompactAttentionU2 =
              decltype(compact_attention)::value;
          constexpr bool kInitPositiveCutoffOnly =
              decltype(init_positive_cutoff_only)::value;
          constexpr int kRowsPerCTA = decltype(row_tiles_per_cta)::value;
          constexpr int kS4Warps = 8 * kRowsPerCTA;
          int8_t* attention_state_ptr =
              reinterpret_cast<int8_t*>(attention_state.data_ptr());
          int32_t* av_state_ptr =
              reinterpret_cast<int32_t*>(av_state.data_ptr());
          const auto launch_shape = [&](auto token_count,
                                        auto padded_token_count) {
            constexpr int kTokens = decltype(token_count)::value;
            constexpr int kTokensPadded =
                decltype(padded_token_count)::value;
            const dim3 s4_grid(
                1, (kTokensPadded / kTile + kRowsPerCTA - 1) /
                       kRowsPerCTA,
                batch_heads);
            if (initialize_state) {
              aa_row_fused_vitb_kernel<
                  kS4Warps, true, false, FloatT, TracerT, false, false,
                  false, true, false, false, true, true, true, true,
                  kCompactAVInt16, kCompactAttentionU2,
                  kInitPositiveCutoffOnly, kRowsPerCTA, kTokens,
                  kTokensPadded>
                  <<<s4_grid, kS4Warps * kWarp, 0, stream>>>(
                    q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
                    v_state.data_ptr<int8_t>(), qk_s4.data_ptr<uint8_t>(),
                    v_s4_t.data_ptr<uint8_t>(), score.data_ptr<int32_t>(),
                    attention_state_ptr, av_state_ptr,
                    attention_frame.data_ptr<int8_t>(),
                    av_delta.data_ptr<int32_t>(), scaled_ptr,
                    static_cast<float>(output_scale), tokens, score_scale_num,
                    score_scale_den, static_cast<int>(attention_max),
                    score_scale_fp16, initialize_state, voltage_ptr, tracer_ptr,
                    reinterpret_cast<uint32_t*>(
                        after_attn_packed_state.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
                    reinterpret_cast<const FloatT*>(
                        attention_bias_prefix.data_ptr()),
                    reinterpret_cast<const FloatT*>(after_attn_bias.data_ptr()),
                    attention_bias_cutoffs.data_ptr<int32_t>(),
                    static_cast<float>(after_attn_threshold),
                    1.0f / static_cast<float>(after_attn_threshold),
                    static_cast<int>(qmin), static_cast<int>(qmax), batch,
                    heads, false, false, cutoffs, has_bias_allocation);
            } else {
              aa_row_fused_vitb_kernel<
                  kS4Warps, true, false, FloatT, TracerT, false, false,
                  false, true, false, false, true, true, false, true,
                  kCompactAVInt16, kCompactAttentionU2, false,
                  kRowsPerCTA, kTokens, kTokensPadded>
                  <<<s4_grid, kS4Warps * kWarp, 0, stream>>>(
                    q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
                    v_state.data_ptr<int8_t>(), qk_s4.data_ptr<uint8_t>(),
                    v_s4_t.data_ptr<uint8_t>(), score.data_ptr<int32_t>(),
                    attention_state_ptr, av_state_ptr,
                    attention_frame.data_ptr<int8_t>(),
                    av_delta.data_ptr<int32_t>(), scaled_ptr,
                    static_cast<float>(output_scale), tokens, score_scale_num,
                    score_scale_den, static_cast<int>(attention_max),
                    score_scale_fp16, initialize_state, voltage_ptr, tracer_ptr,
                    reinterpret_cast<uint32_t*>(
                        after_attn_packed_state.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
                    reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()),
                    reinterpret_cast<const FloatT*>(
                        attention_bias_prefix.data_ptr()),
                    reinterpret_cast<const FloatT*>(after_attn_bias.data_ptr()),
                    attention_bias_cutoffs.data_ptr<int32_t>(),
                    static_cast<float>(after_attn_threshold),
                    1.0f / static_cast<float>(after_attn_threshold),
                    static_cast<int>(qmin), static_cast<int>(qmax), batch,
                    heads, false, false, cutoffs, has_bias_allocation);
            }
          };
          if constexpr (kRowsPerCTA == 2) {
            TORCH_CHECK(tokens == 197,
                        "M32 AA is retained only for the M197 cubin");
            launch_shape(std::integral_constant<int, 197>{},
                         std::integral_constant<int, 208>{});
          } else {
            if (tokens == 197) {
              launch_shape(std::integral_constant<int, 197>{},
                           std::integral_constant<int, 208>{});
            } else if (tokens == 1601) {
              launch_shape(std::integral_constant<int, 1601>{},
                           std::integral_constant<int, 1616>{});
            } else {
              launch_shape(std::integral_constant<int, 3061>{},
                           std::integral_constant<int, 3072>{});
            }
          }
        };
    if (optimization_mode != 0) {
      switch (optimization_mode) {
        case 1:
          launch_selected(
              std::integral_constant<int, 8>{}, std::true_type{},
              std::false_type{}, std::false_type{}, std::false_type{},
              std::false_type{});
          break;
        case 2:
        case 3:
          launch_selected(
              std::integral_constant<int, 8>{}, std::true_type{},
              std::true_type{}, std::false_type{}, std::false_type{},
              std::false_type{});
          break;
        case 4:
          launch_selected(
              std::integral_constant<int, 8>{}, std::true_type{},
              std::true_type{}, std::true_type{}, std::false_type{},
              std::false_type{});
          break;
        case 5:
          launch_selected(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::true_type{}, std::false_type{}, std::false_type{},
              std::false_type{});
          break;
        case 6:
          launch_selected(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::false_type{}, std::false_type{}, std::false_type{},
              std::false_type{});
          break;
        case 7:
        case 8:
          launch_selected(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::false_type{}, std::false_type{}, std::true_type{},
              std::false_type{});
          break;
        case 9:
          launch_selected(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::false_type{}, std::false_type{}, std::false_type{},
              std::true_type{});
          break;
        case 10:
          launch_selected(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::false_type{}, std::false_type{}, std::true_type{},
              std::true_type{});
          break;
        case 11:
          launch_selected_fp16_bias(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::false_type{}, std::false_type{}, std::true_type{},
              std::false_type{});
          break;
        case 12:
          launch_selected_bias_cutoff(
              std::integral_constant<int, 8>{}, std::false_type{},
              std::false_type{}, std::false_type{}, std::true_type{},
              std::false_type{}, std::false_type{}, std::false_type{});
          break;
        case 13:
          // S10 targets the CUDA-Graph production contract, where the large
          // score/attention/AV debug tensors are elided. Keep diagnostics on
          // the proven mode-12 specialization; vectorizing those extra stores
          // raises registers and is not on the deployed path.
          if (emit_auxiliary_outputs) {
            launch_selected_bias_cutoff(
                std::integral_constant<int, 8>{}, std::false_type{},
                std::false_type{}, std::false_type{}, std::true_type{},
                std::false_type{}, std::false_type{}, std::false_type{});
          } else {
            if (initialize_state) {
              launch_selected_bias_cutoff(
                  std::integral_constant<int, 8>{}, std::false_type{},
                  std::false_type{}, std::false_type{}, std::true_type{},
                  std::false_type{}, std::true_type{}, std::true_type{});
            } else {
              launch_selected_bias_cutoff(
                  std::integral_constant<int, 8>{}, std::false_type{},
                  std::false_type{}, std::false_type{}, std::true_type{},
                  std::false_type{}, std::true_type{}, std::false_type{});
            }
          }
          break;
        case 14:
          TORCH_CHECK(
              states_preupdated && !emit_auxiliary_outputs,
              "S10.3 INT4 AA requires preupdated state and elided diagnostics");
          launch_s4_aa(
              std::false_type{}, std::false_type{}, std::false_type{},
              std::integral_constant<int, 1>{});
          break;
        case 15:
          launch_s4_aa(
              std::true_type{}, std::false_type{}, std::false_type{},
              std::integral_constant<int, 1>{});
          break;
        case 16:
          launch_s4_aa(
              std::true_type{}, std::true_type{}, std::false_type{},
              std::integral_constant<int, 1>{});
          break;
        case 17:
          if (compact_av_state) {
            if (initialize_state) {
              launch_s4_aa(
                  std::true_type{}, std::true_type{}, std::true_type{},
                  std::integral_constant<int, 1>{});
            } else {
              launch_s4_aa(
                  std::true_type{}, std::true_type{}, std::false_type{},
                  std::integral_constant<int, 1>{});
            }
          } else {
            if (initialize_state) {
              launch_s4_aa(
                  std::false_type{}, std::true_type{}, std::true_type{},
                  std::integral_constant<int, 1>{});
            } else {
              launch_s4_aa(
                  std::false_type{}, std::true_type{}, std::false_type{},
                  std::integral_constant<int, 1>{});
            }
          }
          break;
        case 18:
          if (initialize_state) {
            // M32 only wins once recurrent state traffic makes K/V reuse
            // valuable. Keep T1 on the proven M16 init specialization so the
            // candidate never trades first-timestep latency for steady gains.
            launch_s4_aa(
                std::true_type{}, std::true_type{}, std::true_type{},
                std::integral_constant<int, 1>{});
          } else {
            launch_s4_aa(
                std::true_type{}, std::true_type{}, std::false_type{},
                std::integral_constant<int, 2>{});
          }
          break;
        default:
          TORCH_CHECK(false, "unsupported S5 AA optimization mode");
      }
      return;
    }
    switch (fused_aa_warps()) {
      case 4:
        launch_selected(
            std::integral_constant<int, 4>{}, std::false_type{},
            std::false_type{}, std::false_type{}, std::false_type{},
            std::false_type{});
        break;
      case 16:
        launch_selected(
            std::integral_constant<int, 16>{}, std::false_type{},
            std::false_type{}, std::false_type{}, std::false_type{},
            std::false_type{});
        break;
      default:
        launch_selected(
            std::integral_constant<int, 8>{}, std::false_type{},
            std::false_type{}, std::false_type{}, std::false_type{},
            std::false_type{});
        break;
    }
  };
  if (scaled_av_delta.scalar_type() == torch::kFloat16) {
    auto* scaled_ptr = reinterpret_cast<__half*>(
        scaled_av_delta.data_ptr<at::Half>());
    auto* voltage_ptr = reinterpret_cast<__half*>(
        after_attn_voltage.data_ptr<at::Half>());
    if (after_attn_tracer.scalar_type() == torch::kInt8) {
      launch_for_types(
          scaled_ptr, voltage_ptr, after_attn_tracer.data_ptr<int8_t>());
    } else {
      launch_for_types(
          scaled_ptr, voltage_ptr,
          reinterpret_cast<__half*>(
              after_attn_tracer.data_ptr<at::Half>()));
    }
  } else {
    if (after_attn_tracer.scalar_type() == torch::kInt8) {
      launch_for_types(
          scaled_av_delta.data_ptr<float>(),
          after_attn_voltage.data_ptr<float>(),
          after_attn_tracer.data_ptr<int8_t>());
    } else {
      launch_for_types(
          scaled_av_delta.data_ptr<float>(),
          after_attn_voltage.data_ptr<float>(),
          after_attn_tracer.data_ptr<float>());
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> imma_aa_step_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor score, torch::Tensor attention_state,
    torch::Tensor av_state, int64_t tokens, int64_t timestep,
    int64_t score_scale_num, int64_t score_scale_den,
    int64_t attention_max) {
  TORCH_CHECK(q_frame.dim() == 3,
              "Q/K/V frames must have shape [batch_heads,tokens,head_dim]");
  auto attention_frame = torch::empty(
      {q_frame.size(0), q_frame.size(1), q_frame.size(1)}, q_frame.options());
  auto av_delta = torch::empty(
      q_frame.sizes(), q_frame.options().dtype(torch::kInt32));
  auto scaled_av_delta = torch::empty(
      q_frame.sizes(), q_frame.options().dtype(torch::kFloat32));
  imma_aa_step_out_cuda(
      q_frame, k_frame, v_frame, q_state, k_state, v_state, score,
      attention_state, av_state, attention_frame, av_delta, scaled_av_delta,
      tokens, timestep, score_scale_num, score_scale_den, attention_max, 1.0,
      false);
  return {attention_frame, av_delta};
}
