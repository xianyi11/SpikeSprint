#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>

#include "pack.cuh"

namespace {

struct __align__(4) SignedEvent {
  int16_t k;
  int8_t sign;
  int8_t padding;
};

// One CTA owns one activation row. It builds an exact row event list in shared
// memory directly from the fragment-major P/N producer output, then evaluates
// four adjacent output channels per thread. No global metadata is materialized.
__global__ void fc2_exact_sparse_kernel(
    const uint32_t* __restrict__ positive,
    const uint32_t* __restrict__ negative,
    const int8_t* __restrict__ weight_kn,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M, int K, int N, int KW, float activation_scale, bool has_bias) {
  extern __shared__ SignedEvent events[];
  __shared__ int event_count;
  if (threadIdx.x == 0) event_count = 0;
  __syncthreads();

  const int row = blockIdx.y;
  const int words = (K + 31) / 32;
  const int KT = KW / BKW;
  for (int word = threadIdx.x; word < words; word += blockDim.x) {
    const int64_t block = (int64_t)(row >> 7) * KT + (word >> 4);
    const int64_t offset =
        block * FRAG_A_BLOCK + frag_off_A(row & 127, word & 15);
    uint32_t p = positive[offset];
    uint32_t n = negative[offset];
    if (word == words - 1 && (K & 31)) {
      const uint32_t valid = (1u << (K & 31)) - 1u;
      p &= valid;
      n &= valid;
    }
    const int count = __popc(p) + __popc(n);
    if (count != 0) {
      const int base = atomicAdd(&event_count, count);
      int local = 0;
      while (p != 0) {
        const int bit = __ffs(p) - 1;
        events[base + local++] =
            SignedEvent{static_cast<int16_t>(word * 32 + bit), 1, 0};
        p &= p - 1;
      }
      while (n != 0) {
        const int bit = __ffs(n) - 1;
        events[base + local++] =
            SignedEvent{static_cast<int16_t>(word * 32 + bit), -1, 0};
        n &= n - 1;
      }
    }
  }
  __syncthreads();

  const int vector_col = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = vector_col * 4;
  if (col >= N) return;
  int accum0 = 0;
  int accum1 = 0;
  int accum2 = 0;
  int accum3 = 0;
  for (int index = 0; index < event_count; ++index) {
    const SignedEvent event = events[index];
    const int8_t* weight = weight_kn + (int64_t)event.k * N + col;
    int packed = 0;
    if (col + 3 < N &&
        (reinterpret_cast<uintptr_t>(weight) & 3u) == 0u) {
      packed = *reinterpret_cast<const int*>(weight);
    } else {
      uint8_t bytes[4] = {0, 0, 0, 0};
      for (int lane = 0; lane < min(4, N - col); ++lane)
        bytes[lane] = static_cast<uint8_t>(weight[lane]);
      packed = static_cast<int>(bytes[0]) |
               (static_cast<int>(bytes[1]) << 8) |
               (static_cast<int>(bytes[2]) << 16) |
               (static_cast<int>(bytes[3]) << 24);
    }
    const int sign = static_cast<int>(event.sign);
    accum0 += sign * static_cast<int>(static_cast<int8_t>(packed));
    accum1 += sign * static_cast<int>(static_cast<int8_t>(packed >> 8));
    accum2 += sign * static_cast<int>(static_cast<int8_t>(packed >> 16));
    accum3 += sign * static_cast<int>(static_cast<int8_t>(packed >> 24));
  }
  const int accumulators[4] = {accum0, accum1, accum2, accum3};
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    const int n = col + lane;
    if (n < N) {
      const float scale = activation_scale * weight_scale[n];
      const float offset = has_bias ? bias[n] : 0.0f;
      output[(int64_t)row * N + n] =
          static_cast<float>(accumulators[lane]) * scale + offset;
    }
  }
}

void check_tensor(const torch::Tensor& tensor, torch::ScalarType dtype,
                  const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has wrong dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void fc2_exact_sparse_out_cuda(
    torch::Tensor positive, torch::Tensor negative, torch::Tensor weight_kn,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    torch::Tensor output, int64_t rows64, int64_t in_features64,
    double activation_scale64) {
  check_tensor(positive, torch::kInt32, "positive");
  check_tensor(negative, torch::kInt32, "negative");
  check_tensor(weight_kn, torch::kInt8, "weight_kn");
  check_tensor(weight_scale, torch::kFloat32, "weight_scale");
  check_tensor(output, torch::kFloat32, "output");
  TORCH_CHECK(positive.sizes() == negative.sizes(),
              "positive and negative must have identical storage");
  TORCH_CHECK(weight_kn.dim() == 2, "weight_kn must be [K,N]");
  TORCH_CHECK(rows64 > 0 && rows64 <= std::numeric_limits<int>::max(),
              "rows out of range");
  TORCH_CHECK(in_features64 > 0 &&
                  in_features64 <= std::numeric_limits<int16_t>::max(),
              "in_features out of range");
  const int M = static_cast<int>(rows64);
  const int K = static_cast<int>(in_features64);
  TORCH_CHECK(weight_kn.size(0) == K, "weight K mismatch");
  const int N = static_cast<int>(weight_kn.size(1));
  TORCH_CHECK(weight_scale.numel() == N, "weight_scale N mismatch");
  TORCH_CHECK(output.numel() == (int64_t)M * N, "output shape mismatch");
  TORCH_CHECK(positive.device() == negative.device() &&
                  positive.device() == weight_kn.device() &&
                  positive.device() == weight_scale.device() &&
                  positive.device() == output.device(),
              "all tensors must share a device");
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    check_tensor(*bias, torch::kFloat32, "bias");
    TORCH_CHECK(bias->numel() == N && bias->device() == positive.device(),
                "bias mismatch");
    bias_ptr = bias->data_ptr<float>();
  }
  const int KW = ((K + 511) / 512) * 16;
  const int padded_rows = ((M + 127) / 128) * 128;
  TORCH_CHECK(positive.numel() >= (int64_t)padded_rows * KW,
              "fragment storage is too small");
  const c10::cuda::CUDAGuard guard(positive.device());
  const int threads = 256;
  const dim3 grid((N + threads * 4 - 1) / (threads * 4), M);
  const size_t shared_bytes = static_cast<size_t>(K) * sizeof(SignedEvent);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(positive.get_device());
  fc2_exact_sparse_kernel<<<grid, threads, shared_bytes, stream>>>(
      reinterpret_cast<const uint32_t*>(positive.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(negative.data_ptr<int32_t>()),
      weight_kn.data_ptr<int8_t>(), weight_scale.data_ptr<float>(), bias_ptr,
      output.data_ptr<float>(), M, K, N, KW,
      static_cast<float>(activation_scale64), bias.has_value());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
