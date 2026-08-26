#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kThreads = 256;

__global__ void build_event_index_kernel(
    const int8_t* __restrict__ codes, int16_t* __restrict__ indices,
    int8_t* __restrict__ signs, int32_t* __restrict__ counts, int M, int K) {
  const int row = blockIdx.x;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    const int8_t code = codes[(int64_t)row * K + k];
    if (code != 0) {
      const int slot = atomicAdd(counts + row, 1);
      indices[(int64_t)row * K + slot] = static_cast<int16_t>(k);
      signs[(int64_t)row * K + slot] = code;
    }
  }
}

__global__ void event_linear_kernel(
    const int16_t* __restrict__ indices, const int8_t* __restrict__ signs,
    const int32_t* __restrict__ counts, const int8_t* __restrict__ weight_kn,
    int32_t* __restrict__ output, int M, int K, int N) {
  const int row = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;

  int32_t accumulator = 0;
  const int count = counts[row];
  const int64_t event_base = (int64_t)row * K;
  for (int event = 0; event < count; ++event) {
    const int k = static_cast<int>(indices[event_base + event]);
    const int32_t sign = static_cast<int32_t>(signs[event_base + event]);
    accumulator += sign * static_cast<int32_t>(weight_kn[(int64_t)k * N + n]);
  }
  output[(int64_t)row * N + n] = accumulator;
}

__global__ void pack_a2_words_kernel(
    const int8_t* __restrict__ codes, uint32_t* __restrict__ positive,
    uint32_t* __restrict__ negative, int M, int K, int words_per_row) {
  const int linear_word = blockIdx.x;
  const int row = linear_word / words_per_row;
  const int word = linear_word - row * words_per_row;
  const int lane = threadIdx.x;
  const int k = word * 32 + lane;
  int8_t value = 0;
  if (row < M && k < K) value = codes[(int64_t)row * K + k];
  const uint32_t positive_mask = __ballot_sync(0xffffffffu, value > 0);
  const uint32_t negative_mask = __ballot_sync(0xffffffffu, value < 0);
  if (lane == 0) {
    positive[(int64_t)row * words_per_row + word] = positive_mask;
    negative[(int64_t)row * words_per_row + word] = negative_mask;
  }
}

__global__ void word_linear_kernel(
    const uint32_t* __restrict__ positive,
    const uint32_t* __restrict__ negative,
    const int8_t* __restrict__ weight_kn, int32_t* __restrict__ output, int M,
    int K, int N, int words_per_row) {
  const int row = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;

  int32_t accumulator = 0;
  const int64_t word_base = (int64_t)row * words_per_row;
  for (int word = 0; word < words_per_row; ++word) {
    uint32_t p = positive[word_base + word];
    uint32_t q = negative[word_base + word];
    while (p != 0) {
      const int bit = __ffs(p) - 1;
      const int k = word * 32 + bit;
      if (k < K) accumulator += static_cast<int32_t>(weight_kn[(int64_t)k * N + n]);
      p &= p - 1;
    }
    while (q != 0) {
      const int bit = __ffs(q) - 1;
      const int k = word * 32 + bit;
      if (k < K) accumulator -= static_cast<int32_t>(weight_kn[(int64_t)k * N + n]);
      q &= q - 1;
    }
  }
  output[(int64_t)row * N + n] = accumulator;
}

void check_codes(const torch::Tensor& codes) {
  TORCH_CHECK(codes.is_cuda(), "codes must be CUDA");
  TORCH_CHECK(codes.scalar_type() == torch::kInt8, "codes must be int8");
  TORCH_CHECK(codes.is_contiguous(), "codes must be contiguous");
  TORCH_CHECK(codes.dim() == 2, "codes must have shape [M,K]");
  TORCH_CHECK(codes.size(0) > 0 && codes.size(1) > 0,
              "codes dimensions must be nonzero");
  TORCH_CHECK(codes.size(1) <= std::numeric_limits<int16_t>::max(),
              "event prototype requires K <= int16 max");
}

void check_weight(const torch::Tensor& weight_kn, int K) {
  TORCH_CHECK(weight_kn.is_cuda(), "weight_kn must be CUDA");
  TORCH_CHECK(weight_kn.scalar_type() == torch::kInt8,
              "weight_kn must be int8");
  TORCH_CHECK(weight_kn.is_contiguous(), "weight_kn must be contiguous");
  TORCH_CHECK(weight_kn.dim() == 2 && weight_kn.size(0) == K,
              "weight_kn must have shape [K,N]");
}

}  // namespace

std::vector<torch::Tensor> build_fc2_event_index_cuda(torch::Tensor codes) {
  check_codes(codes);
  const c10::cuda::CUDAGuard guard(codes.device());
  const int M = static_cast<int>(codes.size(0));
  const int K = static_cast<int>(codes.size(1));
  auto indices = torch::empty({M, K}, codes.options().dtype(torch::kInt16));
  auto signs = torch::empty({M, K}, codes.options());
  auto counts = torch::zeros({M}, codes.options().dtype(torch::kInt32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(codes.get_device());
  build_event_index_kernel<<<M, kThreads, 0, stream>>>(
      codes.data_ptr<int8_t>(), indices.data_ptr<int16_t>(),
      signs.data_ptr<int8_t>(), counts.data_ptr<int32_t>(), M, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {indices, signs, counts};
}

torch::Tensor fc2_event_linear_cuda(torch::Tensor indices,
                                    torch::Tensor signs,
                                    torch::Tensor counts,
                                    torch::Tensor weight_kn) {
  TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == torch::kInt16 &&
                  indices.is_contiguous() && indices.dim() == 2,
              "indices must be contiguous CUDA int16 [M,K]");
  TORCH_CHECK(signs.is_cuda() && signs.scalar_type() == torch::kInt8 &&
                  signs.is_contiguous() && signs.sizes() == indices.sizes(),
              "signs must be contiguous CUDA int8 with indices shape");
  TORCH_CHECK(counts.is_cuda() && counts.scalar_type() == torch::kInt32 &&
                  counts.is_contiguous() && counts.dim() == 1 &&
                  counts.size(0) == indices.size(0),
              "counts must be contiguous CUDA int32 [M]");
  const int M = static_cast<int>(indices.size(0));
  const int K = static_cast<int>(indices.size(1));
  check_weight(weight_kn, K);
  TORCH_CHECK(indices.device() == signs.device() &&
                  indices.device() == counts.device() &&
                  indices.device() == weight_kn.device(),
              "event metadata and weight must share a device");
  const int N = static_cast<int>(weight_kn.size(1));
  const c10::cuda::CUDAGuard guard(indices.device());
  auto output = torch::empty({M, N}, counts.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(indices.get_device());
  const dim3 grid((N + kThreads - 1) / kThreads, M);
  event_linear_kernel<<<grid, kThreads, 0, stream>>>(
      indices.data_ptr<int16_t>(), signs.data_ptr<int8_t>(),
      counts.data_ptr<int32_t>(), weight_kn.data_ptr<int8_t>(),
      output.data_ptr<int32_t>(), M, K, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

std::vector<torch::Tensor> pack_fc2_a2_words_cuda(torch::Tensor codes) {
  check_codes(codes);
  const c10::cuda::CUDAGuard guard(codes.device());
  const int M = static_cast<int>(codes.size(0));
  const int K = static_cast<int>(codes.size(1));
  const int words_per_row = (K + 31) / 32;
  auto options = codes.options().dtype(torch::kInt32);
  auto positive = torch::empty({M, words_per_row}, options);
  auto negative = torch::empty({M, words_per_row}, options);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(codes.get_device());
  pack_a2_words_kernel<<<M * words_per_row, 32, 0, stream>>>(
      codes.data_ptr<int8_t>(),
      reinterpret_cast<uint32_t*>(positive.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(negative.data_ptr<int32_t>()), M, K,
      words_per_row);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {positive, negative};
}

torch::Tensor fc2_word_linear_cuda(torch::Tensor positive_words,
                                   torch::Tensor negative_words,
                                   torch::Tensor weight_kn,
                                   int64_t in_features) {
  TORCH_CHECK(positive_words.is_cuda() &&
                  positive_words.scalar_type() == torch::kInt32 &&
                  positive_words.is_contiguous() && positive_words.dim() == 2,
              "positive_words must be contiguous CUDA int32 [M,KW]");
  TORCH_CHECK(negative_words.is_cuda() &&
                  negative_words.scalar_type() == torch::kInt32 &&
                  negative_words.is_contiguous() &&
                  negative_words.sizes() == positive_words.sizes(),
              "negative_words must match positive_words");
  TORCH_CHECK(in_features > 0 && in_features <= std::numeric_limits<int>::max(),
              "invalid in_features");
  const int M = static_cast<int>(positive_words.size(0));
  const int K = static_cast<int>(in_features);
  const int words_per_row = static_cast<int>(positive_words.size(1));
  TORCH_CHECK(words_per_row == (K + 31) / 32,
              "packed word count does not match in_features");
  check_weight(weight_kn, K);
  TORCH_CHECK(positive_words.device() == negative_words.device() &&
                  positive_words.device() == weight_kn.device(),
              "packed words and weight must share a device");
  const int N = static_cast<int>(weight_kn.size(1));
  const c10::cuda::CUDAGuard guard(positive_words.device());
  auto output = torch::empty({M, N}, positive_words.options());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(positive_words.get_device());
  const dim3 grid((N + kThreads - 1) / kThreads, M);
  word_linear_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(positive_words.data_ptr<int32_t>()),
      reinterpret_cast<const uint32_t*>(negative_words.data_ptr<int32_t>()),
      weight_kn.data_ptr<int8_t>(), output.data_ptr<int32_t>(), M, K, N,
      words_per_row);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
