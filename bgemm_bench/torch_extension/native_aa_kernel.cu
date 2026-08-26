#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr int kThreads = 256;

void check_cuda_contiguous(const torch::Tensor& tensor, c10::ScalarType dtype,
                           const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an invalid dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

__global__ void add_state_kernel(int8_t* __restrict__ state,
                                 const int8_t* __restrict__ frame,
                                 int64_t elements) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    state[index] = (int8_t)((int)state[index] + (int)frame[index]);
  }
}

__global__ void score_cumulative_kernel(
    const int8_t* __restrict__ q_state,
    const int8_t* __restrict__ k_state, int32_t* __restrict__ score,
    int batch_heads, int tokens, int head_dim) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t elements = (int64_t)batch_heads * tokens * tokens;
  if (index >= elements) return;

  const int j = (int)(index % tokens);
  const int64_t row = index / tokens;
  const int i = (int)(row % tokens);
  const int bh = (int)(row / tokens);
  const int64_t q_base = ((int64_t)bh * tokens + i) * head_dim;
  const int64_t k_base = ((int64_t)bh * tokens + j) * head_dim;
  const int* q4 = reinterpret_cast<const int*>(q_state + q_base);
  const int* k4 = reinterpret_cast<const int*>(k_state + k_base);
  int sum = 0;
  for (int word = 0; word < head_dim / 4; ++word) {
    sum = __dp4a(q4[word], k4[word], sum);
  }
  score[index] = sum;
}

__global__ void score_incremental_kernel(
    const int8_t* __restrict__ q_frame,
    const int8_t* __restrict__ k_frame,
    const int8_t* __restrict__ q_previous,
    const int8_t* __restrict__ k_previous, int32_t* __restrict__ score,
    int batch_heads, int tokens, int head_dim, bool first_step) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t elements = (int64_t)batch_heads * tokens * tokens;
  if (index >= elements) return;

  const int j = (int)(index % tokens);
  const int64_t row = index / tokens;
  const int i = (int)(row % tokens);
  const int bh = (int)(row / tokens);
  const int64_t q_base = ((int64_t)bh * tokens + i) * head_dim;
  const int64_t k_base = ((int64_t)bh * tokens + j) * head_dim;
  const int* qf4 = reinterpret_cast<const int*>(q_frame + q_base);
  const int* kf4 = reinterpret_cast<const int*>(k_frame + k_base);
  const int* qp4 = reinterpret_cast<const int*>(q_previous + q_base);
  const int* kp4 = reinterpret_cast<const int*>(k_previous + k_base);

  int delta = 0;
  if (first_step) {
    // Q_previous and K_previous are exactly zero at t1.  Do not execute the
    // two algebraically-zero cross terms.
    for (int word = 0; word < head_dim / 4; ++word) {
      delta = __dp4a(qf4[word], kf4[word], delta);
    }
  } else {
    // (Q_previous + q_t) K_t^T + q_t K_previous^T.
    for (int word = 0; word < head_dim / 4; ++word) {
      const int q_new = __vadd4(qp4[word], qf4[word]);
      delta = __dp4a(q_new, kf4[word], delta);
      delta = __dp4a(qf4[word], kp4[word], delta);
    }
  }
  score[index] += delta;
}

__global__ void attention_neuron_kernel(
    const int32_t* __restrict__ score, int8_t* __restrict__ attention_state,
    int8_t* __restrict__ attention_frame, int64_t elements,
    int64_t score_scale_num, int64_t score_scale_den, int attention_max) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;

  const int tracer = (int)attention_state[index];
  const int64_t lhs =
      2LL * score_scale_num * (int64_t)score[index];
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
  attention_frame[index] = (int8_t)spike;
  attention_state[index] = (int8_t)(tracer + spike);
}

__global__ void av_cumulative_kernel(
    const int8_t* __restrict__ attention_state,
    const int8_t* __restrict__ v_state, int32_t* __restrict__ av_accumulator,
    int32_t* __restrict__ av_delta, int batch_heads, int tokens,
    int head_dim) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t elements = (int64_t)batch_heads * tokens * head_dim;
  if (index >= elements) return;

  const int channel = (int)(index % head_dim);
  const int64_t row = index / head_dim;
  const int token = (int)(row % tokens);
  const int bh = (int)(row / tokens);
  const int64_t a_base = ((int64_t)bh * tokens + token) * tokens;
  const int64_t v_base = (int64_t)bh * tokens * head_dim + channel;
  int sum = 0;
  for (int k = 0; k < tokens; ++k) {
    sum += (int)attention_state[a_base + k] *
           (int)v_state[v_base + (int64_t)k * head_dim];
  }
  const int previous = av_accumulator[index];
  av_accumulator[index] = sum;
  av_delta[index] = sum - previous;
}

__global__ void av_incremental_kernel(
    const int8_t* __restrict__ attention_state,
    const int8_t* __restrict__ attention_frame,
    const int8_t* __restrict__ v_frame,
    const int8_t* __restrict__ v_previous,
    int32_t* __restrict__ av_accumulator, int32_t* __restrict__ av_delta,
    int batch_heads, int tokens, int head_dim, bool first_step) {
  const int64_t index =
      (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t elements = (int64_t)batch_heads * tokens * head_dim;
  if (index >= elements) return;

  const int channel = (int)(index % head_dim);
  const int64_t row = index / head_dim;
  const int token = (int)(row % tokens);
  const int bh = (int)(row / tokens);
  const int64_t a_base = ((int64_t)bh * tokens + token) * tokens;
  const int64_t v_base = (int64_t)bh * tokens * head_dim + channel;
  int delta = 0;
  for (int k = 0; k < tokens; ++k) {
    const int64_t v_index = v_base + (int64_t)k * head_dim;
    delta += (int)attention_state[a_base + k] * (int)v_frame[v_index];
    if (!first_step) {
      delta += (int)attention_frame[a_base + k] *
               (int)v_previous[v_index];
    }
  }
  av_accumulator[index] += delta;
  av_delta[index] = delta;
}

int blocks_for(int64_t elements) {
  TORCH_CHECK(elements <=
                  (int64_t)std::numeric_limits<int>::max() * kThreads,
              "tensor is too large for the CUDA launch grid");
  return (int)((elements + kThreads - 1) / kThreads);
}

}  // namespace

std::vector<torch::Tensor> native_aa_step_cuda(
    torch::Tensor q_frame, torch::Tensor k_frame, torch::Tensor v_frame,
    torch::Tensor q_state, torch::Tensor k_state, torch::Tensor v_state,
    torch::Tensor score_accumulator, torch::Tensor attention_state,
    torch::Tensor av_accumulator, int64_t timestep, int64_t score_scale_num,
    int64_t score_scale_den, int64_t attention_max, int64_t mode) {
  check_cuda_contiguous(q_frame, torch::kInt8, "q_frame");
  check_cuda_contiguous(k_frame, torch::kInt8, "k_frame");
  check_cuda_contiguous(v_frame, torch::kInt8, "v_frame");
  check_cuda_contiguous(q_state, torch::kInt8, "q_state");
  check_cuda_contiguous(k_state, torch::kInt8, "k_state");
  check_cuda_contiguous(v_state, torch::kInt8, "v_state");
  check_cuda_contiguous(score_accumulator, torch::kInt32,
                        "score_accumulator");
  check_cuda_contiguous(attention_state, torch::kInt8, "attention_state");
  check_cuda_contiguous(av_accumulator, torch::kInt32, "av_accumulator");

  TORCH_CHECK(q_frame.dim() == 3,
              "Q/K/V frames must have shape [batch_heads,tokens,head_dim]");
  TORCH_CHECK(q_frame.sizes() == k_frame.sizes() &&
                  q_frame.sizes() == v_frame.sizes(),
              "Q/K/V frames must have identical shapes");
  TORCH_CHECK(q_state.sizes() == q_frame.sizes() &&
                  k_state.sizes() == q_frame.sizes() &&
                  v_state.sizes() == q_frame.sizes(),
              "Q/K/V state shapes must match the frames");
  const int64_t batch_heads_64 = q_frame.size(0);
  const int64_t tokens_64 = q_frame.size(1);
  const int64_t head_dim_64 = q_frame.size(2);
  TORCH_CHECK(batch_heads_64 > 0 && tokens_64 > 0 && head_dim_64 > 0,
              "AA dimensions must be nonzero");
  TORCH_CHECK(head_dim_64 % 4 == 0,
              "head_dim must be a multiple of four for DP4A");
  TORCH_CHECK(batch_heads_64 <= std::numeric_limits<int>::max() &&
                  tokens_64 <= std::numeric_limits<int>::max() &&
                  head_dim_64 <= std::numeric_limits<int>::max(),
              "AA dimensions exceed the CUDA kernel integer range");
  TORCH_CHECK(score_accumulator.sizes() ==
                  torch::IntArrayRef({batch_heads_64, tokens_64, tokens_64}),
              "score_accumulator must have shape [batch_heads,tokens,tokens]");
  TORCH_CHECK(attention_state.sizes() == score_accumulator.sizes(),
              "attention_state shape must match score_accumulator");
  TORCH_CHECK(av_accumulator.sizes() == q_frame.sizes(),
              "av_accumulator shape must match the Q/K/V frames");
  TORCH_CHECK(timestep >= 0, "timestep must be nonnegative");
  TORCH_CHECK(score_scale_num > 0 && score_scale_num <= 1000000000LL,
              "score_scale_num must be in [1, 1e9]");
  TORCH_CHECK(score_scale_den > 0 && score_scale_den <= 1000000000LL,
              "score_scale_den must be in [1, 1e9]");
  TORCH_CHECK(attention_max > 0 && attention_max <= 127,
              "attention_max must be in [1, 127]");
  TORCH_CHECK(mode == 0 || mode == 1,
              "mode must be 0 (incremental) or 1 (cumulative)");

  const auto device = q_frame.device();
  TORCH_CHECK(k_frame.device() == device && v_frame.device() == device &&
                  q_state.device() == device && k_state.device() == device &&
                  v_state.device() == device &&
                  score_accumulator.device() == device &&
                  attention_state.device() == device &&
                  av_accumulator.device() == device,
              "all AA tensors must share one CUDA device");
  const c10::cuda::CUDAGuard device_guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_frame.get_device());
  const int batch_heads = (int)batch_heads_64;
  const int tokens = (int)tokens_64;
  const int head_dim = (int)head_dim_64;
  const int64_t frame_elements = q_frame.numel();
  const int64_t score_elements = score_accumulator.numel();
  const bool first_step = timestep == 0;
  auto attention_frame = torch::empty_like(attention_state);
  auto av_delta = torch::empty_like(av_accumulator);

  if (mode == 0) {
    score_incremental_kernel<<<blocks_for(score_elements), kThreads, 0,
                               stream>>>(
        q_frame.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(),
        q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
        score_accumulator.data_ptr<int32_t>(), batch_heads, tokens, head_dim,
        first_step);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    add_state_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        q_state.data_ptr<int8_t>(), q_frame.data_ptr<int8_t>(), frame_elements);
    add_state_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        k_state.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(), frame_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    add_state_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        q_state.data_ptr<int8_t>(), q_frame.data_ptr<int8_t>(), frame_elements);
    add_state_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        k_state.data_ptr<int8_t>(), k_frame.data_ptr<int8_t>(), frame_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    score_cumulative_kernel<<<blocks_for(score_elements), kThreads, 0,
                              stream>>>(
        q_state.data_ptr<int8_t>(), k_state.data_ptr<int8_t>(),
        score_accumulator.data_ptr<int32_t>(), batch_heads, tokens, head_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  attention_neuron_kernel<<<blocks_for(score_elements), kThreads, 0, stream>>>(
      score_accumulator.data_ptr<int32_t>(), attention_state.data_ptr<int8_t>(),
      attention_frame.data_ptr<int8_t>(), score_elements, score_scale_num,
      score_scale_den, (int)attention_max);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (mode == 0) {
    av_incremental_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        attention_state.data_ptr<int8_t>(),
        attention_frame.data_ptr<int8_t>(), v_frame.data_ptr<int8_t>(),
        v_state.data_ptr<int8_t>(), av_accumulator.data_ptr<int32_t>(),
        av_delta.data_ptr<int32_t>(), batch_heads, tokens, head_dim, first_step);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    add_state_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        v_state.data_ptr<int8_t>(), v_frame.data_ptr<int8_t>(), frame_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    add_state_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        v_state.data_ptr<int8_t>(), v_frame.data_ptr<int8_t>(), frame_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    av_cumulative_kernel<<<blocks_for(frame_elements), kThreads, 0, stream>>>(
        attention_state.data_ptr<int8_t>(), v_state.data_ptr<int8_t>(),
        av_accumulator.data_ptr<int32_t>(), av_delta.data_ptr<int32_t>(),
        batch_heads, tokens, head_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  return {attention_frame, av_delta};
}
