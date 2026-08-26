#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int kHeadWarpsPerBlock = 8;

__global__ void fused_head_gemv_accumulate_kernel_fp16(
    const __half* __restrict__ input,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    const __half* __restrict__ previous_logits,
    __half* __restrict__ cumulative_logits,
    int batch, int classes, int features, bool initialize_logits) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int output_index =
      blockIdx.x * kHeadWarpsPerBlock + warp;
  const int output_elements = batch * classes;
  if (output_index >= output_elements) {
    return;
  }
  const int sample = output_index / classes;
  const int output_class = output_index - sample * classes;
  const __half* input_row = input + static_cast<int64_t>(sample) * features;
  const __half* weight_row =
      weight + static_cast<int64_t>(output_class) * features;
  float accumulator = 0.0f;
  for (int feature = lane; feature < features; feature += 32) {
    accumulator = __fmaf_rn(
        __half2float(input_row[feature]),
        __half2float(weight_row[feature]), accumulator);
  }
  constexpr unsigned mask = 0xffffffffU;
  for (int offset = 16; offset > 0; offset >>= 1) {
    accumulator = __fadd_rn(
        accumulator, __shfl_down_sync(mask, accumulator, offset));
  }
  if (lane != 0) {
    return;
  }
  if (bias != nullptr) {
    accumulator = __fadd_rn(
        accumulator, __half2float(bias[output_class]));
  }
  const __half delta = __float2half_rn(accumulator);
  cumulative_logits[output_index] = initialize_logits
      ? delta
      : __hadd(previous_logits[output_index], delta);
}

struct Top2 {
  float first_value;
  float second_value;
  int first_index;
  int second_index;
};

__device__ __forceinline__ bool better(
    float lhs_value, int lhs_index, float rhs_value, int rhs_index) {
  return lhs_value > rhs_value ||
      (lhs_value == rhs_value && lhs_index < rhs_index);
}

__device__ __forceinline__ void insert_candidate(
    Top2& top, float value, int index) {
  if (index < 0) {
    return;
  }
  if (better(value, index, top.first_value, top.first_index)) {
    if (index != top.first_index) {
      top.second_value = top.first_value;
      top.second_index = top.first_index;
    }
    top.first_value = value;
    top.first_index = index;
  } else if (
      index != top.first_index &&
      better(value, index, top.second_value, top.second_index)) {
    top.second_value = value;
    top.second_index = index;
  }
}

__device__ __forceinline__ Top2 warp_reduce_top2(Top2 value) {
  constexpr unsigned mask = 0xffffffffU;
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other_first =
        __shfl_down_sync(mask, value.first_value, offset);
    const float other_second =
        __shfl_down_sync(mask, value.second_value, offset);
    const int other_first_index =
        __shfl_down_sync(mask, value.first_index, offset);
    const int other_second_index =
        __shfl_down_sync(mask, value.second_index, offset);
    if ((threadIdx.x & 31) + offset < 32) {
      insert_candidate(value, other_first, other_first_index);
      insert_candidate(value, other_second, other_second_index);
    }
  }
  return value;
}

template <typename scalar_t>
__global__ void fused_margin_decision_kernel(
    const scalar_t* __restrict__ logits,
    const scalar_t* __restrict__ previous_logits,
    scalar_t* __restrict__ cumulative_logits,
    scalar_t* __restrict__ margins,
    int64_t* __restrict__ top_indices,
    const float* __restrict__ thresholds,
    const int32_t* __restrict__ min_timestep,
    const int32_t* __restrict__ max_timestep,
    int32_t* __restrict__ exit_timestep,
    int32_t* __restrict__ launch_error,
    const int64_t* __restrict__ next_graph_handles, int batch, int classes,
    int timestep, bool initialize_logits) {
  __shared__ float first_values[8];
  __shared__ float second_values[8];
  __shared__ int first_indices[8];
  __shared__ int second_indices[8];
  __shared__ int all_reached;

  if (threadIdx.x == 0) {
    all_reached = 1;
  }
  __syncthreads();

  for (int sample = 0; sample < batch; ++sample) {
    Top2 local{
        -INFINITY, -INFINITY,
        -1, -1};
    const scalar_t* row = logits + static_cast<int64_t>(sample) * classes;
    const scalar_t* previous_row =
        previous_logits == nullptr
        ? nullptr
        : previous_logits + static_cast<int64_t>(sample) * classes;
    scalar_t* cumulative_row =
        cumulative_logits == nullptr
        ? nullptr
        : cumulative_logits + static_cast<int64_t>(sample) * classes;
    for (int column = threadIdx.x; column < classes; column += blockDim.x) {
      scalar_t value = row[column];
      if (cumulative_row != nullptr) {
        if (!initialize_logits) {
          value = static_cast<scalar_t>(
              static_cast<float>(previous_row[column]) +
              static_cast<float>(value));
        }
        cumulative_row[column] = value;
      }
      insert_candidate(local, static_cast<float>(value), column);
    }
    local = warp_reduce_top2(local);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
      first_values[warp] = local.first_value;
      second_values[warp] = local.second_value;
      first_indices[warp] = local.first_index;
      second_indices[warp] = local.second_index;
    }
    __syncthreads();

    if (warp == 0) {
      Top2 total{-INFINITY, -INFINITY, -1, -1};
      if (lane < 8) {
        insert_candidate(
            total, first_values[lane], first_indices[lane]);
        insert_candidate(
            total, second_values[lane], second_indices[lane]);
      }
      total = warp_reduce_top2(total);
      if (lane == 0) {
        const float margin = total.first_value - total.second_value;
        margins[sample] = static_cast<scalar_t>(margin);
        top_indices[static_cast<int64_t>(sample) * 2] = total.first_index;
        top_indices[static_cast<int64_t>(sample) * 2 + 1] =
            total.second_index;
        if (margin < thresholds[timestep - 1]) {
          all_reached = 0;
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x != 0) {
    return;
  }
  const bool forced_to_continue = timestep < *min_timestep;
  const bool reached_limit = timestep >= *max_timestep;
  const bool should_exit =
      reached_limit || (!forced_to_continue && all_reached != 0);
  if (should_exit) {
    *exit_timestep = timestep;
    return;
  }

  const uint64_t raw_handle = static_cast<uint64_t>(
      next_graph_handles[timestep - 1]);
  if (raw_handle == 0) {
    *launch_error = static_cast<int32_t>(cudaErrorInvalidResourceHandle);
    *exit_timestep = timestep;
    return;
  }
  const cudaError_t status = cudaGraphLaunch(
      reinterpret_cast<cudaGraphExec_t>(raw_handle),
      cudaStreamGraphTailLaunch);
  if (status != cudaSuccess) {
    *launch_error = static_cast<int32_t>(status);
    *exit_timestep = timestep;
  }
}

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void fused_margin_decision_cuda(
    torch::Tensor logits, torch::Tensor margins, torch::Tensor top_indices,
    torch::Tensor thresholds, torch::Tensor min_timestep,
    torch::Tensor max_timestep, torch::Tensor exit_timestep,
    torch::Tensor launch_error, torch::Tensor next_graph_handles,
    int64_t timestep) {
  check_cuda_contiguous(logits, "logits");
  check_cuda_contiguous(margins, "margins");
  check_cuda_contiguous(top_indices, "top_indices");
  check_cuda_contiguous(thresholds, "thresholds");
  check_cuda_contiguous(min_timestep, "min_timestep");
  check_cuda_contiguous(max_timestep, "max_timestep");
  check_cuda_contiguous(exit_timestep, "exit_timestep");
  check_cuda_contiguous(launch_error, "launch_error");
  check_cuda_contiguous(next_graph_handles, "next_graph_handles");
  TORCH_CHECK(logits.dim() == 2, "logits must have shape [batch, classes]");
  TORCH_CHECK(logits.size(1) >= 2, "top-2 requires at least two classes");
  TORCH_CHECK(
      logits.scalar_type() == torch::kFloat32 ||
          logits.scalar_type() == torch::kFloat16,
      "logits must be float32 or float16");
  TORCH_CHECK(
      margins.scalar_type() == logits.scalar_type(),
      "margins and logits must have the same dtype");
  TORCH_CHECK(
      margins.numel() == logits.size(0),
      "margins must contain one value per sample");
  TORCH_CHECK(
      top_indices.scalar_type() == torch::kInt64 &&
          top_indices.numel() == logits.size(0) * 2,
      "top_indices must be int64 [batch, 2]");
  TORCH_CHECK(
      thresholds.scalar_type() == torch::kFloat32,
      "thresholds must be float32");
  TORCH_CHECK(
      min_timestep.scalar_type() == torch::kInt32 &&
          max_timestep.scalar_type() == torch::kInt32 &&
          exit_timestep.scalar_type() == torch::kInt32 &&
          launch_error.scalar_type() == torch::kInt32,
      "timestep and launch status tensors must be int32");
  TORCH_CHECK(
      next_graph_handles.scalar_type() == torch::kInt64,
      "next_graph_handles must be int64");
  TORCH_CHECK(
      timestep >= 1 && timestep <= thresholds.numel() &&
          timestep <= next_graph_handles.numel(),
      "timestep is outside the policy buffers");
  TORCH_CHECK(
      logits.device() == margins.device() &&
          logits.device() == top_indices.device() &&
          logits.device() == thresholds.device() &&
          logits.device() == min_timestep.device() &&
          logits.device() == max_timestep.device() &&
          logits.device() == exit_timestep.device() &&
          logits.device() == launch_error.device() &&
          logits.device() == next_graph_handles.device(),
      "all decision tensors must share one CUDA device");

  c10::cuda::CUDAGuard device_guard(logits.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      logits.scalar_type(), "fused_margin_decision", [&] {
        fused_margin_decision_kernel<scalar_t><<<1, 256, 0, stream>>>(
            logits.data_ptr<scalar_t>(), nullptr, nullptr,
            margins.data_ptr<scalar_t>(),
            top_indices.data_ptr<int64_t>(), thresholds.data_ptr<float>(),
            min_timestep.data_ptr<int32_t>(),
            max_timestep.data_ptr<int32_t>(),
            exit_timestep.data_ptr<int32_t>(),
            launch_error.data_ptr<int32_t>(),
            next_graph_handles.data_ptr<int64_t>(),
            static_cast<int>(logits.size(0)),
            static_cast<int>(logits.size(1)),
            static_cast<int>(timestep), false);
      });
  AT_CUDA_CHECK(cudaGetLastError());
}

void fused_accumulate_margin_decision_cuda(
    torch::Tensor delta_logits, torch::Tensor previous_logits,
    torch::Tensor cumulative_logits, torch::Tensor margins,
    torch::Tensor top_indices, torch::Tensor thresholds,
    torch::Tensor min_timestep, torch::Tensor max_timestep,
    torch::Tensor exit_timestep, torch::Tensor launch_error,
    torch::Tensor next_graph_handles, int64_t timestep,
    bool initialize_logits) {
  check_cuda_contiguous(delta_logits, "delta_logits");
  check_cuda_contiguous(previous_logits, "previous_logits");
  check_cuda_contiguous(cumulative_logits, "cumulative_logits");
  check_cuda_contiguous(margins, "margins");
  check_cuda_contiguous(top_indices, "top_indices");
  check_cuda_contiguous(thresholds, "thresholds");
  check_cuda_contiguous(min_timestep, "min_timestep");
  check_cuda_contiguous(max_timestep, "max_timestep");
  check_cuda_contiguous(exit_timestep, "exit_timestep");
  check_cuda_contiguous(launch_error, "launch_error");
  check_cuda_contiguous(next_graph_handles, "next_graph_handles");
  TORCH_CHECK(delta_logits.dim() == 2 && delta_logits.size(1) >= 2,
              "delta_logits must have shape [batch, classes >= 2]");
  TORCH_CHECK(previous_logits.sizes() == delta_logits.sizes() &&
                  cumulative_logits.sizes() == delta_logits.sizes(),
              "previous and cumulative logits must match delta_logits");
  TORCH_CHECK(delta_logits.scalar_type() == torch::kFloat16 ||
                  delta_logits.scalar_type() == torch::kFloat32,
              "logits must be float16 or float32");
  TORCH_CHECK(previous_logits.scalar_type() == delta_logits.scalar_type() &&
                  cumulative_logits.scalar_type() ==
                      delta_logits.scalar_type() &&
                  margins.scalar_type() == delta_logits.scalar_type(),
              "all floating decision tensors must share dtype");
  TORCH_CHECK(margins.numel() == delta_logits.size(0),
              "margins must contain one value per sample");
  TORCH_CHECK(top_indices.scalar_type() == torch::kInt64 &&
                  top_indices.numel() == delta_logits.size(0) * 2,
              "top_indices must be int64 [batch,2]");
  TORCH_CHECK(thresholds.scalar_type() == torch::kFloat32,
              "thresholds must be float32");
  TORCH_CHECK(min_timestep.scalar_type() == torch::kInt32 &&
                  max_timestep.scalar_type() == torch::kInt32 &&
                  exit_timestep.scalar_type() == torch::kInt32 &&
                  launch_error.scalar_type() == torch::kInt32,
              "timestep and launch status tensors must be int32");
  TORCH_CHECK(next_graph_handles.scalar_type() == torch::kInt64,
              "next_graph_handles must be int64");
  TORCH_CHECK(timestep >= 1 && timestep <= thresholds.numel() &&
                  timestep <= next_graph_handles.numel(),
              "timestep is outside the policy buffers");
  const auto device = delta_logits.device();
  for (const auto& tensor :
       {previous_logits, cumulative_logits, margins, top_indices, thresholds,
        min_timestep, max_timestep, exit_timestep, launch_error,
        next_graph_handles}) {
    TORCH_CHECK(tensor.device() == device,
                "all decision tensors must share one CUDA device");
  }

  c10::cuda::CUDAGuard device_guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      delta_logits.scalar_type(), "fused_accumulate_margin_decision", [&] {
        fused_margin_decision_kernel<scalar_t><<<1, 256, 0, stream>>>(
            delta_logits.data_ptr<scalar_t>(),
            previous_logits.data_ptr<scalar_t>(),
            cumulative_logits.data_ptr<scalar_t>(),
            margins.data_ptr<scalar_t>(), top_indices.data_ptr<int64_t>(),
            thresholds.data_ptr<float>(), min_timestep.data_ptr<int32_t>(),
            max_timestep.data_ptr<int32_t>(),
            exit_timestep.data_ptr<int32_t>(),
            launch_error.data_ptr<int32_t>(),
            next_graph_handles.data_ptr<int64_t>(),
            static_cast<int>(delta_logits.size(0)),
            static_cast<int>(delta_logits.size(1)),
            static_cast<int>(timestep), initialize_logits);
      });
  AT_CUDA_CHECK(cudaGetLastError());
}

void fused_head_gemv_accumulate_cuda(
    torch::Tensor input, torch::Tensor weight,
    c10::optional<torch::Tensor> bias, torch::Tensor previous_logits,
    torch::Tensor cumulative_logits, bool initialize_logits) {
  check_cuda_contiguous(input, "input");
  check_cuda_contiguous(weight, "weight");
  check_cuda_contiguous(previous_logits, "previous_logits");
  check_cuda_contiguous(cumulative_logits, "cumulative_logits");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  weight.scalar_type() == torch::kFloat16 &&
                  previous_logits.scalar_type() == torch::kFloat16 &&
                  cumulative_logits.scalar_type() == torch::kFloat16,
              "S7.3 fused head GEMV requires FP16 tensors");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 &&
                  input.size(1) == weight.size(1),
              "input [B,K] and weight [N,K] dimensions must match");
  TORCH_CHECK(previous_logits.dim() == 2 &&
                  previous_logits.size(0) == input.size(0) &&
                  previous_logits.size(1) == weight.size(0) &&
                  cumulative_logits.sizes() == previous_logits.sizes(),
              "previous/current logits must have shape [B,N]");
  const auto device = input.device();
  TORCH_CHECK(weight.device() == device &&
                  previous_logits.device() == device &&
                  cumulative_logits.device() == device,
              "all S7.3 head tensors must share one CUDA device");
  const __half* bias_pointer = nullptr;
  if (bias.has_value()) {
    check_cuda_contiguous(*bias, "bias");
    TORCH_CHECK(bias->scalar_type() == torch::kFloat16 &&
                    bias->device() == device &&
                    bias->numel() == weight.size(0),
                "bias must be CUDA FP16 with N elements");
    bias_pointer = reinterpret_cast<const __half*>(
        bias->data_ptr<at::Half>());
  }
  TORCH_CHECK(input.size(0) * weight.size(0) <=
                  std::numeric_limits<int>::max() &&
                  input.size(0) <= std::numeric_limits<int>::max() &&
                  weight.size(0) <= std::numeric_limits<int>::max() &&
                  input.size(1) <= std::numeric_limits<int>::max(),
              "S7.3 head dimensions exceed the kernel range");

  c10::cuda::CUDAGuard device_guard(device);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int output_elements =
      static_cast<int>(input.size(0) * weight.size(0));
  const int blocks =
      (output_elements + kHeadWarpsPerBlock - 1) / kHeadWarpsPerBlock;
  fused_head_gemv_accumulate_kernel_fp16<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
      bias_pointer,
      reinterpret_cast<const __half*>(
          previous_logits.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(cumulative_logits.data_ptr<at::Half>()),
      static_cast<int>(input.size(0)), static_cast<int>(weight.size(0)),
      static_cast<int>(input.size(1)), initialize_logits);
  AT_CUDA_CHECK(cudaGetLastError());
}
