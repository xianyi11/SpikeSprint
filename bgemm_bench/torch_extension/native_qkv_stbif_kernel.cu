#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace {

constexpr int kThreads = 256;

void check_cuda_contiguous(const torch::Tensor& tensor,
                           c10::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an invalid dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

template <typename StateT>
__global__ void reset_kernel(StateT* __restrict__ voltage,
                             int8_t* __restrict__ tracer,
                             int64_t route_elements, int64_t elements,
                             float q_initial, float k_initial,
                             float v_initial) {
  for (int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += (int64_t)blockDim.x * gridDim.x) {
    const int route = (int)(index / route_elements);
    const float initial =
        route == 0 ? q_initial : (route == 1 ? k_initial : v_initial);
    if constexpr (std::is_same_v<StateT, __half>) {
      voltage[index] = __float2half(initial);
    } else {
      voltage[index] = initial;
    }
    tracer[index] = 0;
  }
}

// S0 is the frozen pre-optimization implementation. Keep it in the same
// extension so S0/S1 graphs can be captured and compared without rebuilding.
template <bool kEmitAux>
__global__ void qkv_stbif_s0_flat_kernel(
    const float* __restrict__ qkv, float* __restrict__ voltage,
    int8_t* __restrict__ tracer, int8_t* __restrict__ codes,
    int8_t* __restrict__ cumulative, int64_t route_elements,
    int64_t padded_route_elements, int64_t work_elements, int batch,
    int heads, int tokens, int padded_tokens, int head_dim,
    float q_threshold, float k_threshold, float v_threshold, int q_max,
    int k_max, int v_max, int q_min, int k_min, int v_min,
    float q_initial, float k_initial, float v_initial,
    bool initialize_state) {
  const int64_t real_elements = 3 * route_elements;
  for (int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < work_elements;
       index += (int64_t)blockDim.x * gridDim.x) {
    if (index >= real_elements) {
      const int padding_tokens = padded_tokens - tokens;
      int64_t padding_index = index - real_elements;
      const int channel = (int)(padding_index % head_dim);
      padding_index /= head_dim;
      const int padding_token = (int)(padding_index % padding_tokens);
      padding_index /= padding_tokens;
      const int bh = (int)(padding_index % (batch * heads));
      const int route = (int)(padding_index / (batch * heads));
      const int64_t cumulative_index =
          (int64_t)route * padded_route_elements +
          ((int64_t)bh * padded_tokens + tokens + padding_token) * head_dim +
          channel;
      cumulative[cumulative_index] = 0;
      continue;
    }
    const int route = (int)(index / route_elements);
    const int64_t output_index = index - (int64_t)route * route_elements;
    const int channel = (int)(output_index % head_dim);
    const int64_t row = output_index / head_dim;
    const int token = (int)(row % tokens);
    const int bh = (int)(row / tokens);
    const int b = bh / heads;
    const int head = bh - b * heads;
    const int64_t source_channel =
        ((int64_t)route * heads + head) * head_dim + channel;
    const int64_t source_index =
        ((int64_t)b * tokens + token) * (3LL * heads * head_dim) +
        source_channel;
    const float threshold = route == 0
                                ? q_threshold
                                : (route == 1 ? k_threshold : v_threshold);
    const int maximum = route == 0 ? q_max : (route == 1 ? k_max : v_max);
    const int minimum = route == 0 ? q_min : (route == 1 ? k_min : v_min);
    const float initial = route == 0
                              ? q_initial
                              : (route == 1 ? k_initial : v_initial);
    const float old_voltage = initialize_state ? initial : voltage[index];
    const int64_t cumulative_index =
        (int64_t)route * padded_route_elements +
        ((int64_t)bh * padded_tokens + token) * head_dim + channel;
    const int trace =
        initialize_state ? 0 : (int)cumulative[cumulative_index];
    const float membrane = old_voltage + qkv[source_index] / threshold;
    int spike = 0;
    if (membrane >= 1.0f && trace < maximum) {
      spike = 1;
    } else if (membrane < 0.0f && trace > minimum) {
      spike = -1;
    }
    const int8_t updated_trace = (int8_t)(trace + spike);
    voltage[index] = membrane - (float)spike;
    if constexpr (kEmitAux) {
      tracer[index] = updated_trace;
      codes[index] = (int8_t)spike;
    }
    cumulative[cumulative_index] = updated_trace;
  }
}

template <bool kEmitAux, bool kInitializeState>
__global__ void qkv_stbif_kernel(
    const float* __restrict__ qkv, float* __restrict__ voltage,
    int8_t* __restrict__ tracer, int8_t* __restrict__ codes,
    int8_t* __restrict__ cumulative, int64_t route_elements,
    int64_t padded_route_elements, int heads, int tokens,
    int padded_tokens, int head_dim,
    float q_threshold, float k_threshold, float v_threshold, int q_max,
    int k_max, int v_max, int q_min, int k_min, int v_min,
    float q_initial, float k_initial, float v_initial) {
  // Map CUDA dimensions directly onto route/head/token storage. The old flat
  // index path performed several 64-bit div/mod operations per element merely
  // to recover these coordinates. This layout keeps the same memory order while
  // making the route and batch-head coordinates uniform within a block.
  const int route = static_cast<int>(blockIdx.z);
  const int bh = static_cast<int>(blockIdx.y);
  const int b = bh / heads;
  const int head = bh - b * heads;
  const int work_tokens = kInitializeState ? padded_tokens : tokens;
  const int64_t work_elements = (int64_t)work_tokens * head_dim;
  const int64_t route_base = (int64_t)route * route_elements;
  const int64_t padded_route_base =
      (int64_t)route * padded_route_elements;
  const float threshold = route == 0
                              ? q_threshold
                              : (route == 1 ? k_threshold : v_threshold);
  const int maximum = route == 0 ? q_max : (route == 1 ? k_max : v_max);
  const int minimum = route == 0 ? q_min : (route == 1 ? k_min : v_min);
  const float initial = route == 0
                            ? q_initial
                            : (route == 1 ? k_initial : v_initial);

  for (int64_t local = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       local < work_elements;
       local += (int64_t)blockDim.x * gridDim.x) {
    const int token = static_cast<int>(local / head_dim);
    const int channel =
        static_cast<int>(local - (int64_t)token * head_dim);
    const int64_t cumulative_index =
        padded_route_base +
        ((int64_t)bh * padded_tokens + token) * head_dim + channel;
    if constexpr (kInitializeState) {
      if (token >= tokens) {
        cumulative[cumulative_index] = 0;
        continue;
      }
    }
    const int64_t output_index =
        route_base + ((int64_t)bh * tokens + token) * head_dim + channel;
    const int64_t source_channel =
        ((int64_t)route * heads + head) * head_dim + channel;
    const int64_t source_index =
        ((int64_t)b * tokens + token) * (3LL * heads * head_dim) +
        source_channel;

    const float old_voltage =
        kInitializeState ? initial : voltage[output_index];
    // `cumulative` holds the same int8 trace in padded layout and was written by
    // this kernel last step, so it is the single source of truth; the unpadded
    // `tracer` array and the per-step `codes` frame are only consumed by the
    // DP4A path and by validation, never by the deploy IMMA path (which reads
    // preupdated `cumulative` directly). kEmitAux=false drops those two stores.
    const int trace =
        kInitializeState ? 0 : (int)cumulative[cumulative_index];
    const float membrane = old_voltage + qkv[source_index] / threshold;
    int spike = 0;
    if (membrane >= 1.0f && trace < maximum) {
      spike = 1;
    } else if (membrane < 0.0f && trace > minimum) {
      spike = -1;
    }
    const int8_t updated_trace = (int8_t)(trace + spike);
    voltage[output_index] = membrane - (float)spike;
    if constexpr (kEmitAux) {
      tracer[output_index] = updated_trace;
      codes[output_index] = (int8_t)spike;
    }
    cumulative[cumulative_index] = updated_trace;
  }
}

template <bool kEmitAux, bool kInitializeState>
__global__ void qkv_stbif_vitb_vector_kernel(
    const float* __restrict__ qkv, float* __restrict__ voltage,
    int8_t* __restrict__ tracer, int8_t* __restrict__ codes,
    int8_t* __restrict__ cumulative, int64_t route_elements,
    int64_t padded_route_elements, int heads, int tokens,
    int padded_tokens, float q_threshold, float k_threshold,
    float v_threshold, int q_max, int k_max, int v_max, int q_min,
    int k_min, int v_min, float q_initial, float k_initial,
    float v_initial) {
  constexpr int kHeadDim = 64;
  constexpr int kVector = 4;
  constexpr int kVectorsPerToken = kHeadDim / kVector;
  const int route = static_cast<int>(blockIdx.z);
  const int head = static_cast<int>(blockIdx.y);
  const int work_tokens = kInitializeState ? padded_tokens : tokens;
  const int work_vectors = work_tokens * kVectorsPerToken;
  const int vector_index =
      static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vector_index >= work_vectors) return;

  const int token = vector_index / kVectorsPerToken;
  const int channel = (vector_index % kVectorsPerToken) * kVector;
  const int64_t route_base = (int64_t)route * route_elements;
  const int64_t padded_route_base =
      (int64_t)route * padded_route_elements;
  const int64_t output_index =
      route_base + ((int64_t)head * tokens + token) * kHeadDim + channel;
  const int64_t cumulative_index =
      padded_route_base +
      ((int64_t)head * padded_tokens + token) * kHeadDim + channel;

  if constexpr (kInitializeState) {
    if (token >= tokens) {
      *reinterpret_cast<char4*>(cumulative + cumulative_index) =
          make_char4(0, 0, 0, 0);
      return;
    }
  }

  const float threshold = route == 0
                              ? q_threshold
                              : (route == 1 ? k_threshold : v_threshold);
  const int maximum = route == 0 ? q_max : (route == 1 ? k_max : v_max);
  const int minimum = route == 0 ? q_min : (route == 1 ? k_min : v_min);
  const float initial = route == 0
                            ? q_initial
                            : (route == 1 ? k_initial : v_initial);
  const int64_t source_index =
      (int64_t)token * (3 * heads * kHeadDim) +
      ((int64_t)route * heads + head) * kHeadDim + channel;
  const float4 input =
      *reinterpret_cast<const float4*>(qkv + source_index);
  float4 old_voltage;
  char4 old_trace;
  if constexpr (kInitializeState) {
    old_voltage = make_float4(initial, initial, initial, initial);
    old_trace = make_char4(0, 0, 0, 0);
  } else {
    old_voltage =
        *reinterpret_cast<const float4*>(voltage + output_index);
    old_trace =
        *reinterpret_cast<const char4*>(cumulative + cumulative_index);
  }

  float4 next_voltage;
  char4 next_trace;
  char4 next_code;
  const float inputs[kVector] = {input.x, input.y, input.z, input.w};
  const float old_voltages[kVector] = {
      old_voltage.x, old_voltage.y, old_voltage.z, old_voltage.w};
  const int old_traces[kVector] = {
      static_cast<int>(old_trace.x), static_cast<int>(old_trace.y),
      static_cast<int>(old_trace.z), static_cast<int>(old_trace.w)};
  float* next_voltages = reinterpret_cast<float*>(&next_voltage);
  int8_t* next_traces = reinterpret_cast<int8_t*>(&next_trace);
  int8_t* next_codes = reinterpret_cast<int8_t*>(&next_code);
#pragma unroll
  for (int item = 0; item < kVector; ++item) {
    const float membrane = old_voltages[item] + inputs[item] / threshold;
    int spike = 0;
    if (membrane >= 1.0f && old_traces[item] < maximum) {
      spike = 1;
    } else if (membrane < 0.0f && old_traces[item] > minimum) {
      spike = -1;
    }
    next_voltages[item] = membrane - static_cast<float>(spike);
    next_traces[item] = static_cast<int8_t>(old_traces[item] + spike);
    next_codes[item] = static_cast<int8_t>(spike);
  }

  *reinterpret_cast<float4*>(voltage + output_index) = next_voltage;
  *reinterpret_cast<char4*>(cumulative + cumulative_index) = next_trace;
  if constexpr (kEmitAux) {
    *reinterpret_cast<char4*>(tracer + output_index) = next_trace;
    *reinterpret_cast<char4*>(codes + output_index) = next_code;
  }
}

template <bool kEmitAux, bool kInitializeState>
__global__ void qkv_stbif_vitb_half_kernel(
    const __half* __restrict__ qkv, __half* __restrict__ voltage,
    int8_t* __restrict__ tracer, int8_t* __restrict__ codes,
    int8_t* __restrict__ cumulative, int64_t route_elements,
    int64_t padded_route_elements, int heads, int tokens,
    int padded_tokens, float q_inverse_threshold,
    float k_inverse_threshold, float v_inverse_threshold, int q_max,
    int k_max, int v_max, int q_min, int k_min, int v_min,
    float q_initial, float k_initial, float v_initial) {
  constexpr int kHeadDim = 64;
  constexpr int kVector = 4;
  constexpr int kVectorsPerToken = kHeadDim / kVector;
  const int route = static_cast<int>(blockIdx.z);
  const int head = static_cast<int>(blockIdx.y);
  const int work_tokens = kInitializeState ? padded_tokens : tokens;
  const int vector_index =
      static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vector_index >= work_tokens * kVectorsPerToken) return;

  const int token = vector_index / kVectorsPerToken;
  const int channel = (vector_index % kVectorsPerToken) * kVector;
  const int64_t route_base = (int64_t)route * route_elements;
  const int64_t padded_route_base =
      (int64_t)route * padded_route_elements;
  const int64_t output_index =
      route_base + ((int64_t)head * tokens + token) * kHeadDim + channel;
  const int64_t cumulative_index =
      padded_route_base +
      ((int64_t)head * padded_tokens + token) * kHeadDim + channel;

  if constexpr (kInitializeState) {
    if (token >= tokens) {
      *reinterpret_cast<char4*>(cumulative + cumulative_index) =
          make_char4(0, 0, 0, 0);
      return;
    }
  }

  const __half inverse_threshold = __float2half(
      route == 0 ? q_inverse_threshold
                 : (route == 1 ? k_inverse_threshold
                               : v_inverse_threshold));
  const int maximum = route == 0 ? q_max : (route == 1 ? k_max : v_max);
  const int minimum = route == 0 ? q_min : (route == 1 ? k_min : v_min);
  const __half initial = __float2half(
      route == 0 ? q_initial : (route == 1 ? k_initial : v_initial));
  const int64_t source_index =
      (int64_t)token * (3 * heads * kHeadDim) +
      ((int64_t)route * heads + head) * kHeadDim + channel;

  const __half2 input01 =
      *reinterpret_cast<const __half2*>(qkv + source_index);
  const __half2 input23 =
      *reinterpret_cast<const __half2*>(qkv + source_index + 2);
  __half2 voltage01;
  __half2 voltage23;
  char4 old_trace;
  if constexpr (kInitializeState) {
    voltage01 = __halves2half2(initial, initial);
    voltage23 = voltage01;
    old_trace = make_char4(0, 0, 0, 0);
  } else {
    voltage01 =
        *reinterpret_cast<const __half2*>(voltage + output_index);
    voltage23 =
        *reinterpret_cast<const __half2*>(voltage + output_index + 2);
    old_trace =
        *reinterpret_cast<const char4*>(cumulative + cumulative_index);
  }

  const __half2 inverse2 =
      __halves2half2(inverse_threshold, inverse_threshold);
  const __half2 accumulated01 =
      __hadd2(voltage01, __hmul2(input01, inverse2));
  const __half2 accumulated23 =
      __hadd2(voltage23, __hmul2(input23, inverse2));
  const __half accumulated[kVector] = {
      __low2half(accumulated01), __high2half(accumulated01),
      __low2half(accumulated23), __high2half(accumulated23)};
  const int old_traces[kVector] = {
      static_cast<int>(old_trace.x), static_cast<int>(old_trace.y),
      static_cast<int>(old_trace.z), static_cast<int>(old_trace.w)};
  const __half zero = __ushort_as_half(0x0000);
  const __half one = __ushort_as_half(0x3c00);
  __half next_voltage[kVector];
  char4 next_trace;
  char4 next_code;
  int8_t* next_traces = reinterpret_cast<int8_t*>(&next_trace);
  int8_t* next_codes = reinterpret_cast<int8_t*>(&next_code);
#pragma unroll
  for (int item = 0; item < kVector; ++item) {
    int spike = 0;
    if (__hge(accumulated[item], one) && old_traces[item] < maximum) {
      spike = 1;
    } else if (__hlt(accumulated[item], zero) &&
               old_traces[item] > minimum) {
      spike = -1;
    }
    const __half spike_half =
        spike > 0 ? one : (spike < 0 ? __hneg(one) : zero);
    next_voltage[item] = __hsub(accumulated[item], spike_half);
    next_traces[item] = static_cast<int8_t>(old_traces[item] + spike);
    next_codes[item] = static_cast<int8_t>(spike);
  }
  *reinterpret_cast<__half2*>(voltage + output_index) =
      __halves2half2(next_voltage[0], next_voltage[1]);
  *reinterpret_cast<__half2*>(voltage + output_index + 2) =
      __halves2half2(next_voltage[2], next_voltage[3]);
  *reinterpret_cast<char4*>(cumulative + cumulative_index) = next_trace;
  if constexpr (kEmitAux) {
    *reinterpret_cast<char4*>(tracer + output_index) = next_trace;
    *reinterpret_cast<char4*>(codes + output_index) = next_code;
  }
}

int blocks_for(int64_t elements) {
  const int64_t requested = (elements + kThreads - 1) / kThreads;
  return (int)std::min<int64_t>(requested, 4096);
}

void check_state(torch::Tensor voltage, torch::Tensor tracer) {
  TORCH_CHECK(voltage.is_cuda() && voltage.is_contiguous() &&
                  (voltage.scalar_type() == torch::kFloat32 ||
                   voltage.scalar_type() == torch::kFloat16),
              "voltage must be contiguous CUDA float32 or float16");
  check_cuda_contiguous(tracer, torch::kInt8, "tracer");
  TORCH_CHECK(voltage.dim() == 4 && voltage.size(0) == 3,
              "voltage must have shape [3,BH,N,D]");
  TORCH_CHECK(tracer.sizes() == voltage.sizes(),
              "tracer shape must match voltage");
  TORCH_CHECK(tracer.device() == voltage.device(),
              "voltage and tracer must share one device");
}

}  // namespace

void qkv_stbif_reset_cuda(torch::Tensor voltage, torch::Tensor tracer,
                          double q_prefire, double k_prefire,
                          double v_prefire) {
  check_state(voltage, tracer);
  TORCH_CHECK(std::isfinite(q_prefire) && std::isfinite(k_prefire) &&
                  std::isfinite(v_prefire),
              "prefire values must be finite");
  const c10::cuda::CUDAGuard device_guard(voltage.device());
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(voltage.get_device());
  const int64_t route_elements = voltage.numel() / 3;
  if (voltage.scalar_type() == torch::kFloat16) {
    reset_kernel<<<blocks_for(voltage.numel()), kThreads, 0, stream>>>(
        reinterpret_cast<__half*>(voltage.data_ptr<at::Half>()),
        tracer.data_ptr<int8_t>(), route_elements, voltage.numel(),
        (float)(0.5 + q_prefire), (float)(0.5 + k_prefire),
        (float)(0.5 + v_prefire));
  } else {
    reset_kernel<<<blocks_for(voltage.numel()), kThreads, 0, stream>>>(
        voltage.data_ptr<float>(), tracer.data_ptr<int8_t>(), route_elements,
        voltage.numel(), (float)(0.5 + q_prefire),
        (float)(0.5 + k_prefire), (float)(0.5 + v_prefire));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qkv_stbif_step_out_cuda(
    torch::Tensor qkv, torch::Tensor voltage, torch::Tensor tracer,
    torch::Tensor codes, torch::Tensor cumulative,
    int64_t batch_64, int64_t heads_64, int64_t tokens_64,
    int64_t head_dim_64, double q_threshold, double k_threshold,
    double v_threshold, int64_t q_max, int64_t k_max, int64_t v_max,
    int64_t q_min, int64_t k_min, int64_t v_min, double q_prefire,
    double k_prefire, double v_prefire, bool initialize_state,
    bool emit_aux) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() &&
                  (qkv.scalar_type() == torch::kFloat32 ||
                   qkv.scalar_type() == torch::kFloat16),
              "qkv must be contiguous CUDA float32 or float16");
  check_state(voltage, tracer);
  TORCH_CHECK(qkv.scalar_type() == voltage.scalar_type(),
              "qkv and voltage must use the same floating-point dtype");
  check_cuda_contiguous(codes, torch::kInt8, "codes");
  check_cuda_contiguous(cumulative, torch::kInt8, "cumulative");
  TORCH_CHECK(qkv.dim() == 3 || qkv.dim() == 5,
              "qkv must have shape [B,N,3C] or [B,N,3,H,D]");
  TORCH_CHECK(batch_64 > 0 && heads_64 > 0 && tokens_64 > 0 &&
                  head_dim_64 > 0,
              "QKV dimensions must be positive");
  TORCH_CHECK(batch_64 <= std::numeric_limits<int>::max() &&
                  heads_64 <= std::numeric_limits<int>::max() &&
                  tokens_64 <= std::numeric_limits<int>::max() &&
                  head_dim_64 <= std::numeric_limits<int>::max(),
              "QKV dimensions exceed the CUDA integer range");
  const int64_t expected_elements =
      batch_64 * tokens_64 * 3 * heads_64 * head_dim_64;
  TORCH_CHECK(qkv.numel() == expected_elements,
              "qkv element count does not match B,N,3,H,D");
  if (qkv.dim() == 3) {
    TORCH_CHECK(qkv.size(0) == batch_64 && qkv.size(1) == tokens_64 &&
                    qkv.size(2) == 3 * heads_64 * head_dim_64,
                "flat qkv shape does not match B,N,3,H,D");
  } else {
    TORCH_CHECK(qkv.sizes() == torch::IntArrayRef(
                                     {batch_64, tokens_64, 3, heads_64,
                                      head_dim_64}),
                "5-D qkv shape does not match B,N,3,H,D");
  }
  TORCH_CHECK(voltage.sizes() == torch::IntArrayRef(
                                         {3, batch_64 * heads_64, tokens_64,
                                          head_dim_64}),
              "state shape does not match B,N,H,D");
  TORCH_CHECK(codes.sizes() == tracer.sizes(),
              "code workspace shape must match tracer");
  const int64_t padded_tokens_64 = ((tokens_64 + 15) / 16) * 16;
  TORCH_CHECK(padded_tokens_64 <= std::numeric_limits<int>::max(),
              "padded token dimension exceeds the CUDA integer range");
  TORCH_CHECK(cumulative.sizes() == torch::IntArrayRef(
                                            {3, batch_64 * heads_64,
                                             padded_tokens_64, head_dim_64}),
              "cumulative workspace must have shape [3,BH,round_up(N,16),D]");
  TORCH_CHECK(qkv.device() == voltage.device() &&
                  codes.device() == voltage.device() &&
                  cumulative.device() == voltage.device(),
              "qkv, state, and output workspaces must share one device");
  TORCH_CHECK(std::isfinite(q_threshold) && q_threshold > 0.0 &&
                  std::isfinite(k_threshold) && k_threshold > 0.0 &&
                  std::isfinite(v_threshold) && v_threshold > 0.0,
              "Q/K/V thresholds must be finite and positive");
  TORCH_CHECK(std::isfinite(q_prefire) && std::isfinite(k_prefire) &&
                  std::isfinite(v_prefire),
              "Q/K/V prefire values must be finite");
  for (const int64_t bound : {q_max, k_max, v_max, q_min, k_min, v_min}) {
    TORCH_CHECK(bound >= -128 && bound <= 127,
                "tracer bounds must fit int8");
  }
  TORCH_CHECK(q_min <= q_max && k_min <= k_max && v_min <= v_max,
              "tracer minima must not exceed maxima");

  const c10::cuda::CUDAGuard device_guard(qkv.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(qkv.get_device());
  const int64_t route_elements = tracer.numel() / 3;
  const int64_t padded_route_elements =
      batch_64 * heads_64 * padded_tokens_64 * head_dim_64;
  const char* state_variant = std::getenv("BGEMM_SNN_STATE_VARIANT");
  TORCH_CHECK(
      state_variant == nullptr || std::strcmp(state_variant, "S0") == 0 ||
          std::strcmp(state_variant, "S1") == 0,
      "BGEMM_SNN_STATE_VARIANT must be S0 or S1");
  const bool use_s0 =
      state_variant != nullptr && std::strcmp(state_variant, "S0") == 0;
  const bool use_fp16 = qkv.scalar_type() == torch::kFloat16;
  TORCH_CHECK(!use_fp16 || (batch_64 == 1 && head_dim_64 == 64),
              "the FP16 QKV ST-BIF path requires batch=1 and head_dim=64");
  TORCH_CHECK(!use_fp16 || !use_s0,
              "the frozen S0 QKV ST-BIF path only supports float32");
  if (use_s0) {
    const int64_t padding_elements =
        3 * batch_64 * heads_64 * (padded_tokens_64 - tokens_64) *
        head_dim_64;
    const int64_t work_elements =
        codes.numel() + (initialize_state ? padding_elements : 0);
    const auto launch_s0 = [&](auto emit) {
      qkv_stbif_s0_flat_kernel<decltype(emit)::value>
          <<<blocks_for(work_elements), kThreads, 0, stream>>>(
              qkv.data_ptr<float>(), voltage.data_ptr<float>(),
              tracer.data_ptr<int8_t>(), codes.data_ptr<int8_t>(),
              cumulative.data_ptr<int8_t>(), route_elements,
              padded_route_elements, work_elements, (int)batch_64,
              (int)heads_64, (int)tokens_64, (int)padded_tokens_64,
              (int)head_dim_64, (float)q_threshold, (float)k_threshold,
              (float)v_threshold, (int)q_max, (int)k_max, (int)v_max,
              (int)q_min, (int)k_min, (int)v_min,
              (float)(0.5 + q_prefire), (float)(0.5 + k_prefire),
              (float)(0.5 + v_prefire), initialize_state);
    };
    if (emit_aux) {
      launch_s0(std::true_type{});
    } else {
      launch_s0(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const auto launch = [&](auto emit, auto initialize) {
    constexpr bool kInitializeState = decltype(initialize)::value;
    const int64_t route_work_elements =
        (kInitializeState ? padded_tokens_64 : tokens_64) * head_dim_64;
    const dim3 grid(
        blocks_for(route_work_elements),
        static_cast<unsigned int>(batch_64 * heads_64), 3);
    qkv_stbif_kernel<decltype(emit)::value, kInitializeState>
        <<<grid, kThreads, 0, stream>>>(
            qkv.data_ptr<float>(), voltage.data_ptr<float>(),
            tracer.data_ptr<int8_t>(), codes.data_ptr<int8_t>(),
            cumulative.data_ptr<int8_t>(), route_elements,
            padded_route_elements, (int)heads_64, (int)tokens_64,
            (int)padded_tokens_64,
            (int)head_dim_64, (float)q_threshold, (float)k_threshold,
            (float)v_threshold, (int)q_max, (int)k_max, (int)v_max,
            (int)q_min, (int)k_min, (int)v_min, (float)(0.5 + q_prefire),
            (float)(0.5 + k_prefire), (float)(0.5 + v_prefire));
  };
  const auto launch_vitb = [&](auto emit, auto initialize) {
    constexpr bool kInitializeState = decltype(initialize)::value;
    constexpr int kVectorsPerToken = 64 / 4;
    const int64_t route_work_vectors =
        (kInitializeState ? padded_tokens_64 : tokens_64) *
        kVectorsPerToken;
    const dim3 grid(
        blocks_for(route_work_vectors),
        static_cast<unsigned int>(heads_64), 3);
    qkv_stbif_vitb_vector_kernel<decltype(emit)::value, kInitializeState>
        <<<grid, kThreads, 0, stream>>>(
            qkv.data_ptr<float>(), voltage.data_ptr<float>(),
            tracer.data_ptr<int8_t>(), codes.data_ptr<int8_t>(),
            cumulative.data_ptr<int8_t>(), route_elements,
            padded_route_elements, (int)heads_64, (int)tokens_64,
            (int)padded_tokens_64, (float)q_threshold,
            (float)k_threshold, (float)v_threshold, (int)q_max,
            (int)k_max, (int)v_max, (int)q_min, (int)k_min,
            (int)v_min, (float)(0.5 + q_prefire),
            (float)(0.5 + k_prefire), (float)(0.5 + v_prefire));
  };
  const auto launch_vitb_half = [&](auto emit, auto initialize) {
    constexpr bool kInitializeState = decltype(initialize)::value;
    constexpr int kVectorsPerToken = 64 / 4;
    const int64_t route_work_vectors =
        (kInitializeState ? padded_tokens_64 : tokens_64) *
        kVectorsPerToken;
    const dim3 grid(
        blocks_for(route_work_vectors),
        static_cast<unsigned int>(heads_64), 3);
    qkv_stbif_vitb_half_kernel<decltype(emit)::value, kInitializeState>
        <<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(voltage.data_ptr<at::Half>()),
            tracer.data_ptr<int8_t>(), codes.data_ptr<int8_t>(),
            cumulative.data_ptr<int8_t>(), route_elements,
            padded_route_elements, (int)heads_64, (int)tokens_64,
            (int)padded_tokens_64, 1.0f / (float)q_threshold,
            1.0f / (float)k_threshold, 1.0f / (float)v_threshold,
            (int)q_max, (int)k_max, (int)v_max, (int)q_min, (int)k_min,
            (int)v_min, (float)(0.5 + q_prefire),
            (float)(0.5 + k_prefire), (float)(0.5 + v_prefire));
  };
  const bool use_vitb_vector =
      batch_64 == 1 && head_dim_64 == 64;
  if (emit_aux) {
    if (initialize_state) {
      if (use_fp16) {
        launch_vitb_half(std::true_type{}, std::true_type{});
      } else if (use_vitb_vector) {
        launch_vitb(std::true_type{}, std::true_type{});
      } else {
        launch(std::true_type{}, std::true_type{});
      }
    } else {
      if (use_fp16) {
        launch_vitb_half(std::true_type{}, std::false_type{});
      } else if (use_vitb_vector) {
        launch_vitb(std::true_type{}, std::false_type{});
      } else {
        launch(std::true_type{}, std::false_type{});
      }
    }
  } else {
    if (initialize_state) {
      if (use_fp16) {
        launch_vitb_half(std::false_type{}, std::true_type{});
      } else if (use_vitb_vector) {
        launch_vitb(std::false_type{}, std::true_type{});
      } else {
        launch(std::false_type{}, std::true_type{});
      }
    } else {
      if (use_fp16) {
        launch_vitb_half(std::false_type{}, std::false_type{});
      } else if (use_vitb_vector) {
        launch_vitb(std::false_type{}, std::false_type{});
      } else {
        launch(std::false_type{}, std::false_type{});
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
