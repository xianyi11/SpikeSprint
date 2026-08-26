#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination_clamp.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_batched.h"
#include "cutlass/layout/matrix.h"

namespace {

constexpr int kBackendCutlass = 0;
constexpr int kBackendAtom = 1;
constexpr int kAttentionTokens = 197;
constexpr int kAttentionRowsPadded = 200;
constexpr int kAttentionKPadded = 224;
constexpr int kAttentionHeads = 12;
constexpr int kAttentionDim = 64;
constexpr int kAttentionChannels = kAttentionHeads * kAttentionDim;
constexpr int kAttentionQKDotMax = kAttentionDim * 2 * 2;
constexpr int kAttentionAVDotMax = kAttentionTokens * 2 * 2;

void check_packed_matrix(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(
      tensor.scalar_type() == torch::kUInt8 ||
          tensor.scalar_type() == torch::kInt8,
      name, " must use byte storage");
  TORCH_CHECK(tensor.dim() == 2 || tensor.dim() == 3, name, " must be 2D or 3D");
}

template <typename ThreadblockShape, typename WarpShape, int Stages>
void launch_cutlass_gemm(
    const uint8_t* packed_a, const uint8_t* packed_b, int32_t* output,
    int batch, int m, int n, int k, cudaStream_t stream) {
  using Element = cutlass::int4b_t;
  using Output = int32_t;
  using Accumulator = int32_t;
  using Epilogue = cutlass::epilogue::thread::LinearCombinationClamp<
      Output, 4, Accumulator, int32_t>;
  using Gemm = cutlass::gemm::device::Gemm<
      Element, cutlass::layout::RowMajor,
      Element, cutlass::layout::ColumnMajor,
      Output, cutlass::layout::RowMajor,
      Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, cutlass::gemm::GemmShape<16, 8, 64>,
      Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages>;

  using GemmBatched = cutlass::gemm::device::GemmBatched<
      Element, cutlass::layout::RowMajor,
      Element, cutlass::layout::ColumnMajor,
      Output, cutlass::layout::RowMajor,
      Accumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape, cutlass::gemm::GemmShape<16, 8, 64>,
      Epilogue,
      cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
      Stages>;

  const int64_t a_stride_bytes = static_cast<int64_t>(m) * k / 2;
  const int64_t b_stride_bytes = static_cast<int64_t>(n) * k / 2;
  const int64_t c_stride = static_cast<int64_t>(m) * n;
  if (batch > 1) {
    auto* a = reinterpret_cast<const Element*>(packed_a);
    auto* b = reinterpret_cast<const Element*>(packed_b);
    typename GemmBatched::Arguments arguments(
        {m, n, k}, {a, k}, static_cast<int64_t>(m) * k,
        {b, k}, static_cast<int64_t>(n) * k,
        {output, n}, c_stride, {output, n}, c_stride, {1, 0}, batch);
    GemmBatched operation;
    const cutlass::Status can_implement = operation.can_implement(arguments);
    TORCH_CHECK(
        can_implement == cutlass::Status::kSuccess,
        "CUTLASS cannot implement batched P4 W4A4 shape: ",
        cutlassGetStatusString(can_implement));
    const cutlass::Status status = operation(arguments, nullptr, stream);
    TORCH_CHECK(
        status == cutlass::Status::kSuccess,
        "CUTLASS batched P4 W4A4 launch failed: ",
        cutlassGetStatusString(status));
    return;
  }
  for (int index = 0; index < batch; ++index) {
    auto* a = reinterpret_cast<const Element*>(
        packed_a + index * a_stride_bytes);
    auto* b = reinterpret_cast<const Element*>(
        packed_b + index * b_stride_bytes);
    auto* c = output + index * c_stride;
    typename Gemm::Arguments arguments(
        {m, n, k}, {a, k}, {b, k}, {c, n}, {c, n}, {1, 0});
    Gemm operation;
    const cutlass::Status can_implement = operation.can_implement(arguments);
    TORCH_CHECK(
        can_implement == cutlass::Status::kSuccess,
        "CUTLASS cannot implement P4 W4A4 shape M=", m, " N=", n,
        " K=", k, ": ", cutlassGetStatusString(can_implement));
    const cutlass::Status status = operation(arguments, nullptr, stream);
    TORCH_CHECK(
        status == cutlass::Status::kSuccess,
        "CUTLASS P4 W4A4 launch failed: ", cutlassGetStatusString(status));
  }
}

void dispatch_cutlass(
    const uint8_t* packed_a, const uint8_t* packed_b, int32_t* output,
    int batch, int m, int n, int k, cudaStream_t stream) {
  if (n <= 64 || k <= 64) {
    launch_cutlass_gemm<
        cutlass::gemm::GemmShape<64, 64, 128>,
        cutlass::gemm::GemmShape<32, 32, 128>, 3>(
        packed_a, packed_b, output, batch, m, n, k, stream);
  } else {
    launch_cutlass_gemm<
        cutlass::gemm::GemmShape<64, 128, 128>,
        cutlass::gemm::GemmShape<32, 64, 128>, 3>(
        packed_a, packed_b, output, batch, m, n, k, stream);
  }
}

// Atom MLSys'24 uses this 128x128 CTA topology, XOR shared layout,
// cp.async transport, ldmatrix fragments, and m16n8k64 IMMA.  P4-Atom keeps
// that scheduling structure but intentionally removes Atom's K128 group
// dequantization, INT8 keeper, and FP32 partial accumulator.  The resulting
// operation is the same signed A4 x W4 -> INT32 GEMM as P3.
constexpr int kAtomBlockM = 128;
constexpr int kAtomBlockN = 128;
constexpr int kAtomBlockK = 128;
constexpr int kAtomWarps = 8;
constexpr int kAtomThreads = 32 * kAtomWarps;

__device__ __forceinline__ void atom_copy_tile(
    uint8_t* shared, const uint8_t* global, int rows, int logical_k,
    int row_base, int k_base) {
  const int tid = threadIdx.x;
  constexpr int vectors_per_row = kAtomBlockK / 32;
  constexpr int vectors = kAtomBlockM * vectors_per_row;
  for (int item = tid; item < vectors; item += kAtomThreads) {
    const int row = item / vectors_per_row;
    const int vector = item % vectors_per_row;
    const int global_row = row_base + row;
    const int global_byte = k_base / 2 + vector * 16;
    const bool valid = global_row < rows && global_byte < logical_k / 2;
    const int swizzled = vector ^ ((row >> 1) & 3);
    uint4* destination = reinterpret_cast<uint4*>(
        shared + row * (kAtomBlockK / 2) + swizzled * 16);
    const uint4* source = reinterpret_cast<const uint4*>(
        global + static_cast<int64_t>(global_row) * (logical_k / 2) +
        global_byte);
    if (valid) {
      asm volatile(
          "cp.async.cg.shared.global [%0], [%1], 16;\n" ::
              "l"(__cvta_generic_to_shared(destination)), "l"(source));
    } else {
      *destination = make_uint4(0, 0, 0, 0);
    }
  }
}

__device__ __forceinline__ void atom_load_a(
    int32_t* fragment, const uint8_t* shared, int k_half) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int tile = 0; tile < 4; ++tile) {
    const int row = tile * 16 + lane % 16;
    const int vector = k_half * 2 + lane / 16;
    const int swizzled = vector ^ ((row >> 1) & 3);
    const void* pointer = shared + row * (kAtomBlockK / 2) + swizzled * 16;
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(fragment[tile * 4]), "=r"(fragment[tile * 4 + 1]),
          "=r"(fragment[tile * 4 + 2]), "=r"(fragment[tile * 4 + 3])
        : "l"(__cvta_generic_to_shared(pointer)));
  }
}

__device__ __forceinline__ void atom_load_b(
    int32_t* fragment, const uint8_t* shared, int k_half) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int tile = 0; tile < 4; tile += 2) {
    const int row = tile * 8 + lane % 16;
    const int vector = k_half * 2 + lane / 16;
    const int swizzled = vector ^ ((row >> 1) & 3);
    const void* pointer = shared + row * (kAtomBlockK / 2) + swizzled * 16;
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(fragment[tile * 2]), "=r"(fragment[tile * 2 + 2]),
          "=r"(fragment[tile * 2 + 1]), "=r"(fragment[tile * 2 + 3])
        : "l"(__cvta_generic_to_shared(pointer)));
  }
}

__device__ __forceinline__ void atom_mma(
    int32_t* accumulator, const int32_t* a, const int32_t* b) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      int32_t* c = accumulator + (mi * 4 + ni) * 4;
      asm volatile(
          "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
          : "r"(a[mi * 4]), "r"(a[mi * 4 + 1]),
            "r"(a[mi * 4 + 2]), "r"(a[mi * 4 + 3]),
            "r"(b[ni * 2]), "r"(b[ni * 2 + 1]));
    }
  }
}

__global__ __launch_bounds__(kAtomThreads, 1) void atom_s4_gemm_kernel(
    const uint8_t* __restrict__ packed_a,
    const uint8_t* __restrict__ packed_b,
    int32_t* __restrict__ output, int m, int n, int k) {
  extern __shared__ __align__(16) uint8_t shared[];
  uint8_t* shared_a = shared;
  uint8_t* shared_b = shared + kAtomBlockM * kAtomBlockK / 2;
  const int batch = blockIdx.z;
  const int m_base = blockIdx.y * kAtomBlockM;
  const int n_base = blockIdx.x * kAtomBlockN;
  packed_a += static_cast<int64_t>(batch) * m * k / 2;
  packed_b += static_cast<int64_t>(batch) * n * k / 2;
  output += static_cast<int64_t>(batch) * m * n;

  int32_t accumulator[64] = {0};
  int32_t a_fragment[16];
  int32_t b_fragment[8];
  const int warp = threadIdx.x >> 5;
  const int warp_n = warp & 3;
  const int warp_m = warp >> 2;

  for (int k_base = 0; k_base < k; k_base += kAtomBlockK) {
    atom_copy_tile(shared_a, packed_a, m, k, m_base, k_base);
    atom_copy_tile(shared_b, packed_b, n, k, n_base, k_base);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    const uint8_t* warp_a =
        shared_a + warp_m * 64 * (kAtomBlockK / 2);
    const uint8_t* warp_b =
        shared_b + warp_n * 32 * (kAtomBlockK / 2);
    atom_load_a(a_fragment, warp_a, 0);
    atom_load_b(b_fragment, warp_b, 0);
    atom_mma(accumulator, a_fragment, b_fragment);
    if (k_base + 64 < k) {
      atom_load_a(a_fragment, warp_a, 1);
      atom_load_b(b_fragment, warp_b, 1);
      atom_mma(accumulator, a_fragment, b_fragment);
    }
    __syncthreads();
  }

  const int lane = threadIdx.x & 31;
  const int local_col_pair = (lane & 3) * 2;
  const int local_row = lane >> 2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int32_t* c = accumulator + (mi * 4 + ni) * 4;
      const int row0 = m_base + warp_m * 64 + mi * 16 + local_row;
      const int row1 = row0 + 8;
      const int col = n_base + warp_n * 32 + ni * 8 + local_col_pair;
      if (col < n) {
        if (row0 < m) {
          if (col < n) output[static_cast<int64_t>(row0) * n + col] = c[0];
          if (col + 1 < n) output[static_cast<int64_t>(row0) * n + col + 1] = c[1];
        }
        if (row1 < m) {
          if (col < n) output[static_cast<int64_t>(row1) * n + col] = c[2];
          if (col + 1 < n) output[static_cast<int64_t>(row1) * n + col + 1] = c[3];
        }
      }
    }
  }
}

void dispatch_atom(
    const uint8_t* packed_a, const uint8_t* packed_b, int32_t* output,
    int batch, int m, int n, int k, cudaStream_t stream) {
  const dim3 grid(
      (n + kAtomBlockN - 1) / kAtomBlockN,
      (m + kAtomBlockM - 1) / kAtomBlockM, batch);
  constexpr int shared_bytes =
      (kAtomBlockM + kAtomBlockN) * kAtomBlockK / 2;
  atom_s4_gemm_kernel<<<grid, kAtomThreads, shared_bytes, stream>>>(
      packed_a, packed_b, output, m, n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void qann_fp16_epilogue_kernel(
    const int32_t* __restrict__ accumulator,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias, const half* __restrict__ residual,
    half* __restrict__ output,
    int64_t elements, int n, float activation_scale) {
  for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    const int column = index % n;
    // Keep the same explicit FP32 operation boundaries as the P3 kernel.
    float value = __fmul_rn(
        __fmul_rn(__int2float_rn(accumulator[index]), activation_scale),
        weight_scale[column]);
    if (bias != nullptr) value = __fadd_rn(value, bias[column]);
    const half rounded = __float2half_rn(value);
    output[index] = residual == nullptr ? rounded : __hadd(rounded, residual[index]);
  }
}

__device__ __forceinline__ half half_mul_rn(half lhs, half rhs) {
  unsigned short result;
  asm volatile(
      "mul.rn.f16 %0, %1, %2;" : "=h"(result)
      : "h"(__half_as_ushort(lhs)), "h"(__half_as_ushort(rhs)));
  return __ushort_as_half(result);
}

__device__ __forceinline__ half half_add_rn(half lhs, half rhs) {
  unsigned short result;
  asm volatile(
      "add.rn.f16 %0, %1, %2;" : "=h"(result)
      : "h"(__half_as_ushort(lhs)), "h"(__half_as_ushort(rhs)));
  return __ushort_as_half(result);
}

__device__ __forceinline__ int quantize_fp16(
    half value, const half* thresholds, int threshold_count, int qmin) {
  int code = qmin;
#pragma unroll
  for (int index = 0; index < 15; ++index) {
    if (index < threshold_count) code += __hge(value, thresholds[index]);
  }
  return code;
}

__global__ void pack_fp16_kernel(
    const half* __restrict__ input, uint8_t* __restrict__ packed,
    const half* __restrict__ thresholds,
    const half* __restrict__ alpha, const half* __restrict__ beta,
    const half* __restrict__ gamma, int rows, int padded_rows,
    int features, int qmin, int qmax, int transform_mode) {
  const int packed_features = features / 2;
  const int64_t elements = static_cast<int64_t>(padded_rows) * packed_features;
  const int threshold_count = qmax - qmin;
  for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    const int row = index / packed_features;
    const int byte_column = index - static_cast<int64_t>(row) * packed_features;
    uint8_t result = 0;
    if (row < rows) {
      const int column = byte_column * 2;
      const int64_t offset = static_cast<int64_t>(row) * features + column;
      half x0 = input[offset];
      half x1 = input[offset + 1];
      if (transform_mode == 1) {
        x0 = half_mul_rn(
            __float2half_rn(fminf(1.0f, fmaxf(-1.0f,
                __half2float(half_add_rn(half_mul_rn(alpha[column], x0), beta[column]))))),
            gamma[0]);
        x1 = half_mul_rn(
            __float2half_rn(fminf(1.0f, fmaxf(-1.0f,
                __half2float(half_add_rn(half_mul_rn(alpha[column + 1], x1), beta[column + 1]))))),
            gamma[0]);
      } else if (transform_mode == 2) {
        x0 = __hlt(x0, __float2half(0.0f)) ? __float2half(0.0f) : x0;
        x1 = __hlt(x1, __float2half(0.0f)) ? __float2half(0.0f) : x1;
      }
      int code0 = max(qmin, min(qmax, quantize_fp16(x0, thresholds, threshold_count, qmin)));
      int code1 = max(qmin, min(qmax, quantize_fp16(x1, thresholds, threshold_count, qmin)));
      result = static_cast<uint8_t>((code0 & 15) | ((code1 & 15) << 4));
    }
    packed[index] = result;
  }
}

// P3-aligned external-GEMM tail.  The library GEMM must materialize INT32 C,
// but scale/bias/residual and the next layer's A4 producer still share one
// launch and never round-trip the FP16 output through global memory for pack.
__global__ void qann_fp16_pipeline_epilogue_kernel(
    const int32_t* __restrict__ accumulator,
    const float* __restrict__ weight_scale,
    const float* __restrict__ bias, const half* __restrict__ residual,
    half* __restrict__ output, uint8_t* __restrict__ next_packed,
    const half* __restrict__ thresholds,
    const half* __restrict__ alpha, const half* __restrict__ beta,
    const half* __restrict__ gamma, int rows, int padded_rows,
    int features, float activation_scale, int qmin, int qmax,
    int transform_mode) {
  const int packed_features = features / 2;
  const int64_t pairs = static_cast<int64_t>(padded_rows) * packed_features;
  const int threshold_count = qmax - qmin;
  for (int64_t pair = blockIdx.x * blockDim.x + threadIdx.x;
       pair < pairs; pair += blockDim.x * gridDim.x) {
    const int row = pair / packed_features;
    const int byte_column = pair - static_cast<int64_t>(row) * packed_features;
    uint8_t packed_value = 0;
    if (row < rows) {
      const int column = byte_column * 2;
      const int64_t offset = static_cast<int64_t>(row) * features + column;
      half values[2];
#pragma unroll
      for (int item = 0; item < 2; ++item) {
        const int col = column + item;
        const int64_t index = offset + item;
        float value = __fmul_rn(
            __fmul_rn(__int2float_rn(accumulator[index]), activation_scale),
            weight_scale[col]);
        if (bias != nullptr) value = __fadd_rn(value, bias[col]);
        half rounded = __float2half_rn(value);
        if (residual != nullptr) rounded = half_add_rn(rounded, residual[index]);
        output[index] = rounded;
        values[item] = rounded;
      }

      if (transform_mode == 1) {
        values[0] = half_mul_rn(
            __float2half_rn(fminf(1.0f, fmaxf(-1.0f,
                __half2float(half_add_rn(
                    half_mul_rn(alpha[column], values[0]), beta[column]))))),
            gamma[0]);
        values[1] = half_mul_rn(
            __float2half_rn(fminf(1.0f, fmaxf(-1.0f,
                __half2float(half_add_rn(
                    half_mul_rn(alpha[column + 1], values[1]),
                    beta[column + 1]))))),
            gamma[0]);
      } else if (transform_mode == 2) {
        const half zero = __float2half(0.0f);
        values[0] = __hlt(values[0], zero) ? zero : values[0];
        values[1] = __hlt(values[1], zero) ? zero : values[1];
      }
      const int code0 = max(
          qmin, min(qmax, quantize_fp16(
              values[0], thresholds, threshold_count, qmin)));
      const int code1 = max(
          qmin, min(qmax, quantize_fp16(
              values[1], thresholds, threshold_count, qmin)));
      packed_value = static_cast<uint8_t>(
          (code0 & 15) | ((code1 & 15) << 4));
    }
    next_packed[pair] = packed_value;
  }
}

__global__ void attention_qk_epilogue_kernel(
    const int32_t* __restrict__ qk,
    const int8_t* __restrict__ code_table,
    uint8_t* __restrict__ packed_attention) {
  constexpr int elements =
      kAttentionHeads * kAttentionRowsPadded * (kAttentionKPadded / 2);
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    const int byte_token = index % (kAttentionKPadded / 2);
    const int row_index = index / (kAttentionKPadded / 2);
    const int row = row_index % kAttentionRowsPadded;
    const int head = row_index / kAttentionRowsPadded;
    const int token0 = byte_token * 2;
    uint8_t packed = 0;
    if (row < kAttentionTokens && token0 < kAttentionTokens) {
      const int64_t base =
          (static_cast<int64_t>(head) * kAttentionRowsPadded + row) *
          kAttentionRowsPadded + token0;
      int dot0 = max(-kAttentionQKDotMax, min(kAttentionQKDotMax, qk[base]));
      int code0 = code_table[dot0 + kAttentionQKDotMax];
      int code1 = 0;
      if (token0 + 1 < kAttentionTokens) {
        int dot1 = max(-kAttentionQKDotMax, min(kAttentionQKDotMax, qk[base + 1]));
        code1 = code_table[dot1 + kAttentionQKDotMax];
      }
      packed = static_cast<uint8_t>((code0 & 15) | ((code1 & 15) << 4));
    }
    packed_attention[index] = packed;
  }
}

__global__ void attention_pack_qkv_kernel(
    const half* __restrict__ qkv, const half* __restrict__ q_thresholds,
    const half* __restrict__ k_thresholds,
    const half* __restrict__ v_thresholds,
    uint8_t* __restrict__ packed_q, uint8_t* __restrict__ packed_k,
    uint8_t* __restrict__ packed_v) {
  constexpr int qk_bytes_per_head =
      kAttentionRowsPadded * kAttentionDim / 2;
  constexpr int v_bytes_per_head =
      kAttentionDim * kAttentionKPadded / 2;
  constexpr int qk_elements = kAttentionHeads * qk_bytes_per_head;
  constexpr int v_elements = kAttentionHeads * v_bytes_per_head;
  constexpr int total = 2 * qk_elements + v_elements;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < total; index += blockDim.x * gridDim.x) {
    if (index < 2 * qk_elements) {
      const bool is_k = index >= qk_elements;
      const int local = is_k ? index - qk_elements : index;
      const int head = local / qk_bytes_per_head;
      const int in_head = local - head * qk_bytes_per_head;
      const int token = in_head / (kAttentionDim / 2);
      const int byte_dim = in_head % (kAttentionDim / 2);
      uint8_t result = 0;
      if (token < kAttentionTokens) {
        const int dimension = byte_dim * 2;
        const int plane = is_k ? 1 : 0;
        const int64_t base =
            static_cast<int64_t>(token) * 3 * kAttentionChannels +
            (plane * kAttentionHeads + head) * kAttentionDim + dimension;
        const half* thresholds = is_k ? k_thresholds : q_thresholds;
        int code0 = max(-2, min(2, quantize_fp16(qkv[base], thresholds, 4, -2)));
        int code1 = max(-2, min(2, quantize_fp16(qkv[base + 1], thresholds, 4, -2)));
        result = static_cast<uint8_t>((code0 & 15) | ((code1 & 15) << 4));
      }
      (is_k ? packed_k : packed_q)[local] = result;
    } else {
      const int local = index - 2 * qk_elements;
      const int head = local / v_bytes_per_head;
      const int in_head = local - head * v_bytes_per_head;
      const int dimension = in_head / (kAttentionKPadded / 2);
      const int token0 = (in_head % (kAttentionKPadded / 2)) * 2;
      uint8_t result = 0;
      if (token0 < kAttentionTokens) {
        const int64_t base0 =
            static_cast<int64_t>(token0) * 3 * kAttentionChannels +
            (2 * kAttentionHeads + head) * kAttentionDim + dimension;
        int code0 = max(-2, min(2, quantize_fp16(qkv[base0], v_thresholds, 4, -2)));
        int code1 = 0;
        if (token0 + 1 < kAttentionTokens) {
          const int64_t base1 =
              static_cast<int64_t>(token0 + 1) * 3 * kAttentionChannels +
              (2 * kAttentionHeads + head) * kAttentionDim + dimension;
          code1 = max(-2, min(2, quantize_fp16(qkv[base1], v_thresholds, 4, -2)));
        }
        result = static_cast<uint8_t>((code0 & 15) | ((code1 & 15) << 4));
      }
      packed_v[local] = result;
    }
  }
}

__global__ void attention_av_epilogue_kernel(
    const int32_t* __restrict__ av, const half* __restrict__ value_table,
    const int8_t* __restrict__ code_table, half* __restrict__ output,
    uint8_t* __restrict__ projection_packed, bool write_projection_packed) {
  constexpr int elements = kAttentionHeads * kAttentionTokens * kAttentionDim;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x;
       index < elements; index += blockDim.x * gridDim.x) {
    const int feature = index % kAttentionDim;
    const int row_index = index / kAttentionDim;
    const int row = row_index % kAttentionTokens;
    const int head = row_index / kAttentionTokens;
    const int64_t av_index =
        (static_cast<int64_t>(head) * kAttentionRowsPadded + row) *
        kAttentionDim + feature;
    const int dot = max(-kAttentionAVDotMax, min(kAttentionAVDotMax, av[av_index]));
    const int table_index = dot + kAttentionAVDotMax;
    const int channel = head * kAttentionDim + feature;
    output[static_cast<int64_t>(row) * kAttentionChannels + channel] =
        value_table[table_index];
    if (write_projection_packed && (channel & 1) == 0) {
      const int dot1 = max(
          -kAttentionAVDotMax,
          min(kAttentionAVDotMax, av[av_index + 1]));
      const int code0 = code_table[table_index];
      const int code1 = code_table[dot1 + kAttentionAVDotMax];
      projection_packed[
          static_cast<int64_t>(row) * (kAttentionChannels / 2) + channel / 2] =
          static_cast<uint8_t>((code0 & 15) | ((code1 & 15) << 4));
    }
  }
}

void launch_backend(
    const uint8_t* packed_a, const uint8_t* packed_b, int32_t* output,
    int backend, int batch, int m, int n, int k, cudaStream_t stream) {
  if (backend == kBackendCutlass) {
    dispatch_cutlass(packed_a, packed_b, output, batch, m, n, k, stream);
  } else if (backend == kBackendAtom) {
    dispatch_atom(packed_a, packed_b, output, batch, m, n, k, stream);
  } else {
    TORCH_CHECK(false, "unknown P4 W4A4 backend: ", backend);
  }
}

struct Shape {
  int batch;
  int m;
  int n;
  int k;
};

Shape validate_gemm(
    const torch::Tensor& packed_a, const torch::Tensor& packed_b,
    const torch::Tensor& output) {
  check_packed_matrix(packed_a, "packed_a");
  check_packed_matrix(packed_b, "packed_b");
  TORCH_CHECK(packed_a.dim() == packed_b.dim(), "A and B rank mismatch");
  const int batch = packed_a.dim() == 3 ? packed_a.size(0) : 1;
  TORCH_CHECK(
      packed_b.dim() == 2 || packed_b.size(0) == batch,
      "A and B batch mismatch");
  const int m = packed_a.size(-2);
  const int n = packed_b.size(-2);
  const int k = packed_a.size(-1) * 2;
  TORCH_CHECK(packed_b.size(-1) * 2 == k, "A and B K mismatch");
  TORCH_CHECK(k % 32 == 0, "P4 W4A4 K must be a multiple of 32");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous(), "output must be contiguous CUDA");
  TORCH_CHECK(output.scalar_type() == torch::kInt32, "output must be INT32");
  TORCH_CHECK(output.numel() == static_cast<int64_t>(batch) * m * n,
              "output shape mismatch");
  TORCH_CHECK(packed_a.device() == packed_b.device() && packed_a.device() == output.device(),
              "all tensors must share a device");
  return {batch, m, n, k};
}

}  // namespace

void p4_w4a4_gemm_out_cuda(
    torch::Tensor packed_a, torch::Tensor packed_b, torch::Tensor output,
    int64_t backend) {
  const Shape shape = validate_gemm(packed_a, packed_b, output);
  const c10::cuda::CUDAGuard guard(packed_a.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_backend(
      packed_a.data_ptr<uint8_t>(), packed_b.data_ptr<uint8_t>(),
      output.data_ptr<int32_t>(), static_cast<int>(backend), shape.batch,
      shape.m, shape.n, shape.k, stream);
}

void p4_w4a4_linear_out_cuda(
    torch::Tensor packed_a, torch::Tensor packed_b,
    torch::Tensor weight_scale, c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual, torch::Tensor accumulator,
    torch::Tensor output,
    double activation_scale, int64_t backend) {
  const Shape shape = validate_gemm(packed_a, packed_b, accumulator);
  TORCH_CHECK(shape.batch == 1, "linear_out expects an unbatched GEMM");
  TORCH_CHECK(weight_scale.is_cuda() && weight_scale.is_contiguous(),
              "weight_scale must be contiguous CUDA");
  TORCH_CHECK(weight_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.numel() == shape.n,
              "weight_scale must be FP32 [N]");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kFloat16 &&
                  output.numel() % shape.n == 0 &&
                  output.numel() <= static_cast<int64_t>(shape.m) * shape.n,
              "output must be contiguous FP16 [rows<=M,N]");
  const float* bias_pointer = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kFloat32 &&
                    bias->numel() == shape.n,
                "bias must be FP32 [N]");
    bias_pointer = bias->data_ptr<float>();
  }
  const half* residual_pointer = nullptr;
  if (residual.has_value()) {
    TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                    residual->scalar_type() == torch::kFloat16 &&
                    residual->numel() == output.numel(),
                "residual must match output FP16 storage");
    residual_pointer = reinterpret_cast<const half*>(
        residual->data_ptr<at::Half>());
  }
  const c10::cuda::CUDAGuard guard(packed_a.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_backend(
      packed_a.data_ptr<uint8_t>(), packed_b.data_ptr<uint8_t>(),
      accumulator.data_ptr<int32_t>(), static_cast<int>(backend), 1,
      shape.m, shape.n, shape.k, stream);
  const int64_t elements = output.numel();
  const int threads = 256;
  const int blocks = std::min<int64_t>((elements + threads - 1) / threads, 4096);
  qann_fp16_epilogue_kernel<<<blocks, threads, 0, stream>>>(
      accumulator.data_ptr<int32_t>(), weight_scale.data_ptr<float>(),
      bias_pointer, residual_pointer,
      reinterpret_cast<half*>(output.data_ptr<at::Half>()),
      elements, shape.n, static_cast<float>(activation_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void p4_w4a4_epilogue_out_fp16_cuda(
    torch::Tensor accumulator, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual, torch::Tensor output,
    double activation_scale) {
  TORCH_CHECK(accumulator.is_cuda() && accumulator.is_contiguous() &&
                  accumulator.scalar_type() == torch::kInt32 &&
                  accumulator.dim() == 2,
              "accumulator must be contiguous CUDA INT32 [M,N]");
  const int n = accumulator.size(1);
  TORCH_CHECK(weight_scale.is_cuda() && weight_scale.is_contiguous() &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.numel() == n,
              "weight_scale must be FP32 [N]");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kFloat16 &&
                  output.numel() % n == 0 &&
                  output.numel() <= accumulator.numel(),
              "output must be FP16 [rows<=M,N]");
  const float* bias_pointer = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kFloat32 &&
                    bias->numel() == n,
                "bias must be FP32 [N]");
    bias_pointer = bias->data_ptr<float>();
  }
  const half* residual_pointer = nullptr;
  if (residual.has_value()) {
    TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                    residual->scalar_type() == torch::kFloat16 &&
                    residual->numel() == output.numel(),
                "residual must match output");
    residual_pointer = reinterpret_cast<const half*>(
        residual->data_ptr<at::Half>());
  }
  const c10::cuda::CUDAGuard guard(accumulator.device());
  const int threads = 256;
  const int64_t elements = output.numel();
  const int blocks = std::min<int64_t>((elements + threads - 1) / threads, 4096);
  qann_fp16_epilogue_kernel<<<blocks, threads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      accumulator.data_ptr<int32_t>(), weight_scale.data_ptr<float>(),
      bias_pointer, residual_pointer,
      reinterpret_cast<half*>(output.data_ptr<at::Half>()),
      elements, n, static_cast<float>(activation_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void p4_w4a4_pipeline_epilogue_out_fp16_cuda(
    torch::Tensor accumulator, torch::Tensor weight_scale,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> residual, torch::Tensor output,
    torch::Tensor next_packed, torch::Tensor quant_thresholds,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    double activation_scale, int64_t qmin, int64_t qmax,
    int64_t transform_mode) {
  TORCH_CHECK(accumulator.is_cuda() && accumulator.is_contiguous() &&
                  accumulator.scalar_type() == torch::kInt32 &&
                  accumulator.dim() == 2,
              "accumulator must be contiguous CUDA INT32 [M,N]");
  const int padded_rows = accumulator.size(0);
  const int features = accumulator.size(1);
  TORCH_CHECK(features % 2 == 0, "output width must be even");
  TORCH_CHECK(weight_scale.is_cuda() && weight_scale.is_contiguous() &&
                  weight_scale.scalar_type() == torch::kFloat32 &&
                  weight_scale.numel() == features,
              "weight_scale must be FP32 [N]");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kFloat16 &&
                  output.numel() % features == 0 &&
                  output.numel() <= accumulator.numel(),
              "output must be contiguous FP16 [rows<=M,N]");
  const int rows = output.numel() / features;
  TORCH_CHECK(next_packed.is_cuda() && next_packed.is_contiguous() &&
                  next_packed.scalar_type() == torch::kUInt8 &&
                  next_packed.numel() ==
                      static_cast<int64_t>(padded_rows) * features / 2,
              "next_packed must be uint8 [padded_rows,N/2]");
  TORCH_CHECK(quant_thresholds.is_cuda() &&
                  quant_thresholds.is_contiguous() &&
                  quant_thresholds.scalar_type() == torch::kFloat16 &&
                  quant_thresholds.numel() == qmax - qmin,
              "invalid FP16 quantization thresholds");
  TORCH_CHECK(transform_mode >= 0 && transform_mode <= 2,
              "transform_mode must be 0, 1, or 2");
  const float* bias_pointer = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous() &&
                    bias->scalar_type() == torch::kFloat32 &&
                    bias->numel() == features,
                "bias must be FP32 [N]");
    bias_pointer = bias->data_ptr<float>();
  }
  const half* residual_pointer = nullptr;
  if (residual.has_value()) {
    TORCH_CHECK(residual->is_cuda() && residual->is_contiguous() &&
                    residual->scalar_type() == torch::kFloat16 &&
                    residual->numel() == output.numel(),
                "residual must match output");
    residual_pointer = reinterpret_cast<const half*>(
        residual->data_ptr<at::Half>());
  }
  const half* alpha = nullptr;
  const half* beta = nullptr;
  const half* gamma = nullptr;
  if (transform_mode == 1) {
    TORCH_CHECK(dyht_alpha.has_value() && dyht_beta.has_value() &&
                    dyht_gamma.has_value(),
                "DyHT transform requires alpha/beta/gamma");
    TORCH_CHECK(dyht_alpha->is_cuda() && dyht_alpha->is_contiguous() &&
                    dyht_alpha->scalar_type() == torch::kFloat16 &&
                    dyht_alpha->numel() == features &&
                    dyht_beta->is_cuda() && dyht_beta->is_contiguous() &&
                    dyht_beta->scalar_type() == torch::kFloat16 &&
                    dyht_beta->numel() == features &&
                    dyht_gamma->is_cuda() && dyht_gamma->is_contiguous() &&
                    dyht_gamma->scalar_type() == torch::kFloat16 &&
                    dyht_gamma->numel() == 1,
                "invalid FP16 DyHT parameters");
    alpha = reinterpret_cast<const half*>(
        dyht_alpha->data_ptr<at::Half>());
    beta = reinterpret_cast<const half*>(dyht_beta->data_ptr<at::Half>());
    gamma = reinterpret_cast<const half*>(dyht_gamma->data_ptr<at::Half>());
  }
  TORCH_CHECK(accumulator.device() == weight_scale.device() &&
                  accumulator.device() == output.device() &&
                  accumulator.device() == next_packed.device() &&
                  accumulator.device() == quant_thresholds.device(),
              "all tensors must share a device");
  const c10::cuda::CUDAGuard guard(accumulator.device());
  const int threads = 256;
  const int64_t pairs = next_packed.numel();
  const int blocks = std::min<int64_t>((pairs + threads - 1) / threads, 4096);
  qann_fp16_pipeline_epilogue_kernel<<<
      blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      accumulator.data_ptr<int32_t>(), weight_scale.data_ptr<float>(),
      bias_pointer, residual_pointer,
      reinterpret_cast<half*>(output.data_ptr<at::Half>()),
      next_packed.data_ptr<uint8_t>(),
      reinterpret_cast<const half*>(
          quant_thresholds.data_ptr<at::Half>()),
      alpha, beta, gamma, rows, padded_rows, features,
      static_cast<float>(activation_scale), static_cast<int>(qmin),
      static_cast<int>(qmax), static_cast<int>(transform_mode));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void p4_w4a4_pack_out_fp16_cuda(
    torch::Tensor input, torch::Tensor packed,
    torch::Tensor quant_thresholds,
    c10::optional<torch::Tensor> dyht_alpha,
    c10::optional<torch::Tensor> dyht_beta,
    c10::optional<torch::Tensor> dyht_gamma,
    int64_t qmin, int64_t qmax, int64_t transform_mode) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                  input.scalar_type() == torch::kFloat16 && input.dim() >= 2,
              "input must be contiguous CUDA FP16");
  TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() &&
                  packed.scalar_type() == torch::kUInt8,
              "packed must be contiguous CUDA uint8");
  TORCH_CHECK(quant_thresholds.is_cuda() && quant_thresholds.is_contiguous() &&
                  quant_thresholds.scalar_type() == torch::kFloat16 &&
                  quant_thresholds.numel() == qmax - qmin,
              "invalid FP16 quantization thresholds");
  const int features = input.size(-1);
  const int rows = input.numel() / features;
  TORCH_CHECK(features % 2 == 0 && packed.numel() % (features / 2) == 0,
              "invalid packed activation shape");
  const int padded_rows = packed.numel() / (features / 2);
  TORCH_CHECK(padded_rows >= rows, "packed storage is too small");
  const half* alpha = nullptr;
  const half* beta = nullptr;
  const half* gamma = nullptr;
  if (transform_mode == 1) {
    TORCH_CHECK(dyht_alpha.has_value() && dyht_beta.has_value() && dyht_gamma.has_value(),
                "DyHT transform requires alpha/beta/gamma");
    alpha = reinterpret_cast<const half*>(dyht_alpha->data_ptr<at::Half>());
    beta = reinterpret_cast<const half*>(dyht_beta->data_ptr<at::Half>());
    gamma = reinterpret_cast<const half*>(dyht_gamma->data_ptr<at::Half>());
  }
  const c10::cuda::CUDAGuard guard(input.device());
  const int64_t elements = packed.numel();
  const int threads = 256;
  const int blocks = std::min<int64_t>((elements + threads - 1) / threads, 4096);
  pack_fp16_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
      packed.data_ptr<uint8_t>(),
      reinterpret_cast<const half*>(quant_thresholds.data_ptr<at::Half>()),
      alpha, beta, gamma, rows, padded_rows, features,
      static_cast<int>(qmin), static_cast<int>(qmax),
      static_cast<int>(transform_mode));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void p4_w4a4_attention_qk_epilogue_cuda(
    torch::Tensor qk_accumulator, torch::Tensor attention_code_table,
    torch::Tensor packed_attention) {
  TORCH_CHECK(qk_accumulator.is_cuda() && qk_accumulator.is_contiguous() &&
                  qk_accumulator.scalar_type() == torch::kInt32 &&
                  qk_accumulator.numel() ==
                      kAttentionHeads * kAttentionRowsPadded * kAttentionRowsPadded,
              "qk_accumulator must be INT32 [12,200,200]");
  TORCH_CHECK(attention_code_table.scalar_type() == torch::kInt8 &&
                  attention_code_table.numel() == 2 * kAttentionQKDotMax + 1,
              "invalid attention code table");
  TORCH_CHECK(packed_attention.is_cuda() && packed_attention.is_contiguous() &&
                  packed_attention.scalar_type() == torch::kUInt8 &&
                  packed_attention.numel() ==
                      kAttentionHeads * kAttentionRowsPadded * kAttentionKPadded / 2,
              "packed_attention must be uint8 [12,200,112]");
  const int threads = 256;
  const int elements = packed_attention.numel();
  attention_qk_epilogue_kernel<<<(elements + threads - 1) / threads, threads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      qk_accumulator.data_ptr<int32_t>(), attention_code_table.data_ptr<int8_t>(),
      packed_attention.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void p4_w4a4_attention_pack_qkv_cuda(
    torch::Tensor qkv, torch::Tensor q_thresholds,
    torch::Tensor k_thresholds, torch::Tensor v_thresholds,
    torch::Tensor packed_q, torch::Tensor packed_k,
    torch::Tensor packed_v) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() &&
                  qkv.scalar_type() == torch::kFloat16 &&
                  qkv.numel() == kAttentionTokens * 3 * kAttentionChannels,
              "qkv must be contiguous FP16 [1,197,2304]");
  for (const auto* tensor : {&q_thresholds, &k_thresholds, &v_thresholds}) {
    TORCH_CHECK(tensor->is_cuda() && tensor->is_contiguous() &&
                    tensor->scalar_type() == torch::kFloat16 &&
                    tensor->numel() == 4,
                "Q/K/V thresholds must be CUDA FP16 [4]");
  }
  TORCH_CHECK(packed_q.numel() == kAttentionHeads * kAttentionRowsPadded * kAttentionDim / 2 &&
                  packed_k.numel() == packed_q.numel() &&
                  packed_v.numel() == kAttentionHeads * kAttentionDim * kAttentionKPadded / 2,
              "invalid packed Q/K/V workspace");
  constexpr int qk_elements =
      kAttentionHeads * kAttentionRowsPadded * kAttentionDim / 2;
  constexpr int v_elements =
      kAttentionHeads * kAttentionDim * kAttentionKPadded / 2;
  constexpr int total = 2 * qk_elements + v_elements;
  const int threads = 256;
  attention_pack_qkv_kernel<<<(total + threads - 1) / threads, threads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(qkv.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(q_thresholds.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(k_thresholds.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(v_thresholds.data_ptr<at::Half>()),
      packed_q.data_ptr<uint8_t>(), packed_k.data_ptr<uint8_t>(),
      packed_v.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void p4_w4a4_attention_av_epilogue_cuda(
    torch::Tensor av_accumulator, torch::Tensor av_value_table,
    torch::Tensor av_code_table, torch::Tensor output,
    torch::Tensor projection_packed, bool write_projection_packed) {
  TORCH_CHECK(av_accumulator.is_cuda() && av_accumulator.is_contiguous() &&
                  av_accumulator.scalar_type() == torch::kInt32 &&
                  av_accumulator.numel() ==
                      kAttentionHeads * kAttentionRowsPadded * kAttentionDim,
              "av_accumulator must be INT32 [12,200,64]");
  TORCH_CHECK(av_value_table.scalar_type() == torch::kFloat16 &&
                  av_value_table.numel() == 2 * kAttentionAVDotMax + 1,
              "invalid AV value table");
  TORCH_CHECK(av_code_table.scalar_type() == torch::kInt8 &&
                  av_code_table.numel() == 2 * kAttentionAVDotMax + 1,
              "invalid AV code table");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.scalar_type() == torch::kFloat16 &&
                  output.numel() == kAttentionTokens * kAttentionChannels,
              "output must be FP16 [1,197,768]");
  TORCH_CHECK(projection_packed.is_cuda() && projection_packed.is_contiguous() &&
                  projection_packed.scalar_type() == torch::kUInt8 &&
                  projection_packed.numel() >=
                      kAttentionRowsPadded * kAttentionChannels / 2,
              "projection_packed storage is invalid");
  constexpr int elements = kAttentionHeads * kAttentionTokens * kAttentionDim;
  const int threads = 256;
  attention_av_epilogue_kernel<<<(elements + threads - 1) / threads, threads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      av_accumulator.data_ptr<int32_t>(),
      reinterpret_cast<const half*>(av_value_table.data_ptr<at::Half>()),
      av_code_table.data_ptr<int8_t>(),
      reinterpret_cast<half*>(output.data_ptr<at::Half>()),
      projection_packed.data_ptr<uint8_t>(), write_projection_packed);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
