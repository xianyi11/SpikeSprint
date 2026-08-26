#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

void fused_margin_decision_cuda(
    torch::Tensor logits, torch::Tensor margins, torch::Tensor top_indices,
    torch::Tensor thresholds, torch::Tensor min_timestep,
    torch::Tensor max_timestep, torch::Tensor exit_timestep,
    torch::Tensor launch_error, torch::Tensor next_graph_handles,
    int64_t timestep);

void fused_accumulate_margin_decision_cuda(
    torch::Tensor delta_logits, torch::Tensor previous_logits,
    torch::Tensor cumulative_logits, torch::Tensor margins,
    torch::Tensor top_indices, torch::Tensor thresholds,
    torch::Tensor min_timestep, torch::Tensor max_timestep,
    torch::Tensor exit_timestep, torch::Tensor launch_error,
    torch::Tensor next_graph_handles, int64_t timestep,
    bool initialize_logits);

void fused_head_gemv_accumulate_cuda(
    torch::Tensor input, torch::Tensor weight,
    c10::optional<torch::Tensor> bias, torch::Tensor previous_logits,
    torch::Tensor cumulative_logits, bool initialize_logits);

namespace {

using c10::cuda::CaptureId_t;
using c10::cuda::MempoolId_t;

CaptureId_t next_capture_sequence_id() {
  static std::atomic<CaptureId_t> sequence{1000000};
  return sequence++;
}

const char* node_type_name(cudaGraphNodeType type) {
  switch (type) {
    case cudaGraphNodeTypeKernel:
      return "kernel";
    case cudaGraphNodeTypeMemcpy:
      return "memcpy";
    case cudaGraphNodeTypeMemset:
      return "memset";
    case cudaGraphNodeTypeGraph:
      return "child_graph";
    case cudaGraphNodeTypeHost:
      return "host";
    case cudaGraphNodeTypeEmpty:
      return "empty";
    case cudaGraphNodeTypeWaitEvent:
      return "wait_event";
    case cudaGraphNodeTypeEventRecord:
      return "event_record";
    case cudaGraphNodeTypeExtSemaphoreSignal:
      return "external_semaphore_signal";
    case cudaGraphNodeTypeExtSemaphoreWait:
      return "external_semaphore_wait";
    case cudaGraphNodeTypeMemAlloc:
      return "mem_alloc";
    case cudaGraphNodeTypeMemFree:
      return "mem_free";
    default:
      return "other";
  }
}

bool device_launch_node_type(cudaGraphNodeType type) {
  return type == cudaGraphNodeTypeKernel || type == cudaGraphNodeTypeMemcpy ||
      type == cudaGraphNodeTypeMemset || type == cudaGraphNodeTypeGraph;
}

class DeviceLaunchGraph {
 public:
  DeviceLaunchGraph()
      : capture_stream_(at::cuda::getCurrentCUDAStream()),
        capture_dev_(c10::cuda::current_device()) {}

  ~DeviceLaunchGraph() {
    reset_noexcept();
  }

  void capture_begin(
      uint64_t pool_first, uint64_t pool_second,
      const std::string& capture_error_mode) {
    TORCH_CHECK(
        graph_ == nullptr && graph_exec_ == nullptr && !capture_active_,
        "DeviceLaunchGraph instances can capture exactly one graph");
    TORCH_CHECK(
        !(pool_first && pool_second),
        "a CUDA graph pool handle may set only one component");

    cudaStreamCaptureMode mode;
    if (capture_error_mode == "global") {
      mode = cudaStreamCaptureModeGlobal;
    } else if (capture_error_mode == "thread_local") {
      mode = cudaStreamCaptureModeThreadLocal;
    } else if (capture_error_mode == "relaxed") {
      mode = cudaStreamCaptureModeRelaxed;
    } else {
      TORCH_CHECK(
          false, "capture_error_mode must be global, thread_local, or relaxed");
    }

    capture_stream_ = at::cuda::getCurrentCUDAStream();
    capture_dev_ = c10::cuda::current_device();
    TORCH_CHECK(
        capture_stream_ != at::cuda::getDefaultCUDAStream(),
        "device-tail graphs must be captured on a non-default stream");

    const auto sequence = next_capture_sequence_id();
    mempool_id_ =
        (pool_first || pool_second)
        ? MempoolId_t{pool_first, pool_second}
        : MempoolId_t{sequence, 0};
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        capture_dev_, mempool_id_, [this](cudaStream_t stream) {
          cudaStreamCaptureStatus status;
          CaptureId_t stream_capture_id;
          AT_CUDA_CHECK(cudaStreamGetCaptureInfo(
              stream, &status, &stream_capture_id));
          return status == cudaStreamCaptureStatusActive &&
              stream_capture_id == capture_id_;
        });
    allocator_capture_active_ = true;

    AT_CUDA_CHECK(cudaStreamBeginCapture(capture_stream_, mode));
    capture_active_ = true;
    cudaStreamCaptureStatus status;
    AT_CUDA_CHECK(
        cudaStreamGetCaptureInfo(capture_stream_, &status, &capture_id_));
    TORCH_INTERNAL_ASSERT(status == cudaStreamCaptureStatusActive);
  }

  void capture_end() {
    TORCH_CHECK(capture_active_, "capture_end called without capture_begin");
    TORCH_CHECK(
        at::cuda::getCurrentCUDAStream() == capture_stream_,
        "capture must end on the stream where it began");

    const cudaError_t capture_status =
        cudaStreamEndCapture(capture_stream_, &graph_);
    capture_active_ = false;
    if (allocator_capture_active_) {
      c10::cuda::CUDACachingAllocator::endAllocateToPool(
          capture_dev_, mempool_id_);
      allocator_capture_active_ = false;
    }
    AT_CUDA_CHECK(capture_status);
    TORCH_CHECK(graph_ != nullptr, "CUDA returned an empty graph handle");
    pool_owned_ = true;

    size_t count = 0;
    AT_CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &count));
    TORCH_CHECK(count > 0, "cannot instantiate an empty device graph");
    std::vector<cudaGraphNode_t> nodes(count);
    AT_CUDA_CHECK(cudaGraphGetNodes(graph_, nodes.data(), &count));
    node_types_.reserve(count);
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type;
      AT_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
      node_types_.emplace_back(node_type_name(type));
      TORCH_CHECK(
          device_launch_node_type(type),
          "device-tail graph contains unsupported node type ",
          node_type_name(type));
    }

    AT_CUDA_CHECK(cudaGraphInstantiateWithFlags(
        &graph_exec_, graph_, cudaGraphInstantiateFlagDeviceLaunch));
    AT_CUDA_CHECK(cudaGraphDestroy(graph_));
    graph_ = nullptr;
  }

  void upload() {
    TORCH_CHECK(graph_exec_ != nullptr, "upload called before capture_end");
    c10::cuda::CUDAGuard device_guard(capture_dev_);
    AT_CUDA_CHECK(
        cudaGraphUpload(graph_exec_, at::cuda::getCurrentCUDAStream()));
  }

  void replay() {
    TORCH_CHECK(graph_exec_ != nullptr, "replay called before capture_end");
    c10::cuda::CUDAGuard device_guard(capture_dev_);
    AT_CUDA_CHECK(
        cudaGraphLaunch(graph_exec_, at::cuda::getCurrentCUDAStream()));
  }

  void replay_copy_synchronize(
      torch::Tensor exit_timestep, torch::Tensor host_exit_timestep,
      torch::Tensor margins, torch::Tensor host_margins,
      torch::Tensor launch_error, torch::Tensor host_launch_error) {
    TORCH_CHECK(graph_exec_ != nullptr, "replay called before capture_end");
    TORCH_CHECK(
        exit_timestep.is_cuda() && launch_error.is_cuda() &&
            margins.is_cuda(),
        "device result tensors must be CUDA tensors");
    TORCH_CHECK(
        !host_exit_timestep.is_cuda() && !host_launch_error.is_cuda() &&
            !host_margins.is_cuda(),
        "host result tensors must be CPU tensors");
    TORCH_CHECK(
        host_exit_timestep.is_pinned() && host_launch_error.is_pinned() &&
            host_margins.is_pinned(),
        "host result tensors must use pinned memory");
    TORCH_CHECK(
        exit_timestep.numel() == 1 && host_exit_timestep.numel() == 1 &&
            launch_error.numel() == 1 && host_launch_error.numel() == 1,
        "exit and error tensors must contain one scalar");
    TORCH_CHECK(
        margins.nbytes() == host_margins.nbytes(),
        "device and host margin buffers must have equal byte sizes");
    TORCH_CHECK(
        exit_timestep.scalar_type() == torch::kInt32 &&
            host_exit_timestep.scalar_type() == torch::kInt32 &&
            launch_error.scalar_type() == torch::kInt32 &&
            host_launch_error.scalar_type() == torch::kInt32,
        "exit and error tensors must be int32");

    c10::cuda::CUDAGuard device_guard(capture_dev_);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    AT_CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream));
    const auto* device_exit =
        static_cast<const int32_t*>(exit_timestep.data_ptr());
    const auto* device_error =
        static_cast<const int32_t*>(launch_error.data_ptr());
    auto* host_exit =
        static_cast<int32_t*>(host_exit_timestep.data_ptr());
    auto* host_error =
        static_cast<int32_t*>(host_launch_error.data_ptr());
    if (device_error == device_exit + 1 && host_error == host_exit + 1) {
      AT_CUDA_CHECK(cudaMemcpyAsync(
          host_exit, device_exit, 2 * sizeof(int32_t),
          cudaMemcpyDeviceToHost, stream));
    } else {
      AT_CUDA_CHECK(cudaMemcpyAsync(
          host_exit, device_exit, sizeof(int32_t),
          cudaMemcpyDeviceToHost, stream));
      AT_CUDA_CHECK(cudaMemcpyAsync(
          host_error, device_error, sizeof(int32_t),
          cudaMemcpyDeviceToHost, stream));
    }
    AT_CUDA_CHECK(cudaMemcpyAsync(
        host_margins.data_ptr(), margins.data_ptr(), margins.nbytes(),
        cudaMemcpyDeviceToHost, stream));
    AT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  uint64_t exec_handle() const {
    TORCH_CHECK(graph_exec_ != nullptr, "exec_handle called before capture_end");
    return reinterpret_cast<uint64_t>(graph_exec_);
  }

  std::vector<std::string> node_types() const {
    return node_types_;
  }

  void reset() {
    TORCH_CHECK(!capture_active_, "cannot reset during graph capture");
    if (graph_ != nullptr) {
      AT_CUDA_CHECK(cudaGraphDestroy(graph_));
      graph_ = nullptr;
    }
    if (graph_exec_ != nullptr) {
      AT_CUDA_CHECK(cudaGraphExecDestroy(graph_exec_));
      graph_exec_ = nullptr;
    }
    if (pool_owned_) {
      c10::cuda::CUDACachingAllocator::releasePool(
          capture_dev_, mempool_id_);
      pool_owned_ = false;
    }
  }

 private:
  void reset_noexcept() noexcept {
    if (capture_active_) {
      cudaStreamEndCapture(capture_stream_, &graph_);
      capture_active_ = false;
    }
    if (allocator_capture_active_) {
      try {
        c10::cuda::CUDACachingAllocator::endAllocateToPool(
            capture_dev_, mempool_id_);
      } catch (...) {
      }
      allocator_capture_active_ = false;
    }
    if (graph_ != nullptr) {
      cudaGraphDestroy(graph_);
      graph_ = nullptr;
    }
    if (graph_exec_ != nullptr) {
      cudaGraphExecDestroy(graph_exec_);
      graph_exec_ = nullptr;
    }
    if (pool_owned_) {
      try {
        c10::cuda::CUDACachingAllocator::releasePool(
            capture_dev_, mempool_id_);
      } catch (...) {
      }
      pool_owned_ = false;
    }
  }

  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
  at::cuda::CUDAStream capture_stream_;
  int capture_dev_ = -1;
  CaptureId_t capture_id_ = -1;
  MempoolId_t mempool_id_{0, 0};
  bool capture_active_ = false;
  bool allocator_capture_active_ = false;
  bool pool_owned_ = false;
  std::vector<std::string> node_types_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<DeviceLaunchGraph, std::shared_ptr<DeviceLaunchGraph>>(
      module, "DeviceLaunchGraph")
      .def(pybind11::init<>())
      .def(
          "capture_begin", &DeviceLaunchGraph::capture_begin,
          pybind11::arg("pool_first") = 0,
          pybind11::arg("pool_second") = 0,
          pybind11::arg("capture_error_mode") = "global",
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def(
          "capture_end", &DeviceLaunchGraph::capture_end,
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def(
          "upload", &DeviceLaunchGraph::upload,
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def(
          "replay", &DeviceLaunchGraph::replay,
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def(
          "replay_copy_synchronize",
          &DeviceLaunchGraph::replay_copy_synchronize,
          pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("exec_handle", &DeviceLaunchGraph::exec_handle)
      .def("node_types", &DeviceLaunchGraph::node_types)
      .def(
          "reset", &DeviceLaunchGraph::reset,
          pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "fused_margin_decision_", &fused_margin_decision_cuda,
      "Fused top-2 margin decision and optional device graph tail launch");
  module.def(
      "fused_accumulate_margin_decision_",
      &fused_accumulate_margin_decision_cuda,
      "Fused FP16 logit accumulation, top-2 decision, and tail launch");
  module.def(
      "fused_head_gemv_accumulate_", &fused_head_gemv_accumulate_cuda,
      "Experimental S7.3 FP16 head GEMV plus cumulative-logit output");
}
