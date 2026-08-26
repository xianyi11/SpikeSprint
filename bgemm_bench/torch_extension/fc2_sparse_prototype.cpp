#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> build_fc2_event_index_cuda(torch::Tensor codes);
torch::Tensor fc2_event_linear_cuda(torch::Tensor indices,
                                    torch::Tensor signs,
                                    torch::Tensor counts,
                                    torch::Tensor weight_kn);
std::vector<torch::Tensor> pack_fc2_a2_words_cuda(torch::Tensor codes);
torch::Tensor fc2_word_linear_cuda(torch::Tensor positive_words,
                                   torch::Tensor negative_words,
                                   torch::Tensor weight_kn,
                                   int64_t in_features);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("build_event_index", &build_fc2_event_index_cuda,
             "Build a fixed-capacity exact A2 event index (CUDA)");
  module.def("event_linear", &fc2_event_linear_cuda,
             "Exact event-index A2 x int8 linear (CUDA)");
  module.def("pack_a2_words", &pack_fc2_a2_words_cuda,
             "Pack exact A2 positive/negative words (CUDA)");
  module.def("word_linear", &fc2_word_linear_cuda,
             "Exact word-sparse A2 x int8 linear (CUDA)");
}
