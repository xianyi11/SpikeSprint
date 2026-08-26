#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

struct ProjectionW4A2ResourceRecord {
  int threads;
  int dynamic_smem_bytes;
  int registers_per_thread;
  int local_bytes_per_thread;
  int active_ctas_per_sm;
  int grid_x;
  int grid_y;
  int cta_m;
  int cta_n;
  int stages;
  int complement_identity;
  int cache_activation;
  int binary_version;
  int ptx_version;
};

cudaError_t launch_projection_w4a2(
    int variant, const uint32_t* positive_fragments,
    const uint32_t* negative_fragments, const uint32_t* packed_weight,
    const int32_t* negative_row_counts, int32_t* output,
    cudaStream_t stream);

cudaError_t get_projection_w4a2_resources(
    int variant, ProjectionW4A2ResourceRecord* record);
