// Compile only the production-style direct P/N dual-accumulator candidate.
// Keeping it in a separate extension avoids instantiating the complement and
// direct kernels in one nvcc process on the memory-constrained Jetson.
#define PROJECTION_W4A2_DUAL_ONLY 1
#include "projection_w4a2_kernel.cu"
