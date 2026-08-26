// Compile only the M128xN64 direct P/N candidate whose warp output is
// accumulated in two N8-fragment chunks.
#define PROJECTION_W4A2_DUAL_NCHUNK2_ONLY 1
#include "projection_w4a2_kernel.cu"
