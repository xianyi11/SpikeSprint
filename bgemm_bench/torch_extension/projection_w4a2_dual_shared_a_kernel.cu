// Compile only the M128xN64 direct P/N dual-accumulator candidate that
// reloads A fragments from shared memory instead of retaining all K stages.
#define PROJECTION_W4A2_DUAL_SHARED_A_ONLY 1
#include "projection_w4a2_kernel.cu"
