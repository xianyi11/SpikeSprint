#!/usr/bin/env bash
# Nsight Compute profile of the b1 BGEMM kernels. Needs root (or
# NVreg_RestrictProfilingToAdminUsers=0):  sudo bash scripts/ncu_profile.sh
set -eu
cd "$(dirname "$0")/.."
NCU=${NCU:-/usr/local/cuda/bin/ncu}
OUT=${1:-results/ncu_bgemm}

# fused dense binary (compute-bound) + s32 (output-bound) + ternary
"$NCU" -o "$OUT" -f \
  --kernel-name 'regex:bgemm_b1_kernel' --launch-count 6 \
  --section SpeedOfLight --section SpeedOfLight_RooflineChart \
  --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
  --section SchedulerStats --section WarpStateStats \
  --section Occupancy --section InstructionStats \
  ./bgemm_bench --M 4096 --N 4096 --K 4096 --act binary --sparsity 0.9 \
    --reps 3 --warmup 1 --check 0 --kernels bgemm_b1_tc,bgemm_b1_tc_fused

echo "report: ${OUT}.ncu-rep   (open with ncu-ui, or: ncu --import ${OUT}.ncu-rep --page details | less)"
echo "key metrics to read: sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,"
echo "  smsp__average_warps_issue_stalled_barrier / _short_scoreboard / _wait,"
echo "  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
