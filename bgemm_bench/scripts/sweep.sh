#!/usr/bin/env bash
# Sparsity sweep: all kernels x {binary,ternary} x {random,colblock} x sparsity grid
set -u
cd "$(dirname "$0")/.."
BIN=./bgemm_bench_24
[ -x "$BIN" ] || BIN=./bgemm_bench
CSV=${1:-results/sweep.csv}
GPU=${GPU:-0}
REPS=${REPS:-30}
mkdir -p "$(dirname "$CSV")"
rm -f "$CSV"

SPARSITIES="0.0 0.25 0.5 0.75 0.9 0.95 0.98 0.99"

# background clock log to catch thermal throttling during the run
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw \
  --format=csv,noheader -l 5 -i "$GPU" > results/clocks.log &
CLK_PID=$!
trap 'kill $CLK_PID 2>/dev/null' EXIT

for SHAPE in "4096 4096 4096" "16384 4096 4096"; do
  set -- $SHAPE; M=$1 N=$2 K=$3
  for ACT in binary ternary; do
    for PAT in random colblock; do
      for S in $SPARSITIES; do
        echo ">>> M=$M N=$N K=$K act=$ACT pat=$PAT s=$S"
        CUDA_VISIBLE_DEVICES=$GPU "$BIN" --M "$M" --N "$N" --K "$K" \
          --act "$ACT" --pattern "$PAT" --sparsity "$S" \
          --reps "$REPS" --warmup 5 --check 1 --csv "$CSV" || exit 1
      done
    done
  done
done
echo "sweep done -> $CSV"
