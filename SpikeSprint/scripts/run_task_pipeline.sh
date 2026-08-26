#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 TASK CONFIG OUTPUT_ROOT [CUDA_DEVICE]" >&2
  exit 2
fi

task="$1"
config="$2"
output_root="$3"
cuda_device="${4:-cuda:0}"
python_bin="${SPIKESPRINT_PYTHON:-/home/kang_you/anaconda3/envs/SNN/bin/python}"
project_root="/home/kang_you/binary_neuron/SpikeSprint"
source_checkpoint="/home/kang_you/AsyncT/QANN-dyht-6level-78.66.pth"

export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"

"$python_bin" "$project_root/tools/train_qann.py" \
  --task "$task" --config "$config" --checkpoint "$source_checkpoint" \
  --device "$cuda_device" --output-dir "$output_root/qann_qat"

"$python_bin" "$project_root/tools/convert_integer.py" \
  --task "$task" --config "$config" \
  --qann-checkpoint "$output_root/qann_qat/checkpoint-best.pth" \
  --source-checkpoint "$source_checkpoint" --device "$cuda_device" \
  --output-dir "$output_root/integer" --timesteps 4

"$python_bin" "$project_root/tools/train_bias_allocation.py" \
  --task "$task" --config "$config" \
  --qann-checkpoint "$output_root/qann_qat/checkpoint-best.pth" \
  --source-checkpoint "$source_checkpoint" --device "$cuda_device" \
  --output-dir "$output_root/bias_t1" --timesteps 4 --target-timestep 1

"$python_bin" "$project_root/tools/evaluate_quality.py" \
  --task "$task" --config "$config" \
  --qann-checkpoint "$output_root/qann_qat/checkpoint-best.pth" \
  --bias-checkpoint "$output_root/bias_t1/checkpoint-best.pth" \
  --source-checkpoint "$source_checkpoint" --device "$cuda_device" \
  --output-dir "$output_root/quality" --timesteps 4

"$python_bin" "$project_root/tools/evaluate_deployed_quality.py" \
  --task "$task" --config "$config" \
  --qann-checkpoint "$output_root/qann_qat/checkpoint-best.pth" \
  --conversion-manifest "$output_root/integer/conversion-manifest.json" \
  --bias-checkpoint "$output_root/bias_t1/checkpoint-best.pth" \
  --device "$cuda_device" --output-dir "$output_root/deployed_quality" \
  --timesteps 4

"$python_bin" "$project_root/tools/benchmark_deployment.py" \
  --task "$task" --config "$config" \
  --qann-checkpoint "$output_root/qann_qat/checkpoint-best.pth" \
  --conversion-manifest "$output_root/integer/conversion-manifest.json" \
  --bias-checkpoint "$output_root/bias_t1/checkpoint-best.pth" \
  --device "$cuda_device" --timesteps 4 --samples 200 \
  --output "$output_root/deployment/latency.json"
