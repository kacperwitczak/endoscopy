#!/usr/bin/env bash
# Complete capsule pilot: cached CycleDiff D translation, then all 3 variants x 3 seeds.
set -euo pipefail

benchmark_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$benchmark_dir/../.." && pwd)"
cd -- "$repo_dir"

python_bin="${BENCHMARK_PYTHON:-$repo_dir/SRC2/.venv/bin/python}"
config="$benchmark_dir/configs/capsule/resnet50/cyclediff_D.yaml"
export TORCH_HOME="$benchmark_dir/outputs/torch_cache"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

if [[ "${1:-}" == "--help" ]]; then
    echo 'Usage: bash benchamarks/training_transfer/run_capsule.sh [--resume RUN_DIRECTORY] [--dry-run]'
    echo 'Runs CycleDiff D translation and native/raw_mix/translated_mix for seeds 42, 43, 44.'
    echo "Config: $config"
    exit 0
fi

mkdir -p -- "$benchmark_dir/outputs/jobs"
job_dir="$(mktemp -d "$benchmark_dir/outputs/jobs/$(date -u +%Y%m%dT%H%M%SZ)_cyclediff_D_XXXXXX")"
echo "Log: $job_dir/run.log"
echo "Status: $job_dir/status.json"
"$python_bin" -u -m benchamarks.training_transfer.run_pilot "$config" --job-dir "$job_dir" "$@" 2>&1 | tee "$job_dir/run.log"
