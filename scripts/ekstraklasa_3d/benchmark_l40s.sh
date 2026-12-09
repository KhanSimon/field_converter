#!/bin/bash -l
#SBATCH --job-name=ek3d_l40s_bench
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=00:45:00
#SBATCH --output=outputs/ekstraklasa_3d_half2/logs/l40s_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_half2/logs/l40s_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MOMENTUM_ENABLED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BENCH_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
BENCH_PYTHON="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["sam_gpu_python"])' "$BENCH_CONFIG")"
BENCH_OUTPUT="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["output"])' "$BENCH_CONFIG")"
mkdir -p "$BENCH_OUTPUT/logs"
nvidia-smi --query-gpu=timestamp,uuid,name,utilization.gpu,memory.used --format=csv -l 1 > "$BENCH_OUTPUT/logs/nvidia_l40s_${SLURM_JOB_ID:-local}.csv" &
BENCH_MONITOR=$!
trap 'kill "$BENCH_MONITOR" 2>/dev/null || true' EXIT
"$BENCH_PYTHON" -m experiments.ekstraklasa_3d.benchmark_l40s --config "$BENCH_CONFIG"
