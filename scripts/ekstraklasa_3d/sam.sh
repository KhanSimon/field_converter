#!/bin/bash -l
#SBATCH --job-name=ek3d_sam
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=00:40:00
#SBATCH --output=outputs/ekstraklasa_3d_pilot/logs/sam_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_pilot/logs/sam_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PILOT_CONFIG="${1:-configs/ekstraklasa_3d/pilot.json}"
PILOT_MODE="${2:-all}"
PILOT_DEVICE="${3:-cuda}"
PILOT_CLIP="${4:-}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    CLIPS=(jeu_ouvert duel_occlusion coup_arrete)
    PILOT_CLIP="${CLIPS[$SLURM_ARRAY_TASK_ID]}"
fi
PILOT_PYTHON="$(python -c 'from experiments.ekstraklasa_3d.common import load_config; import sys; print(load_config(sys.argv[1])["sam_gpu_python" if sys.argv[2] == "cuda" else "sam_python"])' "$PILOT_CONFIG" "$PILOT_DEVICE")"
PILOT_OUTPUT="$(python -c 'from experiments.ekstraklasa_3d.common import load_config; import sys; print(load_config(sys.argv[1])["output"])' "$PILOT_CONFIG")"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MOMENTUM_ENABLED=0

if [[ "$PILOT_DEVICE" == cuda ]]; then
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used --format=csv -l 3 > "$PILOT_OUTPUT/logs/gpu_${SLURM_JOB_ID:-local}.csv" &
    MONITOR_PID=$!
    trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
fi

if [[ "$PILOT_MODE" != full ]]; then
    "$PILOT_PYTHON" -m experiments.ekstraklasa_3d.sam --config "$PILOT_CONFIG" --audit-only --device "$PILOT_DEVICE"
    "$PILOT_PYTHON" -m experiments.ekstraklasa_3d.mhr --config "$PILOT_CONFIG" --device "$PILOT_DEVICE"
fi
if [[ "$PILOT_MODE" != audit ]]; then
    "$PILOT_PYTHON" -m experiments.ekstraklasa_3d.sam --config "$PILOT_CONFIG" --device "$PILOT_DEVICE" ${PILOT_CLIP:+--clip "$PILOT_CLIP"}
fi
