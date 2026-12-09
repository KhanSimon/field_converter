#!/bin/bash -l
#SBATCH --job-name=ek3d_h2_sam
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=2-00:00:00
#SBATCH --mail-user=simonkhan160@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=outputs/ekstraklasa_3d_half2/logs/sam_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_half2/logs/sam_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MOMENTUM_ENABLED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CAMPAIGN_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
CAMPAIGN_GPU="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["sam_gpu_python"])' "$CAMPAIGN_CONFIG")"

# Slurm sends the time warning to this batch shell. Let the Python worker
# finish publishing its current packet before it exits.
worker=""
stopping=0
forward_stop() {
    stopping=1
    if [[ -n "$worker" ]]; then
        kill -USR1 "$worker" 2>/dev/null || true
    fi
}
trap forward_stop USR1 TERM INT
if [[ "${2:-}" == "--precheck" ]]; then
    CAMPAIGN_DATA="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["data_python"])' "$CAMPAIGN_CONFIG")"
    "$CAMPAIGN_DATA" -m experiments.ekstraklasa_3d.precision_gate --config "$CAMPAIGN_CONFIG"
    if (( stopping )); then exit 75; fi
fi
"$CAMPAIGN_GPU" -m experiments.ekstraklasa_3d.campaign_sam --config "$CAMPAIGN_CONFIG" &
worker=$!
if (( stopping )); then
    forward_stop
fi
set +e
while true; do
    wait "$worker"
    result=$?
    if ! kill -0 "$worker" 2>/dev/null; then
        exit "$result"
    fi
done
