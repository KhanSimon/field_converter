#!/bin/bash -l
#SBATCH --job-name=ek3d_h2_export
#SBATCH --partition=CPU_Compute,HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --mail-user=simonkhan160@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --requeue
#SBATCH --output=outputs/ekstraklasa_3d_half2/logs/export_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_half2/logs/export_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CAMPAIGN_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
if (( $# )); then shift; fi
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
readarray -t CAMPAIGN_PATHS < <(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; c=load_campaign(sys.argv[1]); print(c["data_python"]); print(c["pilot"]["output"]/"runtime")' "$CAMPAIGN_CONFIG")
export PYTHONPATH="${CAMPAIGN_PATHS[1]}:$PYTHONPATH"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/ek3d_h2_numba_${SLURM_JOB_ID:-local}"
if [[ "${1:-}" != "--gpu-job" ]]; then
    exec "${CAMPAIGN_PATHS[0]}" -m experiments.ekstraklasa_3d.campaign_export --config "$CAMPAIGN_CONFIG" "$@"
fi
GPU_PRODUCTION_JOB="$2"
if [[ ! "$GPU_PRODUCTION_JOB" =~ ^[0-9]+$ || $# -ne 2 ]]; then
    printf '%s\n' 'Expected a single numeric GPU job ID for the final export.' >&2
    exit 2
fi
"${CAMPAIGN_PATHS[0]}" -m experiments.ekstraklasa_3d.campaign_export --config "$CAMPAIGN_CONFIG"
"${CAMPAIGN_PATHS[0]}" -m experiments.ekstraklasa_3d.campaign_report --config "$CAMPAIGN_CONFIG" --gpu-job "$GPU_PRODUCTION_JOB"
bash scripts/ekstraklasa_3d/visualiser_half2.sh "$CAMPAIGN_CONFIG"
"${CAMPAIGN_PATHS[0]}" -m experiments.ekstraklasa_3d.campaign_report --config "$CAMPAIGN_CONFIG" --refresh-visuals
