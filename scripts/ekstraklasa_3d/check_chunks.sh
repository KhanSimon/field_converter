#!/bin/bash -l
#SBATCH --job-name=ek3d_h2_chunks
#SBATCH --partition=CPU_Compute,HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=outputs/ekstraklasa_3d_half2/logs/chunks_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_half2/logs/chunks_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CAMPAIGN_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
readarray -t CAMPAIGN_PATHS < <(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; c=load_campaign(sys.argv[1]); print(c["data_python"]); print(c["pilot"]["output"]/"runtime")' "$CAMPAIGN_CONFIG")
export PYTHONPATH="${CAMPAIGN_PATHS[1]}:$PYTHONPATH"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/ek3d_chunks_numba_${SLURM_JOB_ID:-local}"
exec "${CAMPAIGN_PATHS[0]}" tests/ekstraklasa_3d_chunks.py --config "$CAMPAIGN_CONFIG"
