#!/bin/bash -l
#SBATCH --job-name=ek3d_h2_prepare
#SBATCH --partition=CPU_Compute,HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/ekstraklasa_3d_half2/logs/prepare_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_half2/logs/prepare_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENCV_FFMPEG_CAPTURE_OPTIONS="threads;4"
CAMPAIGN_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
CAMPAIGN_DATA="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["data_python"])' "$CAMPAIGN_CONFIG")"
exec "$CAMPAIGN_DATA" -m experiments.ekstraklasa_3d.campaign_prepare --config "$CAMPAIGN_CONFIG"
