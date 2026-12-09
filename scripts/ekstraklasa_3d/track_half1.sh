#!/bin/bash -l
#SBATCH --job-name=ek3d_h1_track
#SBATCH --partition=CPU_Compute,HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=outputs/ekstraklasa_3d_half1/logs/tracking_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_half1/logs/tracking_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENCV_FFMPEG_CAPTURE_OPTIONS="threads;4"
HALF_CONFIG="${1:-configs/ekstraklasa_3d/half1.json}"
HALF_DATA="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["data_python"])' "$HALF_CONFIG")"
exec "$HALF_DATA" -m experiments.ekstraklasa_3d.campaign_half1 --config "$HALF_CONFIG" tracking
