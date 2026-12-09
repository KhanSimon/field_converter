#!/bin/bash -l
#SBATCH --job-name=ek3d_fifa
#SBATCH --partition=CPU_Compute,HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --array=0-2
#SBATCH --time=00:40:00
#SBATCH --output=outputs/ekstraklasa_3d_pilot/logs/fifa_%A_%a.out
#SBATCH --error=outputs/ekstraklasa_3d_pilot/logs/fifa_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PILOT_CONFIG="${1:-configs/ekstraklasa_3d/pilot.json}"
PILOT_PYTHON="$(python -c 'from experiments.ekstraklasa_3d.common import load_config; import sys; print(load_config(sys.argv[1])["field_python"])' "$PILOT_CONFIG")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/ek3d_numba_${SLURM_JOB_ID:-local}"
FOLDS=(eng_fra fra_mor arg_cro)
"$PILOT_PYTHON" -m experiments.ekstraklasa_3d.temporal --config "$PILOT_CONFIG" --fold "${FOLDS[$SLURM_ARRAY_TASK_ID]}"
