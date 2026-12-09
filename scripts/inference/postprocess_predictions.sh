#!/bin/bash -l
#SBATCH --job-name=root_postprocess
#SBATCH --partition=CPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=1:00:00
#SBATCH --output=slurms/postprocess_%j.out
#SBATCH --error=slurms/postprocess_%j.err

set -euo pipefail

# Slurm copies this script to its spool: BASH_SOURCE then cannot locate the repo.
PROJECT_ROOT="${FIELD_CONVERTER_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "$PROJECT_ROOT"
TASK_TOKEN="${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-main}_$$"
TASK_TMP="$PROJECT_ROOT/.cache/inference_jobs/$TASK_TOKEN"
umask 077
mkdir -p slurms "$TASK_TMP"
export TMPDIR="$TASK_TMP" TMP="$TASK_TMP" TEMP="$TASK_TMP"
export MPLCONFIGDIR="$TASK_TMP/matplotlib"
export XDG_CACHE_HOME="$TASK_TMP/cache"
export TORCH_HOME="$TASK_TMP/torch"
export NUMBA_CACHE_DIR="$TASK_TMP/numba"
export JOBLIB_TEMP_FOLDER="$TASK_TMP/joblib"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$NUMBA_CACHE_DIR" "$JOBLIB_TEMP_FOLDER"

if type module >/dev/null 2>&1; then
    module purge
    module load EasyBuild Anaconda3
fi
if command -v conda >/dev/null 2>&1; then
    set +u
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate cv_train_clean
    set -u
fi
export LD_LIBRARY_PATH="${CONDA_PREFIX:-}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "Job temporary directory: $TASK_TMP"
python -m field_converter.inference.postprocess "$@"
