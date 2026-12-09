#!/bin/bash
set -euo pipefail
ROOT_REFINEMENT_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT_REFINEMENT_DIR"
export PYTHONPATH="$ROOT_REFINEMENT_DIR/src:$ROOT_REFINEMENT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT_REFINEMENT_DIR/outputs/controlled_root_refinement_benchmark/cache/numba"
export MPLCONFIGDIR="/tmp/fc_root_${UID}_${SLURM_JOB_ID:-local}/matplotlib"
mkdir -p "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"
# Historical Anaconda module base already provides NumPy/SciPy/Numba. No
# dependency download on compute nodes and no change to the training env.
if type module >/dev/null 2>&1; then
    module purge
    module load EasyBuild Anaconda3
fi
ROOT_REFINEMENT_PYTHON="${ROOT_REFINEMENT_PYTHON:-/modules/EasyBuild/V1/software/Anaconda3/2024.02-1/bin/python}"
export ROOT_REFINEMENT_PYTHON
"$ROOT_REFINEMENT_PYTHON" -c 'import numpy, scipy, numba; print("environment", numpy.__version__, scipy.__version__, numba.__version__)'
