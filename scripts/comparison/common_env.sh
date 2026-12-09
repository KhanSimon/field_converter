#!/bin/bash
set -euo pipefail
export FIELD_CONVERTER_ROOT="${FIELD_CONVERTER_ROOT:-/home/BeeGFS/Laboratories/IBHGC/skhan/Documents/field_converter}"
# Reuse the proven cv_train_clean activation and short per-job temporary paths.
source "$FIELD_CONVERTER_ROOT/scripts/ablation/common_env.sh"
if [[ "${CONDA_DEFAULT_ENV:-}" != "cv_train_clean" ]]; then
    echo "Activate the existing cv_train_clean environment before running this campaign" >&2
    exit 2
fi
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p slurms
