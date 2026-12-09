#!/bin/bash
# This file is also copied into the campaign's immutable source snapshot.
set -euo pipefail

TEMPORAL_SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export FIELD_CONVERTER_ROOT="${FIELD_CONVERTER_ROOT:-$TEMPORAL_SCRIPT_ROOT}"
export TEMPORAL_CAMPAIGN_CODE_ROOT="${TEMPORAL_CAMPAIGN_CODE_ROOT:-$FIELD_CONVERTER_ROOT}"

# Reuse the cluster's proven cv_train_clean activation and short per-job TMPDIR.
source "$TEMPORAL_CAMPAIGN_CODE_ROOT/scripts/ablation/common_env.sh"
if [[ "${CONDA_DEFAULT_ENV:-}" != "cv_train_clean" ]]; then
    echo "The temporal campaign requires the existing cv_train_clean environment" >&2
    exit 2
fi
if [[ ! -d "$TEMPORAL_CAMPAIGN_CODE_ROOT/experiments/temporal_campaign" ]]; then
    echo "Missing temporal campaign code: $TEMPORAL_CAMPAIGN_CODE_ROOT" >&2
    exit 2
fi

# After freezing, never import training code from the evolving live checkout.
export PYTHONPATH="$TEMPORAL_CAMPAIGN_CODE_ROOT:$TEMPORAL_CAMPAIGN_CODE_ROOT/src"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TEMPORAL_CAMPAIGN_MANIFEST="${TEMPORAL_CAMPAIGN_MANIFEST:-$FIELD_CONVERTER_ROOT/configs/temporal_campaign/improvements_v1.yaml}"

# python -m searches cwd before PYTHONPATH; use the snapshot as cwd too.
cd "$TEMPORAL_CAMPAIGN_CODE_ROOT"
