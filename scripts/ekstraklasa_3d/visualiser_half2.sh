#!/bin/bash

set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
CAMPAIGN_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
if (( $# )); then shift; fi
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
readarray -t CAMPAIGN_PATHS < <(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; c=load_campaign(sys.argv[1]); print(c["field_python"]); print(c["data_python"]); print(c["pilot"]["output"]/"runtime")' "$CAMPAIGN_CONFIG")
ARROW_SITE="$("${CAMPAIGN_PATHS[1]}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="${CAMPAIGN_PATHS[2]}:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ek3d_h2_render_${SLURM_JOB_ID:-$UID}"
exec "${CAMPAIGN_PATHS[0]}" - "$ARROW_SITE" --config "$CAMPAIGN_CONFIG" "$@" <<'PY'
import runpy
import sys
import torch

arrow_site, *args = sys.argv[1:]
sys.path.append(arrow_site)
sys.argv = ["campaign_visuals", *args]
runpy.run_module("experiments.ekstraklasa_3d.campaign_visuals", run_name="__main__")
PY
