#!/bin/bash -l
#SBATCH --job-name=ek3d_export
#SBATCH --partition=CPU_Compute,HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=outputs/ekstraklasa_3d_pilot/logs/export_%j.out
#SBATCH --error=outputs/ekstraklasa_3d_pilot/logs/export_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PILOT_CONFIG="${1:-configs/ekstraklasa_3d/pilot.json}"
PILOT_CONFIG="$(realpath "$PILOT_CONFIG")"
config_path() {
    python -c 'from experiments.ekstraklasa_3d.common import load_config; import sys; print(load_config(sys.argv[1])[sys.argv[2]])' "$PILOT_CONFIG" "$1"
}

PILOT_DATA="$(config_path data_python)"
PILOT_FIELD="$(config_path field_python)"
PILOT_OUTPUT="$(config_path output)"
PILOT_ARROW_SITE="$("$PILOT_DATA" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
PILOT_PLOTLY_SITE="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
PILOT_SMOKE=()
if [[ "${2:-full}" == smoke ]]; then
    PILOT_SMOKE=(--smoke)
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$PILOT_OUTPUT/runtime${PYTHONPATH:+:$PYTHONPATH}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/ek3d_numba_${SLURM_JOB_ID:-local}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ek3d_mpl_${SLURM_JOB_ID:-local}"

if [[ "${3:-prepare}" != resume-export ]]; then
    "$PILOT_DATA" -m experiments.ekstraklasa_3d.gather --config "$PILOT_CONFIG" "${PILOT_SMOKE[@]}"
    "$PILOT_FIELD" -m experiments.ekstraklasa_3d.place --config "$PILOT_CONFIG" "${PILOT_SMOKE[@]}"
fi
"$PILOT_DATA" -m experiments.ekstraklasa_3d.dataset --config "$PILOT_CONFIG" "${PILOT_SMOKE[@]}"
"$PILOT_DATA" -m experiments.ekstraklasa_3d.dataset --config "$PILOT_CONFIG" "${PILOT_SMOKE[@]}" --validate

for PILOT_MODULE in mesh_tools visualize; do
    "$PILOT_FIELD" - "$PILOT_ARROW_SITE" "$PILOT_PLOTLY_SITE" "$PILOT_MODULE" --config "$PILOT_CONFIG" "${PILOT_SMOKE[@]}" <<'PY'
import runpy
import sys
import torch

arrow_site, plotly_site, module, *args = sys.argv[1:]
sys.path.append(arrow_site)
import pandas
sys.path.append(plotly_site)
sys.argv = [module, *args]
runpy.run_module(f"experiments.ekstraklasa_3d.{module}", run_name="__main__")
PY
done
"$PILOT_DATA" -m experiments.ekstraklasa_3d.report --config "$PILOT_CONFIG" "${PILOT_SMOKE[@]}"
