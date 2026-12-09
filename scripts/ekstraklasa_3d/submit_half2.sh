#!/bin/bash

set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: bash scripts/ekstraklasa_3d/submit_half2.sh [config] [walltime] [gpu_attempts]'
    exit 0
fi
CAMPAIGN_CONFIG="${1:-configs/ekstraklasa_3d/half2.json}"
CAMPAIGN_WALLTIME="${2:-2-00:00:00}"
CAMPAIGN_ATTEMPTS="${3:-2}"
if [[ ! "$CAMPAIGN_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || (( $# > 3 )); then
    printf '%s\n' 'Expected a positive number of GPU attempts.' >&2
    exit 2
fi
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - "$CAMPAIGN_CONFIG" <<'PY'
import sys
from experiments.ekstraklasa_3d.campaign_config import load_campaign, load_deployment, load_prepared

config = load_campaign(sys.argv[1])
load_prepared(config)
load_deployment(config)
PY

prior=""
for ((index=0; index<CAMPAIGN_ATTEMPTS; index++)); do
    options=(--parsable "--time=$CAMPAIGN_WALLTIME")
    if [[ -n "$prior" ]]; then
        options+=("--dependency=afternotok:$prior" --kill-on-invalid-dep=yes)
    fi
    job="$(sbatch "${options[@]}" scripts/ekstraklasa_3d/campaign_sam.sh "$CAMPAIGN_CONFIG")"
    prior="${job%%;*}"
    if [[ ! "$prior" =~ ^[0-9]+$ ]]; then
        printf 'Unexpected Slurm response %s\n' "$job" >&2
        exit 1
    fi
    printf 'SAM attempt %d uses job %s\n' "$((index + 1))" "$prior"
    options=(--parsable "--dependency=afterok:$prior" --kill-on-invalid-dep=yes)
    export_job="$(sbatch "${options[@]}" scripts/ekstraklasa_3d/campaign_export.sh "$CAMPAIGN_CONFIG" --gpu-job "$prior")"
    printf 'Parquet/Zarr export for attempt %d uses job %s\n' "$((index + 1))" "$export_job"
done
