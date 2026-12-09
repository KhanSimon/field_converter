#!/bin/bash

set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
HALF_CONFIG=configs/ekstraklasa_3d/half1.json
HALF_OUTPUT=outputs/ekstraklasa_3d_half1
if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: bash scripts/ekstraklasa_3d/submit_half1.sh'
    exit 0
fi
if (( $# )); then exit 2; fi
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
HALF_DATA="$(python -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign; import sys; print(load_campaign(sys.argv[1])["data_python"])' "$HALF_CONFIG")"
"$HALF_DATA" -c 'from experiments.ekstraklasa_3d.campaign_half1 import check_source, load_campaign; import sys; check_source(load_campaign(sys.argv[1]))' "$HALF_CONFIG"
active="$(squeue --me --noheader --name=ek3d_h1_track,ek3d_h1_sam,ek3d_h1_export --format='%i %j %T')"
if [[ -n "$active" ]]; then
    printf 'A Half 1 campaign is already active.\n%s\n' "$active" >&2
    exit 1
fi

if [[ ! -f "$HALF_OUTPUT/configs/prepared_half1.json" ]]; then
    track_job="$(sbatch --parsable scripts/ekstraklasa_3d/track_half1.sh "$HALF_CONFIG")"
    track_job="${track_job%%;*}"
    if [[ ! "$track_job" =~ ^[0-9]+$ ]]; then exit 1; fi
    printf 'Half 1 tracking job %s\n' "$track_job"
    after_tracking=("--dependency=afterok:$track_job" --kill-on-invalid-dep=yes)
else
    "$HALF_DATA" -c 'from experiments.ekstraklasa_3d.campaign_config import load_campaign, load_deployment, load_prepared; import sys; c=load_campaign(sys.argv[1]); load_prepared(c); load_deployment(c)' "$HALF_CONFIG"
    after_tracking=()
fi
options=(--parsable --job-name=ek3d_h1_sam --mail-type=NONE --time=2-00:00:00
         "--output=$HALF_OUTPUT/logs/sam_%j.out" "--error=$HALF_OUTPUT/logs/sam_%j.err")
gpu_job="$(sbatch "${options[@]}" "${after_tracking[@]}" scripts/ekstraklasa_3d/campaign_sam.sh "$HALF_CONFIG")"
gpu_job="${gpu_job%%;*}"
if [[ ! "$gpu_job" =~ ^[0-9]+$ ]]; then exit 1; fi
printf 'Half 1 SAM job %s\n' "$gpu_job"

options=(--parsable --job-name=ek3d_h1_export --mail-type=NONE "--dependency=afterok:$gpu_job" --kill-on-invalid-dep=yes
         "--output=$HALF_OUTPUT/logs/export_%j.out" "--error=$HALF_OUTPUT/logs/export_%j.err")
export_job="$(sbatch "${options[@]}" scripts/ekstraklasa_3d/campaign_export.sh "$HALF_CONFIG" --gpu-job "$gpu_job")"
printf 'Half 1 Parquet/Zarr export job %s\n' "$export_job"
