#!/bin/bash -l
# Called by the stage wrappers; resources and email policy come from submit.py.
set -euo pipefail

TEMPORAL_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$TEMPORAL_SCRIPT_DIR/common_env.sh"
if (( $# < 1 )); then
    echo "Usage: run_stage.sh STAGE [arguments...]" >&2
    exit 2
fi
TEMPORAL_STAGE="$1"
shift
TEMPORAL_ARGS=("$TEMPORAL_STAGE" --manifest "$TEMPORAL_CAMPAIGN_MANIFEST")
case "$TEMPORAL_STAGE" in
    pilot-a|pilot-b|pilot-c|pilot-d|final)
        if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
            echo "$TEMPORAL_STAGE must be submitted as a Slurm array (missing SLURM_ARRAY_TASK_ID)" >&2
            exit 2
        fi
        TEMPORAL_ARGS+=(--index "$SLURM_ARRAY_TASK_ID")
        ;;
    milestone)
        if (( $# != 1 )); then
            echo "Usage: milestone.sh {pilot-a|pilot-b|pilot-c|pilot-d|final}" >&2
            exit 2
        fi
        TEMPORAL_ARGS+=(--phase "$1")
        shift
        ;;
esac
exec python -m experiments.temporal_campaign "${TEMPORAL_ARGS[@]}" "$@"
