#!/bin/bash -l
set -euo pipefail
# Slurm executes a spool copy; BASH_SOURCE is not the repository script path.
TEMPORAL_ROOT="${TEMPORAL_CAMPAIGN_CODE_ROOT:-${FIELD_CONVERTER_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}}"
exec bash -l "$TEMPORAL_ROOT/scripts/temporal_campaign/run_stage.sh" milestone "$@"
