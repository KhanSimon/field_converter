#!/bin/bash -l
#SBATCH --job-name=fc_temporal_submit
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=slurms/temporal_submit_%j.out
#SBATCH --error=slurms/temporal_submit_%j.err
#SBATCH --export=NONE

set -euo pipefail
export FIELD_CONVERTER_ROOT="${FIELD_CONVERTER_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
TEMPORAL_SCRIPT_DIR="${TEMPORAL_CAMPAIGN_CODE_ROOT:-$FIELD_CONVERTER_ROOT}/scripts/temporal_campaign"
source "$TEMPORAL_SCRIPT_DIR/common_env.sh"
# Default is a real submission; --dry-run prints and journals commands only.
exec python -m experiments.temporal_campaign submit --manifest "$TEMPORAL_CAMPAIGN_MANIFEST" "$@"
