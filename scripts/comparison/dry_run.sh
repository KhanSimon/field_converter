#!/bin/bash -l
#SBATCH --job-name=fc_cmp_dry_run
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=slurms/comparison_%A_%a.out
#SBATCH --error=slurms/comparison_%A_%a.err
#SBATCH --export=NONE

set -euo pipefail
PROJECT_ROOT="${FIELD_CONVERTER_ROOT:-/home/BeeGFS/Laboratories/IBHGC/skhan/Documents/field_converter}"
source "$PROJECT_ROOT/scripts/comparison/common_env.sh"
# Edit the manifest here for independent stage submissions; submit propagates it.
COMPARISON_MANIFEST="${COMPARISON_MANIFEST:-configs/comparison/matched_v1.yaml}"
python -m field_converter.comparison submit --dry-run --manifest "$COMPARISON_MANIFEST"
