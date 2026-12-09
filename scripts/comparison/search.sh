#!/bin/bash -l
#SBATCH --job-name=fc_cmp_search
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:L40S:1
#SBATCH --signal=TERM@60
#SBATCH --array=0-59%1
#SBATCH --output=slurms/comparison_%A_%a.out
#SBATCH --error=slurms/comparison_%A_%a.err
#SBATCH --export=NONE

set -euo pipefail
PROJECT_ROOT="${FIELD_CONVERTER_ROOT:-/home/BeeGFS/Laboratories/IBHGC/skhan/Documents/field_converter}"
source "$PROJECT_ROOT/scripts/comparison/common_env.sh"
# Edit the manifest here for independent stage submissions; submit propagates it.
COMPARISON_MANIFEST="${COMPARISON_MANIFEST:-configs/comparison/matched_v1.yaml}"
python -m field_converter.comparison search --manifest "$COMPARISON_MANIFEST"
