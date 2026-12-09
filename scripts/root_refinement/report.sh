#!/bin/bash -l
#SBATCH --job-name=root_refine_report
#SBATCH --partition=HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/controlled_root_refinement_benchmark/logs/report_%j.out
#SBATCH --error=outputs/controlled_root_refinement_benchmark/logs/report_%j.err
#SBATCH --export=NONE
set -euo pipefail
ROOT_REFINEMENT_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$ROOT_REFINEMENT_DIR/scripts/root_refinement/common_env.sh" "$ROOT_REFINEMENT_DIR"
"$ROOT_REFINEMENT_PYTHON" -m experiments.root_refinement report
