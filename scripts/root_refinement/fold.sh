#!/bin/bash -l
#SBATCH --job-name=root_refine_fold
#SBATCH --partition=HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --array=0-2%3
#SBATCH --output=outputs/controlled_root_refinement_benchmark/logs/fold_%A_%a.out
#SBATCH --error=outputs/controlled_root_refinement_benchmark/logs/fold_%A_%a.err
#SBATCH --export=NONE
set -euo pipefail
ROOT_REFINEMENT_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$ROOT_REFINEMENT_DIR/scripts/root_refinement/common_env.sh" "$ROOT_REFINEMENT_DIR"
FOLDS=(eng_fra fra_mor arg_cro)
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?Slurm array required}"
[[ "$TASK_INDEX" =~ ^[0-2]$ ]] || exit 2
"$ROOT_REFINEMENT_PYTHON" -m unittest discover -s tests -p test_root_refinement_benchmark.py -v > "outputs/controlled_root_refinement_benchmark/tests/fold_${TASK_INDEX}.txt" 2>&1
"$ROOT_REFINEMENT_PYTHON" -m experiments.root_refinement fold --fold "${FOLDS[$TASK_INDEX]}" --workers "${SLURM_CPUS_PER_TASK:-4}"
