#!/bin/bash -l
#SBATCH --job-name=root_refine_timing
#SBATCH --partition=HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=outputs/controlled_root_refinement_benchmark/logs/timing_%j.out
#SBATCH --error=outputs/controlled_root_refinement_benchmark/logs/timing_%j.err
#SBATCH --export=NONE
set -euo pipefail
ROOT_REFINEMENT_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$ROOT_REFINEMENT_DIR/scripts/root_refinement/common_env.sh" "$ROOT_REFINEMENT_DIR"
CV_TIMING_ENV=/home/BeeGFS/Laboratories/IBHGC/skhan/.conda/envs/cv_train_clean
export LD_LIBRARY_PATH="$CV_TIMING_ENV/lib:${LD_LIBRARY_PATH:-}"
"$CV_TIMING_ENV/bin/python" -m experiments.root_refinement.learned_timing
