#!/bin/bash -l
#SBATCH --job-name=root_refine_pilot
#SBATCH --partition=HighFreq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/controlled_root_refinement_benchmark/logs/pilot_%j.out
#SBATCH --error=outputs/controlled_root_refinement_benchmark/logs/pilot_%j.err
#SBATCH --export=NONE
set -euo pipefail
ROOT_REFINEMENT_DIR="${1:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$ROOT_REFINEMENT_DIR/scripts/root_refinement/common_env.sh" "$ROOT_REFINEMENT_DIR"
"$ROOT_REFINEMENT_PYTHON" -m unittest discover -s tests -p test_root_refinement_benchmark.py -v > outputs/controlled_root_refinement_benchmark/tests/slurm_pilot_tests.txt 2>&1
"$ROOT_REFINEMENT_PYTHON" -m experiments.root_refinement pilot --workers "${SLURM_CPUS_PER_TASK:-4}"
