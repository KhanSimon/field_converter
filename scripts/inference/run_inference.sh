#!/bin/bash -l
#SBATCH --job-name=root_inference
#SBATCH --partition=GPU_Compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=4:00:00
#SBATCH --output=slurms/slurm_%j.out
#SBATCH --error=slurms/slurm_%j.err

set -euo pipefail

# Slurm copies this script to its spool: BASH_SOURCE then cannot locate the repo.
PROJECT_ROOT="${FIELD_CONVERTER_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "$PROJECT_ROOT"
TASK_TOKEN="${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-main}_$$"
TASK_TMP="$PROJECT_ROOT/.cache/inference_jobs/$TASK_TOKEN"
umask 077
mkdir -p slurms "$TASK_TMP"
export TMPDIR="$TASK_TMP" TMP="$TASK_TMP" TEMP="$TASK_TMP"
export MPLCONFIGDIR="$TASK_TMP/matplotlib"
export XDG_CACHE_HOME="$TASK_TMP/cache"
export TORCH_HOME="$TASK_TMP/torch"
export NUMBA_CACHE_DIR="$TASK_TMP/numba"
export JOBLIB_TEMP_FOLDER="$TASK_TMP/joblib"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$NUMBA_CACHE_DIR" "$JOBLIB_TEMP_FOLDER"

if type module >/dev/null 2>&1; then
    module purge
    module load EasyBuild Anaconda3
fi
if command -v conda >/dev/null 2>&1; then
    # Older Conda activation scripts may reference unset shell variables.
    set +u
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate cv_train_clean
    set -u
fi
export LD_LIBRARY_PATH="${CONDA_PREFIX:-}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if (( $# > 0 )) && [[ "$1" != -* ]]; then
    # Generic form: MODEL EXACT_CONFIG [CHECKPOINT] [CLI_OPTIONS...].
    if (( $# < 2 )) || [[ "$2" == -* ]]; then
        echo "Usage: $0 MODEL EXACT_CONFIG [CHECKPOINT] [CLI_OPTIONS...]" >&2
        exit 2
    fi
    MODEL_TYPE="$1"
    MODEL_CONFIG="$2"
    shift 2
    CHECKPOINT="best"
    if (( $# > 0 )) && [[ "$1" != -* ]]; then
        CHECKPOINT="$1"
        shift
    fi
    DEFAULT_ARGS=(--model-type "$MODEL_TYPE" --config "$MODEL_CONFIG" --checkpoint "$CHECKPOINT")
    HAS_PROFILE=false
    for ARG in "$@"; do
        if [[ "$ARG" == --inference-config || "$ARG" == --inference-config=* ]]; then
            HAS_PROFILE=true
        fi
    done
    # An explicit profile provides its own defaults; direct CLI overrides win.
    if [[ "$HAS_PROFILE" == false ]]; then
        if [[ "$MODEL_TYPE" == tcn || "$MODEL_TYPE" == transformer ]]; then
            DEFAULT_ARGS+=(--inference-stride 5)
        fi
        DEFAULT_ARGS+=(--smoothing-config configs/inference/butterworth_2hz.json
                       --output-dir outputs/predictions/inference_smoothed)
    fi
else
    # No positional arguments: current Ekstraklasa checkpoint and timeline.
    DEFAULT_ARGS=(--model-type transformer
                  --config outputs/eval_reports/root_transformer_v1_delta_new_root_init_wo_vj_gi_pp_k/config_used.yaml
                  --checkpoint best
                  --inference-config configs/inference/ekstraklasa_smooth.yaml)
    HAS_SEQUENCE=false
    for ARG in "$@"; do
        if [[ "$ARG" == --sequence || "$ARG" == --sequence=* ]]; then
            HAS_SEQUENCE=true
        fi
    done
    # --sequence is repeatable: avoid appending the default to explicit choices.
    if [[ "$HAS_SEQUENCE" == false ]]; then
        DEFAULT_ARGS+=(--sequence ekstraklasa_001999)
    fi
fi

echo "Job temporary directory: $TASK_TMP"
printf 'Inference command:'
printf ' %q' python -m field_converter.inference "${DEFAULT_ARGS[@]}" "$@"
printf '\n'
python -m field_converter.inference "${DEFAULT_ARGS[@]}" "$@"
