#!/bin/bash -l
# Run from the repository root. This only submits deterministic processing and
# scoring of existing learned predictions. No training command is present.
set -euo pipefail
ROOT_REFINEMENT_DIR="${1:-$PWD}"
cd "$ROOT_REFINEMENT_DIR"
mkdir -p outputs/controlled_root_refinement_benchmark/logs outputs/controlled_root_refinement_benchmark/tests
source "$ROOT_REFINEMENT_DIR/scripts/root_refinement/common_env.sh" "$ROOT_REFINEMENT_DIR"
"$ROOT_REFINEMENT_PYTHON" -c 'from experiments.root_refinement.common import OUT; import json; assert json.loads((OUT/"validation/pilot.json").read_text())["status"] == "passed"'
FOLD_JOB=$(sbatch --parsable scripts/root_refinement/fold.sh "$ROOT_REFINEMENT_DIR")
TIMING_JOB=$(sbatch --parsable scripts/root_refinement/learned_timing.sh "$ROOT_REFINEMENT_DIR")
REPORT_JOB=$(sbatch --parsable --dependency="afterok:$FOLD_JOB:$TIMING_JOB" scripts/root_refinement/report.sh "$ROOT_REFINEMENT_DIR")
"$ROOT_REFINEMENT_PYTHON" - "$FOLD_JOB" "$REPORT_JOB" "$TIMING_JOB" <<'PY'
import sys
from experiments.root_refinement.common import OUT, write_json
write_json(OUT / "reports/submitted_jobs.json", {"fold_array": sys.argv[1], "report": sys.argv[2], "learned_timing": sys.argv[3]})
print("fold array:", sys.argv[1], "report:", sys.argv[2])
PY
