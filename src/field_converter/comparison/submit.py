from __future__ import annotations

import json
import os
import math
import fcntl
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from field_converter.ablation.common import PROJECT_ROOT, campaign_output_dir, load_manifest, write_json_atomic
from field_converter.ablation.submit import _submit
from field_converter.comparison.plan import generate_plan
from field_converter.comparison.artifacts import completion_is_current


def pending_indices(output: Path, plan: dict[str, Any], phase: str) -> list[int]:
    pending = []
    for run in plan[f"{phase}_runs"]:
        path = output / "states" / f"{run['run_id']}.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        if state and state["plan_hash"] != plan["plan_hash"]:
            raise ValueError("Existing run belongs to a different frozen plan")
        if phase == "search" and state and state["config_hash"] != run["config_hash"]:
            raise ValueError("Existing search run has different configuration provenance")
        if not completion_is_current(state):
            pending.append(run["index"])
    return pending


def array_specification(indices: list[int], concurrency: int) -> str:
    ranges = []
    first = last = indices[0]
    for index in indices[1:]:
        if index == last + 1:
            last = index
        else:
            ranges.append(str(first) if first == last else f"{first}-{last}")
            first = last = index
    ranges.append(str(first) if first == last else f"{first}-{last}")
    return f"--array={','.join(ranges)}%{concurrency}"


def refuse_active_submission(output: Path) -> None:
    records = list((output / "submissions").glob("*.json"))
    if (output / "submission.json").exists():
        records.append(output / "submission.json")
    jobs = set()
    for path in records:
        record = json.loads(path.read_text())
        if not record.get("dry_run"):
            jobs.update(record.get("jobs", {}).values())
    if not jobs:
        return
    try:
        # Query this user's active jobs, then match parent array IDs. Slurm
        # rejects a --jobs query when all historical IDs have expired.
        result = subprocess.run(["squeue", "--noheader", "--user", str(os.getuid()), "--format=%i"],
                                check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Cannot verify the previous Slurm submission; no new jobs were submitted") from error
    active = [identifier for identifier in result.stdout.split() if identifier.split("_", 1)[0] in jobs]
    if active:
        raise RuntimeError(f"Previous campaign jobs are still active: {', '.join(active)}; "
                           "wait for them, or cancel obsolete dependent jobs before resubmitting")


def submit(manifest_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    resolved, manifest = load_manifest(manifest_path)
    plan = generate_plan(resolved)
    output = campaign_output_dir(manifest)
    with (output / "submission.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A campaign submission is already in progress") from error
        return _submit_plan(resolved, manifest, plan, output, dry_run=dry_run)


def _submit_plan(resolved: Path, manifest: dict[str, Any], plan: dict[str, Any], output: Path, *,
                 dry_run: bool) -> dict[str, Any]:
    scripts = PROJECT_ROOT / "scripts" / "comparison"
    environment = dict(os.environ)
    for variable in ("TMPDIR", "TMP", "TEMP", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        environment.pop(variable, None)
    exported = f"--export=COMPARISON_MANIFEST={resolved},FIELD_CONVERTER_ROOT={PROJECT_ROOT}"
    concurrency = manifest["comparison"]["budget"]["concurrency"]
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("GPU concurrency must be a positive integer")
    pending = {phase: pending_indices(output, plan, phase) for phase in ("search", "final")}
    for stage in ("prepare", "search", "select", "final", "aggregate"):
        if not (scripts / f"{stage}.sh").is_file():
            raise FileNotFoundError(f"Missing comparison Slurm script: {stage}")
    if not dry_run:
        refuse_active_submission(output)
    def walltime(hours: float) -> str:
        seconds = math.ceil(float(hours) * 3600)
        return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    times = {phase: walltime(plan["budget"][phase]["job_hours"]) for phase in ("search", "final")}
    submitted_at = datetime.now(timezone.utc).isoformat()
    submission_id = uuid.uuid4().hex
    journal = output / "submissions" / f"{submission_id}.json"
    latest = output / ("submission_dry_run.json" if dry_run else "submission.json")
    result = {"plan_hash": plan["plan_hash"], "dry_run": dry_run, "jobs": {}, "status": "submitting",
              "submission_id": submission_id, "submitted_at": submitted_at,
              "num_search_trainings": len(plan["search_runs"]), "num_final_trainings": len(plan["final_runs"]),
              "array_indices": pending, "concurrency": concurrency,
              "slurm_allocation_bound_gpu_hours": plan["slurm_allocation_bound_gpu_hours"]}
    def persist() -> None:
        write_json_atomic(journal, result)
        write_json_atomic(latest, result)
    persist()
    def launch(stage: str, arguments: list[str]) -> str:
        result["last_stage"] = stage
        persist()
        job = _submit(["sbatch", "--parsable", exported, *arguments, str(scripts / f"{stage}.sh")],
                      dry_run=dry_run, dry_id=f"{stage.upper()}_JOB", env=environment)
        result["jobs"][stage] = job
        persist()
        return job
    try:
        prep = launch("prepare", [])
        searches = prep
        if pending["search"]:
            searches = launch("search", [f"--dependency=afterok:{prep}",
                                         array_specification(pending["search"], concurrency),
                                         f"--time={times['search']}"])
        selection = launch("select", [f"--dependency=afterok:{searches}"])
        finals = selection
        if pending["final"]:
            finals = launch("final", [f"--dependency=afterok:{selection}",
                                      array_specification(pending["final"], concurrency),
                                      f"--time={times['final']}"])
        launch("aggregate", [f"--dependency=afterany:{finals}"])
        result["status"] = "complete"
    except BaseException as error:
        result.update(status="failed", error=repr(error))
        raise
    finally:
        persist()
    print(json.dumps(result, indent=2))
    return result
