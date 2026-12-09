"""Submit the isolated temporal campaign with durable Slurm provenance.

Submission only queues work. A journal with ``status=submitted`` does not mean
that the campaign has finished; the aggregate report provides that result.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from field_converter.ablation.common import write_json_atomic
from field_converter.comparison.artifacts import completion_is_current

from .config import load_manifest, output_dir
from .plan import generate_plan


PROJECT_ROOT = Path(os.environ.get("FIELD_CONVERTER_ROOT", Path(__file__).resolve().parents[2])).resolve()
ARRAY_PHASES = ("pilot-a", "pilot-b", "pilot-c", "pilot-d", "final")
PIPELINE = (
    ("pilot-a", "select-a"),
    ("pilot-b", "select-b"),
    ("pilot-c", "select-c"),
    ("pilot-d", "select"),
    ("final", "aggregate"),
)
DEFAULT_EMAIL = "simonkhan160@gmail.com"


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or any(c in value for c in "\n\r\x00"):
        raise ValueError(f"{label} must be a nonempty, single-line string")
    return value


def walltime(hours: float) -> str:
    if isinstance(hours, bool) or not math.isfinite(float(hours)) or float(hours) <= 0:
        raise ValueError("Slurm job hours must be positive and finite")
    seconds = math.ceil(float(hours) * 3600)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _duration_seconds(value: str) -> int:
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", value)
    if match is None:
        raise ValueError("Use HH:MM:SS or D-HH:MM:SS for Slurm walltime")
    days, hours, minutes, seconds = match.groups()
    if int(minutes) >= 60 or int(seconds) >= 60 or (days is not None and int(hours) >= 24):
        raise ValueError(f"Invalid Slurm walltime: {value!r}")
    total = int(days or 0) * 86400 + int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    if total <= 0:
        raise ValueError("Slurm walltime must be positive")
    return total


def array_specification(indices: list[int], concurrency: int) -> str:
    """Compact a sparse set of pending indices without submitting finished runs."""
    _positive_integer(concurrency, "GPU concurrency")
    if not indices or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices):
        raise ValueError("An array needs at least one nonnegative integer index")
    ordered = sorted(set(indices))
    first = last = ordered[0]
    ranges: list[str] = []
    for index in ordered[1:]:
        if index == last + 1:
            last = index
        else:
            ranges.append(str(first) if first == last else f"{first}-{last}")
            first = last = index
    ranges.append(str(first) if first == last else f"{first}-{last}")
    return f"--array={','.join(ranges)}%{concurrency}"


def pending_indices(output: Path, plan: dict[str, Any], phase: str) -> list[int]:
    pending: list[int] = []
    indices: set[int] = set()
    for run in plan["runs"][phase]:
        index = run["index"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in indices:
            raise ValueError(f"Invalid or duplicate array index in {phase}: {index!r}")
        indices.add(index)
        path = output / "states" / f"{run['run_id']}.json"
        state = json.loads(path.read_text()) if path.is_file() else {}
        if state and state.get("plan_hash") != plan["plan_hash"]:
            raise ValueError(f"Existing run belongs to another frozen plan: {path}")
        if not completion_is_current(state):
            pending.append(index)
    return sorted(pending)


def _campaign_token(output: Path) -> str:
    return hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:16]


def refuse_active_submission(output: Path) -> None:
    """Reject duplicates, including jobs queued just before a submitter crashed."""
    records = list((output / "submissions").glob("*.json"))
    if (output / "submission.json").is_file():
        records.append(output / "submission.json")
    jobs: set[str] = set()
    for path in records:
        record = json.loads(path.read_text())
        if not record.get("dry_run"):
            jobs.update(str(job) for job in record.get("jobs", {}).values())
    # Always query the queue: the Slurm comment also identifies jobs whose ID
    # could not be journaled after sbatch returned (e.g. a submitter was killed).
    try:
        result = subprocess.run(
            ["squeue", "--noheader", "--user", str(os.getuid()), "--format=%i|%160k"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Cannot check active Slurm jobs; no new jobs were submitted") from error
    token = f"fc_temporal:{_campaign_token(output)}:"
    active: list[str] = []
    for line in result.stdout.splitlines():
        identifier, _, comment = line.strip().partition("|")
        if identifier.split("_", 1)[0] in jobs or comment.strip().startswith(token):
            active.append(identifier)
    if active:
        raise RuntimeError(
            "This campaign still has active Slurm jobs: " + ", ".join(active)
            + ". Wait for them or cancel the obsolete jobs before resubmitting."
        )


def _resources(manifest: dict[str, Any], phase: str) -> list[str]:
    settings = manifest.get("slurm", {})
    gpu = phase in ARRAY_PHASES
    base_phase = "milestone" if phase.startswith("milestone-") else phase
    overrides = {**settings.get("stages", {}).get(base_phase, {}),
                 **settings.get("stages", {}).get(phase, {})}
    large_cpu = phase in ("prepare", "aggregate")
    partition = overrides.get("partition", settings.get("partition", "GPU_Compute"))
    if not gpu:
        partition = overrides.get("partition", settings.get("cpu_partition", partition))
    cpus = overrides.get("cpus_per_task", settings.get("cpus_per_task", 4) if gpu or large_cpu else 1)
    memory = overrides.get("mem", settings.get("mem", "24G") if gpu or large_cpu else "4G")
    memory = _text(str(memory), f"{phase} memory")
    if not re.fullmatch(r"[1-9]\d*(?:\.\d+)?[KMGT]?", memory, re.IGNORECASE):
        raise ValueError(f"Invalid Slurm memory for {phase}: {memory!r}")
    if gpu:
        budget = manifest["campaign"]["budget"]["final" if phase == "final" else "pilot"]
        default_time = walltime(budget["job_hours"])
    else:
        default_time = "12:00:00" if phase == "prepare" else "02:00:00" if phase == "aggregate" else "00:30:00"
    limit = _text(overrides.get("time", default_time), f"{phase} walltime")
    seconds = _duration_seconds(limit)
    if gpu and seconds != _duration_seconds(default_time):
        raise ValueError(
            f"GPU walltime for {phase} must match campaign.budget."
            + ("final" if phase == "final" else "pilot")
            + ".job_hours so the allocation bound remains correct; change that budget instead"
        )
    args = [f"--partition={_text(partition, 'Slurm partition')}", "--ntasks=1",
            f"--cpus-per-task={_positive_integer(cpus, phase + ' CPUs')}", f"--mem={memory}",
            f"--time={limit}", "--no-requeue"]
    for key in ("account", "qos", "constraint"):
        if value := overrides.get(key, settings.get(key)):
            args.append(f"--{key}={_text(value, 'Slurm ' + key)}")
    if gpu:
        args.extend([f"--gres={_text(overrides.get('gres', settings.get('gres', 'gpu:L40S:1')), 'GPU resource')}",
                     "--signal=TERM@60"])
    elif overrides.get("gres"):
        raise ValueError(f"The CPU stage {phase} must not request a GPU")
    return args


def _submit(command: list[str], *, dry_run: bool, dry_id: str, env: dict[str, str]) -> str:
    print("+ " + shlex.join(command), flush=True)
    if dry_run:
        return dry_id
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (getattr(error, "stderr", "") or getattr(error, "stdout", "") or str(error)).strip()
        raise RuntimeError(f"sbatch failed: {detail}") from error
    identifier = result.stdout.strip().split(";", 1)[0]
    if not re.fullmatch(r"\d+", identifier):
        raise RuntimeError(f"sbatch returned an invalid job ID: {result.stdout!r}")
    return identifier


def submit_campaign(manifest_path: str | Path, *, dry_run: bool = False, resume: bool = False) -> dict[str, Any]:
    resolved, manifest = load_manifest(manifest_path)
    output = output_dir(manifest)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "submission.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another campaign submission is in progress") from error
        plan = generate_plan(resolved)
        return _submit_plan(resolved, manifest, plan, output, dry_run=dry_run, resume=resume)


def _submit_plan(resolved: Path, manifest: dict[str, Any], plan: dict[str, Any], output: Path, *,
                 dry_run: bool, resume: bool = False) -> dict[str, Any]:
    code_root = Path(plan.get("code_root", PROJECT_ROOT)).resolve()
    scripts = code_root / "scripts" / "temporal_campaign"
    stages = ["prepare", *(stage for pair in PIPELINE for stage in pair), "milestone"]
    for stage in stages:
        if not (scripts / f"{stage}.sh").is_file():
            raise FileNotFoundError(f"Missing temporal campaign Slurm script: {stage}")
    settings = manifest.get("slurm", {})
    concurrency = _positive_integer(settings.get("concurrency", manifest["campaign"]["budget"]["concurrency"]),
                                    "GPU concurrency")
    pending = {phase: pending_indices(output, plan, phase) for phase in ARRAY_PHASES}
    notifications = manifest.get("notifications", {})
    email = _text(notifications.get("email", DEFAULT_EMAIL), "Notification email")
    if not re.fullmatch(r"[^\s,<>@]+@[^\s,<>@]+", email):
        raise ValueError("notifications.email must contain one email address")
    # Validate every resource request before the first sbatch call.
    resource_args = {stage: _resources(manifest, stage) for stage in stages if stage != "milestone"}
    for phase in ARRAY_PHASES:
        resource_args[f"milestone-{phase}"] = _resources(manifest, f"milestone-{phase}")
    if not dry_run:
        refuse_active_submission(output)
        previous_path = output / "submission.json"
        if previous_path.is_file() and not resume:
            previous = json.loads(previous_path.read_text())
            if previous.get("jobs") and not previous.get("dry_run"):
                raise RuntimeError("This campaign has already been submitted; use --resume to queue only unfinished runs")
    environment = dict(os.environ)
    for variable in list(environment):
        if variable in {"TMPDIR", "TMP", "TEMP", "MPLCONFIGDIR", "XDG_CACHE_HOME"} or variable.startswith("SBATCH_"):
            environment.pop(variable, None)
    frozen_manifest = Path(plan.get("manifest", resolved)).resolve()
    if not frozen_manifest.is_file():
        raise FileNotFoundError(f"Missing frozen campaign manifest: {frozen_manifest}")
    exported_values = {"TEMPORAL_CAMPAIGN_MANIFEST": str(frozen_manifest),
                       "TEMPORAL_CAMPAIGN_CODE_ROOT": str(code_root),
                       "FIELD_CONVERTER_ROOT": str(PROJECT_ROOT)}
    for key, value in exported_values.items():
        if any(character in value for character in ",\n\r\x00"):
            raise ValueError(f"Unsupported character in Slurm exported path {key}: {value!r}")
    exported = "--export=" + ",".join(f"{key}={value}" for key, value in exported_values.items())
    log_dir = output / "slurm"
    log_dir.mkdir(parents=True, exist_ok=True)
    submission_id = uuid.uuid4().hex
    journal = output / "submissions" / f"{submission_id}.json"
    latest = output / ("submission_dry_run.json" if dry_run else "submission.json")
    result: dict[str, Any] = {
        "plan_hash": plan["plan_hash"], "manifest": str(frozen_manifest), "code_root": str(code_root),
        "dry_run": dry_run, "resume": resume,
        "jobs": {}, "status": "submitting", "campaign_status": "queued",
        "submission_id": submission_id, "submitted_at": datetime.now(timezone.utc).isoformat(),
        "array_indices": pending, "concurrency": concurrency, "notification_email": email,
        "commands": [],
    }
    def persist() -> None:
        write_json_atomic(journal, result)
        write_json_atomic(latest, result)
    persist()
    campaign_name = manifest.get("campaign_name", output.name)
    label = re.sub(r"[^A-Za-z0-9_-]", "_", str(campaign_name))[:40]
    token = _campaign_token(output)
    def launch(stage: str, *, dependency: tuple[str, str] | None = None,
               indices: list[int] | None = None, milestone_phase: str | None = None) -> str:
        script = scripts / ("milestone.sh" if milestone_phase else f"{stage}.sh")
        args = ["sbatch", "--parsable", exported, f"--chdir={PROJECT_ROOT}",
                f"--job-name=fc_tc_{label}_{stage}", f"--comment=fc_temporal:{token}:{submission_id}:{stage}",
                f"--output={log_dir}/{stage}_%A_%a.out", f"--error={log_dir}/{stage}_%A_%a.err",
                *resource_args[stage]]
        if dependency:
            args.extend([f"--dependency={dependency[0]}:{dependency[1]}", "--kill-on-invalid-dep=yes"])
        if indices is not None:
            args.append(array_specification(indices, concurrency))
            # Arrays never send per-task mail. Their afterany watcher reports
            # one success/failure event for the whole phase.
            args.append("--mail-type=NONE")
        elif notifications.get("enabled", True):
            args.extend(["--mail-type=END,FAIL", f"--mail-user={email}"])
        else:
            args.append("--mail-type=NONE")
        args.append(str(script))
        if milestone_phase:
            args.append(milestone_phase)
        result["last_stage"] = stage
        result["commands"].append({"stage": stage, "argv": args})
        persist()
        identifier = _submit(args, dry_run=dry_run,
                             dry_id=stage.upper().replace("-", "_") + "_JOB", env=environment)
        result["jobs"][stage] = identifier
        persist()
        return identifier
    try:
        previous = launch("prepare")
        for phase, selection in PIPELINE:
            if pending[phase]:
                array_job = launch(phase, dependency=("afterok", previous), indices=pending[phase])
                previous = launch(f"milestone-{phase}", dependency=("afterany", array_job), milestone_phase=phase)
            previous = launch(selection, dependency=("afterok", previous))
        result["status"] = "dry_run" if dry_run else "submitted"
    except BaseException as error:
        result.update(status="submission_failed", error=repr(error))
        raise
    finally:
        persist()
    print(json.dumps(result, indent=2))
    return result


# Keep the CLI import concise and provide the same name as the existing campaigns.
submit = submit_campaign
