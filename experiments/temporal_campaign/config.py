from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(os.environ.get("FIELD_CONVERTER_ROOT", Path(__file__).resolve().parents[2])).resolve()
PHASES = ("pilot-a", "pilot-b", "pilot-c", "pilot-d", "final")
SELECTIONS = {"pilot-a": "select-a", "pilot-b": "select-b", "pilot-c": "select-c", "pilot-d": "select"}


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def output_dir(manifest: dict[str, Any]) -> Path:
    return resolve_path(manifest["output_root"]) / manifest["campaign_name"]


def data_dirs(manifest: dict[str, Any], fold: str) -> tuple[Path, Path]:
    root = resolve_path(manifest["data_output_root"]) / manifest["campaign_name"] / fold
    return root / "features_normalized", root / "root_init_cam_normalized"


def load_manifest(path: str | Path) -> tuple[Path, dict[str, Any]]:
    source = resolve_path(path)
    manifest = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("The campaign manifest must be a mapping")
    manifest = copy.deepcopy(manifest)
    for key in ("campaign_name", "data_dir", "data_output_root", "output_root", "base_configs", "folds", "campaign"):
        if key not in manifest:
            raise ValueError(f"Missing manifest field: {key}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(manifest["campaign_name"])):
        raise ValueError("campaign_name must be a simple directory name")
    for key in ("data_dir", "data_output_root", "output_root"):
        manifest[key] = str(resolve_path(manifest[key]))
    manifest["base_configs"] = {key: str(resolve_path(value)) for key, value in manifest["base_configs"].items()}
    settings = manifest["campaign"]
    if settings["pilot_fold"] not in manifest["folds"]:
        raise ValueError("pilot_fold must be one of the declared folds")
    seeds = settings["final_seeds"]
    if len(seeds) < 3 or len(seeds) != len(set(seeds)):
        raise ValueError("At least three distinct final seeds are required")
    context = settings["context"]
    if int(context["frames"]) < 3 or int(context["frames"]) % 2 != 1:
        raise ValueError("Temporal context must be an odd frame count >= 3")
    if not 1 <= int(context["stride"]) <= int(context["frames"]):
        raise ValueError("stride must lie between 1 and the frame count")
    if float(context["fps"]) <= 0 or context["fusion"] != "nearest_center":
        raise ValueError("Use positive FPS and nearest_center fusion")
    override = context.get("timeline_overrides_dir")
    if override:
        context["timeline_overrides_dir"] = str(resolve_path(override))
    budget = settings["budget"]
    if not isinstance(budget["concurrency"], int) or isinstance(budget["concurrency"], bool) or budget["concurrency"] < 1:
        raise ValueError("concurrency must be a positive integer")
    for phase in ("pilot", "final"):
        for key in ("epochs", "patience", "max_hours", "job_hours"):
            value = float(budget[phase][key])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid budget.{phase}.{key}")
        if budget[phase]["job_hours"] <= budget[phase]["max_hours"]:
            raise ValueError("Job walltime must leave time for evaluation and filter tuning")
    if not math.isfinite(float(budget["max_gpu_hours"])) or float(budget["max_gpu_hours"]) <= 0:
        raise ValueError("max_gpu_hours must be positive")
    if float(settings["smoothing"]["support_s"]) > (context["frames"] - 1) / context["fps"] + 1e-9:
        raise ValueError("Smoother support exceeds the reference temporal context")
    if settings["smoothing"]["max_gap_s"] != context["max_gap_s"]:
        raise ValueError("Smoothers and model windows must share the gap policy")
    email = manifest.get("notifications", {}).get("email", "")
    if not re.fullmatch(r"[^\s,@]+@[^\s,@]+\.[^\s,@]+", email):
        raise ValueError("notifications.email must contain one valid address")
    # Existing preparation utilities accept this alias. Training never uses the
    # matched_v1 launcher which intentionally hard-codes position-only losses.
    manifest["comparison"] = copy.deepcopy(settings)
    return source, manifest
