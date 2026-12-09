from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path
from typing import Any

import yaml

from field_converter.ablation.common import build_match_split, canonical_hash, read_sequences, sequence_match, write_json_atomic
from field_converter.comparison.prepare import file_hash
from field_converter.training.config import InputConfig
from field_converter.training.features import describe_feature_schema
from .config import PHASES, PROJECT_ROOT, load_manifest, output_dir

DEFAULT_D = ("central", "random_phase", "overlap", "longer_tcn", "frame_pretrained", "observed_mask", "camera_physical")
EXTRA_D = ("structured_encoder", "camera_zero", "cam3d", "reprojection", "tcn_norm_mask", "no_ground_intersection")
FINAL_MODELS = (("mlp_reference", "mlp"), ("tcn_reference", "tcn"), ("transformer_reference", "transformer"),
                ("tcn_improved", "tcn"), ("transformer_improved", "transformer"))


def source_files() -> list[Path]:
    paths = sorted((PROJECT_ROOT / "src" / "field_converter").rglob("*.py"))
    paths += sorted((PROJECT_ROOT / "experiments").rglob("*.py"))
    paths += sorted((PROJECT_ROOT / "scripts" / "temporal_campaign").glob("*.sh"))
    paths.append(PROJECT_ROOT / "scripts" / "ablation" / "common_env.sh")
    return paths


def _verify_snapshot(plan: dict[str, Any]) -> None:
    root = Path(plan["code_root"])
    for relative, expected in plan["code_hashes"].items():
        path = root / relative
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Frozen campaign source changed or disappeared: {path}")


def generate_plan(manifest_path: str | Path) -> dict[str, Any]:
    resolved, manifest = load_manifest(manifest_path)
    output = output_dir(manifest)
    target = output / "plan.json"
    manifest_hash = canonical_hash(manifest)
    if target.exists():
        plan = json.loads(target.read_text())
        if plan["manifest_hash"] != manifest_hash:
            raise ValueError("The frozen manifest changed; use a new campaign_name")
        _verify_snapshot(plan)
        return plan
    settings = manifest["campaign"]
    sequences = read_sequences(manifest)
    folds = {}
    for fold, spec in manifest["folds"].items():
        splits = build_match_split(sequences, valid_match=spec["valid_match"], test_match=spec["test_match"],
                                   train_matches=spec.get("train_matches"))
        folds[fold] = {**spec, "sequences": splits, "train_matches": sorted({sequence_match(s) for s in splits["train"]}),
                       "counts": {key: len(value) for key, value in splits.items()}}
    raw = Path(manifest["data_dir"]) / manifest["preprocessing"]["raw_features_dirname"]
    fingerprints = {}
    for sequence in sequences:
        stat = (raw / f"{sequence}.npz").stat()
        fingerprints[sequence] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    override = settings["context"].get("timeline_overrides_dir")
    timeline_hashes = {}
    if override:
        for sequence in sequences:
            path = Path(override) / f"{sequence}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing authoritative timeline: {path}")
            timeline_hashes[sequence] = file_hash(path)
    bases = {arch: yaml.safe_load(Path(path).read_text()) for arch, path in manifest["base_configs"].items()}
    code_hashes = {str(p.relative_to(PROJECT_ROOT)): file_hash(p) for p in source_files()}
    plan_hash = canonical_hash({"manifest": manifest, "bases": bases, "source_data": fingerprints,
                                "timelines": timeline_hashes, "code": code_hashes})
    runs: dict[str, list[dict[str, Any]]] = {phase: [] for phase in PHASES}
    def add(phase: str, arch: str, variant: str, *, fold: str | None = None, seed: int | None = None) -> None:
        fold = fold or settings["pilot_fold"]
        seed = int(settings["pilot_seed"] if seed is None else seed)
        runs[phase].append({"index": len(runs[phase]), "run_id": f"{fold}_{phase.replace('-', '_')}_{arch}_{variant}_s{seed}",
                            "phase": phase, "architecture": arch, "fold": fold, "seed": seed, "variant_id": variant})
    for arch in ("tcn", "transformer"):
        for variant in ("normalized", "physical", "root_init", "physical_root_init"):
            add("pilot-a", arch, variant)
    add("pilot-a", "mlp", "reference")
    for arch in ("tcn", "transformer"):
        for variant in ("velocity", "velocity_acceleration"):
            add("pilot-b", arch, variant)
    for variant in ("sinusoidal", "relative", "relative_local"):
        add("pilot-c", "transformer", variant)
    methods = settings.get("wave_d", list(DEFAULT_D))
    if len(methods) != len(set(methods)) or set(methods) - set(DEFAULT_D + EXTRA_D):
        raise ValueError(f"Unknown or repeated wave_d methods: {methods}")
    for method in methods:
        for arch in (("tcn",) if method in {"longer_tcn", "tcn_norm_mask"} else ("tcn", "transformer")):
            add("pilot-d", arch, method)
    for fold in folds:
        for model_id, arch in FINAL_MODELS:
            for seed in settings["final_seeds"]:
                add("final", arch, model_id, fold=fold, seed=seed)
    budget = settings["budget"]
    pilots = sum(len(runs[phase]) for phase in PHASES if phase != "final")
    allocation = pilots * budget["pilot"]["job_hours"] + len(runs["final"]) * budget["final"]["job_hours"]
    if allocation > budget["max_gpu_hours"] + 1e-9:
        raise ValueError(f"Slurm allocation bound {allocation:.1f} GPU-hours exceeds budget {budget['max_gpu_hours']}")
    output.mkdir(parents=True, exist_ok=True)
    code_root = output / "source"
    for relative in code_hashes:
        dest = code_root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / relative, dest)
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in code_hashes:
            archive.write(code_root / relative, relative)
    frozen_manifest = output / "manifest_used.yaml"
    frozen_manifest.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    plan = {"campaign_name": manifest["campaign_name"], "manifest": str(frozen_manifest), "original_manifest": str(resolved),
            "manifest_hash": manifest_hash, "plan_hash": plan_hash, "code_root": str(code_root), "code_hashes": code_hashes,
            "source_data": fingerprints, "timeline_override_hashes": timeline_hashes, "base_specs": bases,
            "folds": folds, "runs": runs, "budget": budget, "final_seeds": settings["final_seeds"],
            "feature_schema": describe_feature_schema(InputConfig(**settings["input_config"])),
            "selection_metric": "valid_world_root_error_m", "selection_split": "valid",
            "pilot_test_access": False, "training_cap_gpu_hours": pilots * budget["pilot"]["max_hours"] + len(runs["final"]) * budget["final"]["max_hours"],
            "slurm_allocation_bound_gpu_hours": allocation,
            "phase_counts": {phase: len(value) for phase, value in runs.items()}}
    _verify_snapshot(plan)
    write_json_atomic(target, plan)
    return plan
