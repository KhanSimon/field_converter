from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from field_converter.ablation.common import (build_match_split, campaign_output_dir, canonical_hash,
                                            fold_data_dirs, load_manifest, read_sequences, PROJECT_ROOT,
                                            resolve_project_path, sequence_match, write_json_atomic)
from field_converter.training.config import InputConfig
from field_converter.training.features import describe_feature_schema, infer_input_dim

ARCHITECTURES = ("mlp", "tcn", "transformer")


def generate_plan(manifest_path: str | Path) -> dict[str, Any]:
    source, manifest = load_manifest(manifest_path)
    settings = manifest["comparison"]
    seeds = list(settings["final_seeds"])
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("At least three distinct paired final seeds are required")
    folds = manifest["folds"]
    if not 3 <= len(folds) <= 5 or len({f["test_match"] for f in folds.values()}) != len(folds):
        raise ValueError("Use three to five folds with distinct test matches")
    inputs = InputConfig(**settings["input_config"])
    inputs.validate()
    dimensions = {architecture: infer_input_dim(inputs) for architecture in ARCHITECTURES}
    assert len(set(dimensions.values())) == 1, "Architectures must use the identical frame schema"
    context = settings["context"]
    window = int(context["frames"])
    fps = float(context["fps"])
    if window < 3 or window % 2 != 1 or fps <= 0:
        raise ValueError("Context must have an odd positive frame count and positive FPS")
    if not 1 <= int(context["stride"]) <= window:
        raise ValueError("Context stride must be within [1, window_size]")
    if context.get("fusion") != "nearest_center":
        raise ValueError("The bounded-context comparison requires nearest_center overlap fusion")
    if float(settings["smoothing"]["support_s"]) > (window - 1) / fps + 1e-9:
        raise ValueError("Gaussian/SG support cannot exceed the common temporal input span")
    if float(settings["smoothing"]["max_gap_s"]) != float(context["max_gap_s"]):
        raise ValueError("Network windows and smoothers must use the same long-gap policy")
    budget = settings["budget"]
    concurrency = budget["concurrency"]
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ValueError("GPU concurrency must be a positive integer")
    for key in ("max_gpu_hours", "max_compute_days"):
        if not math.isfinite(float(budget[key])) or float(budget[key]) <= 0:
            raise ValueError(f"budget.{key} must be finite and positive")
    for phase in ("search", "final"):
        for key in ("epochs", "patience", "max_hours", "job_hours"):
            if not math.isfinite(float(budget[phase][key])) or float(budget[phase][key]) <= 0:
                raise ValueError(f"budget.{phase}.{key} must be finite and positive")
        if budget[phase]["job_hours"] <= budget[phase]["max_hours"]:
            raise ValueError("Slurm walltime must leave time for validation, caching and filtering")
    trials = int(budget["search"]["trials"])
    if trials < 2:
        raise ValueError("At least two search trials per architecture/fold are required")
    sequences = read_sequences(manifest)
    split_audit = {}
    for name, spec in folds.items():
        splits = build_match_split(sequences, valid_match=spec["valid_match"], test_match=spec["test_match"])
        split_audit[name] = {"valid_match": spec["valid_match"], "test_match": spec["test_match"],
                             "train_matches": sorted({sequence_match(seq) for seq in splits["train"]}),
                             "sequences": splits, "counts": {key: len(value) for key, value in splits.items()}}
    raw_dir = resolve_project_path(manifest["data_dir"]) / manifest["preprocessing"]["raw_features_dirname"]
    fingerprints = {}
    for sequence in sequences:
        stat = (raw_dir / f"{sequence}.npz").stat()
        fingerprints[sequence] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    bases = {arch: yaml.safe_load(resolve_project_path(manifest["base_configs"][arch]).read_text()) for arch in ARCHITECTURES}
    code_paths = sorted((PROJECT_ROOT / "src" / "field_converter").rglob("*.py"))
    code_paths += sorted((PROJECT_ROOT / "scripts" / "comparison").glob("*.sh"))
    code_paths.append(PROJECT_ROOT / "scripts" / "ablation" / "common_env.sh")
    code_hashes = {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths}
    freeze_hash = canonical_hash({"manifest": manifest, "bases": bases, "data": fingerprints, "code": code_hashes})
    output = campaign_output_dir(manifest)
    plan_path = output / "plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if previous["plan_hash"] != freeze_hash:
            raise ValueError("Frozen comparison plan/data/config/code changed: use a new campaign_name")
        return previous
    search_runs, final_runs = [], []
    output.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        feature_dir, root_dir = fold_data_dirs(manifest, fold)
        for arch in ARCHITECTURES:
            space = settings["search_spaces"][arch]
            rng = np.random.default_rng(int(settings["search_seed"]))
            model_choices = rng.permutation(len(space["models"]))
            for trial in range(trials):
                config = copy.deepcopy(bases[arch])
                run_id = f"{fold}_{arch}_trial{trial:02d}"
                config.update(run_name=run_id, seed=int(settings["search_seed"]), device="cuda",
                              data_dir=str(feature_dir), root_init_dir=str(root_dir),
                              prediction_mode="delta", output_dir=str(output))
                config["input_config"] = copy.deepcopy(settings["input_config"])
                config["temporal_policy"] = {"aggregation": context["fusion"], "max_gap_s": context["max_gap_s"],
                                               "max_window_span_s": (window - 1) / fps}
                config["dataset"] = copy.deepcopy(settings["dataset_filters"])
                config["dataset"]["max_sequences"] = None
                if arch == "mlp":
                    config["dataset"].update(max_samples_per_sequence=None, subsample_stride=1)
                else:
                    config["dataset"].update(max_windows_per_sequence=None, window_size=window,
                                             stride=int(context["stride"]), min_valid_ratio=0.0, pad_mode="zero")
                choice = int(model_choices[trial % len(model_choices)])
                config["model"].update(copy.deepcopy(space["models"][choice]))
                config["model"]["dropout"] = float(rng.uniform(*space["dropout"]))
                if arch == "transformer":
                    config["model"]["max_window_size"] = window
                for parameter in ("lr", "weight_decay"):
                    lo, hi = space[parameter]
                    if not 0 < lo <= hi:
                        raise ValueError("Optimizer search bounds must be positive")
                    config["optimizer"][parameter] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                config["training"].update(epochs=int(budget["search"]["epochs"]),
                                          early_stopping_patience=int(budget["search"]["patience"]),
                                          batch_size=int(space["batch_size"]), num_workers=int(settings["num_workers"]),
                                          group_batches_by_sequence=True, grad_clip_norm=1.0)
                config["loss_weights"] = {"root": 1.0, "root_axis_weights": [1.0, 1.0, 1.0], "cam3d": 0.0, "proj": 0.0}
                if arch != "mlp":
                    config["loss_weights"].update(root_vel=0.0, root_acc=0.0)
                config["eval"].update(splits=["valid"], batch_size=int(space["eval_batch_size"]),
                                      num_workers=int(settings["num_workers"]), save_predictions_npz=True,
                                      save_predictions_csv=False)
                config["plots"]["enabled"] = False
                if "diagnostic_plots" in config:
                    config["diagnostic_plots"]["enabled"] = False
                config_path = output / "configs" / f"{run_id}.yaml"
                config_path.parent.mkdir(exist_ok=True)
                config_path.write_text(yaml.safe_dump(config, sort_keys=False))
                search_runs.append({"index": len(search_runs), "run_id": run_id, "fold": fold,
                                    "architecture": arch, "trial": trial, "seed": settings["search_seed"],
                                    "config_path": str(config_path), "config_hash": canonical_hash(config)})
            for seed in seeds:
                final_runs.append({"index": len(final_runs), "run_id": f"{fold}_{arch}_s{seed}", "fold": fold,
                                   "architecture": arch, "seed": int(seed)})
    estimated = len(search_runs) * budget["search"]["max_hours"] + len(final_runs) * budget["final"]["max_hours"]
    bound = len(search_runs) * budget["search"]["job_hours"] + len(final_runs) * budget["final"]["job_hours"]
    if bound > budget["max_gpu_hours"] or bound / 24 > budget["max_compute_days"]:
        raise ValueError(f"Slurm allocation bound {bound:.1f} GPU-hours exceeds the campaign budget")
    plan = {"campaign_name": manifest["campaign_name"], "manifest": str(source), "manifest_hash": canonical_hash(manifest),
            "code_hashes": code_hashes, "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
            "plan_hash": freeze_hash, "feature_schema": describe_feature_schema(inputs), "input_dimensions": dimensions,
            "source_data": fingerprints, "base_config_hashes": {a: canonical_hash(c) for a, c in bases.items()},
            "folds": split_audit, "search_runs": search_runs, "final_runs": final_runs,
            "training_cap_gpu_hours": estimated, "slurm_allocation_bound_gpu_hours": bound,
            "budget": budget, "context": context, "final_seeds": seeds,
            "selection_metric": "world_root_error_mean_m", "prediction_mode": "delta",
            "loss": "uniform-axis normalized root SmoothL1 only; no temporal loss"}
    write_json_atomic(plan_path, plan)
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in code_paths:
            archive.write(path, str(path.relative_to(PROJECT_ROOT)))
    (output / "manifest_used.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"Frozen {len(folds)} folds; {len(search_runs)} search trainings + {len(final_runs)} final trainings")
    print(f"Training caps: {estimated:.1f} GPU-hours; Slurm allocation bound: {bound:.1f} h ({bound/24:.1f} days), excluding queue")
    return plan
