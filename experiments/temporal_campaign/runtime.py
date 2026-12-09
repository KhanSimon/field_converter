from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import signal
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from field_converter.ablation.common import canonical_hash, write_json_atomic
from field_converter.comparison.artifacts import completion_is_current, record_artifacts
from field_converter.comparison.filters import fit_filters
from field_converter.comparison.prepare import file_hash, verify_populations
from field_converter.evaluation.temporal_evaluator import TemporalEvaluator
from field_converter.evaluation.trajectory_cache import TrajectoryCache, build_trajectory_cache
from field_converter.postprocessing import SmoothingConfig
from field_converter.training.config import InputConfig
from field_converter.training.features import describe_feature_schema, infer_input_dim
from field_converter.training.samplers import SequenceBatchSampler
from field_converter.utils.normalization import TorchNormalizationStats
from field_converter.utils.torch_utils import seed_everything
from .config import PHASES, data_dirs, load_manifest, output_dir
from .data import CampaignWindowDataset
from .models import build_campaign_model
from .plan import generate_plan
from .training import train_campaign


def _read_selection(output: Path, name: str, plan_hash: str) -> dict[str, Any]:
    result = json.loads((output / "selections" / f"{name}.json").read_text())
    if result["plan_hash"] != plan_hash or result["source_split"] != "valid":
        raise ValueError("Selection belongs to another plan or split")
    for run_id, expected in result["candidate_fingerprints"].items():
        state = _load_complete(output, run_id, plan_hash)
        if canonical_hash({key: state[key] for key in ("config_hash", "valid_world_root_error_m")}) != expected:
            raise ValueError(f"Candidate changed after selection: {run_id}")
    return result


def _load_complete(output: Path, run_id: str, plan_hash: str) -> dict[str, Any]:
    state = json.loads((output / "states" / f"{run_id}.json").read_text())
    if state["plan_hash"] != plan_hash or not completion_is_current(state):
        raise ValueError(f"Run is not complete with intact artifacts: {run_id}")
    if not math.isfinite(float(state["valid_world_root_error_m"])):
        raise ValueError(f"Nonfinite validation result: {run_id}")
    return state


def materialize_config(manifest: dict[str, Any], plan: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    settings = manifest["campaign"]
    arch, phase, variant_id = run["architecture"], run["phase"], run["variant_id"]
    budget = settings["budget"]["final" if phase == "final" else "pilot"]
    inputs = copy.deepcopy(settings["input_config"])
    context = copy.deepcopy(settings["context"])
    parameters = copy.deepcopy(settings["models"][arch])
    loss = {"position": "normalized", "beta_m": settings["loss"]["beta_m"],
            "position_scale_m": settings["loss"]["position_scale_m"],
            "velocity_scale_m_s": settings["loss"]["velocity_scale_m_s"],
            "acceleration_scale_m_s2": settings["loss"]["acceleration_scale_m_s2"],
            "max_gap_s": context["max_gap_s"]}
    config = {"architecture": arch, "input_config": inputs, "context": context, "model": parameters,
              "variant": {}, "loss": loss, "data": {"random_phase": False, "paired_windows": False,
                   "observed_joint_mask": False, "camera_center_mode": "normalized", "camera_center_scale": settings["camera_center_scale"]},
              "optimizer": copy.deepcopy(settings["optimizers"][arch]), "fusion": context["fusion"],
              "pretraining": copy.deepcopy(settings["pretraining"])}
    output = output_dir(manifest)
    parent_id = None
    if phase == "pilot-b":
        parent_id = _read_selection(output, "select-a", plan["plan_hash"])["architectures"][arch]["physical"]
    elif phase == "pilot-c":
        parent_id = _read_selection(output, "select-b", plan["plan_hash"])["architectures"][arch]["best"]
    elif phase == "pilot-d":
        parent_id = _read_selection(output, "select-c", plan["plan_hash"])["architectures"][arch]["best"]
    elif phase == "final" and variant_id.endswith("_improved"):
        parent_id = _read_selection(output, "select", plan["plan_hash"])["architectures"][arch]["best"]
    if parent_id:
        parent = _load_complete(output, parent_id, plan["plan_hash"])
        config = copy.deepcopy(parent["config"])
        config["parent_run"] = parent_id
        config["parent_selection_split"] = "valid"
    if phase == "pilot-a":
        if variant_id in {"physical", "physical_root_init"}:
            config["loss"]["position"] = "physical"
        if variant_id in {"root_init", "physical_root_init"}:
            config["input_config"]["use_root_init_as_input"] = True
    elif phase == "pilot-b":
        config["loss"]["velocity"] = settings["loss"]["velocity_weight"]
        if variant_id == "velocity_acceleration":
            config["loss"]["acceleration"] = settings["loss"]["acceleration_weight"]
    elif phase == "pilot-c":
        config["variant"]["positional_encoding"] = "sinusoidal" if variant_id == "sinusoidal" else "relative"
        if variant_id != "sinusoidal":
            config["variant"]["relative_max_distance"] = settings["relative_max_distance"]
        if variant_id == "relative_local":
            config["variant"]["local_attention_radius"] = settings["local_attention_radius"]
    elif phase == "pilot-d":
        if variant_id in {"central", "overlap"}:
            config["loss"].update(central_frames=settings["central_frames"], edge_weight=settings["central_edge_weight"])
        if variant_id in {"random_phase", "overlap"}:
            config["data"]["random_phase"] = True
        if variant_id == "overlap":
            config["loss"]["consistency"] = settings["loss"]["consistency_weight"]
            config["data"]["paired_windows"] = True
        if variant_id == "longer_tcn":
            config["context"]["frames"] = settings["longer_tcn_frames"]
            config["model"]["temporal_dilations"] = settings["longer_tcn_dilations"]
        if variant_id == "frame_pretrained":
            config["variant"]["frame_pretrained"] = True
            config["variant"]["mask_invalid"] = True
            config["optimizer"]["frame_lr_factor"] = settings["pretraining"]["frame_lr_factor"]
        if variant_id == "observed_mask":
            config["data"]["observed_joint_mask"] = True
        if variant_id in {"camera_physical", "camera_zero"}:
            config["data"]["camera_center_mode"] = variant_id.split("_", 1)[1]
        if variant_id == "structured_encoder":
            config["variant"]["structured_encoder"] = True
        if variant_id == "tcn_norm_mask":
            config["variant"].update(latent_layer_norm=True, mask_invalid=True)
        if variant_id == "cam3d":
            config["loss"]["cam3d"] = settings["loss"]["cam3d_weight"]
        if variant_id == "reprojection":
            config["loss"]["reprojection"] = settings["loss"]["reprojection_weight"]
        if variant_id == "no_ground_intersection":
            config["input_config"]["use_ground_intersection"] = False
    # A selected recipe is transplanted to each final fold, not a checkpoint.
    features, roots = data_dirs(manifest, run["fold"])
    config.update(run_name=run["run_id"], fold=run["fold"], phase=phase, seed=run["seed"], variant_id=variant_id,
                  data_dir=str(features), root_init_dir=str(roots), prediction_mode="delta", architecture=arch)
    config["training"] = {"epochs": budget["epochs"], "early_stopping_patience": budget["patience"],
                           "max_duration_seconds": budget["max_hours"] * 3600, "grad_clip_norm": 1.0,
                           "freeze_frame_epochs": settings["pretraining"]["freeze_frame_epochs"] if config["variant"].get("frame_pretrained") else 0}
    if arch == "transformer":
        config["model"]["max_window_size"] = config["context"]["frames"]
    if arch == "mlp":
        config["context"].update(frames=1, stride=1)
    return config


def make_dataset(config: dict[str, Any], split: str, manifest: dict[str, Any], stats: TorchNormalizationStats) -> CampaignWindowDataset:
    context = config["context"]
    options = copy.deepcopy(config["data"])
    if split != "train":
        options.update(random_phase=False, paired_windows=False)
    return CampaignWindowDataset(data_dir=Path(config["data_dir"]), root_init_dir=Path(config["root_init_dir"]),
        input_config=InputConfig(**config["input_config"]), split=split, prediction_mode="delta",
        seed=config["seed"], stats=stats.to("cpu"), window_size=context["frames"], stride=context["stride"],
        min_valid_ratio=0.0, filter_by_min_valid_ratio=False, pad_mode="zero",
        timeline_dir=output_dir(manifest) / "timelines", max_gap_s=context["max_gap_s"],
        max_window_span_s=(context["frames"] - 1) / context["fps"],
        **manifest["campaign"]["dataset_filters"], **options)


def make_loader(dataset: CampaignWindowDataset, batch_size: int, workers: int, seed: int,
                training: bool, device: torch.device) -> torch.utils.data.DataLoader:
    options: dict[str, Any] = {"num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers:
        options.update(persistent_workers=not dataset.random_phase, prefetch_factor=1)
    if training:
        sampler = SequenceBatchSampler(seq_ids=dataset.index[:, 0], batch_size=batch_size, seed=seed, drop_last=False)
        return torch.utils.data.DataLoader(dataset, batch_sampler=sampler, **options)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, **options)


def _evaluate(config: dict[str, Any], manifest: dict[str, Any], plan: dict[str, Any], audit: dict[str, Any],
              model: torch.nn.Module, stats: TorchNormalizationStats, device: torch.device, split: str) -> Path:
    output = output_dir(manifest)
    folder = output / "predictions" / config["run_name"]
    cache_path = folder / f"{split}_cache.npz"
    checkpoint = output / "checkpoints" / config["run_name"] / "best.pt"
    checkpoint_hash = file_hash(checkpoint)
    if cache_path.exists():
        cache = TrajectoryCache.load(cache_path)
        if str(cache.arrays["checkpoint_sha256"].item()) != checkpoint_hash:
            raise ValueError("Saved predictions belong to a different checkpoint")
    else:
        dataset = make_dataset(config, split, manifest, stats)
        loader = make_loader(dataset, manifest["campaign"]["eval_batch_sizes"][config["architecture"]],
                             manifest["campaign"]["num_workers"], config["seed"], False, device)
        evaluator = TemporalEvaluator(stats=stats.to("cpu"), device=device, save_predictions_npz=True,
            save_predictions_csv=False, prediction_mode="delta", aggregation=config["fusion"],
            timeline_dir=output / "timelines")
        results, _ = evaluator.evaluate_split(model=model, dataloader=loader, out_dir=folder, split_name=split,
                                              **manifest["campaign"]["dataset_filters"])
        cache = build_trajectory_cache(results.predictions_npz_path, Path(config["data_dir"]), split,
                                       timeline_dir=output / "timelines")
        cache.arrays["checkpoint_sha256"] = np.asarray(checkpoint_hash)
        cache.save(cache_path)
    identifiers = np.stack([cache.arrays[key] for key in ("seq_id", "person_idx", "frame_idx")], axis=-1)
    expected = np.load(output / "populations" / f"{config['fold']}_{split}.npy", allow_pickle=False)
    if not np.array_equal(identifiers, expected):
        raise ValueError(f"Changed evaluation population: {config['run_name']}/{split}")
    return cache_path


def _model(config: dict[str, Any], frame_checkpoint: Path | None = None) -> torch.nn.Module:
    inputs = InputConfig(**config["input_config"])
    return build_campaign_model(config["architecture"], infer_input_dim(inputs), config["model"],
        variant=config["variant"], feature_schema=describe_feature_schema(inputs), frame_checkpoint=frame_checkpoint)


def _train(config: dict[str, Any], manifest: dict[str, Any], model: torch.nn.Module, stats: TorchNormalizationStats,
           device: torch.device, folder: Path, remaining_seconds: float, *, pretrain: bool = False) -> dict[str, Any]:
    settings = manifest["campaign"]
    arch = config["architecture"]
    train_data = make_dataset(config, "train", manifest, stats)
    valid_data = make_dataset(config, "valid", manifest, stats)
    workers = settings["num_workers"]
    train_loader = make_loader(train_data, settings["batch_sizes"][arch], workers, config["seed"], True, device)
    valid_loader = make_loader(valid_data, settings["eval_batch_sizes"][arch], workers, config["seed"], False, device)
    training_config = {key: copy.deepcopy(config[key]) for key in ("training", "optimizer", "loss", "fusion")}
    training_config["training"]["remaining_duration_seconds"] = remaining_seconds
    if (folder / "last.pt").exists() and not (folder / "train_summary.json").exists():
        training_config["training"]["resume_checkpoint"] = str(folder / "last.pt")
    metadata = {"input_dim": infer_input_dim(InputConfig(**config["input_config"])),
                "model_parameters": config["model"], "prediction_mode": "delta",
                "training_provenance": {"fold": config["fold"], "seed": config["seed"], "source_split": "train",
                    "config_hash": canonical_hash(config), "normalization_stats_sha256": file_hash(Path(config["data_dir"]) / "normalization_stats.npz")}}
    return train_campaign(model=model, train_loader=train_loader, valid_loader=valid_loader, stats=stats,
                           config=training_config, out_dir=folder, device=device, checkpoint_metadata=metadata)


def _verify_prepared(plan: dict[str, Any], manifest: dict[str, Any], fold: str) -> dict[str, Any]:
    output = output_dir(manifest)
    audit = json.loads((output / "prepared.json").read_text())
    if audit["plan_hash"] != plan["plan_hash"]:
        raise ValueError("Prepared data belong to a different plan")
    verify_populations(output, audit, fold)
    features, roots = data_dirs(manifest, fold)
    if file_hash(features / "normalization_stats.npz") != audit["populations"][fold]["normalization_stats_sha256"]:
        raise ValueError("Train-only normalization statistics changed")
    for path, expected in audit["derived_files"].items():
        source = Path(path)
        if source.is_relative_to(features) or source.is_relative_to(roots):
            stat = source.stat()
            if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != expected:
                raise ValueError(f"Prepared features changed: {source}")
    for sequence in sum((plan["folds"][fold]["sequences"][key] for key in ("train", "valid", "test")), []):
        if file_hash(output / "timelines" / f"{sequence}.npz") != audit["timelines"][sequence]["sha256"]:
            raise ValueError(f"Frozen timeline changed: {sequence}")
    return audit


def run_task(manifest_path: Path, phase: str, index: int, *, device_override: str | None = None) -> dict[str, Any]:
    if phase not in PHASES:
        raise ValueError(f"Unknown phase: {phase}")
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(plan["runs"][phase]):
        raise ValueError(f"Invalid array index for {phase}: {index}")
    run = plan["runs"][phase][index]
    output = output_dir(manifest)
    lock = output / "locks" / f"{run['run_id']}.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This experiment already has a running worker") from error
        return _run_task(manifest, plan, run, device_override)


def _run_task(manifest: dict[str, Any], plan: dict[str, Any], run: dict[str, Any], device_override: str | None) -> dict[str, Any]:
    output = output_dir(manifest)
    config = materialize_config(manifest, plan, run)
    config_hash = canonical_hash(config)
    state_path = output / "states" / f"{run['run_id']}.json"
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    if previous and (previous["plan_hash"] != plan["plan_hash"] or previous["config_hash"] != config_hash):
        raise ValueError("The experiment recipe changed after its first attempt")
    if completion_is_current(previous):
        return previous
    audit = _verify_prepared(plan, manifest, run["fold"])
    config_path = output / "configs" / f"{run['run_id']}.yaml"
    config_path.parent.mkdir(exist_ok=True)
    content = yaml.safe_dump(config, sort_keys=False)
    if config_path.exists() and config_path.read_text() != content:
        raise ValueError("Frozen run configuration changed")
    config_path.write_text(content)
    device = torch.device(device_override or "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Training requires the requested GPU; CPU is only an explicit smoke-test override")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(run["seed"], deterministic=True)
    torch.use_deterministic_algorithms(True)
    stats = TorchNormalizationStats.load(Path(config["data_dir"]) / "normalization_stats.npz")
    checkpoint_dir = output / "checkpoints" / run["run_id"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir = output / "eval_reports" / run["run_id"]
    report_dir.mkdir(parents=True, exist_ok=True)
    state = {**previous, **run, "status": "running", "plan_hash": plan["plan_hash"], "config_hash": config_hash,
             "config": config, "device": str(device), "host": socket.gethostname(), "torch_version": torch.__version__,
             "attempts": previous.get("attempts", 0) + 1, "training_seconds_total": previous.get("training_seconds_total", 0.0),
             "gpu_hours": previous.get("gpu_hours", 0.0), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
             "normalization_stats_sha256": audit["populations"][run["fold"]]["normalization_stats_sha256"]}
    write_json_atomic(state_path, state)
    started = time.monotonic()
    previous_handler = signal.getsignal(signal.SIGTERM)
    def interrupted(signum: int, frame: Any) -> None:
        raise InterruptedError("Slurm requested termination; completed epoch checkpoints can be resumed")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        frame_checkpoint = None
        total_cap = config["training"]["max_duration_seconds"]
        if config["variant"].get("frame_pretrained"):
            pretraining = config["pretraining"]
            pre_folder = checkpoint_dir / "frame_pretraining"
            pre_summary = pre_folder / "train_summary.json"
            pre_config = copy.deepcopy(config)
            pre_config.update(architecture="mlp", model=pretraining["model"], variant={})
            pre_config["optimizer"] = copy.deepcopy(pretraining.get("optimizer", manifest["campaign"]["optimizers"]["mlp"]))
            pre_config["optimizer"]["frame_lr_factor"] = 1.0
            pre_config["context"].update(frames=1, stride=1)
            pre_config["data"].update(random_phase=False, paired_windows=False)
            pre_config["loss"] = {key: value for key, value in config["loss"].items() if key in
                                  {"position", "beta_m", "position_scale_m", "max_gap_s"}}
            pre_config["training"].update(epochs=pretraining["epochs"], freeze_frame_epochs=0,
                max_duration_seconds=total_cap * pretraining["max_budget_fraction"])
            if not pre_summary.exists():
                remaining = total_cap - state["training_seconds_total"]
                if remaining <= 0:
                    raise RuntimeError("No training budget remains for the frame pretraining")
                train_started = time.monotonic()
                try:
                    pre_result = _train(pre_config, manifest, _model(pre_config), stats, device, pre_folder,
                                        min(remaining, pre_config["training"]["max_duration_seconds"]), pretrain=True)
                finally:
                    state["training_seconds_total"] += time.monotonic() - train_started
                    write_json_atomic(state_path, state)
                write_json_atomic(pre_summary, pre_result)
            frame_checkpoint = pre_folder / "best.pt"
            if not frame_checkpoint.exists():
                raise ValueError("Completed frame pretraining checkpoint is missing")
            pre_result = json.loads(pre_summary.read_text())
            frame_hash = file_hash(frame_checkpoint)
            if pre_result.get("checkpoint_sha256", frame_hash) != frame_hash:
                raise ValueError("Completed frame pretraining checkpoint changed")
            if "checkpoint_sha256" not in pre_result:
                pre_result["checkpoint_sha256"] = frame_hash
                write_json_atomic(pre_summary, pre_result)
            provenance = torch.load(frame_checkpoint, map_location="cpu", weights_only=True)["training_provenance"]
            expected = {"fold": config["fold"], "seed": config["seed"], "source_split": "train",
                        "config_hash": canonical_hash(pre_config),
                        "normalization_stats_sha256": state["normalization_stats_sha256"]}
            if provenance != expected:
                raise ValueError("Frame pretraining belongs to a different fold, input schema or train-only normalization")
        # The model initialization must not depend on whether pretraining was
        # performed in this attempt or restored from its completed artifacts.
        seed_everything(run["seed"], deterministic=True)
        model = _model(config, frame_checkpoint)
        state["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        state["input_dim"] = infer_input_dim(InputConfig(**config["input_config"]))
        summary_path = checkpoint_dir / "train_summary.json"
        if not summary_path.exists():
            remaining = total_cap - state["training_seconds_total"]
            if remaining <= 0:
                raise RuntimeError("Training budget exhausted; restore a completed checkpoint or use a new campaign")
            train_started = time.monotonic()
            try:
                summary = _train(config, manifest, model, stats, device, checkpoint_dir, remaining)
            finally:
                state["training_seconds_total"] += time.monotonic() - train_started
                write_json_atomic(state_path, state)
            write_json_atomic(summary_path, summary)
        summary = json.loads(summary_path.read_text())
        checkpoint = checkpoint_dir / "best.pt"
        if not checkpoint.exists():
            raise ValueError("Completed training checkpoint is missing")
        if summary.get("checkpoint_sha256") and file_hash(checkpoint) != summary["checkpoint_sha256"]:
            raise ValueError("Completed training checkpoint was modified")
        if "checkpoint_sha256" not in summary:
            summary["checkpoint_sha256"] = file_hash(checkpoint)
            write_json_atomic(summary_path, summary)
        state["train_summary"] = summary
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
        model.to(device).eval()
        valid_path = _evaluate(config, manifest, plan, audit, model, stats, device, "valid")
        valid = TrajectoryCache.load(valid_path)
        state["valid_world_root_error_m"] = valid.root_score(valid.arrays["root_world_pred_m"])
        artifacts = [config_path, summary_path, checkpoint, valid_path]
        if frame_checkpoint is not None:
            artifacts.extend((frame_checkpoint, frame_checkpoint.parent / "train_summary.json"))
        if run["phase"] == "final":
            filters_path = report_dir / "filters.json"
            if filters_path.exists():
                filters = json.loads(filters_path.read_text())
                if filters["source_cache_sha256"] != file_hash(valid_path) or filters["search"] != manifest["campaign"]["smoothing"]:
                    raise ValueError("Frozen filter validation provenance changed")
            else:
                filters = fit_filters(valid_path, manifest["campaign"]["smoothing"], filters_path)
            test_path = _evaluate(config, manifest, plan, audit, model, stats, device, "test")
            test = TrajectoryCache.load(test_path)
            specifications = {name: row["filter"] for name, row in filters["families"].items()}
            specifications["selected_filter"] = filters["selected_filter"]
            measured: dict[str, Any] = {"filters_sha256": file_hash(filters_path), "splits": {}}
            for split, cache in (("valid", valid), ("test", test)):
                measured["splits"][split] = {}
                for name, specification in specifications.items():
                    smoother = SmoothingConfig.from_dict(specification)
                    roots = cache.filtered(smoother)
                    measured["splits"][split][name] = {**cache.metrics(roots, max_gap_s=smoother.max_gap_s),
                        "filter": smoother.to_dict(), "pipeline_causal": config["architecture"] == "mlp" and smoother.causal,
                        "model_input_span_s": (config["context"]["frames"] - 1) / config["context"]["fps"]}
            metrics_path = report_dir / "metrics.json"
            write_json_atomic(metrics_path, measured)
            artifacts.extend((filters_path, test_path, metrics_path))
            state["test_population_sha256"] = audit["populations"][run["fold"]]["test"]["sha256"]
        state.update(status="complete", artifact_fingerprints=record_artifacts(artifacts))
        return state
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        elapsed = time.monotonic() - started
        state["duration_seconds"] = elapsed
        state["gpu_hours"] += elapsed / 3600 if device.type == "cuda" else 0.0
        write_json_atomic(state_path, state)


def select_candidates(manifest_path: Path, stage: str) -> dict[str, Any]:
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    output = output_dir(manifest)
    phase_sets = {"select-a": ("pilot-a",), "select-b": ("pilot-a", "pilot-b"),
                  "select-c": ("pilot-a", "pilot-b", "pilot-c"), "select": PHASES[:-1]}
    if stage not in phase_sets:
        raise ValueError("Unknown selection stage")
    states = [_load_complete(output, run["run_id"], plan["plan_hash"]) for phase in phase_sets[stage] for run in plan["runs"][phase]]
    choices = {}
    for arch in ("tcn", "transformer"):
        pool = [state for state in states if state["architecture"] == arch]
        physical = [state for state in pool if state["config"]["loss"]["position"] == "physical"]
        eligible = physical if stage in {"select-b", "select-c"} else pool
        best = min(eligible, key=lambda value: (value["valid_world_root_error_m"], value["run_id"]))
        choices[arch] = {"best": best["run_id"], "valid_world_root_error_m": best["valid_world_root_error_m"],
                         "physical": min(physical, key=lambda value: (value["valid_world_root_error_m"], value["run_id"]))["run_id"]}
    result = {"stage": stage, "plan_hash": plan["plan_hash"], "source_split": "valid", "architectures": choices,
              "candidate_fingerprints": {state["run_id"]: canonical_hash({key: state[key] for key in
                                         ("config_hash", "valid_world_root_error_m")}) for state in states},
              "ranking": [{"run_id": state["run_id"], "architecture": state["architecture"],
                           "valid_world_root_error_m": state["valid_world_root_error_m"]} for state in
                           sorted(states, key=lambda value: value["valid_world_root_error_m"])]}
    path = output / "selections" / f"{stage}.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("A frozen selection changed; use a new campaign")
    write_json_atomic(path, result)
    print(json.dumps(result["architectures"], indent=2))
    return result


def check_milestone(manifest_path: Path, phase: str) -> dict[str, Any]:
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    output = output_dir(manifest)
    statuses = []
    for run in plan["runs"][phase]:
        path = output / "states" / f"{run['run_id']}.json"
        state = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
        current = state.get("plan_hash") == plan["plan_hash"] and completion_is_current(state)
        statuses.append({"run_id": run["run_id"], "status": "complete" if current else state["status"], "complete": current,
                         "error": state.get("error", "")})
    result = {"phase": phase, "plan_hash": plan["plan_hash"], "complete": all(row["complete"] for row in statuses),
              "completed": sum(row["complete"] for row in statuses), "expected": len(statuses), "runs": statuses}
    write_json_atomic(output / "milestones" / f"{phase}.json", result)
    print(json.dumps(result, indent=2))
    if not result["complete"]:
        raise RuntimeError(f"Phase {phase} failed or incomplete ({result['completed']}/{result['expected']}); see milestone report")
    return result
