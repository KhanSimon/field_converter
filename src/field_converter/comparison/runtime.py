from __future__ import annotations

import copy
import json
import os
import socket
import signal
import fcntl
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from field_converter.ablation.common import (campaign_output_dir, canonical_hash, fold_data_dirs,
                                            load_manifest, write_json_atomic)
from field_converter.comparison.filters import fit_filters
from field_converter.comparison.artifacts import completion_is_current, record_artifacts
from field_converter.comparison.plan import ARCHITECTURES, generate_plan
from field_converter.comparison.prepare import file_hash, verify_populations
from field_converter.evaluation.evaluator import Evaluator
from field_converter.evaluation.temporal_evaluator import TemporalEvaluator
from field_converter.evaluation.trajectory_cache import TrajectoryCache, build_trajectory_cache
from field_converter.models.root_refiner import RootRefiner
from field_converter.models.root_tcn_refiner import RootTCNRefiner
from field_converter.models.root_transformer_refiner import RootTransformerRefiner
from field_converter.postprocessing import SmoothingConfig
from field_converter.training.config import load_run_config
from field_converter.training.dataset import NormalizedFrameDataset, infer_input_dim
from field_converter.training.samplers import SequenceBatchSampler
from field_converter.training.tcn.config import load_tcn_run_config
from field_converter.training.tcn.trainer import train_temporal_root
from field_converter.training.tcn.window_dataset import NormalizedWindowDataset
from field_converter.training.trainer import train
from field_converter.training.transformer.config import load_transformer_run_config
from field_converter.utils.normalization import TorchNormalizationStats
from field_converter.utils.torch_utils import get_device, seed_everything


def load_config(architecture: str, path: Path) -> Any:
    return {"mlp": load_run_config, "tcn": load_tcn_run_config,
            "transformer": load_transformer_run_config}[architecture](path)


def build_model(architecture: str, cfg: Any) -> torch.nn.Module:
    from dataclasses import asdict
    parameters = asdict(cfg.model)
    parameters["input_dim"] = infer_input_dim(cfg.input_config)
    cls = {"mlp": RootRefiner, "tcn": RootTCNRefiner, "transformer": RootTransformerRefiner}[architecture]
    model = cls(**parameters)
    # Assert against the constructed model, not only against configuration text.
    first_linear = next(module for module in model.modules() if isinstance(module, torch.nn.Linear))
    assert first_linear.in_features == infer_input_dim(cfg.input_config)
    return model


def make_dataset(architecture: str, cfg: Any, split: str, manifest: dict[str, Any]) -> Any:
    common = dict(data_dir=cfg.data_dir, split=split, input_config=cfg.input_config,
                  prediction_mode="delta", root_init_dir=cfg.root_init_dir, seed=cfg.seed,
                  min_in_image_joints_ratio=cfg.dataset.min_in_image_joints_ratio,
                  min_bbox_width_px=cfg.dataset.min_bbox_width_px,
                  min_bbox_height_px=cfg.dataset.min_bbox_height_px,
                  min_bbox_margin_px=cfg.dataset.min_bbox_margin_px)
    if architecture == "mlp":
        return NormalizedFrameDataset(**common)
    context = manifest["comparison"]["context"]
    return NormalizedWindowDataset(**common, window_size=int(context["frames"]), stride=int(context["stride"]),
                                   min_valid_ratio=0.0, filter_by_min_valid_ratio=False, pad_mode="zero",
                                   timeline_dir=campaign_output_dir(manifest) / "timelines",
                                   max_gap_s=float(context["max_gap_s"]),
                                   max_window_span_s=(context["frames"] - 1) / context["fps"])


def make_loader(dataset: Any, batch_size: int, workers: int, seed: int, training: bool,
                device: torch.device) -> torch.utils.data.DataLoader:
    kwargs = {"num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=1)
    if training:
        sampler = SequenceBatchSampler(seq_ids=dataset.index[:, 0], batch_size=batch_size, seed=seed, drop_last=False)
        return torch.utils.data.DataLoader(dataset, batch_sampler=sampler, **kwargs)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, **kwargs)


def evaluate_cache(architecture: str, cfg: Any, model: torch.nn.Module, stats: TorchNormalizationStats,
                   device: torch.device, split: str, manifest: dict[str, Any], fold: str) -> Path:
    target = cfg.predictions_dir / f"{split}_cache.npz"
    checkpoint_hash = file_hash(cfg.checkpoints_dir / "best.pt")
    if target.exists():
        cached = TrajectoryCache.load(target)
        if str(cached.arrays["checkpoint_sha256"].item()) != checkpoint_hash:
            raise ValueError("Cached predictions belong to a different checkpoint")
        identifiers = np.stack([cached.arrays[key] for key in ("seq_id", "person_idx", "frame_idx")], axis=-1)
        expected = np.load(campaign_output_dir(manifest) / "populations" / f"{fold}_{split}.npy", allow_pickle=False)
        if not np.array_equal(identifiers, expected):
            raise ValueError("Cached evaluation population changed")
        return target
    dataset = make_dataset(architecture, cfg, split, manifest)
    loader = make_loader(dataset, cfg.eval.batch_size, cfg.eval.num_workers, cfg.seed, False, device)
    kwargs = dict(stats=stats, device=device, prediction_mode="delta", save_predictions_npz=True, save_predictions_csv=False)
    if architecture == "mlp":
        outputs = Evaluator(**kwargs).evaluate_split(model=model, dataloader=loader, out_dir=cfg.predictions_dir, split_name=split)
    else:
        outputs, _ = TemporalEvaluator(**kwargs, aggregation=manifest["comparison"]["context"]["fusion"]).evaluate_split(
            model=model, dataloader=loader, out_dir=cfg.predictions_dir, split_name=split,
            min_in_image_joints_ratio=cfg.dataset.min_in_image_joints_ratio,
            min_bbox_width_px=cfg.dataset.min_bbox_width_px, min_bbox_height_px=cfg.dataset.min_bbox_height_px,
            min_bbox_margin_px=cfg.dataset.min_bbox_margin_px)
    cache = build_trajectory_cache(outputs.predictions_npz_path, cfg.data_dir, split,
                                   timeline_dir=campaign_output_dir(manifest) / "timelines")
    a = cache.arrays
    ids = np.stack([a["seq_id"], a["person_idx"], a["frame_idx"]], axis=-1)
    expected = np.load(campaign_output_dir(manifest) / "populations" / f"{fold}_{split}.npy", allow_pickle=False)
    if not np.array_equal(ids, expected):
        raise AssertionError(f"{cfg.run_name}/{split}: changed evaluation population ({len(ids)} vs {len(expected)}); "
                             "no silent removal of uncovered/non-finite predictions is permitted")
    cache.arrays["checkpoint_sha256"] = np.asarray(checkpoint_hash)
    cache.save(target)
    return target


def select_architectures(manifest_path: Path) -> dict[str, Any]:
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    output = campaign_output_dir(manifest)
    selections = {}
    for fold in plan["folds"]:
        selections[fold] = {}
        for arch in ARCHITECTURES:
            candidates = []
            for run in plan["search_runs"]:
                if run["fold"] == fold and run["architecture"] == arch:
                    result = json.loads((output / "states" / f"{run['run_id']}.json").read_text())
                    if not completion_is_current(result) or result["plan_hash"] != plan["plan_hash"] or result["source_split"] != "valid":
                        raise ValueError("Search is incomplete or has stale validation provenance")
                    config_hash = canonical_hash(yaml.safe_load(Path(run["config_path"]).read_text()))
                    if config_hash != run["config_hash"] or result["config_hash"] != run["config_hash"]:
                        raise ValueError("Frozen search configuration changed before selection")
                    candidates.append(result)
            chosen = min(candidates, key=lambda item: item["valid_world_root_error_m"])
            selections[fold][arch] = {"source_run": chosen["run_id"], "source_config": chosen["config_path"],
                                      "source_config_hash": chosen["config_hash"],
                                      "valid_world_root_error_m": chosen["valid_world_root_error_m"],
                                      "source_split": "valid", "trials": len(candidates),
                                      "gpu_hours": sum(c["gpu_hours"] for c in candidates)}
    target = output / "selected.json"
    result = {"plan_hash": plan["plan_hash"], "selection_metric": plan["selection_metric"], "selections": selections}
    if target.exists():
        previous = json.loads(target.read_text())
        comparable = copy.deepcopy(result)
        for fold in selections:
            for arch in ARCHITECTURES:
                # Recovery of a missing validation cache can add reservation
                # time, but cannot change the frozen model decision.
                comparable["selections"][fold][arch]["gpu_hours"] = previous["selections"][fold][arch]["gpu_hours"]
        if previous != comparable:
            raise ValueError("Frozen model selection changed; use a new campaign")
        return previous
    write_json_atomic(target, result)
    return result


def _run_task(manifest_path: Path, phase: str, index: int, *, device_override: str | None = None) -> dict[str, Any]:
    started = time.monotonic()
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    output = campaign_output_dir(manifest)
    audit = json.loads((output / "prepared.json").read_text())
    if audit["plan_hash"] != plan["plan_hash"]:
        raise ValueError("Preprocessing has a stale fold/data manifest")
    run = plan[f"{phase}_runs"][index]
    run_id, fold, arch = run["run_id"], run["fold"], run["architecture"]
    state_path = output / "states" / f"{run_id}.json"
    settings, budget = manifest["comparison"], manifest["comparison"]["budget"][phase]
    if phase == "search":
        config_path = Path(run["config_path"])
    else:
        selected = json.loads((output / "selected.json").read_text())
        if selected["plan_hash"] != plan["plan_hash"]:
            raise ValueError("Model hyperparameters have not been frozen for this plan")
        choice = selected["selections"][fold][arch]
        config = copy.deepcopy(yaml.safe_load(Path(choice["source_config"]).read_text()))
        source_run = next(item for item in plan["search_runs"] if item["run_id"] == choice["source_run"])
        if (source_run["fold"], source_run["architecture"]) != (fold, arch):
            raise ValueError("Selected hyperparameters belong to a different fold/architecture")
        if canonical_hash(config) != choice["source_config_hash"] or choice["source_config_hash"] != source_run["config_hash"]:
            raise ValueError("Selected search configuration changed before final training")
        config.update(run_name=run_id, seed=run["seed"])
        config["training"].update(epochs=int(budget["epochs"]), early_stopping_patience=int(budget["patience"]))
        config["eval"]["splits"] = ["valid", "test"]
        config_path = output / "configs" / f"{run_id}.yaml"
        content = yaml.safe_dump(config, sort_keys=False)
        if config_path.exists() and config_path.read_text() != content:
            raise ValueError("Final run config changed")
        config_path.write_text(content)
    payload = yaml.safe_load(config_path.read_text())
    config_hash = canonical_hash(payload)
    if phase == "search" and config_hash != run["config_hash"]:
        raise ValueError("Frozen search configuration changed")
    existing: dict[str, Any] = {}
    if state_path.exists():
        existing = json.loads(state_path.read_text())
        if existing["plan_hash"] != plan["plan_hash"] or existing["config_hash"] != config_hash:
            raise ValueError("Existing artifacts have different experiment provenance")
    cfg = load_config(arch, config_path)
    verify_populations(output, audit, fold)
    stats_path = cfg.normalization_stats_path
    if file_hash(stats_path) != audit["populations"][fold]["normalization_stats_sha256"]:
        raise ValueError("Fold normalization statistics changed after preparation")
    feature_dir, root_dir = fold_data_dirs(manifest, fold)
    for path, expected in audit.get("derived_files", {}).items():
        file_path = Path(path)
        if file_path.is_relative_to(feature_dir) or file_path.is_relative_to(root_dir):
            stat = file_path.stat()
            if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != expected:
                raise ValueError(f"Prepared fold data changed: {path}")
    for sequence in plan["folds"][fold]["sequences"]["train"] + plan["folds"][fold]["sequences"]["valid"] + plan["folds"][fold]["sequences"]["test"]:
        if file_hash(output / "timelines" / f"{sequence}.npz") != audit["timelines"][sequence]["sha256"]:
            raise ValueError(f"Timeline/boundaries changed after preparation: {sequence}")
    if completion_is_current(existing):
        print(f"[skip] {run_id}: complete")
        return existing
    summary_path = cfg.eval_reports_dir / "train_summary.json"
    checkpoint = cfg.checkpoints_dir / "best.pt"
    if summary_path.exists() and not checkpoint.exists():
        raise ValueError("Completed training checkpoint is missing; restore best.pt or use a new campaign")
    if summary_path.exists() and file_hash(checkpoint) != json.loads(summary_path.read_text())["checkpoint_sha256"]:
        raise ValueError("Training checkpoint changed after validation selection")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(int(run["seed"]), deterministic=True)
    torch.use_deterministic_algorithms(True)
    device = get_device(device_override or cfg.device)
    if device_override is None and device.type != "cuda":
        raise RuntimeError("This campaign requires CUDA; CPU is only available through an explicit test override")
    stats = TorchNormalizationStats.load(stats_path)
    model = build_model(arch, cfg)
    state = {**run, "status": "running", "plan_hash": plan["plan_hash"], "config_hash": config_hash,
             "config_path": str(config_path), "source_split": "valid", "device": str(device),
             "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
             "torch_version": torch.__version__, "host": socket.gethostname(),
             "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "budget": budget,
             "parameters": sum(p.numel() for p in model.parameters()),
             "normalization_stats_sha256": file_hash(stats_path),
             "input_dim": infer_input_dim(cfg.input_config), "training_from_scratch": True}
    previous_hours = float(existing.get("gpu_hours", 0))
    previous_training_seconds = float(existing.get("training_seconds_total", 0))
    state.update(gpu_hours=previous_hours, training_seconds_total=previous_training_seconds,
                 attempts=int(existing.get("attempts", 0)) + 1)
    write_json_atomic(state_path, state)
    try:
        cfg.eval_reports_dir.mkdir(parents=True, exist_ok=True)
        used_path = cfg.eval_reports_dir / "config_used.yaml"
        if used_path.exists() and used_path.read_text() != config_path.read_text():
            raise ValueError("Checkpoint config differs from the frozen run")
        used_path.write_text(config_path.read_text())
        if not (summary_path.exists() and checkpoint.exists()):
            # Interrupted runs restart from zero, using the remaining recorded
            # budget. Completed training is reused for missing evaluation only.
            remaining_hours = float(budget["max_hours"]) - previous_training_seconds / 3600
            if remaining_hours <= 0:
                raise RuntimeError("Training budget exhausted; choose an explicit new campaign to add compute")
            for partial_checkpoint in (checkpoint, cfg.checkpoints_dir / "last.pt"):
                if partial_checkpoint.exists():
                    partial_checkpoint.unlink()
            log = cfg.eval_reports_dir / "train_log.csv"
            if log.exists():
                log.unlink()
            # A new checkpoint cannot inherit predictions or filters from an
            # interrupted training attempt.
            for stale in (cfg.eval_reports_dir / "filters.json", cfg.eval_reports_dir / "metrics.json",
                          *cfg.predictions_dir.glob("*.npz")):
                if stale.exists():
                    stale.unlink()
            train_ds, valid_ds = [make_dataset(arch, cfg, split, manifest) for split in ("train", "valid")]
            if not len(train_ds) or not len(valid_ds):
                raise ValueError("Empty train/validation population")
            train_loader = make_loader(train_ds, cfg.training.batch_size, cfg.training.num_workers, cfg.seed, True, device)
            valid_loader = make_loader(valid_ds, cfg.eval.batch_size, cfg.eval.num_workers, cfg.seed, False, device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
            arguments = dict(model=model, optimizer=optimizer, train_loader=train_loader, valid_loader=valid_loader,
                             device=device, stats=stats, epochs=cfg.training.epochs, grad_clip_norm=1.0,
                             early_stopping_patience=cfg.training.early_stopping_patience, w_root=1.0,
                             root_axis_weights=[1.0, 1.0, 1.0], w_cam3d=0.0, w_proj=0.0, prediction_mode="delta",
                             checkpoints_dir=cfg.checkpoints_dir, train_log_csv=log,
                             max_duration_seconds=remaining_hours * 3600)
            if arch != "mlp":
                arguments.update(w_root_vel=0.0, w_root_acc=0.0,
                                 aggregation=settings["context"]["fusion"],
                                 min_in_image_joints_ratio=cfg.dataset.min_in_image_joints_ratio,
                                 min_bbox_width_px=cfg.dataset.min_bbox_width_px,
                                 min_bbox_height_px=cfg.dataset.min_bbox_height_px,
                                 min_bbox_margin_px=cfg.dataset.min_bbox_margin_px)
            training_started = time.monotonic()
            try:
                trained = (train if arch == "mlp" else train_temporal_root)(**arguments)
            finally:
                state["training_seconds_total"] += time.monotonic() - training_started
                write_json_atomic(state_path, state)
            if not checkpoint.exists() or trained.best_epoch < 0:
                raise RuntimeError("No finite validation checkpoint was produced")
            write_json_atomic(summary_path, {"best_epoch": trained.best_epoch, "last_epoch": trained.epoch,
                                            "best_world_root_error_mean_m": trained.best_root_error_mean_m,
                                            "training_seconds": trained.elapsed_seconds, "stop_reason": trained.stop_reason,
                                            "training_from_scratch": True, "seed": cfg.seed,
                                            "checkpoint_sha256": file_hash(checkpoint)})
            del train_loader, valid_loader, train_ds, valid_ds, optimizer, arguments
        state["train_summary"] = json.loads(summary_path.read_text())
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
        model.to(device).eval()
        valid_path = evaluate_cache(arch, cfg, model, stats, device, "valid", manifest, fold)
        validation = TrajectoryCache.load(valid_path)
        state["valid_world_root_error_m"] = validation.root_score(validation.arrays["root_world_pred_m"])
        artifacts = [summary_path, checkpoint, valid_path]
        if phase == "final":
            filter_path = cfg.eval_reports_dir / "filters.json"
            smoothing_start = time.monotonic()
            if filter_path.exists():
                filters = json.loads(filter_path.read_text())
                if filters["source_cache_sha256"] != file_hash(valid_path) or filters["search"] != settings["smoothing"]:
                    raise ValueError("Frozen filter validation cache/settings changed")
            else:
                filters = fit_filters(valid_path, settings["smoothing"], filter_path)
            state["filter_tuning_seconds"] = time.monotonic() - smoothing_start
            # Test inference and metrics start only after family/parameters freeze.
            test_path = evaluate_cache(arch, cfg, model, stats, device, "test", manifest, fold)
            test_cache = TrajectoryCache.load(test_path)
            variants = {family: row["filter"] for family, row in filters["families"].items()}
            variants["selected_filter"] = filters["selected_filter"]
            metrics: dict[str, Any] = {"filters_sha256": file_hash(filter_path), "splits": {}}
            for split, cache in (("valid", validation), ("test", test_cache)):
                metrics["splits"][split] = {}
                for variant, specification in variants.items():
                    smoother = SmoothingConfig.from_dict(specification)
                    roots = cache.filtered(smoother)
                    measured = cache.metrics(roots, max_gap_s=smoother.max_gap_s)
                    metrics["splits"][split][variant] = {**measured, "filter": smoother.to_dict(),
                                                         "pipeline_causal": arch == "mlp" and smoother.causal}
                    if split == "test":
                        saved = {key: cache.arrays[key] for key in ("seq_names", "seq_id", "person_idx", "frame_idx", "timestamps_s", "observed_mask", "valid_joints", "reset_mask")}
                        saved.update(root_world_pred_m=roots, root_world_raw_m=cache.arrays["root_world_pred_m"],
                                     joints_pred_world_m=cache.reconstruct_joints(roots),
                                     sam_rel_world_m=cache.arrays["sam_rel_world_m"],
                                     smoothing_json=np.asarray(json.dumps(smoother.to_dict())))
                        prediction_path = cfg.predictions_dir / f"test_{variant}_world_predictions.npz"
                        TrajectoryCache(saved).save(prediction_path)
                        artifacts.append(prediction_path)
            metrics_path = cfg.eval_reports_dir / "metrics.json"
            write_json_atomic(metrics_path, metrics)
            artifacts.extend((filter_path, test_path, metrics_path))
            state["test_population_sha256"] = audit["populations"][fold]["test"]["sha256"]
            state["filters_path"] = str(filter_path)
        state["status"] = "complete"
        state["artifact_fingerprints"] = record_artifacts(artifacts)
    except BaseException as error:
        state["status"] = "failed"
        state["error"] = repr(error)
        raise
    finally:
        state["duration_seconds"] = time.monotonic() - started
        state["gpu_hours"] = previous_hours + (state["duration_seconds"] / 3600 if device.type == "cuda" else 0.0)
        write_json_atomic(state_path, state)
    return state


def run_task(manifest_path: Path, phase: str, index: int, *, device_override: str | None = None) -> dict[str, Any]:
    if phase not in {"search", "final"}:
        raise ValueError("Training phase must be search or final")
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    runs = plan[f"{phase}_runs"]
    if not 0 <= index < len(runs):
        raise IndexError(f"Task index {index} is outside the frozen {phase} array")
    lock_path = campaign_output_dir(manifest) / "states" / f"{runs[index]['run_id']}.lock"
    lock_path.parent.mkdir(exist_ok=True)
    def terminated(signum: int, frame: Any) -> None:
        raise RuntimeError(f"Slurm termination signal {signum}")
    previous_handler = signal.signal(signal.SIGTERM, terminated)
    try:
        with lock_path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("This run is already executing; duplicate submissions are refused") from error
            return _run_task(manifest_path, phase, index, device_override=device_override)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
