"""Isolated campaign trainer using aggregated raw world-space validation."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from field_converter.evaluation.temporal_evaluator import TemporalEvaluator
from field_converter.models.temporal import forward_temporal_root_model
from field_converter.training.prediction import apply_prediction_mode
from field_converter.training.samplers import SequenceBatchSampler
from field_converter.utils.normalization import TorchNormalizationStats

from .losses import LossConfig, campaign_loss


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_checkpoint(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _device_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def _model_prediction(model: nn.Module, batch: dict[str, Any], prediction_mode: str) -> torch.Tensor:
    result = forward_temporal_root_model(model, batch["x"].float(), valid_mask=batch["valid_mask"]).float()
    if result.shape != batch["root_gt"].shape or not bool(torch.isfinite(result).all()):
        raise FloatingPointError(f"Nonfinite predictions or wrong model output shape: {tuple(result.shape)}")
    return apply_prediction_mode(result, batch, prediction_mode=prediction_mode)


def _optimizer(model: nn.Module, options: dict[str, Any]) -> torch.optim.AdamW:
    lr = float(options.get("lr", 1e-3))
    decay = float(options.get("weight_decay", 1e-4))
    factor = float(options.get("frame_lr_factor", 1.0))
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(decay) or decay < 0 or not math.isfinite(factor) or factor <= 0:
        raise ValueError("lr/frame_lr_factor must be positive; weight_decay must be nonnegative")
    frame = getattr(model, "frame_model", None)
    if frame is not None and factor != 1:
        frame_ids = {id(p) for p in frame.parameters()}
        frame_params = [p for p in model.parameters() if id(p) in frame_ids]
        other_params = [p for p in model.parameters() if id(p) not in frame_ids]
        groups = [{"params": frame_params, "lr": lr * factor}]
        if other_params:
            groups.append({"params": other_params, "lr": lr})
        return torch.optim.AdamW(groups, lr=lr, weight_decay=decay)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)


def _rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    numpy_serialized = [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]
    return {"torch": torch.get_rng_state(), "numpy": numpy_serialized, "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"].cpu())
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def train_campaign(*, model: nn.Module, train_loader: DataLoader, valid_loader: DataLoader,
                   stats: TorchNormalizationStats, config: dict[str, Any], out_dir: Path,
                   device: torch.device | str, prediction_mode: str = "delta",
                   checkpoint_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train and save best.pt/last.pt, history.csv and training_state.json.

    Validation uses full deterministic windows, never central loss weights or
    filters, and early stopping uses aggregated raw world root error. Dataset
    phase changes rebuild the grouped sampler before each worker iterator.
    Resume restores optimizer, scheduler and RNG at completed epoch boundaries.
    """
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for loader, expected in ((train_loader, "train"), (valid_loader, "valid")):
        if getattr(loader.dataset, "split", expected) != expected:
            raise ValueError(f"Training requires {expected} data, never the test split")
    if getattr(valid_loader.dataset, "random_phase", False) or getattr(valid_loader.dataset, "paired_windows", False):
        raise ValueError("Validation must use fixed unpaired windows")
    if getattr(train_loader.dataset, "random_phase", False) and train_loader.persistent_workers:
        raise ValueError("Random window phase requires persistent_workers=False")
    if not len(train_loader.dataset) or not len(valid_loader.dataset):
        raise ValueError("Empty training or validation population")
    training = config.get("training", {})
    optim_options = config.get("optimizer", {})
    loss_config = LossConfig.from_dict(config.get("loss", {}))
    if loss_config.consistency and not getattr(train_loader.dataset, "paired_windows", False):
        raise ValueError("Nonzero consistency weight requires paired_windows=True")
    epochs = int(training.get("epochs", 100))
    patience = int(training.get("early_stopping_patience", 10))
    min_delta = float(training.get("min_delta_m", 0.0))
    budget = training.get("max_duration_seconds")
    budget = float(budget) if budget is not None else None
    attempt_budget = training.get("remaining_duration_seconds")
    attempt_budget = float(attempt_budget) if attempt_budget is not None else None
    grad_clip = training.get("grad_clip_norm", 1.0)
    if epochs < 1 or patience < 0 or min_delta < 0 or (budget is not None and (budget <= 0 or not math.isfinite(budget))):
        raise ValueError("Invalid epoch, patience, minimum improvement or time budget")
    if attempt_budget is not None and (attempt_budget <= 0 or not math.isfinite(attempt_budget)):
        raise ValueError("remaining_duration_seconds must be positive and finite")
    if grad_clip is not None and (not math.isfinite(float(grad_clip)) or float(grad_clip) <= 0):
        raise ValueError("grad_clip_norm must be positive or null")
    model.to(device)
    stats_device = stats.to(device)
    optimizer = _optimizer(model, optim_options)
    schedule = optim_options.get("schedule", "none")
    warmup = int(optim_options.get("warmup_epochs", 0))
    floor = float(optim_options.get("min_lr_ratio", 0.05))
    if schedule not in {"none", "warmup_cosine"} or warmup < 0 or not 0 <= floor <= 1:
        raise ValueError("Invalid learning rate schedule")

    def lr_multiplier(index: int) -> float:
        if index < warmup:
            return (index + 1) / max(warmup, 1)
        progress = min(1.0, max(0.0, (index - warmup) / max(1, epochs - warmup - 1)))
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier) if schedule == "warmup_cosine" else None
    evaluator = TemporalEvaluator(stats=stats.to("cpu"), device=device, save_predictions_npz=False,
                                  prediction_mode=prediction_mode, aggregation=config.get("fusion", "nearest_center"),
                                  timeline_dir=getattr(valid_loader.dataset, "timeline_dir", None))
    state = {"best_epoch": -1, "last_epoch": 0, "best_root_error_mean_m": None,
             "epochs_since_improve": 0, "training_seconds": 0.0, "stop_reason": "max_epochs"}
    metadata = dict(checkpoint_metadata or {})
    metadata["prediction_mode"] = prediction_mode
    resume = training.get("resume_checkpoint")
    start_epoch = 1
    if resume:
        payload = torch.load(Path(resume), map_location=device, weights_only=False)
        # Resume only locally generated checkpoints with the same experiment recipe.
        runtime_keys = {"resume_checkpoint", "remaining_duration_seconds"}
        expected = {**config, "training": {k: v for k, v in training.items() if k not in runtime_keys}}
        previous = {**payload["campaign_config"], "training": {k: v for k, v in payload["campaign_config"].get("training", {}).items() if k not in runtime_keys}}
        if previous != expected or payload.get("checkpoint_metadata") != metadata:
            raise ValueError("Resume checkpoint belongs to another campaign configuration")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        state.update(payload["training_state"])
        _restore_rng(payload["rng_state"])
        start_epoch = state["last_epoch"] + 1
        state["stop_reason"] = "max_epochs"
    completed_seconds = float(state["training_seconds"])
    started = time.monotonic()
    history_path = out_dir / "history.csv"
    columns = ["epoch", "train_seconds", "validation_seconds", "batches", "learning_rate", "position", "velocity",
               "acceleration", "consistency", "cam3d", "reprojection", "total", "valid_world_root_error_mean_m"]
    history_mode = "a" if resume else "w"
    freeze_epochs = int(training.get("freeze_frame_epochs", 0))
    if freeze_epochs < 0:
        raise ValueError("freeze_frame_epochs must be nonnegative")
    frame_model = getattr(model, "frame_model", None)
    permanently_frozen = bool(getattr(model, "freeze_frame_encoder", False))
    if freeze_epochs and (frame_model is None or not hasattr(model, "temporal_model")):
        raise ValueError("freeze_frame_epochs requires a pretrained temporal refinement model")

    def time_exhausted() -> bool:
        invocation_seconds = time.monotonic() - started
        return ((budget is not None and completed_seconds + invocation_seconds >= budget)
                or (attempt_budget is not None and invocation_seconds >= attempt_budget))

    def checkpoint() -> dict[str, Any]:
        return {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "training_state": dict(state), "rng_state": _rng_state(), "campaign_config": config,
                "checkpoint_metadata": metadata, "epoch": state["last_epoch"], **metadata}

    with history_path.open(history_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if history_mode == "w" or history_path.stat().st_size == 0:
            writer.writeheader()
        for epoch in range(start_epoch, epochs + 1):
            if time_exhausted():
                state["stop_reason"] = "time_budget"
                break
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch - 1)
            sampler = train_loader.batch_sampler
            if isinstance(sampler, SequenceBatchSampler):
                sampler.seq_ids = train_loader.dataset.index[:, 0]
                sampler.__post_init__()
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            if frame_model is not None and freeze_epochs and not permanently_frozen:
                frame_model.requires_grad_(epoch > freeze_epochs)
            model.train()
            if frame_model is not None and (permanently_frozen or epoch <= freeze_epochs):
                frame_model.eval()
            sums = {name: 0.0 for name in ("position", "velocity", "acceleration", "consistency", "cam3d", "reprojection", "total")}
            batches = 0
            partial = False
            train_start = time.monotonic()
            learning_rate_used = optimizer.param_groups[-1]["lr"]
            for batch in train_loader:
                if batches and time_exhausted():
                    partial = True
                    break
                batch = _device_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                prediction = _model_prediction(model, batch, prediction_mode)
                pair_prediction = None
                if loss_config.consistency:
                    paired = {key[5:]: value for key, value in batch.items() if key.startswith("pair_") and key != "pair_is_distinct"}
                    pair_prediction = _model_prediction(model, paired, prediction_mode)
                losses = campaign_loss(prediction, batch, stats_device, loss_config, pair_prediction)
                if not bool(torch.isfinite(losses["total"])):
                    raise FloatingPointError("Campaign loss is nonfinite")
                losses["total"].backward()
                # Checking norm also catches invalid gradients from otherwise finite projections.
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip) if grad_clip is not None else float("inf"),
                                               error_if_nonfinite=True)
                optimizer.step()
                batches += 1
                for key in sums:
                    sums[key] += float(losses[key].detach())
            train_seconds = time.monotonic() - train_start
            if not batches:
                raise ValueError("Training loader produced no batches")
            validation_start = time.monotonic()
            ds = valid_loader.dataset
            outputs, _ = evaluator.evaluate_split(model=model, dataloader=valid_loader, out_dir=out_dir / "validation",
                split_name="valid", min_in_image_joints_ratio=getattr(ds, "min_in_image_joints_ratio", None),
                min_bbox_width_px=getattr(ds, "min_bbox_width_px", None), min_bbox_height_px=getattr(ds, "min_bbox_height_px", None),
                min_bbox_margin_px=getattr(ds, "min_bbox_margin_px", None))
            validation_seconds = time.monotonic() - validation_start
            metric = float(outputs.metrics.get("world_root_error_mean_m", outputs.metrics["root_error_mean_m"]))
            if not math.isfinite(metric):
                raise FloatingPointError("Validation root error is nonfinite")
            state["last_epoch"] = epoch
            state["training_seconds"] = completed_seconds + time.monotonic() - started
            improved = state["best_root_error_mean_m"] is None or metric < state["best_root_error_mean_m"] - min_delta
            if improved:
                state.update(best_epoch=epoch, best_root_error_mean_m=metric, epochs_since_improve=0)
            else:
                state["epochs_since_improve"] += 1
            if scheduler is not None:
                scheduler.step()
            if partial:
                state["stop_reason"] = "time_budget_partial_epoch"
            elif patience and state["epochs_since_improve"] >= patience:
                state["stop_reason"] = "early_stopping"
            writer.writerow({"epoch": epoch, "train_seconds": train_seconds, "validation_seconds": validation_seconds,
                "batches": batches, "learning_rate": learning_rate_used,
                **{key: value / batches for key, value in sums.items()}, "valid_world_root_error_mean_m": metric})
            handle.flush()
            if improved:
                _atomic_checkpoint(out_dir / "best.pt", checkpoint())
            _atomic_checkpoint(out_dir / "last.pt", checkpoint())
            _atomic_json(out_dir / "training_state.json", state)
            print(f"epoch={epoch} raw_world_root_m={metric:.6f} best_m={state['best_root_error_mean_m']:.6f} "
                  f"train_s={train_seconds:.1f} validation_s={validation_seconds:.1f}", flush=True)
            if state["stop_reason"] in {"early_stopping", "time_budget_partial_epoch"}:
                break
    state["training_seconds"] = completed_seconds + time.monotonic() - started
    if state["best_epoch"] < 0:
        raise RuntimeError("Time budget expired without a validated checkpoint")
    _atomic_json(out_dir / "training_state.json", state)
    return state
