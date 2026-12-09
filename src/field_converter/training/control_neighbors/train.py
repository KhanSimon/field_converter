"""Train + evaluate one run of the neighbor-observation control.

Usage:
    PYTHONPATH=src python -m field_converter.training.control_neighbors.train --config <yaml>

Matched protocol for A ("neighbors") and B ("center_repeat"):
- same RootTCNRefiner architecture/parameter count, AdamW, grad clipping;
- centre-frame-only SmoothL1 position loss (axis-weighted), no velocity /
  acceleration / cam3d / projection term;
- same centre frames, same per-epoch phase subsampling, same seed;
- checkpoint selection on internal validation world root error (centre-only,
  one window per frame), same early stopping and caps;
- final evaluation of best.pt on valid and test, one window per evaluated
  frame (no overlap aggregation), per-frame world predictions saved for the
  offline smoothing selection (analyze.py).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import tempfile
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from field_converter.data_preparation.normalize import NormalizationStats
from field_converter.losses.temporal_losses import loss_root_masked_smooth_l1, masked_smooth_l1_axis_mean
from field_converter.models.root_tcn_refiner import RootTCNRefiner
from field_converter.training.control_neighbors.config import ControlRunConfig, load_control_config
from field_converter.training.control_neighbors.dataset import (
    CenterPhaseBatchSampler,
    CenterWindowDataset,
    collate_center,
)
from field_converter.training.control_neighbors.windows import cam_to_world_np
from field_converter.training.dataset import infer_input_dim
from field_converter.utils.io import ensure_dir, write_json
from field_converter.utils.torch_utils import get_device, seed_everything


def build_model(cfg: ControlRunConfig) -> RootTCNRefiner:
    m = cfg.run.model
    return RootTCNRefiner(
        input_dim=infer_input_dim(cfg.run.input_config),
        encoder_hidden_dims=m.encoder_hidden_dims,
        temporal_hidden_dim=m.temporal_hidden_dim,
        temporal_dilations=m.temporal_dilations,
        temporal_kernel_size=m.temporal_kernel_size,
        activation=m.activation,
        dropout=m.dropout,
        head_hidden_dims=m.head_hidden_dims,
    )


def make_dataset(cfg: ControlRunConfig, split: str, *, center_stride: int = 1) -> CenterWindowDataset:
    r = cfg.run
    return CenterWindowDataset(
        data_dir=r.data_dir,
        split=split,
        input_config=r.input_config,
        condition=cfg.control.condition,
        window_size=r.dataset.window_size,
        prediction_mode=r.prediction_mode,
        root_init_dir=r.root_init_dir,
        min_in_image_joints_ratio=r.dataset.min_in_image_joints_ratio,
        min_bbox_width_px=r.dataset.min_bbox_width_px,
        min_bbox_height_px=r.dataset.min_bbox_height_px,
        min_bbox_margin_px=r.dataset.min_bbox_margin_px,
        max_sequences=r.dataset.max_sequences,
        center_stride=center_stride,
        full_support_only=cfg.control.full_support_only,
    )


def center_prediction(model: torch.nn.Module, batch: Dict[str, Any], *, prediction_mode: str) -> torch.Tensor:
    """Model output at the centre window position (+ root init in delta mode)."""
    x = batch["x"]
    out = model(x)  # (B,W,3)
    center = out[:, x.shape[1] // 2, :]
    if prediction_mode == "delta":
        center = center + batch["root_init_norm"].to(center.dtype)
    return center


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


class SegmentDeadlineReached(Exception):
    """Compute allocation expired; the experiment remains resumable."""


@torch.no_grad()
def predict_centers(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    prediction_mode: str,
    max_windows: Optional[int] = None,
    deadline: float = float("inf"),
) -> Dict[str, np.ndarray]:
    model.eval()
    sid, pid, fr, pred = [], [], [], []
    n = 0
    for batch in loader:
        if time.time() >= deadline:
            raise SegmentDeadlineReached
        b = _to_device(batch, device)
        p = center_prediction(model, b, prediction_mode=prediction_mode).float().cpu().numpy()
        sid.append(batch["seq_id"].numpy())
        pid.append(batch["person_idx"].numpy())
        fr.append(batch["frame_idx"].numpy())
        pred.append(p)
        n += p.shape[0]
        if max_windows is not None and n >= max_windows:
            break
    if not pred:
        z = np.zeros((0,), np.int64)
        return {"seq_id": z, "person_idx": z, "frame_idx": z, "pred_norm": np.zeros((0, 3), np.float32)}
    return {
        "seq_id": np.concatenate(sid),
        "person_idx": np.concatenate(pid),
        "frame_idx": np.concatenate(fr),
        "pred_norm": np.concatenate(pred).astype(np.float32),
    }


def world_errors(ds: CenterWindowDataset, preds: Dict[str, np.ndarray], stats: NormalizationStats) -> Dict[str, np.ndarray]:
    """Denormalize centre predictions, convert to world, compare with world GT root."""
    mean_root = np.asarray(stats.mean_root, np.float64)
    std_root = np.asarray(stats.std_root, np.float64)
    N = preds["pred_norm"].shape[0]
    pred_w = np.full((N, 3), np.nan)
    gt_w = np.full((N, 3), np.nan)
    for s in np.unique(preds["seq_id"]):
        rows = np.flatnonzero(preds["seq_id"] == s)
        pl = ds.payload(int(s))
        p, t = preds["person_idx"][rows], preds["frame_idx"][rows]
        gt_cam = np.asarray(pl["Y_root_cam_gt"][p, t], np.float64) * std_root + mean_root
        pr_cam = preds["pred_norm"][rows].astype(np.float64) * std_root + mean_root
        R, tt = np.asarray(pl["R"][t]), np.asarray(pl["t"][t])
        pred_w[rows] = cam_to_world_np(pr_cam, R, tt)
        gt_w[rows] = cam_to_world_np(gt_cam, R, tt)
    err = np.linalg.norm(pred_w - gt_w, axis=-1)
    return {"pred_world": pred_w, "gt_world": gt_w, "err_world": err}


def summarize_errors(err: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(err)
    e = err[ok]
    if e.size == 0:
        return {"world_root_error_mean_m": float("nan"), "num_frames": 0, "num_nonfinite": int((~ok).sum())}
    return {
        "world_root_error_mean_m": float(e.mean()),
        "world_root_error_median_m": float(np.median(e)),
        "world_root_error_p90_m": float(np.quantile(e, 0.9)),
        "num_frames": int(e.size),
        "num_nonfinite": int((~ok).sum()),
    }


def _loader(ds: CenterWindowDataset, *, batch_size: int, num_workers: int, pin: bool, batch_sampler=None) -> DataLoader:
    kw: Dict[str, Any] = {"num_workers": num_workers, "pin_memory": pin, "collate_fn": collate_center}
    if num_workers > 0:
        kw.update({"persistent_workers": True, "prefetch_factor": 1})
    if batch_sampler is not None:
        return DataLoader(ds, batch_sampler=batch_sampler, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, **kw)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


RESUMABLE_EXIT_CODE = 75


def atomic_save(value: Any, path: Path) -> None:
    """Publish a complete checkpoint, never a partially written file."""
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(value, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def rng_state() -> Dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def segment_deadline(start: float, duration: Optional[float]) -> float:
    # This limits a compute segment, never the experiment's epoch/patience rule.
    end = os.environ.get("SLURM_JOB_END_TIME") or os.environ.get("CONTROL_JOB_END_TIME")
    deadlines = [float(end)] if end else []
    if duration is not None:
        deadlines.append(start + duration)
    margin = float(os.environ.get("CONTROL_CHECKPOINT_MARGIN_SECONDS", "600"))
    return min(deadlines) - margin if deadlines else float("inf")


def run(config_path: Path) -> Dict[str, Any]:
    cfg = load_control_config(config_path)
    r, c = cfg.run, cfg.control
    seed_everything(r.seed, deterministic=False)
    device = get_device(r.device)
    pin = device.type == "cuda"

    out_reports = Path(r.eval_reports_dir)
    ensure_dir(out_reports)
    ensure_dir(r.checkpoints_dir)
    ensure_dir(r.predictions_dir)
    shutil.copyfile(config_path, out_reports / "config_used.yaml")

    stats = NormalizationStats.load(r.normalization_stats_path)

    t0 = time.time()
    train_ds = make_dataset(cfg, "train")
    valid_sel_ds = make_dataset(cfg, "valid", center_stride=c.valid_center_stride)
    sampler = CenterPhaseBatchSampler(
        seq_ids=train_ds.index[:, 0],
        frames=train_ds.index[:, 2],
        batch_size=r.training.batch_size,
        stride=c.train_center_stride,
        seed=r.seed,
    )
    train_loader = _loader(train_ds, batch_size=r.training.batch_size, num_workers=r.training.num_workers, pin=pin, batch_sampler=sampler)
    valid_loader = _loader(valid_sel_ds, batch_size=r.eval.batch_size, num_workers=r.eval.num_workers, pin=pin)

    model = build_model(cfg).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.AdamW(model.parameters(), lr=r.optimizer.lr, weight_decay=r.optimizer.weight_decay)
    axis_w = r.loss_weights.root_axis_weights
    w_root = float(r.loss_weights.root)

    log_path = out_reports / "train_log.csv"
    fields = [
        "epoch", "phase", "train_windows", "train_batches", "train_loss_root", "train_loss_root_x",
        "train_loss_root_y", "train_loss_root_z", "valid_world_root_error_mean_m", "valid_world_root_error_median_m",
        "valid_frames", "epoch_seconds", "elapsed_seconds", "improved", "lr", "patience", "best", "best_epoch", "updates",
        "slurm_job_id", "slurm_array_task_id", "slurm_restart_count",
    ]
    best, best_epoch, since = float("inf"), -1, 0
    stop_reason = "max_epochs"
    epochs_done = 0
    train_start = time.time()
    deadline = segment_deadline(train_start, c.max_duration_seconds)
    resume_path = r.checkpoints_dir / "resume_state.pt"
    marker = out_reports / "interrupted_resumable.json"
    updates, accumulated = 0, 0.0
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        epochs_done, updates = saved["epoch"], saved["updates"]
        best, best_epoch, since = saved["best"], saved["best_epoch"], saved["patience"]
        accumulated = saved["elapsed_seconds"]
        if saved["sampler_seed"] != sampler.seed or saved["sampler_stride"] != sampler.stride:
            raise ValueError("Sampler configuration differs from resume checkpoint")
        sampler.set_epoch(saved["sampler_epoch"])
        atomic_save({"epoch": epochs_done, "model_state_dict": model.state_dict()},
                    r.checkpoints_dir / "last.pt")
        # Persistent loaders consume a base seed only on their first iterator.
        # Recreate those iterators before restoring the checkpoint RNG stream.
        for loader in (train_loader, valid_loader):
            if epochs_done > 0 and loader.persistent_workers:
                iter(loader)
        restore_rng(saved["rng"])
        # A crash between CSV flush and checkpoint publication must not duplicate epochs.
        if log_path.exists():
            with log_path.open(newline="", encoding="utf-8") as old:
                rows = [row for row in csv.DictReader(old) if int(row["epoch"]) <= epochs_done]
            with log_path.open(newline="", encoding="utf-8") as old:
                needs_repair = len(list(csv.DictReader(old))) != len(rows)
            if needs_repair:
                with log_path.open("w", newline="", encoding="utf-8") as old:
                    writer = csv.DictWriter(old, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
    if not resume_path.exists():
        atomic_save({"model_state_dict": model.state_dict(),
                     "optimizer_state_dict": optimizer.state_dict(), "epoch": 0,
                     "updates": 0, "best": best, "best_epoch": best_epoch,
                     "patience": since, "rng": rng_state(), "sampler_epoch": 0, "sampler_seed": sampler.seed, "sampler_stride": sampler.stride,
                     "elapsed_seconds": 0.0, "best_checkpoint": None}, resume_path)
    elif saved.get("best_checkpoint") is not None:
        atomic_save(saved["best_checkpoint"], r.checkpoints_dir / "best.pt")
    else:
        # No best was committed: a best.pt from an uncommitted epoch must not survive.
        (r.checkpoints_dir / "best.pt").unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    (out_reports / "state.json").unlink(missing_ok=True)

    def interrupted() -> Dict[str, Any]:
        # If interrupted inside an epoch, replay it from the last committed RNG /
        # optimizer state. Count the consumed compute time, but no partial updates.
        committed = torch.load(resume_path, map_location="cpu", weights_only=False)
        committed["elapsed_seconds"] = accumulated + time.time() - train_start
        atomic_save(committed, resume_path)
        write_json(marker, {"epoch": epochs_done, "resume_state": str(resume_path),
                            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                            "reason": "segment_deadline"})
        return {"interrupted_resumable": True}

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        for epoch in range(epochs_done + 1, int(r.training.epochs) + 1):
            if r.training.early_stopping_patience > 0 and since >= r.training.early_stopping_patience:
                stop_reason = "early_stopping"
                break
            if resume_path.exists() and time.time() >= deadline:
                return interrupted()
            es = time.time()
            sampler.set_epoch(epoch)
            model.train()
            n_b, n_w = 0, 0
            l_sum, ax_sum = 0.0, np.zeros(3)
            for batch in train_loader:
                if time.time() >= deadline:
                    return interrupted()
                b = _to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                pred = center_prediction(model, b, prediction_mode=r.prediction_mode).float()
                gt = b["root_gt"].float()
                vm = b["valid_center"]
                l_root = loss_root_masked_smooth_l1(pred, gt, vm, axis_weights=axis_w)
                loss = w_root * l_root  # position only: no vel/acc/cam3d/proj term
                loss.backward()
                if r.training.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(r.training.grad_clip_norm))
                optimizer.step()
                updates += 1
                l_sum += float(l_root.item())
                ax_sum += masked_smooth_l1_axis_mean(pred.detach(), gt, vm).cpu().numpy()
                n_b += 1
                n_w += int(pred.shape[0])
                if c.max_train_batches_per_epoch is not None and n_b >= c.max_train_batches_per_epoch:
                    break

            try:
                vp = predict_centers(model, valid_loader, device=device, prediction_mode=r.prediction_mode,
                                     max_windows=c.max_eval_windows, deadline=deadline)
            except SegmentDeadlineReached:
                return interrupted()
            vs = summarize_errors(world_errors(valid_sel_ds, vp, stats)["err_world"])
            v = vs["world_root_error_mean_m"]
            atomic_save({"epoch": epoch, "model_state_dict": model.state_dict()}, r.checkpoints_dir / "last.pt")
            improved = bool(np.isfinite(v) and v < best - 1e-9)
            if improved:
                best, best_epoch, since = v, epoch, 0
                atomic_save({"epoch": epoch, "valid_world_root_error_mean_m": v, "model_state_dict": model.state_dict()}, r.checkpoints_dir / "best.pt")
            else:
                since += 1
            epochs_done = epoch
            now = time.time()
            ep_s = now - es
            writer.writerow({
                "epoch": epoch, "phase": sampler.phase(), "train_windows": n_w, "train_batches": n_b,
                "train_loss_root": l_sum / max(1, n_b),
                "train_loss_root_x": ax_sum[0] / max(1, n_b), "train_loss_root_y": ax_sum[1] / max(1, n_b),
                "train_loss_root_z": ax_sum[2] / max(1, n_b),
                "valid_world_root_error_mean_m": v, "valid_world_root_error_median_m": vs.get("world_root_error_median_m", float("nan")),
                "valid_frames": vs["num_frames"], "epoch_seconds": ep_s, "elapsed_seconds": accumulated + now - train_start,
                "improved": int(improved), "lr": optimizer.param_groups[0]["lr"],
                "patience": since, "best": best, "best_epoch": best_epoch, "updates": updates,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT"),
            })
            f.flush()
            os.fsync(f.fileno())
            atomic_save({"model_state_dict": model.state_dict(),
                         "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
                         "updates": updates, "best": best, "best_epoch": best_epoch,
                         "patience": since, "rng": rng_state(), "sampler_epoch": sampler._epoch,
                         "sampler_seed": sampler.seed, "sampler_stride": sampler.stride,
                         "elapsed_seconds": accumulated + time.time() - train_start,
                         "best_checkpoint": torch.load(r.checkpoints_dir / "best.pt", map_location="cpu", weights_only=False)
                         if best_epoch >= 0 else None}, resume_path)
            print(f"[{c.condition}] epoch {epoch} loss={l_sum / max(1, n_b):.5f} valid_world={v:.5f} m ({ep_s:.1f}s)", flush=True)
            if r.training.early_stopping_patience > 0 and since >= r.training.early_stopping_patience:
                stop_reason = "early_stopping"
                break
            if epoch < int(r.training.epochs) and time.time() + ep_s >= deadline:
                return interrupted()
    if since >= r.training.early_stopping_patience > 0:
        stop_reason = "early_stopping"
    train_seconds = accumulated + time.time() - train_start
    if time.time() >= deadline:
        return interrupted()

    # ---- Final evaluation of best.pt, one window per evaluated frame.
    eval_start = time.time()
    ckpt = torch.load(r.checkpoints_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    metrics: Dict[str, Any] = {}
    final_inventory: Dict[str, Any] = {}
    for split in r.eval.splits:
        if time.time() >= deadline:
            return interrupted()
        ds = make_dataset(cfg, split, center_stride=1)
        dl = _loader(ds, batch_size=r.eval.batch_size, num_workers=r.eval.num_workers, pin=pin)
        try:
            p = predict_centers(model, dl, device=device, prediction_mode=r.prediction_mode,
                                max_windows=c.max_eval_windows, deadline=deadline)
        except SegmentDeadlineReached:
            return interrupted()
        w = world_errors(ds, p, stats)
        metrics[split] = summarize_errors(w["err_world"])
        metrics[split]["num_windows_index"] = int(len(ds))
        metrics[split]["inventory"] = ds.inventory
        final_inventory[split] = ds.inventory
        np.savez_compressed(
            r.predictions_dir / f"{split}_center_predictions.npz",
            sequences=np.array(ds.sequences, dtype=object),
            seq_id=p["seq_id"], person_idx=p["person_idx"], frame_idx=p["frame_idx"],
            pred_norm=p["pred_norm"], pred_world=w["pred_world"], gt_world=w["gt_world"], err_world=w["err_world"],
            condition=np.array(c.condition), run_name=np.array(r.run_name),
        )
    eval_seconds = time.time() - eval_start

    state = {
        "run_name": r.run_name,
        "condition": c.condition,
        "fold": c.fold,
        "pair_id": c.pair_id,
        "seed": r.seed,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "parameters": n_params,
        "trainable_parameters": n_trainable,
        "input_dim": infer_input_dim(r.input_config),
        "window_size": r.dataset.window_size,
        "train_center_frames": int(len(train_ds)),
        "valid_selection_center_frames": int(len(valid_sel_ds)),
        "full_support_only": c.full_support_only,
        "population_scope": ("full-support centres only (41 in-bounds valid frames)"
                             if c.full_support_only else "all valid centres (edge/invalid-neighbour support differs A/B)"),
        "inventory": {"train": train_ds.inventory, "valid_selection": valid_sel_ds.inventory, **final_inventory},
        "train_center_stride": c.train_center_stride,
        "valid_center_stride": c.valid_center_stride,
        "epochs_cap": r.training.epochs,
        "early_stopping_patience": r.training.early_stopping_patience,
        "max_duration_seconds": c.max_duration_seconds,
        "epochs_done": epochs_done,
        "best_epoch": best_epoch,
        "best_valid_world_root_error_mean_m": best,
        "stop_reason": stop_reason,
        "setup_seconds": train_start - t0,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "pilot_limits": {"max_train_batches_per_epoch": c.max_train_batches_per_epoch, "max_eval_windows": c.max_eval_windows},
        "config_sha256": _sha256(config_path),
        "normalization_stats_sha256": _sha256(r.normalization_stats_path),
        "split_json_sha256": _sha256(r.split_json_path),
    }
    write_json(out_reports / "metrics.json", {"run_name": r.run_name, "checkpoint": "best.pt", "splits": metrics})
    write_json(out_reports / "state.json", state)
    print(json.dumps({"state": state, "metrics": metrics}, indent=2, default=str))
    return {"state": state, "metrics": metrics}


def eval_only_diagnostic(config_path: Path, input_condition: str) -> Dict[str, Any]:
    """Complementary diagnostic (NOT the main evidence): evaluate this run's best.pt
    with the window built under `input_condition` (e.g. an A checkpoint fed
    centre-repeated windows). Outputs go to <predictions_dir>/diag_input_<cond>/."""
    import dataclasses

    cfg = load_control_config(config_path)
    cfg = dataclasses.replace(cfg, control=dataclasses.replace(cfg.control, condition=input_condition))
    r = cfg.run
    device = get_device(r.device)
    stats = NormalizationStats.load(r.normalization_stats_path)
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(r.checkpoints_dir / "best.pt", map_location="cpu")["model_state_dict"], strict=True)
    out_dir = Path(r.predictions_dir) / f"diag_input_{input_condition}"
    ensure_dir(out_dir)
    metrics: Dict[str, Any] = {"trained_condition": load_control_config(config_path).control.condition,
                               "input_condition": input_condition}
    for split in r.eval.splits:
        ds = make_dataset(cfg, split, center_stride=1)
        dl = _loader(ds, batch_size=r.eval.batch_size, num_workers=r.eval.num_workers, pin=device.type == "cuda")
        p = predict_centers(model, dl, device=device, prediction_mode=r.prediction_mode, max_windows=cfg.control.max_eval_windows)
        w = world_errors(ds, p, stats)
        metrics[split] = summarize_errors(w["err_world"])
        np.savez_compressed(out_dir / f"{split}_center_predictions.npz", sequences=np.array(ds.sequences, dtype=object),
                            seq_id=p["seq_id"], person_idx=p["person_idx"], frame_idx=p["frame_idx"],
                            pred_norm=p["pred_norm"], pred_world=w["pred_world"], gt_world=w["gt_world"], err_world=w["err_world"])
    write_json(out_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Neighbor-observation control: train + evaluate one run")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--diag-input-condition", choices=["neighbors", "center_repeat"], default=None,
                    help="eval-only complementary diagnostic on the existing best.pt (no training)")
    args = ap.parse_args()
    if args.diag_input_condition:
        eval_only_diagnostic(args.config, args.diag_input_condition)
    else:
        result = run(args.config)
        if result.get("interrupted_resumable"):
            # Requeue from inside the job: pending array tasks keep the sbatch script
            # spooled at submission time, so the old script has no requeue logic.
            jid = os.environ.get("SLURM_JOB_ID")
            if jid and os.environ.get("CONTROL_AUTO_REQUEUE", "1") == "1":
                import subprocess
                subprocess.run(["scontrol", "requeue", jid], check=False)
            raise SystemExit(RESUMABLE_EXIT_CODE)


if __name__ == "__main__":
    main()
