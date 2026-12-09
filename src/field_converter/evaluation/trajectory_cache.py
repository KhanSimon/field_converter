"""Translation ablations from fused predictions, with no network retraining."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from field_converter.data_preparation.normalize import NormalizationStats
from field_converter.postprocessing import SmoothingConfig, smooth_root_world, trajectory_segments
from field_converter.postprocessing.timeline import sequence_resets, sequence_timestamps


@dataclass
class TrajectoryCache:
    arrays: dict[str, np.ndarray]

    @classmethod
    def load(cls, path: Path) -> TrajectoryCache:
        with np.load(path, allow_pickle=True) as payload:
            return cls({key: payload[key] for key in payload.files})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **self.arrays)
        temporary.replace(path)

    def groups(self) -> list[np.ndarray]:
        a = self.arrays
        pairs = np.stack([a["seq_id"], a["person_idx"]], axis=-1)
        # Predictions are sorted once on creation, so groups are contiguous.
        boundaries = np.flatnonzero(np.any(np.diff(pairs, axis=0), axis=1)) + 1
        return list(np.split(np.arange(len(pairs)), boundaries)) if len(pairs) else []

    def filtered(self, config: SmoothingConfig) -> np.ndarray:
        a = self.arrays
        result = a["root_world_pred_m"].astype(np.float64, copy=True)
        for indices in self.groups():
            result[indices] = smooth_root_world(
                result[indices], a["timestamps_s"][indices], config,
                valid_mask=a["observed_mask"][indices], reset_mask=a["reset_mask"][indices])
        return result

    def root_score(self, root_world_m: np.ndarray) -> float:
        a = self.arrays
        mask = a["observed_mask"].astype(bool)
        errors = np.linalg.norm(root_world_m - a["root_world_gt_m"], axis=-1)
        if not mask.any() or not np.isfinite(errors[mask]).all():
            raise ValueError("Non-finite root predictions or empty evaluation population")
        return float(np.mean(errors[mask]))

    def reconstruct_joints(self, root_world_m: np.ndarray) -> np.ndarray:
        return self.arrays["sam_rel_world_m"].astype(np.float64) + root_world_m[:, None]

    def metrics(self, root_world_m: np.ndarray, *, max_gap_s: float = 0.25) -> dict[str, float]:
        a = self.arrays
        observed = a["observed_mask"].astype(bool)
        delta = root_world_m - a["root_world_gt_m"]
        err = np.linalg.norm(delta, axis=-1)[observed]
        score = self.root_score(root_world_m)
        joint_mask = a["valid_joints"].astype(bool) & observed[:, None]
        # The pose relative to the pelvis is unchanged by construction. The
        # actual translated joints have errors pose_error + delta_root.
        pose_error = a["pose_error_world_m"].astype(np.float64)
        local = np.linalg.norm(pose_error, axis=-1)[joint_mask]
        global_error = np.linalg.norm(pose_error + delta[:, None], axis=-1)[joint_mask]
        metrics = {"root_error_mean_m": score, "world_root_error_mean_m": score,
                   "root_error_median_m": float(np.median(err)), "root_error_p90_m": float(np.quantile(err, .9)),
                   "MPJPE_world_m": float(np.mean(global_error)) if len(global_error) else float("nan"),
                   "MPJPE_local_m": float(np.mean(local)) if len(local) else float("nan"),
                   "n_root_frames": int(observed.sum()), "n_joints": int(joint_mask.sum())}
        # Explicitly verify translation cancellation on the reconstructed error
        # vectors, rather than merely copying the raw Local MPJPE into a report.
        reconstructed_local = (pose_error + delta[:, None]) - delta[:, None]
        if not np.allclose(reconstructed_local[joint_mask], pose_error[joint_mask], atol=1e-10, rtol=1e-10):
            raise AssertionError("Translation-only postprocessing changed the relative pose")
        metrics["local_mpjpe_invariance_max_m"] = float(np.max(
            np.abs(reconstructed_local[joint_mask] - pose_error[joint_mask]))) if joint_mask.any() else 0.0
        if "sam_rel_world_m" in a:
            from field_converter.data_preparation.features_creation import FeatureCreator
            joints_world = self.reconstruct_joints(root_world_m)
            gt_joints = self.reconstruct_joints(a["root_world_gt_m"]) - pose_error
            local_pred = joints_world - root_world_m[:, None]
            local_gt = gt_joints - a["root_world_gt_m"][:, None]
            local_after = np.linalg.norm(local_pred - local_gt, axis=-1)[joint_mask]
            if not np.allclose(local_after, local, atol=1e-8, rtol=1e-8):
                raise AssertionError("Reconstructed joints changed Local MPJPE")
            R = a["R"].astype(np.float64)
            cam_delta = np.einsum("nw,ncw->nc", delta, R)
            for axis, name in enumerate(("x", "y", "z")):
                metrics[f"root_error_{name}_m"] = float(np.mean(np.abs(cam_delta[observed, axis])))
            camera_errors = np.einsum("njw,ncw->njc", pose_error + delta[:, None], R)
            metrics["MPJPE_cam_m"] = float(np.mean(np.linalg.norm(camera_errors, axis=-1)[joint_mask])) if joint_mask.any() else float("nan")
            joints_cam = np.einsum("njw,ncw->njc", joints_world, R) + a["t"][:, None]
            projected, _ = FeatureCreator.project_camera_to_image(joints_cam[None], a["K"], a["k"])
            projection_error = np.linalg.norm(projected[0] - a["Y_2d_gt"], axis=-1)
            projection_mask = joint_mask & np.isfinite(projection_error)
            values = projection_error[projection_mask]
            metrics["reprojection_error_mean_px"] = float(np.mean(values)) if len(values) else float("nan")
            metrics["reprojection_error_median_px"] = float(np.median(values)) if len(values) else float("nan")
            metrics["n_reprojected_joints"] = int(len(values))
        velocity, acceleration = [], []
        for indices in self.groups():
            times = a["timestamps_s"][indices]
            for segment in trajectory_segments(times, observed[indices], reset_mask=a["reset_mask"][indices], max_gap_s=max_gap_s):
                idx = indices[segment]
                # Derivatives require adjacent real frames; do not evaluate gaps.
                adjacent = np.diff(a["frame_idx"][idx]) == 1
                dt = np.diff(a["timestamps_s"][idx])
                if len(idx) >= 2:
                    dv = np.diff(delta[idx], axis=0) / dt[:, None]
                    velocity.extend(np.linalg.norm(dv[adjacent], axis=-1).tolist())
                    if len(idx) >= 3:
                        da = np.diff(dv, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None]
                        acceleration.extend(np.linalg.norm(da[adjacent[1:] & adjacent[:-1]], axis=-1).tolist())
        metrics["root_velocity_error_mean_m_s"] = float(np.mean(velocity)) if velocity else float("nan")
        metrics["root_acceleration_error_mean_m_s2"] = float(np.mean(acceleration)) if acceleration else float("nan")
        return metrics


def build_trajectory_cache(predictions_path: Path, data_dir: Path, split: str,
                           *, timeline_dir: Path | None = None) -> TrajectoryCache:
    """Read the existing evaluators' final, overlap-averaged world roots.

    Cache GT is used only to score the validation/test split. The smoother
    receives world predictions, timestamps, observation masks and resets only.
    """
    with np.load(predictions_path, allow_pickle=True) as predictions:
        names = predictions["seq_names"].copy()
        sid = predictions["seq_id"].astype(np.int32)
        pid = predictions["person_idx"].astype(np.int32)
        frame = predictions["frame_idx"].astype(np.int32)
        root = predictions["root_world_pred_m"].astype(np.float64)
        gt = predictions["root_world_gt_m"].astype(np.float64)
    order = np.lexsort((frame, pid, sid))
    sid, pid, frame, root, gt = [value[order] for value in (sid, pid, frame, root, gt)]
    identifiers = np.stack([sid, pid, frame], axis=-1)
    if len(identifiers) > 1 and np.any(np.all(np.diff(identifiers, axis=0) == 0, axis=1)):
        raise ValueError("Duplicate predictions: temporal windows must be fused before smoothing")
    stats = NormalizationStats.load(data_dir / "normalization_stats.npz")
    count = len(frame)
    times = np.empty(count, dtype=np.float64)
    resets = np.zeros(count, dtype=bool)
    joints = np.empty((count, 25), dtype=bool)
    pose_error = np.empty((count, 25, 3), dtype=np.float32)
    sam_world = np.empty_like(pose_error)
    camera = {key: np.empty((count,) + shape, dtype=np.float32) for key, shape in
              (("R", (3, 3)), ("t", (3,)), ("K", (3, 3)), ("k", (2,)), ("Y_2d_gt", (25, 2)))}
    for sequence_id, name in enumerate(names):
        rows = np.flatnonzero(sid == sequence_id)
        if not rows.size:
            continue
        with np.load(data_dir / split / f"{name}.npz", allow_pickle=True) as payload:
            T = payload["valid_mask"].shape[1]
            timeline = timeline_dir / f"{name}.npz" if timeline_dir is not None else None
            ts = sequence_timestamps(payload, T, timeline)
            f, p = frame[rows], pid[rows]
            times[rows] = ts[f]
            joints[rows] = payload["valid_joints"][p, f]
            sam = payload["skel_3d_sam3dbody_from_bbox_gt"][p, f].astype(np.float64)
            np.nan_to_num(sam, copy=False, nan=0.0, posinf=0.0, neginf=0.0)  # common feature missing policy
            sam = sam * stats.std_sam3d_rel + stats.mean_sam3d_rel
            root_gt_cam = payload["Y_root_cam_gt"][p, f] * stats.std_root + stats.mean_root
            gt_relative = payload["Y_cam_gt"][p, f] - root_gt_cam[:, None]
            R = payload["R"][f].astype(np.float64)
            sam_world[rows] = np.einsum("njc,ncw->njw", sam, R)
            pose_error[rows] = np.einsum("njc,ncw->njw", sam - gt_relative, R)
            joints[rows] &= np.isfinite(pose_error[rows]).all(axis=-1)
            for key in camera:
                camera[key][rows] = payload[key][p, f] if key == "Y_2d_gt" else payload[key][f]
            for person in np.unique(p):
                person_rows = rows[p == person]
                reset_full = sequence_resets(payload, int(person), T, timeline)
                reset_groups = np.cumsum(reset_full)[frame[person_rows]]
                resets[person_rows[1:]] = np.diff(reset_groups) != 0
    if not count or not np.isfinite(root).all() or not np.isfinite(gt).all():
        raise ValueError("Empty or non-finite prediction population")
    return TrajectoryCache({"seq_names": names, "seq_id": sid, "person_idx": pid, "frame_idx": frame,
                            "timestamps_s": times, "reset_mask": resets,
                            "observed_mask": np.ones(count, dtype=bool), "valid_joints": joints,
                            "root_world_pred_m": root, "root_world_gt_m": gt,
                            "pose_error_world_m": pose_error, "sam_rel_world_m": sam_world, **camera,
                            "split_name": np.asarray(split), "features_dir": np.asarray(str(data_dir)),
                            "source_predictions": np.asarray(str(predictions_path))})


def evaluate_postprocessed_predictions(predictions_path: Path, data_dir: Path, split: str,
                                      config: SmoothingConfig, *, timeline_dir: Path | None = None) -> dict[str, Any]:
    cache = build_trajectory_cache(predictions_path, data_dir, split, timeline_dir=timeline_dir)
    roots = cache.filtered(config)
    metrics = cache.metrics(roots, max_gap_s=config.max_gap_s)
    cache.arrays["root_world_raw_m"] = cache.arrays["root_world_pred_m"].copy()
    cache.arrays["root_world_pred_m"] = roots
    cache.arrays["smoothing_json"] = np.asarray(json.dumps(config.to_dict()))
    cache.arrays["joints_pred_world_m"] = cache.reconstruct_joints(roots)
    cache.arrays["metrics_json"] = np.asarray(json.dumps(metrics))
    cache.save(predictions_path.with_name(f"{split}_{config.family}_world_predictions.npz"))
    return metrics
