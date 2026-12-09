"""Separate inference observations from labels, which are loaded only for scoring."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import DATA, TIMELINES, cam_to_world, load_npz


@dataclass(frozen=True)
class Observations:
    sequence: str
    root_cam: np.ndarray
    root_world: np.ndarray
    relative_cam: np.ndarray
    points_2d: np.ndarray
    boxes: np.ndarray
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    k: np.ndarray
    timestamps: np.ndarray
    resets: np.ndarray
    valid: np.ndarray


def load_observations(fold, split, sequence):
    directory = DATA / fold / "features_normalized"
    stats = load_npz(directory / "normalization_stats.npz")
    fields = ("skel_3d_sam3dbody_from_bbox_gt", "skel_2d_sam3dbody_from_bbox_gt", "boxes_xyxy", "image_size", "K", "R", "t", "k")
    a = load_npz(directory / split / f"{sequence}.npz", fields)
    relative = a[fields[0]].astype(np.float64) * stats["std_sam3d_rel"] + stats["mean_sam3d_rel"]
    points = a[fields[1]].astype(np.float64) * a["image_size"]
    root_norm = np.load(DATA / fold / "root_init_cam_normalized" / split / f"{sequence}.npy")
    root_cam = root_norm.astype(np.float64) * stats["std_root"] + stats["mean_root"]
    world = cam_to_world(root_cam, a["R"][None], a["t"][None])
    timeline = load_npz(TIMELINES / f"{sequence}.npz", ("timestamps_s", "reset_mask"))
    times = timeline["timestamps_s"]
    assert len(times) == root_cam.shape[1] and np.isfinite(times).all() and (np.diff(times) > 0).all()
    # Native decoded presentation timestamps are reused, never invented as frame/fps.
    if not np.allclose(np.diff(times), .02, rtol=1e-5, atol=1e-7):
        raise ValueError(f"{sequence}: nonuniform 50 Hz timeline requires time-aware slow path")
    valid = np.isfinite(root_cam).all(-1) & np.isfinite(a["boxes_xyxy"]).all(-1)
    valid &= np.isfinite(relative).all((-1, -2))
    return Observations(sequence, root_cam, world, relative, points, a["boxes_xyxy"],
                        a["K"].astype(np.float64), a["R"].astype(np.float64), a["t"].astype(np.float64),
                        a["k"].astype(np.float64), times, timeline["reset_mask"].astype(bool), valid)


def load_labels(fold, split, sequence):
    directory = DATA / fold / "features_normalized"
    stats = load_npz(directory / "normalization_stats.npz")
    a = load_npz(directory / split / f"{sequence}.npz", ("Y_root_cam_gt", "Y_rel_cam_gt", "valid_joints", "Y_2d_gt"))
    root = a["Y_root_cam_gt"].astype(np.float64) * stats["std_root"] + stats["mean_root"]
    relative = a["Y_rel_cam_gt"].astype(np.float64) * stats["std_y_rel"] + stats["mean_y_rel"]
    return {"root_cam": root, "relative_cam": relative, "joint_mask": a["valid_joints"].astype(bool), "points_2d": a["Y_2d_gt"]}
