"""Synthetic normalized fold for CPU tests / the technical pilot (numpy only).

Produces the on-disk layout consumed by the control datasets:
<root>/features_normalized/{split.json, normalization_stats.npz, <split>/<seq>.npz}
<root>/root_init_cam_normalized/<split>/<seq>.npy
No WorldPose data is used. Values are random but shaped like the real payload
and pass the paper dataset filters (in-image joints, bbox size/margin).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from field_converter.data_preparation.normalize import NormalizationStats

J, NP = 25, 50
W_IMG, H_IMG = 1920.0, 1080.0


def make_payload(rng: np.random.Generator, *, P: int, T: int, invalid_frac: float = 0.05) -> Dict[str, np.ndarray]:
    t = np.arange(T, dtype=np.float64)
    # Smooth random-walk root trajectories (normalized units) + noisy observations.
    root = np.cumsum(rng.normal(0, 0.02, size=(P, T, 3)), axis=1) + rng.normal(0, 1, size=(P, 1, 3))
    root_init = root + rng.normal(0, 0.3, size=root.shape)  # noisy per-frame geometric init
    valid = rng.random((P, T)) > invalid_frac
    cx = 960 + 400 * np.sin(t / 50.0)[None, :] + rng.normal(0, 50, size=(P, 1))
    cy = 540 + 100 * np.cos(t / 70.0)[None, :] + rng.normal(0, 30, size=(P, 1))
    bw, bh = 40.0, 90.0
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=-1)
    y2d = np.stack([cx[..., None] + rng.normal(0, 8, (P, T, J)), cy[..., None] + rng.normal(0, 20, (P, T, J))], axis=-1)
    R = np.tile(np.eye(3), (T, 1, 1))
    ang = 0.002 * t
    R[:, 0, 0], R[:, 0, 2], R[:, 2, 0], R[:, 2, 2] = np.cos(ang), np.sin(ang), -np.sin(ang), np.cos(ang)
    f32 = np.float32
    return {
        "valid_mask": valid,
        "valid_joints": rng.random((P, T, J)) > 0.02,
        "skel_3d_sam3dbody_from_bbox_gt": rng.normal(0, 1, (P, T, J, 3)).astype(f32),
        "skel_2d_sam3dbody_from_bbox_gt": (y2d / np.array([W_IMG, H_IMG])).astype(f32),
        "skel_2d_sam3dbody_from_bbox_gt_box": rng.normal(0, 0.3, (P, T, J, 2)).astype(f32),
        "pitch_points_2d": rng.random((T, NP, 2)).astype(f32),
        "valid_pitch_points": rng.random((T, NP)) > 0.5,
        "bbox_feat_clean": rng.normal(0, 1, (P, T, 5)).astype(f32),
        "cam_feat_boosted_clean": rng.normal(0, 1, (T, 12)).astype(f32),
        "ground_intersection": (root + rng.normal(0, 0.2, root.shape)).astype(f32),
        "Y_root_cam_gt": root.astype(f32),
        "Y_cam_gt": rng.normal(0, 1, (P, T, J, 3)).astype(f32),
        "Y_2d_gt": y2d.astype(f32),
        "K": np.tile(np.array([[1500, 0, 960], [0, 1500, 540], [0, 0, 1]], dtype=f32), (T, 1, 1)),
        "R": R.astype(f32),
        "t": (rng.normal(0, 1, (T, 3)) + np.array([0, 10, 40])).astype(f32),
        "k": np.zeros((T, 2), f32),
        "image_size": np.array([W_IMG, H_IMG], dtype=np.int32),
        "boxes_xyxy": boxes.astype(f32),
        "_root_init": root_init.astype(f32),
    }


def write_fold(root: Path, *, seed: int = 0, n_seq=(3, 2, 2), P: int = 3, T: int = 120) -> Path:
    rng = np.random.default_rng(seed)
    feat = root / "features_normalized"
    rinit = root / "root_init_cam_normalized"
    split: Dict[str, list] = {}
    for name, n in zip(("train", "valid", "test"), n_seq):
        (feat / name).mkdir(parents=True, exist_ok=True)
        (rinit / name).mkdir(parents=True, exist_ok=True)
        split[name] = []
        for i in range(n):
            seq = f"SYN{name.upper()}_{i}"
            pl = make_payload(rng, P=P, T=T + 7 * i)
            ri = pl.pop("_root_init")
            np.savez_compressed(feat / name / f"{seq}.npz", **pl)
            np.save(rinit / name / f"{seq}.npy", ri)
            split[name].append(seq)
    (feat / "split.json").write_text(json.dumps({**split, "seed": seed}), encoding="utf-8")
    NormalizationStats(
        pelvis_mode="hips_mean",
        mean_sam3d_rel=np.zeros((J, 3)), std_sam3d_rel=np.ones((J, 3)),
        mean_y_rel=np.zeros((J, 3)), std_y_rel=np.ones((J, 3)),
        mean_root=np.array([0.0, 1.0, 40.0]), std_root=np.array([5.0, 1.0, 10.0]),
        mean_ground_intersection=np.zeros(3), std_ground_intersection=np.ones(3),
        mean_C=np.zeros(3), std_C=np.ones(3),
        train_sequences=tuple(split["train"]), valid_sequences=tuple(split["valid"]),
        test_sequences=tuple(split["test"]), seed=seed,
    ).save(feat)
    return feat
