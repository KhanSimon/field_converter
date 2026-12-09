"""Separate I/O and numerical preprocessing timings on the same saved inputs."""
from __future__ import annotations

import time

import numpy as np

from .common import DATA, FOLDS, OUT, TIMELINES, cam_to_world, load_npz, write_csv
from .data import load_observations


def run():
    rows = []
    for fold in FOLDS:
        keys = load_npz(OUT / "evaluation_keys" / f"{fold}_test.npz", ("sequences",))
        for sequence in keys["sequences"]:
            start = time.perf_counter()
            directory = DATA / fold / "features_normalized"
            stats = load_npz(directory / "normalization_stats.npz")
            a = load_npz(directory / "test" / f"{sequence}.npz", ("skel_3d_sam3dbody_from_bbox_gt", "skel_2d_sam3dbody_from_bbox_gt",
                "boxes_xyxy", "image_size", "K", "R", "t", "k"))
            root_norm = np.load(DATA / fold / "root_init_cam_normalized/test" / f"{sequence}.npy")
            timeline = load_npz(TIMELINES / f"{sequence}.npz", ("timestamps_s", "reset_mask"))
            loading = time.perf_counter()-start
            start = time.perf_counter()
            relative = a["skel_3d_sam3dbody_from_bbox_gt"].astype(np.float64)*stats["std_sam3d_rel"]+stats["mean_sam3d_rel"]
            points = a["skel_2d_sam3dbody_from_bbox_gt"].astype(np.float64)*a["image_size"]
            root = root_norm.astype(np.float64)*stats["std_root"]+stats["mean_root"]
            world = cam_to_world(root, a["R"][None], a["t"][None])
            preprocessing = time.perf_counter()-start
            expected = load_observations(fold, "test", str(sequence))
            for actual, ref in ((relative, expected.relative_cam), (points, expected.points_2d), (world, expected.root_world)):
                np.testing.assert_array_equal(actual, ref)
            rows.append({"fold": fold, "sequence": str(sequence), "loading_seconds": loading,
                         "preprocessing_seconds": preprocessing, "n_source_observations": int(expected.valid.sum()),
                         "warm_cache_possible": True, "same_numerical_inputs": True})
    write_csv(OUT / "tables/data_stage_profile.csv", rows)
    return rows
