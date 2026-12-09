"""Prepare SAM inputs directly from Ball3D player and camera records."""

import argparse

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .common import BOX, DEFAULT_CONFIG, KEY, clip_bounds, load_config, write_npz


def source_camera(cfg):
    camera = pd.read_csv(cfg["source"] / "camera_smooth.csv").sort_values("frame_index")
    if not np.array_equal(camera.frame_index, np.arange(cfg["frame_count"])):
        raise ValueError("Camera frames must equal the zero-based broadcast indices")
    camera = camera.set_index("frame_index")
    rotations = Rotation.from_rotvec(camera[["rot_x", "rot_y", "rot_z"]].to_numpy()).as_matrix()
    intrinsic = np.broadcast_to(np.eye(3), rotations.shape).copy()
    sx, sy = np.array([cfg["width"], cfg["height"]]) / cfg["calibration_size"]
    intrinsic[:, 0, 0], intrinsic[:, 1, 1] = camera.fx * sx, camera.fy * sy
    intrinsic[:, 0, 2], intrinsic[:, 1, 2] = camera.princ_x * sx, camera.princ_y * sy
    translation = camera[["tx", "ty", "tz"]].to_numpy() / 10
    distortion = np.zeros((len(camera), 5), np.float64)
    return camera, intrinsic, rotations, translation, distortion


def pilot_timeline(cfg):
    return np.unique(np.concatenate([np.arange(*clip_bounds(cfg, c)) for c in cfg["clips"]]))


def main(cfg, timeline=None):
    if timeline is None:
        timeline = pilot_timeline(cfg)
    detections = pd.read_feather(
        cfg["source"] / "detection/detection.feather", columns=KEY + BOX + ["category"]
    )
    people = detections[detections.category.isin(["player", "goalkeeper"]) & detections.file_name.isin(timeline)]
    people = people.sort_values(KEY, ignore_index=True)
    if people.duplicated(KEY).any() or people.empty:
        raise ValueError("Source player keys are ambiguous or missing")
    _, K, R, t, k = source_camera(cfg)
    write_npz(cfg["output"] / "predictions/sam_inputs.npz",
              file_name=people.file_name.to_numpy(dtype=np.int64),
              detection_id=people.detection_id.to_numpy(dtype=np.int64),
              bbox_source=people[BOX].to_numpy(dtype=np.float32), camera_frames=timeline,
              K=K[timeline], R=R[timeline], t=t[timeline], k=k[timeline])
    print(f"{len(timeline)} frames including context, {len(people)} source observations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    main(load_config(parser.parse_args().config))
