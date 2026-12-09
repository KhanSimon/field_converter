"""Check the triangulated ball's temporal association against the broadcast."""

import argparse

import numpy as np
import pandas as pd

from .audit import project
from .common import BOX, DEFAULT_CONFIG, load_config, quantiles, write_json
from .stage import source_camera

# Centres picked to the nearest pixel on the original video crops, before
# comparing to the projected 3D trajectory. Ambiguous/out-of-play balls omitted.
MANUAL = {
    28495: (1015,330), 28508: (956,354), 28549: (1264,477),
    28620: (1212,526), 28641: (1310,518), 28656: (1466,494),
}
OFFSETS = (-3,-2,-1,0,1,2,3)


def run(cfg):
    _, K, R, t, _ = source_camera(cfg)
    root = cfg["source"]
    xyz = ["x","y","z"]
    track = pd.read_csv(root/"track/ball_3d-gt.csv", sep=cfg.get("ball_gt_separator", ";"),
                        usecols=["file_name", *xyz]).set_index("file_name")
    track[xyz] *= [.1, .1, -.1]
    detections = pd.read_csv(root/"detection/ball_detection.csv").sort_values("score", ascending=False)
    detections = detections.drop_duplicates("file_name").set_index("file_name")
    def in_image(points, depth):
        return ((depth > 0) & (points[:,0] > 5) & (points[:,0] < cfg["width"]-5)
                & (points[:,1] > 5) & (points[:,1] < cfg["height"]-5))
    def predict(indices, offset):
        value = track.reindex(indices+offset)[xyz].to_numpy(dtype=float)
        pixel, depth = project(value[:,None], K[indices], R[indices], t[indices])
        return pixel[:,0], depth[:,0]
    sections = []
    for span in np.array_split(np.arange(4,len(K)-4),12):
        now = track.reindex(span)[xyz].to_numpy()
        prev = track.reindex(span-1)[xyz].to_numpy()
        obs = detections.reindex(span)
        uv = obs[BOX].to_numpy(dtype=float).reshape(-1,2,2).mean(axis=1)
        keep = (np.linalg.norm(now-prev, axis=1) > .25) & (obs.score.to_numpy() >= .85)
        errors = {}
        for offset in OFFSETS:
            px, depth = predict(span, offset)
            keep &= in_image(px, depth)
            errors[str(offset)] = np.linalg.norm(uv-px, axis=1)
        scores = {key: quantiles(error[keep]) for key,error in errors.items()}
        available = {key: value for key, value in scores.items() if value is not None}
        best = min(available, key=lambda offset: available[offset]["median"]) if available else None
        sections.append({"start": int(span[0]), "stop": int(span[-1]+1), "matched": int(keep.sum()),
                         "best_offset": best, "scores_px": scores})
    manual_points = MANUAL if cfg["half_id"] == "half_2" else {}
    inds = np.array(list(manual_points), dtype=int)
    uv = np.asarray(list(manual_points.values())).reshape(-1, 2)
    manual = {}
    for offset in (-1,0,1):
        px, depth = predict(inds, offset)
        manual[str(offset)] = quantiles(np.linalg.norm(px-uv, axis=1))
    write_json(cfg["output"]/"metrics/ball_timing.json", {
        "offset_meaning": "Read Ball3D trajectory at file_name + offset and project using camera and broadcast frame file_name",
        "manual_pixel_locations": manual_points, "manual_pixels_error_by_offset": manual,
        "moving_ball_speed_threshold_mps": 6.25, "detector_threshold": .85, "chronological_sections": sections,
        "decision": "Keep all official Ball3D indices. Local lag differs in the chronological sections; no half-wide offset is justified.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    run(load_config(parser.parse_args().config))
