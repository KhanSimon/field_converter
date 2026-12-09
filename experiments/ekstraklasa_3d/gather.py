"""Join immutable SAM predictions, Ball3D source rows and final tracking keys."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from .audit import LANDMARKS, hom_project, project
from .campaign_config import packet_path
from .common import BOX, DEFAULT_CONFIG, KEY, load_config, quantiles, read_npz, sam_directory, write_atomic, write_json, write_npz
from .stage import pilot_timeline
from .video import packet_timestamps


def world_definition():
    data = json.loads(LANDMARKS.read_text())
    return np.asarray(data["centre_source_m"]), np.diag([1., -1., -1.])


def target_directory(cfg, smoke):
    return cfg.get("dataset_path", cfg["output"] / ("dataset_smoke" if smoke else "dataset_pilot"))


def working_directory(cfg, smoke):
    return cfg.get("working_path", cfg["output"] / "predictions" / ("smoke" if smoke else "pilot"))


def write_table(path, table):
    write_atomic(path, lambda p: table.to_parquet(p, index=False, compression="zstd"))


def observations_and_events(cfg, frames):
    if "annotations_path" in cfg:
        path = cfg["annotations_path"]
        rows = pd.read_parquet(path/"tracklets.parquet", filters=[
            ("file_name", ">=", int(min(frames))), ("file_name", "<=", int(max(frames)))])
        review = pd.read_parquet(path/"review_events.parquet")
        return rows.loc[rows.file_name.isin(frames)].sort_values(KEY, ignore_index=True), selected_events(cfg, review)
    tracklets = pd.read_parquet(cfg["tracking"] / "tracklets.parquet")
    review = pd.read_parquet(cfg["tracking"] / "review_events.parquet")
    # Resolve before/after observations by source key. The historical row
    # numbers in the event file are auxiliary metadata.
    mapping = tracklets.set_index(KEY)["tracklet_id"]
    for end in ("before", "after"):
        keys = pd.MultiIndex.from_frame(review[[f"{end}_frame", f"{end}_detection_id"]].set_axis(KEY, axis=1))
        review[f"{end}_tracklet_id"] = mapping.reindex(keys).to_numpy()
    associations = review.signals.str.contains(r"(?:^|;)(?:id_switch|alternation)(?:;|$)", regex=True)
    resolved = associations & review.before_tracklet_id.notna() & review.after_tracklet_id.notna() & (
        review.before_tracklet_id != review.after_tracklet_id
    )
    residual = associations & review.before_tracklet_id.notna() & (
        review.before_tracklet_id == review.after_tracklet_id
    )
    review["association_split_in_final_tracklets"] = resolved
    review["association_alert_within_final_tracklet"] = residual
    selected = tracklets[tracklets.file_name.isin(frames)].sort_values(KEY, ignore_index=True).copy()
    flags = json.loads((cfg["tracking"] / "metrics.json").read_text())["settings"]["audit_flags"]
    selected["suspected_duplicate"] = (selected.audit_flags & flags["extra_detection"]) != 0
    selected["suspected_false_detection"] = (selected.audit_flags & flags["false_detection"]) != 0
    selected["tracklet_boundary"] = selected.boundary_flags != 0
    for name, mask in (("historical_association_split", resolved), ("suspected_id_switch", residual)):
        involved = pd.concat([
            review.loc[mask, [f"{end}_frame", f"{end}_detection_id"]].set_axis(KEY, axis=1)
            for end in ("before", "after")
        ], ignore_index=True)
        selected[name] = pd.MultiIndex.from_frame(selected[KEY]).isin(pd.MultiIndex.from_frame(involved))
    return selected, selected_events(cfg, review)


def selected_events(cfg, review):
    in_windows = np.zeros(len(review), dtype=bool)
    for clip in cfg["clips"]:
        in_windows |= (review.start_frame < clip["stop"]) & (review.end_frame >= clip["start"])
    return review[in_windows].copy()


def gather(cfg, smoke):
    start = time.perf_counter()
    output = working_directory(cfg, smoke)
    cached = sam_directory(cfg)
    inputs = read_npz(cfg.get("sam_inputs_path", cfg["output"] / "predictions/sam_inputs.npz"))
    requested = sorted({f for clip in cfg["clips"] for f in clip["audit"]}) if smoke else pilot_timeline(cfg)
    rows, events = observations_and_events(cfg, requested)
    positions = np.searchsorted(inputs["camera_frames"], requested)
    if (positions >= len(inputs["camera_frames"])).any() or not np.array_equal(inputs["camera_frames"][positions], requested):
        raise ValueError("Requested timeline differs from the staged cameras")
    pts = packet_timestamps(cfg)
    center, Q = world_definition()
    translation = inputs["t"][positions] + np.einsum("fij,j->fi", inputs["R"][positions], center)
    camera = {
        "camera_frames": np.asarray(requested), "K": inputs["K"][positions],
        "R": inputs["R"][positions] @ Q.T, "t": translation,
        "k": inputs["k"][positions], "R_source": inputs["R"][positions], "t_source_m": inputs["t"][positions],
    }
    packets = []
    for frame, d in rows.groupby("file_name", sort=True, observed=True):
        result = read_npz(packet_path(cfg, cached, frame))
        np.testing.assert_array_equal(result["detection_id"], d.detection_id)
        np.testing.assert_array_equal(result["bbox_source"], d[BOX].to_numpy(dtype=np.float32))
        if int(result["file_name"]) != frame or int(result["pts_ms"]) != int(pts[frame]):
            raise ValueError(f"{frame}: cached frame label or timestamp differs")
        np.testing.assert_allclose(result["sam_K"], camera["K"][np.searchsorted(requested, frame)], atol=1e-3, rtol=0)
        packets.append({k: v for k, v in result.items() if k not in ("mhr_audit_vertices", "sam_K", *KEY, "pts_ms")})
    missing_frames = set(requested) - set(rows.file_name)
    if missing_frames or not len(rows):
        raise ValueError(f"Missing tracked source frames: {sorted(missing_frames)}")
    layouts = {}
    for packet in packets:
        layouts.update({key: (arr.shape[1:], arr.dtype) for key, arr in packet.items()})
    arrays = {}
    for key, (shape, dtype) in layouts.items():
        default = np.nan if dtype.kind == "f" else 0
        arrays[key] = np.concatenate([
            packet[key] if key in packet else np.full((len(packet["status"]), *shape), default, dtype=dtype)
            for packet in packets
        ])
    if not {"pred_keypoints_2d", "pred_keypoints_3d", "pred_cam_t", "mhr_model_params"} <= set(arrays):
        raise ValueError("SAM did not produce the required joint and mesh fields")
    rows["clip"] = ""
    rows["central"] = False
    for clip in cfg["clips"]:
        start_clip, stop_clip = clip["start"], clip["stop"]
        inside = rows.file_name.between(start_clip-cfg["margin_frames"], stop_clip+cfg["margin_frames"]-1)
        if rows.loc[inside, "clip"].ne("").any():
            raise ValueError("Clips and their context must be disjoint within this placement pass")
        rows.loc[inside, "clip"] = clip["name"]
        rows.loc[rows.file_name.between(start_clip, stop_clip-1), "central"] = True
    if rows["clip"].eq("").any():
        raise ValueError("Some observations lack an assigned clip")
    for key in ("historical_association_split", "suspected_id_switch"):
        rows[key] = rows[key].astype(bool)
    write_table(output / "tracklets.parquet", rows)
    write_table(output / "review_events.parquet", events)
    write_npz(output / "joined.npz", **arrays, **camera,
              file_name=rows.file_name.to_numpy(dtype=np.int64),
              detection_id=rows.detection_id.to_numpy(dtype=np.int64),
              tracklet_id=rows.tracklet_id.to_numpy(dtype=np.int64),
              clip=rows["clip"].to_numpy(dtype="U32"), central=rows.central.to_numpy(dtype=bool))
    write_json(output / "gather.json", {"seconds": time.perf_counter()-start, "frames": len(requested),
                                       "rows_including_context": len(rows), "central_rows": int(rows.central.sum())})


def read_ball(cfg, frames):
    if "annotations_path" in cfg:
        filters = [("file_name", ">=", int(min(frames))), ("file_name", "<=", int(max(frames)))]
        tables = []
        for name in ("ball_2d.parquet", "ball_3d.parquet"):
            rows = pd.read_parquet(cfg["annotations_path"] / name, filters=filters)
            tables.append(rows.loc[rows.file_name.isin(frames)])
        return tuple(tables)
    source = cfg["source"]
    b2d = pd.read_csv(source / "detection/ball_detection.csv")
    b2d = b2d[b2d.file_name.isin(frames)].copy()
    trajectories = []
    center, Q = world_definition()
    gt = source / "track/ball_3d-gt.csv"
    for path in [gt, *sorted((source / "track").glob("ball_3d.*.csv"))]:
        if path == gt:
            columns = ["file_name", "track_id", "x", "y", "z"]
            view = pd.read_csv(path, sep=cfg.get("ball_gt_separator", ";"), usecols=columns)
            view = view.rename(columns=dict(zip(("x", "y", "z"), ("x_dm", "y_dm", "z_up_dm"))))
            view["variant"] = "ball3d_triangulated"
        else:
            columns = ["file_name", "track_id", "x_predicted", "y_predicted", "z_predicted"]
            view = pd.read_csv(path, usecols=columns)
            view = view.rename(columns=dict(zip(columns[2:], ("x_dm", "y_dm", "z_up_dm"))))
            view["variant"] = path.name.removeprefix("ball_3d.").removesuffix(".csv")
        view = view[view.file_name.isin(frames)].copy()
        xyz_in_camera_calibration_world = view[["x_dm", "y_dm", "z_up_dm"]].to_numpy() * np.array([.1, .1, -.1])
        view[["x_m", "y_m", "z_m"]] = (xyz_in_camera_calibration_world - center) @ Q.T
        trajectories.append(view)
    return b2d, pd.concat(trajectories, ignore_index=True)


def audit_ball(cfg):
    raw = read_npz(cfg["output"] / "predictions/sam_inputs.npz")
    indices = raw["camera_frames"]
    b2d, b3d = read_ball(cfg, indices)
    gt = b3d[b3d.variant.eq("ball3d_triangulated")].dropna(subset=["x_m", "y_m", "z_m"])
    best = b2d.sort_values("score", ascending=False).drop_duplicates("file_name")
    matches = gt.merge(best, on="file_name", validate="one_to_one")
    xyz_dm = matches[["x_dm", "y_dm", "z_up_dm"]].to_numpy()
    pixel = matches[BOX].to_numpy(dtype=float).reshape(-1, 2, 2).mean(axis=1)
    f = np.searchsorted(indices, matches.file_name)
    output = {}
    for status, sign in (("correct_source_camera_z", -.1), ("wrong_source_camera_z", .1)):
        uv, depth = project((xyz_dm * [.1, .1, sign])[:, None], raw["K"][f], raw["R"][f], raw["t"][f])
        output[status] = {"depth_m": quantiles(depth), "distance_to_best_ball_box_center_px": quantiles(np.linalg.norm(uv[:,0]-pixel, axis=-1))}
    pitch_reference, _ = world_definition()
    view = best.set_index("file_name")
    annotations = gt.set_index("file_name")
    pauses = pd.read_csv(cfg["source"] / "dev/pauses.csv")
    focus = [c for c in cfg["clips"] if c["name"] == "jeu_ouvert"][0]
    # Compare matched video frames in open play. The wide shot can contain
    # unrelated high-score ball boxes, particularly during stoppages.
    clock_trials = np.arange(focus["start"]+1, focus["stop"]-1)
    for row in pauses.itertuples():
        clock_trials = clock_trials[(clock_trials < row.start_pause) | (clock_trials >= row.end_pause)]
    obs = view.reindex(clock_trials)
    ball_px = obs[BOX].to_numpy(dtype=float).reshape(-1, 2, 2).mean(axis=1)
    camera_index = np.searchsorted(indices, clock_trials)
    samples = {}
    visible_at_every_offset = (obs.score.to_numpy() >= .85) & np.isfinite(ball_px).all(axis=-1)
    for offset in (-1, 0, 1):
        ball = annotations.reindex(clock_trials+offset)[["x_dm","y_dm","z_up_dm"]].to_numpy()
        uv, depth = project((ball * [.1,.1,-.1])[:, None],
                            raw["K"][camera_index], raw["R"][camera_index], raw["t"][camera_index])
        xy = uv[:, 0]
        visible_at_every_offset &= (depth[:, 0] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < cfg["width"])
        visible_at_every_offset &= (xy[:, 1] >= 0) & (xy[:, 1] < cfg["height"])
        samples[offset] = np.linalg.norm(xy-ball_px, axis=-1)
    output["ball_source_offset_trial"] = {
        "common_rows": int(visible_at_every_offset.sum()),
        "gt_frame_offset_errors_px": {str(offset): quantiles(distance[visible_at_every_offset])
                                      for offset, distance in samples.items()},
    }
    half = pd.read_csv(cfg["source"] / "hom_smooth.csv").set_index("frame_index")
    final = pd.read_parquet(cfg["tracking"] / "tracklets.parquet", columns=KEY + BOX + ["field_x_m", "field_y_m"])
    final = final[final.file_name.isin(indices)]
    H = half.loc[final.file_name, [f"h{i}" for i in range(9)]].to_numpy().reshape(-1, 3, 3)
    foot = np.column_stack(((final.x0+final.x1)/2, final.y1)) / 3
    hp = hom_project(foot[:, None], H)[:, 0] / 10
    output["tracklets_foot_vs_H_m"] = quantiles(np.linalg.norm(hp-final[["field_x_m", "field_y_m"]].to_numpy(), axis=-1))
    output["matched_triangulated_ball_and_2d_rows"] = len(matches)
    output["pitch_centre_from_kickoff_in_ball_gt_dm"] = (pitch_reference * 10).tolist()
    write_json(cfg["output"] / "metrics/ball_geometry.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ball-audit", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.ball_audit:
        audit_ball(cfg)
    else:
        gather(cfg, args.smoke)
