"""Apply the FIFA-selected residual model and place SAM bodies in world metres."""

import argparse
import json
import os
import resource
import time

import numpy as np
import torch

from experiments.root_refinement.common import cam_to_world, world_to_cam
from field_converter.inference.world_alignment import camera_centers_world
from field_converter.training.features import build_frame_features

from .common import DEFAULT_CONFIG, clip_bounds, load_config, quantiles, read_npz, sha256, write_json, write_npz
from .refining import (
    HALF, POSE_2D, POSE_3D, camera_resets, denormalize, full_support, models_for, physical_features,
    predict_centres, resampled_features, rts,
)
from .video import packet_timestamps

# Exact mapping in fifa_3DCV_challenge/preprocess_seq.py, including its synthetic pelvis.
BODY25_SOURCE = np.array([0,69,6,8,41,5,7,62,-1,10,12,14,9,11,13,2,1,4,3,15,16,17,18,19,20])


def to_body25(mhr70):
    out = mhr70[..., BODY25_SOURCE, :].copy()
    out[..., 8, :] = (mhr70[..., 9, :] + mhr70[..., 10, :]) / 2
    return out


def put_at_root(points, hips, root):
    return points - hips[..., None, :] + root[..., None, :]


def project_camera(points, K):
    uv = np.einsum("...ij,...pj->...pi", K, points)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = uv[..., :2] / uv[..., 2:]
    return np.where((points[..., 2] > 0)[..., None], result, np.nan)


def dense_inputs(raw, rows, first, last):
    frames = raw["file_name"][rows]
    people, persons = np.unique(raw["tracklet_id"][rows], return_inverse=True)
    offsets = frames - first
    shape = (len(people), last-first)
    if np.unique(np.ravel_multi_index((persons, offsets), shape)).size != len(rows):
        raise ValueError("A tracklet has duplicate observations on the source timeline")
    selected = np.searchsorted(raw["camera_frames"], np.arange(first, last))
    if not np.array_equal(raw["camera_frames"][selected], np.arange(first, last)):
        raise ValueError("Dense clip cameras are incomplete")
    physical = {key: raw[key][selected] for key in ("K", "R", "t", "k")}
    for dest, key, convert in (
        ("box", "bbox_source", np.asarray), (POSE_3D, "pred_keypoints_3d", to_body25),
        (POSE_2D, "pred_keypoints_2d", to_body25),
    ):
        source = convert(raw[key][rows])
        dense = np.full((*shape, *source.shape[1:]), np.nan, dtype=source.dtype)
        dense[persons, offsets] = source
        physical[dest] = dense
    return physical, persons, offsets


def place_directory(cfg, working, smoke):
    start_time = time.perf_counter()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.set_num_interop_threads(1)
    geometry = json.loads((cfg["output"] / "metrics/geometry.json").read_text())
    if not geometry["manual_landmarks"]:
        raise ValueError("Complete the independent visual geometry audit first")
    mhr = cfg.get("mhr_audit") or json.loads((cfg["output"] / "metrics/mhr_roundtrip.json").read_text())
    if not mhr["passed"]:
        raise ValueError("MHR round trip did not pass")
    decision = json.loads((cfg["output"] / "metrics/temporal_adaptation.json").read_text())["deployment"]
    method = decision["method"]
    networks, schema, stats, files = models_for(decision["fold"], decision["seed"], tcn=method in ("B","C","F"))
    checkpoints = {key: {"path": str(path), "sha256": sha256(path)} for key, path in files.items()}
    if "field_checkpoint_hashes" in cfg and {
        key: item["sha256"] for key, item in checkpoints.items()
    } != cfg["field_checkpoint_hashes"]:
        raise ValueError("Field Converter checkpoints, normalisation or model configuration differ from the pilot")
    raw = read_npz(working / "joined.npz")
    if smoke:
        stage = read_npz(cfg["output"] / "predictions/sam_inputs.npz")
        selected = np.searchsorted(stage["camera_frames"], raw["camera_frames"])
        R_world_rotation = raw["R_source"][0].T @ raw["R"][0]
        centre_offset = raw["t"][0] - stage["t"][selected[0]]
        center = raw["R_source"][0].T @ centre_offset
        raw["R"] = stage["R"] @ R_world_rotation
        raw["t"] = stage["t"] + np.einsum("fij,j->fi", stage["R"], center)
        for key in ("camera_frames", "K", "k"):
            raw[key] = stage[key]
    point3d, point2d = to_body25(raw["pred_keypoints_3d"]), to_body25(raw["pred_keypoints_2d"])
    hips = point3d[:, [9, 12]].mean(axis=1)
    n = len(hips)
    root_stages = ("sam_native", "ground", "field_converter", "final")
    roots = {f"root_{name}_camera": np.full((n, 3), np.nan, np.float32) for name in root_stages}
    roots["root_sam_native_camera"][:] = hips + raw["pred_cam_t"]
    codes = np.full(n, "failed", dtype="U25")
    tcn_context = np.zeros(n, bool)
    filtered = np.zeros(n, bool)
    applied_tcn = np.zeros(n, bool)
    timestamps = packet_timestamps(cfg) / 1000
    size = (cfg["width"], cfg["height"])
    time_sections = {"features": 0.0, "networks": 0.0, "rts": 0.0}
    for clip in cfg["clips"]:
        rows = np.flatnonzero(raw["clip"] == clip["name"])
        if not len(rows):
            continue
        first, last = clip_bounds(cfg, clip)
        t0 = time.perf_counter()
        physical, people, frames = dense_inputs(raw, rows, first, last)
        prepared = physical_features(physical, files["stats"], size)
        payload = prepared.normalized
        R, t = physical["R"], physical["t"]
        reset = camera_resets(R, t, timestamps[first:last])
        reset |= np.isin(np.arange(first,last), geometry.get("pitch_clip_visual_cut_frames", []))
        view = physical[POSE_2D]
        in_view = np.isfinite(view).all(axis=-1) & (view[..., 0]>=0) & (view[..., 0]<size[0])
        in_view &= (view[..., 1]>=0) & (view[..., 1]<size[1])
        payload["valid_joints"] &= in_view
        initial = prepared.raw["root_init_cam"]
        valid_ground = prepared.raw["root_init_valid"] & (initial[..., 2] > 0)
        valid_model = valid_ground & payload["valid_mask"]
        # Mirror the historical TCN geometric size/margin checks and use
        # predicted in-image keypoints as the available visibility proxy.
        x0,y0,x1,y1 = np.moveaxis(physical["box"], -1, 0)
        valid_tcn = valid_model & in_view.all(axis=-1) & (x1-x0>=12) & (y1-y0>=8)
        valid_tcn &= (x0>=15) & (y0>=15) & (x1<=size[0]-15) & (y1<=size[1]-15)
        x25 = build_frame_features(payload, schema, valid_mask=valid_model)
        if method in ("C", "F"):
            x50, dense_valid, breaks50 = resampled_features(physical, payload, valid_tcn, reset, schema, files["stats"], size)
            complete = full_support(dense_valid, breaks50)[:, ::2]
        else:
            complete = full_support(valid_tcn, reset)
        time_sections["features"] += time.perf_counter()-t0
        t0 = time.perf_counter()
        p, f = np.nonzero(valid_model)
        mlp = np.full_like(initial, np.nan)
        mlp[p, f] = denormalize(predict_centres(networks["mlp"], x25, payload["root_init_norm"], p, f, radius=0, batch=512), stats)
        tcn = np.full_like(initial, np.nan)
        if method in ("B", "C", "F"):
            p, f = np.nonzero(complete)
            if method == "B":
                pred = predict_centres(networks["tcn"], x25, payload["root_init_norm"], p, f, radius=HALF)
            else:
                init50 = np.full((initial.shape[0], 2*initial.shape[1]-1, 3), np.nan, np.float32)
                init50[:, ::2] = payload["root_init_norm"]
                pred = predict_centres(networks["tcn"], x50, init50, p, f*2, radius=HALF)
            tcn[p, f] = denormalize(pred, stats)
        time_sections["networks"] += time.perf_counter()-t0
        t0 = time.perf_counter()
        mlp_ok = np.isfinite(mlp).all(axis=-1) & (mlp[..., 2] > 0)
        tcn_ok = np.isfinite(tcn).all(axis=-1) & (tcn[..., 2] > 0)
        mlp[~mlp_ok], tcn[~tcn_ok] = np.nan, np.nan
        chosen_raw = np.where(tcn_ok[..., None], tcn, mlp)
        final = np.where(np.isfinite(chosen_raw), chosen_raw, initial)
        filtered_here = np.zeros(mlp_ok.shape, bool)
        if method in ("E",) or (method in ("B", "C", "F") and decision["fallback"] == "E"):
            m_world = cam_to_world(mlp, R[None], t[None])
            m_smooth = world_to_cam(rts(m_world, reset, decision["fallback_q"]), R[None], t[None])
            selected = mlp_ok & ~tcn_ok
            final[selected] = m_smooth[selected]
            filtered_here[selected] = np.linalg.norm(m_smooth[selected]-mlp[selected], axis=-1)>1e-6
        if method == "F":
            t_world = cam_to_world(tcn, R[None], t[None])
            t_smooth = world_to_cam(rts(t_world, reset, decision["rts"]), R[None], t[None])
            final[tcn_ok] = t_smooth[tcn_ok]
            filtered_here[tcn_ok] = np.linalg.norm(t_smooth[tcn_ok]-tcn[tcn_ok], axis=-1)>1e-6
        final[~valid_ground] = np.nan
        local_codes = np.full(valid_ground.shape, "failed", dtype="U25")
        local_codes[valid_ground] = "ground_only"
        local_codes[mlp_ok] = "mlp"
        local_codes[mlp_ok & filtered_here] = "mlp_rts"
        local_codes[tcn_ok] = "tcn_direct" if method == "B" else "tcn_resampled"
        local_codes[tcn_ok & filtered_here] = "tcn_resampled_rts"
        roots["root_ground_camera"][rows] = initial[people, frames]
        roots["root_field_converter_camera"][rows] = chosen_raw[people, frames]
        roots["root_final_camera"][rows] = final[people, frames]
        codes[rows] = local_codes[people, frames]
        tcn_context[rows] = complete[people, frames]
        filtered[rows] = filtered_here[people, frames]
        applied_tcn[rows] = tcn_ok[people, frames]
        time_sections["rts"] += time.perf_counter()-t0
    indices = np.searchsorted(raw["camera_frames"], raw["file_name"])
    rotations, translation, K = [raw[key][indices] for key in ("R", "t", "K")]
    relative = point3d - hips[:, None]
    arrays = {
        "file_name": raw["file_name"], "detection_id": raw["detection_id"], "joints_2d": point2d,
        "joints_3d_relative": relative, "sam_origin_to_hips_camera": hips, "refinement_method": codes,
        "full_temporal_context": tcn_context, "rts_changes_root": filtered, "tcn_prediction_valid": applied_tcn,
        "valid_joint_mask": np.isfinite(point2d).all(axis=-1) & np.isfinite(relative).all(axis=-1),
    }
    for name in root_stages:
        root = roots[f"root_{name}_camera"]
        arrays[f"root_{name}_world"] = cam_to_world(root, rotations, translation).astype(np.float32)
        joints_cam = relative + root[:, None]
        joints_world = cam_to_world(joints_cam, rotations[:, None], translation[:, None]).astype(np.float32)
        arrays[f"joints_{name}_camera"] = joints_cam
        arrays[f"joints_{name}_world"] = joints_world
        uv = project_camera(joints_cam, K)
        pixel_diff = np.linalg.norm(uv-point2d, axis=-1)
        is_finite = np.isfinite(pixel_diff)
        error = np.full(n, np.nan, np.float32)
        np.divide(np.nansum(pixel_diff, axis=-1), is_finite.sum(axis=-1), where=is_finite.any(axis=-1), out=error)
        arrays[f"joints_{name}_reproj_px"] = error
    arrays["positive_depth_final"] = (arrays["joints_final_camera"][..., 2] > 0).all(axis=-1)
    arrays["below_pitch_joint"] = (arrays["joints_final_world"][..., 2] < -.15).any(axis=-1)
    # A true anatomical validity label would require a human or external reference.
    arrays["geometric_initialization_valid"] = np.isfinite(roots["root_ground_camera"]).all(axis=-1) & (roots["root_ground_camera"][:, 2] > 0)
    arrays["field_converter_prediction_valid"] = np.isfinite(roots["root_field_converter_camera"]).all(axis=-1)
    arrays["prediction_final_valid"] = np.isfinite(arrays["root_final_world"]).all(axis=-1) & arrays["positive_depth_final"]
    speed = np.full(n, np.nan, np.float32)
    order = np.lexsort((raw["file_name"], raw["tracklet_id"], raw["clip"]))
    previous, current = order[:-1], order[1:]
    linked = (raw["tracklet_id"][previous] == raw["tracklet_id"][current]) & (raw["clip"][previous] == raw["clip"][current])
    linked &= raw["file_name"][current] == raw["file_name"][previous] + 1
    valid_link = linked & arrays["prediction_final_valid"][previous] & arrays["prediction_final_valid"][current]
    previous, current = previous[valid_link], current[valid_link]
    gap = timestamps[raw["file_name"][current]]-timestamps[raw["file_name"][previous]]
    speed[current] = np.linalg.norm(arrays["root_final_world"][current]-arrays["root_final_world"][previous],axis=-1) / gap
    arrays["root_final_speed_mps"] = speed
    intermediate = working / "placed.npz"
    t0 = time.perf_counter()
    write_npz(intermediate, **arrays, **roots)
    time_sections["writing"] = time.perf_counter()-t0
    cameras = camera_centers_world(raw["R"], raw["t"])
    median = np.median(cameras, axis=0)
    central = raw["central"]
    counts = dict(zip(*[a.tolist() for a in np.unique(codes[central], return_counts=True)]))
    report = {
        "mode": cfg.get("dataset_scope", "audit_frames_only" if smoke else "full_pilot"), "selected_method": decision,
        "nominal_joint_validity": "finite 2D and 3D, plus predicted image bounds for temporal features",
        "camera_center_world_m": median.tolist(), "train_camera_mean_m": stats.mean_C.tolist(),
        "train_camera_std_m": stats.std_C.tolist(), "camera_center_zscores": ((median - stats.mean_C) / stats.std_C).tolist(),
        "checkpoint_hashes": checkpoints,
        "central_counts": counts, "central_full_context": int((tcn_context & central).sum()),
        "native_reprojection_px": quantiles(arrays["joints_sam_native_reproj_px"][central]),
        "ground_reprojection_px": quantiles(arrays["joints_ground_reproj_px"][central]),
        "fc_reprojection_px": quantiles(arrays["joints_field_converter_reproj_px"][central]),
        "final_reprojection_px": quantiles(arrays["joints_final_reproj_px"][central]),
        "timing_seconds": time_sections, "elapsed_seconds": time.perf_counter()-start_time,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    write_json(working / "field_converter.json", report)
    print(json.dumps({key: value for key, value in report.items() if not key.endswith("hashes")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    working = cfg["output"] / "predictions" / ("smoke" if args.smoke else "pilot")
    place_directory(cfg, working, args.smoke)
