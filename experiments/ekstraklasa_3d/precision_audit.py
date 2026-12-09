"""Compare saved SAM and Field Converter outputs with exact source keys."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .campaign_config import DEFAULT_CAMPAIGN, load_campaign
from .campaign_export import pilot_checkpoint_hashes, place_work
from .common import KEY, ROOT, read_npz, sam_directory, write_json
from .gather import gather, write_table

STAGES = ("sam_native", "ground", "field_converter", "final")
THRESHOLDS_CM = (1, 2, 5, 10, 20, 30)
JOINTS = (
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist", "left_shoulder",
    "left_elbow", "left_wrist", "mid_hip", "right_hip", "right_knee", "right_ankle",
    "left_hip", "left_knee", "left_ankle", "right_eye", "left_eye", "right_ear",
    "left_ear", "left_big_toe", "left_small_toe", "left_heel", "right_big_toe",
    "right_small_toe", "right_heel",
)


def summary(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    result = {"n": len(a)}
    for label, score in zip(("median", "p95", "p99", "p99_9", "max"), np.quantile(a, [.5, .95, .99, .999, 1]) if len(a) else [None]*5):
        result[label] = None if score is None else float(score)
    result["mean"] = float(a.mean()) if len(a) else None
    for cm in THRESHOLDS_CM:
        count = int((a > cm/100).sum())
        result[f"n_gt_{cm}cm"] = count
        result[f"fraction_gt_{cm}cm"] = count/len(a) if len(a) else None
    return result


def delta(a, b):
    return np.linalg.norm(np.asarray(a, dtype=np.float64) - b, axis=-1)


def ray_roots(raw, placed):
    """Reconstruct all BODY25 candidate intersections on the calibrated plane."""
    i = np.searchsorted(raw["camera_frames"], raw["file_name"])
    K, R, t = (raw[name][i] for name in ("K", "R", "t"))
    if np.any(raw["k"] != 0):
        raise ValueError("This audit expects the verified Ball3D pinhole calibration")
    points = np.loadtxt(ROOT / "data/pitch_points.txt", dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    center = points.mean(axis=0)
    normal = np.linalg.svd(points-center, full_matrices=False)[2][-1]
    px, rel = placed["joints_2d"], placed["joints_3d_relative"]
    valid = np.isfinite(px).all(axis=-1) & np.isfinite(rel).all(axis=-1)
    heights = np.where(valid, rel[..., 1], -np.inf)
    chosen = heights.argmax(axis=1)
    top = np.take_along_axis(heights, chosen[:, None], axis=1)[:, 0]
    runner = np.sort(heights, axis=1)[:, -2]
    margin = np.full(len(rel), np.nan)
    finite = np.isfinite(runner)
    margin[finite] = top[finite] - runner[finite]
    pixels = np.concatenate((px, np.ones((*px.shape[:-1], 1))), axis=-1)
    rays = np.einsum("njc,ncw->njw", np.einsum("nkj,nij->nki", pixels, np.linalg.inv(K)), R)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    C = -np.einsum("nji,nj->ni", R, t)
    denominator = rays @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = ((center-C) @ normal)[:, None] / denominator
    hits = C[:, None] + rays * distance[..., None]
    hits[~(valid & (distance > 1e-8) & (np.abs(denominator) > 1e-8))] = np.nan
    # Production quantizes the ground hit to float32 before recovering the pelvis.
    hits = hits.astype(np.float32).astype(np.float64)
    roots = hits - np.einsum("njc,ncw->njw", rel, R)
    rows = np.arange(len(rel))
    np.testing.assert_allclose(roots[rows, chosen], placed["root_ground_world"], atol=2.5e-5, rtol=0, equal_nan=True)
    chosen[~valid.any(axis=1)] = -1
    return chosen, margin, hits, roots


def placement(cfg, clips, cache, directory, mhr=None, historical=False):
    directory.mkdir(parents=True, exist_ok=True)
    view = dict(cfg["pilot"], clips=clips, margin_frames=cfg["margin_frames"], working_path=directory,
                sam_cache_directory=cache, annotations_path=cfg["output"]/"prepared_annotations",
                field_checkpoint_hashes=pilot_checkpoint_hashes(cfg))
    if not historical:
        view["cache_shard_frames"] = cfg["cache_shard_frames"]
        view["mhr_audit"] = mhr
    gather(view, False)
    place_work(view, directory)
    raw = read_npz(directory/"joined.npz")
    placed = read_npz(directory/"placed.npz")
    return raw, placed


def table_for(a, b):
    ra, pa = a
    rb, pb = b
    for key in (*KEY, "clip", "tracklet_id", "central", "camera_frames", "K", "R", "t", "bbox_source"):
        np.testing.assert_array_equal(ra[key], rb[key])
    ia, ma, ha, ga = ray_roots(ra, pa)
    ib, mb, hb, gb = ray_roots(rb, pb)
    i = np.arange(len(ia))
    both = (ia >= 0) & (ib >= 0)
    same = both & (ia == ib)
    out = pd.DataFrame({key: ra[key] for key in (*KEY, "clip", "tracklet_id", "central")})
    out["contact_a"], out["contact_b"] = ia, ib
    out["contact_changed"] = both & ~same
    out["contact_margin_a_m"], out["contact_margin_b_m"] = ma, mb
    out["hit_delta_m"] = delta(ha[i, ia], hb[i, ib])
    out["same_contact_root_delta_m"] = delta(ga[i, ia], gb[i, ia])
    out["swap_contact_effect_b_m"] = delta(gb[i, ia], gb[i, ib])
    out["native_translation_delta_m"] = delta(ra["pred_cam_t"], rb["pred_cam_t"])
    out["sam_relative_joint_max_m"] = delta(ra["pred_keypoints_3d"], rb["pred_keypoints_3d"]).max(axis=1)
    out["sam_keypoint_max_px"] = delta(ra["pred_keypoints_2d"], rb["pred_keypoints_2d"]).max(axis=1)
    out["selected_pixel_delta_px"] = delta(pa["joints_2d"][i, ia], pb["joints_2d"][i, ib])
    out["same_contact_pixel_delta_px"] = delta(pa["joints_2d"][i, ia], pb["joints_2d"][i, ia])
    out["method_a"], out["method_b"] = pa["refinement_method"], pb["refinement_method"]
    out["validity_changed"] = pa["prediction_final_valid"] != pb["prediction_final_valid"]
    out["support_changed"] = pa["full_temporal_context"] != pb["full_temporal_context"]
    joints = {}
    for stage in STAGES:
        out[f"root_{stage}_m"] = delta(pa[f"root_{stage}_world"], pb[f"root_{stage}_world"])
        distances = delta(pa[f"joints_{stage}_world"], pb[f"joints_{stage}_world"])
        joints[stage] = distances
        safe = np.where(np.isfinite(distances), distances, -np.inf)
        out[f"joint_max_{stage}_m"] = np.where(np.isfinite(distances).any(axis=1), safe.max(axis=1), np.nan)
        for cm in THRESHOLDS_CM:
            out[f"joint_count_{stage}_gt_{cm}cm"] = (distances > cm/100).sum(axis=1)
    switch_frames = {
        key: group.file_name.to_numpy() for key, group in out[out.contact_changed].groupby("tracklet_id")
    }
    out["nearest_switch_frames"] = -1
    for key, group in out.groupby("tracklet_id"):
        if key in switch_frames:
            out.loc[group.index, "nearest_switch_frames"] = np.abs(
                group.file_name.to_numpy()[:, None] - switch_frames[key]
            ).min(axis=1)
    return out, joints


def bundles(table, joints, index):
    data = table.iloc[index]
    return {stage: {
        "root_observations": summary(data[f"root_{stage}_m"]),
        "individual_joints": summary(joints[stage][index]),
        "observations_with_joint": summary(data[f"joint_max_{stage}_m"]),
    } for stage in STAGES}


def compare(a, b, directory):
    directory.mkdir(parents=True, exist_ok=True)
    table, joints = table_for(a, b)
    central = table.index[table.central].to_numpy()
    result = {"units": "m", "frames": int(table.iloc[central].file_name.nunique()),
              "central_observations": len(central), "totals": bundles(table, joints, central),
              "contact_switches": int(table.iloc[central].contact_changed.sum()),
              "validity_changes": int(table.iloc[central].validity_changed.sum()),
              "support_changes": int(table.iloc[central].support_changed.sum()),
              "method_changes": int((table.iloc[central].method_a != table.iloc[central].method_b).sum())}
    records = []
    for field in ("clip", "file_name", "tracklet_id"):
        for value, frame in table.iloc[central].groupby(field):
            for stage, groups in bundles(table, joints, frame.index.to_numpy()).items():
                for unit, stats in groups.items():
                    records.append({"group": field, "value": str(value), "stage": stage, "unit": unit, **stats})
    write_table(directory/"grouped.parquet", pd.DataFrame(records))
    keys, values = [], []
    for stage, matrix in joints.items():
        local = np.argwhere(np.isfinite(matrix[central]))
        for row, joint in local:
            idx = central[row]
            keys.append((table.at[idx, "file_name"], table.at[idx, "detection_id"], stage, JOINTS[joint]))
            values.append(matrix[idx, joint])
    write_table(directory/"joint_distances.parquet", pd.DataFrame(keys, columns=KEY+["stage", "joint"]).assign(distance_m=values))
    write_table(directory/"observations_with_context.parquet", table)
    cases = {}
    for field in ("root_ground_m", "root_field_converter_m", "root_final_m", "joint_max_final_m"):
        indices = table.iloc[central][field].nlargest(5).index
        cases[field] = []
        for idx in indices:
            entry = json.loads(table.loc[idx].to_json())
            entry["body25_joint_at_maximum"] = JOINTS[int(np.nanargmax(joints["final"][idx]))]
            for label in ("a", "b"):
                entry[f"contact_{label}_name"] = JOINTS[entry[f"contact_{label}"]] if entry[f"contact_{label}"] >= 0 else None
            cases[field].append(entry)
    result["extremes"] = cases
    write_json(directory/"statistics.json", result)
    return result, table


def figures(cfg, a, b, result, table, directory):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from .video import frames, packet_timestamps

    directory.mkdir(parents=True, exist_ok=True)
    raw, pa = a
    _, pb = b
    cases = {(row["file_name"], row["detection_id"]): row for entries in result["extremes"].values() for row in entries[:1]}
    central = table[table.central]
    distinct = central[~central.tracklet_id.isin([r["tracklet_id"] for r in cases.values()])]
    for selection in (distinct.nlargest(1, "joint_max_final_m"),
                      central[central.contact_changed].nlargest(1, "root_ground_m")):
        for row in selection.to_dict("records"):
            cases[(row["file_name"], row["detection_id"])] = row
    pts = packet_timestamps(cfg["pilot"])
    for (frame, detection), row in cases.items():
        i = table.index[(table.file_name == frame) & (table.detection_id == detection)][0]
        _, _, image = next(frames(cfg["pilot"], frame, frame+1, pts))
        x0, y0, x1, y1 = raw["bbox_source"][i].astype(int)
        lo_x, lo_y = max(x0-25, 0), max(y0-25, 0)
        fig, (crop, world, series) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        crop.imshow(cv2.cvtColor(image[lo_y:y1+25, lo_x:x1+25], cv2.COLOR_BGR2RGB),
                    extent=(lo_x, min(x1+25, cfg["width"]), min(y1+25, cfg["height"]), lo_y))
        for placed, label, color, contact in ((pa, "P4", "#1a7be4", row["contact_a"]), (pb, "L40S", "#fa7623", row["contact_b"])):
            px = placed["joints_2d"][i]
            crop.scatter(*px.T, s=12, facecolors="none", edgecolors=color, label=label)
            if contact >= 0:
                crop.scatter(*px[contact], s=85, marker="x", color=color, label=f"{label} · {JOINTS[contact]}")
            pose = placed["joints_final_world"][i] - pa["root_final_world"][i]
            world.scatter(pose[:, 0], pose[:, 2], s=18, facecolors="none", edgecolors=color, label=label)
            if contact >= 0:
                world.scatter(pose[contact, 0], pose[contact, 2], s=65, marker="x", color=color)
        crop.set_title(f"Image {frame} · détection {detection} · tracklet {row['tracklet_id']}")
        crop.legend(fontsize=8, loc="best")
        world.set(title="Articulations monde après RTS", xlabel="ΔX depuis la racine P4 (m)", ylabel="ΔZ depuis la racine P4 (m)",
                  aspect="equal")
        world.legend(fontsize=8)
        track = table[(table.tracklet_id == row["tracklet_id"]) & (table.file_name.sub(frame).abs() <= 30)]
        timeline = np.arange(track.file_name.min(), track.file_name.max()+1)
        contiguous = track.set_index("file_name").reindex(timeline)
        for stage, label in (("sam_native", "SAM natif"), ("ground", "Ground"), ("field_converter", "Field Converter brut"), ("final", "Après RTS")):
            series.plot(timeline, contiguous[f"root_{stage}_m"] * 100, label=label)
        switched = track.loc[track.contact_changed, "file_name"]
        if len(switched):
            series.scatter(switched, np.zeros(len(switched)), marker="|", color="black", label="Contact différent")
        series.axvline(frame, color="grey", lw=1, ls="--")
        series.set(xlabel="Image source", ylabel="Écart de racine (cm)")
        series.legend(fontsize=8)
        fig.savefig(directory/f"frame_{frame}_detection_{detection}.png", dpi=160)
        plt.close(fig)


def baseline(cfg, figures_only=False):
    out = cfg["output"]
    benchmark = json.loads((out/"metrics/benchmark_l40s.json").read_text())
    clips = [{**clip, "start": lo+cfg["margin_frames"], "stop": hi-cfg["margin_frames"], "audit": []}
             for clip, (lo, hi) in zip(cfg["pilot"]["clips"], cfg["benchmark"]["steady_spans"], strict=True)]
    directory = out/"audit_precision/historique"
    with TemporaryDirectory(prefix="ek3d_precision_") as work:
        work = Path(work)
        a = placement(cfg, clips, sam_directory(cfg["pilot"]), work/"p4", historical=True)
        b = placement(cfg, clips, out/"predictions/sam_raw"/benchmark["selected_signature"],
                      work/"l40s", mhr=benchmark["mhr_roundtrip"])
        if figures_only:
            result = json.loads((directory/"statistics.json").read_text())
            table = pd.read_parquet(directory/"observations_with_context.parquet")
        else:
            result, table = compare(a, b, directory)
        figures(cfg, a, b, result, table, directory/"figures")
    print(json.dumps({key: [v[key2] for key2 in KEY] for key, (v, *_) in result["extremes"].items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    baseline(load_campaign(args.config), args.figures_only)
