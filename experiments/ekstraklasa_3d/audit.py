"""Read-only inventory and camera, source key, and presentation timeline audit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import BOX, DEFAULT_CONFIG, KEY, ROOT, clip_bounds, load_config, quantiles, sha256, write_atomic, write_json
from .stage import pilot_timeline, source_camera
from .video import frames, packet_timestamps

LANDMARKS = ROOT / "configs/ekstraklasa_3d/landmarks.json"


def coverage(tracks):
    ordered = tracks.sort_values(["tracklet_id", "file_name"], ignore_index=True)
    if ordered.duplicated(["tracklet_id", "file_name"]).any():
        raise ValueError("A tracklet contains two observations in a source frame")
    starts = np.flatnonzero(np.r_[True, (np.diff(ordered.tracklet_id) != 0) | (np.diff(ordered.file_name) != 1)])
    lengths = np.diff(np.r_[starts, len(ordered)])
    return {str(window): {"centres": int(np.maximum(lengths-window+1, 0).sum()),
                          "fraction": float(np.maximum(lengths-window+1, 0).sum()/len(ordered))}
            for window in (21, 41, 81)}


def inventory(cfg):
    files = sorted(path for path in cfg["half_root"].rglob("*") if path.is_file())
    suffixes = Counter(p.suffix.lower() for p in files)
    out = cfg["output"] / "metrics"
    write_atomic(out / "inventory.tsv", lambda p: p.write_text("octets\tchemin\n" + "\n".join(
        f"{f.stat().st_size}\t{f.relative_to(cfg['half_root'])}" for f in files) + "\n"))
    src = cfg["source"] / "detection/detection.feather"
    columns = KEY + BOX + ["category", "category_id", "score"]
    source = pd.read_feather(src, columns=columns)
    tracks = pd.read_parquet(cfg["tracking"] / "tracklets.parquet").sort_values(KEY, ignore_index=True)
    people = source[source.category.isin(["player", "goalkeeper"])].sort_values(KEY, ignore_index=True)
    pd.testing.assert_frame_equal(people[columns], tracks[columns], check_dtype=False, check_exact=True)
    duplicate = int(tracks.duplicated(KEY).sum())
    if duplicate or not tracks.keep_for_inference.all():
        raise ValueError("The final tracklets do not contain the expected complete source population")
    by_frame = tracks.groupby("file_name").size()
    current_metrics = json.loads((cfg["tracking"] / "metrics.json").read_text())
    actual_hash = sha256(src)
    if actual_hash != current_metrics["source_sha256"]:
        raise ValueError("Tracking source fingerprint differs from the original transfer")
    review = pd.read_parquet(cfg["tracking"] / "review_events.parquet")
    review_media = cfg["tracking"].parent / "review"
    samples = pd.read_csv(review_media / "samples.csv")
    continuous = pd.read_parquet(cfg["tracking"].parent / "player_tracks_continuous.parquet", columns=KEY + ["track_id"])
    pd.testing.assert_frame_equal(
        continuous.sort_values(KEY, ignore_index=True), tracks[KEY + ["track_id"]], check_dtype=False
    )
    appearance = pd.read_parquet(cfg["tracking"].parent / "appearance.parquet", columns=KEY)
    pd.testing.assert_frame_equal(appearance.sort_values(KEY, ignore_index=True), tracks[KEY], check_dtype=False)
    index = pd.read_parquet(cfg["tracking"] / "tracklet_index.parquet").sort_values("tracklet_id")
    counts = tracks.groupby("tracklet_id").size().to_numpy()
    np.testing.assert_array_equal(index.observations.to_numpy(), counts)
    audit_html = (review_media / "audit.html").read_text()
    import re
    media_refs = set(re.findall(r"media/[A-Z0-9_]+\.(?:jpg|mp4)", audit_html))
    missing_review = sorted(str(path) for path in media_refs if not (review_media/path).is_file())
    frame_dir = ROOT / "data/data_inference/frames/ekstraklasa_001999"
    pilot_core = tracks.file_name.isin(np.concatenate(
        [np.arange(c["start"], c["stop"]) for c in cfg["clips"]]
    ))
    with_context = tracks.file_name.isin(pilot_timeline(cfg))
    historical = {}
    local_pre = cfg["half_root"] / "src/new_dataset"
    for p in sorted(local_pre.rglob("*.py")):
        historical[str(p.relative_to(local_pre))] = sha256(p)
    summary = {
        "file_types": dict(suffixes), "file_count": len(files), "video_bytes": cfg["video"].stat().st_size,
        "annotations_sha256": actual_hash, "source_categories": source.category.value_counts().to_dict(),
        "frames_in_source_people": len(by_frame), "source_people": len(tracks), "source_key_duplicates": duplicate,
        "final_tracklets": int(tracks.tracklet_id.nunique()), "continuous_ids": int(tracks.track_id.nunique()),
        "extra_splits": int(((tracks.boundary_flags & 28) != 0).sum()),
        "max_people": int(by_frame.max()), "frames_above_22": int((by_frame > 22).sum()),
        "retained": int(tracks.keep_for_inference.sum()), "review_events": len(review),
        "review_samples": len(samples), "referenced_review_media": len(media_refs),
        "missing_referenced_review_media": missing_review, "coverage": coverage(tracks),
        "pilot_core_observations": int(pilot_core.sum()), "pilot_observations_including_context": int(with_context.sum()),
        "pilot_observations_by_clip": {
            c["name"]: int(tracks.file_name.between(c["start"], c["stop"]-1).sum()) for c in cfg["clips"]
        },
        "historical_extracted_jpg": len(list(frame_dir.glob("*.jpg"))),
        "frames_source_dir": len([p for p in (cfg["source"] / "frames").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]),
        "source_preprocessing_sha256": historical,
    }
    write_json(out / "data_inventory.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if not key.endswith("sha256")}, ensure_ascii=False), flush=True)


def project(xyz, K, R, t):
    xyz_cam = np.einsum("...ij,...pj->...pi", R, xyz) + t[..., None, :]
    uv = np.einsum("...ij,...pj->...pi", K, xyz_cam)
    with np.errstate(divide="ignore", invalid="ignore"):
        return uv[..., :2] / uv[..., 2:], xyz_cam[..., 2]


def hom_project(xy, H):
    xy1 = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)
    out = np.einsum("...ij,...pj->...pi", H, xy1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return out[..., :2] / out[..., 2:]


def pitch_lines(length, width):
    a, b = length / 2, width / 2
    circle = np.linspace(0, 2 * np.pi, 129)
    lines = [
        [(-a,-b), (a,-b), (a,b), (-a,b), (-a,-b)], [(0,-b), (0,b)],
        np.stack((9.15*np.cos(circle), 9.15*np.sin(circle)), axis=-1)
    ]
    for s in (-1, 1):
        for size, cross in ((16.5, 20.16), (5.5, 9.16)):
            lines.append([(s*a,-cross), (s*(a-size),-cross), (s*(a-size),cross), (s*a,cross)])
        angle = np.arccos(5.5/9.15)
        arc = np.linspace(-angle, angle, 64)
        lines.append(np.stack((s*(a-11-9.15*np.cos(arc)), 9.15*np.sin(arc)), axis=-1))
    return [np.c_[line, np.zeros(len(line))] for line in map(np.asarray, lines)]


def geometry(cfg):
    cv2.setNumThreads(1)
    params = json.loads(cfg.get("landmarks_path", LANDMARKS).read_text())
    center = np.asarray(params["centre_source_m"])
    length, width = params["length_m"], params["width_m"]
    camera, K, R, t, _ = source_camera(cfg)
    hom = pd.read_csv(cfg["source"] / "hom_smooth.csv").sort_values("frame_index")
    if not np.array_equal(hom.frame_index, np.arange(len(K))):
        raise ValueError("Homography and camera presentation indices differ")
    H = hom[[f"h{i}" for i in range(9)]].to_numpy().reshape(-1, 3, 3)
    scale = np.diag([cfg["width"]/cfg["calibration_size"][0], cfg["height"]/cfg["calibration_size"][1], 1])
    inverse_to_source_m = np.diag([.1,.1,1]) @ H @ np.linalg.inv(scale)
    inv = np.linalg.inv(inverse_to_source_m)
    source_points = np.concatenate(pitch_lines(length, width)) + center
    sample = source_points[::4]
    uv_camera, depths = project(sample, K, R, t)
    uv_h = hom_project(sample[:, :2], inv)
    valid = (depths > 0) & np.isfinite(uv_camera).all(axis=-1)
    visible = valid & (uv_camera[..., 0]>=0) & (uv_camera[..., 0]<cfg["width"]) & (uv_camera[..., 1]>=0) & (uv_camera[..., 1]<cfg["height"])
    errors_px = np.linalg.norm(uv_camera - uv_h, axis=-1)
    errors_m = np.linalg.norm(hom_project(uv_camera, inverse_to_source_m)-sample[:, :2], axis=-1)
    t_center = t + np.einsum("fij,j->fi", R, center)
    centered_px, _ = project(sample-center, K, R, t_center)
    rotation_row = max(float(np.max(np.abs(cv2.Rodrigues(camera.iloc[f][["rot_x","rot_y","rot_z"]].to_numpy())[0]-R[f])))
                       for f in range(0, len(R), 157))
    legacy_diffs = []
    for path in sorted((cfg["source"] / "cameras").glob("*.npz")):
        end = int(path.stem.split("_")[-1]) + 1
        with np.load(path, allow_pickle=False) as historical:
            start = end - len(historical["K"])
            for key, target in (("K", K), ("t", t_center), ("R", R)):
                legacy_diffs.append((key, float(np.max(np.abs(historical[key]-target[start:end])))))
    camera_center = -np.einsum("fji,fj->fi", R, t)
    pts = packet_timestamps(cfg)
    inventory_frames = set()
    records = []
    distances = []
    cuts = []
    vis = cfg["output"] / "visualizations"
    vis.mkdir(parents=True, exist_ok=True)
    for clip in cfg["clips"]:
        start, stop = clip["start"], clip["stop"]
        previous = None
        for f, _, bgr in frames(cfg, *clip_bounds(cfg, clip), pts):
            preview = cv2.resize(bgr, (160,90), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(preview, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0,1], None, [24,16], [0,180,0,256])
            cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
            if previous is not None:
                difference = cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA)
                distances.append(difference)
                if difference > .7:
                    cuts.append(f)
            previous = hist
            if start <= f < stop:
                inventory_frames.add(f)
            selected = [rec for rec in params["measurements"] if rec[0] == f]
            if not selected:
                continue
            for line in pitch_lines(length, width):
                line_uv, depth = project(line+center, K[f], R[f], t[f])
                if (depth > 0).all() and np.isfinite(line_uv).all():
                    cv2.polylines(bgr, [np.rint(line_uv).astype(np.int32)], False, (255, 190, 0), 2, cv2.LINE_AA)
            for _, label, xyz, pick in selected:
                world = np.asarray(xyz) + center
                k_uv, k_depth = project(world[None], K[f], R[f], t[f])
                h_uv = hom_project(world[None, :2], inv[f])
                pick_world = hom_project(np.asarray([pick]), inverse_to_source_m[f])[0]
                cv2.drawMarker(bgr, tuple(pick), (0, 190, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
                cv2.circle(bgr, tuple(np.rint(k_uv[0]).astype(int)), 8, (255, 190, 0), 2, cv2.LINE_AA)
                records.append({
                    "file_name": f, "label": label, "marked_pixel": pick, "reference_source_m": world.tolist(),
                    "camera_pixel": k_uv[0].tolist(), "homography_pixel": h_uv[0].tolist(),
                    "camera_depth_m": float(k_depth[0]),
                    "camera_marking_error_px": float(np.linalg.norm(k_uv[0]-pick)),
                    "homography_marking_error_px": float(np.linalg.norm(h_uv[0]-pick)),
                    "inverse_h_marking_error_m": float(np.linalg.norm(pick_world-world[:2])),
                })
            cv2.imwrite(str(vis / f"calibration_{f}.png"), bgr)
    # Historical extracted JPEG originals provide an independent frame-name
    # anchor. Include adjacent candidates and measure full-image PSNR.
    references = ROOT / "data/data_inference/frames/ekstraklasa_001999"
    comparisons = []
    for f in (1000, 1143, 1520, 1741, 1999):
        if cfg["half_id"] != "half_2":
            break
        original = cv2.imread(str(references / f"frame_{f:06d}.jpg"))
        if original is None:
            continue
        tests = {str(i-f): float(cv2.PSNR(original, image))
                 for i, _, image in frames(cfg, f-1, f+2, pts)}
        comparisons.append({"file_name": f, "psnr_db_by_offset": tests, "best_offset": int(max(tests, key=tests.get))})
    report = {
        "frame_count": len(pts), "pts_step_ms": sorted(np.unique(np.diff(pts)).tolist()),
        "first_pts_ms": int(pts[0]), "last_pts_ms": int(pts[-1]),
        "valid_rotation_max_orthogonality_error": float(np.max(np.abs(R @ np.swapaxes(R, 1, 2)-np.eye(3)))),
        "valid_rotation_max_determinant_error": float(np.max(np.abs(np.linalg.det(R)-1))),
        "rodrigues_vs_opencv_max": rotation_row,
        "centred_projection_max_px": float(np.max(np.linalg.norm(uv_camera-centered_px, axis=-1)[valid])),
        "legacy_archives": len(legacy_diffs)//3,
        "legacy_max_discrepancies": {key: max(value for name, value in legacy_diffs if name == key)
                                     for key in ("K", "t", "R")} if legacy_diffs else {},
        "visible_points_KRt_vs_H_px": quantiles(errors_px[visible]),
        "visible_points_KRt_vs_H_m": quantiles(errors_m[visible]),
        "min_visible_depth_m": float(depths[visible].min()),
        "camera_center_source_m_median": np.median(camera_center, axis=0).tolist(),
        "visual_calibration_px": quantiles([r["camera_marking_error_px"] for r in records]),
        "visual_calibration_m": quantiles([r["inverse_h_marking_error_m"] for r in records]),
        "manual_landmarks": records, "jpeg_index_alignment": comparisons,
        "pilot_core_frames_decoded": len(inventory_frames), "centre_source_m": center.tolist(),
        "pitch_clip_visual_cut_frames": cuts, "consecutive_image_histogram_distance": quantiles(distances),
        "dimensions_m": [length, width],
    }
    write_json(cfg["output"] / "metrics/geometry.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "manual_landmarks"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("step", choices=["inventory", "geometry"])
    args = parser.parse_args()
    {"inventory": inventory, "geometry": geometry}[args.step](load_config(args.config))
