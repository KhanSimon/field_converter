from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from field_converter.ablation.common import (campaign_output_dir, fold_data_dirs,
                                            resolve_project_path, write_json_atomic, read_sequences)
from field_converter.ablation.prepare import prepare_campaign
from .plan import generate_plan
from .config import load_manifest
from field_converter.postprocessing.smoothing import validate_timestamps
from field_converter.training.filters import filter_valid_mask_bbox_geometry, filter_valid_mask_in_image


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_populations(output: Path, audit: dict[str, Any], fold: str | None = None) -> None:
    for name, population in audit["populations"].items():
        if fold is not None and name != fold:
            continue
        for split in ("valid", "test"):
            path = output / "populations" / f"{name}_{split}.npy"
            if file_hash(path) != population[split]["sha256"]:
                raise ValueError(f"Frozen evaluation population changed: {name}/{split}")


def video_timeline(video_path: Path, length: int, expected_fps: float, *,
                   cut_threshold: float = 0.7) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode actual presentation times; never silently substitute frame/FPS.

    Histogram discontinuities are conservative additional shot boundaries.
    Authoritative reset/shot/track masks can be provided in timeline overrides.
    """
    import cv2  # already present in cv_train_clean; optional outside media preparation
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or not np.isclose(fps, expected_fps, rtol=0.002):
        capture.release()
        raise ValueError(f"{video_path}: video FPS {fps} != declared context FPS {expected_fps}")
    times, cuts = [], []
    previous = None
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            times.append(float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000)
            small = cv2.cvtColor(cv2.resize(image, (96, 54)), cv2.COLOR_BGR2HSV)
            histogram = cv2.calcHist([small], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(histogram, histogram, alpha=1, norm_type=cv2.NORM_L1)
            cuts.append(previous is not None and cv2.compareHist(previous, histogram, cv2.HISTCMP_BHATTACHARYYA) > cut_threshold)
            previous = histogram
    finally:
        capture.release()
    timestamps = validate_timestamps(np.asarray(times), length)
    dt = np.diff(timestamps)
    if len(dt) and not np.isclose(np.median(dt), 1 / expected_fps, rtol=.002):
        raise ValueError(f"Unexpected timestamp cadence in {video_path}")
    stat = video_path.stat()
    return timestamps, np.asarray(cuts, dtype=bool), {"source": str(video_path), "fps": fps,
            "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "timestamp_source": "OpenCV decoded video presentation times (CAP_PROP_POS_MSEC)",
            "cut_detector": "HSV histogram Bhattacharyya distance", "cut_threshold": cut_threshold,
            "detected_cuts": int(np.sum(cuts))}


def prepare_comparison(manifest_path: Path) -> dict[str, Any]:
    _, manifest = load_manifest(manifest_path)
    plan = generate_plan(manifest_path)
    if read_sequences(manifest) != list(plan["source_data"]):
        raise ValueError("The source sequence list changed after the campaign was frozen")
    raw_dir = Path(manifest["data_dir"]) / manifest["preprocessing"]["raw_features_dirname"]
    for sequence, expected in plan["source_data"].items():
        stat = (raw_dir / f"{sequence}.npz").stat()
        if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != expected:
            raise ValueError(f"Raw source features changed after plan creation: {sequence}")
    overrides = manifest["campaign"]["context"].get("timeline_overrides_dir")
    if overrides:
        for sequence, expected in plan["timeline_override_hashes"].items():
            if file_hash(Path(overrides) / f"{sequence}.npz") != expected:
                raise ValueError(f"Authoritative timeline changed after plan creation: {sequence}")
    output = campaign_output_dir(manifest)
    timeline_dir = output / "timelines"
    timeline_dir.mkdir(exist_ok=True)
    prepared_path = output / "prepared.json"
    if prepared_path.exists():
        previous = json.loads(prepared_path.read_text())
        if previous["plan_hash"] != plan["plan_hash"]:
            raise ValueError("Prepared data belong to another frozen plan")
        for path, fingerprint in previous["derived_files"].items():
            stat = Path(path).stat()
            if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != fingerprint:
                raise ValueError(f"Prepared data changed: {path}")
        for sequence, fingerprint in previous["timelines"].items():
            if file_hash(timeline_dir / f"{sequence}.npz") != fingerprint["sha256"]:
                raise ValueError(f"Frozen timeline changed: {sequence}")
        verify_populations(output, previous)
        print("[skip] comparison preprocessing is complete")
        return previous
    settings = manifest["campaign"]
    data = resolve_project_path(manifest["data_dir"])
    override_value = settings["context"].get("timeline_overrides_dir")
    overrides = resolve_project_path(override_value) if override_value else None
    provenance = {}
    for sequence in plan["source_data"]:
        raw_path = data / manifest["preprocessing"]["raw_features_dirname"] / f"{sequence}.npz"
        path = timeline_dir / f"{sequence}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as existing:
                saved_meta = json.loads(str(existing["provenance_json"].item()))
            source_path = Path(saved_meta["source"]) if "source" in saved_meta else None
            if source_path is not None and source_path.exists() and "mtime_ns" in saved_meta:
                stat = source_path.stat()
                if stat.st_mtime_ns != saved_meta["mtime_ns"] or stat.st_size != saved_meta["bytes"]:
                    raise ValueError(f"Timeline source changed during preparation: {source_path}")
            provenance[sequence] = {**saved_meta, "sha256": file_hash(path)}
            continue
        with np.load(raw_path, allow_pickle=True) as raw:
            T = raw["valid_mask"].shape[1]
            payload = {key: raw[key] for key in ("timestamps_s", "reset_mask", "shot_ids", "shot_id", "track_ids", "track_id", "segment_ids", "segment_id") if key in raw.files}
            R, t = raw["R"].astype(float), raw["t"].astype(float)
        meta: dict[str, Any] = {}
        override = overrides / f"{sequence}.npz" if overrides is not None else None
        if override is not None and override.exists():
            with np.load(override, allow_pickle=False) as supplied:
                payload.update({key: supplied[key] for key in supplied.files})
            meta = {"timestamp_source": "explicit timeline override", "source": str(override), "sha256": file_hash(override)}
        elif "timestamps_s" not in payload:
            videos = [data / "videos_gt" / f"{sequence}{suffix}" for suffix in (".mov", ".mp4", ".mkv")]
            video = next((p for p in videos if p.exists()), None)
            if video is None:
                raise FileNotFoundError(f"No timestamps/video for {sequence}; provide a timeline_overrides_dir")
            times, cuts, meta = video_timeline(video, T, settings["context"]["fps"],
                                             cut_threshold=settings["context"]["cut_histogram_threshold"])
            payload["timestamps_s"] = times
            payload["reset_mask"] = np.asarray(payload.get("reset_mask", np.zeros(T)), dtype=bool) | cuts
        timestamps = validate_timestamps(payload["timestamps_s"], T)
        if len(timestamps) > 1 and not np.isclose(np.median(np.diff(timestamps)), 1 / settings["context"]["fps"], rtol=.002):
            raise ValueError(f"{sequence}: timestamp cadence does not confirm context FPS")
        # A discontinuity in extrinsics also resets context. This acts on
        # camera metadata, never on player prediction/GT errors or jump height.
        relative_R = np.einsum("tij,tkj->tik", R[1:], R[:-1])
        angle = np.rad2deg(np.arccos(np.clip((np.trace(relative_R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        centers = -np.einsum("tji,tj->ti", R, t)
        camera_cuts = np.r_[False, (angle > settings["context"]["camera_reset_degrees"]) |
                              (np.linalg.norm(np.diff(centers, axis=0), axis=1) > settings["context"]["camera_reset_metres"])]
        reset = np.asarray(payload.get("reset_mask", np.zeros(T)), dtype=bool)
        payload["reset_mask"] = reset | camera_cuts
        meta["camera_discontinuity_resets"] = int(camera_cuts.sum())
        payload["provenance_json"] = np.asarray(json.dumps(meta))
        np.savez_compressed(path, **payload)
        provenance[sequence] = {**meta, "sha256": file_hash(path)}
        print(f"Timeline {sequence}: {T} real timestamps", flush=True)
    # Existing grouped-split normalizer fits statistics on train only.
    report = prepare_campaign(Path(plan["manifest"]))
    population = {}
    derived_files = {}
    for fold, spec in plan["folds"].items():
        features, roots = fold_data_dirs(manifest, fold)
        population[fold] = {}
        for split in ("valid", "test"):
            ids = []
            for sid, sequence in enumerate(spec["sequences"][split]):
                with np.load(features / split / f"{sequence}.npz", allow_pickle=True) as payload:
                    valid = payload["valid_mask"].astype(bool)
                    valid &= np.isfinite(payload["Y_root_cam_gt"]).all(axis=-1)
                    filters = settings["dataset_filters"]
                    valid = filter_valid_mask_bbox_geometry(valid_mask=valid, boxes_xyxy=payload["boxes_xyxy"],
                                image_size=payload["image_size"], min_bbox_width_px=filters["min_bbox_width_px"],
                                min_bbox_height_px=filters["min_bbox_height_px"], min_bbox_margin_px=filters["min_bbox_margin_px"])
                    if filters["min_in_image_joints_ratio"] is not None:
                        valid = filter_valid_mask_in_image(valid_mask=valid, valid_joints=payload["valid_joints"],
                                    Y_2d_gt=payload["Y_2d_gt"], image_size=payload["image_size"],
                                    min_in_image_joints_ratio=filters["min_in_image_joints_ratio"])
                root_init = np.load(roots / split / f"{sequence}.npy", allow_pickle=False)
                valid &= np.isfinite(root_init).all(axis=-1)
                pairs = np.argwhere(valid)
                ids.append(np.c_[np.full(len(pairs), sid, dtype=np.int32), pairs])
            identifiers = np.concatenate(ids).astype(np.int32)
            target = output / "populations" / f"{fold}_{split}.npy"
            target.parent.mkdir(exist_ok=True)
            np.save(target, identifiers)
            population[fold][split] = {"sha256": file_hash(target), "frames": len(identifiers)}
        population[fold]["normalization_stats_sha256"] = file_hash(features / "normalization_stats.npz")
        for path in sorted(features.rglob("*.npz")) + sorted(roots.rglob("*.npy")):
            stat = path.stat()
            derived_files[str(path)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    audit = {"plan_hash": plan["plan_hash"], "timelines": provenance, "populations": population,
             "derived_files": derived_files,
             "normalization": "train matches only", "preprocessing": report}
    write_json_atomic(prepared_path, audit)
    return audit
