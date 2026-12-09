"""Prepare the first-half sources and reuse the audited L40S deployment."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import audit, ball_clock, provenance, stage
from .campaign_config import HALF1_CAMPAIGN, chunks, inference_signature, load_campaign, load_deployment, load_prepared, prepared_path
from .campaign_prepare import snapshot_annotations
from .campaign_recovery import claim
from .common import BOX, KEY, ROOT, read_npz, sha256, write_atomic, write_json
from .gather import observations_and_events, read_ball, world_definition
from .video import frames, packet_timestamps


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_annotation(root, name, table):
    if "file_name" in table:
        table = table.sort_values("file_name", kind="stable", ignore_index=True)
    write_atomic(root/"prepared_annotations"/f"{name}.parquet",
                 lambda p: table.to_parquet(p, index=False, compression="zstd", row_group_size=32768))


def source_receipt(cfg):
    return cfg["output"]/"configs/source_half1.json"


def check_source(cfg):
    root = cfg["output"]
    receipt = read(source_receipt(cfg))
    if (receipt["match_id"], receipt["half_id"], receipt["frames"]) != (
        cfg["match_id"], cfg["half_id"], cfg["frame_count"]
    ):
        raise ValueError("The Half 1 source receipt does not match the campaign")
    for file, digest in receipt["prepared_sha256"].items():
        if sha256(root/file) != digest:
            raise ValueError(f"Prepared Half 1 source changed: {file}")
    return receipt


def sources(cfg):
    root = cfg["output"]
    if source_receipt(cfg).is_file():
        check_source(cfg)
        print("Half 1 source inputs already verified", flush=True)
        return
    validated = load_campaign(cfg["validated_campaign"])
    approved = load_deployment(validated)
    half2_model = approved["spec"]["assets"]
    current = provenance.signatures(cfg)
    if {key: v["sha256"] for key, v in current.items() if key != "video"} != {
        key: digest for key, digest in half2_model.items() if key != "video"
    } or current["video"]["sha256"] == half2_model["video"]:
        raise ValueError("Half 1 requires its own video and the exact audited SAM assets")
    write_json(root/"configs/sam_files.json", current)
    pts_file = root/"metrics/video_packet_pts.csv"
    if not pts_file.is_file():
        def probe(destination):
            with destination.open("wb") as stream:
                subprocess.run([cfg["sam_gpu_python"].with_name("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                "-show_packets", "-show_entries", "packet=pts", "-of", "csv=p=0", cfg["video"]],
                               stdout=stream, check=True)
        write_atomic(pts_file, probe)
    timeline = np.arange(cfg["frame_count"])
    pts = packet_timestamps(cfg)
    np.testing.assert_array_equal(pts, timeline * (1000 // cfg["fps"]))
    source = cfg["source"] / "detection/detection.feather"
    table = pd.read_feather(source, columns=KEY+BOX+["category"])
    humans = table[table.category.isin(("player", "goalkeeper"))]
    np.testing.assert_array_equal(np.unique(humans.file_name), timeline)
    boxes = humans[BOX].to_numpy(dtype=float)
    bad_boxes = int((~(np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1))).sum())
    inventory = {"annotations_sha256": sha256(source), "source_people": len(humans), "invalid_boxes": bad_boxes,
                 "source_categories": table.category.value_counts().to_dict(),
                 "frames_in_source_people": len(timeline), "max_people": int(humans.groupby("file_name").size().max())}
    write_json(root/"metrics/data_inventory.json", inventory)
    stage.main(cfg, timeline)
    center, _ = world_definition()
    np.testing.assert_array_equal(read(cfg["landmarks_path"])["centre_source_m"], center)
    b2d, b3d = read_ball(cfg, timeline)
    write_annotation(root, "ball_2d", b2d)
    write_annotation(root, "ball_3d", b3d)
    ball_clock.run(cfg)
    write_atomic(root/"metrics/temporal_adaptation.json",
                 lambda p: p.write_bytes((validated["output"]/"metrics/temporal_adaptation.json").read_bytes()))
    print("Source annotations staged; checking the full decoded timeline and calibration", flush=True)
    audit.geometry(cfg)
    geometry = read(root/"metrics/geometry.json")
    if (geometry["pilot_core_frames_decoded"] != len(timeline) or not geometry["manual_landmarks"]
            or geometry["visible_points_KRt_vs_H_px"]["max"] > 1e-5
            or geometry["visual_calibration_px"]["max"] > 12):
        raise ValueError("Half 1 camera alignment did not meet the broadcast calibration checks")
    boundaries = [start for start, _ in chunks(cfg)[1:]]
    for boundary in boundaries:
        for _ in frames(cfg, boundary-1, boundary+2, pts):
            pass
    geometry["decoded_frames"] = geometry.pop("pilot_core_frames_decoded")
    geometry["chunk_seek_boundaries_verified"] = len(boundaries)
    write_json(root/"metrics/geometry.json", geometry)
    tracked = [
        "predictions/sam_inputs.npz", "configs/sam_files.json", "metrics/video_packet_pts.csv",
        "metrics/geometry.json", "metrics/temporal_adaptation.json", "metrics/data_inventory.json",
        "metrics/ball_timing.json", "prepared_annotations/ball_2d.parquet", "prepared_annotations/ball_3d.parquet",
    ]
    write_json(source_receipt(cfg), {
        "match_id": cfg["match_id"], "half_id": cfg["half_id"], "frames": len(pts),
        "observations": len(humans), "invalid_boxes": bad_boxes, "max_people": inventory["max_people"],
        "ball_2d_rows": len(b2d), "ball_3d_rows": len(b3d),
        "source_detection_sha256": inventory["annotations_sha256"], "source_video_sha256": current["video"]["sha256"],
        "half2_deployment_signature": approved["signature"],
        "prepared_sha256": {file: sha256(root/file) for file in tracked},
    })
    print(f"Verified sources for {len(pts)} frames and {len(humans)} Half 1 observations", flush=True)


def publish_tracking(cfg):
    root = cfg["output"]
    receipt = check_source(cfg)
    signature = receipt["source_detection_sha256"]
    if signature != sha256(cfg["source"]/"detection/detection.feather"):
        raise ValueError("The Half 1 detection file changed since source preparation")
    metadata = read(cfg["tracking"]/"metrics.json")
    if metadata["source_sha256"] != signature or metadata["frame_count"] != cfg["frame_count"]:
        raise ValueError("Tracklets belong to a different source or timeline")
    staged = read_npz(root/"predictions/sam_inputs.npz")
    observations, events = observations_and_events(cfg, staged["camera_frames"])
    for key in KEY:
        np.testing.assert_array_equal(observations[key], staged[key])
    np.testing.assert_array_equal(observations[BOX].to_numpy(dtype=np.float32), staged["bbox_source"])
    if metadata["source_people"] != len(observations):
        raise ValueError("Tracklets do not cover the expected population")
    tracklets = pd.read_parquet(cfg["tracking"]/"tracklet_index.parquet")
    valid = observations.tracklet_id >= 0
    if not np.array_equal(valid, observations.keep_for_inference.to_numpy(dtype=bool)):
        raise ValueError("Tracklet validity differs from the original tracker")
    if observations.loc[valid].duplicated(["file_name", "tracklet_id"]).any():
        raise ValueError("Duplicate tracklet association in one frame")
    # Keep every source row. An unassigned detection gets a distinct negative
    # singleton, so it cannot acquire temporal support from another player.
    observations.loc[~valid, "tracklet_id"] = -(np.flatnonzero(~valid.to_numpy()) + 1)
    write_annotation(root, "tracklets", observations)
    write_annotation(root, "review_events", events)
    hashes = dict(receipt["prepared_sha256"])
    for name in ("tracklets", "review_events"):
        file = f"prepared_annotations/{name}.parquet"
        hashes[file] = sha256(root/file)
    snapshot_annotations(cfg, hashes)
    offsets = np.searchsorted(staged["file_name"], [0, *[stop for _, stop in chunks(cfg)]])
    write_json(prepared_path(cfg), {
        **receipt, "tracklets": len(tracklets), "review_events": len(events),
        "unassigned_observations": int((~valid).sum()), "observation_offsets": offsets.tolist(),
        "chunk_frames": cfg["cache_shard_frames"], "context_frames": cfg["margin_frames"], "prepared_sha256": hashes,
    })
    print(f"Validated {len(tracklets)} tracklets and preserved all {len(observations)} source keys", flush=True)


def deployment(cfg):
    root = cfg["output"]
    receipt = check_source(cfg)
    reference = load_deployment(load_campaign(cfg["validated_campaign"]))
    if reference["signature"] != receipt["half2_deployment_signature"]:
        raise ValueError("Half 2's audited deployment changed after the Half 1 audit")
    assets = {name: item["sha256"] for name, item in read(root/"configs/sam_files.json").items()}
    spec = dict(reference["spec"], half_id=cfg["half_id"], assets=assets,
                input_sha256=receipt["prepared_sha256"]["predictions/sam_inputs.npz"],
                pts_sha256=receipt["prepared_sha256"]["metrics/video_packet_pts.csv"])
    driver = ROOT/"experiments/ekstraklasa_3d/sam_campaign.py"
    if sha256(driver) != spec["inference_driver_sha256"]:
        raise ValueError("The SAM inference driver differs from the audited release")
    rate = reference["estimate"]["obs_s_for_projection"]
    hours = receipt["observations"] / rate / 3600
    estimate = dict(reference["estimate"], observations=receipt["observations"], gpu_hours=hours,
                    gpu_hours_guarded=hours/.8, throughput_source="Half 2 audited L40S",
                    within_five_days=hours/.8 <= 120)
    write_json(root/"configs/deployment_l40s.json", {
        "signature": inference_signature(spec), "cap": reference["cap"], "spec": spec,
        "estimate": estimate, "mhr_roundtrip": reference["mhr_roundtrip"],
        "validated_runtime_signature": reference["signature"], "precheck_job": reference["precheck_job"],
        "precheck_report": reference["precheck_report"],
    })


def tracking(cfg):
    root = cfg["tracking"].parent
    with claim(prepared_path(cfg), acquire_at=root/"preparation") as build:
        if not build:
            load_prepared(cfg)
            load_deployment(cfg)
            print("Half 1 tracklets and deployment already published", flush=True)
            return
        receipt = check_source(cfg)
        if receipt["invalid_boxes"]:
            raise ValueError("The inherited tracking method requires finite boxes of positive size")
        source = cfg["source"] / "detection/detection.feather"
        if sha256(cfg["video"]) != receipt["source_video_sha256"]:
            raise ValueError("The Half 1 video changed after source preparation")
        half2 = load_campaign(cfg["validated_campaign"])
        tracker = half2["half_root"]/"src"
        module_dir = tracker/"new_dataset/tracking"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tracker), os.environ.get("PYTHONPATH", ""))))
        homography = cfg["source"]/"hom_smooth.csv"
        recipe = {
            "detection_sha256": receipt["source_detection_sha256"], "video_sha256": receipt["source_video_sha256"],
            "homographies_sha256": sha256(homography),
            "upstream_code_sha256": {file.name: sha256(file) for file in sorted(module_dir.glob("*.py"))},
            "final_tracking_base": "continuous",
        }
        recipe_path = root/"recipe.json"
        if recipe_path.is_file() and read(recipe_path) != recipe:
            raise ValueError("The saved Half 1 tracking inputs or method changed")
        write_json(recipe_path, recipe)

        def execute(module, *args):
            subprocess.run([cfg["data_python"], "-m", f"new_dataset.tracking.{module}", *args], env=env, check=True)

        def parquet_stage(filename, module, *args):
            path = root/filename
            if not path.is_file():
                with TemporaryDirectory(prefix=".ek3d_track_", dir=root) as work:
                    temporary = Path(work)/filename
                    execute(module, *args, "--output", temporary)
                    temporary.replace(path)
            return path

        common = ("--detections", source, "--homographies", homography, "--video", cfg["video"])
        local = parquet_stage("player_tracks.parquet", "player_tracking", *common)
        stitched = parquet_stage("player_tracks_global.parquet", "stitch_player_tracks", "--tracks", local,
                                 "--homographies", homography)
        continuous = parquet_stage("player_tracks_continuous.parquet", "player_tracking", *common, "--continuous")
        appearance = parquet_stage("appearance.parquet", "audit_appearance", "--source", source, "--video", cfg["video"])
        final = cfg["tracking"]
        if not (final/"metrics.json").is_file():
            if final.is_dir():
                final.rmdir()
            # The upstream finalizer replaces an empty directory, which BeeGFS rejects.
            with TemporaryDirectory(prefix="ek3d_h1_finalize_", dir="/tmp") as work:
                local_final = Path(work)/"results"
                execute("finalize_tracklets", "--source", source, "--stitched", stitched, "--continuous", continuous,
                        "--appearance", appearance, "--homographies", homography, "--output", local_final)
                with TemporaryDirectory(prefix=".ek3d_publish_", dir=root) as publication:
                    staged = Path(publication)/"results"
                    shutil.copytree(local_final, staged)
                    staged.rename(final)
        if sha256(homography) != recipe["homographies_sha256"]:
            raise ValueError("The source homography changed during tracking")
        deployment(cfg)
        publish_tracking(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HALF1_CAMPAIGN)
    parser.add_argument("step", choices=("sources", "tracking", "deployment"))
    args = parser.parse_args()
    cfg = load_campaign(args.config)
    if cfg["half_id"] != "half_1":
        raise ValueError("This adapter expects first-half broadcast inputs")
    {"sources": sources, "tracking": tracking, "deployment": deployment}[args.step](cfg)
