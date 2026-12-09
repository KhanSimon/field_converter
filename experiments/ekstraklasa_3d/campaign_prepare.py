"""Freeze Half 2 input keys, cameras, annotations and the decoded timeline on CPU."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit, provenance, stage
from .campaign_config import DEFAULT_CAMPAIGN, chunks, load_campaign
from .common import BOX, KEY, read_npz, sha256, write_atomic, write_json
from .gather import observations_and_events, read_ball
from .video import frames, packet_timestamps


def snapshot_annotations(cfg, files):
    root = cfg["output"]
    attachments = {
        "prepared_annotations/hom_smooth.csv": cfg["source"] / "hom_smooth.csv",
        "prepared_annotations/tracklet_index.parquet": cfg["tracking"] / "tracklet_index.parquet",
    }
    for relative, source in attachments.items():
        if relative not in files:
            write_atomic(root / relative, lambda p: shutil.copyfile(source, p))
            files[relative] = sha256(root / relative)


def prepare(cfg):
    root = cfg["output"]
    pilot = cfg["pilot"]["output"]
    receipt = root / "configs/prepared_half2.json"
    if receipt.is_file():
        existing = json.loads(receipt.read_text())
        if all(sha256(root / file) == digest for file, digest in existing["prepared_sha256"].items()):
            old_count = len(existing["prepared_sha256"])
            snapshot_annotations(cfg, existing["prepared_sha256"])
            if old_count != len(existing["prepared_sha256"]):
                write_json(receipt, existing)
            print(f"Already prepared {existing['frames']} frames and {existing['observations']} observations")
            return
        raise ValueError(f"{receipt}: prepared files changed")
    for name in ("data_inventory.json", "temporal_adaptation.json", "video_packet_pts.csv", "ball_timing.json"):
        write_atomic(root / "metrics" / name, lambda p: shutil.copyfile(pilot / "metrics" / name, p))
    audit_inventory = json.loads((root / "metrics/data_inventory.json").read_text())
    source_digest = sha256(cfg["source"] / "detection/detection.feather")
    if source_digest != audit_inventory["annotations_sha256"]:
        raise ValueError("Source Feather differs from the original audit")
    provenance.main(cfg)
    original = json.loads((pilot / "configs/sam_files.json").read_text())
    current = json.loads((root / "configs/sam_files.json").read_text())
    asset_keys = set(current) - {"sam.py", "video.py"}
    if asset_keys != set(original) - {"sam.py", "video.py"} or any(
        current[name]["sha256"] != original[name]["sha256"] for name in asset_keys
    ):
        raise ValueError("Video, SAM checkpoint or model sources differ from the pilot")

    view = dict(cfg, clips=[{"name": cfg["half_id"], "start": 0, "stop": cfg["frame_count"], "audit": []}])
    timeline = np.arange(cfg["frame_count"], dtype=np.int64)
    pts = packet_timestamps(view)
    np.testing.assert_array_equal(pts, timeline * (1000 // cfg["fps"]))
    stage.main(view, timeline)
    staged = read_npz(root / "predictions/sam_inputs.npz")
    observations, events = observations_and_events(view, timeline)
    for key in KEY:
        np.testing.assert_array_equal(staged[key], observations[key])
    np.testing.assert_array_equal(staged["bbox_source"], observations[BOX].to_numpy(dtype=np.float32))
    if not observations.keep_for_inference.all() or len(observations) != audit_inventory["source_people"]:
        raise ValueError("Prepared observations differ from the validated source population")

    b2d, b3d = read_ball(view, timeline)
    for name, table in (("tracklets", observations), ("review_events", events), ("ball_2d", b2d), ("ball_3d", b3d)):
        if "file_name" in table:
            table = table.sort_values("file_name", kind="stable", ignore_index=True)
        write_atomic(root / "prepared_annotations" / f"{name}.parquet",
                     lambda p: table.to_parquet(p, index=False, compression="zstd", row_group_size=32768))
    print("Cameras and annotations matched; verifying all presentation times and image cuts", flush=True)
    audit.geometry(view)
    boundaries = [start for start, _ in chunks(cfg)[1:]]
    for boundary in boundaries:
        for _ in frames(view, boundary-1, boundary+2, pts):
            pass
    geometry = json.loads((root / "metrics/geometry.json").read_text())
    geometry["decoded_frames"] = geometry.pop("pilot_core_frames_decoded")
    geometry["chunk_seek_boundaries_verified"] = len(boundaries)
    write_json(root / "metrics/geometry.json", geometry)

    tracked = [
        "predictions/sam_inputs.npz", "configs/sam_files.json", "metrics/video_packet_pts.csv",
        "metrics/geometry.json", "metrics/temporal_adaptation.json", "metrics/data_inventory.json",
        *[f"prepared_annotations/{name}.parquet" for name in ("tracklets", "review_events", "ball_2d", "ball_3d")],
    ]
    receipt_data = {
        "match_id": cfg["match_id"], "half_id": cfg["half_id"], "frames": len(pts),
        "observations": len(observations), "tracklets": int(observations.tracklet_id.nunique()),
        "review_events": len(events), "ball_2d_rows": len(b2d), "ball_3d_rows": len(b3d),
        "chunk_frames": cfg["cache_shard_frames"], "context_frames": cfg["margin_frames"],
        "observation_offsets": np.searchsorted(staged["file_name"], [0, *[stop for _, stop in chunks(cfg)]]).tolist(),
        "source_detection_sha256": source_digest,
        "source_video_sha256": current["video"]["sha256"],
        "prepared_sha256": {file: sha256(root / file) for file in tracked},
    }
    snapshot_annotations(cfg, receipt_data["prepared_sha256"])
    write_json(receipt, receipt_data)
    print(f"Prepared {len(pts)} frames and {len(observations)} observations across {len(chunks(cfg))} chunks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    prepare(load_campaign(parser.parse_args().config))
