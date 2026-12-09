"""Shared paths and ranges for preparing a complete broadcast half."""

import hashlib
import json
import os
from pathlib import Path

from .campaign_recovery import exists, retry_io
from .common import ROOT, load_config

DEFAULT_CAMPAIGN = ROOT / "configs/ekstraklasa_3d/half2.json"
HALF1_CAMPAIGN = ROOT / "configs/ekstraklasa_3d/half1.json"


def load_campaign(path=DEFAULT_CAMPAIGN):
    spec = json.loads(Path(path).read_text())
    pilot = load_config(ROOT / spec["pilot_config"])
    cfg = dict(pilot)
    cfg.update(spec, output=(ROOT / spec["output"]).resolve(), pilot=pilot,
               margin_frames=int(spec["context_frames"]), cache_shard_frames=int(spec["chunk_frames"]))
    if cfg["half_id"] not in {"half_1", "half_2"} or cfg["cache_shard_frames"] <= 0 or cfg["margin_frames"] < 41:
        raise ValueError("A broadcast half and at least 41 frames of combined model support are required")
    if cfg["half_id"] == "half_1":
        cfg["half_root"] = cfg["source"] = (ROOT / spec["source"]).resolve()
        cfg["video"] = cfg["source"] / spec["video_name"]
        cfg["tracking"] = cfg["output"] / "tracking/results"
        cfg["landmarks_path"] = ROOT / spec["landmarks_path"]
        cfg["validated_campaign"] = ROOT / spec["validated_campaign"]
        cfg["clips"] = [{"name": cfg["half_id"], "start": 0, "stop": cfg["frame_count"], "audit": []}]
    return cfg


def chunks(cfg):
    width, length = cfg["cache_shard_frames"], cfg["frame_count"]
    return [(start, min(start + width, length)) for start in range(0, length, width)]


def packet_path(cfg, directory, frame):
    directory = Path(directory)
    width = cfg.get("cache_shard_frames")
    if width:
        directory = directory / f"{frame // width:04d}"
    return directory / f"{frame:06d}.npz"


def half_slug(cfg):
    return cfg["half_id"].replace("_", "")


def prepared_path(cfg):
    return cfg["output"] / "configs" / f"prepared_{half_slug(cfg)}.json"


def load_prepared(cfg):
    receipt = json.loads(prepared_path(cfg).read_text())
    if (receipt["match_id"], receipt["half_id"], receipt["frames"], receipt["chunk_frames"],
            receipt["context_frames"]) != (
            cfg["match_id"], cfg["half_id"], cfg["frame_count"], cfg["cache_shard_frames"], cfg["margin_frames"]):
        raise ValueError("This configuration does not match the prepared input timeline")
    offsets = receipt["observation_offsets"]
    if (len(offsets) != len(chunks(cfg)) + 1 or offsets[0] != 0 or offsets[-1] != receipt["observations"]
            or any(left >= right for left, right in zip(offsets, offsets[1:]))):
        raise ValueError("Prepared observation ranges are incomplete or not in source order")
    return receipt


def load_deployment(cfg, path=None):
    path = Path(path) if path is not None else cfg["output"] / "configs/deployment_l40s.json"
    if not path.is_file():
        raise FileNotFoundError(f"L40S fidelity and stability results are required: {path}")
    deployment = json.loads(path.read_text())
    if not deployment["estimate"]["validated_configuration"] or not deployment["mhr_roundtrip"]["passed"]:
        raise ValueError(f"{path}: L40S deployment is not validated")
    spec = deployment["spec"]
    if spec.get("schema_version") == 3:
        if (deployment["signature"] != inference_signature(spec)
                or deployment["cap"] != spec["max_batch"]
                or (spec["match_id"], spec["half_id"]) != (cfg["match_id"], cfg["half_id"])):
            raise ValueError(f"{path}: deployment identity or batch does not match its inference fingerprint")
    return deployment


def inference_signature(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def cache_directory(cfg, deployment):
    return cfg["output"] / "predictions/sam_raw" / deployment["signature"]


def completed_chunk(cache, index):
    return cache / "progress" / f"{index:04d}.json"


def chunk_receipt(prepared, signature, index, begin, end):
    offsets = prepared["observation_offsets"]
    return {"chunk": index, "begin": begin, "end": end, "signature": signature,
            "observations": offsets[index+1]-offsets[index],
            "source_detection_sha256": prepared["source_detection_sha256"]}


def valid_cache_chunk(cfg, cache, index, begin, end, expected):
    marker = completed_chunk(cache, index)
    if not exists(marker):
        return False
    if json.loads(retry_io(marker.read_text)) != expected:
        raise ValueError(f"{marker}: completion entry differs from frozen inputs")
    folder = packet_path(cfg, cache, begin).parent
    if not exists(folder):
        return False
    names = set(retry_io(os.listdir, folder))
    return all(f"{frame:06d}.npz" in names for frame in range(begin, end))
