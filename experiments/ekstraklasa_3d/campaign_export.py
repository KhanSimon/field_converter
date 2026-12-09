"""Export and index immutable Parquet/Zarr shards with native-frame context."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .campaign_config import DEFAULT_CAMPAIGN, cache_directory, chunk_receipt, chunks, half_slug, load_campaign, load_deployment, load_prepared, valid_cache_chunk
from .campaign_recovery import claim, retry_io
from .common import clip_bounds, sha256, write_json


def pilot_checkpoint_hashes(cfg):
    files = json.loads((cfg["pilot"]["output"] / "predictions/pilot/field_converter.json").read_text())
    return {key: item["sha256"] for key, item in files["checkpoint_hashes"].items()}


def place_work(cfg, working):
    job = working / "placement_view.json"
    fields = ("output", "clips", "margin_frames", "frame_count", "width", "height", "pts_csv",
              "field_checkpoint_hashes", "mhr_audit", "dataset_scope")
    write_json(job, {key: str(cfg[key]) if isinstance(cfg[key], Path) else cfg[key] for key in fields if key in cfg})
    subprocess.run([str(cfg["field_python"]), "-m", "experiments.ekstraklasa_3d.campaign_export",
                    "--place-view", str(job)], check=True)


def read_shard(path, cfg, prepared, deployment, index, begin, end):
    meta = json.loads((path / "manifest.json").read_text())
    offsets = prepared["observation_offsets"]
    expected = {
        "chunk_index": index, "first_frame": begin, "stop_frame": end, "frames": end-begin,
        "first_observation": offsets[index], "observations": offsets[index+1]-offsets[index],
        "sam_signature": deployment["signature"], "match_id": cfg["match_id"], "half_id": cfg["half_id"],
        "source_detection_sha256": prepared["source_detection_sha256"],
        "source_video_sha256": prepared["source_video_sha256"],
        "mhr_asset_sha256": deployment["mhr_roundtrip"]["asset_sha256"],
        "mhr_topology_sha256": deployment["mhr_roundtrip"]["face_sha256"],
    }
    if any(meta[key] != value for key, value in expected.items()):
        raise ValueError(f"Shard identity or range differs from the campaign: {path}")
    return meta


def run(cfg, available_only):
    import hashlib

    import numpy as np
    import pandas as pd

    from .dataset import export, validate
    from .gather import gather

    root = cfg["output"]
    prepared = load_prepared(cfg)
    selected = load_deployment(cfg)
    cache = cache_directory(cfg, selected)
    target = root / "dataset"
    scope = half_slug(cfg)
    entries = []
    contiguous_keys = hashlib.sha256()
    annotations = root / "prepared_annotations"
    for relative, digest in prepared["prepared_sha256"].items():
        if relative.startswith(("metrics/", "prepared_annotations/")) and retry_io(sha256, root / relative) != digest:
            raise ValueError(f"Prepared export input changed: {relative}")
    source_keys = pd.read_parquet(annotations / "tracklets.parquet",
                                  columns=["file_name", "detection_id"])
    ranges = chunks(cfg)
    ready = set()
    for index, (begin, end) in enumerate(ranges):
        expected = chunk_receipt(prepared, selected["signature"], index, begin, end)
        if valid_cache_chunk(cfg, cache, index, begin, end, expected):
            ready.add(index)
    if not available_only and len(ready) != len(ranges):
        missing = sorted(set(range(len(ranges)))-ready)
        raise RuntimeError(f"SAM receipts or frame packets are incomplete for chunks {missing}")
    width = cfg["cache_shard_frames"]
    total = prepared["observation_offsets"][-1]
    if len(source_keys) != total or total != prepared["observations"]:
        raise ValueError("The prepared source key cardinality changed")
    hashes = pilot_checkpoint_hashes(cfg)
    for index, (begin, end) in enumerate(ranges):
        final = target / "shards" / f"{index:04d}"
        clip = {"name": cfg["half_id"], "start": begin, "stop": end, "audit": []}
        low, high = clip_bounds(cfg, clip)
        if not (final / "manifest.json").is_file():
            cache_chunks = range(low//width, (high-1)//width+1)
            if not set(cache_chunks) <= ready:
                continue
            with claim(final / "manifest.json", timeout_s=900, acquire_at=target/"leases"/f"{index:04d}") as build:
                # The lease sits alongside the final directory. The manifest
                # itself is published together with the whole directory.
                if build:
                    with TemporaryDirectory(prefix="ek3d_h2_", dir=os.environ.get("SLURM_TMPDIR")) as temporary:
                        working = Path(temporary)
                        view = dict(cfg, clips=[clip], working_path=working, dataset_path=final,
                                    sam_cache_directory=cache, annotations_path=annotations,
                                    homography_path=annotations/"hom_smooth.csv",
                                    tracklet_index_path=annotations/"tracklet_index.parquet",
                                    mhr_audit=selected["mhr_roundtrip"], dataset_scope=f"{scope}_shard", chunk_index=index,
                                    first_observation=prepared["observation_offsets"][index], field_checkpoint_hashes=hashes)
                        retry_io(gather, view, False)
                        place_work(view, working)
                        retry_io(export, view, False)
        meta = read_shard(final, cfg, prepared, selected, index, begin, end)
        data = retry_io(validate, final, checksums=True)
        count = meta["observations"]
        keys = source_keys.iloc[meta["first_observation"]:meta["first_observation"]+count]
        np.testing.assert_array_equal(data.observations[["file_name", "detection_id"]].to_numpy(), keys.to_numpy())
        np.testing.assert_array_equal(data.frames.file_name, np.arange(begin, end))
        if {key: item["sha256"] for key, item in meta["field_converter_checkpoints"].items()} != hashes:
            raise ValueError(f"Field Converter checkpoint mismatch in {final}")
        contiguous_keys.update(keys.to_numpy().astype("<i8").tobytes())
        entries.append({
            "path": str(final.relative_to(target)), "first_frame": begin, "stop_frame": end,
            "first_observation": meta["first_observation"], "observations": count,
            "sha256": sha256(final / "manifest.json"),
        })
    if len(entries) != len(ranges):
        print(f"{len(entries)} out of {len(ranges)} export shards available", flush=True)
        return
    write_json(target / "manifest.json", {
        "schema_version": 1, "scope": f"{scope}_sharded", "match_id": cfg["match_id"], "half_id": cfg["half_id"],
        "fps": cfg["fps"], "frames": cfg["frame_count"], "observations": total,
        "observation_key": ["match_id", "half_id", "file_name", "detection_id"],
        "observation_key_sha256": contiguous_keys.hexdigest(), "sam_signature": selected["signature"],
        "context_frames": cfg["margin_frames"], "shards": entries,
    })
    print(f"Published {len(entries)} validated Parquet/Zarr shards with {total} source observations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--place-view", type=Path)
    args = parser.parse_args()
    if args.place_view:
        from .place import place_directory

        view = json.loads(args.place_view.read_text())
        for field in ("output", "pts_csv"):
            if field in view:
                view[field] = Path(view[field])
        place_directory(view, args.place_view.parent, False)
    else:
        run(load_campaign(args.config), args.available)
