"""Package a frame interval from an existing, validated Parquet/Zarr export."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .common import ROOT, sha256, write_atomic, write_json
from .dataset import write_zarr
from .gather import write_table
from .reader import BUNDLE, KEY, ShardedDataset, check_file, key_digest

PACKAGE = "ekstraklasa-3d-sample-30s"
POSE_FIELDS = (
    "joints_2d", "joints_3d_relative", "valid_joint_mask", "joints_final_world", "joints_final_camera",
    "root_final_world", "root_final_camera", "sam_origin_to_hips_camera",
)


def file_inventory(root):
    return {path.relative_to(root).as_posix(): sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}


def write_shard(data, target, mesh_directory, start, stop, offset, source_manifest_sha256):
    frames = data.frames.loc[data.frames.file_name.between(start, stop - 1)].copy()
    frames["camera_index"] = np.arange(len(frames), dtype=np.int64)
    cameras = data.cameras.loc[frames.file_name].reset_index()
    selected = np.flatnonzero(data.observations.file_name.between(start, stop - 1))
    observations = data.observations.iloc[selected].copy()
    quality = data.quality.iloc[selected].copy()
    observations["obs_index"] = quality["obs_index"] = np.arange(len(selected), dtype=np.int64)
    np.testing.assert_array_equal(frames.file_name, np.arange(start, stop))

    tracklets = pd.read_parquet(data.root / "players/tracklet_index.parquet")
    events = pd.read_parquet(data.root / "players/review_events.parquet")
    tables = {
        "frames": frames, "cameras/broadcast": cameras,
        "players/observations": observations, "players/quality": quality,
        "players/tracklet_index": tracklets.loc[tracklets.tracklet_id.isin(observations.tracklet_id)],
        "players/review_events": events.loc[(events.start_frame < stop) & (events.end_frame >= start)],
    }
    for name in ("source_annotations/ball_2d", "source_annotations/ball_3d"):
        ball = pd.read_parquet(data.root / f"{name}.parquet")
        tables[name] = ball.loc[ball.file_name.between(start, stop - 1)]
    for name, table in tables.items():
        write_table(target / f"{name}.parquet", table)

    keys = {key: observations[key].to_numpy() for key in ("obs_index", *KEY)}
    digest = key_digest(keys["file_name"], keys["detection_id"])
    poses = {name: data.poses[name].oindex[selected] for name in POSE_FIELDS}
    write_zarr(target / "players/poses.zarr", {**poses, **keys}, digest)
    write_zarr(mesh_directory / "mhr_parameters.zarr", {**data.mesh_parameters(selected), **keys}, digest)
    shutil.copyfile(data.mesh_directory / "faces.npy", mesh_directory / "faces.npy")

    for name in ("pitch.json", "joint_schema.json", "camera_schema.json"):
        destination = target / "metadata" / name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(data.root / "metadata" / name, destination)
    schema = json.loads((data.root / "metadata/annotation_schema.json").read_text(encoding="utf-8"))
    schema["poses"] = {name: schema["poses"][name] for name in (*POSE_FIELDS, *keys)}
    write_json(target / "metadata/annotation_schema.json", schema)

    manifest = {key: data.manifest[key] for key in (
        "schema_version", "match_id", "half_id", "fps", "human_annotations", "observation_key",
        "sam_signature", "mhr_asset_sha256", "mhr_topology_sha256", "field_converter",
        "source_detection_sha256", "source_video_sha256", "chunk_index", "chunks_observations",
    )}
    manifest.update(
        scope="sample_shard", frames=len(frames), observations=len(observations),
        first_frame=start, stop_frame=stop, first_observation=offset,
        observation_key_sha256=digest, source_shard_manifest_sha256=source_manifest_sha256,
        field_converter_checkpoints={key: item["sha256"] for key, item in data.manifest["field_converter_checkpoints"].items()},
        files=file_inventory(target), mesh_files=file_inventory(mesh_directory),
    )
    write_json(target / "manifest.json", manifest)
    return observations[KEY].to_numpy(dtype="<i8")


def build_sample(source, start, stop, output):
    data = ShardedDataset(source)
    if start < data.starts[0] or stop > data.shards[-1]["stop_frame"] or stop <= start:
        raise ValueError("The sample must be a non-empty interval within the source half")

    with TemporaryDirectory(prefix="ekstraklasa_sample_") as work:
        package = Path(work) / PACKAGE
        poses_root, mesh_root = package / "poses", package / "mesh_parameters"
        observations = 0
        entries = []
        digest = hashlib.sha256()
        for entry in data.shards:
            begin, end = max(start, entry["first_frame"]), min(stop, entry["stop_frame"])
            if begin >= end:
                continue
            path = entry["path"]
            check_file(data.root / path / "manifest.json", entry["sha256"])
            shard = data.shard(entry).validate(checksums=True, require_meshes=True)
            target = poses_root / path
            keys = write_shard(shard, target, mesh_root / path / "meshes", begin, end, observations, entry["sha256"])
            digest.update(keys.tobytes())
            entries.append({"path": path, "first_frame": begin, "stop_frame": end, "first_observation": observations,
                            "observations": len(keys), "sha256": sha256(target / "manifest.json")})
            observations += len(keys)
        manifest = {key: data.manifest[key] for key in ("schema_version", "match_id", "half_id", "fps",
                                                       "observation_key", "sam_signature", "context_frames")}
        manifest.update(scope="sample", frames=stop-start, observations=observations,
                        observation_key_sha256=digest.hexdigest(), shards=entries,
                        source_manifest_sha256=sha256(data.root / "manifest.json"))
        write_json(poses_root / "manifest.json", manifest)
        ShardedDataset(poses_root, mesh_root=mesh_root).validate(checksums=True, require_meshes=True)

        source_dir = Path(__file__).parent
        for name in ("README.md", "DATASET_CARD.md", "DATA_DICTIONARY.md", "requirements.txt"):
            shutil.copyfile(source_dir / "release" / name, package / name)
        code = package / "ekstraklasa_3d"
        code.mkdir()
        for name in ("__init__.py", "reader.py", "mhr_runtime.py", "sample_demo.py"):
            shutil.copyfile(source_dir / name, code / name)
        shutil.copyfile(ROOT / "LICENSE", package / "LICENSE-code.txt")

        def zip_package(temporary):
            with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as archive:
                for path in sorted(package.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(package.parent).as_posix())

        write_atomic(output, zip_package)
    print(f"{output} — {stop-start} images, {observations} observations, {len(entries)} partitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "outputs/ekstraklasa_3d_half1/dataset")
    parser.add_argument("--start", type=int, default=13625)
    parser.add_argument("--stop", type=int, default=14375, help="exclusive stop frame")
    parser.add_argument("--output", type=Path, default=ROOT / f"outputs/ekstraklasa_3d_release/{PACKAGE}.zip")
    args = parser.parse_args()
    build_sample(args.dataset, args.start, args.stop, args.output)
