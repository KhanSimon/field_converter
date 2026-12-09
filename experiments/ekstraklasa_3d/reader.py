"""Read and validate Ekstraklasa-3D Parquet/Zarr exports on a local machine."""

import hashlib
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

KEY = ["file_name", "detection_id"]
BUNDLE = ("shape_params", "mhr_model_params", "expr_params")


def key_digest(frame, detection):
    keys = np.column_stack((frame, detection)).astype("<i8")
    return hashlib.sha256(keys.tobytes()).hexdigest()


def check_file(path, expected):
    with Path(path).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")


class Dataset:
    """One partition, or a standalone pilot export, with optional MHR tensors."""

    def __init__(self, path, *, load_meshes=True, mesh_directory=None):
        self.root = Path(path)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.frames = pd.read_parquet(self.root / "frames.parquet")
        self.cameras = pd.read_parquet(self.root / "cameras/broadcast.parquet").set_index("file_name")
        self.observations = pd.read_parquet(self.root / "players/observations.parquet")
        self.quality = pd.read_parquet(self.root / "players/quality.parquet")
        self.poses = zarr.open_consolidated(str(self.root / "players/poses.zarr"), mode="r")
        self.mesh_directory = self.root / "meshes" if mesh_directory is None else Path(mesh_directory)
        self.meshes = None
        mesh_store = self.mesh_directory / "mhr_parameters.zarr"
        if load_meshes and (mesh_directory is not None or mesh_store.exists()):
            if not mesh_store.is_dir():
                raise FileNotFoundError(f"Missing MHR tensors in {self.mesh_directory}")
            self.meshes = zarr.open_consolidated(str(mesh_store), mode="r")

    def index(self, *, frame=None, clip=None, tracklet=None, quality=False):
        select = np.ones(len(self.observations), dtype=bool)
        if frame is not None:
            select &= self.observations.file_name.eq(frame).to_numpy()
        if clip is not None:
            select &= self.observations["clip"].eq(clip).to_numpy()
        if tracklet is not None:
            select &= self.observations.tracklet_id.eq(tracklet).to_numpy()
        if quality:
            select &= self.quality.passes_quality_filter.to_numpy()
        return np.flatnonzero(select)

    def mesh_parameters(self, rows):
        if self.meshes is None:
            raise FileNotFoundError("Open this partition with its Mesh parameters download to read MHR tensors")
        return {key: self.meshes[key].oindex[rows] for key in BUNDLE}

    def validate(self, *, checksums=False, require_meshes=False):
        if require_meshes and self.meshes is None:
            raise FileNotFoundError(f"Missing MHR tensors in {self.mesh_directory}")
        groups = [self.poses] if self.meshes is None else [self.poses, self.meshes]
        n = len(self.observations)
        if n != self.manifest["observations"] or len(self.frames) != self.manifest["frames"]:
            raise ValueError("Manifest cardinalities do not match")
        for view in (self.observations, self.quality, *groups):
            np.testing.assert_array_equal(view["obs_index"][:], np.arange(n))
            for key in KEY:
                np.testing.assert_array_equal(view[key][:], self.observations[key])
        for key in ("match_id", "half_id"):
            if not self.observations[key].eq(self.manifest[key]).all():
                raise ValueError(f"{key} does not match the dataset")
        actual = key_digest(self.observations.file_name, self.observations.detection_id)
        if self.observations.duplicated(KEY).any() or actual != self.manifest["observation_key_sha256"]:
            raise ValueError("Duplicate or corrupt observation keys")
        for group in groups:
            if group.attrs["observation_key_sha256"] != actual:
                raise ValueError("Observation order in Zarr is inconsistent")
            if any(group[key].shape[0] != n for key in group.array_keys()):
                raise ValueError("Tensor cardinality differs from the keyed tables")
        if not np.array_equal(self.frames.file_name, self.cameras.index) or not np.array_equal(
                np.unique(self.observations.file_name), self.frames.file_name):
            raise ValueError("Frame, camera and observation keys differ")
        if self.meshes is not None:
            good = self.quality.mesh_valid.to_numpy(dtype=bool)
            for field in BUNDLE:
                if not np.isfinite(self.meshes[field][:][good]).all():
                    raise ValueError(f"Missing field for a reconstructible mesh: {field}")
            if checksums:
                for name, expected in self.manifest.get("mesh_files", {}).items():
                    check_file(self.mesh_directory / name, expected)
        if checksums:
            for name, expected in self.manifest["files"].items():
                check_file(self.root / name, expected)
        return self


def validate(path, checksums=False, *, require_meshes=True):
    """Validate an export shard. Production exports require MHR by default."""
    return Dataset(path).validate(checksums=checksums, require_meshes=require_meshes)


class ShardedDataset:
    """Open partitions by source frame, with an optional separate mesh root."""

    def __init__(self, path, *, load_meshes=True, mesh_root=None):
        self.root = Path(path)
        self.mesh_root = None if mesh_root is None else Path(mesh_root)
        self.load_meshes = load_meshes
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.shards = self.manifest["shards"]
        if not self.shards:
            raise ValueError(f"No partitions in {self.root}")
        self.starts = [entry["first_frame"] for entry in self.shards]

    def shard(self, entry):
        path = entry["path"]
        mesh_dir = None if self.mesh_root is None else self.mesh_root / path / "meshes"
        return Dataset(self.root / path, load_meshes=self.load_meshes, mesh_directory=mesh_dir)

    def for_frame(self, frame):
        index = bisect_right(self.starts, frame) - 1
        if index < 0 or frame >= self.shards[index]["stop_frame"]:
            raise KeyError(f"Frame {frame} is outside this export")
        return self.shard(self.shards[index])

    def validate(self, *, checksums=False, require_meshes=False):
        start = stop = self.starts[0]
        observations = 0
        digest = hashlib.sha256()
        for entry in self.shards:
            if checksums:
                check_file(self.root / entry["path"] / "manifest.json", entry["sha256"])
            data = self.shard(entry).validate(checksums=checksums, require_meshes=require_meshes)
            for key in ("match_id", "half_id", "sam_signature", "fps"):
                if data.manifest[key] != self.manifest[key]:
                    raise ValueError(f"{key} differs between {data.root} and the parent manifest")
            if (entry["first_frame"] != stop or entry["first_observation"] != observations
                    or entry["observations"] != len(data.observations)):
                raise ValueError(f"Incorrect or non-contiguous partition range: {data.root}")
            for key in ("first_frame", "stop_frame", "first_observation"):
                if entry[key] != data.manifest[key]:
                    raise ValueError(f"{key} differs between {data.root} and the parent manifest")
            np.testing.assert_array_equal(data.frames.file_name, np.arange(stop, entry["stop_frame"]))
            digest.update(data.observations[KEY].to_numpy(dtype="<i8").tobytes())
            observations += len(data.observations)
            stop = entry["stop_frame"]
        if (observations != self.manifest["observations"] or stop - start != self.manifest["frames"]
                or digest.hexdigest() != self.manifest["observation_key_sha256"]):
            raise ValueError("Counts or ordered observation keys differ from the parent manifest")
        return self
