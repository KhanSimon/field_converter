"""Shared configuration and atomic artefact writes."""

import hashlib
import json
import os
import socket
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/ekstraklasa_3d/pilot.json"
BOX = ["x0", "y0", "x1", "y1"]
KEY = ["file_name", "detection_id"]


def load_config(path=DEFAULT_CONFIG):
    cfg = json.loads(Path(path).read_text())
    for name in ("half_root", "output", "fifa_repo", "sam_model", "sam_python", "sam_gpu_python", "field_python", "data_python"):
        cfg[name] = (ROOT / cfg[name]).resolve()
    cfg["source"] = cfg["half_root"] / "data/data_in"
    cfg["tracking"] = cfg["half_root"] / "data/data_out" / cfg["tracking_run"] / "results"
    cfg["video"] = cfg["source"] / cfg["video_name"]
    return cfg


def clip_bounds(cfg, clip):
    return max(0, clip["start"] - cfg["margin_frames"]), min(
        cfg["frame_count"], clip["stop"] + cfg["margin_frames"]
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path, writer, *, replace=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temporary = Path(filename)
    try:
        writer(temporary)
        if replace:
            temporary.replace(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    def scalar(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")

    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=scalar) + "\n"
    write_atomic(path, lambda p: p.write_text(content, encoding="utf-8"))


def write_npz(path, **arrays):
    write_atomic(path, lambda p: np.savez_compressed(p, **arrays))


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def sam_directory(cfg):
    if "sam_cache_directory" in cfg:
        directory = Path(cfg["sam_cache_directory"])
        if not (directory / "provenance.json").is_file():
            raise FileNotFoundError(directory)
        return directory
    pin = cfg["output"] / "configs/sam_cache.json"
    signature = json.loads(pin.read_text())["signature"]
    directory = cfg["output"] / "predictions/sam_raw" / signature
    if not (directory / "provenance.json").is_file():
        raise FileNotFoundError(directory)
    return directory


@contextmanager
def claim_cache_entry(path, timeout_s=180):
    """Claim an immutable result via an atomic hard link on the shared filesystem."""
    path = Path(path)

    def available():
        try:
            with path.open("rb"):
                return True
        except FileNotFoundError:
            return False

    if available():
        yield False
        return
    lock = path.with_name(f".{path.stem}.lease")
    owner = {"node": socket.gethostname(), "pid": os.getpid(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    fd, candidate = tempfile.mkstemp(prefix=f".{path.stem}.owner.", dir=path.parent)
    candidate = Path(candidate)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(owner, stream)
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                # The link is a single metadata operation on BeeGFS, even if
                # advisory locks on this mount are limited to one client.
                os.link(candidate, lock)
                break
            except FileExistsError:
                if available():
                    yield False
                    return
                if time.monotonic() >= deadline:
                    detail = lock.read_text() if lock.exists() else "owner released the lease"
                    raise TimeoutError(f"{path}: result lease is still present ({detail})")
                time.sleep(.25)
        try:
            yield not available()
        finally:
            lock.unlink()
    finally:
        candidate.unlink(missing_ok=True)


def quantiles(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(zip(("median", "p95", "max"), np.quantile(values, [0.5, 0.95, 1]).tolist())) if len(values) else None
