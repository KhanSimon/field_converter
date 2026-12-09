from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/controlled_root_refinement_benchmark"
AB = ROOT / "outputs/control_neighbors_2026-11-03"
MLP = ROOT / "outputs/controlled_finals/mlp_physical_3match_3seed_20261028_v2"
DATA = ROOT / "data/temporal_campaign/temporal_improvements_v1"
TIMELINES = ROOT / "outputs/comparison/matched_v1/timelines"
FOLDS = ("eng_fra", "fra_mor", "arg_cro")
SEEDS = (1235, 2027, 31415)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(names, sid, person, frame):
    """Canonical sequence/frame/person key digest, independent of export row order."""
    sequence = np.asarray(names, dtype=str)[sid]
    order = np.lexsort((person, frame, sequence))
    h = hashlib.sha256()
    for i in order:
        h.update(f"{sequence[i]}/{frame[i]}/{person[i]}\n".encode())
    return h.hexdigest()


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in (z.files if keys is None else keys)}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Empty table: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ab_path(fold, condition, seed, split):
    return AB / "predictions" / f"control_{condition}_tcn_{fold}_s{seed}" / f"{split}_center_predictions.npz"


def mlp_path(fold, seed, split):
    return MLP / "predictions" / f"{fold}_final_mlp_mlp_physical_s{seed}" / f"{split}_predictions.npz"


def cam_to_world(x, rotation, translation):
    return np.einsum("...c,...cw->...w", x - translation, rotation)


def world_to_cam(x, rotation, translation):
    return np.einsum("...w,...cw->...c", x, rotation) + translation


def row_lookup(source_sid, source_person, source_frame, sid, person, frame):
    """Exact join, with duplicate and missing-key checks; sequence tables must match."""
    dtype = np.dtype([("s", "<i8"), ("p", "<i8"), ("f", "<i8")])
    def pack(s, p, f):
        a = np.empty(len(s), dtype=dtype)
        a["s"], a["p"], a["f"] = s, p, f
        return a
    source, target = pack(source_sid, source_person, source_frame), pack(sid, person, frame)
    order = np.argsort(source)
    sorted_keys = source[order]
    if len(source) > 1 and np.any(sorted_keys[1:] == sorted_keys[:-1]):
        raise ValueError("Duplicate observation key")
    match = np.searchsorted(sorted_keys, target)
    if np.any(match >= len(source)) or np.any(sorted_keys[match] != target):
        raise ValueError("Missing historical evaluation keys")
    return order[match]
