"""Independent solves in CPU workers, with atomic resumable chunk files."""
from __future__ import annotations

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .common import DATA, OUT, ROOT, cam_to_world, load_npz, sha256, write_json, write_npz
from .methods import loss_gradient_fast, refine_one

_OBS = None


def _block(flat_indices):
    obs = _OBS
    shape = obs.root_cam.shape[:2]
    roots, raws, fallback, nit, nfev, converged, before, after, reason = [], [], [], [], [], [], [], [], []
    for flat in flat_indices:
        person, frame = np.unravel_index(flat, shape)
        result, info = refine_one(obs.relative_cam[person, frame], obs.points_2d[person, frame], obs.boxes[person, frame],
                                  obs.root_cam[person, frame], obs.K[frame], obs.k[frame])
        roots.append(result); raws.append(info["raw_root"])
        fallback.append(info["fallback"]); nit.append(info["nit"]); nfev.append(info["nfev"])
        converged.append(info["converged"]); before.append(info["loss_before"]); after.append(info["loss_after"]); reason.append(info["reason"])
    return {"indices": flat_indices, "root_cam": np.asarray(roots), "raw_root_cam": np.asarray(raws),
            "fallback": np.asarray(fallback, np.uint8), "nit": np.asarray(nit, np.int16), "nfev": np.asarray(nfev, np.int16),
            "converged": np.asarray(converged, bool), "loss_before": np.asarray(before), "loss_after": np.asarray(after),
            "reason": np.asarray(reason, dtype="U32")}


def run_sequence(obs, fold, split, workers=4, chunk_size=512):
    global _OBS
    cache_path = OUT / "predictions" / fold / split / f"{obs.sequence}_lbfgs.npz"
    config_hash = sha256(ROOT / "configs/root_refinement/controlled_50hz.json")
    code_hash = sha256(Path(__file__).with_name("methods.py"))
    if cache_path.exists():
        cache = load_npz(cache_path)
        assert cache["config_sha256"].item() == config_hash and cache["code_sha256"].item() == code_hash
        return cache
    chunk_dir = OUT / "predictions/_chunks" / fold / split / obs.sequence
    chunk_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = chunk_dir / "manifest.json"
    metadata = {"config_sha256": config_hash, "code_sha256": code_hash,
                "features_sha256": sha256(DATA / fold / "features_normalized" / split / f"{obs.sequence}.npz"),
                "root_init_sha256": sha256(DATA / fold / "root_init_cam_normalized" / split / f"{obs.sequence}.npy"),
                "shape": list(obs.root_cam.shape), "chunk_size": chunk_size}
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == metadata, "Refuse stale resume chunks"
    else:
        write_json(manifest_path, metadata)
    indices = np.flatnonzero(obs.valid.ravel())
    blocks = [indices[i:i+chunk_size] for i in range(0, len(indices), chunk_size)]
    _OBS = obs
    # Compile before forking; workers perform independent optimizer calls.
    if len(indices):
        p, t = np.unravel_index(indices[0], obs.valid.shape)
        loss_gradient_fast(obs.root_cam[p, t], np.ascontiguousarray(obs.relative_cam[p, t]),
                           np.ascontiguousarray(obs.points_2d[p, t]), obs.K[t], obs.k[t])
    start = time.perf_counter()
    missing = [(i, block) for i, block in enumerate(blocks) if not (chunk_dir / f"{i:06d}.npz").exists()]
    if workers == 1:
        for i, block in missing:
            write_npz(chunk_dir / f"{i:06d}.npz", **_block(block))
    elif missing:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            pending = {pool.submit(_block, block): i for i, block in missing}
            for count, future in enumerate(as_completed(pending), 1):
                i = pending[future]
                write_npz(chunk_dir / f"{i:06d}.npz", **future.result())
                if count % 25 == 0:
                    print(f"{obs.sequence}: {count}/{len(missing)} new chunks saved", flush=True)
    root = obs.root_cam.copy().reshape(-1, 3)
    raw = root.copy()
    n = len(root)
    arrays = {"fallback": np.zeros(n, np.uint8), "nit": np.zeros(n, np.int16), "nfev": np.zeros(n, np.int16),
              "converged": np.zeros(n, bool), "loss_before": np.full(n, np.nan), "loss_after": np.full(n, np.nan),
              "reason": np.full(n, "not_observed", dtype="U32")}
    for i, block in enumerate(blocks):
        a = load_npz(chunk_dir / f"{i:06d}.npz")
        np.testing.assert_array_equal(a["indices"], block)
        root[block], raw[block] = a["root_cam"], a["raw_root_cam"]
        for key in arrays:
            arrays[key][block] = a[key]
    shape = obs.root_cam.shape
    root, raw = root.reshape(shape), raw.reshape(shape)
    world, raw_world = [cam_to_world(x, obs.R[None], obs.t[None]) for x in (root, raw)]
    seconds = time.perf_counter()-start
    value = {"root_world": world, "raw_root_world": raw_world,
             **{k: v.reshape(shape[:2]) for k, v in arrays.items()},
             "observed": obs.valid, "seconds": np.array(seconds), "workers": np.array(workers),
             "n_observations": np.array(len(indices)), "n_new_chunks": np.array(len(missing)),
             "config_sha256": np.array(config_hash), "code_sha256": np.array(code_hash)}
    write_npz(cache_path, **value)
    print(f"{fold}/{split}/{obs.sequence}: {len(indices)} optimizations, {seconds:.2f} s, fallback {arrays['fallback'][indices].mean():.6f}", flush=True)
    return value
