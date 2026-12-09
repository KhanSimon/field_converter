"""Independent, bounded adaptation of the audited public SMART code objectives."""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from .common import OUT, ROOT, cam_to_world, load_npz, sha256, world_to_cam, write_npz
from .methods import contiguous_groups, loss_gradient_fast


def refine_centroid_world(relative, points, root_world, R, t, K, k):
    mask = np.isfinite(relative).all(-1) & np.isfinite(points).all(-1)
    if mask.sum() < 3 or not np.isfinite(root_world).all():
        return root_world.copy(), True
    center3 = np.ascontiguousarray(relative[mask].mean(0, keepdims=True))
    center2 = np.ascontiguousarray(points[mask].mean(0, keepdims=True))
    root_cam = world_to_cam(root_world, R, t)
    def objective(delta):
        root = root_cam+R@delta
        if (center3[0, 2]+root[2]) <= .05:
            return 1e20, np.zeros(3)
        loss, grad = loss_gradient_fast(root, center3, center2, K, k)
        return loss, R.T@grad
    initial = objective(np.zeros(3))[0]
    result = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B", bounds=[(-3, 3), (-3, 3), (-.2, .2)],
                      options={"maxiter": 50, "ftol": 1e-12, "gtol": 1e-7, "maxls": 40, "maxcor": 10})
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun) or result.fun > initial+max(1e-8, initial*1e-8):
        return root_world.copy(), True
    output = root_world+result.x
    if np.min((relative[mask]+world_to_cam(output, R, t))[:, 2]) <= .05:
        return root_world.copy(), True
    return output, False


def torso_temporal(roots, torso_relative):
    """Audited SMART temporal operations within one original observed segment."""
    torso = roots+torso_relative
    disp = np.linalg.norm(np.diff(torso, axis=0), axis=-1)
    clean = torso.copy()
    if len(disp) > 4:
        median = np.median(disp)
        mad = np.median(np.abs(disp-median))+1e-6
        clean[np.flatnonzero(disp > median+5*mad)+1] = np.nan
    missing = ~np.isfinite(clean).all(-1)
    bad = np.flatnonzero(missing)
    groups = np.split(bad, np.flatnonzero(np.diff(bad) != 1)+1)
    for group in groups:
        if 0 < len(group) <= 3 and group[0] > 0 and group[-1] < len(roots)-1:
            left, right = group[0]-1, group[-1]+1
            weight = (group-left)/(right-left)
            clean[group] = clean[left]+weight[:, None]*(clean[right]-clean[left])
    nan_after_interp = ~np.isfinite(clean).all(-1)
    result = clean.copy()
    valid = np.flatnonzero(~nan_after_interp)
    if not len(valid):
        return roots.copy()
    for dim in range(3):
        filled = np.interp(np.arange(len(roots)), valid, clean[valid, dim])
        result[:, dim] = gaussian_filter1d(filled, 3., mode="reflect", truncate=4.)
    result[nan_after_interp] = torso[nan_after_interp]
    return roots+result-torso


def run_sequence(obs, fold, split):
    path = OUT / "predictions" / fold / split / f"{obs.sequence}_smart_code.npz"
    code = sha256(ROOT / "experiments/root_refinement/smart_reference.py")
    config = sha256(ROOT / "configs/root_refinement/smart_code_secondary.json")
    if path.exists():
        a = load_npz(path)
        assert a["code_sha256"].item() == code and a["config_sha256"].item() == config
        return a
    start = time.perf_counter()
    first, complete = obs.root_world.copy(), obs.root_world.copy()
    fallback = np.zeros(obs.valid.shape, np.uint8)
    for p, frame in zip(*np.nonzero(obs.valid)):
        first[p, frame], failed = refine_centroid_world(obs.relative_cam[p, frame], obs.points_2d[p, frame],
                obs.root_world[p, frame], obs.R[frame], obs.t[frame], obs.K[frame], obs.k[frame])
        fallback[p, frame] = failed
    first_seconds = time.perf_counter()-start
    complete[:] = first
    torso_relative = np.einsum("ptc,tcw->ptw", obs.relative_cam[:, :, [2, 5, 9, 12]].mean(2), obs.R)
    for p in range(len(first)):
        frames = np.arange(first.shape[1])
        groups = contiguous_groups(np.zeros(len(frames)), np.zeros(len(frames)), frames, obs.timestamps, obs.resets, obs.valid[p])
        for idx in groups:
            complete[p, idx] = torso_temporal(first[p, idx], torso_relative[p, idx])
    for p, frame in zip(*np.nonzero(obs.valid)):
        complete[p, frame], failed = refine_centroid_world(obs.relative_cam[p, frame], obs.points_2d[p, frame],
                complete[p, frame], obs.R[frame], obs.t[frame], obs.K[frame], obs.k[frame])
        fallback[p, frame] |= failed
    result = {"C0": first, "C3": complete, "fallback": fallback, "first_seconds": np.array(first_seconds),
              "total_seconds": np.array(time.perf_counter()-start), "code_sha256": np.array(code), "config_sha256": np.array(config)}
    write_npz(path, **result)
    return result
