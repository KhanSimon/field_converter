"""Post-hoc trajectory smoothing for the control (numpy only).

One procedure, applied identically to every run of both conditions:
1. Candidate filters = identity + Gaussian(sigma) + Savitzky-Golay(window, order).
2. Filters act on WORLD root trajectories, independently per (sequence, person)
   and per contiguous run of evaluated frames (any missing frame starts a new
   segment: no interpolation across gaps, no information across gaps).
3. The filter minimising the frame-weighted mean world root error on the
   run's internal validation split is selected, frozen, then applied to test.

The candidate grid is fixed here (CANDIDATES) and is the same for A and B.
At 50 fps (campaign data, plan fps=50), sigma 1..12 frames = 0.02..0.24 s.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

CANDIDATES: List[Dict[str, object]] = (
    [{"family": "identity"}]
    + [{"family": "gaussian", "sigma_frames": s} for s in (1, 2, 3, 4, 6, 8, 12)]
    + [{"family": "savgol", "window": w, "polyorder": p} for w in (5, 9, 13, 21, 31) for p in (2, 3)]
)


def filter_name(spec: Dict[str, object]) -> str:
    if spec["family"] == "identity":
        return "identity"
    if spec["family"] == "gaussian":
        return f"gaussian_s{spec['sigma_frames']}"
    return f"savgol_w{spec['window']}_p{spec['polyorder']}"


def segments(seq_id: np.ndarray, person: np.ndarray, frame: np.ndarray) -> List[np.ndarray]:
    """Row-index arrays of contiguous frame runs per (seq, person), frame-sorted."""
    order = np.lexsort((frame, person, seq_id))
    s, p, f = seq_id[order], person[order], frame[order]
    brk = np.ones(order.size, dtype=bool)
    if order.size > 1:
        brk[1:] = (s[1:] != s[:-1]) | (p[1:] != p[:-1]) | (f[1:] != f[:-1] + 1)
    starts = np.flatnonzero(brk)
    ends = np.append(starts[1:], order.size)
    return [order[a:b] for a, b in zip(starts, ends)]


def _gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    L = x.shape[0]
    h = int(np.ceil(3.0 * sigma))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    num = np.zeros_like(x)
    den = np.zeros((L, 1))
    for j, w in zip(range(-h, h + 1), k):
        a, b = max(0, -j), min(L, L - j)  # out[i] += w * x[i+j]
        if a >= b:
            continue
        num[a:b] += w * x[a + j : b + j]
        den[a:b] += w
    return num / den


def _savgol_coeffs(offsets: np.ndarray, order: int) -> np.ndarray:
    """Weights giving the polynomial fit value at offset 0 from samples at `offsets`."""
    A = np.vander(offsets.astype(np.float64), order + 1, increasing=True)
    return np.linalg.pinv(A)[0]


def _savgol(x: np.ndarray, window: int, order: int) -> np.ndarray:
    L = x.shape[0]
    h = window // 2
    out = np.empty_like(x)
    if L >= window:
        c = _savgol_coeffs(np.arange(-h, h + 1), order)
        acc = np.zeros((L - 2 * h, x.shape[1]))
        for j, w in zip(range(-h, h + 1), c):
            acc += w * x[h + j : L - h + j]
        out[h : L - h] = acc
        edge = list(range(0, h)) + list(range(L - h, L))
    else:
        edge = list(range(L))
    for i in edge:  # truncated (shrinking) window at segment edges
        a, b = max(0, i - h), min(L, i + h + 1)
        n = b - a
        o = min(order, n - 1)
        out[i] = _savgol_coeffs(np.arange(a - i, b - i), o) @ x[a:b] if n > 1 else x[i]
    return out


def apply_filter(spec: Dict[str, object], traj: np.ndarray) -> np.ndarray:
    fam = spec["family"]
    if fam == "identity" or traj.shape[0] <= 1:
        return traj.copy()
    if fam == "gaussian":
        return _gaussian(traj, float(spec["sigma_frames"]))  # type: ignore[arg-type]
    if fam == "savgol":
        return _savgol(traj, int(spec["window"]), int(spec["polyorder"]))  # type: ignore[arg-type]
    raise ValueError(f"Unknown filter family {fam!r}")


def smooth_predictions(spec: Dict[str, object], seq_id, person, frame, pred_world) -> np.ndarray:
    out = np.array(pred_world, dtype=np.float64, copy=True)
    for rows in segments(np.asarray(seq_id), np.asarray(person), np.asarray(frame)):
        out[rows] = apply_filter(spec, out[rows])
    return out


def mean_error(pred: np.ndarray, gt: np.ndarray) -> float:
    e = np.linalg.norm(pred - gt, axis=-1)
    e = e[np.isfinite(e)]
    return float(e.mean()) if e.size else float("nan")


def select_filter(valid: Dict[str, np.ndarray], candidates: Iterable[Dict[str, object]] = CANDIDATES) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Pick the candidate with the lowest validation mean world root error (ties -> earlier/simpler)."""
    table = []
    best, best_err = None, float("inf")
    for spec in candidates:
        sm = smooth_predictions(spec, valid["seq_id"], valid["person_idx"], valid["frame_idx"], valid["pred_world"])
        err = mean_error(sm, valid["gt_world"])
        table.append({"filter": filter_name(spec), **spec, "valid_world_root_error_mean_m": err})
        if err < best_err - 1e-12:
            best, best_err = spec, err
    assert best is not None
    return best, table
