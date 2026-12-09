"""Deterministic translation-only methods; no ground-truth arguments or access.

SMART is an inspiration, not a dependency. Its audited MIT source is archived
with the results. The primary optimizer implements the paper's two objectives
with independent line searches, analytic derivatives and explicit depth bounds.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import convolve1d, correlate1d
from scipy.optimize import minimize

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]


def project(relative_cam, root_cam, K, k, min_depth=.05):
    xyz = np.asarray(relative_cam) + np.asarray(root_cam)[..., None, :]
    valid = np.isfinite(xyz).all(-1) & (xyz[..., 2] >= min_depth)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        xy = xyz[..., :2] / xyz[..., 2:]
        r2 = np.sum(xy**2, axis=-1)
        factor = 1 + np.asarray(k)[..., 0, None] * r2 + np.asarray(k)[..., 1, None] * r2**2
        uv = xy * factor[..., None]
        pixels = np.stack([uv[..., 0] * np.asarray(K)[..., 0, 0, None] + np.asarray(K)[..., 0, 2, None],
                           uv[..., 1] * np.asarray(K)[..., 1, 1, None] + np.asarray(K)[..., 1, 2, None]], -1)
    return np.where(valid[..., None], pixels, np.nan)


def loss_gradient_reference(root, relative, target, K, k):
    xyz = relative + root
    x, y, z = xyz.T
    a, b = x / z, y / z
    r2 = a*a + b*b
    d = 1 + k[0]*r2 + k[1]*r2*r2
    h = k[0] + 2*k[1]*r2
    uv = np.stack([K[0, 0]*a*d + K[0, 2], K[1, 1]*b*d + K[1, 2]], -1)
    error = uv - target
    da = 2 * (error[:, 0]*K[0, 0]*(d + 2*a*a*h) + error[:, 1]*K[1, 1]*2*a*b*h) / error.size
    db = 2 * (error[:, 0]*K[0, 0]*2*a*b*h + error[:, 1]*K[1, 1]*(d + 2*b*b*h)) / error.size
    return float(np.mean(error**2)), np.array([np.sum(da/z), np.sum(db/z), np.sum(-(da*a+db*b)/z)])


@njit(cache=True)
def loss_gradient_fast(root, relative, target, K, k):
    loss = 0.
    gradient = np.zeros(3)
    for j in range(len(relative)):
        x, y, z = relative[j, 0]+root[0], relative[j, 1]+root[1], relative[j, 2]+root[2]
        a, b = x/z, y/z
        r2 = a*a+b*b
        d = 1+k[0]*r2+k[1]*r2*r2
        h = k[0]+2*k[1]*r2
        u, v = K[0, 0]*a*d+K[0, 2]-target[j, 0], K[1, 1]*b*d+K[1, 2]-target[j, 1]
        da = 2*(u*K[0, 0]*(d+2*a*a*h)+v*K[1, 1]*2*a*b*h)
        db = 2*(u*K[0, 0]*2*a*b*h+v*K[1, 1]*(d+2*b*b*h))
        gradient[0] += da/z
        gradient[1] += db/z
        gradient[2] -= (da*a+db*b)/z
        loss += u*u+v*v
    return loss/(2*len(relative)), gradient/(2*len(relative))


def refine_one(relative, target, box, root, K, k, *, fast=True, maxiter=50, objective="paper_two_stage"):
    """Independent L-BFGS-B, with only a positive-camera-depth constraint.

    Primary: projected 3D centroid to box centre, then all finite SAM keypoints.
    Secondary `code_centroid`: centroid to centroid of SAM 2D (underdetermined),
    followed by the world-axis clamp outside this function. Neither uses GT.
    A finite iterate at the iteration cap is retained and labelled unconverged.
    Numerical failure or a worse final SAM reprojection loss falls back to G0.
    """
    root = np.asarray(root, dtype=np.float64)
    valid = np.isfinite(relative).all(-1) & np.isfinite(target).all(-1)
    info = {"fallback": 0, "reason": "ok", "nit": 0, "nfev": 0, "converged": False, "raw_root": root.copy(),
            "loss_before": np.nan, "loss_after": np.nan}
    if valid.sum() < 3 or not np.isfinite(root).all() or not np.isfinite(K).all() or not np.isfinite(k).all():
        return root.copy(), {**info, "fallback": 1, "reason": "invalid_inputs"}
    relative, target = np.ascontiguousarray(relative[valid]), np.ascontiguousarray(target[valid])
    if np.min((relative+root)[:, 2]) <= .05:
        return root.copy(), {**info, "fallback": 1, "reason": "invalid_initial_depth"}
    fn = loss_gradient_fast if fast else loss_gradient_reference
    initial_loss = float(fn(root, relative, target, K, k)[0])
    info["loss_before"] = initial_loss
    lower_z = .0500001 - float(np.min(relative[:, 2]))
    bounds = [(None, None), (None, None), (lower_z, None)]
    center3 = np.ascontiguousarray(relative.mean(0, keepdims=True))
    center2 = np.ascontiguousarray(((box[:2]+box[2:])/2 if objective == "paper_two_stage" else target.mean(0))[None])
    try:
        first = minimize(fn, root, args=(center3, center2, K, k), jac=True, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7, "maxls": 40, "maxcor": 10})
        result = first
        if objective == "paper_two_stage":
            result = minimize(fn, first.x, args=(relative, target, K, k), jac=True, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7, "maxls": 40, "maxcor": 10})
        elif objective != "code_centroid":
            raise ValueError(f"Unknown objective {objective}")
        out = result.x
        final_loss = float(fn(out, relative, target, K, k)[0])
        info.update(raw_root=out.copy(), nit=int(first.nit + (result.nit if result is not first else 0)),
                    nfev=int(first.nfev + (result.nfev if result is not first else 0)),
                    converged=bool(result.success), loss_after=final_loss)
        if not np.isfinite(out).all() or not np.isfinite(final_loss) or np.min((relative+out)[:, 2]) <= .05:
            return root.copy(), {**info, "fallback": 1, "reason": "invalid_final_state"}
        if objective == "paper_two_stage" and final_loss > initial_loss + max(1e-8, initial_loss*1e-8):
            return root.copy(), {**info, "fallback": 1, "reason": "reprojection_increased"}
        return out, info
    except (ValueError, FloatingPointError, RuntimeError) as error:
        return root.copy(), {**info, "fallback": 1, "reason": type(error).__name__}


@njit(cache=True)
def cv_filter(positions, times, process_noise, measurement_var, rts=True):
    """Isotropic 2-state-per-axis equivalent of the historical 6-state filter."""
    n, dims = positions.shape
    filtered = np.empty((n, 2, dims))
    priors = np.zeros((n, 2, dims))
    covs = np.empty((n, 3))
    prior_covs = np.zeros((n, 3))
    state = np.zeros((2, dims))
    state[0] = positions[0]
    p00, p01, p11 = measurement_var, 0., 25.
    filtered[0] = state
    covs[0, 0], covs[0, 1], covs[0, 2] = p00, p01, p11
    for i in range(1, n):
        dt = times[i]-times[i-1]
        a00 = p00+2*dt*p01+dt*dt*p11+process_noise*dt**3/3
        a01 = p01+dt*p11+process_noise*dt*dt/2
        a11 = p11+process_noise*dt
        prior = state.copy()
        prior[0] += dt*state[1]
        gain0, gain1 = a00/(a00+measurement_var), a01/(a00+measurement_var)
        residual = positions[i]-prior[0]
        state[0] = prior[0]+gain0*residual
        state[1] = prior[1]+gain1*residual
        p00 = a00*measurement_var/(a00+measurement_var)
        p01 = a01*measurement_var/(a00+measurement_var)
        p11 = a11-a01*a01/(a00+measurement_var)
        filtered[i], priors[i] = state, prior
        covs[i, 0], covs[i, 1], covs[i, 2] = p00, p01, p11
        prior_covs[i, 0], prior_covs[i, 1], prior_covs[i, 2] = a00, a01, a11
    smoothed = filtered.copy()
    if rts:
        for i in range(n-2, -1, -1):
            dt = times[i+1]-times[i]
            p00, p01, p11 = covs[i]
            a00, a01, a11 = prior_covs[i+1]
            det = a00*a11-a01*a01
            c00, c01, c10, c11 = p00+dt*p01, p01, p01+dt*p11, p11
            g00, g01 = (c00*a11-c01*a01)/det, (-c00*a01+c01*a00)/det
            g10, g11 = (c10*a11-c11*a01)/det, (-c10*a01+c11*a00)/det
            difference = smoothed[i+1]-priors[i+1]
            smoothed[i, 0] += g00*difference[0]+g01*difference[1]
            smoothed[i, 1] += g10*difference[0]+g11*difference[1]
    return smoothed[:, 0].copy()


@lru_cache(maxsize=4096)
def local_rts_weights(n, center, q, r):
    # Each column is one unit impulse. Linear filtering gives exact independent
    # local-window weights, with no shared state outside this window.
    return cv_filter(np.eye(n), np.arange(n)*.02, q, r, True)[center]


def smooth_segment(positions, times, spec):
    family = spec["family"]
    if family == "identity" or len(positions) < 2:
        return positions.copy()
    if family == "gaussian":
        sigma = float(spec["sigma_frames"])
        if sigma == 0:
            return positions.copy()
        h = min(int(np.ceil(3*sigma)), int(spec.get("radius", 20)))
        offsets = np.arange(-h, h+1)
        kernel = np.exp(-.5*(offsets/sigma)**2)
        return convolve1d(positions, kernel, axis=0, mode="constant", cval=0) / convolve1d(
            np.ones(len(positions)), kernel, mode="constant", cval=0)[:, None]
    q, r = float(spec.get("q", 1)), float(spec.get("r", .01))
    if family in {"kalman", "rts_full"}:
        return cv_filter(positions, times, q, r, family == "rts_full")
    if family == "rts_local":
        n = len(positions)
        weights = local_rts_weights(41, 20, q, r)
        result = correlate1d(positions, weights, axis=0, mode="constant", cval=0)
        edges = range(n) if n < 41 else list(range(20))+list(range(n-20, n))
        for i in edges:
            a, b = max(0, i-20), min(n, i+21)
            result[i] = local_rts_weights(b-a, i-a, q, r) @ positions[a:b]
        return result
    if family == "smart_mad_gaussian":
        disp = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
        cleaned = positions.copy()
        if len(disp) > 4:
            med = np.median(disp)
            mad = np.median(np.abs(disp-med))+1e-6
            rejected = np.r_[False, disp > med+5*mad]
            valid = np.flatnonzero(~rejected)
            for gap in np.split(np.flatnonzero(rejected), np.flatnonzero(np.diff(np.flatnonzero(rejected)) != 1)+1):
                if 0 < len(gap) <= 3 and gap[0] > 0 and gap[-1] < len(positions)-1:
                    for dim in range(3):
                        cleaned[gap, dim] = np.interp(times[gap], times[valid], positions[valid, dim])
        return smooth_segment(cleaned, times, {"family": "gaussian", "sigma_frames": 3., "radius": 12})
    raise ValueError(f"Unknown filter family {family}")


def contiguous_groups(seq, person, frame, times, resets, finite):
    order = np.lexsort((frame, person, seq))
    if not len(order):
        return []
    s, p, f, t, reset, ok = [np.asarray(a)[order] for a in (seq, person, frame, times, resets, finite)]
    cut = np.ones(len(order), dtype=bool)
    cut[1:] = (s[1:] != s[:-1]) | (p[1:] != p[:-1]) | (f[1:] != f[:-1]+1) | reset[1:] | ~ok[1:] | ~ok[:-1] | (np.diff(t) > .03000001)
    groups = np.split(order, np.flatnonzero(cut)[1:])
    return [idx for idx in groups if np.asarray(finite)[idx].all()]


def smooth_rows(positions, seq, person, frame, times, resets, spec):
    positions = np.asarray(positions, dtype=np.float64)
    out = positions.copy()
    for idx in contiguous_groups(seq, person, frame, times, resets, np.isfinite(positions).all(-1)):
        out[idx] = smooth_segment(positions[idx], times[idx], spec)
    return out
