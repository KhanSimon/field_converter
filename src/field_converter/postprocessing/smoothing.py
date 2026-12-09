from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SmoothingConfig:
    """All time quantities are seconds; covariances use metres and seconds.

    ``process_noise`` is continuous white-acceleration spectral density (m²/s³).
    ``measurement_var`` is an isotropic position measurement variance (m²).
    No confidence or initialization is obtained from ground truth.
    """

    family: str = "identity"
    support_s: float = 0.8
    sigma_s: float = 0.08
    window_s: float = 0.4
    polyorder: int = 2
    process_noise: float = 1.0
    measurement_var: float = 0.1
    initial_velocity_var: float = 25.0
    max_gap_s: float = 0.25
    cutoff_hz: float = 2.0
    order: int = 3
    min_segment_frames: int = 32

    def __post_init__(self) -> None:
        if self.family not in {"identity", "gaussian", "savgol", "kalman", "rts", "butterworth"}:
            raise ValueError(f"Unknown smoother: {self.family}")
        for name in ("support_s", "sigma_s", "window_s", "process_noise", "measurement_var",
                     "initial_velocity_var", "max_gap_s"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.polyorder < 0 or int(self.polyorder) != self.polyorder:
            raise ValueError("polyorder must be a nonnegative integer")
        if self.window_s > self.support_s + 1e-12:
            raise ValueError("window_s must not exceed the bounded support_s")
        if (isinstance(self.cutoff_hz, bool) or not isinstance(self.cutoff_hz, Real) or
                not np.isfinite(self.cutoff_hz) or self.cutoff_hz <= 0):
            raise ValueError("cutoff_hz must be finite and positive")
        for name in ("order", "min_segment_frames"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def causal(self) -> bool:
        return self.family in {"identity", "kalman"}

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "causal": self.causal,
                "context": "whole_segment" if self.family in {"rts", "butterworth"} else
                "past_state" if self.family == "kalman" else "bounded"}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SmoothingConfig:
        unknown = set(payload) - set(cls.__dataclass_fields__) - {"causal", "context"}
        if unknown:
            raise ValueError(f"Unknown smoothing fields: {sorted(unknown)}")
        return cls(**{k: v for k, v in payload.items() if k in cls.__dataclass_fields__})


def validate_timestamps(timestamps_s: np.ndarray, length: int) -> np.ndarray:
    times = np.asarray(timestamps_s, dtype=np.float64)
    if times.shape != (length,) or not np.isfinite(times).all():
        raise ValueError("A finite timestamp in seconds is required for every frame")
    if not np.isfinite(np.diff(times)).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be strictly increasing within a sequence")
    return times


def trajectory_segments(
    timestamps_s: np.ndarray,
    observed: np.ndarray,
    *,
    reset_mask: np.ndarray | None = None,
    max_gap_s: float = 0.25,
) -> list[np.ndarray]:
    """Observed indices, split at resets and long gaps; never invent observations.

    A reset at frame i is a boundary *before* i, including during a short gap.
    Sequence and identity separation is the caller's responsibility.
    """
    mask = np.asarray(observed, dtype=bool)
    times = validate_timestamps(timestamps_s, len(mask))
    if mask.ndim != 1:
        raise ValueError("observed must have shape (T,)")
    resets = np.zeros(mask.shape, dtype=bool) if reset_mask is None else np.asarray(reset_mask, dtype=bool)
    if resets.shape != mask.shape or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Invalid reset mask or max_gap_s")
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    reset_group = np.cumsum(resets)
    boundaries = ((np.diff(times[indices]) > max_gap_s + 1e-12) |
                  (np.diff(reset_group[indices]) != 0))
    return list(np.split(indices, np.flatnonzero(boundaries) + 1))


def savgol_window_frames(duration_s: float, dt_s: float, length: int) -> int:
    """Largest odd count whose frame span fits the duration and trajectory."""
    if duration_s <= 0 or dt_s <= 0 or length < 1:
        raise ValueError("Positive duration, dt and length required")
    count = min(length, int(np.floor(duration_s / dt_s + 1e-9)) + 1)
    return max(1, count if count % 2 else count - 1)


def constant_velocity_matrices(dt: float, process_noise: float) -> tuple[np.ndarray, np.ndarray]:
    """x=[p_x,p_y,p_z,v_x,v_y,v_z]; dp=v dt, dv=white acceleration.

    F = [[I, dt I], [0, I]]
    Q = q [[dt³/3 I, dt²/2 I], [dt²/2 I, dt I]].
    """
    if dt <= 0 or process_noise <= 0:
        raise ValueError("dt and process_noise must be positive")
    eye = np.eye(3)
    F = np.eye(6)
    F[:3, 3:] = dt * eye
    Q = process_noise * np.block([[dt**3 / 3 * eye, dt**2 / 2 * eye],
                                 [dt**2 / 2 * eye, dt * eye]])
    return F, Q


def _kalman(positions: np.ndarray, times: np.ndarray, config: SmoothingConfig) -> np.ndarray:
    # Only observed instants need storing: propagation over a short absence is
    # exactly F(total dt), Q(total dt) for this continuous-time process model.
    n = len(times)
    filtered = np.empty((n, 6))
    covariances = np.empty((n, 6, 6))
    priors = np.empty_like(filtered)
    prior_covs = np.empty_like(covariances)
    transitions = np.empty_like(covariances)
    R = np.eye(3) * config.measurement_var
    H = np.eye(6)[:3]
    state = np.r_[positions[0], np.zeros(3)]  # first observation, zero velocity
    covariance = np.diag([config.measurement_var] * 3 + [config.initial_velocity_var] * 3)
    filtered[0], covariances[0] = state, covariance
    for i in range(1, n):
        F, Q = constant_velocity_matrices(float(times[i] - times[i - 1]), config.process_noise)
        prior = F @ state
        prior_cov = F @ covariance @ F.T + Q
        innovation_cov = H @ prior_cov @ H.T + R
        gain = np.linalg.solve(innovation_cov, H @ prior_cov).T
        state = prior + gain @ (positions[i] - H @ prior)
        # Joseph update avoids loss of positive semidefiniteness.
        A = np.eye(6) - gain @ H
        covariance = A @ prior_cov @ A.T + gain @ R @ gain.T
        covariance = (covariance + covariance.T) * 0.5
        filtered[i], covariances[i] = state, covariance
        priors[i], prior_covs[i], transitions[i] = prior, prior_cov, F
    if config.family == "rts":
        smoothed = filtered.copy()
        for i in range(n - 2, -1, -1):
            cross = covariances[i] @ transitions[i + 1].T
            gain = np.linalg.solve(prior_covs[i + 1], cross.T).T
            smoothed[i] = filtered[i] + gain @ (smoothed[i + 1] - priors[i + 1])
        return smoothed[:, :3]
    return filtered[:, :3]


def _butterworth(positions: np.ndarray, times: np.ndarray, config: SmoothingConfig) -> np.ndarray:
    """Offline, zero-phase low-pass on one contiguous, regularly sampled segment.

    ``order`` is the one-way order; forward/backward application doubles it.
    Short segments keep their measurements, including when the configured order
    requires more padding than ``min_segment_frames``. No resampling is done.
    """
    if len(times) < max(2, config.min_segment_frames):
        return positions
    deltas = np.diff(times)
    dt = float(np.median(deltas))
    if not np.allclose(deltas, dt, rtol=1e-5, atol=1e-8):
        raise ValueError("Butterworth requires regularly spaced timestamps within each segment; "
                         "resample explicitly before filtering")
    nyquist_hz = 0.5 / dt
    if config.cutoff_hz >= nyquist_hz:
        raise ValueError(f"Butterworth cutoff_hz ({config.cutoff_hz:g}) must be below "
                         f"the segment Nyquist frequency ({nyquist_hz:g} Hz)")
    # Other families remain usable without importing SciPy.
    from scipy.signal import butter, sosfiltfilt

    sos = butter(config.order, config.cutoff_hz, btype="lowpass", fs=1.0 / dt, output="sos")
    # SciPy's default SOS padding, including the odd-order correction. Passing
    # it explicitly keeps the minimum length consistent with the actual filter.
    padlen = 3 * (2 * len(sos) + 1 - min(np.count_nonzero(sos[:, 2] == 0),
                                       np.count_nonzero(sos[:, 5] == 0)))
    if len(times) <= padlen:
        return positions
    return sosfiltfilt(sos, positions, axis=0, padlen=padlen)


def smooth_root_world(
    root_world_m: np.ndarray,
    timestamps_s: np.ndarray,
    config: SmoothingConfig | None = None,
    *,
    valid_mask: np.ndarray | None = None,
    reset_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Filter a single identity after denormalization and window fusion.

    Invalid rows are returned unchanged (including NaNs). Finite rows with a
    false mask never become observations. Filters never cross reset boundaries
    or long absences. Short gaps can propagate state / contribute neighbours,
    but no output is manufactured at missing observations. Gaussian edges use
    truncated, renormalized weights. SG uses local polynomial least squares on
    actual timestamps (the usual SG on a regular grid), with truncated odd
    windows at edges; windows too short for the requested order are unchanged.
    Butterworth uses offline forward/backward SOS filtering, splits every
    missing observation, requires regular timestamps, and preserves segments
    shorter than min_segment_frames or the filter's padding requirement.
    """
    config = config or SmoothingConfig()
    roots = np.asarray(root_world_m)
    if roots.ndim != 2 or roots.shape[1] != 3:
        raise ValueError("root_world_m must have shape (T,3)")
    if config.family == "identity":
        return roots.copy()
    times = validate_timestamps(timestamps_s, len(roots))
    observed = np.isfinite(roots).all(axis=-1)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != observed.shape:
            raise ValueError("valid_mask must have shape (T,)")
        observed &= mask
    result = roots.astype(np.float64, copy=True)
    for indices in trajectory_segments(times, observed, reset_mask=reset_mask, max_gap_s=config.max_gap_s):
        if config.family == "butterworth":
            # Unlike the time-aware smoothers, a digital filter must never see
            # observations across a missing index as consecutive samples.
            contiguous = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
            for segment in contiguous:
                result[segment] = _butterworth(roots[segment], times[segment], config)
            continue
        p, ts = result[indices].copy(), times[indices]
        if config.family in {"kalman", "rts"}:
            result[indices] = _kalman(p, ts, config)
            continue
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else config.window_s
        window = savgol_window_frames(config.window_s, dt, len(ts))
        radius = config.support_s / 2 if config.family == "gaussian" else config.window_s / 2
        for j, frame in enumerate(indices):
            left = np.searchsorted(ts, ts[j] - radius - 1e-12)
            right = np.searchsorted(ts, ts[j] + radius + 1e-12, side="right")
            near = np.arange(left, right)
            offsets = ts[near] - ts[j]
            if config.family == "gaussian":
                weights = np.exp(-0.5 * (offsets / config.sigma_s)**2)
                result[frame] = (weights[:, None] * p[near]).sum(axis=0) / weights.sum()
            else:
                count = min(window, len(near))
                count -= 1 - count % 2
                if count <= config.polyorder:
                    continue
                selected = np.argsort(np.abs(offsets), kind="stable")[:count]
                offsets = offsets[selected] / max(radius, np.finfo(float).eps)
                design = np.vander(offsets, config.polyorder + 1, increasing=True)
                result[frame] = np.linalg.lstsq(design, p[near[selected]], rcond=None)[0][0]
    return result
