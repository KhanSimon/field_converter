"""Measure root regularity before/after filtering without ground truth."""

from __future__ import annotations

from typing import Any

import numpy as np

from field_converter.postprocessing.smoothing import trajectory_segments, validate_timestamps


def smoothing_diagnostics(
    raw_world: np.ndarray,
    final_world: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    valid_mask: np.ndarray,
    reset_masks: np.ndarray | None = None,
) -> dict[str, Any]:
    """Use identical observed frames and segments for both measurements.

    HP3 matches the saved diagnosis: Butterworth order 3, forward/backward,
    contiguous regular segments >=256 frames, excluding 50 frames each end.
    Second differences have units cm (per unit frame index squared), not m/s².
    """
    raw = np.asarray(raw_world, dtype=np.float64)
    final = np.asarray(final_world, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if raw.ndim != 3 or raw.shape[-1] != 3 or final.shape != raw.shape or mask.shape != raw.shape[:2]:
        raise ValueError("Expected matching roots (N,T,3) and valid_mask (N,T)")
    times = validate_timestamps(timestamps_s, raw.shape[1])
    resets = np.zeros(mask.shape, dtype=bool) if reset_masks is None else np.asarray(reset_masks, dtype=bool)
    if resets.shape != mask.shape:
        raise ValueError("reset_masks must have shape (N,T)")
    observed = mask & np.isfinite(raw).all(axis=-1) & np.isfinite(final).all(axis=-1)
    groups: list[tuple[int, np.ndarray]] = []
    for person in range(len(raw)):
        for segment in trajectory_segments(times, observed[person], reset_mask=resets[person]):
            # A missing observation is always a diagnostic boundary.
            groups.extend((person, part) for part in np.split(segment, np.flatnonzero(np.diff(segment) != 1) + 1))

    from scipy.signal import butter, sosfiltfilt

    hp_groups: list[tuple[int, np.ndarray, np.ndarray]] = []
    for person, segment in groups:
        if len(segment) < 256:
            continue
        dt = np.diff(times[segment])
        step = float(np.median(dt))
        if not np.allclose(dt, step, rtol=1e-5, atol=1e-8) or 3.0 >= 0.5 / step:
            continue
        hp_groups.append((person, segment, butter(3, 3.0, btype="highpass", fs=1.0 / step, output="sos")))

    def measure(values: np.ndarray) -> dict[str, Any]:
        differences = [np.linalg.norm(np.diff(values[p, indices], n=2, axis=0), axis=-1)
                       for p, indices in groups if len(indices) >= 3]
        norms = np.concatenate(differences) if differences else np.empty(0)
        squares, count = 0.0, 0
        for person, segment, sos in hp_groups:
            hp = sosfiltfilt(sos, values[person, segment], axis=0)[50:-50]
            squares += float(np.sum(hp**2))
            count += len(hp)
        return {
            "median_second_difference_cm": float(np.median(norms) * 100) if norms.size else None,
            "p95_second_difference_cm": float(np.percentile(norms, 95) * 100) if norms.size else None,
            "num_triples": int(norms.size),
            "hp3hz_pooled_rms_cm": float(np.sqrt(squares / count) * 100) if count else None,
            "num_highpass_positions": count,
        }

    before, after = measure(raw), measure(final)
    reductions = {}
    for key in ("median_second_difference_cm", "p95_second_difference_cm", "hp3hz_pooled_rms_cm"):
        baseline, filtered = before[key], after[key]
        reductions[key] = 100 * (1 - filtered / baseline) if baseline is not None and baseline > 0 else None
    shifts = np.linalg.norm(final[observed] - raw[observed], axis=-1)
    return {
        "before": before,
        "after": after,
        "reduction_percent": reductions,
        "root_shift_rms_cm": float(np.sqrt(np.mean(shifts**2)) * 100) if shifts.size else None,
        "root_shift_p95_cm": float(np.percentile(shifts, 95) * 100) if shifts.size else None,
        "num_observed_positions": int(observed.sum()),
        "method": "World XYZ; separate identities, missing frames and resets. HP3: order 3 zero-phase, "
                  "regular segments >=256 frames, trim 50 frames each end; actual sampling interval.",
        "metrics_note": "Temporal regularity only, not 3D accuracy. Root shift is relative to raw predictions, not GT.",
    }
