"""Timestamp and discontinuity metadata shared by evaluation and inference."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .smoothing import validate_timestamps


def sequence_timestamps(payload: Mapping[str, np.ndarray], length: int,
                        timeline_path: Path | None = None) -> np.ndarray:
    if "timestamps_s" in payload and np.isfinite(payload["timestamps_s"]).all():
        return validate_timestamps(payload["timestamps_s"], length)
    if timeline_path is not None and timeline_path.exists():
        with np.load(timeline_path, allow_pickle=False) as timeline:
            return validate_timestamps(timeline["timestamps_s"], length)
    raise ValueError("No real timestamps available: supply timestamps_s or a validated video timeline; "
                     "in inference provide --source-fps or --timestamps-path")


def sequence_resets(payload: Mapping[str, np.ndarray], person: int, length: int,
                    timeline_path: Path | None = None) -> np.ndarray:
    """Union of shot, track and explicit resets. No GT-error-based heuristic."""
    reset = np.zeros(length, dtype=bool)
    def merge(source: Mapping[str, np.ndarray]) -> None:
        for key in ("reset_mask", "shot_ids", "shot_id", "track_ids", "track_id", "segment_ids", "segment_id"):
            if key not in source:
                continue
            arr = np.asarray(source[key])
            if arr.ndim == 2:
                arr = arr[person]
            if arr.shape != (length,):
                raise ValueError(f"{key} must have shape (T,) or (P,T)")
            if key == "reset_mask":
                reset[:] |= arr.astype(bool)
            else:
                reset[1:] |= arr[1:] != arr[:-1]
    merge(payload)
    if timeline_path is not None and timeline_path.exists():
        with np.load(timeline_path, allow_pickle=False) as timeline:
            merge(timeline)
    return reset
