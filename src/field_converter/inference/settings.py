"""Inference-only profiles, separate from the checkpoint's training config."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from field_converter.postprocessing import SmoothingConfig
from field_converter.training.config import _load_yaml_or_json


def _positive_stride(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("inference_stride must be a positive integer")
    return int(value)


def _profile_fps(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


@dataclass(frozen=True)
class InferenceSettings:
    inference_stride: int | None = None
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    output_dir: Path | None = None
    source_fps: float | None = None
    target_fps: float = 50.0


def load_smoothing_config(path: str | Path) -> SmoothingConfig:
    """Accept standalone YAML/JSON or a validation-selected filter artifact."""
    payload = _load_yaml_or_json(Path(path))
    selected = payload.get("selected_filter", payload)
    if not isinstance(selected, dict):
        raise ValueError("Smoothing config must contain a mapping")
    return SmoothingConfig.from_dict(selected)


def load_inference_settings(path: str | Path | None) -> InferenceSettings:
    if path is None:
        return InferenceSettings()
    payload = _load_yaml_or_json(Path(path))
    unknown = set(payload) - {"inference_stride", "smoothing", "output_dir", "source_fps", "target_fps"}
    if unknown:
        raise ValueError(f"Unknown inference settings: {sorted(unknown)}")
    stride = payload.get("inference_stride")
    source_fps = payload.get("source_fps")
    smoothing = payload.get("smoothing", {})
    if not isinstance(smoothing, dict):
        raise ValueError("smoothing must be a mapping of SmoothingConfig fields")
    output = payload.get("output_dir")
    if output is not None and (not isinstance(output, str) or not output.strip()):
        raise ValueError("output_dir must be a nonempty path string")
    return InferenceSettings(
        inference_stride=None if stride is None else _positive_stride(stride),
        smoothing=SmoothingConfig.from_dict(smoothing),
        output_dir=None if output is None else Path(output).expanduser(),
        source_fps=None if source_fps is None else _profile_fps(source_fps, "source_fps"),
        target_fps=_profile_fps(payload.get("target_fps", 50.0), "target_fps"),
    )
