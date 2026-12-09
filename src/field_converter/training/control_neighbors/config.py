"""Config for the neighbor-observation control.

The run config is a regular TCN run config (parsed by
``field_converter.training.tcn.config.load_tcn_run_config``) plus a ``control``
section. Extra guards are applied because the TCN loader silently defaults an
absent ``loss_weights.root_vel`` to 0.2 (tcn/config.py:381): the control
requires the position-only loss to be written explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from field_converter.training.control_neighbors.windows import validate_condition
from field_converter.training.tcn.config import TCNRunConfig, load_tcn_run_config

ZERO_LOSS_KEYS = ("root_vel", "root_acc", "cam3d", "proj")


@dataclass(frozen=True)
class ControlSection:
    condition: str
    fold: str
    pair_id: str
    train_center_stride: int = 8
    valid_center_stride: int = 1
    full_support_only: bool = False
    max_duration_seconds: Optional[float] = None
    # Pilot-only limits (must be null for the real lot).
    max_train_batches_per_epoch: Optional[int] = None
    max_eval_windows: Optional[int] = None


@dataclass(frozen=True)
class ControlRunConfig:
    run: TCNRunConfig
    control: ControlSection
    raw: dict[str, Any]
    path: Path


def _opt_int(v: Any) -> Optional[int]:
    return None if v is None else int(v)


def load_control_config(path: Path | str) -> ControlRunConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")

    loss_raw = raw.get("loss_weights") or {}
    for key in ZERO_LOSS_KEYS:
        if key not in loss_raw:
            raise ValueError(
                f"loss_weights.{key} must be given explicitly (=0.0) in a control config; "
                "absent keys fall back to non-zero/implicit defaults in tcn/config.py"
            )
        if float(loss_raw[key]) != 0.0:
            raise ValueError(f"Position-only control requires loss_weights.{key} == 0 (got {loss_raw[key]})")
    if float(loss_raw.get("root", 0.0)) <= 0.0:
        raise ValueError("loss_weights.root must be > 0")

    run = load_tcn_run_config(path)
    if run.prediction_mode != "delta":
        raise ValueError("The control keeps the reference residual formulation: prediction_mode must be 'delta'")
    if run.dataset.window_size % 2 != 1:
        raise ValueError("dataset.window_size must be odd so that the window has a centre frame")

    c = raw.get("control") or {}
    control = ControlSection(
        condition=validate_condition(str(c.get("condition", ""))),
        fold=str(c["fold"]),
        pair_id=str(c["pair_id"]),
        train_center_stride=int(c.get("train_center_stride", 8)),
        valid_center_stride=int(c.get("valid_center_stride", 1)),
        full_support_only=bool(c.get("full_support_only", False)),
        max_duration_seconds=None if c.get("max_duration_seconds") is None else float(c["max_duration_seconds"]),
        max_train_batches_per_epoch=_opt_int(c.get("max_train_batches_per_epoch")),
        max_eval_windows=_opt_int(c.get("max_eval_windows")),
    )
    if control.train_center_stride <= 0 or control.valid_center_stride <= 0:
        raise ValueError("control strides must be > 0")
    return ControlRunConfig(run=run, control=control, raw=raw, path=path)


# Keys that are allowed to differ between the A and B config of one pair.
PAIR_ALLOWED_DIFFS = {("run_name",), ("control", "condition")}


def _flatten(d: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    if isinstance(d, dict):
        out: dict[tuple[str, ...], Any] = {}
        for k, v in d.items():
            out.update(_flatten(v, prefix + (str(k),)))
        return out
    return {prefix: d}


def pair_differences(raw_a: dict[str, Any], raw_b: dict[str, Any]) -> list[tuple[str, ...]]:
    """Config keys that differ between two raw configs (used to audit A/B pairs)."""
    fa, fb = _flatten(raw_a), _flatten(raw_b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, object()) != fb.get(k, object()))
