"""One ordered, versioned per-frame feature schema for all root models."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import prod
from typing import Any, Mapping

import numpy as np

from field_converter.training.config import InputConfig

NUM_JOINTS = 25
NUM_PITCH_POINTS = 50
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FeatureField:
    key: str
    shape: tuple[int, ...]
    per_person: bool
    units: str
    normalization: str

    @property
    def dimension(self) -> int:
        return prod(self.shape)


@lru_cache(maxsize=128)
def feature_schema(cfg: InputConfig) -> tuple[FeatureField, ...]:
    fields: list[FeatureField] = []
    def add(key: str, shape: tuple[int, ...], person: bool, units: str, norm: str) -> None:
        fields.append(FeatureField(key, shape, person, units, norm))
    if cfg.use_x3d_sam_rel:
        add("skel_3d_sam3dbody_from_bbox_gt", (25, 3), True, "metres, camera-relative pelvis",
            "per-joint train-only z-score after pelvis centering")
    if cfg.use_x2d_img:
        add("skel_2d_sam3dbody_from_bbox_gt", (25, 2), True, "pixels", "u/W, v/H")
    if cfg.use_x2d_box:
        add("skel_2d_sam3dbody_from_bbox_gt_box", (25, 2), True, "pixels", "(u-cx)/width, (v-cy)/height")
    if cfg.use_pitch_points_2d:
        add("pitch_points_2d", (50, 2), False, "pixels", "u/W, v/H; invisible points zero")
        add("valid_pitch_points", (50,), False, "binary", "none")
    if cfg.use_bbox_feat:
        key = "bbox_feat_clean" if cfg.bbox_clean_or_noisy == "clean" else "bbox_feat"
        add(key, (5,), True, "ratios", "cx/W, cy/H, width/W, height/H, width/height")
    if cfg.use_cam_feat:
        key = "cam_feat_" + cfg.cam_feat_type
        boosted = cfg.cam_feat_type.startswith("boosted")
        add(key, (12 if boosted else 6,), False, "ratios, distortion; world metres and direction if boosted",
            "fx/W,fy/H,cx/W,cy/H,k1,k2; boosted camera center train-only z-score; unit forward vector")
    if cfg.use_ground_intersection:
        add("ground_intersection", (3,), True, "metres, world", "train-only z-score")
    if cfg.use_root_init_as_input:
        add("root_init_norm", (3,), True, "metres, camera", "train-only root z-score")
    if cfg.use_valid_joints_as_input:
        add("valid_joints", (25,), True, "binary", "none")
    return tuple(fields)


@lru_cache(maxsize=128)
def infer_input_dim(cfg: InputConfig) -> int:
    return sum(field.dimension for field in feature_schema(cfg))


def describe_feature_schema(cfg: InputConfig) -> dict[str, Any]:
    offset = 0
    fields = []
    for field in feature_schema(cfg):
        fields.append({**asdict(field), "shape": list(field.shape), "start": offset, "stop": offset + field.dimension})
        offset += field.dimension
    return {"version": SCHEMA_VERSION, "dimension": offset, "fields": fields,
            "flattening": "C order, joint/point then coordinate",
            "missing": "feature NaN/Inf -> zero after normalization, never modify labels or source arrays",
            "invalid_context_frame": "all input fields zero"}


def build_frame_features(
    payload: Mapping[str, np.ndarray],
    cfg: InputConfig,
    *,
    person_idx: int | None = None,
    frames: int | np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build D, (W,D) or (P,T,D) with the same field order and missing policy."""
    fields = feature_schema(cfg)
    if not fields:
        raise ValueError("No input features selected")
    if person_idx is None:
        if frames is not None:
            raise ValueError("frames requires person_idx")
        P, T = np.asarray(payload["valid_mask"]).shape
        prefix = (P, T)
    else:
        if frames is None:
            raise ValueError("person_idx requires frames")
        prefix = np.asarray(frames).shape
    parts = []
    for field in fields:
        value = np.asarray(payload[field.key])
        if person_idx is not None:
            value = value[person_idx, frames] if field.per_person else value[frames]
        elif not field.per_person:
            value = np.broadcast_to(value[None], prefix + field.shape)
        expected = prefix + field.shape
        if value.shape != expected:
            raise ValueError(f"{field.key}: got {value.shape}, expected {expected}")
        parts.append(value.reshape(prefix + (field.dimension,)))
    x = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
    np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != prefix:
            raise ValueError(f"valid_mask has shape {mask.shape}, expected {prefix}")
        x[~mask] = 0.0
    assert x.shape[-1] == infer_input_dim(cfg)
    return x
