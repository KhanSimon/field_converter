"""Numpy-only core of the neighbor-observation control (no torch import).

The single function that decides which frames a window reads is
:func:`window_fetch_indices`. Condition B ("center_repeat") returns the centre
frame index for every window position, so no other frame of the sequence is
ever read: features, validity masks, camera features and root-init values of
B windows all come from the centre frame only.

Per-frame feature construction (:func:`build_window_inputs`) reproduces the
historical ``NormalizedWindowDataset.__getitem__`` (tcn/window_dataset.py
lines 405-637) feature order and zeroing rules, so condition A sees exactly the
per-frame inputs of the historical TCN; only the window placement (centred on
the supervised frame) and the supervised target (centre only) change.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np

from field_converter.training.config import InputConfig
from field_converter.training.control_neighbors import CONDITIONS
from field_converter.training.filters import filter_valid_mask_bbox_geometry, filter_valid_mask_in_image

NUM_JOINTS = 25
NUM_PITCH_POINTS = 50


def _bbox_feat_key(clean_or_noisy: str) -> str:
    return "bbox_feat_clean" if clean_or_noisy == "clean" else "bbox_feat"


def _cam_feat_key(cam_feat_type: str) -> str:
    return {
        "base_clean": "cam_feat_base_clean",
        "base_noisy": "cam_feat_base_noisy",
        "boosted_clean": "cam_feat_boosted_clean",
        "boosted_noisy": "cam_feat_boosted_noisy",
    }[cam_feat_type]


def validate_condition(condition: str) -> str:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS} (got {condition!r})")
    return condition


def required_payload_keys(
    input_config: InputConfig,
    *,
    min_in_image_joints_ratio: Optional[float],
    min_bbox_width_px: Optional[float],
    min_bbox_height_px: Optional[float],
    min_bbox_margin_px: Optional[float],
) -> set[str]:
    """Same key set as NormalizedWindowDataset._infer_required_payload_keys (+R,t for world metrics)."""
    keys: set[str] = {"valid_mask", "valid_joints", "skel_3d_sam3dbody_from_bbox_gt", "Y_root_cam_gt", "R", "t"}
    if min_in_image_joints_ratio is not None:
        keys.update({"image_size", "Y_2d_gt"})
    if min_bbox_width_px is not None or min_bbox_height_px is not None or min_bbox_margin_px is not None:
        keys.update({"boxes_xyxy", "image_size"})
    if input_config.use_x2d_img:
        keys.add("skel_2d_sam3dbody_from_bbox_gt")
    if input_config.use_x2d_box:
        keys.add("skel_2d_sam3dbody_from_bbox_gt_box")
    if input_config.use_pitch_points_2d:
        keys.update({"pitch_points_2d", "valid_pitch_points"})
    if input_config.use_bbox_feat:
        keys.add(_bbox_feat_key(input_config.bbox_clean_or_noisy))
    if input_config.use_cam_feat:
        keys.add(_cam_feat_key(input_config.cam_feat_type))
    if input_config.use_ground_intersection:
        keys.add("ground_intersection")
    return keys


def compute_valid_mask_used(
    payload: Mapping[str, np.ndarray],
    *,
    min_in_image_joints_ratio: Optional[float],
    min_bbox_width_px: Optional[float],
    min_bbox_height_px: Optional[float],
    min_bbox_margin_px: Optional[float],
) -> np.ndarray:
    """Effective (P,T) validity, identical to NormalizedWindowDataset._load_payload.

    Both filters are elementwise per (person, frame): no neighbor frame is involved.
    """
    valid_mask = np.asarray(payload["valid_mask"], dtype=bool)
    if valid_mask.ndim != 2:
        raise ValueError(f"Expected valid_mask (P,T), got {valid_mask.shape}")
    if min_bbox_width_px is not None or min_bbox_height_px is not None or min_bbox_margin_px is not None:
        valid_mask = filter_valid_mask_bbox_geometry(
            valid_mask=valid_mask,
            boxes_xyxy=np.asarray(payload["boxes_xyxy"], dtype=np.float32),
            image_size=np.asarray(payload["image_size"], dtype=np.float32),
            min_bbox_width_px=min_bbox_width_px,
            min_bbox_height_px=min_bbox_height_px,
            min_bbox_margin_px=min_bbox_margin_px,
        )
    if min_in_image_joints_ratio is not None:
        valid_mask = filter_valid_mask_in_image(
            valid_mask=valid_mask,
            valid_joints=np.asarray(payload["valid_joints"], dtype=bool),
            Y_2d_gt=np.asarray(payload["Y_2d_gt"], dtype=np.float32),
            image_size=np.asarray(payload["image_size"], dtype=np.float32),
            min_in_image_joints_ratio=float(min_in_image_joints_ratio),
        )
    return valid_mask


def window_fetch_indices(center: int, T: int, window_size: int, condition: str) -> tuple[np.ndarray, np.ndarray]:
    """Frame indices read by a window centred on ``center``.

    Returns ``(fetch, in_bounds)``, both of shape (W,).

    - neighbors: fetch = center-h .. center+h clamped to [0,T-1]; positions
      outside the sequence are flagged ``in_bounds=False`` and zeroed later
      (same treatment as padded positions in the historical dataset).
    - center_repeat: fetch = [center]*W, all in bounds. This is the only place
      that decides which frames B reads; it never returns another index.
    """
    validate_condition(condition)
    W = int(window_size)
    if W <= 0 or W % 2 != 1:
        raise ValueError(f"window_size must be a positive odd integer (got {window_size})")
    if not (0 <= int(center) < int(T)):
        raise IndexError(f"center {center} out of range for T={T}")
    if condition == "center_repeat":
        return np.full((W,), int(center), dtype=np.int64), np.ones((W,), dtype=bool)
    h = W // 2
    raw = np.arange(int(center) - h, int(center) + h + 1, dtype=np.int64)
    in_bounds = (raw >= 0) & (raw < int(T))
    return np.clip(raw, 0, int(T) - 1), in_bounds


def _gather(arr: Any, person_idx: Optional[int], fetch: np.ndarray, dtype: Any) -> np.ndarray:
    a = np.asarray(arr)
    out = a[person_idx, fetch] if person_idx is not None else a[fetch]
    out = np.array(out, dtype=dtype, copy=True)
    if np.issubdtype(out.dtype, np.floating):
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def build_window_inputs(
    payload: Mapping[str, np.ndarray],
    *,
    valid_mask_used: np.ndarray,
    person_idx: int,
    center: int,
    window_size: int,
    condition: str,
    input_config: InputConfig,
    requires_root_init: bool,
) -> Dict[str, Any]:
    """Build the effective model input ``x`` (W,D) and the centre-frame target.

    Every per-frame array is read only at ``fetch`` (see window_fetch_indices).
    Window positions that are out of bounds or invalid are zeroed exactly as in
    the historical dataset; in B all positions are the (valid) centre frame.
    """
    P, T = valid_mask_used.shape
    if not (0 <= int(person_idx) < P):
        raise IndexError(f"person_idx {person_idx} out of range (P={P})")
    fetch, in_bounds = window_fetch_indices(int(center), int(T), int(window_size), condition)
    W = int(window_size)

    vm = np.asarray(valid_mask_used[person_idx, fetch], dtype=bool) & in_bounds  # (W,)
    invalid = ~vm

    def _zero(x: np.ndarray) -> np.ndarray:
        if invalid.any():
            x[invalid] = 0
        return x

    parts: list[np.ndarray] = []
    if input_config.use_x3d_sam_rel:
        x3d = _zero(_gather(payload["skel_3d_sam3dbody_from_bbox_gt"], person_idx, fetch, np.float32))
        parts.append(x3d.reshape(W, -1))
    if input_config.use_x2d_img:
        parts.append(_zero(_gather(payload["skel_2d_sam3dbody_from_bbox_gt"], person_idx, fetch, np.float32)).reshape(W, -1))
    if input_config.use_x2d_box:
        parts.append(
            _zero(_gather(payload["skel_2d_sam3dbody_from_bbox_gt_box"], person_idx, fetch, np.float32)).reshape(W, -1)
        )
    if input_config.use_pitch_points_2d:
        pitch = _zero(_gather(payload["pitch_points_2d"], None, fetch, np.float32))
        vpitch = _zero(_gather(payload["valid_pitch_points"], None, fetch, bool))
        if pitch.shape != (W, NUM_PITCH_POINTS, 2) or vpitch.shape != (W, NUM_PITCH_POINTS):
            raise ValueError(f"Unexpected pitch point shapes {pitch.shape} / {vpitch.shape}")
        parts.append(pitch.reshape(W, -1))
        parts.append(vpitch.astype(np.float32))
    if input_config.use_bbox_feat:
        key = _bbox_feat_key(input_config.bbox_clean_or_noisy)
        parts.append(_zero(_gather(payload[key], person_idx, fetch, np.float32)).reshape(W, -1))
    if input_config.use_cam_feat:
        key = _cam_feat_key(input_config.cam_feat_type)
        parts.append(_zero(_gather(payload[key], None, fetch, np.float32)).reshape(W, -1))
    if input_config.use_ground_intersection:
        parts.append(_zero(_gather(payload["ground_intersection"], person_idx, fetch, np.float32)).reshape(W, -1))

    root_init_w: Optional[np.ndarray] = None
    if requires_root_init:
        root_init_w = _zero(_gather(payload["root_init_norm"], person_idx, fetch, np.float32))
    if input_config.use_root_init_as_input:
        assert root_init_w is not None
        parts.append(root_init_w.reshape(W, -1))

    valid_joints = np.asarray(payload["valid_joints"][person_idx, fetch], dtype=bool) & vm[:, None]
    if input_config.use_valid_joints_as_input:
        parts.append(valid_joints.astype(np.float32).reshape(W, -1))

    if not parts:
        raise RuntimeError("No input parts selected")
    x = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
    np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    c = int(center)
    root_gt = np.array(payload["Y_root_cam_gt"][person_idx, c], dtype=np.float32)
    np.nan_to_num(root_gt, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    out: Dict[str, Any] = {
        "x": x,
        "valid_mask_window": vm,
        "valid_joints_window": valid_joints,
        "fetch": fetch,
        "in_bounds": in_bounds,
        "center_pos": W // 2,
        "root_gt": root_gt,
        "valid_center": bool(valid_mask_used[person_idx, c]),
    }
    if requires_root_init:
        ri = np.array(payload["root_init_norm"][person_idx, c], dtype=np.float32)
        np.nan_to_num(ri, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        out["root_init_norm"] = ri
    return out


def build_center_index(valid_mask_used_per_seq: list[np.ndarray]) -> np.ndarray:
    """(N,3) int64 index [seq_idx, person_idx, frame] of every valid centre frame.

    Depends only on the per-frame validity, never on the condition, so A and B
    share the identical set of supervised/evaluated centre frames.
    """
    chunks = []
    for sid, vm in enumerate(valid_mask_used_per_seq):
        p, t = np.nonzero(np.asarray(vm, dtype=bool))
        if p.size:
            chunks.append(np.stack([np.full_like(p, sid), p, t], axis=1).astype(np.int64))
    if not chunks:
        return np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(chunks, axis=0)


def full_support_keep(valid_mask_used: np.ndarray, window_size: int) -> np.ndarray:
    """(P,T) bool: centre whose WHOLE neighbour window is in bounds and valid.

    A centre is kept iff t in [h, T-1-h] and valid_mask_used[p, t-h:t+h+1] are
    all True. Same rule for every split and both conditions, so retained
    centres have a strictly identical effective input mask in A and B
    (41 real valid frames each): the manipulation is reduced to the CONTENT
    of the observations. Protocol decision 2026-11-03 (option 1).
    """
    vm = np.asarray(valid_mask_used, dtype=bool)
    P, T = vm.shape
    h = int(window_size) // 2
    keep = np.zeros((P, T), dtype=bool)
    if T >= int(window_size):
        cs = np.cumsum(np.pad(vm.astype(np.int32), ((0, 0), (1, 0))), axis=1)
        t = np.arange(h, T - h)
        keep[:, t] = (cs[:, t + h + 1] - cs[:, t - h]) == int(window_size)
    return keep


def cam_to_world_np(X_cam: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Row-vector convention of geometry/transforms.cam_to_world: X_world = (X_cam - t) @ R."""
    return np.einsum("ni,nij->nj", np.asarray(X_cam, np.float64) - np.asarray(t, np.float64), np.asarray(R, np.float64))
