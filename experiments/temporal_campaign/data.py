"""Campaign-only inputs and windows; the running matched_v1 source stays untouched."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from field_converter.postprocessing.smoothing import trajectory_segments
from field_converter.postprocessing.timeline import sequence_resets, sequence_timestamps
from field_converter.training.features import build_frame_features, feature_schema
from field_converter.training.filters import filter_valid_mask_bbox_geometry, filter_valid_mask_in_image
from field_converter.training.root_init import load_root_init_sequence
from field_converter.training.tcn.window_dataset import NormalizedWindowDataset, _stable_hash_int
from field_converter.utils.normalization import TorchNormalizationStats


TIMELINE_KEYS = ("timestamps_s", "reset_mask", "shot_ids", "shot_id", "track_ids", "track_id", "segment_ids", "segment_id")


class CampaignWindowDataset(NormalizedWindowDataset):
    """Real-time windows with independently controlled feature ablations.

    Frame controls use window_size=stride=1. GT joint masks remain in the loss
    tensors; only the input mask can be replaced by finite SAM observations.
    Random phases retain both segment edges and add anchors if physical span
    clipping would otherwise leave observations uncovered. ``set_epoch`` must
    run before creating worker iterators; persistent workers are incompatible.
    """

    def __init__(self, *, stats: TorchNormalizationStats, observed_joint_mask: bool = False,
                 camera_center_mode: str = "normalized", camera_center_scale=(52.5, 34.0, 10.0),
                 random_phase: bool = False, paired_windows: bool = False, **kwargs: Any) -> None:
        self.stats = stats.to("cpu")
        self.observed_joint_mask = bool(observed_joint_mask)
        self.camera_center_mode = camera_center_mode
        self.camera_center_scale = np.asarray(camera_center_scale, dtype=np.float32)
        self.random_phase = bool(random_phase)
        self.paired_windows = bool(paired_windows)
        self.epoch = 0
        self._timeline: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._segments: list[tuple[int, int, int, int, np.ndarray]] = []
        if camera_center_mode not in {"normalized", "physical", "zero"}:
            raise ValueError("camera_center_mode must be normalized, physical or zero")
        if self.camera_center_scale.shape != (3,) or not np.isfinite(self.camera_center_scale).all() or (self.camera_center_scale <= 0).any():
            raise ValueError("camera_center_scale must contain three positive finite metre scales")
        super().__init__(**kwargs)
        self._make_partners()

    def _build_index(self) -> np.ndarray:
        self.seq_lengths = []
        self.seq_num_persons = []
        self._segments = []
        for sid, name in enumerate(self.sequences):
            path = self._seq_path(name)
            with np.load(path, allow_pickle=False) as z:
                valid = np.asarray(z["valid_mask"], dtype=bool).copy()
                if valid.ndim != 2:
                    raise ValueError(f"Invalid valid_mask in {path}: {valid.shape}")
                if any(v is not None for v in (self.min_bbox_width_px, self.min_bbox_height_px, self.min_bbox_margin_px)):
                    valid = filter_valid_mask_bbox_geometry(valid_mask=valid, boxes_xyxy=np.asarray(z["boxes_xyxy"]),
                        image_size=np.asarray(z["image_size"]), min_bbox_width_px=self.min_bbox_width_px,
                        min_bbox_height_px=self.min_bbox_height_px, min_bbox_margin_px=self.min_bbox_margin_px)
                if self.min_in_image_joints_ratio is not None:
                    valid = filter_valid_mask_in_image(valid_mask=valid, valid_joints=np.asarray(z["valid_joints"]),
                        Y_2d_gt=np.asarray(z["Y_2d_gt"]), image_size=np.asarray(z["image_size"]),
                        min_in_image_joints_ratio=self.min_in_image_joints_ratio)
                valid &= np.isfinite(z["Y_root_cam_gt"]).all(axis=-1)
                metadata = {k: z[k] for k in TIMELINE_KEYS if k in z.files}
            if self.requires_root_init:
                valid &= np.isfinite(load_root_init_sequence(self.root_init_dir, self.split, name)).all(axis=-1)
            people, length = valid.shape
            self.seq_lengths.append(length)
            self.seq_num_persons.append(people)
            timeline_path = self.timeline_dir / f"{name}.npz" if self.timeline_dir is not None else None
            times = sequence_timestamps(metadata, length, timeline_path)
            resets = np.stack([sequence_resets(metadata, p, length, timeline_path) for p in range(people)]) if people else np.zeros((0, length), bool)
            self._timeline[sid] = times, resets
            for person in range(people):
                for segment in trajectory_segments(times, valid[person], reset_mask=resets[person], max_gap_s=self.max_gap_s):
                    start, end = int(segment[0]), int(segment[-1]) + 1
                    self._segments.append((sid, person, start, end, valid[person, start:end].copy()))
        return self._phase_index()

    def _phase_index(self) -> np.ndarray:
        self._window_ends.clear()
        rows: list[list[int]] = []
        phase = (self.seed + self.epoch) % self.stride if self.random_phase and self.split == "train" else 0
        for sid, person, lo, hi, mask in self._segments:
            times = self._timeline[sid][0]
            last = max(lo, hi - self.window_size)
            starts = sorted(set([lo, last, *range(lo + phase, last + 1, self.stride)]))
            covered = np.zeros(hi - lo, dtype=bool)
            candidates: list[tuple[int, int]] = []

            def add(start: int) -> None:
                end = min(start + self.window_size, hi)
                if self.max_window_span_s is not None:
                    end = min(end, int(np.searchsorted(times, times[start] + self.max_window_span_s + 1e-12, side="right")))
                local = mask[start - lo:end - lo]
                if not local.any() or (self.filter_by_min_valid_ratio and local.sum() / self.window_size < self.min_valid_ratio):
                    return
                candidates.append((start, end))
                covered[start - lo:end - lo] = True

            for start in starts:
                add(start)
            # Coverage wins over phase purity when irregular timestamps shorten a window.
            if not self.filter_by_min_valid_ratio:
                for offset in np.flatnonzero(mask):
                    if not covered[offset]:
                        add(lo + int(offset))
            for start, end in sorted(set(candidates)):
                self._window_ends[(sid, person, start)] = end
                rows.append([sid, person, start])
        index = np.asarray(rows, dtype=np.int32).reshape(-1, 3)
        if self.max_windows_per_sequence is not None and len(index):
            selected = []
            for sid, name in enumerate(self.sequences):
                positions = np.flatnonzero(index[:, 0] == sid)
                if len(positions) > self.max_windows_per_sequence:
                    rng = np.random.default_rng(self.seed ^ _stable_hash_int(name) ^ self.epoch)
                    positions = np.sort(rng.choice(positions, self.max_windows_per_sequence, replace=False))
                selected.extend(positions.tolist())
            index = index[np.asarray(selected, dtype=np.int64)]
        return index

    def _make_partners(self) -> None:
        self._partners = np.arange(len(self.index), dtype=np.int64)
        if not self.paired_windows:
            return
        # Select the neighbouring anchor in the same shot/track segment.
        for i, (sid, person, start) in enumerate(self.index):
            for candidate in (i + 1, i - 1):
                if not 0 <= candidate < len(self.index):
                    continue
                csid, cp, cstart = map(int, self.index[candidate])
                end = self._window_ends[(int(sid), int(person), int(start))]
                cend = self._window_ends[(csid, cp, cstart)]
                if csid == sid and cp == person and max(int(start), cstart) < min(end, cend):
                    self._partners[i] = candidate
                    break

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self.random_phase and self.split == "train":
            self.index = self._phase_index()
            self._make_partners()

    def _load_payload(self, seq_idx: int) -> dict[str, np.ndarray]:
        payload = super()._load_payload(seq_idx)
        if self.observed_joint_mask and self.input_config.use_valid_joints_as_input:
            observed = np.isfinite(payload["skel_3d_sam3dbody_from_bbox_gt"]).all(axis=-1)
            for enabled, key in ((self.input_config.use_x2d_img, "skel_2d_sam3dbody_from_bbox_gt"),
                                 (self.input_config.use_x2d_box, "skel_2d_sam3dbody_from_bbox_gt_box")):
                if enabled:
                    observed &= np.isfinite(payload[key]).all(axis=-1)
            payload["observed_joints"] = observed
        return payload

    def _sample(self, idx: int) -> dict[str, Any]:
        sample = super().__getitem__(idx)
        sid, person, _ = map(int, self.index[idx])
        indices = sample["frame_indices"].numpy()
        times, resets = self._timeline[sid]
        fetch = np.maximum(indices, 0)
        sample["timestamps_s"] = torch.from_numpy(times[fetch].copy())
        sample["reset_mask"] = torch.from_numpy(resets[person, fetch].copy())
        if not self.observed_joint_mask and self.camera_center_mode == "normalized":
            return sample
        payload = self._get_payload(sid)
        modified = dict(payload)
        if self.observed_joint_mask and self.input_config.use_valid_joints_as_input:
            modified["valid_joints"] = payload["observed_joints"]
        x = build_frame_features(modified, self.input_config, person_idx=person, frames=fetch,
                                 valid_mask=sample["valid_mask"].numpy())
        offset = 0
        for field in feature_schema(self.input_config):
            if field.key.startswith("cam_feat_boosted") and self.camera_center_mode != "normalized":
                if self.camera_center_mode == "zero":
                    x[:, offset + 6:offset + 9] = 0
                else:
                    center = x[:, offset + 6:offset + 9] * self.stats.std_C.numpy() + self.stats.mean_C.numpy()
                    x[:, offset + 6:offset + 9] = center / self.camera_center_scale
            offset += field.dimension
        x[~sample["valid_mask"].numpy()] = 0
        sample["x"] = torch.from_numpy(x)
        return sample

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self._sample(int(idx))
        if self.paired_windows:
            partner_idx = int(self._partners[int(idx)])
            paired = self._sample(partner_idx)
            for key, value in paired.items():
                if isinstance(value, torch.Tensor):
                    sample["pair_" + key] = value
            sample["pair_is_distinct"] = torch.tensor(partner_idx != int(idx))
        return sample
