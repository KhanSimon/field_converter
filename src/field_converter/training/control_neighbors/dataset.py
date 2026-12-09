"""Torch dataset + sampler for the neighbor-observation control.

One sample = one (sequence, person, centre frame). The window is centred on the
supervised frame; only the centre target is returned. See windows.py for the
frame-access rule that separates condition A from condition B.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from field_converter.training.config import InputConfig
from field_converter.training.control_neighbors.windows import (
    build_center_index,
    full_support_keep,
    build_window_inputs,
    compute_valid_mask_used,
    required_payload_keys,
    validate_condition,
)
from field_converter.training.root_init import default_root_init_dir, load_root_init_sequence


class CenterWindowDataset(Dataset[Dict[str, Any]]):
    def __init__(
        self,
        *,
        data_dir: Path | str,
        split: str,
        input_config: InputConfig,
        condition: str,
        window_size: int,
        prediction_mode: str = "delta",
        root_init_dir: Optional[Path | str] = None,
        min_in_image_joints_ratio: Optional[float] = None,
        min_bbox_width_px: Optional[float] = None,
        min_bbox_height_px: Optional[float] = None,
        min_bbox_margin_px: Optional[float] = None,
        max_sequences: Optional[int] = None,
        center_stride: int = 1,
        full_support_only: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = str(split)
        self.input_config = input_config
        self.condition = validate_condition(condition)
        self.window_size = int(window_size)
        if self.window_size <= 0 or self.window_size % 2 != 1:
            raise ValueError("window_size must be a positive odd integer for centred windows")
        self.prediction_mode = str(prediction_mode)
        if self.prediction_mode not in {"absolute", "delta"}:
            raise ValueError(f"prediction_mode must be absolute|delta (got {prediction_mode!r})")
        self.root_init_dir = Path(root_init_dir) if root_init_dir is not None else default_root_init_dir(self.data_dir)
        self.requires_root_init = self.prediction_mode == "delta" or bool(input_config.use_root_init_as_input)
        self.filters = dict(
            min_in_image_joints_ratio=min_in_image_joints_ratio,
            min_bbox_width_px=min_bbox_width_px,
            min_bbox_height_px=min_bbox_height_px,
            min_bbox_margin_px=min_bbox_margin_px,
        )
        self.center_stride = int(center_stride)
        if self.center_stride <= 0:
            raise ValueError("center_stride must be > 0")

        payload = json.loads((self.data_dir / "split.json").read_text(encoding="utf-8"))
        seqs = payload.get(self.split)
        if not isinstance(seqs, list):
            raise ValueError(f"split.json has no list for split={self.split}")
        self.sequences: list[str] = list(seqs)[: int(max_sequences)] if max_sequences is not None else list(seqs)

        self._keys = required_payload_keys(input_config, **self.filters)
        vms: list[np.ndarray] = []
        self.seq_lengths: list[int] = []
        self.seq_num_persons: list[int] = []
        for seq in self.sequences:
            with np.load(self._seq_path(seq), allow_pickle=True) as npz:
                vm = compute_valid_mask_used({k: npz[k] for k in self._mask_keys() if k in npz.files}, **self.filters)
            vms.append(vm)
            self.seq_num_persons.append(int(vm.shape[0]))
            self.seq_lengths.append(int(vm.shape[1]))
        index = build_center_index(vms)
        self.full_support_only = bool(full_support_only)
        # Retained/excluded inventory (condition-independent; reported per fold+split).
        h = self.window_size // 2
        n_valid = int(index.shape[0])
        n_edge = 0
        n_full = 0
        if n_valid:
            T_of_row = np.asarray(self.seq_lengths, dtype=np.int64)[index[:, 0]]
            edge = (index[:, 2] < h) | (index[:, 2] > T_of_row - 1 - h)
            n_edge = int(edge.sum())
            mask = np.zeros(n_valid, dtype=bool)
            for sid, vm in enumerate(vms):  # vectorised per sequence; preserves index order
                rows = np.flatnonzero(index[:, 0] == sid)
                if rows.size:
                    keep = full_support_keep(vm, self.window_size)
                    mask[rows] = keep[index[rows, 1], index[rows, 2]]
            n_full = int(mask.sum())
            if self.full_support_only:
                # Option-1 protocol: keep only centres whose whole neighbour window
                # is in bounds and valid -> identical effective input mask in A/B.
                index = index[mask]
        self.inventory = {
            "split": self.split,
            "full_support_only": self.full_support_only,
            "valid_centres": n_valid,
            "full_support_centres": n_full,
            "excluded_edge": n_edge if self.full_support_only else 0,
            "excluded_invalid_neighbour": (n_valid - n_full - n_edge) if self.full_support_only else 0,
            "retained_before_stride": int(index.shape[0]),
            "retained_frac": (int(index.shape[0]) / n_valid) if n_valid else None,
            "center_stride": self.center_stride,
        }
        if self.center_stride > 1:
            # Deterministic, condition-independent thinning (evaluation-time option only).
            index = index[index[:, 2] % self.center_stride == 0]
        self.index = index
        self.inventory["retained_after_stride"] = int(index.shape[0])
        self._cache_sid: Optional[int] = None
        self._cache: Optional[Dict[str, np.ndarray]] = None

    def _mask_keys(self) -> set[str]:
        return {"valid_mask", "valid_joints", "Y_2d_gt", "image_size", "boxes_xyxy"}

    def _seq_path(self, seq: str) -> Path:
        return self.data_dir / self.split / f"{seq}.npz"

    def _load(self, sid: int) -> Dict[str, np.ndarray]:
        seq = self.sequences[sid]
        with np.load(self._seq_path(seq), allow_pickle=True) as npz:
            missing = sorted(k for k in self._keys if k not in npz.files)
            if missing:
                raise KeyError(f"seq={seq} split={self.split} missing keys {missing}")
            out = {k: np.asarray(npz[k]) for k in sorted(self._keys)}
        if self.requires_root_init:
            ri = load_root_init_sequence(self.root_init_dir, self.split, seq)
            if ri.shape != out["Y_root_cam_gt"].shape:
                raise ValueError(f"root_init shape mismatch for {seq}: {ri.shape} vs {out['Y_root_cam_gt'].shape}")
            out["root_init_norm"] = ri
        out["valid_mask_used"] = compute_valid_mask_used(out, **self.filters)
        return out

    def payload(self, sid: int) -> Dict[str, np.ndarray]:
        if self._cache_sid != int(sid) or self._cache is None:
            self._cache = self._load(int(sid))
            self._cache_sid = int(sid)
        return self._cache

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sid, pid, t = (int(v) for v in self.index[int(idx)])
        pl = self.payload(sid)
        s = build_window_inputs(
            pl,
            valid_mask_used=pl["valid_mask_used"],
            person_idx=pid,
            center=t,
            window_size=self.window_size,
            condition=self.condition,
            input_config=self.input_config,
            requires_root_init=self.requires_root_init,
        )
        sample: Dict[str, Any] = {
            "x": torch.from_numpy(s["x"]),
            "root_gt": torch.from_numpy(s["root_gt"]),
            "valid_center": torch.tensor(s["valid_center"], dtype=torch.bool),
            "seq_id": sid,
            "person_idx": pid,
            "frame_idx": t,
        }
        if self.requires_root_init:
            sample["root_init_norm"] = torch.from_numpy(s["root_init_norm"])
        return sample


@dataclass
class CenterPhaseBatchSampler(Sampler[List[int]]):
    """Sequence-grouped batches over a per-epoch phase subset of centre frames.

    Each epoch keeps the centres with ``frame % stride == phase(epoch)``; the
    phase is drawn from ``seed`` and ``epoch`` only. With stride 8 the number of
    windows per epoch matches the historical stride-8 window count, while all
    centre frames are visited across epochs. Given the same seed and the same
    (condition-independent) centre index, A and B receive identical batches in
    identical order.
    """

    seq_ids: Sequence[int] | np.ndarray
    frames: Sequence[int] | np.ndarray
    batch_size: int
    stride: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.stride <= 0:
            raise ValueError("batch_size and stride must be > 0")
        self._seq = np.asarray(self.seq_ids, dtype=np.int64).reshape(-1)
        self._frames = np.asarray(self.frames, dtype=np.int64).reshape(-1)
        if self._seq.shape != self._frames.shape:
            raise ValueError("seq_ids and frames must have the same length")
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(int(self.seed) ^ (self._epoch * 1000003))

    def phase(self) -> int:
        return int(self._rng().integers(0, self.stride))

    def _selected(self) -> np.ndarray:
        return np.flatnonzero(self._frames % self.stride == self.phase())

    def __len__(self) -> int:
        sel = self._selected()
        n = 0
        for s in np.unique(self._seq[sel]):
            k = int((self._seq[sel] == s).sum())
            n += (k + self.batch_size - 1) // self.batch_size
        return int(n)

    def __iter__(self) -> Iterator[List[int]]:
        rng = self._rng()
        phase = int(rng.integers(0, self.stride))  # same draw as phase()
        sel = np.flatnonzero(self._frames % self.stride == phase)
        groups = [sel[self._seq[sel] == s] for s in np.unique(self._seq[sel])]
        order = np.arange(len(groups))
        rng.shuffle(order)
        batches: list[list[int]] = []
        for gi in order:
            g = groups[int(gi)].copy()
            rng.shuffle(g)
            for start in range(0, g.size, self.batch_size):
                batches.append(g[start : start + self.batch_size].tolist())
        rng.shuffle(batches)
        return iter(batches)


def collate_center(batch: list[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "x": torch.stack([b["x"] for b in batch]),
        "root_gt": torch.stack([b["root_gt"] for b in batch]),
        "valid_center": torch.stack([b["valid_center"] for b in batch]),
        "seq_id": torch.tensor([b["seq_id"] for b in batch], dtype=torch.int64),
        "person_idx": torch.tensor([b["person_idx"] for b in batch], dtype=torch.int64),
        "frame_idx": torch.tensor([b["frame_idx"] for b in batch], dtype=torch.int64),
    }
    if "root_init_norm" in batch[0]:
        out["root_init_norm"] = torch.stack([b["root_init_norm"] for b in batch])
    return out
