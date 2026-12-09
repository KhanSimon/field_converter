"""Physical root/motion objectives with explicit units and discontinuity masks."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F

from field_converter.geometry.projection import project_cam_to_image
from field_converter.utils.normalization import TorchNormalizationStats


@dataclass(frozen=True)
class LossConfig:
    position: str = "normalized"
    beta_m: float = 0.10
    position_scale_m: float = 0.10
    velocity: float = 0.0
    velocity_beta_m_s: float = 1.0
    velocity_scale_m_s: float = 1.0
    acceleration: float = 0.0
    acceleration_beta_m_s2: float = 10.0
    acceleration_scale_m_s2: float = 10.0
    consistency: float = 0.0
    central_frames: int = 0
    edge_weight: float = 0.1
    cam3d: float = 0.0
    reprojection: float = 0.0
    reprojection_scale_px: float = 1000.0
    max_gap_s: float = 0.25

    def __post_init__(self) -> None:
        if self.position not in {"normalized", "physical"}:
            raise ValueError("position must be normalized or physical")
        positive = ("beta_m", "position_scale_m", "velocity_beta_m_s", "velocity_scale_m_s",
                    "acceleration_beta_m_s2", "acceleration_scale_m_s2", "reprojection_scale_px", "max_gap_s")
        for name in positive:
            value = float(getattr(self, name))
            if not torch.isfinite(torch.tensor(value)) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("velocity", "acceleration", "consistency", "cam3d", "reprojection", "edge_weight"):
            value = float(getattr(self, name))
            if not torch.isfinite(torch.tensor(value)) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.central_frames < 0 or int(self.central_frames) != self.central_frames:
            raise ValueError("central_frames must be a nonnegative integer")
        if self.central_frames and self.edge_weight <= 0:
            raise ValueError("central supervision must retain positive weight for edge frames")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "LossConfig":
        accepted = {f.name for f in fields(cls)}
        unknown = set(values) - accepted
        if unknown:
            raise ValueError(f"Unknown campaign loss settings: {sorted(unknown)}")
        return cls(**values)


def central_weights(length: int, config: LossConfig, reference: torch.Tensor) -> torch.Tensor:
    weights = reference.new_ones(length)
    if config.central_frames and config.central_frames < length:
        weights.fill_(config.edge_weight)
        start = (length - config.central_frames) // 2
        weights[start:start + config.central_frames] = 1
    return weights


def _zero(reference: torch.Tensor) -> torch.Tensor:
    # Empty selections must still permit backward on an all-invalid batch.
    return reference.reshape(-1)[:0].sum()


def _mean(values: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return _zero(reference)
    selected_weights = torch.broadcast_to(weights, mask.shape)[mask]
    return (values[mask] * selected_weights).sum() / selected_weights.sum().clamp_min(torch.finfo(values.dtype).eps)


def _huber_norm(error: torch.Tensor, beta: float) -> torch.Tensor:
    distance = torch.linalg.vector_norm(error, dim=-1)
    return torch.where(distance < beta, 0.5 * distance.square() / beta, distance - 0.5 * beta)


def root_world(root_norm: torch.Tensor, batch: dict[str, Any], stats: TorchNormalizationStats) -> torch.Tensor:
    camera = stats.denorm_root(root_norm)
    return torch.einsum("btj,btjk->btk", camera - batch["t"], batch["R"])


def supervised_motion_losses(pred: torch.Tensor, gt: torch.Tensor, batch: dict[str, Any],
                             config: LossConfig, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World m/s and m/s²; adjacent observations only, reset at the right frame."""
    zero = _zero(pred)
    if pred.shape[1] < 2:
        return zero, zero
    times = batch["timestamps_s"]
    dt64 = times[:, 1:] - times[:, :-1]
    frames = batch["frame_indices"]
    valid = batch["valid_mask"].bool() & torch.isfinite(gt).all(-1) & torch.isfinite(pred).all(-1)
    pair = valid[:, 1:] & valid[:, :-1] & (frames[:, 1:] == frames[:, :-1] + 1)
    pair &= (frames[:, :-1] >= 0) & ~batch["reset_mask"][:, 1:].bool()
    pair &= torch.isfinite(dt64) & (dt64 > 0) & (dt64 <= config.max_gap_s + 1e-12)
    dt = torch.where(pair, dt64, torch.ones_like(dt64)).to(pred.dtype)
    safe_gt = torch.nan_to_num(gt)
    safe_pred = torch.nan_to_num(pred)
    velocity_pred = (safe_pred[:, 1:] - safe_pred[:, :-1]) / dt[..., None]
    velocity_gt = (safe_gt[:, 1:] - safe_gt[:, :-1]) / dt[..., None]
    vel_values = _huber_norm(velocity_pred - velocity_gt, config.velocity_beta_m_s) / config.velocity_scale_m_s
    vel_weights = (weights[1:] + weights[:-1]) / 2
    velocity = _mean(vel_values, pair, vel_weights, pred)
    if pred.shape[1] < 3:
        return velocity, zero
    triple = pair[:, 1:] & pair[:, :-1]
    interval = (dt[:, 1:] + dt[:, :-1]) / 2
    acceleration_pred = (velocity_pred[:, 1:] - velocity_pred[:, :-1]) / interval[..., None]
    acceleration_gt = (velocity_gt[:, 1:] - velocity_gt[:, :-1]) / interval[..., None]
    acc_values = _huber_norm(acceleration_pred - acceleration_gt, config.acceleration_beta_m_s2) / config.acceleration_scale_m_s2
    acc_weights = (weights[:-2] + weights[1:-1] + weights[2:]) / 3
    return velocity, _mean(acc_values, triple, acc_weights, pred)


def overlap_consistency(pred: torch.Tensor, partner: torch.Tensor, batch: dict[str, Any],
                        config: LossConfig) -> torch.Tensor:
    """Compare predictions for matching global frame IDs, excluding self pairs."""
    same = batch["frame_indices"][:, :, None] == batch["pair_frame_indices"][:, None, :]
    same &= batch["valid_mask"][:, :, None].bool() & batch["pair_valid_mask"][:, None, :].bool()
    same &= (batch["frame_indices"][:, :, None] >= 0)
    same &= batch["pair_is_distinct"][:, None, None].bool()
    same &= torch.isfinite(pred).all(-1)[:, :, None] & torch.isfinite(partner).all(-1)[:, None, :]
    if not bool(same.any()):
        return _zero(pred) + _zero(partner)
    indices = same.nonzero(as_tuple=True)
    difference = pred[indices[0], indices[1]] - partner[indices[0], indices[2]]
    return _huber_norm(difference, config.beta_m).mean() / config.position_scale_m


def campaign_loss(root_pred: torch.Tensor, batch: dict[str, Any], stats: TorchNormalizationStats,
                  config: LossConfig, paired_pred: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    gt = batch["root_gt"].to(root_pred.dtype)
    mask = batch["valid_mask"].bool() & torch.isfinite(gt).all(-1) & torch.isfinite(root_pred).all(-1)
    weights = central_weights(root_pred.shape[1], config, root_pred)
    safe_gt = torch.nan_to_num(gt)
    if config.position == "normalized":
        values = F.smooth_l1_loss(root_pred, safe_gt, reduction="none").mean(-1)
    else:
        values = _huber_norm(stats.denorm_root(root_pred) - stats.denorm_root(safe_gt), config.beta_m) / config.position_scale_m
    result = {"position": _mean(values, mask, weights, root_pred)}
    zero = _zero(root_pred)
    result.update(velocity=zero, acceleration=zero, consistency=zero, cam3d=zero, reprojection=zero)
    if config.velocity or config.acceleration:
        # Preserve nonfinite labels until the motion mask is computed.
        result["velocity"], result["acceleration"] = supervised_motion_losses(
            root_world(root_pred, batch, stats), root_world(gt, batch, stats), batch, config, weights)
    if config.consistency:
        if paired_pred is None or "pair_frame_indices" not in batch:
            raise ValueError("Consistency loss requires paired windows and paired predictions")
        result["consistency"] = overlap_consistency(stats.denorm_root(root_pred), stats.denorm_root(paired_pred), batch, config)
    if config.cam3d or config.reprojection:
        joints = stats.denorm_sam3d_rel(batch["x3d_sam_norm"]) + stats.denorm_root(root_pred).unsqueeze(-2)
        joint_mask = batch["valid_joints"].bool() & mask[..., None] & torch.isfinite(joints).all(-1)
        if config.cam3d:
            target = batch["Y_cam_gt"]
            valid = joint_mask & torch.isfinite(target).all(-1)
            if bool(valid.any()):
                result["cam3d"] = _huber_norm(joints[valid] - target[valid], config.beta_m).mean() / config.position_scale_m
        if config.reprojection:
            target = batch["Y_2d_gt"]
            valid = joint_mask & torch.isfinite(target).all(-1) & (joints[..., 2] > 1e-5)
            valid &= torch.isfinite(batch["K"]).all(dim=(-1, -2))[..., None]
            valid &= torch.isfinite(batch["k"]).all(dim=-1)[..., None]
            if bool(valid.any()):
                # Select before dividing: projecting invalid negative-depth joints
                # can overflow and produce NaN gradients even after output masking.
                indices = valid.nonzero(as_tuple=True)
                uv = project_cam_to_image(joints[valid][:, None], K=batch["K"][indices[0], indices[1]],
                                          k=batch["k"][indices[0], indices[1]])[:, 0]
                finite = torch.isfinite(uv).all(-1)
                # A fixed declared pixel scale avoids coupling input features to GT.
                if bool(finite.any()):
                    result["reprojection"] = F.smooth_l1_loss(uv[finite] / config.reprojection_scale_px,
                                                              target[valid][finite] / config.reprojection_scale_px)
    result["total"] = result["position"] + sum(getattr(config, key) * result[key] for key in
                                                ("velocity", "acceleration", "consistency", "cam3d", "reprojection"))
    return result
