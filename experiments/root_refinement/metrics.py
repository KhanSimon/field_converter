from __future__ import annotations

import numpy as np

from .common import cam_to_world, world_to_cam
from .methods import project


def evaluate_sequence(obs, labels, person, frame, prediction, historical_gt):
    """Historical root convention; no alignment that removes translation error."""
    relative = obs.relative_cam[person, frame]
    R, t = obs.R[frame], obs.t[frame]
    sam_world = np.einsum("njc,ncw->njw", relative, R)
    gt_relative = labels["relative_cam"][person, frame]
    gt_rel_world = np.einsum("njc,ncw->njw", gt_relative, R)
    gt_camera = labels["root_cam"][person, frame]
    np.testing.assert_allclose(cam_to_world(gt_camera, R, t), historical_gt, atol=1e-10, rtol=0)
    good = np.isfinite(prediction).all(-1)
    joint_mask = labels["joint_mask"][person, frame] & good[:, None]
    joint_mask &= np.isfinite(sam_world).all(-1) & np.isfinite(gt_rel_world).all(-1)
    delta = prediction-historical_gt
    pose_error = sam_world-gt_rel_world
    joint_error = pose_error+delta[:, None]
    # Subtract actual mid-hips from reconstructed joints to verify the Local
    # MPJPE invariant rather than reporting a copied constant.
    joints = sam_world+prediction[:, None]
    gt_joints = gt_rel_world+historical_gt[:, None]
    local_pred = joints-joints[:, [9, 12]].mean(1)[:, None]
    local_gt = gt_joints-gt_joints[:, [9, 12]].mean(1)[:, None]
    local_errors = np.linalg.norm(local_pred-local_gt, axis=-1)
    expected_local = np.linalg.norm(pose_error-pose_error[:, [9, 12]].mean(1)[:, None], axis=-1)
    np.testing.assert_allclose(local_errors[joint_mask], expected_local[joint_mask], atol=1e-10, rtol=1e-10)
    local_difference = float(np.max(np.abs(local_errors[joint_mask]-expected_local[joint_mask]))) if joint_mask.any() else 0.
    norms = np.linalg.norm(joint_error, axis=-1)
    root_errors = np.linalg.norm(delta, axis=-1)
    cam_delta = np.einsum("nw,ncw->nc", delta, R)
    root_cam = world_to_cam(prediction, R, t)
    projected = project(relative, root_cam, obs.K[frame], obs.k[frame])
    reproj_gt = np.linalg.norm(projected-labels["points_2d"][person, frame], axis=-1)
    reproj_sam = np.linalg.norm(projected-obs.points_2d[person, frame], axis=-1)
    re_gt_mask = joint_mask & np.isfinite(reproj_gt)
    re_sam_mask = good[:, None] & np.isfinite(reproj_sam)
    result = {"n_expected": len(frame), "n_valid": int(good.sum()), "n_joints": int(joint_mask.sum()),
              "world_sum_m": float(norms[joint_mask].sum()), "local_sum_m": float(local_errors[joint_mask].sum()),
              "reprojection_gt_sum_px": float(reproj_gt[re_gt_mask].sum()), "n_reprojection_gt": int(re_gt_mask.sum()),
              "reprojection_sam_sum_px": float(reproj_sam[re_sam_mask].sum()), "n_reprojection_sam": int(re_sam_mask.sum()),
              "local_invariance_max_m": local_difference,
              "n_velocity": 0, "velocity_sum_m_s": 0., "n_acceleration": 0, "acceleration_sum_m_s2": 0.,
              "n_root_velocity": 0, "root_velocity_sum_m_s": 0., "n_root_acceleration": 0, "root_acceleration_sum_m_s2": 0.}
    order = np.lexsort((frame, person))
    f, p = frame[order], person[order]
    ts = obs.timestamps[f]
    adjacent = (np.diff(f) == 1) & (np.diff(p) == 0) & ~obs.resets[f[1:]]
    adjacent &= (np.diff(ts) > 0) & (np.diff(ts) < .03000001)
    valid_roots = good[order]
    adjacent &= valid_roots[1:] & valid_roots[:-1]
    mask = joint_mask[order]
    err = joint_error[order]
    root_delta = delta[order]
    dt = np.diff(ts)
    # Rows crossing identities have arbitrary timestamp differences; divide only
    # by safe values, and exclude those rows from every temporal statistic.
    safe_dt = np.where(adjacent, dt, 1.)
    v = np.diff(err, axis=0)/safe_dt[:, None, None]
    rv = np.diff(root_delta, axis=0)/safe_dt[:, None]
    gt_velocity = np.diff(historical_gt[order], axis=0)/safe_dt[:, None]
    speed = np.full(len(frame), np.nan)
    speed[order[1:][adjacent]] = np.linalg.norm(gt_velocity[adjacent], axis=-1)
    vmask = mask[1:] & mask[:-1] & adjacent[:, None]
    result.update(n_velocity=int(vmask.sum()), velocity_sum_m_s=float(np.linalg.norm(v, axis=-1)[vmask].sum()),
                  n_root_velocity=int(adjacent.sum()), root_velocity_sum_m_s=float(np.linalg.norm(rv, axis=-1)[adjacent].sum()))
    if len(frame) >= 3:
        aadj = adjacent[1:] & adjacent[:-1]
        adt = np.where(aadj, (dt[1:]+dt[:-1])/2, 1.)
        acceleration = np.diff(v, axis=0)/adt[:, None, None]
        root_acc = np.diff(rv, axis=0)/adt[:, None]
        amask = vmask[1:] & vmask[:-1] & aadj[:, None]
        result.update(n_acceleration=int(amask.sum()), acceleration_sum_m_s2=float(np.linalg.norm(acceleration, axis=-1)[amask].sum()),
                      n_root_acceleration=int(aadj.sum()), root_acceleration_sum_m_s2=float(np.linalg.norm(root_acc, axis=-1)[aadj].sum()))
    def per_observation(values, valid):
        return np.divide(np.where(valid, values, 0).sum(-1), valid.sum(-1),
                         out=np.full(len(values), np.nan), where=valid.sum(-1) > 0)
    arrays = {"root_error_m": root_errors, "world_mpjpe_m": per_observation(norms, joint_mask),
              "local_mpjpe_m": per_observation(local_errors, joint_mask),
              "reprojection_gt_px": per_observation(reproj_gt, re_gt_mask),
              "reprojection_sam_px": per_observation(reproj_sam, re_sam_mask),
              "horizontal_error_m": np.linalg.norm(delta[:, :2], axis=-1), "vertical_error_m": np.abs(delta[:, 2]),
              "camera_error_x_m": np.abs(cam_delta[:, 0]), "camera_error_y_m": np.abs(cam_delta[:, 1]),
              "camera_error_z_m": np.abs(cam_delta[:, 2]), "delta_world_m": delta,
              "valid": good, "gt_depth_m": gt_camera[:, 2], "gt_pelvis_height_m": historical_gt[:, 2],
              "bbox_height_px": obs.boxes[person, frame, 3]-obs.boxes[person, frame, 1], "gt_speed_m_s": speed}
    return result, arrays


def summarize(stats, arrays):
    good = arrays["valid"].astype(bool)
    error = arrays["root_error_m"][good]
    def ratio(a, b):
        return float(stats[a]/stats[b]) if stats[b] else None
    return {"n_expected": stats["n_expected"], "n_valid": stats["n_valid"],
            "coverage": stats["n_valid"]/stats["n_expected"], "root_cm": float(error.mean()*100) if len(error) else None,
            "median_cm": float(np.median(error)*100) if len(error) else None,
            "p90_cm": float(np.quantile(error, .9)*100) if len(error) else None,
            "p95_cm": float(np.quantile(error, .95)*100) if len(error) else None,
            "world_mpjpe_cm": (ratio("world_sum_m", "n_joints") or 0)*100,
            "local_mpjpe_cm": (ratio("local_sum_m", "n_joints") or 0)*100,
            "reprojection_gt_px": ratio("reprojection_gt_sum_px", "n_reprojection_gt"),
            "reprojection_sam_px": ratio("reprojection_sam_sum_px", "n_reprojection_sam"),
            "mpjve_m_s": ratio("velocity_sum_m_s", "n_velocity"), "mpjae_m_s2": ratio("acceleration_sum_m_s2", "n_acceleration"),
            "root_velocity_m_s": ratio("root_velocity_sum_m_s", "n_root_velocity"),
            "root_acceleration_m_s2": ratio("root_acceleration_sum_m_s2", "n_root_acceleration"),
            "horizontal_cm": float(np.mean(arrays["horizontal_error_m"][good])*100),
            "vertical_cm": float(np.mean(arrays["vertical_error_m"][good])*100),
            "camera_x_cm": float(np.mean(arrays["camera_error_x_m"][good])*100),
            "camera_y_cm": float(np.mean(arrays["camera_error_y_m"][good])*100),
            "camera_z_cm": float(np.mean(arrays["camera_error_z_m"][good])*100),
            "local_invariance_max_m": stats["local_invariance_max_m"]}
