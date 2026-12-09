"""Shared Field Converter features, inference, and local RTS for the pilot and FIFA."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from scipy.ndimage import correlate1d
from scipy.spatial.transform import Rotation

from experiments.root_refinement.common import AB, DATA, MLP, cam_to_world, world_to_cam
from experiments.root_refinement.methods import cv_filter
from experiments.temporal_campaign.models import build_campaign_model
from field_converter.inference.preprocessing import prepare_sequence
from field_converter.inference.resampling import build_resampling_plan, resample_rotations
from field_converter.models.root_tcn_refiner import RootTCNRefiner
from field_converter.training.config import InputConfig
from field_converter.training.features import build_frame_features, feature_schema, infer_input_dim
from field_converter.utils.normalization import NormalizationStats

from .common import ROOT

POSE_3D = "skel_3d_sam3dbody_from_bbox_gt"
POSE_2D = "skel_2d_sam3dbody_from_bbox_gt"
FOLDS = ("eng_fra", "fra_mor", "arg_cro")
WINDOW = 41
HALF = WINDOW // 2
PITCH = ROOT / "data/pitch_points.txt"
Q_GRID = (0.003, .01, .03, .1, .3, 1., 3., 10.)
R_VAR = .01
DT = .04


def models_for(fold, seed, device="cpu", *, tcn=True, mlp=True):
    tcn_run = f"control_A_tcn_{fold}_s{seed}"
    mlp_run = f"{fold}_final_mlp_mlp_physical_s{seed}"
    tcn_config = AB / "eval_reports" / tcn_run / "config_used.yaml"
    mlp_config = MLP / "configs" / f"{mlp_run}.yaml"
    cfg_tcn, cfg_mlp = [yaml.safe_load(path.read_text()) for path in (tcn_config, mlp_config)]
    if cfg_tcn["input_config"] != cfg_mlp["input_config"] or cfg_tcn["prediction_mode"] != "delta":
        raise ValueError("Checkpoints must share the residual feature schema")
    schema = InputConfig(**cfg_tcn["input_config"])
    stats_file = DATA / fold / "features_normalized/normalization_stats.npz"
    files = {
        "tcn": AB / "checkpoints" / tcn_run / "best.pt",
        "mlp": MLP / "checkpoints" / mlp_run / "best.pt",
        "stats": stats_file, "tcn_config": tcn_config, "mlp_config": mlp_config,
    }
    models = {}
    if tcn:
        models["tcn"] = RootTCNRefiner(input_dim=infer_input_dim(schema), **cfg_tcn["model"])
    if mlp:
        models["mlp"] = build_campaign_model("mlp", infer_input_dim(schema), cfg_mlp["model"])
    for key, model in models.items():
        state = torch.load(files[key], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.eval().to(device)
    return models, schema, NormalizationStats.load(stats_file), files


def physical_features(physical, stats_file, image_size, *, scratch=None):
    """Use the production feature constructor with explicit physical observations."""
    with TemporaryDirectory(prefix="ek3d_features_", dir=scratch) as root:
        path = Path(root)
        for directory in ("cameras", "boxes", "skel_2d", "skel_3d_relative"):
            (path / directory).mkdir()
        np.savez(path / "cameras/clip.npz", **{key: physical[key] for key in ("K", "R", "t", "k")})
        # The adapter's on-disk contract is (T, P, ...).
        np.save(path / "boxes/clip.npy", physical["box"].swapaxes(0, 1))
        np.save(path / "skel_2d/clip.npy", physical[POSE_2D].swapaxes(0, 1))
        np.save(path / "skel_3d_relative/clip.npy", physical[POSE_3D].swapaxes(0, 1))
        return prepare_sequence(
            input_dir=path, sequence="clip", stats_path=stats_file, pitch_points_path=PITCH,
            image_size=tuple(image_size), world_alignment_mode="none", sam3d_sign=1,
            min_bbox_size_px=10.0, save_intermediate=False,
        )


def strided_timeline(arr, axis):
    """Insert linear midpoints, preserving exact source samples and NaN endpoints."""
    moved = np.moveaxis(arr, axis, 0)
    out = np.empty((2 * len(moved) - 1, *moved.shape[1:]), dtype=moved.dtype)
    out[::2] = moved
    out[1::2] = (moved[:-1] + moved[1:]) / 2
    return np.moveaxis(out, 0, axis)


def to_50hz(physical, valid, resets):
    R = physical["R"]
    T = len(R)
    plan = build_resampling_plan(T, source_fps=25, target_fps=50)
    R50 = resample_rotations(R, plan)
    center = cam_to_world(np.zeros_like(physical["t"]), R, physical["t"])
    center50 = strided_timeline(center, 0)
    translation = -world_to_cam(center50, R50, np.zeros_like(center50))
    translation[::2] = physical["t"]
    # The supported variants use relative Cartesian skeletons, 2D pixels and
    # box edges. MHR rotations/vertices are never synthesised for the dataset.
    keep_mid = valid[:, :-1] & valid[:, 1:] & ~resets[None, 1:]
    result = {"R": R50, "t": translation,
              "K": strided_timeline(physical["K"], 0), "k": strided_timeline(physical["k"], 0)}
    for key in ("box", POSE_2D, POSE_3D):
        result[key] = strided_timeline(physical[key], 1)
        result[key][:, 1::2][~keep_mid] = np.nan
    dense_valid = np.empty((len(valid), 2 * T - 1), dtype=bool)
    dense_valid[:, ::2], dense_valid[:, 1::2] = valid, keep_mid
    dense_resets = np.zeros(2 * T - 1, dtype=bool)
    dense_resets[::2] = resets
    return result, dense_valid, dense_resets


def resampled_features(physical, native, valid, resets, schema, stats_file, size, *, scratch=None):
    dense, allowed, resets50 = to_50hz(physical, valid, resets)
    prep = physical_features(dense, stats_file, size, scratch=scratch)
    rebuilt = prep.normalized
    for field in feature_schema(schema):
        index = (slice(None), slice(None, None, 2)) if field.per_person else slice(None, None, 2)
        rebuilt[field.key][index] = native[field.key]
    rebuilt["valid_joints"][:, 1::2] &= native["valid_joints"][:, :-1] & native["valid_joints"][:, 1:]
    allowed[:, 1::2] &= prep.raw["root_init_valid"][:, 1::2]
    return build_frame_features(rebuilt, schema, valid_mask=allowed), allowed, resets50


def full_support(valid, resets, radius=HALF):
    result = np.zeros_like(valid)
    if valid.shape[1] < 2 * radius + 1:
        return result
    views = np.lib.stride_tricks.sliding_window_view(valid, 2 * radius + 1, axis=1)
    # A reset on the first frame of the window may start its segment.
    changes = np.lib.stride_tricks.sliding_window_view(resets[1:], 2 * radius)
    result[:, radius:-radius] = views.all(axis=-1) & ~changes.any(axis=-1)
    return result


@torch.inference_mode()
def predict_centres(model, x, init_norm, people, frames, *, radius, batch=128):
    output = np.empty((len(frames), 3), dtype=np.float32)
    offsets = np.arange(-radius, radius + 1)
    device = next(model.parameters()).device
    for start in range(0, len(frames), batch):
        part = slice(start, start + batch)
        p, f = people[part], frames[part]
        features = x[p[:, None], f[:, None] + offsets]
        pred = model(torch.from_numpy(np.ascontiguousarray(features)).to(device))
        output[part] = pred[:, radius].cpu().numpy() + init_norm[p, f]
    return output


def camera_resets(R, t, times):
    resets = np.zeros(len(R), dtype=bool)
    delta = Rotation.from_matrix(R[1:] @ np.swapaxes(R[:-1], 1, 2)).magnitude()
    centers = cam_to_world(np.zeros_like(t), R, t)
    resets[1:] = (delta > np.deg2rad(15)) | (np.linalg.norm(np.diff(centers, axis=0), axis=-1) > 8)
    resets[1:] |= ~np.isclose(np.diff(times), DT, atol=.0005, rtol=0)
    return resets


@lru_cache(maxsize=16384)
def rts_weights(length, center, q, dt):
    return cv_filter(np.eye(length), np.arange(length) * dt, q, R_VAR, True)[center]


def rts(positions, resets, q, *, dt=DT, radius=20):
    """Smooth finite runs on a regular grid in world space with explicit bounded support."""
    width = 2 * radius + 1
    out = np.full(np.shape(positions), np.nan, dtype=np.float64)
    for p, trajectory in enumerate(positions):
        ind = np.flatnonzero(np.isfinite(trajectory).all(axis=-1))
        for run in np.split(ind, np.flatnonzero((np.diff(ind) != 1) | resets[ind[1:]]) + 1):
            n = len(run)
            if not n:
                continue
            if n >= width:
                smoothed = correlate1d(trajectory[run], rts_weights(width, radius, q, dt), axis=0, mode="constant")
                edges = [*range(radius), *range(n-radius, n)]
            else:
                smoothed = np.empty((n, 3), dtype=np.float64)
                edges = range(n)
            for i in edges:
                left, right = max(0, i - radius), min(n, i + radius + 1)
                smoothed[i] = rts_weights(right-left, i-left, q, dt) @ trajectory[run[left:right]]
            out[p, run] = smoothed
    return out


def denormalize(root_norm, stats):
    return root_norm * stats.std_root + stats.mean_root
