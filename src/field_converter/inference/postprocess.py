"""Filter the roots of a saved inference bundle in world space.

The relative camera-space pose is copied from the input. Raw model roots are
always the starting point, so changing a filter never stacks two smoothers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np

from field_converter.data_preparation.features_creation import FeatureCreator
from field_converter.data_preparation.normalize import NormalizationStats
from field_converter.inference.pipeline import (
    InferenceResult, _cam_points_to_world, _finite_vector_stats,
    _proxy_reprojection_stats, _write_csv,
)
from field_converter.postprocessing import SmoothingConfig, smooth_root_world
from field_converter.postprocessing.timeline import sequence_resets, sequence_timestamps


def _json_value(payload: Mapping[str, np.ndarray], key: str) -> dict[str, Any]:
    if key not in payload:
        return {}
    value = json.loads(str(np.asarray(payload[key]).item()))
    if not isinstance(value, dict):
        raise ValueError(f"{key} must contain a JSON object")
    return value


def _normalization(payload: Mapping[str, np.ndarray], stats_path: Path | str | None,
                   ) -> tuple[np.ndarray, np.ndarray, str]:
    mean_key, std_key = "root_normalization_mean_m", "root_normalization_std_m"
    if mean_key in payload and std_key in payload:
        mean, std = np.asarray(payload[mean_key], dtype=np.float64), np.asarray(payload[std_key], dtype=np.float64)
        source = "embedded"
    elif stats_path is not None:
        stats = NormalizationStats.load(Path(stats_path))
        mean, std = np.asarray(stats.mean_root, dtype=np.float64), np.asarray(stats.std_root, dtype=np.float64)
        source = str(Path(stats_path).resolve())
    else:
        raise ValueError("This older prediction file has no embedded root normalization statistics; "
                         "supply --normalization-stats normalization_stats.npz from its training run")
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Root normalization mean/std must be finite (3,) vectors with positive std")
    return mean, std, source


def _camera_root(payload: Mapping[str, np.ndarray], mean: np.ndarray, std: np.ndarray,
                 R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Current root, paired with the saved joints when recovering their pose."""
    if "root_pred_m" in payload:
        return np.asarray(payload["root_pred_m"], dtype=np.float64)
    if "root_pred_norm" in payload:
        return np.asarray(payload["root_pred_norm"], dtype=np.float64) * std + mean
    if "root_world_pred_m" in payload:
        return np.einsum("ntw,tcw->ntc", payload["root_world_pred_m"], R) + t[None]
    raise ValueError("Input must contain root_pred_m, root_pred_norm or root_world_pred_m")


def _raw_roots(payload: Mapping[str, np.ndarray], mean: np.ndarray, std: np.ndarray,
               R: np.ndarray, t: np.ndarray,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    for key in ("root_world_raw_m", "root_raw_m", "root_raw_norm", "root_world_pred_m", "root_pred_m", "root_pred_norm"):
        if key not in payload:
            continue
        value = np.asarray(payload[key], dtype=np.float64)
        if "world" in key:
            world = value.copy()
            cam = np.einsum("ntw,tcw->ntc", world, R) + t[None]
            norm = (cam - mean) / std
        elif "norm" in key:
            norm = value.copy()
            cam = norm * std + mean
            world = _cam_points_to_world(cam, R, t)
        else:
            cam = value.copy()
            norm = (cam - mean) / std
            world = _cam_points_to_world(cam, R, t)
        # Keep saved counterparts exactly. Inference exports all three from
        # the same fused prediction, before smoothing. Legacy files without
        # raw arrays contain that prediction under the root_pred_* names.
        # Reconstructing it through float32 rotations would change low bits
        # and prevent exact restoration with the identity filter.
        if key.startswith("root_world_raw") or key.startswith("root_raw"):
            cam = np.asarray(payload.get("root_raw_m", cam), dtype=np.float64).copy()
            norm = np.asarray(payload.get("root_raw_norm", norm), dtype=np.float64).copy()
        else:
            cam = np.asarray(payload.get("root_pred_m", cam), dtype=np.float64).copy()
            norm = np.asarray(payload.get("root_pred_norm", norm), dtype=np.float64).copy()
        return world, cam, norm, key
    raise ValueError("Input contains no predicted roots")


def _require_shape(value: np.ndarray, shape: tuple[int, ...], name: str) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")


def postprocess_saved_inference(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    smoothing: SmoothingConfig | None = None,
    normalization_stats: Path | str | None = None,
    save_csv: bool = True,
    overwrite: bool = False,
) -> InferenceResult:
    """Write a new coherent prediction bundle, preserving the source NPZ.

    ``output_dir`` is the sequence directory itself, without an extra run or
    sequence component. Embedded statistics take precedence; the stats path is
    a required fallback for old NPZs. Nonidentity filters need real timestamps.
    """
    source = Path(input_path).resolve()
    destination = Path(output_dir)
    predictions_path = destination / "predictions.npz"
    summary_path = destination / "summary.json"
    csv_path = destination / "root_predictions.csv" if save_csv else None
    artifact_paths = [predictions_path, summary_path, destination / "root_predictions.csv"]
    if any(source == path.resolve() for path in artifact_paths):
        raise ValueError("Input and output predictions must be different paths; the source is preserved")
    existing = [path for path in artifact_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output already exists: {existing[0]}; choose another directory or pass --overwrite")

    with np.load(source, allow_pickle=True) as archive:
        payload = {name: np.asarray(archive[name]).copy() for name in archive.files}
    required = {"valid_mask", "joints_pred_cam_m", "R", "t", "K", "k"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Input is not an inference prediction file; missing arrays: {sorted(missing)}")
    valid = np.asarray(payload["valid_mask"], dtype=bool)
    if valid.ndim != 2:
        raise ValueError("valid_mask must have shape (N,T)")
    persons, frames = valid.shape
    R, t = np.asarray(payload["R"], dtype=np.float64), np.asarray(payload["t"], dtype=np.float64)
    K, k = np.asarray(payload["K"], dtype=np.float64), np.asarray(payload["k"], dtype=np.float64)
    _require_shape(R, (frames, 3, 3), "R")
    _require_shape(t, (frames, 3), "t")
    _require_shape(K, (frames, 3, 3), "K")
    if k.ndim != 2 or k.shape[0] != frames or k.shape[1] < 2:
        raise ValueError("k must have shape (T,2) or more distortion coefficients")
    mean, std, normalization_source = _normalization(payload, normalization_stats)
    current_cam = _camera_root(payload, mean, std, R, t)
    raw_world, raw_cam, raw_norm, raw_key = _raw_roots(payload, mean, std, R, t)
    for name, array in (("current camera root", current_cam), ("raw world root", raw_world),
                        ("raw camera root", raw_cam), ("raw normalized root", raw_norm)):
        _require_shape(array, (persons, frames, 3), name)
    if not np.isfinite(raw_world[valid]).all() or not np.isfinite(current_cam[valid]).all():
        raise ValueError("Every valid root must be finite; invalid roots must be marked in valid_mask")
    joints = np.asarray(payload["joints_pred_cam_m"], dtype=np.float64)
    if joints.ndim != 4 or joints.shape[:2] != valid.shape or joints.shape[-1] != 3:
        raise ValueError("joints_pred_cam_m must have shape (N,T,J,3)")
    # This subtraction intentionally uses the current (possibly already
    # filtered) root, not the raw model root stored alongside it.
    relative_pose = joints - current_cam[..., None, :]
    config = smoothing or SmoothingConfig()
    timestamps = (sequence_timestamps(payload, frames) if config.family != "identity"
                  else np.asarray(payload.get("timestamps_s", np.full(frames, np.nan)), dtype=np.float64))
    _require_shape(timestamps, (frames,), "timestamps_s")
    resets = np.stack([sequence_resets(payload, person, frames) for person in range(persons)])
    final_world = raw_world.copy()
    for person in range(persons):
        final_world[person] = smooth_root_world(raw_world[person], timestamps, config,
                                               valid_mask=valid[person], reset_mask=resets[person])
    if config.family == "identity":
        final_cam, final_norm = raw_cam.copy(), raw_norm.copy()
    else:
        final_cam = np.einsum("ntw,tcw->ntc", final_world, R) + t[None]
        final_norm = (final_cam - mean) / std
    for array in (final_world, final_cam, final_norm):
        array[~valid] = np.nan
    # Derive every exported quantity from the same stored-precision roots.
    final_world = final_world.astype(np.float32)
    final_cam = final_cam.astype(np.float32)
    final_norm = (raw_norm.astype(np.float32) if config.family == "identity" else
                  ((final_cam.astype(np.float64) - mean) / std).astype(np.float32))
    final_norm[~valid] = np.nan
    R_source = np.asarray(payload.get("R_source", R), dtype=np.float64)
    t_source = np.asarray(payload.get("t_source", t), dtype=np.float64)
    _require_shape(R_source, (frames, 3, 3), "R_source")
    _require_shape(t_source, (frames, 3), "t_source")
    final_source_world = _cam_points_to_world(final_cam, R_source, t_source)
    # Projection uses precisely the camera joints that will be exported. This
    # also avoids precision-dependent projection differences near the camera.
    final_joints_cam = (relative_pose + final_cam[..., None, :]).astype(np.float32)
    final_joints_cam[~valid] = np.nan
    final_joints_world = _cam_points_to_world(final_joints_cam, R, t)
    final_joints_source_world = _cam_points_to_world(final_joints_cam, R_source, t_source)
    projected, projected_valid = FeatureCreator.project_camera_to_image(final_joints_cam, K, k)
    projected_valid &= valid[..., None]
    projected[~valid] = np.nan
    root_init_cam = np.asarray(payload.get("root_init_cam_m", np.full(raw_cam.shape, np.nan)), dtype=np.float64)
    if "root_init_cam_m" not in payload and "root_init_norm" in payload:
        root_init_cam = np.asarray(payload["root_init_norm"], dtype=np.float64) * std + mean
    _require_shape(root_init_cam, raw_cam.shape, "root_init_cam_m")

    meta = _json_value(payload, "meta_json")
    summary = dict(meta.get("summary", {}))
    sequence = str(summary.get("sequence", source.parent.name))
    source_smoothing = _json_value(payload, "smoothing_json")
    summary.update(sequence=sequence, num_persons=persons, num_frames=frames,
                   num_predicted_positions=int(valid.sum()), smoothing=config.to_dict(),
                   smoothing_displacement_world=_finite_vector_stats(final_world - raw_world, valid),
                   postprocessing={"source_predictions": str(source), "starting_root_array": raw_key,
                                   "normalization_statistics": normalization_source,
                                   "previous_smoothing": source_smoothing,
                                   "model_forward_performed": False})
    if "root_init_cam_m" in payload or "root_init_norm" in payload:
        summary["delta_correction_camera"] = _finite_vector_stats(final_cam - root_init_cam, valid)
        summary["delta_correction_camera_raw"] = _finite_vector_stats(raw_cam - root_init_cam, valid)
        payload["root_delta_final_cam_m"] = (final_cam - root_init_cam).astype(np.float32)
        payload["root_delta_final_norm"] = ((final_cam - root_init_cam) / std).astype(np.float32)
    else:
        summary["delta_correction_camera"] = {"mean_m": None, "median_m": None, "p95_m": None}
        summary["delta_correction_camera_raw"] = dict(summary["delta_correction_camera"])
    if "observed_sam2d_pixels" in payload and "valid_joints" in payload:
        observed = np.asarray(payload["observed_sam2d_pixels"], dtype=np.float64)
        valid_joints = np.asarray(payload["valid_joints"], dtype=bool)
        _require_shape(observed, projected.shape, "observed_sam2d_pixels")
        _require_shape(valid_joints, projected_valid.shape, "valid_joints")
        raw_joints_cam = (relative_pose + raw_cam[..., None, :]).astype(np.float32)
        raw_projected, raw_projected_valid = FeatureCreator.project_camera_to_image(raw_joints_cam, K, k)
        summary["proxy_reprojection_to_observed_sam2d"] = {
            "available": True, **_proxy_reprojection_stats(projected, observed, valid_joints & projected_valid, valid)}
        summary["proxy_reprojection_to_observed_sam2d_raw"] = {
            "available": True, **_proxy_reprojection_stats(raw_projected, observed, valid_joints & raw_projected_valid, valid)}
    else:
        unavailable = {"available": False, "mean_px": None, "median_px": None, "p95_px": None, "count": 0,
                       "reason": "Input lacks observed_sam2d_pixels or valid_joints; old proxy metrics are not reused"}
        summary["proxy_reprojection_to_observed_sam2d"] = unavailable
        summary["proxy_reprojection_to_observed_sam2d_raw"] = dict(unavailable)
    summary["metrics_note"] = "No GT is available. Reprojection, when available, is only a proxy against observed SAM2D."
    if np.isfinite(timestamps).all():
        from field_converter.inference.diagnostics import smoothing_diagnostics

        summary["smoothing_diagnostics"] = smoothing_diagnostics(
            raw_world, final_world, timestamps, valid_mask=valid, reset_masks=resets)
    else:
        summary["smoothing_diagnostics"] = {"available": False, "reason": "Real timestamps are unavailable"}
    meta["summary"] = summary
    meta["root_delta_pred_semantics"] = "Raw fused model correction, before any root smoothing"
    meta["root_delta_final_semantics"] = "Final root minus root_init; includes the selected world-space smoothing"
    payload.update(
        root_world_raw_m=raw_world.astype(np.float32), root_raw_m=raw_cam.astype(np.float32),
        root_raw_norm=raw_norm.astype(np.float32), root_pred_norm=final_norm.astype(np.float32),
        root_pred_m=final_cam.astype(np.float32), root_world_pred_m=final_world.astype(np.float32),
        root_source_world_pred_m=final_source_world.astype(np.float32),
        joints_pred_cam_m=final_joints_cam.astype(np.float32), joints_pred_world_m=final_joints_world.astype(np.float32),
        joints_pred_source_world_m=final_joints_source_world.astype(np.float32),
        joints_pred_2d=projected.astype(np.float32), valid_projected_joints=projected_valid,
        root_normalization_mean_m=mean.astype(np.float64), root_normalization_std_m=std.astype(np.float64),
        smoothing_json=np.asarray(json.dumps(config.to_dict())), meta_json=np.asarray(json.dumps(meta)),
        timestamps_s=timestamps,
    )
    destination.mkdir(parents=True, exist_ok=True)
    # Build all files first, so an invalid input/filter cannot leave a partial
    # bundle or damage an existing destination accepted with --overwrite.
    with tempfile.TemporaryDirectory(prefix=".postprocess-", dir=destination) as temp:
        staging = Path(temp)
        np.savez_compressed(staging / "predictions.npz", **payload)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if save_csv:
            _write_csv(staging / "root_predictions.csv", sequence=sequence,
                       frame_numbers=np.asarray(payload.get("frame_numbers", np.arange(frames))),
                       source_frame_positions=np.asarray(payload.get("source_frame_positions", np.arange(frames))),
                       timestamps_s=timestamps, valid_mask=valid,
                       coverage=np.asarray(payload.get("overlap_count", valid.astype(np.int32))),
                       root_pred_norm=final_norm, root_pred_cam=final_cam, root_pred_world=final_world,
                       root_init_cam=root_init_cam)
        for name in ("predictions.npz", "summary.json") + (("root_predictions.csv",) if save_csv else ()):
            (staging / name).replace(destination / name)
        if overwrite and not save_csv:
            (destination / "root_predictions.csv").unlink(missing_ok=True)
    return InferenceResult(sequence=sequence, predictions_path=predictions_path, csv_path=csv_path,
                           summary_path=summary_path, summary=summary)


def main(argv: list[str] | None = None) -> None:
    from field_converter.inference.settings import load_smoothing_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Saved inference predictions.npz")
    parser.add_argument("--output-dir", required=True, type=Path, help="New sequence directory")
    parser.add_argument("--smoothing-config", required=True, help="Smoothing JSON or YAML file")
    parser.add_argument("--normalization-stats", type=Path, help="Fallback statistics from the same training run for old NPZs")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output bundle (never the input NPZ)")
    args = parser.parse_args(argv)
    try:
        result = postprocess_saved_inference(args.input, args.output_dir,
                                            smoothing=load_smoothing_config(args.smoothing_config),
                                            normalization_stats=args.normalization_stats,
                                            save_csv=not args.no_csv, overwrite=args.overwrite)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"Predictions: {result.predictions_path}\nSummary: {result.summary_path}")


if __name__ == "__main__":
    main()
