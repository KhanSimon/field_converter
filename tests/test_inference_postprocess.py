from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from field_converter.data_preparation.features_creation import FeatureCreator
from field_converter.data_preparation.normalize import NormalizationStats
from field_converter.inference.postprocess import main, postprocess_saved_inference
from field_converter.postprocessing import SmoothingConfig, smooth_root_world
from field_converter.postprocessing.timeline import sequence_resets


def _fixture(path: Path, *, embedded_stats: bool = True) -> dict[str, np.ndarray]:
    persons, frames, joints = 2, 81, 3
    timestamps = np.arange(frames) / 50
    theta = .5 * timestamps
    rotations = np.zeros((frames, 3, 3))
    rotations[:, 0, 0] = rotations[:, 2, 2] = np.cos(theta)
    rotations[:, 0, 2] = np.sin(theta)
    rotations[:, 2, 0] = -np.sin(theta)
    rotations[:, 1, 1] = 1
    source_rotation = np.einsum("tij,jk->tik", rotations, np.diag([-1., 1., -1.]))
    translation = np.c_[timestamps, timestamps * 0, timestamps * .2]
    root_world = np.zeros((persons, frames, 3))
    root_world[..., 0] = timestamps + .2 * np.sin(2 * np.pi * 8 * timestamps)
    root_world[..., 1] = np.arange(persons)[:, None]
    root_world[..., 2] = 5 + .3 * np.sin(2 * np.pi * 4 * timestamps)
    root_world[:, 45:, 0] += 3  # Explicit shot/track boundary must be respected.
    valid = np.ones((persons, frames), bool)
    valid[0, 20:22] = False
    root_world[~valid] = np.nan
    cam = np.einsum("ntw,tcw->ntc", root_world, rotations) + translation[None]
    mean, std = np.array([1., 2., 5.]), np.array([2., 3., 4.])
    norm = (cam - mean) / std
    rel = np.random.default_rng(8).normal(size=(persons, frames, joints, 3)) * .1
    rel[1, 30, 2] = np.nan
    joints_cam = rel + cam[..., None, :]
    intrinsics = np.broadcast_to(np.array([[700., 0, 320], [0, 710, 240], [0, 0, 1]]), rotations.shape).copy()
    distortion = np.broadcast_to([.01, -.001], (frames, 2)).copy()
    projected, projected_valid = FeatureCreator.project_camera_to_image(joints_cam, intrinsics, distortion)
    init_cam = cam - np.array([.5, -.2, .1])
    delta_norm = (cam - init_cam) / std
    payload = {
        "valid_mask": valid, "R": rotations.astype(np.float32), "t": translation.astype(np.float32),
        "R_source": source_rotation.astype(np.float32), "t_source": translation.astype(np.float32),
        "K": intrinsics.astype(np.float32), "k": distortion.astype(np.float32),
        "root_pred_m": cam.astype(np.float32), "root_pred_norm": norm.astype(np.float32),
        "root_world_pred_m": root_world.astype(np.float32), "joints_pred_cam_m": joints_cam.astype(np.float32),
        "joints_pred_2d": projected, "valid_projected_joints": projected_valid,
        "root_init_cam_m": init_cam.astype(np.float32), "root_init_norm": ((init_cam - mean) / std).astype(np.float32),
        "root_delta_pred_norm": delta_norm.astype(np.float32), "root_delta_pred_cam_m": (cam - init_cam).astype(np.float32),
        "timestamps_s": timestamps, "frame_numbers": np.arange(frames) + 1000,
        "source_frame_positions": np.arange(frames) * .5, "overlap_count": valid.astype(np.int32) * 10,
        "valid_joints": projected_valid, "observed_sam2d_pixels": projected,
        "track_ids": np.broadcast_to(np.where(np.arange(frames) < 45, 10, 11), (persons, frames)),
        "reset_mask": np.zeros((persons, frames), bool),
        "meta_json": np.asarray(json.dumps({"summary": {"sequence": "sample", "prediction_mode": "delta",
            "proxy_reprojection_to_observed_sam2d": {"mean_px": 12345}}})),
    }
    if embedded_stats:
        payload.update(root_normalization_mean_m=mean, root_normalization_std_m=std)
    np.savez_compressed(path, **payload)
    return payload


def _stats(path: Path) -> Path:
    joints = np.zeros((3, 3))
    NormalizationStats(pelvis_mode="joint8", mean_sam3d_rel=joints, std_sam3d_rel=joints + 1,
                       mean_y_rel=joints, std_y_rel=joints + 1, mean_root=np.array([1., 2., 5.]),
                       std_root=np.array([2., 3., 4.]), mean_ground_intersection=np.zeros(3),
                       std_ground_intersection=np.ones(3), mean_C=np.zeros(3), std_C=np.ones(3),
                       train_sequences=("train",), valid_sequences=("valid",), test_sequences=("test",),
                       seed=123).save(path)
    return path / "normalization_stats.npz"


def _read(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        return {key: archive[key].copy() for key in archive.files}


class SavedInferencePostprocessTests(unittest.TestCase):
    def test_all_coordinates_pose_projection_metrics_and_csv_are_updated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "original.npz"
            original = _fixture(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            config = SmoothingConfig(family="gaussian", sigma_s=.08)
            result = postprocess_saved_inference(source, base / "filtered", smoothing=config)
            saved = _read(result.predictions_path)
            valid = original["valid_mask"]
            times = original["timestamps_s"]
            R, t = original["R"], original["t"]
            expected_world = np.stack([
                smooth_root_world(original["root_world_pred_m"][person], times, config,
                                  valid_mask=valid[person], reset_mask=sequence_resets(original, person, len(times)))
                for person in range(2)])
            np.testing.assert_allclose(saved["root_world_pred_m"], expected_world, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(saved["root_pred_m"], np.einsum("ntw,tcw->ntc", expected_world, R) + t[None], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(saved["root_pred_norm"], (saved["root_pred_m"] - np.array([1, 2, 5])) / [2, 3, 4], atol=2e-7)
            np.testing.assert_allclose(saved["root_source_world_pred_m"],
                                       np.einsum("ntc,tcw->ntw", saved["root_pred_m"] - t[None], saved["R_source"]), atol=2e-6)
            np.testing.assert_allclose(saved["joints_pred_cam_m"] - saved["root_pred_m"][..., None, :],
                                       original["joints_pred_cam_m"] - original["root_pred_m"][..., None, :], atol=1e-6)
            for key, rotation in (("joints_pred_world_m", R), ("joints_pred_source_world_m", saved["R_source"])):
                expected = np.einsum("ntjc,tcw->ntjw", saved["joints_pred_cam_m"] - t[None, :, None], rotation)
                np.testing.assert_allclose(saved[key], expected, rtol=1e-6, atol=2e-6)
            projection, projected_valid = FeatureCreator.project_camera_to_image(saved["joints_pred_cam_m"], saved["K"], saved["k"])
            np.testing.assert_allclose(saved["joints_pred_2d"], projection, rtol=1e-6, atol=1e-4)
            np.testing.assert_array_equal(saved["valid_projected_joints"], projected_valid)
            np.testing.assert_array_equal(saved["root_delta_pred_norm"], original["root_delta_pred_norm"])
            np.testing.assert_array_equal(saved["root_delta_pred_cam_m"], original["root_delta_pred_cam_m"])
            np.testing.assert_allclose(saved["root_delta_final_cam_m"], saved["root_pred_m"] - saved["root_init_cam_m"], atol=3e-7)
            np.testing.assert_allclose(saved["root_delta_final_norm"], saved["root_delta_final_cam_m"] / [2, 3, 4], atol=1e-7)
            np.testing.assert_array_equal(saved["track_ids"], original["track_ids"])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
            self.assertTrue(np.isnan(saved["root_pred_m"][~valid]).all())
            self.assertTrue(np.isnan(saved["joints_pred_cam_m"][1, 30, 2]).all())
            self.assertEqual(result.summary["proxy_reprojection_to_observed_sam2d"]["available"], True)
            self.assertGreater(result.summary["proxy_reprojection_to_observed_sam2d"]["mean_px"], 1)
            with result.csv_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), int(valid.sum()))
            for row in rows:
                p, f = int(row["person_idx"]), int(row["frame_idx"])
                np.testing.assert_allclose([float(row[f"root_pred_cam_{axis}_m"]) for axis in "xyz"], saved["root_pred_m"][p, f], atol=1e-6)
                self.assertEqual(float(row["timestamp_s"]), times[f])
            self.assertEqual(json.loads(saved["meta_json"].item())["summary"], json.loads(result.summary_path.read_text()))

    def test_new_filter_starts_from_raw_and_identity_restores_raw_roots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "original.npz"
            original = _fixture(source)
            first = postprocess_saved_inference(source, base / "first", smoothing=SmoothingConfig(family="gaussian", sigma_s=.12))
            second = postprocess_saved_inference(first.predictions_path, base / "second", smoothing=SmoothingConfig(family="gaussian", sigma_s=.03))
            direct = postprocess_saved_inference(source, base / "direct", smoothing=SmoothingConfig(family="gaussian", sigma_s=.03))
            twice, once = _read(second.predictions_path), _read(direct.predictions_path)
            np.testing.assert_array_equal(twice["root_world_pred_m"], once["root_world_pred_m"])
            np.testing.assert_allclose(twice["joints_pred_cam_m"], once["joints_pred_cam_m"], atol=2e-6)
            identity = postprocess_saved_inference(first.predictions_path, base / "identity")
            restored = _read(identity.predictions_path)
            for final, raw in (("root_world_pred_m", "root_world_raw_m"), ("root_pred_m", "root_raw_m"), ("root_pred_norm", "root_raw_norm")):
                np.testing.assert_array_equal(restored[final], restored[raw])
                np.testing.assert_array_equal(restored[final], original[final])
            np.testing.assert_allclose(restored["joints_pred_cam_m"], original["joints_pred_cam_m"], atol=2e-6)

    def test_legacy_identity_keeps_float32_roots_and_camera_pose_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "legacy.npz"
            original = _fixture(source)
            self.assertFalse(any(name in original for name in ("root_world_raw_m", "root_raw_m", "root_raw_norm")))
            saved = _read(postprocess_saved_inference(source, base / "identity").predictions_path)
            for final, raw in (("root_world_pred_m", "root_world_raw_m"), ("root_pred_m", "root_raw_m"), ("root_pred_norm", "root_raw_norm")):
                self.assertEqual(original[final].dtype, np.dtype(np.float32))
                np.testing.assert_array_equal(saved[final], original[final])
                np.testing.assert_array_equal(saved[raw], original[final])
            np.testing.assert_array_equal(saved["joints_pred_cam_m"], original["joints_pred_cam_m"])

    def test_old_npz_requires_explicit_stats_and_exports_them_for_next_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "old.npz"
            _fixture(source, embedded_stats=False)
            with self.assertRaisesRegex(ValueError, "normalization-stats"):
                postprocess_saved_inference(source, base / "without_stats")
            self.assertFalse((base / "without_stats").exists())
            result = postprocess_saved_inference(source, base / "with_stats", normalization_stats=_stats(base / "stats"))
            saved = _read(result.predictions_path)
            np.testing.assert_array_equal(saved["root_normalization_mean_m"], [1, 2, 5])
            np.testing.assert_array_equal(saved["root_normalization_std_m"], [2, 3, 4])
            postprocess_saved_inference(result.predictions_path, base / "with_embedded_stats")

    def test_raw_camera_or_normalized_roots_take_precedence_over_final_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "original.npz"
            original = _fixture(source)
            config = SmoothingConfig(family="gaussian")
            direct = _read(postprocess_saved_inference(source, base / "direct", smoothing=config).predictions_path)
            for raw_key, source_key in (("root_raw_m", "root_pred_m"), ("root_raw_norm", "root_pred_norm")):
                with self.subTest(raw_key=raw_key):
                    changed = {key: array.copy() for key, array in original.items()}
                    changed[raw_key] = original[source_key].copy()
                    shift = np.array([.4, -.2, .1], dtype=np.float32)
                    changed["root_pred_m"] += shift
                    changed["joints_pred_cam_m"] += shift
                    changed["root_pred_norm"] = (changed["root_pred_m"] - [1, 2, 5]) / [2, 3, 4]
                    changed["root_world_pred_m"] = np.einsum("ntc,tcw->ntw", changed["root_pred_m"] - changed["t"][None], changed["R"])
                    input_path = base / f"{raw_key}.npz"
                    np.savez_compressed(input_path, **changed)
                    result = postprocess_saved_inference(input_path, base / raw_key, smoothing=config)
                    actual = _read(result.predictions_path)
                    np.testing.assert_allclose(actual["root_world_pred_m"], direct["root_world_pred_m"], atol=2e-6)
                    np.testing.assert_allclose(actual["joints_pred_cam_m"], direct["joints_pred_cam_m"], atol=3e-6)
                    self.assertEqual(result.summary["postprocessing"]["starting_root_array"], raw_key)

    def test_invalid_normalization_statistics_are_rejected_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "invalid.npz"
            original = _fixture(source)
            original["root_normalization_std_m"][1] = 0
            np.savez_compressed(source, **original)
            with self.assertRaisesRegex(ValueError, "positive std"):
                postprocess_saved_inference(source, base / "out")
            self.assertFalse((base / "out").exists())

    def test_missing_observations_invalidate_old_proxy_metric(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "old.npz"
            original = _fixture(source)
            del original["observed_sam2d_pixels"]
            np.savez_compressed(source, **original)
            result = postprocess_saved_inference(source, base / "out")
            proxy = result.summary["proxy_reprojection_to_observed_sam2d"]
            self.assertFalse(proxy["available"])
            self.assertIsNone(proxy["mean_px"])
            self.assertIn("lacks", proxy["reason"])

    def test_destination_guards_and_explicit_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "predictions.npz"
            _fixture(source)
            digest = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "different paths"):
                postprocess_saved_inference(source, base, overwrite=True)
            result = postprocess_saved_inference(source, base / "out")
            with self.assertRaises(FileExistsError):
                postprocess_saved_inference(source, base / "out")
            rewritten = postprocess_saved_inference(source, base / "out", overwrite=True, save_csv=False)
            self.assertIsNone(rewritten.csv_path)
            self.assertFalse(result.csv_path.exists())
            self.assertEqual(source.read_bytes(), digest)

    def test_nonidentity_needs_timestamps_and_failed_filter_preserves_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "input.npz"
            original = _fixture(source)
            existing = postprocess_saved_inference(source, base / "out")
            previous = existing.predictions_path.read_bytes()
            original["timestamps_s"][:] = np.nan
            np.savez_compressed(source, **original)
            with self.assertRaisesRegex(ValueError, "timestamps"):
                postprocess_saved_inference(source, base / "out", smoothing=SmoothingConfig(family="gaussian"), overwrite=True)
            self.assertEqual(existing.predictions_path.read_bytes(), previous)
            result = postprocess_saved_inference(source, base / "identity")
            self.assertFalse(result.summary["smoothing_diagnostics"]["available"])

    def test_cli_accepts_json_configuration_and_no_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "input.npz"
            _fixture(source)
            config = base / "smooth.json"
            config.write_text(json.dumps({"family": "gaussian", "sigma_s": .08}))
            main(["--input", str(source), "--output-dir", str(base / "out"),
                  "--smoothing-config", str(config), "--no-csv"])
            saved = _read(base / "out" / "predictions.npz")
            self.assertEqual(json.loads(saved["smoothing_json"].item())["family"], "gaussian")
            self.assertFalse((base / "out" / "root_predictions.csv").exists())

    def test_cli_accepts_butterworth_yaml_and_respects_invalid_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "input.npz"
            original = _fixture(source)
            config_path = base / "smooth.yaml"
            config_path.write_text("family: butterworth\ncutoff_hz: 2.0\norder: 3\nmin_segment_frames: 32\n")
            main(["--input", str(source), "--output-dir", str(base / "out"), "--smoothing-config", str(config_path)])
            saved = _read(base / "out" / "predictions.npz")
            np.testing.assert_array_equal(saved["valid_mask"], original["valid_mask"])
            np.testing.assert_array_equal(saved["root_world_pred_m"][0, :20], original["root_world_pred_m"][0, :20])
            self.assertTrue(np.isnan(saved["root_world_pred_m"][0, 20:22]).all())
            expected = smooth_root_world(original["root_world_pred_m"][1], original["timestamps_s"],
                                         SmoothingConfig(family="butterworth"), valid_mask=original["valid_mask"][1],
                                         reset_mask=sequence_resets(original, 1, len(original["timestamps_s"])))
            np.testing.assert_allclose(saved["root_world_pred_m"][1], expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
