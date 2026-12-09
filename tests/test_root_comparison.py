from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
import yaml

from field_converter.ablation.common import PROJECT_ROOT, campaign_output_dir, fold_data_dirs, write_json_atomic
from field_converter.comparison.aggregate import aggregate
from field_converter.comparison.artifacts import completion_is_current, record_artifacts
from field_converter.comparison.filters import fit_filters
from field_converter.comparison.plan import generate_plan
from field_converter.comparison.prepare import file_hash, prepare_comparison
from field_converter.comparison.runtime import build_model, load_config, run_task, select_architectures
from field_converter.comparison.submit import submit
from field_converter.data_preparation.normalize import NormalizationStats
from field_converter.data_preparation.generate_root_init import ROOT_INIT_GENERATION_VERSION
from field_converter.evaluation.trajectory_cache import TrajectoryCache
from field_converter.inference.pipeline import (DensePrediction, _window_specs, build_input_matrix,
                                               save_inference_result)
from field_converter.inference.preprocessing import PreparedSequence
from field_converter.inference.world_alignment import detect_world_alignment
from field_converter.postprocessing import SmoothingConfig, smooth_root_world
from field_converter.postprocessing.smoothing import constant_velocity_matrices, savgol_window_frames
from field_converter.training.config import InputConfig
from field_converter.training.dataset import NormalizedFrameDataset
from field_converter.training.features import build_frame_features, feature_schema, infer_input_dim
from field_converter.training.tcn.window_dataset import NormalizedWindowDataset
from field_converter.training.trainer import train
from field_converter.models.root_refiner import RootRefiner
from field_converter.utils.normalization import TorchNormalizationStats


def payload_fixture(P: int = 2, T: int = 63) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(31)
    cfg = InputConfig(use_x2d_img=True, use_x2d_box=True, use_pitch_points_2d=True,
                      use_ground_intersection=True, use_root_init_as_input=True)
    payload = {field.key: rng.normal(size=((P, T) if field.per_person else (T,)) + field.shape).astype(np.float32)
               for field in feature_schema(cfg)}
    payload.update(valid_mask=np.ones((P, T), bool), valid_joints=np.ones((P, T, 25), bool),
                   valid_pitch_points=np.ones((T, 50), bool), K=np.broadcast_to(np.eye(3), (T, 3, 3)).copy(),
                   R=np.broadcast_to(np.eye(3), (T, 3, 3)).copy(), t=np.zeros((T, 3)), k=np.zeros((T, 2)),
                   Y_root_cam_gt=np.zeros((P, T, 3), np.float32), Y_2d_gt=np.zeros((P, T, 25, 2), np.float32),
                   image_size=np.array([1920, 1080]), boxes_xyxy=np.broadcast_to([20, 20, 40, 80], (P, T, 4)).copy(),
                   timestamps_s=np.arange(T) / 50, reset_mask=np.zeros(T, bool))
    payload["Y_cam_gt"] = payload["skel_3d_sam3dbody_from_bbox_gt"] + np.array([0, 0, 5])
    payload["root_init_norm"] = np.zeros((P, T, 3), np.float32)
    return payload


def save_stats(path: Path, split: dict[str, list[str]]) -> None:
    zeros, ones = np.zeros((25, 3)), np.ones((25, 3))
    NormalizationStats(pelvis_mode="hips_mean", mean_sam3d_rel=zeros, std_sam3d_rel=ones,
                       mean_y_rel=zeros, std_y_rel=ones, mean_root=np.array([0, 0, 5]), std_root=np.ones(3),
                       mean_ground_intersection=np.zeros(3), std_ground_intersection=np.ones(3),
                       mean_C=np.zeros(3), std_C=np.ones(3), train_sequences=tuple(split["train"]),
                       valid_sequences=tuple(split["valid"]), test_sequences=tuple(split["test"]), seed=123).save(path)


class SmoothingTests(unittest.TestCase):
    def test_identity_keeps_masks_nans_and_does_not_alias(self) -> None:
        roots = np.array([[1., 2., 3.], [np.nan, 7, 4]])
        result = smooth_root_world(roots, np.full(2, np.nan))
        np.testing.assert_array_equal(result, roots)
        self.assertIsNot(result, roots)

    def test_kalman_has_no_future_access_and_rts_does(self) -> None:
        ts = np.cumsum(np.linspace(.012, .03, 50))
        roots = np.c_[ts, ts * 2, ts * 0]
        roots[20:] += 10
        kalman = SmoothingConfig(family="kalman", process_noise=.5, measurement_var=.3)
        full = smooth_root_world(roots, ts, kalman)
        prefix = smooth_root_world(roots[:20], ts[:20], kalman)
        np.testing.assert_allclose(full[:20], prefix, atol=1e-12)
        offline = smooth_root_world(roots, ts, SmoothingConfig(family="rts", process_noise=.5, measurement_var=.3))
        self.assertGreater(np.max(np.abs(offline[:20] - prefix)), .01)

    def test_gaussian_is_physically_bounded_on_irregular_timestamps(self) -> None:
        ts = np.cumsum(np.linspace(.01, .03, 80))
        roots = np.c_[np.sin(ts), ts, np.ones_like(ts)]
        altered = roots.copy()
        altered[ts > ts[10] + .2] = 100000
        cfg = SmoothingConfig(family="gaussian", support_s=.4, window_s=.4, sigma_s=.1)
        np.testing.assert_allclose(smooth_root_world(roots, ts, cfg)[10], smooth_root_world(altered, ts, cfg)[10])

    def test_sg_uses_actual_time_and_does_not_expand_at_edges(self) -> None:
        ts = np.cumsum(np.linspace(.01, .025, 90))
        polynomial = np.c_[ts**2 + 2 * ts + 1, 3 * ts, np.ones_like(ts)]
        cfg = SmoothingConfig(family="savgol", window_s=.3, support_s=.4, polyorder=2)
        np.testing.assert_allclose(smooth_root_world(polynomial, ts, cfg), polynomial, atol=1e-10)
        altered = polynomial.copy()
        altered[ts > ts[2] + .15] = 1e6
        np.testing.assert_allclose(smooth_root_world(polynomial, ts, cfg)[2], smooth_root_world(altered, ts, cfg)[2], atol=1e-10)
        self.assertEqual(savgol_window_frames(.8, .02, 100), 41)
        self.assertEqual(savgol_window_frames(.8, .02, 4), 3)

    def test_short_absences_preserve_nans_and_masked_finite_values(self) -> None:
        ts = np.arange(15) * .02
        roots = np.c_[ts, ts, ts]
        roots[5:7] = np.nan
        mask = np.ones(15, bool)
        mask[8] = False
        roots[8] = 1000
        for family in ("gaussian", "savgol", "kalman", "rts"):
            result = smooth_root_world(roots, ts, SmoothingConfig(family=family), valid_mask=mask)
            self.assertTrue(np.isnan(result[5:7]).all())
            np.testing.assert_array_equal(result[8], roots[8])
            self.assertLess(np.max(np.abs(result[mask & np.isfinite(roots).all(axis=-1)])), 1)

    def test_long_gaps_and_resets_inside_missing_frames_are_barriers(self) -> None:
        ts = np.arange(40) * .02
        roots = np.zeros((40, 3))
        roots[10:25] = np.nan
        roots[25:] = 100
        reset = np.zeros(40, bool)
        reset[20] = True
        for family in ("gaussian", "savgol", "kalman", "rts"):
            cfg = SmoothingConfig(family=family)
            result = smooth_root_world(roots, ts, cfg, reset_mask=reset)
            np.testing.assert_allclose(result[:10], 0, atol=1e-10)
            np.testing.assert_allclose(result[25:], 100, atol=1e-10)
        roots = np.r_[np.zeros((9, 3)), np.full((2, 3), np.nan), np.full((9, 3), 100.)]
        reset = np.zeros(20, bool); reset[10] = True
        result = smooth_root_world(roots, np.arange(20) * .02, SmoothingConfig(family="rts"), reset_mask=reset)
        np.testing.assert_allclose(result[:9], 0, atol=1e-10)
        np.testing.assert_allclose(result[11:], 100, atol=1e-10)

    def test_cv_covariance_composes_over_short_absences(self) -> None:
        F1, Q1 = constant_velocity_matrices(.03, 1.7)
        F2, Q2 = constant_velocity_matrices(.07, 1.7)
        F, Q = constant_velocity_matrices(.1, 1.7)
        np.testing.assert_allclose(F2 @ F1, F, atol=1e-12)
        np.testing.assert_allclose(F2 @ Q1 @ F2.T + Q2, Q, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(Q) > 0))

    def test_single_frames_short_sg_and_bad_timestamps(self) -> None:
        roots = np.array([[100., 4, 0]])
        for family in ("gaussian", "savgol", "kalman", "rts"):
            np.testing.assert_allclose(smooth_root_world(roots, np.zeros(1), SmoothingConfig(family=family)), roots)
        with self.assertRaises(ValueError):
            smooth_root_world(np.zeros((2, 3)), np.zeros(2), SmoothingConfig(family="kalman"))
        with self.assertRaises(ValueError):
            SmoothingConfig(measurement_var=0)


class DatasetTests(unittest.TestCase):
    def test_exact_shared_features_and_segmented_window_population(self) -> None:
        cfg = InputConfig(use_x2d_img=True, use_x2d_box=True, use_pitch_points_2d=True,
                          use_ground_intersection=True, use_root_init_as_input=True)
        payload = payload_fixture()
        payload["skel_2d_sam3dbody_from_bbox_gt"][0, 0, 0] = [np.nan, np.inf]
        payload["valid_mask"][0, 10:30] = False
        payload["reset_mask"][40] = True
        payload["root_init_norm"][1, 31] = np.nan
        original = {key: value.copy() for key, value in payload.items()}
        dense = build_input_matrix(payload, cfg)
        self.assertEqual(dense.shape[-1], 373)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp); features, roots, timelines = [path / name for name in ("features", "roots", "timeline")]
            for folder in (features / "valid", roots / "valid", timelines): folder.mkdir(parents=True)
            (features / "split.json").write_text(json.dumps({"valid": ["AAA_BBB_000"]}))
            np.savez_compressed(features / "valid" / "AAA_BBB_000.npz", **{k: v for k, v in payload.items() if k != "root_init_norm"})
            np.save(roots / "valid" / "AAA_BBB_000.npy", payload["root_init_norm"])
            np.savez_compressed(timelines / "AAA_BBB_000.npz", timestamps_s=payload["timestamps_s"], reset_mask=payload["reset_mask"])
            common = dict(data_dir=features, split="valid", root_init_dir=roots, input_config=cfg, prediction_mode="delta")
            frames = NormalizedFrameDataset(**common)
            windows = NormalizedWindowDataset(**common, window_size=41, stride=8, min_valid_ratio=0,
                                              timeline_dir=timelines, max_gap_s=.25, max_window_span_s=.8, pad_mode="zero")
            frame_lookup = {(int(p), int(f)): frames[i]["x"].numpy() for i, (_, p, f) in enumerate(frames.index)}
            seen = set()
            for window in windows:
                pid = window["person_idx"]
                valid = window["valid_mask"].numpy()
                indices = window["frame_indices"].numpy()
                real = indices[indices >= 0]
                self.assertLessEqual(np.ptp(payload["timestamps_s"][real]), .8 + 1e-12)
                self.assertFalse(np.any(real < 40) and np.any(real >= 40))
                for pos in np.flatnonzero(valid):
                    frame = int(indices[pos]); seen.add((pid, frame))
                    np.testing.assert_array_equal(window["x"][pos].numpy(), frame_lookup[(pid, frame)])
                    np.testing.assert_array_equal(window["x"][pos].numpy(), dense[pid, frame])
                self.assertTrue(np.all(window["x"].numpy()[~valid] == 0))
            self.assertEqual(seen, set(frame_lookup))
        for key, value in original.items():
            np.testing.assert_array_equal(payload[key], value)

    def test_inference_window_specs_keep_shots_and_absences_separate(self) -> None:
        valid = np.ones((1, 70), bool); valid[0, 10:30] = False
        resets = np.zeros((1, 70), bool); resets[0, 50] = True
        specs = _window_specs(valid, 41, 8, timestamps_s=np.arange(70) / 50,
                              reset_masks=resets, max_gap_s=.25, max_window_span_s=.8)
        covered = set()
        for person, frames in specs:
            real = frames[frames >= 0]
            self.assertFalse(np.any(real < 10) and np.any(real >= 30))
            self.assertFalse(np.any(real < 50) and np.any(real >= 50))
            covered.update(real[valid[person, real]].tolist())
        self.assertEqual(covered, set(np.flatnonzero(valid[0])))


class CacheTests(unittest.TestCase):
    def test_joint_reconstruction_local_invariance_and_dt_derivatives(self) -> None:
        T = 30; ts = np.arange(T) / 50
        rng = np.random.default_rng(3)
        gt = np.c_[ts, ts * 2, np.zeros(T)]
        pred = gt + rng.normal(0, .1, gt.shape)
        cache = TrajectoryCache({"seq_id": np.zeros(T, int), "person_idx": np.zeros(T, int), "frame_idx": np.arange(T),
                                 "timestamps_s": ts, "reset_mask": np.zeros(T, bool), "observed_mask": np.ones(T, bool),
                                 "valid_joints": np.ones((T, 25), bool), "pose_error_world_m": rng.normal(0, .2, (T, 25, 3)),
                                 "root_world_pred_m": pred, "root_world_gt_m": gt})
        raw = cache.metrics(pred)
        for family in ("gaussian", "savgol", "kalman", "rts"):
            measured = cache.metrics(cache.filtered(SmoothingConfig(family=family)))
            self.assertAlmostEqual(raw["MPJPE_local_m"], measured["MPJPE_local_m"], places=12)
            self.assertLess(measured["local_mpjpe_invariance_max_m"], 1e-10)
        # A linear root error has an analytically known velocity in m/s.
        measured = cache.metrics(gt + ts[:, None] * np.array([3, 4, 0]))
        self.assertAlmostEqual(measured["root_velocity_error_mean_m_s"], 5, places=10)
        self.assertLess(measured["root_acceleration_error_mean_m_s2"], 1e-9)

    def test_filter_selection_cannot_accept_a_test_cache(self) -> None:
        with self.assertRaises(ValueError):
            fit_filters(Path("test_cache.npz"), {}, Path("filters.json"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            TrajectoryCache({"split_name": np.asarray("test")}).save(root / "valid_cache.npz")
            with self.assertRaises(ValueError):
                fit_filters(root / "valid_cache.npz", {}, root / "filters.json")

    def test_inference_filters_world_root_with_moving_camera_and_keeps_relative_pose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); T = 30
            save_stats(root, {"train": ["train"], "valid": ["valid"], "test": ["test"]})
            stats = replace(NormalizationStats.load(root / "normalization_stats.npz"),
                            mean_root=np.array([3., 4., 5.]), std_root=np.array([2., 3., 4.]))
            stats.save(root)
            payload = payload_fixture(P=1, T=T)
            angles = np.arange(T) * .035
            R = np.array([[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] for a in angles])
            translation = np.c_[np.sin(angles) * 3, np.cos(angles), np.ones(T) * 10]
            payload.update(R=R, t=translation, R_source=R, t_source=translation,
                           root_init_valid=np.ones((1, T), bool), root_init_cam=np.zeros((1, T, 3)),
                           source_num_frames=np.array(T), source_frame_indices=np.arange(T),
                           frame_numbers=np.arange(T), source_frame_positions=np.arange(T, dtype=float),
                           source_frame_numbers_float=np.arange(T, dtype=float), source_fps=np.array(50.), output_fps=np.array(50.),
                           sam3d_orientation_sign=np.array(1),
                           skel_2d_sam3dbody_from_bbox_gt_pixels=np.zeros((1, T, 25, 2)),
                           ground_intersection=np.zeros((1, T, 3)))
            relative = payload["skel_3d_sam3dbody_from_bbox_gt"].copy()
            payload["skel_3d_sam3dbody_from_bbox_gt_rel_m"] = relative
            world = np.broadcast_to([4., 7., 1.], (1, T, 3)).copy()
            world[0, :, 0] += np.sin(np.arange(T) * 2) * .2
            cam = np.einsum("ntw,tcw->ntc", world, R) + translation[None]
            norm = ((cam - stats.mean_root) / stats.std_root).astype(np.float32)
            mask = np.ones((1, T), bool); mask[0, 12:14] = False
            norm[~mask] = np.nan
            raw = {"meta_json": np.asarray(json.dumps({"resampling": {}})), "camera_center_world": np.zeros((T, 3)),
                   "camera_center_world_source": np.zeros((T, 3)), "world_alignment_rotation": np.eye(3),
                   "pitch_points_world": np.zeros((50, 3)), "ground_intersection": np.zeros((1, T, 3))}
            alignment = detect_world_alignment(R, translation, train_mean_C=np.zeros(3), train_std_C=np.ones(3), mode="none")
            prepared = PreparedSequence("moving_camera", raw, payload, alignment, root, root, root, root)
            cfg = SimpleNamespace(normalization_stats_path=root / "normalization_stats.npz", run_name="moving_camera",
                                  input_config=InputConfig(use_cam_feat=False), prediction_mode="delta",
                                  dataset=SimpleNamespace(min_in_image_joints_ratio=None))
            runtime = SimpleNamespace(config=cfg, model_type="mlp", config_path=root / "config.yaml", checkpoint_path=root / "best.pt",
                                      checkpoint_metadata={}, device=torch.device("cpu"), input_dim=infer_input_dim(cfg.input_config))
            smoothing = SmoothingConfig(family="gaussian", sigma_s=.1)
            result = save_inference_result(prepared=prepared, prediction=DensePrediction(norm, np.zeros_like(norm), mask, mask.astype(np.int32)),
                                           runtime=runtime, output_root=root / "out", postprocessing=smoothing, save_csv=False)
            with np.load(result.predictions_path, allow_pickle=True) as saved:
                expected = smooth_root_world(saved["root_world_raw_m"][0], payload["timestamps_s"], smoothing, valid_mask=mask[0])
                np.testing.assert_allclose(saved["root_world_pred_m"][0], expected, atol=2e-6)
                np.testing.assert_allclose(saved["joints_pred_cam_m"][mask] - saved["root_pred_m"][mask, None], relative[mask], atol=2e-6)
                self.assertTrue(np.isnan(saved["root_world_pred_m"][~mask]).all())
                np.testing.assert_array_equal(saved["valid_mask"], mask)


class BudgetTests(unittest.TestCase):
    def test_time_limit_stops_inside_an_epoch_and_preserves_validation_checkpoint(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp); data = root / "features"; (data / "valid").mkdir(parents=True)
            payload = payload_fixture(P=1, T=7)
            np.savez_compressed(data / "valid" / "AAA_BBB_000.npz", **payload)
            (data / "split.json").write_text(json.dumps({"valid": ["AAA_BBB_000"]}))
            save_stats(data, {"train": [], "valid": ["AAA_BBB_000"], "test": []})
            cfg = InputConfig(use_bbox_feat=False, use_cam_feat=False)
            dataset = NormalizedFrameDataset(data_dir=data, split="valid", input_config=cfg)
            loader = torch.utils.data.DataLoader(dataset, batch_size=2)
            model = RootRefiner(input_dim=infer_input_dim(cfg), hidden_dims=[8])
            clock = iter([0., 0., 2., 3.])
            with patch("field_converter.training.trainer.time", SimpleNamespace(monotonic=lambda: next(clock))):
                state = train(model=model, optimizer=torch.optim.AdamW(model.parameters()), train_loader=loader, valid_loader=loader,
                              device=torch.device("cpu"), stats=TorchNormalizationStats.load(data / "normalization_stats.npz"),
                              epochs=5, grad_clip_norm=1., early_stopping_patience=2, w_root=1., root_axis_weights=[1., 1., 1.],
                              w_cam3d=0., w_proj=0., prediction_mode="absolute", checkpoints_dir=root / "checkpoints",
                              train_log_csv=root / "train.csv", max_duration_seconds=1.)
            self.assertEqual(state.epoch, 1)
            self.assertEqual(state.stop_reason, "time_budget_partial_epoch")
            self.assertTrue((root / "checkpoints" / "best.pt").exists())


class SubmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.manifest = {"campaign_name": "submission", "output_root": str(root),
                         "comparison": {"budget": {"concurrency": 1}}}
        self.output = campaign_output_dir(self.manifest)
        self.output.mkdir()
        self.plan = {"plan_hash": "frozen", "budget": {"search": {"job_hours": 2}, "final": {"job_hours": 8}},
                     "slurm_allocation_bound_gpu_hours": 30,
                     "search_runs": [{"index": i, "run_id": f"search{i}", "config_hash": f"config{i}"} for i in range(3)],
                     "final_runs": [{"index": i, "run_id": f"final{i}"} for i in range(3)]}
        self.addCleanup(patch.stopall)
        patch("field_converter.comparison.submit.load_manifest", return_value=(root / "manifest.yaml", self.manifest)).start()
        patch("field_converter.comparison.submit.generate_plan", return_value=self.plan).start()
        self.launch = patch("field_converter.comparison.submit._submit", side_effect=["101", "102", "103", "104", "105"]).start()
        self.queue = patch("field_converter.comparison.submit.subprocess.run", return_value=SimpleNamespace(stdout="")).start()

    def test_invalid_concurrency_is_rejected_before_any_job(self) -> None:
        self.manifest["comparison"]["budget"]["concurrency"] = 0
        with self.assertRaises(ValueError):
            submit(Path("manifest.yaml"))
        self.launch.assert_not_called()

    def test_partial_submission_retains_ids_and_blocks_duplicate_active_arrays(self) -> None:
        self.launch.side_effect = ["101", RuntimeError("scheduler unavailable")]
        with self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
            submit(Path("manifest.yaml"))
        record = json.loads((self.output / "submission.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["jobs"], {"prepare": "101"})
        journals = list((self.output / "submissions").glob("*.json"))
        self.assertEqual(json.loads(journals[0].read_text()), record)
        self.queue.return_value = SimpleNamespace(stdout="101_[0-5]\n999\n")
        self.launch.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "still active"):
            submit(Path("manifest.yaml"))
        self.launch.assert_not_called()
        self.assertEqual(json.loads((self.output / "submission.json").read_text()), record)

    def test_resume_submits_only_missing_tasks_with_correct_dependencies(self) -> None:
        artifacts = self.output / "artifacts"; artifacts.mkdir()
        for phase in ("search", "final"):
            for index in (0, 2):
                artifact = artifacts / f"{phase}{index}"
                artifact.write_text("complete")
                state = {"status": "complete", "plan_hash": "frozen", "config_hash": f"config{index}",
                         "artifact_fingerprints": record_artifacts([artifact])}
                write_json_atomic(self.output / "states" / f"{phase}{index}.json", state)
        # A missing result puts an otherwise complete task back in the array.
        (artifacts / "final2").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            result = submit(Path("manifest.yaml"), dry_run=True)
        self.assertEqual(result["array_indices"], {"search": [1], "final": [1, 2]})
        commands = [call.args[0] for call in self.launch.call_args_list]
        self.assertIn("--array=1%1", commands[1])
        self.assertIn("--array=1-2%1", commands[3])
        self.assertIn("--dependency=afterok:102", commands[2])
        self.assertIn("--dependency=afterany:104", commands[4])
        self.queue.assert_not_called()

    def test_complete_campaign_submits_no_gpu_arrays(self) -> None:
        artifact = self.output / "result"; artifact.write_text("complete")
        for phase in ("search", "final"):
            for run in self.plan[f"{phase}_runs"]:
                write_json_atomic(self.output / "states" / f"{run['run_id']}.json",
                                  {"status": "complete", "plan_hash": "frozen", "config_hash": run.get("config_hash"),
                                   "artifact_fingerprints": record_artifacts([artifact])})
        with contextlib.redirect_stdout(io.StringIO()):
            result = submit(Path("manifest.yaml"), dry_run=True)
        self.assertEqual(set(result["jobs"]), {"prepare", "select", "aggregate"})
        self.assertEqual(result["array_indices"], {"search": [], "final": []})
        self.assertIn("--dependency=afterok:101", self.launch.call_args_list[1].args[0])
        self.assertIn("--dependency=afterany:102", self.launch.call_args_list[2].args[0])

    def test_modified_artifacts_are_rejected_without_submitting(self) -> None:
        artifact = self.output / "result"; artifact.write_text("original")
        state = {"status": "complete", "plan_hash": "frozen", "config_hash": "config0",
                 "artifact_fingerprints": record_artifacts([artifact])}
        self.assertTrue(completion_is_current(state))
        write_json_atomic(self.output / "states" / "search0.json", state)
        artifact.write_text("modified result")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            submit(Path("manifest.yaml"), dry_run=True)
        self.launch.assert_not_called()


class CampaignSmokeTests(unittest.TestCase):
    def test_frozen_three_fold_search_and_paired_final_trainings_from_zero(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            manifest = yaml.safe_load((PROJECT_ROOT / "configs/comparison/matched_v1.yaml").read_text())
            manifest.update(campaign_name="smoke", data_dir=str(root / "raw"), data_output_root=str(root / "folds"), output_root=str(root / "outputs"))
            manifest["folds"] = {f"fold{i}": {"test_match": f"M{i}_N{i}", "valid_match": "M4_N4"} for i in range(3)}
            settings = manifest["comparison"]
            settings.update(num_workers=0)
            settings["context"].update(frames=5, stride=2)
            settings["smoothing"].update(support_s=.08, trials_per_family=1)
            settings["smoothing"]["ranges"]["window_s"] = [.06, .08]
            for phase in ("search", "final"):
                settings["budget"][phase].update(epochs=1, patience=1, max_hours=.1, job_hours=1)
            settings["budget"]["search"]["trials"] = 2
            settings["input_config"].update(use_x2d_img=False, use_x2d_box=False, use_pitch_points_2d=False,
                                            use_ground_intersection=False, use_bbox_feat=False, use_cam_feat=False)
            for arch, space in settings["search_spaces"].items():
                space.update(batch_size=16, eval_batch_size=16)
                if arch == "mlp": choices = [{"hidden_dims": [8]}, {"hidden_dims": [16]}]
                elif arch == "tcn": choices = [{"encoder_hidden_dims": [8], "temporal_hidden_dim": 8, "temporal_dilations": [1], "head_hidden_dims": [8]}] * 2
                else: choices = [{"encoder_hidden_dims": [8], "d_model": 8, "num_layers": 1, "num_heads": 2, "dim_feedforward": 16, "head_hidden_dims": [8]}] * 2
                space["models"] = choices
            sequences = [f"M{i}_N{i}_000" for i in range(5)]
            raw_dir = root / "raw" / "features"; raw_dir.mkdir(parents=True)
            (root / "raw" / "sequences_gt.txt").write_text("\n".join(sequences))
            payload = payload_fixture(P=1, T=7)
            sam = payload["skel_3d_sam3dbody_from_bbox_gt"]
            sam -= ((sam[:, :, 9] + sam[:, :, 12]) / 2)[:, :, None]
            payload["Y_root_cam_gt"][..., 2] = 5
            payload["Y_rel_cam_gt"] = sam.copy()
            payload["Y_cam_gt"] = sam + payload["Y_root_cam_gt"][:, :, None]
            for sequence in sequences: np.savez_compressed(raw_dir / f"{sequence}.npz", **payload)
            root_init_dir = root / "raw" / "root_init_cam"; root_init_dir.mkdir()
            (root_init_dir / "root_init_generation_meta.json").write_text(json.dumps(
                {"pelvis_mode": "hips_mean", "generation_version": ROOT_INIT_GENERATION_VERSION}))
            for sequence in sequences:
                np.save(root_init_dir / f"{sequence}.npy", np.broadcast_to([0., 0., 5.], (1, 7, 3)))
            manifest_path = root / "manifest.yaml"; manifest_path.write_text(yaml.safe_dump(manifest))
            plan = generate_plan(manifest_path)
            self.assertEqual(len(plan["search_runs"]), 18)
            self.assertEqual(len(plan["final_runs"]), 27)
            self.assertEqual(len(set(plan["input_dimensions"].values())), 1)
            self.assertEqual(plan, generate_plan(manifest_path))
            output = campaign_output_dir(manifest)
            audit = prepare_comparison(manifest_path)
            self.assertEqual(audit, prepare_comparison(manifest_path))
            population_path = output / "populations" / "fold0_valid.npy"
            population_bytes = population_path.read_bytes()
            population_path.write_bytes(b"changed population")
            with self.assertRaisesRegex(ValueError, "population changed"):
                prepare_comparison(manifest_path)
            with self.assertRaisesRegex(ValueError, "population changed"):
                run_task(manifest_path, "search", 0, device_override="cpu")
            population_path.write_bytes(population_bytes)
            for fold, spec in plan["folds"].items():
                features, roots = fold_data_dirs(manifest, fold)
                fitted = NormalizationStats.load(features / "normalization_stats.npz")
                self.assertEqual(list(fitted.train_sequences), spec["sequences"]["train"])
            for run in plan["search_runs"]:
                result = run_task(manifest_path, "search", run["index"], device_override="cpu")
                self.assertEqual(result["source_split"], "valid")
                self.assertFalse((output / "predictions" / run["run_id"] / "test_cache.npz").exists())
                if run["index"] == 0:
                    # Simulate an interrupted training: only train time is
                    # subtracted, while all reservation hours stay recorded.
                    result.update(status="failed", gpu_hours=10., training_seconds_total=5.)
                    state_path = output / "states" / f"{run['run_id']}.json"
                    write_json_atomic(state_path, result)
                    (output / "eval_reports" / run["run_id"] / "train_summary.json").unlink()
                    def restarted_training(**arguments):
                        self.assertAlmostEqual(arguments["max_duration_seconds"], 355.)
                        self.assertFalse((output / "predictions" / run["run_id"] / "valid_cache.npz").exists())
                        self.assertEqual(json.loads(state_path.read_text())["gpu_hours"], 10.)
                        return train(**arguments)
                    with patch("field_converter.comparison.runtime.train", side_effect=restarted_training):
                        result = run_task(manifest_path, "search", 0, device_override="cpu")
                    self.assertEqual(result["gpu_hours"], 10.)
                    self.assertGreater(result["training_seconds_total"], 5.)
            selected = select_architectures(manifest_path)
            self.assertEqual(len(selected["selections"]), 3)
            chosen_path = Path(selected["selections"]["fold0"]["mlp"]["source_config"])
            original_config = chosen_path.read_text()
            changed_config = yaml.safe_load(original_config)
            changed_config["optimizer"]["lr"] *= 2
            chosen_path.write_text(yaml.safe_dump(changed_config))
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                select_architectures(manifest_path)
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                run_task(manifest_path, "final", 0, device_override="cpu")
            chosen_path.write_text(original_config)
            for run in plan["final_runs"]:
                result = run_task(manifest_path, "final", run["index"], device_override="cpu")
                self.assertTrue(result["training_from_scratch"])
                self.assertEqual(result["train_summary"]["last_epoch"], 1)
                filters = json.loads(Path(result["filters_path"]).read_text())
                self.assertEqual(filters["source_split"], "valid")
                self.assertNotEqual(filters["selected_filter"]["family"], "rts")
                self.assertEqual(result, run_task(manifest_path, "final", run["index"], device_override="cpu"))
            # Recover evaluations from the same frozen checkpoint/filter;
            # accumulated reservation hours never consume training budget.
            first = plan["final_runs"][0]
            state_path = output / "states" / f"{first['run_id']}.json"
            previous = json.loads(state_path.read_text())
            previous["gpu_hours"] = 10.
            write_json_atomic(state_path, previous)
            metrics_path = output / "eval_reports" / first["run_id"] / "metrics.json"
            (output / "predictions" / first["run_id"] / "test_gaussian_world_predictions.npz").unlink()
            metrics_path.unlink()
            with patch("field_converter.comparison.runtime.train", side_effect=AssertionError("must reuse checkpoint")), \
                 patch("field_converter.comparison.runtime.fit_filters", side_effect=AssertionError("must reuse frozen filter")):
                recovered = run_task(manifest_path, "final", 0, device_override="cpu")
            self.assertEqual(recovered["training_seconds_total"], previous["training_seconds_total"])
            self.assertEqual(recovered["gpu_hours"], 10.)
            self.assertEqual(recovered["attempts"], 2)
            self.assertTrue(completion_is_current(recovered))
            search_run = plan["search_runs"][0]
            (output / "predictions" / search_run["run_id"] / "valid_cache.npz").unlink()
            with patch("field_converter.comparison.runtime.train", side_effect=AssertionError("must reuse checkpoint")):
                run_task(manifest_path, "search", 0, device_override="cpu")
            self.assertEqual(select_architectures(manifest_path), selected)
            report = aggregate(manifest_path)
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["complete_folds"]), 3)
            checkpoint = output / "checkpoints" / first["run_id"] / "best.pt"
            checkpoint.unlink()
            with self.assertRaisesRegex(ValueError, "checkpoint is missing"):
                run_task(manifest_path, "final", 0, device_override="cpu")
            manifest["comparison"]["search_seed"] += 1
            manifest_path.write_text(yaml.safe_dump(manifest))
            with self.assertRaises(ValueError): generate_plan(manifest_path)


if __name__ == "__main__":
    unittest.main()
