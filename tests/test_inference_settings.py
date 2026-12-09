from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from field_converter.inference.modeling import InferenceModel, load_inference_model
from field_converter.inference.pipeline import _predict_temporal, _window_specs
from field_converter.inference.run import main
from field_converter.inference.resampling import build_resampling_plan
from field_converter.inference.settings import load_inference_settings, load_smoothing_config
from field_converter.models.root_transformer_refiner import RootTransformerRefiner
from field_converter.postprocessing import SmoothingConfig


class InferenceSettingsTests(unittest.TestCase):
    def test_profiles_are_optional_and_separate_from_training(self) -> None:
        defaults = load_inference_settings(None)
        self.assertIsNone(defaults.inference_stride)
        self.assertEqual(defaults.smoothing.family, "identity")
        self.assertIsNone(defaults.source_fps)
        self.assertEqual(defaults.target_fps, 50.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inference.yaml"
            path.write_text(yaml.safe_dump({"inference_stride": 5, "smoothing": {
                "family": "butterworth", "cutoff_hz": 3.0}, "output_dir": "outputs/smoothed"}))
            settings = load_inference_settings(path)
            self.assertEqual(settings.inference_stride, 5)
            self.assertEqual(settings.smoothing.cutoff_hz, 3.0)
            self.assertEqual(settings.output_dir, Path("outputs/smoothed"))

    def test_bad_profile_fields_and_types_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for payload in ({"inference_stride": 0}, {"inference_stride": True},
                            {"inference_stride": 1.5}, {"inference_stride": "5"},
                            {"smoothing": []}, {"output_dir": ""}, {"train": True},
                            {"source_fps": 0}, {"source_fps": True}, {"source_fps": "25"},
                            {"target_fps": -50}, {"target_fps": None}, {"target_fps": float("inf")},
                            {"smoothing": {"cutoff": 2}}):
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload))
                    with self.assertRaises(ValueError):
                        load_inference_settings(path)

    def test_yaml_and_selected_filter_json_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "filter.yaml"
            path.write_text("family: gaussian\nsigma_s: 0.06\n")
            self.assertEqual(load_smoothing_config(path).sigma_s, .06)
            path = path.with_suffix(".json")
            path.write_text(json.dumps({"source_split": "valid", "selected_filter": SmoothingConfig().to_dict()}))
            self.assertEqual(load_smoothing_config(path).family, "identity")

    def test_cli_overrides_profile_stride_filter_and_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile, filter_path = root / "profile.yaml", root / "identity.json"
            profile.write_text(yaml.safe_dump({"inference_stride": 5, "smoothing": {
                "family": "butterworth"}, "output_dir": "profile_output"}))
            filter_path.write_text('{"family": "identity"}')
            runtime = SimpleNamespace(temporal=True, config=SimpleNamespace(run_name="test",
                dataset=SimpleNamespace(stride=20)), model_type="transformer", config_path=root / "training.yaml",
                checkpoint_path=root / "best.pt", device="cpu", window_size=201, stride=2, aggregation="mean")
            with patch("field_converter.inference.run.load_inference_model", return_value=runtime) as load, \
                    patch("field_converter.inference.run.select_sequences", return_value=[]), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(["--model-type", "transformer", "--config", "training.yaml",
                    "--inference-config", str(profile), "--inference-stride", "2",
                    "--smoothing-config", str(filter_path), "--output-dir", "cli_output"]), 0)
            self.assertEqual(load.call_args.kwargs["inference_stride_override"], 2)
            self.assertIn("cli_output/test", output.getvalue())
            self.assertIn('"family": "identity"', output.getvalue())

    def test_filter_needs_timeline_before_model_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "filter.json"
            path.write_text('{"family":"butterworth"}')
            with patch("field_converter.inference.run.load_inference_model") as load:
                with self.assertRaisesRegex(ValueError, "timestamps"):
                    main(["--model-type", "transformer", "--config", "unused.yaml", "--smoothing-config", str(path)])
                load.assert_not_called()

    def test_profile_fps_reach_preprocessing_and_cli_overrides_them(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "fps.yaml"
            profile.write_text(yaml.safe_dump({"source_fps": 25, "target_fps": 60,
                                             "smoothing": {"family": "butterworth"}}))
            settings = load_inference_settings(profile)
            self.assertEqual((settings.source_fps, settings.target_fps), (25., 60.))
            runtime = SimpleNamespace(temporal=True, config=SimpleNamespace(run_name="test",
                normalization_stats_path=root / "stats.npz", dataset=SimpleNamespace(stride=20)),
                model_type="transformer", config_path=root / "training.yaml",
                checkpoint_path=root / "best.pt", device="cpu", window_size=201, stride=20, aggregation="mean")
            base = ["--model-type", "transformer", "--config", "training.yaml", "--inference-config", str(profile)]
            for options, expected in (([], (25., 60.)), (["--source-fps", "30", "--target-fps", "50"], (30., 50.))):
                with self.subTest(options=options), \
                        patch("field_converter.inference.run.load_inference_model", return_value=runtime), \
                        patch("field_converter.inference.run.select_sequences", return_value=["sample"]), \
                        patch("field_converter.inference.run.prepare_sequence", side_effect=StopIteration) as prepare, \
                        contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(StopIteration):
                        main([*base, *options])
                    self.assertEqual((prepare.call_args.kwargs["source_fps"],
                                      prepare.call_args.kwargs["target_fps"]), expected)

    def test_ekstraklasa_profile_produces_50hz_without_stretching_time(self) -> None:
        profile = Path(__file__).resolve().parents[1] / "configs/inference/ekstraklasa_smooth.yaml"
        settings = load_inference_settings(profile)
        plan = build_resampling_plan(1000, source_fps=settings.source_fps, target_fps=settings.target_fps)
        self.assertEqual(plan.target_num_frames, 1999)
        np.testing.assert_allclose(np.diff(plan.target_times_s), .02, atol=1e-12)
        self.assertAlmostEqual(plan.target_times_s[-1], 39.96)

    def test_stride_override_preserves_checkpoint_weights_and_training_config(self) -> None:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "run_name": "tiny", "device": "cpu", "prediction_mode": "delta",
                "input_config": {"use_x3d_sam_rel": True, "use_bbox_feat": False,
                                 "use_cam_feat": False, "use_valid_joints_as_input": False},
                "dataset": {"window_size": 9, "stride": 4, "pad_mode": "zero"},
                "model": {"encoder_hidden_dims": [8], "d_model": 8, "num_layers": 1,
                          "num_heads": 2, "dim_feedforward": 16, "dropout": 0.,
                          "max_window_size": 9, "head_hidden_dims": [8]},
            }
            config_path = root / "training.yaml"
            config_path.write_text(yaml.safe_dump(cfg))
            model = RootTransformerRefiner(input_dim=75, encoder_hidden_dims=[8], d_model=8,
                num_layers=1, num_heads=2, dim_feedforward=16, dropout=0., max_window_size=9, head_hidden_dims=[8])
            checkpoint = root / "best.pt"
            torch.save({"model_state_dict": model.state_dict(), "epoch": 7}, checkpoint)
            initial_yaml, initial_checkpoint = config_path.read_bytes(), checkpoint.read_bytes()
            runtime = load_inference_model(model_type="transformer", config_path=config_path,
                checkpoint=checkpoint, inference_stride_override=1)
            self.assertEqual(runtime.stride, 1)
            self.assertEqual(runtime.config.dataset.stride, 4)
            self.assertFalse(runtime.model.training)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(runtime.model.state_dict()[key], value, rtol=0, atol=0)
            self.assertEqual(config_path.read_bytes(), initial_yaml)
            self.assertEqual(checkpoint.read_bytes(), initial_checkpoint)
            for invalid in (0, True, 2.5, 10):
                with self.subTest(stride=invalid), self.assertRaises(ValueError):
                    load_inference_model(model_type="transformer", config_path=config_path,
                        checkpoint=checkpoint, inference_stride_override=invalid)

    def test_stride_one_cancels_local_position_cycle_on_constant_inputs(self) -> None:
        class SlotModel(torch.nn.Module):
            supports_valid_mask = True

            def forward(self, x, valid_mask=None):
                slots = torch.arange(x.shape[1], dtype=x.dtype, device=x.device)
                bias = torch.sin(slots * .31)
                return bias[None, :, None].expand(x.shape[0], -1, 3)

        T, W = 650, 201
        inputs, mask, init = np.zeros((1, T, 1), np.float32), np.ones((1, T), bool), np.zeros((1, T, 3), np.float32)
        cfg = SimpleNamespace(prediction_mode="delta")
        results = {}
        for stride in (20, 1):
            runtime = InferenceModel("transformer", cfg, Path("config"), Path("checkpoint"), {}, SlotModel(),
                torch.device("cpu"), 1, True, W, stride, "zero", 64)
            prediction = _predict_temporal(runtime=runtime, inputs=inputs, valid_mask=mask, root_init_norm=init)
            results[stride] = prediction.root_pred_norm[0, W:-W, 0]
            np.testing.assert_array_equal(prediction.valid_mask, mask)
        self.assertGreater(np.ptp(results[20]), .01)
        self.assertLess(np.ptp(results[1]), 1e-6)

    def test_span_capped_windows_cover_track_end_and_reject_gaps(self) -> None:
        mask = np.ones((1, 100), bool)
        times = np.arange(100) / 50
        specs = _window_specs(mask, 41, 8, timestamps_s=times, max_window_span_s=.2)
        covered = set()
        for _, frames in specs:
            real = frames[frames >= 0]
            self.assertLessEqual(np.ptp(times[real]), .2 + 1e-12)
            covered.update(real.tolist())
        self.assertEqual(covered, set(range(100)))
        with self.assertRaisesRegex(ValueError, "coverage"):
            _window_specs(mask, 41, 20, timestamps_s=times, max_window_span_s=.2)


if __name__ == "__main__":
    unittest.main()
