from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from field_converter.ablation.common import write_json_atomic
from field_converter.comparison.prepare import file_hash
from field_converter.data_preparation.normalize import NormalizationStats
from field_converter.data_preparation.generate_root_init import ROOT_INIT_GENERATION_VERSION
from field_converter.training.config import InputConfig
from field_converter.training.features import feature_schema
from experiments.temporal_campaign.aggregate import aggregate
from experiments.temporal_campaign.config import PROJECT_ROOT, data_dirs, load_manifest, output_dir
from experiments.temporal_campaign.plan import generate_plan
from experiments.temporal_campaign.prepare import prepare_comparison
from experiments.temporal_campaign.runtime import check_milestone, run_task, select_candidates


def fixture(directory: Path) -> tuple[Path, dict]:
    manifest = yaml.safe_load((PROJECT_ROOT / "configs/temporal_campaign/improvements_v1.yaml").read_text())
    manifest.update(campaign_name="synthetic_temporal", data_dir=str(directory / "raw"),
                    data_output_root=str(directory / "data"), output_root=str(directory / "outputs"),
                    folds={"toy": {"valid_match": "VAL_MATCH", "test_match": "TES_MATCH"}})
    manifest["base_configs"] = {key: str(PROJECT_ROOT / value) for key, value in manifest["base_configs"].items()}
    settings = manifest["campaign"]
    settings.update(pilot_fold="toy", num_workers=0, pilot_seed=1729)
    settings["context"].update(frames=5, stride=2, timeline_overrides_dir=None)
    settings["central_frames"] = 3
    settings["longer_tcn_frames"] = 9
    settings["longer_tcn_dilations"] = [1, 2]
    settings["local_attention_radius"] = 1
    settings["models"] = {
        "mlp": {"hidden_dims": [8], "activation": "gelu", "dropout": 0.0},
        "tcn": {"encoder_hidden_dims": [4], "temporal_hidden_dim": 4, "temporal_dilations": [1],
                "temporal_kernel_size": 3, "activation": "gelu", "dropout": 0.0, "head_hidden_dims": [4]},
        "transformer": {"encoder_hidden_dims": [4], "d_model": 4, "num_layers": 1, "num_heads": 2,
                        "dim_feedforward": 8, "dropout": 0.0, "activation": "gelu", "positional_encoding": "learned",
                        "max_window_size": 5, "norm_first": True, "head_hidden_dims": [4]}}
    settings["batch_sizes"] = {key: 16 for key in settings["models"]}
    settings["eval_batch_sizes"] = dict(settings["batch_sizes"])
    settings["pretraining"].update(epochs=1, model=settings["models"]["mlp"], freeze_frame_epochs=0)
    for phase in ("pilot", "final"):
        settings["budget"][phase].update(epochs=1, patience=1, max_hours=0.05, job_hours=0.1)
    settings["budget"]["max_gpu_hours"] = 10
    settings["smoothing"].update(support_s=.08, trials_per_family=1)
    settings["smoothing"]["ranges"].update(window_s=[.04, .08], sigma_s=[.01, .04])
    raw = directory / "raw"
    (raw / "features").mkdir(parents=True)
    sequences = ["TRA_MATCH_000", "VAL_MATCH_000", "TES_MATCH_000"]
    (raw / "sequences_gt.txt").write_text("\n".join(sequences) + "\n")
    inputs = InputConfig(**settings["input_config"])
    payload = {field.key: np.zeros(((1, 9) if field.per_person else (9,)) + field.shape, np.float32)
               for field in feature_schema(inputs)}
    root = np.zeros((1, 9, 3), np.float32)
    root[..., 0] = np.arange(9) / 100
    payload.update(valid_mask=np.ones((1, 9), bool), valid_joints=np.ones((1, 9, 25), bool),
        valid_pitch_points=np.ones((9, 50), bool), Y_root_cam_gt=root,
        R=np.broadcast_to(np.eye(3), (9, 3, 3)).copy(), t=np.zeros((9, 3)),
        K=np.broadcast_to([[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], (9, 3, 3)).copy(), k=np.zeros((9, 2)),
        Y_cam_gt=np.broadcast_to([0., 0., 5.], (1, 9, 25, 3)).copy(),
        Y_2d_gt=np.broadcast_to([960., 540.], (1, 9, 25, 2)).copy(),
        image_size=np.array([1920, 1080]), boxes_xyxy=np.broadcast_to([100, 100, 300, 700], (1, 9, 4)).copy(),
        timestamps_s=np.arange(9) / 50, reset_mask=np.zeros(9, bool))
    for name in sequences:
        np.savez_compressed(raw / "features" / f"{name}.npz", **payload)
    path = directory / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    _, canonical = load_manifest(path)
    plan = generate_plan(path)
    output = output_dir(canonical)
    (output / "timelines").mkdir()
    timeline = {}
    for name in sequences:
        target = output / "timelines" / f"{name}.npz"
        np.savez_compressed(target, timestamps_s=payload["timestamps_s"], reset_mask=payload["reset_mask"])
        timeline[name] = {"sha256": file_hash(target)}
    features, roots = data_dirs(canonical, "toy")
    split = plan["folds"]["toy"]["sequences"]
    features.mkdir(parents=True)
    (features / "split.json").write_text(json.dumps(split))
    zeros, ones = np.zeros((25, 3)), np.ones((25, 3))
    NormalizationStats(pelvis_mode="hips_mean", mean_sam3d_rel=zeros, std_sam3d_rel=ones,
        mean_y_rel=zeros, std_y_rel=ones, mean_root=np.array([0, 0, 5.]), std_root=np.array([1., 2., 4.]),
        mean_ground_intersection=np.zeros(3), std_ground_intersection=np.ones(3), mean_C=np.zeros(3), std_C=np.ones(3),
        train_sequences=tuple(split["train"]), valid_sequences=tuple(split["valid"]), test_sequences=tuple(split["test"]),
        seed=123).save(features)
    derived = {}
    for split_name, names in split.items():
        (features / split_name).mkdir()
        (roots / split_name).mkdir(parents=True)
        for name in names:
            f = features / split_name / f"{name}.npz"
            r = roots / split_name / f"{name}.npy"
            np.savez_compressed(f, **payload)
            np.save(r, root + .02)
    for file in sorted(features.rglob("*.npz")) + sorted(roots.rglob("*.npy")):
        stat = file.stat(); derived[str(file)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    population = {"toy": {"normalization_stats_sha256": file_hash(features / "normalization_stats.npz")}}
    (output / "populations").mkdir()
    for split_name in ("valid", "test"):
        target = output / "populations" / f"toy_{split_name}.npy"
        np.save(target, np.c_[np.zeros((9, 2), np.int32), np.arange(9)])
        population["toy"][split_name] = {"sha256": file_hash(target), "frames": 9}
    write_json_atomic(output / "prepared.json", {"plan_hash": plan["plan_hash"], "derived_files": derived,
                                              "timelines": timeline, "populations": population})
    return path, plan


class CampaignIntegrationTests(unittest.TestCase):
    def test_actual_preparation_keeps_train_only_statistics_and_refuses_changed_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            path, _ = fixture(directory)
            manifest = yaml.safe_load(path.read_text())
            manifest["campaign_name"] = "prepare_check"
            raw_roots = directory / "raw" / manifest["preprocessing"]["raw_root_init_dirname"]
            raw_roots.mkdir()
            (raw_roots / "root_init_generation_meta.json").write_text(json.dumps(
                {"pelvis_mode": "hips_mean", "generation_version": ROOT_INIT_GENERATION_VERSION}))
            for index, name in enumerate(("TRA_MATCH_000", "VAL_MATCH_000", "TES_MATCH_000")):
                raw_path = directory / "raw" / "features" / f"{name}.npz"
                with np.load(raw_path) as values:
                    payload = {key: values[key] for key in values.files}
                physical = payload["Y_root_cam_gt"].copy()
                physical[..., 2] = 5 + index * 10
                payload["Y_root_cam_gt"] = physical
                payload["Y_cam_gt"] = np.broadcast_to(physical[..., None, :], (1, 9, 25, 3)).copy()
                payload["Y_rel_cam_gt"] = np.zeros((1, 9, 25, 3))
                np.savez_compressed(raw_path, **payload)
                np.save(raw_roots / f"{name}.npy", physical + .02)
            path.write_text(yaml.safe_dump(manifest, sort_keys=False))
            result = prepare_comparison(path)
            _, canonical = load_manifest(path)
            features, _ = data_dirs(canonical, "toy")
            stats = NormalizationStats.load(features / "normalization_stats.npz")
            self.assertAlmostEqual(float(stats.mean_root[2]), 5)
            self.assertEqual(result["populations"]["toy"]["test"]["frames"], 9)
            self.assertEqual(prepare_comparison(path)["plan_hash"], result["plan_hash"])
            source = directory / "raw" / "features" / "TRA_MATCH_000.npz"
            source.touch()
            with self.assertRaisesRegex(ValueError, "Raw source features changed"):
                prepare_comparison(path)

    def test_real_cpu_pipeline_selection_pretraining_filtering_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            manifest_path, plan = fixture(Path(tmp))
            _, manifest = load_manifest(manifest_path)
            output = output_dir(manifest)
            self.assertEqual(plan["phase_counts"], {"pilot-a": 9, "pilot-b": 4, "pilot-c": 3, "pilot-d": 13, "final": 15})
            # Access to test feature tensors is forbidden throughout all pilots.
            original_load = np.load
            def no_test_data(path, *args, **kwargs):
                self.assertNotIn("/features_normalized/test/", str(path))
                return original_load(path, *args, **kwargs)
            with patch("numpy.load", side_effect=no_test_data):
                for phase, selection in (("pilot-a", "select-a"), ("pilot-b", "select-b"),
                                         ("pilot-c", "select-c"), ("pilot-d", "select")):
                    for run in plan["runs"][phase]:
                        result = run_task(manifest_path, phase, run["index"], device_override="cpu")
                        self.assertEqual(result["status"], "complete")
                    self.assertTrue(check_milestone(manifest_path, phase)["complete"])
                    selected = select_candidates(manifest_path, selection)
                    self.assertEqual(selected["source_split"], "valid")
            self.assertFalse(list((output / "predictions").rglob("test_cache.npz")))
            for run in plan["runs"]["final"]:
                run_task(manifest_path, "final", run["index"], device_override="cpu")
            self.assertTrue(check_milestone(manifest_path, "final")["complete"])
            result = aggregate(manifest_path)
            self.assertTrue(result["complete"])
            self.assertTrue((output / "summary" / "paired_vs_smoothed_mlp.csv").is_file())
            self.assertTrue((output / "summary" / "comparison.png").is_file())
            run = plan["runs"]["pilot-a"][0]
            (output / "predictions" / run["run_id"] / "valid_cache.npz").unlink()
            with patch("experiments.temporal_campaign.runtime._train", side_effect=AssertionError("must not retrain")):
                self.assertEqual(run_task(manifest_path, "pilot-a", 0, device_override="cpu")["status"], "complete")
            # Already complete experiments also skip all training.
            with patch("experiments.temporal_campaign.runtime._train", side_effect=AssertionError("must skip")):
                run_task(manifest_path, "final", 0, device_override="cpu")

    def test_plan_isolation_budget_and_frozen_source_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path, plan = fixture(Path(tmp))
            self.assertNotIn("/src/field_converter", plan["code_root"])
            self.assertEqual(generate_plan(path)["plan_hash"], plan["plan_hash"])
            frozen = Path(plan["code_root"]) / "experiments/temporal_campaign/config.py"
            frozen.write_text(frozen.read_text() + "\n# changed snapshot\n")
            with self.assertRaisesRegex(ValueError, "Frozen campaign source"):
                generate_plan(path)
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = fixture(Path(tmp))
            manifest = yaml.safe_load(path.read_text())
            manifest["campaign_name"] = "too_expensive"
            manifest["campaign"]["budget"]["max_gpu_hours"] = .1
            path.write_text(yaml.safe_dump(manifest))
            with self.assertRaisesRegex(ValueError, "exceeds budget"):
                generate_plan(path)


if __name__ == "__main__":
    unittest.main()
